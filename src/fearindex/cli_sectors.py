"""`score sectors` (Phase 8 tagging with E) and `evaluate sectors` (weekly series, H2, checks).

Tagging covers E's relevant articles inside the frozen stage-2 selection (gold-set articles E
scored outside it are left out, as in the index). It is resumable; rows hold probabilities only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import typer

from fearindex.cli_market import load_signals, study_sessions
from fearindex.cli_stage2 import scored_by_d
from fearindex.config import Settings
from fearindex.data.cache import write_bytes_durable, write_parquet_durable
from fearindex.data_config import load_data_config
from fearindex.evaluation.market_data import MarketDataError
from fearindex.evaluation_config import EvaluationConfig, load_evaluation_config
from fearindex.models import stage2
from fearindex.models.base import ScoreStore, score_items
from fearindex.models.gold import model_id_of
from fearindex.models_config import ModelsConfig, load_models_config
from fearindex.sectors.evaluate import weekly_panel, weekly_tests
from fearindex.sectors.keywords import cross_check
from fearindex.sectors.tags import SectorTagger, tag_store, tagger_id, validate_tags
from fearindex.sectors.weekly import sector_fear, volume_table, weekly_sums
from fearindex.sectors_config import SectorsConfig, load_keywords, load_sectors_config

TAG_CHUNK_ROWS = 256  # a crash loses at most this many tags


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def relevant_articles(settings: Settings, mcfg: ModelsConfig, scfg: SectorsConfig) -> pd.DataFrame:
    """E's stage-2 rows with p_relevant >= min_relevance (article_id, p_relevant, p_fear,
    p_no_fear)."""
    key = scfg.tagger
    s2 = mcfg.stage2
    if s2 is None or not s2.frozen:
        raise ValueError("stage 2 is not frozen in configs/models.yaml")
    chosen = set(
        stage2.select(scored_by_d(settings, mcfg), s2.threshold, s2.cap, s2.floor)["article_id"]
    )
    store = ScoreStore(settings.data_dir / "processed" / "scores", key)
    scores = store.current(model_id_of(key, mcfg))
    rows = scores[scores["article_id"].isin(chosen)]
    if (missing := len(chosen) - rows["article_id"].nunique()) > 0:
        raise ValueError(
            f"{key}: {missing} stage-2 articles not scored: run `score stage2 -m {key}`"
        )
    rows = rows[rows["p_relevant"] >= scfg.min_relevance]
    return rows[["article_id", "p_relevant", "p_fear", "p_no_fear"]].reset_index(drop=True)


def score_sectors_cmd(
    limit: int = typer.Option(0, help="Tag at most this many new articles (0 = all)"),
) -> None:
    """Tag E's relevant articles with a GICS sector (one letter; probabilities from log-probs)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    settings, mcfg, scfg = Settings(), load_models_config(), load_sectors_config()
    if scfg.tagger not in mcfg.llm:
        _fail(f"score sectors: tagger {scfg.tagger!r} is not an LLM key")
    try:
        relevant = relevant_articles(settings, mcfg, scfg)
    except ValueError as exc:
        _fail(f"score sectors: {exc}")
    texts = pd.read_parquet(
        settings.data_dir / "interim" / "articles.parquet",
        columns=["article_id", "session", "text"],
    )
    items = relevant[["article_id"]].merge(texts, on="article_id").sort_values("session")
    tagger = SectorTagger(scfg.tagger, mcfg.llm[scfg.tagger], scfg)
    store = tag_store(_processed(settings), scfg.tagger, scfg)
    todo = items[~items["article_id"].isin(store.done(tagger.model_id))]
    typer.echo(f"  {scfg.tagger}: {len(items)} relevant, {len(items) - len(todo)} already tagged")
    todo = todo.head(limit) if limit else todo
    try:
        n = score_items(
            tagger,
            todo,
            store,
            mcfg.scoring.batch_size,
            chunk_rows=TAG_CHUNK_ROWS,
            validate=lambda frame: validate_tags(frame, scfg),
        )
    finally:
        tagger.close()
    typer.echo(f"  {scfg.tagger}: tagged {n}")


def _processed(settings: Settings) -> Path:
    return settings.data_dir / "processed"


def sector_evaluation(
    settings: Settings, ecfg: EvaluationConfig, final: bool
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """(test, volume and cross-check tables, weekly series) for in-sample or the final run.

    In-sample, every session after `in_sample_end` is dropped before the series and the market
    panel are built, exactly as in `evaluate market`."""
    mcfg, scfg = load_models_config(), load_sectors_config()
    relevant = relevant_articles(settings, mcfg, scfg)
    tagger = tagger_id(scfg.tagger, mcfg.llm[scfg.tagger], scfg)
    tags = tag_store(_processed(settings), scfg.tagger, scfg).current(tagger)
    if missing := len(set(relevant["article_id"]) - set(tags["article_id"])):
        raise ValueError(f"{missing} relevant articles have no sector tag: run `score sectors`")
    interim = settings.data_dir / "interim"
    articles = pd.read_parquet(
        interim / "articles.parquet", columns=["article_id", "session", "subjects"]
    )
    end = load_data_config().history.snapshot_end if final else ecfg.in_sample_end
    sessions = study_sessions(end)
    sums = weekly_sums(tags, relevant, articles, sessions, scfg)
    fear = sector_fear(sums, scfg)
    in_sample_end = pd.Timestamp(ecfg.in_sample_end)
    volume = volume_table(sums, in_sample_end, scfg)
    panel = weekly_panel(
        pd.read_parquet(interim / "prices.parquet"),
        pd.read_parquet(interim / "fred.parquet"),
        sessions,
        sums.index,
        ecfg,
        scfg,
    )
    signals, _ = load_signals(settings.data_dir, ecfg, sessions)
    sample = (
        (pd.Timestamp(ecfg.oos_start), pd.Timestamp(ecfg.oos_end))
        if final
        else (sums.index[0], in_sample_end)
    )
    kept = list(volume.loc[volume["kept"], "letter"])
    tests = weekly_tests(signals, fear[kept], panel, ecfg, scfg, sample)
    cross = cross_check(tags, articles, load_keywords(scfg), scfg)
    series = fear.add_prefix("fear_").join(
        sums.filter(like="V_").rename(columns=lambda c: f"volume_{c[2:]}")
    )
    return {"tests": tests, "volume": volume, "crosscheck": cross}, series


def write_sector_tables(out_dir: Path, mode: str, tables: dict, series: pd.DataFrame) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        write_parquet_durable(frame, out_dir / f"sectors_{mode}_{name}.parquet")
    write_parquet_durable(series.reset_index(), out_dir / f"sectors_{mode}_weekly.parquet")
    tests = tables["tests"]
    h2 = tests[tests["is_h2"]][["model", "target", "horizon", "coef", "stat", "p", "n"]]
    summary = {
        "mode": mode,
        "h2": h2.to_dict(orient="records"),
        "sectors_kept": tables["volume"].loc[tables["volume"]["kept"], "sector"].tolist(),
        "sectors_excluded": tables["volume"].loc[~tables["volume"]["kept"], "sector"].tolist(),
        "holm_significant_5pct": tests[tests["p_holm"] < 0.05].groupby("model").size().to_dict(),
    }
    path = out_dir / f"sectors_{mode}.json"
    write_bytes_durable(path, json.dumps(summary, indent=2, default=str).encode("utf-8"))
    typer.echo(f"wrote {path}")


def evaluate_sectors_cmd() -> None:
    """Phase 8 in-sample: volume table, keyword cross-check, H2 and sector-vs-ETF tests."""
    settings, ecfg = Settings(), load_evaluation_config()
    try:
        tables, series = sector_evaluation(settings, ecfg, final=False)
    except (ValueError, FileNotFoundError, MarketDataError) as exc:
        _fail(f"evaluate sectors: {exc}")
    for row in tables["volume"].itertuples():
        typer.echo(
            f"  {row.sector:<24} {row.per_week:5.2f}/week  {'kept' if row.kept else 'excluded'}"
        )
    write_sector_tables(_processed(settings) / "eval", "insample", tables, series)
