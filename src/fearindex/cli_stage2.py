"""`score stage2-plan` and `score stage2` — Phase 5 stage 2 (the LLM on D's top articles).

stage2-plan reports, from in-sample sessions only, how many articles E would score for each
candidate threshold and cap. Once both are frozen in configs/models.yaml, `stage2 -m E` scores
the selected articles (resumable) and writes per-session coverage.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from fearindex.config import Settings
from fearindex.data.cache import write_bytes_durable, write_parquet_durable
from fearindex.models import stage2
from fearindex.models.base import ScoreStore, score_items
from fearindex.models.gold import model_id_of
from fearindex.models.registry import build_scorer
from fearindex.models_config import ModelsConfig, load_models_config

ZERO_SHOT_KEY = "D"


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def _scores_dir(settings: Settings) -> Path:
    return settings.data_dir / "processed" / "scores"


def scored_by_d(settings: Settings, mcfg: ModelsConfig) -> pd.DataFrame:
    articles = pd.read_parquet(
        settings.data_dir / "interim" / "articles.parquet", columns=["article_id", "session"]
    )
    d = ScoreStore(_scores_dir(settings), ZERO_SHOT_KEY)
    try:
        return stage2.with_sessions(d.current(model_id_of(ZERO_SHOT_KEY, mcfg)), articles)
    except stage2.Stage2Error as exc:
        _fail(f"stage 2: {exc}")
        raise  # unreachable; keeps type checkers happy


def stage2_plan_cmd() -> None:
    """In-sample report for choosing the stage-2 threshold and cap (eval/stage2_plan.json)."""
    settings, mcfg = Settings(), load_models_config()
    if mcfg.stage2 is None:
        _fail("stage 2: no `stage2` section in configs/models.yaml")
    s2 = mcfg.stage2
    end = pd.Timestamp(s2.in_sample_end)
    rows = stage2.in_sample_report(
        scored_by_d(settings, mcfg), end, s2.report_thresholds, s2.report_caps, s2.floor
    )
    out = settings.data_dir / "processed" / "eval" / "stage2_plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"in_sample_end": str(s2.in_sample_end), "floor": s2.floor, "rows": rows}
    write_bytes_durable(out, json.dumps(payload, indent=2).encode("utf-8"))
    typer.echo(f"floor {s2.floor}: each session's top {s2.floor} articles go to E regardless")
    typer.echo("thresh  cap  above/session  E articles (in-sample)  covered  capped  empty")
    for r in rows:
        typer.echo(
            f"  {r['threshold']:.2f}  {r['cap']:3d}  {r['articles_per_session']:12.1f}  "
            f"{r['llm_articles_in_sample']:22d}  {r['share_covered']:7.0%}  "
            f"{r['share_days_capped']:6.0%}  {r['share_days_empty']:5.0%}"
        )
    typer.echo(f"wrote {out}")


def stage2_cmd(
    model: str = typer.Option("E", "--model", "-m", help="LLM key (E)"),
    limit: int = typer.Option(0, help="Score at most this many new articles (0 = all)"),
) -> None:
    """Score the frozen stage-2 selection with the LLM, oldest sessions first (resumable)."""
    settings, mcfg = Settings(), load_models_config()
    if model not in mcfg.llm:
        _fail(f"stage 2: {model!r} is not an LLM key ({', '.join(mcfg.llm)})")
    s2 = mcfg.stage2
    if s2 is None or not s2.frozen:
        _fail("stage 2: freeze `stage2.threshold` and `stage2.cap` first (see stage2-plan)")
    scored = scored_by_d(settings, mcfg)
    chosen = stage2.select(scored, s2.threshold, s2.cap, s2.floor)
    cov = stage2.coverage(scored, chosen, s2.threshold)
    write_parquet_durable(cov, settings.data_dir / "processed" / f"stage2_coverage_{model}.parquet")
    _score_selection(model, chosen, settings, mcfg, limit)


def _score_selection(
    key: str, chosen: pd.DataFrame, settings: Settings, mcfg: ModelsConfig, limit: int
) -> None:
    texts = pd.read_parquet(
        settings.data_dir / "interim" / "articles.parquet", columns=["article_id", "text"]
    )
    items = chosen[["article_id", "session"]].merge(texts, on="article_id")
    store = ScoreStore(_scores_dir(settings), key)
    todo = items[~items["article_id"].isin(store.done(model_id_of(key, mcfg)))]
    typer.echo(f"  {key}: {len(items)} selected, {len(items) - len(todo)} cached")
    todo = todo.head(limit) if limit else todo
    scorer = build_scorer(key, mcfg)
    try:
        n = score_items(
            scorer, todo, store, mcfg.scoring.batch_size, chunk_rows=mcfg.scoring.chunk_rows
        )
    finally:
        if close := getattr(scorer, "close", None):
            close()
    typer.echo(f"  {key}: scored {n}")
