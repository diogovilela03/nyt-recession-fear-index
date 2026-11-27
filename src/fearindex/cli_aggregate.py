"""`python -m fearindex aggregate` — Phase 6: one daily index per model.

Writes data/processed/daily_<model>.parquet and the fitted parameters to
data/processed/aggregation_params.json. LLM models use exactly the frozen stage-2 selection
(gold-set articles scored outside it are left out, so the index doesn't depend on the gold
sample); the other models must cover every filtered article.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from fearindex.aggregation.daily import AggregationError
from fearindex.aggregation.kalman import KalmanError
from fearindex.aggregation.pipeline import model_index
from fearindex.aggregation_config import AggregationConfig, load_aggregation_config
from fearindex.cli_stage2 import scored_by_d
from fearindex.config import Settings
from fearindex.data.cache import write_bytes_durable, write_parquet_durable
from fearindex.data_config import load_data_config
from fearindex.models import stage2
from fearindex.models.base import ScoreStore
from fearindex.models.gold import model_id_of
from fearindex.models_config import ModelsConfig, load_models_config
from fearindex.text_config import load_text_config
from fearindex.trading_calendar import SessionCalendar


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def _current(settings: Settings, key: str, mcfg: ModelsConfig) -> pd.DataFrame:
    store = ScoreStore(settings.data_dir / "processed" / "scores", key)
    return store.current(model_id_of(key, mcfg))


def _study_sessions() -> pd.DatetimeIndex:
    hist, cal = load_data_config().history, load_text_config().calendar
    return SessionCalendar.load(cal.exchange, hist.start, hist.end).sessions(hist.start, hist.end)


def _covered(key: str, scores: pd.DataFrame, articles: pd.DataFrame, settings, mcfg):
    """The model's rows the index uses; refuses incomplete scoring."""
    if key in mcfg.llm:
        s2 = mcfg.stage2
        if s2 is None or not s2.frozen:
            raise AggregationError("stage 2 is not frozen in configs/models.yaml")
        chosen = stage2.select(scored_by_d(settings, mcfg), s2.threshold, s2.cap, s2.floor)
        wanted, hint = set(chosen["article_id"]), f"`score stage2 -m {key}`"
    else:
        wanted, hint = set(articles["article_id"]), f"`score corpus -m {key}`"
    rows = scores[scores["article_id"].isin(wanted)]
    if (missing := len(wanted) - rows["article_id"].nunique()) > 0:
        raise AggregationError(f"{key}: {missing} articles not scored yet: run {hint}")
    return rows


def _weights(source: pd.DataFrame, key: str) -> pd.DataFrame:
    w = source[["article_id", "p_relevant"]].rename(columns={"p_relevant": "w"})
    if w["w"].isna().all():
        raise AggregationError(f"weights model {key} has no p_relevant (a tone model?)")
    return w


def aggregate_cmd(
    model: Annotated[
        list[str] | None, typer.Option("--model", "-m", help="Model key(s); default: config")
    ] = None,
) -> None:
    """Phase 6: daily index per model (Kalman fitted in-sample; filtered values only)."""
    settings, mcfg, acfg = Settings(), load_models_config(), load_aggregation_config()
    keys = model or list(acfg.models)
    if bad := [k for k in keys if k not in acfg.weights]:
        _fail(f"aggregate: no weights source configured for {bad}")
    articles = pd.read_parquet(
        settings.data_dir / "interim" / "articles.parquet", columns=["article_id", "session"]
    )
    try:
        params = _run(keys, articles, _study_sessions(), settings, mcfg, acfg)
    except (AggregationError, KalmanError, stage2.Stage2Error, KeyError) as exc:
        _fail(f"aggregate: {exc}")
    _write_params(settings.data_dir / "processed" / "aggregation_params.json", params)


def _run(keys, articles, sessions, settings, mcfg, acfg: AggregationConfig) -> dict:
    cache: dict[str, pd.DataFrame] = {}

    def current(k: str) -> pd.DataFrame:
        return cache.setdefault(k, _current(settings, k, mcfg))

    relevance = current(acfg.attention_model)
    params = {}
    for key in keys:
        rows = _covered(key, current(key), articles, settings, mcfg)
        weights = _weights(current(acfg.weights[key]), acfg.weights[key])
        frame, fit = model_index(rows, weights, relevance, articles, sessions, acfg)
        out = settings.data_dir / "processed" / f"daily_{key}.parquet"
        write_parquet_durable(frame.reset_index(), out)
        params[key] = _meta(key, fit, frame, mcfg, acfg)
        typer.echo(
            f"  {key}: lambda {fit.lam:.4g}, r {fit.r:.4g}, "
            f"{int(frame['raw'].notna().sum())}/{len(frame)} sessions observed -> {out.name}"
        )
    return params


def _meta(key: str, fit, frame: pd.DataFrame, mcfg, acfg: AggregationConfig) -> dict:
    mid = model_id_of(key, mcfg)
    return asdict(fit) | {
        "model_rev": mid.model_rev,
        "prompt_ver": mid.prompt_ver,
        "weights_from": acfg.weights[key],
        "in_sample_end": str(acfg.in_sample_end),
        "first_session": str(frame.index[0].date()),
        "last_session": str(frame.index[-1].date()),
    }


def _write_params(path: Path, params: dict) -> None:
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_durable(path, json.dumps(old | params, indent=2).encode("utf-8"))
    typer.echo(f"wrote {path}")
