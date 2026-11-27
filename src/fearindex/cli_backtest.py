"""`python -m fearindex backtest` — Phase 9 backtests (in-sample by default).

Market data after `in_sample_end` is dropped before any return is built. The out-of-sample
backtests run only inside the single logged `evaluate market --final` run. Every run appends
its variant ids to data/processed/backtests/variant_log.jsonl; the deflated Sharpe ratio counts
every distinct fear variant ever logged, so re-running with new variants raises the bar.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import typer

from fearindex.aggregation.smooth import expanding_z
from fearindex.backtest.data import asset_returns
from fearindex.backtest.engine import BacktestError
from fearindex.backtest.report import VIX, cost_table, fear_variants, random_table, variant_tables
from fearindex.backtest.runner import NEXT_CLOSE, SAME_DAY
from fearindex.backtest_config import BacktestConfig, load_backtest_config
from fearindex.cli_aggregate import DAILY_NAME, SAME_DAY_NAME
from fearindex.cli_market import study_sessions
from fearindex.config import Settings
from fearindex.data.cache import write_bytes_durable, write_parquet_durable
from fearindex.data_config import load_data_config
from fearindex.evaluation.market_data import MarketDataError, fred_on_sessions
from fearindex.evaluation_config import EvaluationConfig, load_evaluation_config

FILES = {NEXT_CLOSE: DAILY_NAME, SAME_DAY: SAME_DAY_NAME}


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def load_backtest_signals(data_dir: Path, bcfg: BacktestConfig, index, vix) -> dict:
    """{(model, timing): z} on `index`; VIX's same-day signal is the previous close's."""
    out = {}
    for key in bcfg.models:
        for timing, name in FILES.items():
            path = data_dir / "processed" / f"{name}_{key}.parquet"
            if not path.exists():
                flag = " --same-day" if timing == SAME_DAY else ""
                raise FileNotFoundError(f"{path.name} missing: run `aggregate{flag} -m {key}`")
            daily = pd.read_parquet(path).set_index("session")
            out[(key, timing)] = daily[bcfg.signal].reindex(index)
    vz = expanding_z(vix, bcfg.vix_min_periods).reindex(index)
    out[(VIX, NEXT_CLOSE)], out[(VIX, SAME_DAY)] = vz, vz.shift(1)
    return out


def _logged_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return {v for ln in lines for v in json.loads(ln)["variants"]}


def backtest_evaluation(settings: Settings, ecfg: EvaluationConfig, final: bool):
    """(tables, this run's fear variant ids) for in-sample or the final out-of-sample run."""
    bcfg = load_backtest_config()
    end = load_data_config().history.snapshot_end if final else ecfg.in_sample_end
    sessions = study_sessions(end)
    interim = settings.data_dir / "interim"
    fred = pd.read_parquet(interim / "fred.parquet")
    max_fill = ecfg.market.max_fill
    rets = asset_returns(
        pd.read_parquet(interim / "prices.parquet"), fred, sessions, bcfg, max_fill
    )
    vix = fred_on_sessions(fred, ecfg.market.vix, sessions, max_fill)
    signals = load_backtest_signals(settings.data_dir, bcfg, rets.index, vix)
    sample = _sample(signals, rets.index, ecfg, final)
    ids = [v.id for v in fear_variants(bcfg.models, bcfg)]
    n_trials = len(_logged_ids(_log_path(settings)) | set(ids))
    table, picks, kept = variant_tables(signals, rets, bcfg, bcfg.models, sample, n_trials)
    tables = {
        "variants": table,
        "walk_forward": picks,
        "random": random_table(kept, bcfg.models, rets, bcfg, sample),
        "costs": cost_table(signals, bcfg.models, rets, bcfg, sample),
    }
    return tables | {"meta": _meta(sample, n_trials, ids)}, ids


def _sample(signals, index, ecfg: EvaluationConfig, final: bool):
    if final:
        return pd.Timestamp(ecfg.oos_start), pd.Timestamp(ecfg.oos_end)
    start = max(s.first_valid_index() for s in signals.values())
    return pd.Timestamp(start), pd.Timestamp(ecfg.in_sample_end)


def _meta(sample, n_trials: int, ids) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "start": sample[0],
                "end": sample[1],
                "n_trials": n_trials,
                "variants_this_run": len(ids),
            }
        ]
    )


def _log_path(settings: Settings) -> Path:
    return settings.data_dir / "processed" / "backtests" / "variant_log.jsonl"


def write_backtest_tables(settings: Settings, mode: str, tables: dict, ids: list[str]) -> None:
    out_dir = settings.data_dir / "processed" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        write_parquet_durable(frame, out_dir / f"backtest_{mode}_{name}.parquet")
    log = _log_path(settings)
    log.parent.mkdir(parents=True, exist_ok=True)
    record = {"at": datetime.now(UTC).isoformat(), "mode": mode, "variants": ids}
    old = log.read_bytes() if log.exists() else b""
    write_bytes_durable(log, old + (json.dumps(record) + "\n").encode("utf-8"))
    typer.echo(f"wrote backtest_{mode}_*.parquet ({len(ids)} fear variants; log {log.name})")


def backtest_cmd() -> None:
    """Phase 9 in-sample: S1/S2 variants, VIX and buy-and-hold benchmarks, random, costs."""
    settings, ecfg = Settings(), load_evaluation_config()
    try:
        tables, ids = backtest_evaluation(settings, ecfg, final=False)
    except (ValueError, FileNotFoundError, MarketDataError, BacktestError) as exc:
        _fail(f"backtest: {exc}")
    write_backtest_tables(settings, "insample", tables, ids)
    meta = tables["meta"].iloc[0]
    typer.echo(
        f"  sample {meta['start'].date()} -> {meta['end'].date()}, {meta['n_trials']} trials"
    )
