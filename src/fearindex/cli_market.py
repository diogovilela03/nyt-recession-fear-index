"""`python -m fearindex evaluate market` — Phase 7 market evaluation.

Default: in-sample only. Market and index rows after `in_sample_end` are dropped before any
target is built, and forecasts are scored on the pseudo-out-of-sample window inside it.
`--final --primary <model>`: the single out-of-sample run (Phase 7, Phase 8's H2 and sector
tests, Phase 9's backtests). It needs the final gold test-split
evaluation to be logged (that's what picks the primary model), refuses if a market final run
is already logged, and logs itself in data/processed/final_runs.jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from fearindex.backtest.engine import BacktestError
from fearindex.config import Settings
from fearindex.data.cache import write_bytes_durable, write_parquet_durable
from fearindex.data_config import load_data_config
from fearindex.evaluation.market_data import MarketDataError, market_panel
from fearindex.evaluation.market_report import Sample, model_tests, scale_signal
from fearindex.evaluation.targets import build_targets
from fearindex.evaluation.validation import gdelt_on_sessions, validation_table
from fearindex.evaluation_config import EvaluationConfig, load_evaluation_config
from fearindex.models.gold import log_final_run, model_id_of
from fearindex.models_config import load_models_config
from fearindex.text_config import load_text_config
from fearindex.trading_calendar import SessionCalendar

GOLD_FINAL_KIND = "evaluate_gold_test"
MARKET_FINAL_KIND = "market_oos"


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def _final_kinds(data_dir: Path) -> set[str]:
    path = data_dir / "processed" / "final_runs.jsonl"
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines()
    return {json.loads(line)["kind"] for line in lines if line.strip()}


def check_final(primary: str | None, cfg: EvaluationConfig, data_dir: Path) -> None:
    kinds = _final_kinds(data_dir)
    if primary not in cfg.models:
        raise ValueError(f"--final needs --primary, one of {', '.join(cfg.models)}")
    if GOLD_FINAL_KIND not in kinds:
        raise ValueError("the final gold test-split evaluation isn't logged yet (Phase 3 close)")
    if MARKET_FINAL_KIND in kinds:
        raise ValueError("the out-of-sample market run is already logged; it runs only once")


def study_sessions(end) -> pd.DatetimeIndex:
    """Sessions from the market-data start (HAR warm-up) to `end`."""
    data, cal = load_data_config(), load_text_config().calendar
    start = data.prices.start
    return SessionCalendar.load(cal.exchange, start, end).sessions(start, end)


def load_signals(data_dir: Path, cfg: EvaluationConfig, sessions: pd.DatetimeIndex):
    """Scaled filtered index per model and the attention share, on `sessions`."""
    signals, attention = {}, None
    for key in cfg.models:
        path = data_dir / "processed" / f"daily_{key}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path.name} missing: run `aggregate -m {key}`")
        daily = pd.read_parquet(path).set_index("session").reindex(sessions)
        signals[key] = scale_signal(daily[cfg.signal], pd.Timestamp(cfg.in_sample_end))
        if key == cfg.attention_model:
            attention = daily["attention"]
    if attention is None:
        raise ValueError(f"attention_model {cfg.attention_model} is not among the models")
    return signals, attention


def market_cmd(
    final: bool = typer.Option(False, "--final", help="The single, logged out-of-sample run"),
    primary: str = typer.Option(None, help="With --final: the best gold-set model (H1, H2)"),
) -> None:
    """Phase 7: predictive regressions, HAR + DM forecasts, Granger, external validation.

    With --final it also runs Phase 8's weekly H2 and sector tests and Phase 9's backtests on
    the out-of-sample period, so that period is read in one logged run."""
    from fearindex.cli_backtest import backtest_evaluation, write_backtest_tables  # no cycle
    from fearindex.cli_sectors import sector_evaluation, write_sector_tables

    settings, cfg = Settings(), load_evaluation_config()
    try:
        if final:
            check_final(primary, cfg, settings.data_dir)
        tables = _evaluate(settings.data_dir, cfg, final)
        sectors = sector_evaluation(settings, cfg, final=True) if final else None
        backtests = backtest_evaluation(settings, cfg, final=True) if final else None
    except (ValueError, FileNotFoundError, MarketDataError, BacktestError) as exc:
        _fail(f"evaluate market: {exc}")
    mode = "oos" if final else "insample"
    out_dir = settings.data_dir / "processed" / "eval"
    _write(out_dir, mode, tables, cfg, primary)
    if sectors is not None:
        write_sector_tables(out_dir, mode, *sectors)
    if backtests is not None:
        write_backtest_tables(settings, mode, *backtests)
    if final:
        ids = [model_id_of(k, load_models_config()) for k in cfg.models]
        typer.echo(
            f"logged final run -> {log_final_run(settings.data_dir, MARKET_FINAL_KIND, ids)}"
        )


def _evaluate(data_dir: Path, cfg: EvaluationConfig, final: bool) -> dict[str, pd.DataFrame]:
    end = load_data_config().history.snapshot_end if final else cfg.in_sample_end
    sessions = study_sessions(end)
    interim = data_dir / "interim"
    panel = market_panel(
        pd.read_parquet(interim / "prices.parquet"),
        pd.read_parquet(interim / "fred.parquet"),
        sessions,
        cfg.market,
    )
    targets = build_targets(panel, cfg)
    signals, attention = load_signals(data_dir, cfg, sessions)
    sample = (
        Sample(pd.Timestamp(cfg.oos_start), pd.Timestamp(cfg.oos_end))
        if final
        else Sample(pd.Timestamp(sessions[0]), pd.Timestamp(cfg.in_sample_end))
    )
    scoring = sample if final else Sample(pd.Timestamp(cfg.pseudo_oos_start), sample.end)
    return _tables(signals, attention, panel, targets, cfg, sample, scoring, data_dir)


def _tables(signals, attention, panel, targets, cfg, sample, scoring, data_dir) -> dict:
    cache: dict = {}
    tests = []
    for key, sig in signals.items():
        t = model_tests(sig, panel, targets, cfg, sample, cache, scoring)
        tests.append(t.assign(model=key))
        typer.echo(f"  {key}: {len(t)} tests")
    keep = sample.mask(panel.index)
    gdelt = gdelt_on_sessions(
        pd.read_parquet(data_dir / "interim" / "gdelt_attention.parquet"), panel.index
    )
    val = validation_table(
        {k: s[keep] for k, s in signals.items()},
        attention[keep],
        panel[keep],
        gdelt[keep],
        cfg.validation_window,
    )
    return {"tests": pd.concat(tests, ignore_index=True), "validation": val}


def _write(out_dir: Path, mode: str, tables: dict, cfg: EvaluationConfig, primary) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        write_parquet_durable(frame, out_dir / f"market_{mode}_{name}.parquet")
    tests = tables["tests"]
    h1 = tests[tests["is_h1"]][["model", "target", "stat", "p", "qlike_base", "qlike_fear", "n"]]
    summary = {
        "mode": mode,
        "primary": primary,
        "h1": h1.to_dict(orient="records"),
        "holm_significant_5pct": tests[tests["p_holm"] < 0.05].groupby("model").size().to_dict(),
        "tests_per_model": tests.groupby("model").size().to_dict(),
    }
    path = out_dir / f"market_{mode}.json"
    write_bytes_durable(path, json.dumps(summary, indent=2, default=str).encode("utf-8"))
    typer.echo(f"wrote {path}")
