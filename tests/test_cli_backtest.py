"""Phase 9 CLI: the in-sample backtest never reads later prices, and the variant log makes the
deflated Sharpe count every distinct variant ever tried."""

import json
from pathlib import Path

import pandas as pd
from tests.test_cli_sectors import BCFG, ECFG, clean, poisoned  # noqa: F401  (fixtures)
from typer.testing import CliRunner

from fearindex import cli, cli_backtest

runner = CliRunner()


def _meta(data_dir: Path) -> pd.Series:
    return pd.read_parquet(data_dir / "processed" / "eval" / "backtest_insample_meta.parquet").iloc[
        0
    ]


def test_in_sample_backtest_runs_without_later_prices(poisoned: Path) -> None:  # noqa: F811
    result = runner.invoke(cli.app, ["backtest"])
    assert result.exit_code == 0, result.output
    meta = _meta(poisoned)
    assert meta["end"] == pd.Timestamp(ECFG.in_sample_end) and meta["n_trials"] == 52
    table = pd.read_parquet(poisoned / "processed" / "eval" / "backtest_insample_variants.parquet")
    assert set(table["kind"]) == {"fear", "vix", "buy_hold"}
    fear = table[table["kind"] == "fear"]
    assert len(fear) == 52 and fear["deflated_sharpe"].between(0, 1).all()
    assert fear["sharpe_minus_vix"].notna().all()
    eval_dir = poisoned / "processed" / "eval"
    random = pd.read_parquet(eval_dir / "backtest_insample_random.parquet")
    assert len(random) == 12 and random["n"].eq(BCFG.random.n).all()  # D, E, VIX x 4 rules
    costs = pd.read_parquet(eval_dir / "backtest_insample_costs.parquet")
    assert set(costs["cost_bp"]) == {0, 1, 5, 10, 20}


def test_variant_log_counts_distinct_variants_across_runs(poisoned: Path, monkeypatch) -> None:  # noqa: F811
    assert runner.invoke(cli.app, ["backtest"]).exit_code == 0
    assert runner.invoke(cli.app, ["backtest"]).exit_code == 0
    assert _meta(poisoned)["n_trials"] == 52  # re-running the same variants adds no trials
    wider = BCFG.model_copy(
        update={"s1": BCFG.s1.model_copy(update={"sensitivity": (0.5, 1.5, 2.0)})}
    )
    monkeypatch.setattr(cli_backtest, "load_backtest_config", lambda: wider)
    assert runner.invoke(cli.app, ["backtest"]).exit_code == 0
    assert _meta(poisoned)["n_trials"] == 52 + 2 * 4  # a new threshold: 4 variants per model
    log = poisoned / "processed" / "backtests" / "variant_log.jsonl"
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 3 and all(rec["mode"] == "insample" for rec in lines)


def test_missing_same_day_index_is_explained(poisoned: Path) -> None:  # noqa: F811
    (poisoned / "processed" / "daily_same_day_E.parquet").unlink()
    result = runner.invoke(cli.app, ["backtest"])
    assert result.exit_code == 1 and "aggregate --same-day -m E" in result.output
