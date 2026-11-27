"""Phase 7 CLI: the in-sample run never reads data after in_sample_end; the out-of-sample run is
gated on the logged gold test split, runs once, and is logged."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from fearindex import cli, cli_market
from fearindex.config import Settings
from fearindex.evaluation_config import load_evaluation_config

runner = CliRunner()
CFG = load_evaluation_config().model_copy(update={"models": ("A", "D"), "attention_model": "D"})


def _prices(sessions: pd.DatetimeIndex, rng) -> pd.DataFrame:
    frames = []
    for ticker in ("^GSPC", "SPY", "GLD", "TLT"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(sessions))))
        open_ = close * np.exp(rng.normal(0, 0.003, len(sessions)))
        spread = np.abs(rng.normal(0, 0.006, len(sessions)))
        frames.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "date": sessions,
                    "open": open_,
                    "high": np.maximum(open_, close) * (1 + spread),
                    "low": np.minimum(open_, close) * (1 - spread),
                    "close": close,
                    "adj_close": close,
                    "volume": 1,
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    after = out["date"] > pd.Timestamp(CFG.in_sample_end)
    out.loc[after, ["open", "high", "low", "close", "adj_close"]] = np.nan  # must never be read
    return out


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch) -> Path:
    rng = np.random.default_rng(0)
    sessions = cli_market.study_sessions(pd.Timestamp("2023-06-30").date())
    interim, processed = tmp_path / "interim", tmp_path / "processed"
    interim.mkdir()
    processed.mkdir()
    _prices(sessions, rng).to_parquet(interim / "prices.parquet")
    fred = [
        pd.DataFrame(
            {"series_id": sid, "date": sessions, "value": base + rng.normal(0, 1, len(sessions))}
        )
        for sid, base in (("VIXCLS", 20), ("T10Y3M", 1), ("BAA10Y", 2), ("USEPUINDXD", 100))
    ]
    pd.concat(fred).to_parquet(interim / "fred.parquet")
    days = pd.date_range("2017-01-01", "2023-06-30")
    pd.DataFrame(
        {"date": days, "share": rng.uniform(0, 0.01, len(days)), "missing": False}
    ).to_parquet(interim / "gdelt_attention.parquet")
    index_sessions = sessions[(sessions >= "2015-01-02") & (sessions <= "2022-12-30")]
    for key in CFG.models:
        pd.DataFrame(
            {
                "session": index_sessions,
                "kalman": np.cumsum(rng.normal(0, 0.02, len(index_sessions))),
                "attention": rng.uniform(0, 0.1, len(index_sessions)),
            }
        ).to_parquet(processed / f"daily_{key}.parquet")
    settings = Settings(_env_file=None, data_dir=tmp_path)
    monkeypatch.setattr(cli_market, "Settings", lambda: settings)
    monkeypatch.setattr(cli_market, "load_evaluation_config", lambda: CFG)
    return tmp_path


def _log(data_dir: Path, *kinds: str) -> None:
    lines = [
        json.dumps({"at": "2026-12-07T00:00:00+00:00", "kind": k, "models": []}) for k in kinds
    ]
    (data_dir / "processed" / "final_runs.jsonl").write_text("\n".join(lines) + "\n")


def test_in_sample_run_writes_tables_without_reading_later_data(data_dir: Path) -> None:
    result = runner.invoke(cli.app, ["evaluate", "market"])
    assert result.exit_code == 0, result.output
    eval_dir = data_dir / "processed" / "eval"
    summary = json.loads((eval_dir / "market_insample.json").read_text())
    assert summary["mode"] == "insample" and set(summary["tests_per_model"]) == {"A", "D"}
    assert [r["target"] for r in summary["h1"]] == ["rv_gk_gap_5", "rv_gk_gap_5"]
    tests = pd.read_parquet(eval_dir / "market_insample_tests.parquet")
    assert set(tests["family"]) == {"returns", "dvix", "har_fit", "forecast", "granger"}
    assert tests.loc[tests["is_h1"], "p_holm"].isna().all()  # H1 is never Holm-adjusted
    assert tests.loc[~tests["is_h1"], "p_holm"].notna().all()
    validation = pd.read_parquet(eval_dir / "market_insample_validation.parquet")
    assert {"VIX", "EPU", "GDELT", "D"} <= set(validation["right"])
    assert not (data_dir / "processed" / "final_runs.jsonl").exists()


def test_final_run_needs_a_primary_model_and_the_logged_gold_test(data_dir: Path) -> None:
    no_primary = runner.invoke(cli.app, ["evaluate", "market", "--final"])
    assert no_primary.exit_code == 1 and "--primary" in no_primary.output
    no_gold = runner.invoke(cli.app, ["evaluate", "market", "--final", "--primary", "D"])
    assert no_gold.exit_code == 1 and "gold test-split" in no_gold.output


def test_final_run_happens_once(data_dir: Path) -> None:
    _log(data_dir, cli_market.GOLD_FINAL_KIND, cli_market.MARKET_FINAL_KIND)
    again = runner.invoke(cli.app, ["evaluate", "market", "--final", "--primary", "D"])
    assert again.exit_code == 1 and "already logged" in again.output


def test_final_run_reads_the_out_of_sample_period(data_dir: Path) -> None:
    """With the gate open, the final run needs prices after in_sample_end (here poisoned)."""
    _log(data_dir, cli_market.GOLD_FINAL_KIND)
    result = runner.invoke(cli.app, ["evaluate", "market", "--final", "--primary", "D"])
    assert result.exit_code == 1 and "without prices" in result.output
    log = (data_dir / "processed" / "final_runs.jsonl").read_text()
    assert cli_market.MARKET_FINAL_KIND not in log  # a failed run is not logged


def test_missing_daily_file_is_explained(data_dir: Path) -> None:
    (data_dir / "processed" / "daily_A.parquet").unlink()
    result = runner.invoke(cli.app, ["evaluate", "market"])
    assert result.exit_code == 1 and "aggregate -m A" in result.output
