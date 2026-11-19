import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from fearindex import cli, cli_fetch
from fearindex.config import KEY_FIELDS, Settings
from fearindex.data import nyt

runner = CliRunner()


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in (f.upper() for f in KEY_FIELDS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NYT_KEY", "nyt-secret")
    monkeypatch.setenv("FRED_KEY", "fred-secret")
    monkeypatch.setattr(
        cli_fetch, "Settings", lambda: Settings(_env_file=None, data_dir=tmp_path / "data")
    )
    return tmp_path / "data"


def test_fetch_nyt_reports_counts_and_exit_code(data_dir: Path, monkeypatch) -> None:
    def fake_backfill(session, cache, key, months, pacer, retry, on_progress):
        assert key == "nyt-secret"
        assert cache.compress
        results = [nyt.MonthResult(m, "fetched", 5) for m in months]
        for r in results[:2]:
            on_progress(r)
        return nyt.BackfillReport(tuple(results))

    monkeypatch.setattr(cli_fetch.nyt, "backfill", fake_backfill)
    result = runner.invoke(cli.app, ["fetch", "nyt"])
    assert result.exit_code == 0, result.output
    assert "2015-01  fetched  5 docs" in result.output
    assert "'fetched': 142" in result.output
    assert "nyt-secret" not in result.output


def test_fetch_nyt_exits_nonzero_when_incomplete(data_dir: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        cli_fetch.nyt,
        "backfill",
        lambda *a, **k: nyt.BackfillReport((nyt.MonthResult((2015, 1), "pending"),)),
    )
    assert runner.invoke(cli.app, ["fetch", "nyt"]).exit_code == 1


def test_fetch_gdelt_writes_daily_share(data_dir: Path, monkeypatch) -> None:
    frame = pd.DataFrame(
        {"date": [pd.Timestamp("2017-01-02")], "matches": [3.0], "monitored": [300.0]}
    )
    monkeypatch.setattr(cli_fetch.gdelt, "fetch_months", lambda *a, **k: ([frame], []))
    result = runner.invoke(cli.app, ["fetch", "gdelt"])
    assert result.exit_code == 0, result.output
    daily = pd.read_parquet(data_dir / "interim" / "gdelt_attention.parquet")
    assert daily["date"].min() == pd.Timestamp("2017-01-01")
    assert daily["missing"].sum() == len(daily) - 1


def test_fetch_fred_reports_errors_with_nonzero_exit(data_dir: Path, monkeypatch) -> None:
    table = pd.DataFrame(
        {"series_id": ["VIXCLS"], "date": [pd.Timestamp("2020-01-01")], "value": [1.0]}
    )
    monkeypatch.setattr(cli_fetch.fred, "fetch_series", lambda *a, **k: (table, ["DTB3: HTTP 500"]))
    result = runner.invoke(cli.app, ["fetch", "fred"])
    assert result.exit_code == 1
    # all-or-nothing: a partial table is never written where downstream code would read it
    assert not (data_dir / "interim" / "fred.parquet").exists()


def test_fetch_prices_and_status(data_dir: Path, monkeypatch) -> None:
    from fearindex.data import prices

    def fake_load(raw_dir, tickers, start, end):
        assert end == date(2026, 11, 17)
        frame = pd.DataFrame(
            {c: [1.0] for c in prices.COLUMNS if c not in ("ticker", "date")}
        ).assign(ticker="SPY", date=pd.Timestamp("2020-01-02"))[prices.COLUMNS]
        return frame, [prices.PriceResult("SPY", "fetched", 1, "2020-01-02")]

    monkeypatch.setattr(cli_fetch.prices, "load_prices", fake_load)
    assert runner.invoke(cli.app, ["fetch", "prices"]).exit_code == 0
    status = runner.invoke(cli.app, ["fetch", "status"])
    assert status.exit_code == 0
    payload = json.loads(status.output)
    assert payload["nyt"]["months_total"] == 142
    assert "prices.parquet" in payload["interim_mb"]
