from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import requests
import responses

from fearindex.data import fred, gdelt, prices
from fearindex.data.cache import RawCache
from fearindex.data.pacing import Pacer, RetrySpec

FAST = RetrySpec(0.0, 2)


def no_wait() -> Pacer:
    return Pacer(0.0, lambda _: None)


# --- GDELT -------------------------------------------------------------------------------


def timeline(points: list[tuple[str, int, int]]) -> dict:
    data = [{"date": d, "value": v, "norm": n} for d, v, n in points]
    return {"timeline": [{"series": "Article Count", "data": data}]}


def test_month_params_cover_full_month() -> None:
    p = gdelt.month_params((2024, 2), "q", "timelinevolraw")
    assert p["startdatetime"] == "20240201000000"
    assert p["enddatetime"] == "20240229235959"  # leap year


def test_daily_share_keeps_omitted_days_missing_not_zero() -> None:
    frame = gdelt.parse_timeline(
        timeline([("20261001T000000Z", 10, 1000), ("20261003T000000Z", 5, 500)])
    )
    daily = gdelt.to_daily_share([frame], "2026-10-01", "2026-10-03")
    assert len(daily) == 3
    assert daily.loc[1, "missing"]
    assert pd.isna(daily.loc[1, "matches"])
    assert daily.loc[0, "share"] == pytest.approx(0.01)


def test_daily_share_with_no_data() -> None:
    daily = gdelt.to_daily_share([], "2026-10-01", "2026-10-02")
    assert daily["missing"].all()


@responses.activate
def test_fetch_months_reports_errors_and_parses_rest(tmp_path: Path) -> None:
    responses.get(gdelt.DOC_URL, body="Invalid query start date.", content_type="text/html")
    responses.get(gdelt.DOC_URL, json=timeline([("20170601T000000Z", 3, 300)]))
    with requests.Session() as s:
        frames, errors = gdelt.fetch_months(
            s, RawCache(tmp_path), [(2016, 12), (2017, 6)], "q", "timelinevolraw", no_wait(), FAST
        )
    assert len(frames) == 1
    assert errors[0].startswith("2016-12")


# --- FRED --------------------------------------------------------------------------------


def test_parse_observations_turns_dots_into_nan() -> None:
    body = {
        "observations": [
            {"date": "2020-01-01", "value": "1.5"},
            {"date": "2020-01-02", "value": "."},
        ]
    }
    frame = fred.parse_observations("VIXCLS", body)
    assert frame["value"].iloc[0] == 1.5
    assert pd.isna(frame["value"].iloc[1])
    assert list(frame.columns) == fred.COLUMNS


@responses.activate
def test_fetch_series_collects_errors_without_caching_them(tmp_path: Path) -> None:
    responses.get(fred.OBS_URL, json={"observations": [{"date": "2020-01-01", "value": "2"}]})
    responses.get(fred.OBS_URL, status=400, json={"error_message": "Bad series"})
    cache = RawCache(tmp_path)
    with requests.Session() as s:
        table, errors = fred.fetch_series(
            s, cache, "FREDSECRET", ["A", "BAD"], date(2020, 1, 1), date(2020, 1, 31), no_wait()
        )
    assert table["series_id"].unique().tolist() == ["A"]
    assert errors[0].startswith("BAD")
    for f in (tmp_path / "fred").rglob("*.json"):
        assert "FREDSECRET" not in f.read_text(encoding="utf-8")


# --- Prices ------------------------------------------------------------------------------


def fake_history(ticker: str, start: date, end: date) -> pd.DataFrame:
    idx = pd.DatetimeIndex(["2020-01-02", "2020-01-03"], tz="America/New_York", name="Date")
    return pd.DataFrame(
        {
            "Open": [1.0, 2.0],
            "High": [1.5, 2.5],
            "Low": [0.5, 1.5],
            "Close": [1.2, 2.2],
            "Adj Close": [1.1, 2.1],
            "Volume": [10, 20],
        },
        index=idx,
    )


def test_load_prices_writes_snapshot_once_and_reuses_it(tmp_path: Path) -> None:
    calls: list[str] = []

    def download(ticker: str, start: date, end: date) -> pd.DataFrame:
        calls.append(ticker)
        return fake_history(ticker, start, end)

    # end matches the fixture's last row (2020-01-03) so the staleness check passes
    args = (tmp_path, ["SPY", "^VIX"], date(2020, 1, 1), date(2020, 1, 3))
    table, first = prices.load_prices(*args, download=download)
    again, second = prices.load_prices(*args, download=download)
    assert calls == ["SPY", "^VIX"]  # downloaded once; second run served from the snapshot
    assert [r.status for r in first] == ["fetched", "fetched"]
    assert [r.status for r in second] == ["cached", "cached"]
    assert table["date"].dt.tz is None
    assert list(table.columns) == prices.COLUMNS
    assert (tmp_path / "prices" / "IDX_VIX_20200101_20200103.parquet").exists()
    pd.testing.assert_frame_equal(table, again)


def test_load_prices_reports_empty_download_as_error(tmp_path: Path) -> None:
    table, results = prices.load_prices(
        tmp_path,
        ["XLC"],
        date(2014, 1, 1),
        date(2014, 2, 1),
        download=lambda *_: pd.DataFrame(),
    )
    assert results[0].status == "error"
    assert "no price rows" in results[0].error
    assert table.empty
