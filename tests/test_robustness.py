"""Regression tests for the Phase 1 code-review findings (secrets, cache integrity, edge cases)."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import requests
import responses

from fearindex import cli, cli_fetch
from fearindex.data import fred, gdelt, nyt, prices
from fearindex.data.cache import CacheCorruptError, RawCache, scrub, secret_values
from fearindex.data.http import cached_get
from fearindex.data.pacing import Pacer, RetrySpec

URL = "https://api.example.test/v1/1.json"
KEY = "Sup3r/Secret+Key"
FAST = RetrySpec(0.0, 3)


def no_wait() -> Pacer:
    return Pacer(0.0, lambda _: None)


# --- H1: secrets never reach error messages, logs, or tracebacks --------------------------


def test_scrub_handles_nested_values_and_url_encoding() -> None:
    secrets = secret_values({"api-key": KEY, "q": "x"})
    assert "Sup3r%2FSecret%2BKey" in secrets
    dirty = {"msg": "url?api-key=Sup3r%2FSecret%2BKey", "items": [KEY, 3]}
    assert scrub(dirty, secrets) == {"msg": "url?api-key=***", "items": ["***", 3]}
    assert scrub("nothing", ()) == "nothing"


@responses.activate
def test_network_error_message_and_log_never_contain_key(tmp_path: Path) -> None:
    leaky = requests.ConnectionError(f"Max retries exceeded with url: {URL}?api-key={KEY}")
    responses.get(URL, body=leaky)
    with requests.Session() as s:
        res = cached_get(s, RawCache(tmp_path), "nyt", URL, {"api-key": KEY})
    assert res.error is not None
    assert KEY not in res.error
    assert "***" in res.error
    for f in (tmp_path / "nyt" / "_errors").glob("*.json"):
        assert KEY not in f.read_text(encoding="utf-8")


@responses.activate
def test_error_body_echoing_key_is_scrubbed(tmp_path: Path) -> None:
    responses.get(URL, status=401, json={"fault": f"invalid key {KEY}"})
    with requests.Session() as s:
        res = cached_get(s, RawCache(tmp_path), "nyt", URL, {"api-key": KEY})
    assert KEY not in str(res.body) and KEY not in res.error
    log = next((tmp_path / "nyt" / "_errors").glob("*.json")).read_text(encoding="utf-8")
    assert KEY not in log


def test_typer_apps_never_print_locals() -> None:
    for typer_app in (cli.app, cli.probe_app, cli_fetch.fetch_app):
        assert typer_app.pretty_exceptions_show_locals is False


# --- H3/H4: invalid or corrupt cache entries are reported, never served ----------------


@responses.activate
def test_invalid_cached_entry_is_reported_with_path_and_not_refetched(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    url = nyt.archive_url((2015, 1))
    cache.put(nyt.SOURCE, url, {}, 200, {"fault": "maintenance"})  # e.g. written by old code
    with requests.Session() as s:
        result = nyt.fetch_month(s, cache, "K", (2015, 1), no_wait(), FAST)
    assert result.status == "error"
    assert "invalid cached entry" in result.error
    assert len(responses.calls) == 0  # neither served nor silently re-fetched


def test_truncated_gzip_raises_clear_corruption_error(tmp_path: Path) -> None:
    cache = RawCache(tmp_path, compress=True)
    path = cache.put("nyt", URL, {}, 200, {"response": {"docs": []}})
    path.write_bytes(path.read_bytes()[:10])
    with pytest.raises(CacheCorruptError, match=path.name):
        cache.get("nyt", URL, {})


# --- M2: NYT stops on a bad key instead of burning 142 paced calls ----------------------


@responses.activate
def test_backfill_stops_on_401(tmp_path: Path) -> None:
    months = [(2015, 1), (2015, 2), (2015, 3)]
    responses.get(nyt.archive_url(months[0]), status=401, json={"fault": "Invalid ApiKey"})
    with requests.Session() as s:
        report = nyt.backfill(s, RawCache(tmp_path), "BAD", months, no_wait(), FAST)
    assert [r.status for r in report.results] == ["error", "pending", "pending"]
    assert report.results[0].http_status == 401
    assert len(responses.calls) == 1


# --- M3/M4: GDELT edge cases -----------------------------------------------------------


def tl(points: list[dict]) -> dict:
    return {"timeline": [{"series": "Article Count", "data": points}]}


@responses.activate
def test_gdelt_http200_rate_limit_text_is_retried(tmp_path: Path) -> None:
    responses.get(gdelt.DOC_URL, body="Please limit requests to one every 5 seconds", status=200)
    responses.get(gdelt.DOC_URL, json=tl([{"date": "20170101T000000Z", "value": 1, "norm": 10}]))
    with requests.Session() as s:
        frames, errors = gdelt.fetch_months(
            s, RawCache(tmp_path), [(2017, 1)], "q", "timelinevolraw", no_wait(), FAST
        )
    assert errors == []
    assert len(frames) == 1


def test_gdelt_empty_timeline_is_an_error() -> None:
    assert "empty timeline" in gdelt.gdelt_error(200, {})
    assert "empty timeline" in gdelt.gdelt_error(200, tl([]))


def test_gdelt_absent_value_is_nan_and_zero_norm_is_not_inf() -> None:
    frame = gdelt.parse_timeline(
        tl(
            [
                {"date": "20170101T000000Z", "norm": 10},
                {"date": "20170102T000000Z", "value": 2, "norm": 0},
            ]
        )
    )
    assert pd.isna(frame.loc[0, "matches"])
    daily = gdelt.to_daily_share([frame], "2017-01-01", "2017-01-02")
    assert daily["share"].isna().all()


@responses.activate
def test_gdelt_sub_daily_points_are_reported_not_collapsed(tmp_path: Path) -> None:
    points = [
        {"date": "20170101T000000Z", "value": 1, "norm": 5},
        {"date": "20170101T001500Z", "value": 2, "norm": 5},
    ]
    responses.get(gdelt.DOC_URL, json=tl(points))
    with requests.Session() as s:
        frames, errors = gdelt.fetch_months(
            s, RawCache(tmp_path), [(2017, 1)], "q", "timelinevolraw", no_wait(), FAST
        )
    assert frames == []
    assert "not one point per day" in errors[0]


# --- FRED -------------------------------------------------------------------------------


def test_fred_rejects_garbage_values_but_accepts_dots() -> None:
    ok = {"observations": [{"date": "2020-01-01", "value": "."}]}
    assert pd.isna(fred.parse_observations("X", ok)["value"].iloc[0])
    bad = {"observations": [{"date": "2020-01-01", "value": "N/A"}]}
    with pytest.raises(fred.FredValueError, match="N/A"):
        fred.parse_observations("X", bad)


def test_fred_empty_observations_is_an_error() -> None:
    assert "no observations" in fred.fred_error(200, {"observations": []})


# --- M5: price sanity checks ------------------------------------------------------------


def frame_with(closes: list[float], last: str) -> pd.DataFrame:
    dates = pd.date_range(end=last, periods=len(closes), freq="B")
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Adj Close": closes,
            "Volume": [1] * len(closes),
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


@pytest.mark.parametrize(
    ("closes", "last", "message"),
    [([1.0, float("nan")], "2020-01-31", "missing close"), ([1.0, 2.0], "2020-01-10", "ends")],
)
def test_price_snapshot_rejected_when_unsound(tmp_path, closes, last, message) -> None:
    _, results = prices.load_prices(
        tmp_path,
        ["SPY"],
        date(2020, 1, 1),
        date(2020, 1, 31),
        download=lambda *_: frame_with(closes, last),
    )
    assert results[0].status == "error"
    assert message in results[0].error
    assert not list((tmp_path / "prices").glob("*.parquet"))  # nothing frozen


def test_cached_bad_snapshot_is_reported_not_served(tmp_path: Path) -> None:
    good = lambda *_: frame_with([1.0, 2.0], "2020-01-31")  # noqa: E731
    prices.load_prices(tmp_path, ["SPY"], date(2020, 1, 1), date(2020, 1, 31), download=good)
    _, results = prices.load_prices(
        tmp_path, ["SPY"], date(2020, 1, 1), date(2020, 3, 31), download=good
    )  # different end -> different snapshot name, so it downloads again and is stale
    assert results[0].status == "error"
