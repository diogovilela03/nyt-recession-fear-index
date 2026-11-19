"""NYT Article Search client: paging, cache resume, hit-count check, stop on auth errors."""

from datetime import date
from pathlib import Path

import pytest
import requests
import responses
from typer.testing import CliRunner

from fearindex import cli, cli_fetch
from fearindex.config import KEY_FIELDS, Settings
from fearindex.data import nyt_search
from fearindex.data.cache import RawCache
from fearindex.data.pacing import Pacer, RetrySpec

DAY = date(2026, 1, 8)
FAST = RetrySpec(0.0, 2)


def no_wait() -> Pacer:
    return Pacer(0.0, lambda _: None)


def page(ids: range, hits: int) -> dict:
    docs = [{"_id": f"nyt://article/{i}", "pub_date": "2026-01-08T14:00:00Z"} for i in ids]
    return {"status": "OK", "response": {"docs": docs, "metadata": {"hits": hits, "offset": 0}}}


def test_day_params_query_one_day_oldest_first() -> None:
    assert nyt_search.day_params(DAY, 3) == {
        "begin_date": "20260108",
        "end_date": "20260108",
        "page": 3,
        "sort": "oldest",
    }


def test_query_days_extend_each_window_by_one_utc_day() -> None:
    windows = [(date(2026, 1, 6), date(2026, 1, 6)), (date(2026, 1, 7), date(2026, 1, 9))]
    assert nyt_search.query_days(windows) == [date(2026, 1, d) for d in range(6, 11)]


@responses.activate
def test_fetch_day_pages_until_hits_and_resumes_from_cache(tmp_path: Path) -> None:
    responses.get(nyt_search.SEARCH_URL, json=page(range(10), 12))
    responses.get(nyt_search.SEARCH_URL, json=page(range(10, 12), 12))
    cache = RawCache(tmp_path, compress=True)
    with requests.Session() as s:
        first = nyt_search.fetch_day(s, cache, "K", DAY, no_wait(), FAST)
        again = nyt_search.fetch_day(s, cache, "K", DAY, no_wait(), FAST)
    assert first.status == "ok" and len(first.docs) == 12
    assert again.docs == first.docs
    assert len(responses.calls) == 2  # second run served entirely from the cache
    assert len(nyt_search.cached_day_docs(cache, DAY)) == 12
    for f in tmp_path.rglob("*.json.gz"):
        assert b"K" not in f.name.encode()


@responses.activate
def test_fetch_day_rejects_pages_that_do_not_add_up(tmp_path: Path) -> None:
    responses.get(nyt_search.SEARCH_URL, json=page(range(10), 11))
    responses.get(nyt_search.SEARCH_URL, json=page(range(5), 11))  # repeats, nothing new
    with requests.Session() as s:
        result = nyt_search.fetch_day(s, RawCache(tmp_path), "K", DAY, no_wait(), FAST)
    assert result.status == "error"
    assert "metadata says 11" in result.error


@responses.activate
def test_bad_payload_is_an_error_and_not_cached(tmp_path: Path) -> None:
    responses.get(nyt_search.SEARCH_URL, json={"response": {"docs": []}})  # no metadata
    cache = RawCache(tmp_path)
    with requests.Session() as s:
        result = nyt_search.fetch_day(s, cache, "K", DAY, no_wait(), FAST)
    assert result.status == "error" and "unexpected payload" in result.error
    assert nyt_search.cached_day_docs(cache, DAY) is None


@responses.activate
def test_backfill_stops_on_401_and_marks_rest_pending(tmp_path: Path) -> None:
    responses.get(nyt_search.SEARCH_URL, status=401, json={"fault": "Invalid ApiKey"})
    days = [date(2026, 1, 8), date(2026, 1, 9), date(2026, 1, 10)]
    with requests.Session() as s:
        results = nyt_search.backfill_days(s, RawCache(tmp_path), "BAD", days, no_wait(), FAST)
    assert [r.status for r in results] == ["error", "pending", "pending"]
    assert len(responses.calls) == 1


def test_too_many_hits_for_one_query_is_an_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(nyt_search, "MAX_PAGE", 0)
    with responses.RequestsMock() as rsps:
        rsps.get(nyt_search.SEARCH_URL, json=page(range(10), 25))
        with requests.Session() as s:
            result = nyt_search.fetch_day(s, RawCache(tmp_path), "K", DAY, no_wait(), FAST)
    assert "exceed the page limit" in result.error


runner = CliRunner()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in (f.upper() for f in KEY_FIELDS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NYT_KEY", "nyt-secret")
    monkeypatch.setattr(
        cli_fetch, "Settings", lambda: Settings(_env_file=None, data_dir=tmp_path / "data")
    )
    return tmp_path


@pytest.mark.parametrize(("status", "exit_code"), [("ok", 0), ("error", 1)])
def test_cli_fetch_nyt_search(env, monkeypatch, status, exit_code) -> None:
    seen: list[date] = []

    def fake(session, cache, key, days, pacer, retry, on_progress):
        assert key == "nyt-secret"
        seen.extend(days)
        results = [
            nyt_search.DayResult(d, status, error=None if status == "ok" else "x") for d in days
        ]
        for r in results:
            on_progress(r)
        return results

    monkeypatch.setattr(cli_fetch.nyt_search, "backfill_days", fake)
    result = runner.invoke(cli.app, ["fetch", "nyt-search"])
    assert result.exit_code == exit_code, result.output
    assert seen[0] == date(2026, 1, 6) and seen[-1] == date(
        2026, 2, 1
    )  # overlap + fill, +1 UTC day
    assert "nyt-secret" not in result.output
