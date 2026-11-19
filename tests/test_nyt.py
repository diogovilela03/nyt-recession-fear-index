from datetime import date
from pathlib import Path

import pytest
import requests
import responses

from fearindex.data import nyt
from fearindex.data.cache import RawCache
from fearindex.data.pacing import Pacer, RetrySpec

FAST = RetrySpec(backoff_s=0.0, max_attempts=2)
MONTHS = [(2015, 1), (2015, 2), (2015, 3)]


def body(n: int) -> dict:
    return {"response": {"docs": [{"_id": f"nyt://{i}"} for i in range(n)]}}


def pacer() -> Pacer:
    return Pacer(0.0, lambda _: None)


def test_month_range_inclusive_across_year_end() -> None:
    months = nyt.month_range(date(2015, 11, 15), date(2016, 2, 1))
    assert months == [(2015, 11), (2015, 12), (2016, 1), (2016, 2)]
    assert len(nyt.month_range(date(2015, 1, 1), date(2026, 10, 31))) == 142


def test_month_range_rejects_reversed_window() -> None:
    with pytest.raises(ValueError, match="after"):
        nyt.month_range(date(2016, 1, 1), date(2015, 1, 1))


@pytest.mark.parametrize("payload", [{"fault": "x"}, {"response": {}}, "html", {"response": []}])
def test_nyt_error_flags_unexpected_shapes(payload: object) -> None:
    assert "unexpected payload" in nyt.nyt_error(200, payload)


@responses.activate
def test_backfill_fetches_then_resumes_from_cache(tmp_path: Path) -> None:
    for m in MONTHS:
        responses.get(nyt.archive_url(m), json=body(3))
    cache = RawCache(tmp_path, compress=True)
    with requests.Session() as s:
        first = nyt.backfill(s, cache, "KEY", MONTHS[:2], pacer(), FAST)
        second = nyt.backfill(s, cache, "KEY", MONTHS, pacer(), FAST)
    assert first.count("fetched") == 2
    assert second.count("cached") == 2
    assert second.count("fetched") == 1
    assert second.complete
    assert len(responses.calls) == 3  # nothing fetched twice


@responses.activate
def test_backfill_does_not_cache_bad_payload_and_continues(tmp_path: Path) -> None:
    responses.get(nyt.archive_url(MONTHS[0]), json={"fault": "maintenance"})
    responses.get(nyt.archive_url(MONTHS[1]), json=body(1))
    responses.get(nyt.archive_url(MONTHS[2]), json=body(1))
    cache = RawCache(tmp_path, compress=True)
    with requests.Session() as s:
        report = nyt.backfill(s, cache, "KEY", MONTHS, pacer(), FAST)
    assert report.results[0].status == "error"
    assert report.count("fetched") == 2
    assert not report.complete
    assert not cache.has(nyt.SOURCE, nyt.archive_url(MONTHS[0]), {})


@responses.activate
def test_backfill_stops_on_persistent_429_and_marks_pending(tmp_path: Path) -> None:
    responses.get(nyt.archive_url(MONTHS[0]), json=body(2))
    responses.get(nyt.archive_url(MONTHS[1]), status=429, body="quota")
    progress: list[str] = []
    with requests.Session() as s:
        report = nyt.backfill(
            s, RawCache(tmp_path), "KEY", MONTHS, pacer(), FAST, lambda r: progress.append(r.label)
        )
    assert [r.status for r in report.results] == ["fetched", "error", "pending"]
    assert progress == ["2015-01", "2015-02"]


@responses.activate
def test_status_reports_cached_and_missing_without_network(tmp_path: Path) -> None:
    responses.get(nyt.archive_url(MONTHS[0]), json=body(5))
    cache = RawCache(tmp_path, compress=True)
    with requests.Session() as s:
        nyt.backfill(s, cache, "SECRET", MONTHS[:1], pacer(), FAST)
    state = nyt.status(cache, MONTHS)
    assert state["months_cached"] == 1
    assert state["missing"] == ["2015-02", "2015-03"]
    assert state["disk_mb"] >= 0
    raw = next((tmp_path / "nyt").glob("*.json.gz")).read_bytes()
    assert b"SECRET" not in raw
