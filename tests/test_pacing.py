from pathlib import Path

import requests
import responses

from fearindex.data.cache import RawCache
from fearindex.data.pacing import Pacer, RetrySpec, fetch_with_retry

URL = "https://example.test/api"


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_pacer_first_call_does_not_wait() -> None:
    fake = FakeClock()
    Pacer(10.0, fake.sleep, fake.clock).wait()
    assert fake.sleeps == []


def test_pacer_waits_only_the_remaining_interval() -> None:
    fake = FakeClock()
    pacer = Pacer(10.0, fake.sleep, fake.clock)
    pacer.wait()
    fake.now += 4.0
    pacer.wait()
    assert fake.sleeps == [6.0]


def test_pacer_no_wait_when_interval_already_elapsed() -> None:
    fake = FakeClock()
    pacer = Pacer(10.0, fake.sleep, fake.clock)
    pacer.wait()
    fake.now += 15.0
    pacer.wait()
    assert fake.sleeps == []


@responses.activate
def test_retry_backs_off_on_429_then_succeeds(tmp_path: Path) -> None:
    responses.get(URL, status=429, body="slow down")
    responses.get(URL, json={"ok": 1})
    fake = FakeClock()
    with requests.Session() as s:
        res = fetch_with_retry(
            s,
            RawCache(tmp_path),
            "x",
            URL,
            {},
            Pacer(1.0, fake.sleep, fake.clock),
            RetrySpec(backoff_s=30.0, max_attempts=3),
        )
    assert res.body == {"ok": 1}
    assert 30.0 in fake.sleeps


@responses.activate
def test_retry_recovers_from_dropped_connection(tmp_path: Path) -> None:
    responses.get(URL, body=requests.ConnectionError("Remote end closed connection"))
    responses.get(URL, json={"ok": 1})
    fake = FakeClock()
    with requests.Session() as s:
        res = fetch_with_retry(
            s,
            RawCache(tmp_path),
            "x",
            URL,
            {"api-key": "SECRET"},
            Pacer(1.0, fake.sleep, fake.clock),
            RetrySpec(backoff_s=30.0, max_attempts=3),
        )
    assert res.body == {"ok": 1}
    assert 30.0 in fake.sleeps
    logged = list((tmp_path / "x" / "_errors").glob("*.json"))
    assert len(logged) == 1
    assert "SECRET" not in logged[0].read_text(encoding="utf-8")


@responses.activate
def test_retry_gives_up_on_persistent_network_errors(tmp_path: Path) -> None:
    responses.get(URL, body=requests.Timeout("read timed out"))
    with requests.Session() as s:
        res = fetch_with_retry(
            s, RawCache(tmp_path), "x", URL, {}, Pacer(0.0, lambda _: None), RetrySpec(0.0, 2)
        )
    assert res.error.startswith("network error: Timeout")
    assert len(responses.calls) == 2


@responses.activate
def test_retry_does_not_retry_non_rate_limit_errors(tmp_path: Path) -> None:
    responses.get(URL, status=401, body="nope")
    with requests.Session() as s:
        res = fetch_with_retry(s, RawCache(tmp_path), "x", URL, {}, Pacer(0.0), RetrySpec(30.0, 3))
    assert "401" in res.error
    assert len(responses.calls) == 1


@responses.activate
def test_cache_hit_skips_pacing_and_network(tmp_path: Path) -> None:
    responses.get(URL, json={"ok": 1})
    cache = RawCache(tmp_path)
    fake = FakeClock()
    pacer = Pacer(10.0, fake.sleep, fake.clock)
    with requests.Session() as s:
        fetch_with_retry(s, cache, "x", URL, {}, pacer, RetrySpec(1.0, 1))
        second = fetch_with_retry(s, cache, "x", URL, {}, pacer, RetrySpec(1.0, 1))
    assert second.from_cache
    assert fake.sleeps == []
    assert len(responses.calls) == 1
