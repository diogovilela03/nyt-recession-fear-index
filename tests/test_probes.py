from pathlib import Path

import pytest
import requests
import responses

from fearindex import probes
from fearindex.data.cache import RawCache


def av_item(ts: str, source: str, relevance: str = "0.5") -> dict:
    return {
        "title": "t",
        "summary": "abcd",
        "time_published": ts,
        "source": source,
        "topics": [{"topic": "Economy - Macro", "relevance_score": relevance}],
    }


def test_api_error_detects_av_messages() -> None:
    assert probes.api_error({"Information": "rate limit"}) == "Information: rate limit"
    assert probes.api_error({"feed": []}) is None
    assert probes.api_error("text") is None


def test_summarise_av_feed() -> None:
    feed = [
        av_item("20220614T100000", "Reuters", "0.8"),
        av_item("20220613T090000", "CNBC", "0.4"),
        av_item("20220615T120000", "Reuters", "0.6"),
    ]
    summary = probes.summarise_av_feed(feed)
    assert summary["n_articles"] == 3
    assert summary["hit_cap"] is False
    assert summary["earliest"] == "20220613T090000"
    assert summary["latest"] == "20220615T120000"
    assert summary["top_sources"][0] == ("Reuters", 2)
    assert summary["macro_relevance_mean"] == 0.6
    assert summary["summary_len_mean"] == 4.0


def test_summarise_empty_feed() -> None:
    assert probes.summarise_av_feed([]) == {"n_articles": 0}


PREMIUM = {"Information": "Thank you! This is a premium endpoint. Subscribe..."}
BURST = {
    "Information": "Please consider spreading out your free API requests more sparingly "
    "(1 request per second). ... free key rate limit (25 requests per day)"
}
DAILY = {"Information": "Our standard API rate limit is 25 requests per day."}
OK_FEED = {"feed": [av_item("20240801T100000", "Reuters")]}


def no_sleep(_: float) -> None:
    return None


@pytest.mark.parametrize(
    ("body", "kind"),
    [(PREMIUM, "premium"), (BURST, "burst"), (DAILY, "daily_limit"), ({"Note": "x"}, "other")],
)
def test_classify_av_error(body: dict, kind: str) -> None:
    message = probes.api_error(body)
    assert message is not None
    assert probes.classify_av_error(message) == kind


@responses.activate
def test_av_call_retries_once_after_burst(tmp_path: Path) -> None:
    responses.get(probes.AV_URL, json=BURST)
    responses.get(probes.AV_URL, json=OK_FEED)
    with requests.Session() as session:
        result = probes.av_call(session, RawCache(tmp_path), {"q": 1, "apikey": "K"}, no_sleep)
    assert result["n_articles"] == 1
    assert len(responses.calls) == 2


@responses.activate
def test_av_call_errors_are_not_cached(tmp_path: Path) -> None:
    responses.get(probes.AV_URL, json=PREMIUM)
    responses.get(probes.AV_URL, json=OK_FEED)
    cache = RawCache(tmp_path)
    with requests.Session() as session:
        first = probes.av_call(session, cache, {"q": 1, "apikey": "K"}, no_sleep)
        second = probes.av_call(session, cache, {"q": 1, "apikey": "K"}, no_sleep)
    assert first["error_kind"] == "premium"
    assert second["n_articles"] == 1  # re-fetched, not served from a cached error
    assert len(list((tmp_path / "alphavantage" / "_errors").glob("*.json"))) == 1


@responses.activate
def test_probe_alphavantage_falls_back_when_limit_is_premium(tmp_path: Path) -> None:
    responses.get(probes.AV_URL, json=OK_FEED)
    responses.get(probes.AV_URL, json=PREMIUM)
    responses.get(probes.AV_URL, json=OK_FEED)
    with requests.Session() as session:
        result = probes.probe_alphavantage(session, RawCache(tmp_path), "KEY", no_sleep)
    assert result["baseline"]["n_articles"] == 1
    assert result["week_2024_08_limit1000"]["error_kind"] == "premium"
    assert result["week_2024_08_default_limit"]["n_articles"] == 1
    assert "week_2022_06_limit1000" not in result


@responses.activate
def test_probe_alphavantage_goes_to_2022_when_limit_is_free(tmp_path: Path) -> None:
    for _ in range(3):
        responses.get(probes.AV_URL, json=OK_FEED)
    with requests.Session() as session:
        result = probes.probe_alphavantage(session, RawCache(tmp_path), "KEY", no_sleep)
    assert set(result) == {"baseline", "week_2024_08_limit1000", "week_2022_06_limit1000"}


@responses.activate
def test_probe_alphavantage_stops_on_daily_limit(tmp_path: Path) -> None:
    responses.get(probes.AV_URL, json=DAILY)
    with requests.Session() as session:
        result = probes.probe_alphavantage(session, RawCache(tmp_path), "KEY", no_sleep)
    assert "daily limit reached" in result["stopped"]
    assert len(responses.calls) == 1


@responses.activate
def test_probe_newsapi_reports_window_errors(tmp_path: Path) -> None:
    responses.get(
        probes.NEWSAPI_URL,
        json={"status": "ok", "totalResults": 2, "articles": [{"content": "x" * 200}]},
    )
    responses.get(
        probes.NEWSAPI_URL,
        json={"status": "error", "message": "too far in the past"},
        status=426,
    )
    with requests.Session() as session:
        result = probes.probe_newsapi(session, RawCache(tmp_path), "KEY")
    assert result["within_30d"]["content_len_max"] == 200
    assert result["beyond_30d"]["status"] == "error"


@responses.activate
def test_probe_fred_reads_metadata_and_first_observation(tmp_path: Path) -> None:
    responses.get(
        probes.FRED_SERIES_URL,
        json={
            "seriess": [
                {
                    "observation_start": "1990-01-02",
                    "observation_end": "2026-11-17",
                    "frequency_short": "D",
                    "title": "VIX",
                }
            ]
        },
    )
    responses.get(probes.FRED_OBS_URL, json={"observations": [{"date": "2023-11-17"}]})
    with requests.Session() as session:
        result = probes.probe_fred(session, RawCache(tmp_path), "KEY")
    vix = result["VIXCLS"]
    assert vix["meta_start"] == "1990-01-02"
    assert vix["first_served"] == "2023-11-17"
    assert set(result) == set(probes.FRED_SERIES)


@responses.activate
def test_probe_streetstats_describes_shapes(tmp_path: Path) -> None:
    base = probes.STREETSTATS_BASE
    responses.get(
        base + "/robots.txt", body="User-agent: *\nDisallow: /api", content_type="text/plain"
    )
    responses.get(base + "/api/daily/treasuries", json=[{"date": "2026-11-17"}])
    responses.get(base + "/api/daily/index/latest", json={"value": 1})
    responses.get(base + "/api/rates/corporates/summary", json={"ig": 1, "hy": 2})
    with requests.Session() as session:
        result = probes.probe_streetstats(session, RawCache(tmp_path))
    assert "Disallow" in result["/robots.txt"]["shape"]["preview"]
    assert result["/api/daily/treasuries"]["shape"]["type"] == "list"
    assert result["/api/rates/corporates/summary"]["shape"]["keys"] == ["hy", "ig"]
