from pathlib import Path

import requests
import responses

from fearindex import news_probes as np_
from fearindex.data.cache import RawCache


def nyt_doc(desk: str, day: str, subjects: tuple[str, ...] = (), abstract: str = "abc") -> dict:
    return {
        "abstract": abstract,
        "lead_paragraph": "",
        "pub_date": f"{day}T10:00:00+0000",
        "news_desk": desk,
        "section_name": "Business Day",
        "type_of_material": "News",
        "keywords": [{"name": "subject", "value": s} for s in subjects],
    }


def no_sleep(_: float) -> None:
    return None


def test_summarise_nyt_docs_counts_macro_subjects_and_fields() -> None:
    docs = [
        nyt_doc("Business", "2015-01-02", ("Recession and Depression",)),
        nyt_doc("Business", "2015-01-02", ("Baseball",)),
        nyt_doc("Sports", "2015-01-03", abstract=""),
    ]
    s = np_.summarise_nyt_docs(docs)
    assert s["n_docs"] == 3
    assert s["n_days"] == 2
    assert s["n_macro_subject"] == 1
    assert s["macro_subject_per_day"] == 0.5
    assert s["news_desk"][0] == ("Business", 2)
    assert s["share_with_abstract"] == round(2 / 3, 3)
    assert s["share_with_lead_paragraph"] == 0.0


def test_summarise_nyt_matches_capitalised_subject_schema() -> None:
    doc = nyt_doc("Business", "2026-10-02")
    doc["keywords"] = [{"name": "Subject", "value": "United States Economy", "rank": 1}]
    assert np_.summarise_nyt_docs([doc])["n_macro_subject"] == 1


def test_summarise_nyt_tolerates_null_keywords() -> None:
    doc = {**nyt_doc("Business", "2015-01-02"), "keywords": None, "news_desk": None}
    s = np_.summarise_nyt_docs([doc])
    assert s["n_macro_subject"] == 0
    assert s["news_desk"] == [("?", 1)]


def test_summarise_nyt_empty() -> None:
    assert np_.summarise_nyt_docs([]) == {"n_docs": 0}


@responses.activate
def test_probe_nyt_fetches_each_month_and_never_caches_key(tmp_path: Path) -> None:
    for year, month in np_.NYT_MONTHS:
        responses.get(
            np_.NYT_ARCHIVE_URL.format(year=year, month=month),
            json={"response": {"docs": [nyt_doc("Business", f"{year}-{month:02d}-01")]}},
        )
    with requests.Session() as session:
        result = np_.probe_nyt(session, RawCache(tmp_path), "NYTSECRET", no_sleep)
    assert result["2015-01"]["n_docs"] == 1
    assert result["2026-10"]["response_mb"] >= 0
    for f in (tmp_path / "nyt").glob("*.json"):
        assert "NYTSECRET" not in f.read_text(encoding="utf-8")


@responses.activate
def test_probe_nyt_reports_http_error(tmp_path: Path) -> None:
    for year, month in np_.NYT_MONTHS:
        responses.get(np_.NYT_ARCHIVE_URL.format(year=year, month=month), status=401, json={})
    with requests.Session() as session:
        result = np_.probe_nyt(session, RawCache(tmp_path), "K", no_sleep)
    assert "401" in result["2015-01"]["error"]


@responses.activate
def test_probe_nyt_handles_non_json_body(tmp_path: Path) -> None:
    for year, month in np_.NYT_MONTHS:
        responses.get(
            np_.NYT_ARCHIVE_URL.format(year=year, month=month),
            body="<html>maintenance</html>",
            content_type="text/html",
        )
    with requests.Session() as session:
        result = np_.probe_nyt(session, RawCache(tmp_path), "K", no_sleep)
    assert result["2015-01"]["n_docs"] == 0


GDELT_BODY = {
    "timeline": [
        {
            "series": "Article Count",
            "data": [
                {"date": "20261001T000000Z", "value": 10, "norm": 1000},
                {"date": "20261002T000000Z", "value": 30, "norm": 3000},
            ],
        }
    ]
}


def test_gdelt_error_flags_plain_text_and_http_errors() -> None:
    assert "non-JSON" in np_.gdelt_error(200, "Timespan is too large")
    assert "HTTP 429" in np_.gdelt_error(429, {})
    assert np_.gdelt_error(200, GDELT_BODY) is None


def test_summarise_gdelt_timeline() -> None:
    s = np_.summarise_gdelt_timeline(GDELT_BODY)["series"][0]
    assert s["n_points"] == 2
    assert s["first"] == "20261001T000000Z"
    assert s["value_sum"] == 40
    assert s["value_mean"] == 20
    assert s["norm_mean"] == 2000


@responses.activate
def test_probe_gdelt_records_errors_and_successes(tmp_path: Path) -> None:
    responses.get(np_.GDELT_DOC_URL, body="Invalid date range", content_type="text/html")
    responses.get(np_.GDELT_DOC_URL, json=GDELT_BODY)
    with requests.Session() as session:
        result = np_.probe_gdelt(session, RawCache(tmp_path), no_sleep)
    assert "non-JSON" in result["2015-01_volraw"]["error"]
    assert result["2026-10_tone"]["series"][0]["n_points"] == 2
    assert len(list((tmp_path / "gdelt" / "_errors").glob("*.json"))) == 1


@responses.activate
def test_probe_gdelt_retries_after_rate_limit(tmp_path: Path) -> None:
    responses.get(np_.GDELT_DOC_URL, status=429, body="Please limit requests")
    responses.get(np_.GDELT_DOC_URL, json=GDELT_BODY)
    sleeps: list[float] = []
    with requests.Session() as session:
        result = np_.probe_gdelt(session, RawCache(tmp_path), sleeps.append)
    assert result["2015-01_volraw"]["series"][0]["value_sum"] == 40
    assert np_.GDELT_BACKOFF_S in sleeps


@responses.activate
def test_probe_gdelt_gives_up_after_max_attempts(tmp_path: Path) -> None:
    responses.get(np_.GDELT_DOC_URL, status=429, body="Please limit requests")
    with requests.Session() as session:
        result = np_.probe_gdelt(session, RawCache(tmp_path), no_sleep)
    assert all("HTTP 429" in v["error"] for v in result.values())
    assert len(responses.calls) == len(np_.GDELT_WINDOWS) * np_.GDELT_MAX_ATTEMPTS


def test_summary_contains_no_article_text() -> None:
    secret_text = "UNIQUE-ABSTRACT-TEXT-THAT-MUST-NOT-LEAK"
    doc = {**nyt_doc("Business", "2015-01-02"), "abstract": secret_text}
    assert secret_text not in repr(np_.summarise_nyt_docs([doc]))
