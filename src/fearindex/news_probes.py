"""Revision-1 probe: NYT Archive (index source).

Measures density by desk/section, field availability, keyword coverage, timestamp format and
response size, so Phase 1 can be sized before any backfill. (The Guardian probe was removed in
revision 2: its terms forbid ML use and text mining — see docs/PROBES.md.)
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import requests

from fearindex.data.cache import RawCache
from fearindex.data.http import FetchResult, cached_get

NYT_ARCHIVE_URL = "https://api.nytimes.com/svc/archive/v1/{year}/{month}.json"
NYT_MIN_INTERVAL_S = 12.5  # documented limit: 5 requests/minute
NYT_MONTHS = ((2015, 1), (2026, 10))  # start of history vs latest month: density drift

# NYT subject keywords used later to enrich the gold-set sample (PLAN 1.5).
NYT_MACRO_SUBJECTS = frozenset(
    {
        "Recession and Depression",
        "Economic Conditions and Trends",
        "United States Economy",
        "Unemployment",
        "Labor and Jobs",
        "Inflation (Economics)",
        "Interest Rates",
        "Stocks and Bonds",
        "Gross Domestic Product",
    }
)

Sleep = Callable[[float], None]


def _mean_len(values: list[str]) -> float:
    return round(sum(len(v) for v in values) / len(values), 1) if values else 0.0


def _subjects(doc: dict[str, Any]) -> set[str]:
    # NYT sometimes sends "keywords": null, and renamed "subject" -> "Subject" by 2026.
    keywords = doc.get("keywords") or []
    return {k.get("value", "") for k in keywords if str(k.get("name", "")).lower() == "subject"}


def summarise_nyt_docs(docs: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts by desk/section/type, field coverage, macro-keyword share, timestamp example.

    Returns counts and metadata only — never article text — so the summary is safe to keep.
    """
    if not docs:
        return {"n_docs": 0}
    abstracts = [d.get("abstract") or "" for d in docs]
    leads = [d.get("lead_paragraph") or "" for d in docs]
    days = {(d.get("pub_date") or "")[:10] for d in docs}
    macro = [d for d in docs if _subjects(d) & NYT_MACRO_SUBJECTS]
    return {
        "n_docs": len(docs),
        "n_days": len(days),
        "pub_date_example": docs[0].get("pub_date"),
        "fields": sorted(docs[0].keys()),
        "news_desk": Counter(d.get("news_desk") or "?" for d in docs).most_common(30),
        "section_name": Counter(d.get("section_name") or "?" for d in docs).most_common(30),
        "type_of_material": Counter(d.get("type_of_material") or "?" for d in docs).most_common(12),
        "share_with_abstract": round(sum(bool(a) for a in abstracts) / len(docs), 3),
        "share_with_lead_paragraph": round(sum(bool(lp) for lp in leads) / len(docs), 3),
        "abstract_len_mean": _mean_len([a for a in abstracts if a]),
        "n_macro_subject": len(macro),
        "macro_subject_per_day": round(len(macro) / max(len(days), 1), 1),
        "macro_by_desk": Counter(d.get("news_desk") or "?" for d in macro).most_common(15),
    }


GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_MIN_INTERVAL_S = 10.0  # documented 1 per 5 s, but 6 s still drew 429s in practice
GDELT_BACKOFF_S = 30.0
GDELT_MAX_ATTEMPTS = 3
GDELT_QUERY = '(recession OR "economic slowdown") sourcecountry:US sourcelang:english'
# (label, mode, start, end): pre-2017 (expected to fail), 2017, latest month, plus a tone check.
GDELT_WINDOWS = (
    ("2015-01_volraw", "timelinevolraw", "20150101000000", "20150131235959"),
    ("2017-06_volraw", "timelinevolraw", "20170601000000", "20170630235959"),
    ("2026-10_volraw", "timelinevolraw", "20261001000000", "20261031235959"),
    ("2026-10_tone", "timelinetone", "20261001000000", "20261031235959"),
)


def gdelt_error(status_code: int, body: Any) -> str | None:
    """GDELT returns errors as plain text with HTTP 200; anything that isn't JSON is an error."""
    if status_code >= 400:
        return f"HTTP {status_code}: {str(body)[:300]}"
    if not isinstance(body, dict):
        return f"non-JSON response: {str(body)[:300]}"
    return None


def summarise_gdelt_timeline(body: dict[str, Any]) -> dict[str, Any]:
    """Points, date span and totals per series (counts and tone only — no article content)."""
    series = []
    for s in body.get("timeline") or []:
        data = s.get("data") or []
        values = [float(p.get("value", 0)) for p in data]
        norms = [float(p["norm"]) for p in data if "norm" in p]
        series.append(
            {
                "series": s.get("series"),
                "n_points": len(data),
                "first": data[0].get("date") if data else None,
                "last": data[-1].get("date") if data else None,
                "value_sum": round(sum(values), 2),
                "value_mean": round(sum(values) / len(values), 3) if values else None,
                "norm_mean": round(sum(norms) / len(norms), 1) if norms else None,
            }
        )
    return {"series": series}


def probe_gdelt(
    session: requests.Session, cache: RawCache, sleep: Sleep = time.sleep
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for label, mode, start, end in GDELT_WINDOWS:
        params = {
            "query": GDELT_QUERY,
            "mode": mode,
            "format": "json",
            "startdatetime": start,
            "enddatetime": end,
        }
        res = _gdelt_get(session, cache, params, sleep)
        results[label] = {"error": res.error} if res.error else summarise_gdelt_timeline(res.body)
    return results


def _gdelt_get(
    session: requests.Session, cache: RawCache, params: dict[str, Any], sleep: Sleep
) -> FetchResult:
    """Paced GET with backoff on HTTP 429 (rate limit); other errors return immediately."""
    for attempt in range(GDELT_MAX_ATTEMPTS):
        res = cached_get(session, cache, "gdelt", GDELT_DOC_URL, params, detect_error=gdelt_error)
        if not res.from_cache:
            sleep(GDELT_MIN_INTERVAL_S)
        if res.status_code != 429 or attempt == GDELT_MAX_ATTEMPTS - 1:
            return res
        sleep(GDELT_BACKOFF_S)
    return res  # pragma: no cover


def _docs(body: Any) -> list[dict[str, Any]]:
    if not isinstance(body, dict):
        return []
    return (body.get("response") or {}).get("docs") or []


def probe_nyt(
    session: requests.Session, cache: RawCache, key: str, sleep: Sleep = time.sleep
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for year, month in NYT_MONTHS:
        url = NYT_ARCHIVE_URL.format(year=year, month=month)
        res = cached_get(session, cache, "nyt", url, {"api-key": key})
        if not res.from_cache:
            sleep(NYT_MIN_INTERVAL_S)
        label = f"{year}-{month:02d}"
        if res.error:
            results[label] = {"error": res.error}
            continue
        size_mb = round(len(json.dumps(res.body)) / 1e6, 1)
        results[label] = {**summarise_nyt_docs(_docs(res.body)), "response_mb": size_mb}
    return results
