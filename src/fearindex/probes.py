"""Phase 0 feasibility probes: measure API limits, history and density before committing.

Each probe makes a small, fixed number of calls, caches every raw response, and returns a
summary dict (no secrets). Results are written to data/probes/<name>.json.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import requests

from fearindex.data.cache import RawCache
from fearindex.data.http import cached_get, http_error

AV_URL = "https://www.alphavantage.co/query"
NEWSAPI_URL = "https://newsapi.org/v2/everything"
FRED_SERIES_URL = "https://api.stlouisfed.org/fred/series"
FRED_OBS_URL = "https://api.stlouisfed.org/fred/series/observations"
STREETSTATS_BASE = "https://streetstats.finance"

AV_CAP = 1000
AV_ERROR_KEYS = ("Information", "Note", "Error Message")
AV_MIN_INTERVAL_S = 1.5  # free key: max 1 request/second burst
AV_BURST_BACKOFF_S = 5.0

FRED_SERIES = (
    "VIXCLS",
    "T10Y3M",
    "T10Y2Y",
    "BAA10Y",
    "BAMLH0A0HYM2",
    "USEPUINDXD",
    "DTB3",
    "ICSA",
    "SAHMREALTIME",
    "NFCI",
    "UMCSENT",
    "UNRATE",
)

STREETSTATS_PATHS = (
    "/robots.txt",
    "/api/daily/treasuries",
    "/api/daily/index/latest",
    "/api/rates/corporates/summary",
)


def api_error(body: Any) -> str | None:
    """Alpha Vantage signals errors and rate limits inside a 200 response."""
    if isinstance(body, dict):
        for key in AV_ERROR_KEYS:
            if key in body:
                return f"{key}: {body[key]}"
    return None


def summarise_av_feed(feed: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts, time span, timestamp format and source mix of an AV news feed."""
    if not feed:
        return {"n_articles": 0}
    stamps = sorted(item.get("time_published", "") for item in feed)
    sources = Counter(item.get("source", "?") for item in feed)
    macro = [
        float(t["relevance_score"])
        for item in feed
        for t in item.get("topics", [])
        if t.get("topic") == "Economy - Macro"
    ]
    return {
        "n_articles": len(feed),
        "hit_cap": len(feed) >= AV_CAP,
        "earliest": stamps[0],
        "latest": stamps[-1],
        "timestamp_example": stamps[0],
        "fields": sorted(feed[0].keys()),
        "top_sources": sources.most_common(15),
        "n_sources": len(sources),
        "macro_relevance_mean": round(sum(macro) / len(macro), 3) if macro else None,
        "summary_len_mean": round(
            sum(len(item.get("summary", "")) for item in feed) / len(feed), 1
        ),
    }


def classify_av_error(message: str) -> str:
    """premium | burst | daily_limit | other. Burst is checked first: its text also cites 25/day."""
    text = message.lower()
    if "premium endpoint" in text:
        return "premium"
    if "per second" in text:
        return "burst"
    if "requests per day" in text or "rate limit" in text:
        return "daily_limit"
    return "other"


def av_error(status_code: int, body: Any) -> str | None:
    return http_error(status_code, body) or api_error(body)


class DailyLimitReached(RuntimeError):
    """The Alpha Vantage key has no calls left today."""


def av_call(
    session: requests.Session,
    cache: RawCache,
    params: dict[str, Any],
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """One paced AV call; retries once on a burst-limit rejection. Returns a summary dict."""
    for attempt in range(2):
        res = cached_get(session, cache, "alphavantage", AV_URL, params, detect_error=av_error)
        if not res.from_cache:
            sleep(AV_MIN_INTERVAL_S)
        if res.error is None:
            feed = res.body.get("feed", []) if isinstance(res.body, dict) else []
            return {**summarise_av_feed(feed), "from_cache": res.from_cache}
        kind = classify_av_error(res.error)
        if kind == "daily_limit":
            raise DailyLimitReached(res.error)
        if kind != "burst" or attempt == 1:
            return {"error_kind": kind, "error": res.error}
        sleep(AV_BURST_BACKOFF_S)
    return {"error_kind": "burst", "error": "burst limit persisted"}  # pragma: no cover


def _av_params(key: str, **overrides: Any) -> dict[str, Any]:
    return {"function": "NEWS_SENTIMENT", "topics": "economy_macro", **overrides, "apikey": key}


def probe_alphavantage(
    session: requests.Session,
    cache: RawCache,
    key: str,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """At most 3 calls, chosen to isolate what (if anything) needs a premium plan.

    1. baseline: topic only, AV defaults (latest 50).
    2. a 2024 week with limit=1000, oldest first (the backfill request shape).
    3. if (2) was premium: same week with the default limit (time window vs limit?);
       otherwise: a June-2022 week with limit=1000 (history depth and early density).
    """
    week_2024 = {"time_from": "20240801T0000", "time_to": "20240808T0000", "sort": "EARLIEST"}
    week_2022 = {"time_from": "20220613T0000", "time_to": "20220620T0000", "sort": "EARLIEST"}
    results: dict[str, Any] = {}
    try:
        results["baseline"] = av_call(session, cache, _av_params(key), sleep)
        second = av_call(session, cache, _av_params(key, **week_2024, limit=AV_CAP), sleep)
        results["week_2024_08_limit1000"] = second
        if second.get("error_kind") == "premium":
            results["week_2024_08_default_limit"] = av_call(
                session, cache, _av_params(key, **week_2024), sleep
            )
        else:
            results["week_2022_06_limit1000"] = av_call(
                session, cache, _av_params(key, **week_2022, limit=AV_CAP), sleep
            )
    except DailyLimitReached as exc:
        results["stopped"] = f"daily limit reached: {exc}"
    return results


def probe_newsapi(session: requests.Session, cache: RawCache, key: str) -> dict[str, Any]:
    today = datetime.now(UTC).date()
    windows = {"within_30d": today - timedelta(days=25), "beyond_30d": today - timedelta(days=40)}
    results: dict[str, Any] = {}
    for label, start in windows.items():
        params = {
            "q": "recession",
            "language": "en",
            "from": start.isoformat(),
            "to": (start + timedelta(days=1)).isoformat(),
            "pageSize": 20,
            "apiKey": key,
        }
        res = cached_get(session, cache, "newsapi", NEWSAPI_URL, params)
        body = res.body if isinstance(res.body, dict) else {}
        articles = body.get("articles", [])
        results[label] = {
            "status_code": res.status_code,
            "status": body.get("status"),
            "message": body.get("message"),
            "total_results": body.get("totalResults"),
            "content_len_max": max((len(a.get("content") or "") for a in articles), default=0),
        }
    return results


def _first_observation(
    session: requests.Session, cache: RawCache, key: str, series_id: str
) -> str | None:
    """Date of the first observation actually served (licensed series may truncate history)."""
    params = {
        "series_id": series_id,
        "file_type": "json",
        "sort_order": "asc",
        "limit": 1,
        "api_key": key,
    }
    res = cached_get(session, cache, "fred", FRED_OBS_URL, params)
    body = res.body if isinstance(res.body, dict) else {}
    observations = body.get("observations") or []
    return observations[0].get("date") if observations else None


def probe_fred(session: requests.Session, cache: RawCache, key: str) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for series_id in FRED_SERIES:
        params = {"series_id": series_id, "file_type": "json", "api_key": key}
        res = cached_get(session, cache, "fred", FRED_SERIES_URL, params)
        body = res.body if isinstance(res.body, dict) else {}
        info = (body.get("seriess") or [{}])[0]
        results[series_id] = {
            "status_code": res.status_code,
            "error": body.get("error_message"),
            "meta_start": info.get("observation_start"),
            "first_served": _first_observation(session, cache, key, series_id),
            "end": info.get("observation_end"),
            "frequency": info.get("frequency_short"),
            "title": info.get("title"),
        }
    return results


def _describe_json(body: Any) -> dict[str, Any]:
    """Shape of an unknown JSON payload: type, keys, length, and any date-like values."""
    if isinstance(body, list):
        first = body[0] if body else None
        return {"type": "list", "len": len(body), "first_item": _describe_json(first)}
    if isinstance(body, dict):
        return {"type": "dict", "keys": sorted(body.keys())[:30]}
    return {"type": type(body).__name__, "preview": str(body)[:300]}


def probe_streetstats(session: requests.Session, cache: RawCache) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for path in STREETSTATS_PATHS:
        res = cached_get(session, cache, "streetstats", STREETSTATS_BASE + path)
        results[path] = {"status_code": res.status_code, "shape": _describe_json(res.body)}
    return results


def probe_date() -> str:
    return date.today().isoformat()
