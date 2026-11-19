"""NYT Article Search API: per-day fill for days the Archive API serves truncated (2026-01).

One query per calendar day (begin_date = end_date), all sections, sorted oldest first, paged 10
documents at a time; every page is an immutable cache entry, so runs resume where they stopped.
Filtering happens locally with the same pipeline as the Archive months: the server-side `fq`
section filter was probed and silently drops sections (docs/PROBES.md), so it is not used.

Licence: same NYT API terms as the Archive (PLAN.md 1.3) — content stays under data/.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import requests

from fearindex.data.cache import RawCache
from fearindex.data.http import http_error
from fearindex.data.nyt import STOP_STATUSES
from fearindex.data.pacing import Pacer, RetrySpec, fetch_with_retry

SOURCE = "nyt_search"
SEARCH_URL = "https://api.nytimes.com/svc/search/v2/articlesearch.json"
PAGE_SIZE = 10
MAX_PAGE = 99  # the API serves pages 0-99 only (1,000 documents per query)


def query_days(windows: Iterable[tuple[date, date]]) -> list[date]:
    """Query days that cover every US-Eastern date in the windows. begin_date/end_date select by
    UTC date (observed: the 2026-01-06 query returns docs from 19:00 ET on 5 January), so an ET
    day's evening sits in the next UTC day: each window is extended by one day at the end."""
    days: set[date] = set()
    for start, end in windows:
        days.update(start + timedelta(n) for n in range((end - start).days + 2))
    return sorted(days)


def day_params(day: date, page: int) -> dict[str, Any]:
    stamp = day.strftime("%Y%m%d")
    return {"begin_date": stamp, "end_date": stamp, "page": page, "sort": "oldest"}


def page_of(body: Any) -> tuple[list[dict[str, Any]], int] | None:
    """(docs, total hits), or None when the payload doesn't have the expected shape."""
    response = body.get("response") if isinstance(body, dict) else None
    if not isinstance(response, dict):
        return None
    docs, meta = response.get("docs"), response.get("metadata")
    hits = meta.get("hits") if isinstance(meta, dict) else None
    if not isinstance(docs, list) or not isinstance(hits, int):
        return None
    return docs, hits


def search_error(status_code: int, body: Any) -> str | None:
    error = http_error(status_code, body)
    if error:
        return error
    if page_of(body) is None:
        return f"unexpected payload shape: {str(body)[:200]}"
    return None


@dataclass(frozen=True)
class DayResult:
    day: date
    status: str  # "ok" | "error" | "pending"
    docs: tuple[dict[str, Any], ...] = ()
    hits: int = 0
    error: str | None = None
    http_status: int | None = None


def fetch_day(
    session: requests.Session,
    cache: RawCache,
    key: str,
    day: date,
    pacer: Pacer,
    retry: RetrySpec,
) -> DayResult:
    """All pages for one day. Fails if the pages don't add up to the reported hit count."""

    def get(page: int) -> Any:
        params = {**day_params(day, page), "api-key": key}
        return fetch_with_retry(
            session, cache, SOURCE, SEARCH_URL, params, pacer, retry, search_error
        )

    first = get(0)
    if first.error:
        return DayResult(day, "error", error=first.error, http_status=first.status_code)
    docs, hits = page_of(first.body)  # type: ignore[misc]
    n_pages = math.ceil(hits / PAGE_SIZE)
    if n_pages - 1 > MAX_PAGE:
        return DayResult(day, "error", hits=hits, error=f"{hits} hits exceed the page limit")
    collected = list(docs)
    for page in range(1, n_pages):
        res = get(page)
        if res.error:
            return DayResult(day, "error", hits=hits, error=res.error, http_status=res.status_code)
        collected.extend(page_of(res.body)[0])  # type: ignore[index]
    unique = {d.get("_id") for d in collected}
    if len(unique) != hits:
        problem = f"pages hold {len(unique)} unique docs, metadata says {hits}"
        return DayResult(day, "error", hits=hits, error=problem)
    return DayResult(day, "ok", tuple(collected), hits)


def cached_day_docs(cache: RawCache, day: date) -> list[dict[str, Any]] | None:
    """All docs for a day from the cache only (no network); None if any page is missing."""
    first = cache.get(SOURCE, SEARCH_URL, day_params(day, 0))
    parsed = page_of(first["body"]) if first else None
    if parsed is None:
        return None
    docs, hits = parsed
    collected = list(docs)
    for page in range(1, math.ceil(hits / PAGE_SIZE)):
        hit = cache.get(SOURCE, SEARCH_URL, day_params(day, page))
        page_docs = page_of(hit["body"]) if hit else None
        if page_docs is None:
            return None
        collected.extend(page_docs[0])
    return collected


def backfill_days(
    session: requests.Session,
    cache: RawCache,
    key: str,
    days: Iterable[date],
    pacer: Pacer,
    retry: RetrySpec,
    on_progress: Callable[[DayResult], None] = lambda _: None,
) -> list[DayResult]:
    """Fetch each day; stop on auth/quota errors and mark the rest pending (resume later)."""
    results: list[DayResult] = []
    remaining = list(days)
    for i, day in enumerate(remaining):
        result = fetch_day(session, cache, key, day, pacer, retry)
        results.append(result)
        on_progress(result)
        if result.http_status in STOP_STATUSES:
            results.extend(DayResult(d, "pending") for d in remaining[i + 1 :])
            break
    return results
