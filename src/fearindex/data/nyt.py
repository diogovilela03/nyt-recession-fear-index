"""NYT Archive API backfill: one immutable, gzip-compressed raw file per month.

Resumable by construction: every month is a cache entry, so re-running only fetches the
months that are missing. A persistent HTTP 429 (daily quota) stops the run cleanly and the
remaining months are reported as pending.

Licence (PLAN.md 1.3): raw NYT content stays under data/ and is never published or used to
train any model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

import requests

from fearindex.data.cache import RawCache
from fearindex.data.http import http_error
from fearindex.data.pacing import Pacer, RetrySpec, fetch_with_retry

SOURCE = "nyt"
ARCHIVE_URL = "https://api.nytimes.com/svc/archive/v1/{year}/{month}.json"

STOP_STATUSES = frozenset({401, 403, 429})

Month = tuple[int, int]
Progress = Callable[["MonthResult"], None]


def month_range(start: date, end: date) -> list[Month]:
    """Inclusive list of (year, month) between two dates."""
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    months: list[Month] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def archive_url(month: Month) -> str:
    return ARCHIVE_URL.format(year=month[0], month=month[1])


def docs_of(body: Any) -> list[dict[str, Any]] | None:
    """The month's article list, or None if the payload doesn't have the expected shape."""
    if not isinstance(body, dict):
        return None
    response = body.get("response")
    if not isinstance(response, dict):
        return None
    docs = response.get("docs")
    return docs if isinstance(docs, list) else None


def nyt_error(status_code: int, body: Any) -> str | None:
    """HTTP errors, plus 200 responses that lack response.docs (never cached as valid)."""
    error = http_error(status_code, body)
    if error:
        return error
    if docs_of(body) is None:
        return f"unexpected payload shape: {str(body)[:200]}"
    return None


@dataclass(frozen=True)
class MonthResult:
    month: Month
    status: str  # "cached" | "fetched" | "error" | "pending"
    n_docs: int = 0
    error: str | None = None
    http_status: int | None = None

    @property
    def label(self) -> str:
        return f"{self.month[0]}-{self.month[1]:02d}"


@dataclass(frozen=True)
class BackfillReport:
    results: tuple[MonthResult, ...]

    def count(self, status: str) -> int:
        return sum(r.status == status for r in self.results)

    @property
    def complete(self) -> bool:
        return all(r.status in ("cached", "fetched") for r in self.results)


def fetch_month(
    session: requests.Session,
    cache: RawCache,
    key: str,
    month: Month,
    pacer: Pacer,
    retry: RetrySpec,
) -> MonthResult:
    url = archive_url(month)
    params = {"api-key": key}
    was_cached = cache.has(SOURCE, url, params)
    res = fetch_with_retry(session, cache, SOURCE, url, params, pacer, retry, nyt_error)
    if res.error:
        return MonthResult(month, "error", error=res.error, http_status=res.status_code)
    status = "cached" if was_cached else "fetched"
    return MonthResult(month, status, n_docs=len(docs_of(res.body) or []))


def backfill(
    session: requests.Session,
    cache: RawCache,
    key: str,
    months: Iterable[Month],
    pacer: Pacer,
    retry: RetrySpec,
    on_progress: Progress | None = None,
) -> BackfillReport:
    """Fetch every month not yet cached. Stops at a persistent 429 (daily quota) or at 401/403
    (bad key: every month would fail) and marks the rest pending; other errors are recorded
    and the run continues."""
    months = list(months)
    results: list[MonthResult] = []
    for i, month in enumerate(months):
        result = fetch_month(session, cache, key, month, pacer, retry)
        results.append(result)
        if on_progress:
            on_progress(result)
        if result.status == "error" and result.http_status in STOP_STATUSES:
            results.extend(MonthResult(m, "pending") for m in months[i + 1 :])
            break
    return BackfillReport(tuple(results))


def status(cache: RawCache, months: Iterable[Month]) -> dict[str, Any]:
    """What is on disk, without any network call (the key is not part of the cache key)."""
    months = list(months)
    paths = [cache.existing_path(SOURCE, archive_url(m), {}) for m in months]
    missing = [f"{m[0]}-{m[1]:02d}" for m, p in zip(months, paths, strict=True) if p is None]
    size = sum(p.stat().st_size for p in paths if p is not None)
    return {
        "months_total": len(months),
        "months_cached": len(months) - len(missing),
        "missing": missing,
        "disk_mb": round(size / 1e6, 1),
    }
