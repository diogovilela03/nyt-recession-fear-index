"""GDELT DOC 2.0 API: daily recession-attention share (exploratory cross-check, 2017+).

One call per calendar month (mode=timelinevolraw → daily matching counts + `norm`, the number
of articles GDELT monitored that day). Only counts are stored — no article content. Days the API
omits are kept as missing (never zero): see docs/PROBES.md for the coverage break.
GDELT terms: free use; cite the GDELT Project and link to https://www.gdeltproject.org/.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterable
from typing import Any

import pandas as pd
import requests

from fearindex.data.cache import RawCache
from fearindex.data.http import FetchResult
from fearindex.data.nyt import Month
from fearindex.data.pacing import Pacer, RetrySpec, default_retryable, fetch_with_retry

SOURCE = "gdelt"
DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
COLUMNS = ["date", "matches", "monitored", "share", "missing"]


RATE_LIMIT_MARKER = "limit requests"


class SubDailyResolutionError(ValueError):
    """The API returned finer-than-daily points; silently collapsing them would lose data."""


def gdelt_error(status_code: int, body: Any) -> str | None:
    """GDELT returns errors (even rate limits) as plain text with HTTP 200, and an empty
    timeline when a query fails quietly; all of these are errors and never cached."""
    if status_code >= 400:
        return f"HTTP {status_code}: {str(body)[:300]}"
    if not isinstance(body, dict):
        return f"non-JSON response: {str(body)[:300]}"
    if not any(series.get("data") for series in body.get("timeline") or []):
        return "empty timeline (no data points)"
    return None


def is_retryable(result: FetchResult) -> bool:
    """Standard transient errors, plus GDELT's HTTP-200 'please limit requests' text."""
    text_rate_limit = RATE_LIMIT_MARKER in (result.error or "").lower()
    return default_retryable(result) or (not result.from_cache and text_rate_limit)


def month_params(month: Month, query: str, mode: str) -> dict[str, str]:
    year, mon = month
    last_day = calendar.monthrange(year, mon)[1]
    return {
        "query": query,
        "mode": mode,
        "format": "json",
        "startdatetime": f"{year}{mon:02d}01000000",
        "enddatetime": f"{year}{mon:02d}{last_day:02d}235959",
    }


def _number(value: Any) -> float:
    return float(value) if value is not None else float("nan")


def parse_timeline(body: dict[str, Any]) -> pd.DataFrame:
    """Daily (date, matches, monitored) from a timelinevolraw payload. Absent values are NaN
    (never 0); sub-daily or duplicate timestamps raise instead of being silently collapsed."""
    rows = [
        {
            "date": pd.to_datetime(point["date"], format="%Y%m%dT%H%M%SZ"),
            "matches": _number(point.get("value")),
            "monitored": _number(point.get("norm")),
        }
        for series in body.get("timeline") or []
        for point in series.get("data") or []
    ]
    frame = pd.DataFrame(rows, columns=["date", "matches", "monitored"])
    not_midnight = (frame["date"] != frame["date"].dt.normalize()).any()
    if not_midnight or frame["date"].duplicated().any():
        raise SubDailyResolutionError("timeline is not one point per day")
    return frame


def to_daily_share(frames: Iterable[pd.DataFrame], start: str, end: str) -> pd.DataFrame:
    """Combine months onto a full calendar; days the API omitted stay NaN with missing=True."""
    frames = [f for f in frames if not f.empty]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    calendar_days = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    if combined.empty:
        merged = calendar_days.assign(matches=float("nan"), monitored=float("nan"))
    else:
        if combined["date"].duplicated().any():
            raise ValueError("overlapping GDELT months: a date appears more than once")
        merged = calendar_days.merge(combined, on="date", how="left")
    monitored = merged["monitored"].where(merged["monitored"] > 0)  # norm == 0 -> NaN, not inf
    share = merged["matches"] / monitored
    return merged.assign(share=share, missing=merged["monitored"].isna())[COLUMNS]


def fetch_months(
    session: requests.Session,
    cache: RawCache,
    months: Iterable[Month],
    query: str,
    mode: str,
    pacer: Pacer,
    retry: RetrySpec,
) -> tuple[list[pd.DataFrame], list[str]]:
    """Fetch (or read from cache) each month; returns parsed frames and error messages."""
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    for month in months:
        params = month_params(month, query, mode)
        res = fetch_with_retry(
            session, cache, SOURCE, DOC_URL, params, pacer, retry, gdelt_error, is_retryable
        )
        label = f"{month[0]}-{month[1]:02d}"
        if res.error:
            errors.append(f"{label}: {res.error[:160]}")
            continue
        try:
            frames.append(parse_timeline(res.body))
        except SubDailyResolutionError as exc:
            errors.append(f"{label}: {exc}")
    return frames, errors
