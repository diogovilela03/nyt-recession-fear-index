"""FRED observations → long table (series_id, date, value). Validation and controls only —
never an input to a scoring model (PLAN.md 1.3)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Any

import pandas as pd
import requests

from fearindex.data.cache import RawCache
from fearindex.data.http import http_error
from fearindex.data.pacing import Pacer, RetrySpec, fetch_with_retry

SOURCE = "fred"
OBS_URL = "https://api.stlouisfed.org/fred/series/observations"
MIN_INTERVAL_S = 0.6  # FRED allows 120 requests/minute
RETRY = RetrySpec(backoff_s=20.0, max_attempts=3)
COLUMNS = ["series_id", "date", "value"]


MISSING_MARKER = "."


class FredValueError(ValueError):
    """A value that is neither numeric nor FRED's '.' missing marker."""


def fred_error(status_code: int, body: Any) -> str | None:
    error = http_error(status_code, body)
    if error:
        return error
    if not isinstance(body, dict) or not isinstance(body.get("observations"), list):
        return f"unexpected payload shape: {str(body)[:200]}"
    if not body["observations"]:
        return "no observations in range"
    return None


def parse_observations(series_id: str, body: dict[str, Any]) -> pd.DataFrame:
    """FRED encodes missing values as '.'; those become NaN (never dropped silently). Any
    other non-numeric value raises rather than being coerced to NaN.

    Values are the current vintage: revised, release-lagged series (UNRATE, ICSA, ...) are
    for charts only, never point-in-time inputs (PLAN.md 1.3)."""
    obs = body.get("observations") or []
    raw = pd.Series([o.get("value") for o in obs], dtype="object")
    values = pd.to_numeric(raw, errors="coerce")
    bad = raw[values.isna() & (raw != MISSING_MARKER)]
    if not bad.empty:
        raise FredValueError(f"{series_id}: unexpected values {bad.unique()[:5].tolist()}")
    frame = pd.DataFrame(
        {
            "series_id": series_id,
            "date": pd.to_datetime([o["date"] for o in obs]),
            "value": values.to_numpy(),
        }
    )
    return frame[COLUMNS]


def fetch_series(
    session: requests.Session,
    cache: RawCache,
    key: str,
    series_ids: Iterable[str],
    start: date,
    end: date,
    pacer: Pacer | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    pacer = pacer or Pacer(MIN_INTERVAL_S)
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    for series_id in series_ids:
        params = {
            "series_id": series_id,
            "file_type": "json",
            "observation_start": start.isoformat(),
            "observation_end": end.isoformat(),
            "api_key": key,
        }
        res = fetch_with_retry(session, cache, SOURCE, OBS_URL, params, pacer, RETRY, fred_error)
        if res.error:
            errors.append(f"{series_id}: {res.error[:160]}")
            continue
        try:
            frames.append(parse_observations(series_id, res.body))
        except FredValueError as exc:
            errors.append(str(exc))
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    return table, errors
