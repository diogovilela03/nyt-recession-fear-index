"""Request pacing and retry on rate limits, shared by every API client.

The Pacer is the one deliberately stateful object here: it remembers when the last network
request went out so the next one respects the API's minimum interval. Cache hits never wait.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import requests

from fearindex.data.cache import RawCache
from fearindex.data.http import (
    NETWORK_ERROR_STATUS,
    ErrorDetector,
    FetchResult,
    cached_get,
    http_error,
)

RETRY_STATUSES = frozenset({NETWORK_ERROR_STATUS, 429, 503})

Sleep = Callable[[float], None]
Clock = Callable[[], float]


@dataclass
class Pacer:
    min_interval_s: float
    sleep: Sleep = time.sleep
    clock: Clock = time.monotonic
    _last: float | None = field(default=None, init=False, repr=False)

    def wait(self) -> None:
        """Block until at least `min_interval_s` has passed since the previous request."""
        if self._last is not None:
            remaining = self.min_interval_s - (self.clock() - self._last)
            if remaining > 0:
                self.sleep(remaining)
        self._last = self.clock()


@dataclass(frozen=True)
class RetrySpec:
    backoff_s: float
    max_attempts: int


def default_retryable(result: FetchResult) -> bool:
    """Network errors, 429 and 503 are transient; cached-entry problems never are."""
    return not result.from_cache and result.status_code in RETRY_STATUSES


def fetch_with_retry(
    session: requests.Session,
    cache: RawCache,
    source: str,
    url: str,
    params: dict[str, Any],
    pacer: Pacer,
    retry: RetrySpec,
    detect_error: ErrorDetector = http_error,
    is_retryable: Callable[[FetchResult], bool] = default_retryable,
) -> FetchResult:
    """Cached GET, paced; retries transient errors with backoff, returns others immediately."""
    result: FetchResult | None = None
    for attempt in range(retry.max_attempts):
        if not cache.has(source, url, params):
            pacer.wait()
        result = cached_get(session, cache, source, url, params, detect_error=detect_error)
        is_last = attempt == retry.max_attempts - 1
        if result.error is None or not is_retryable(result) or is_last:
            return result
        pacer.sleep(retry.backoff_s)
    assert result is not None  # max_attempts >= 1 is validated by config
    return result
