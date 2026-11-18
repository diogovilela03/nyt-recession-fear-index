"""Cached HTTP GET: return the cached response if present, otherwise fetch and store it.

Only successful responses are cached. Errors (HTTP >= 400, or an API-specific error
detected by `detect_error`) are appended to an error log and never served as cache hits,
so a transient failure can't poison the immutable raw layer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from fearindex.data.cache import RawCache

DEFAULT_TIMEOUT_S = 30
USER_AGENT = "fearindex-research/0.1"

ErrorDetector = Callable[[int, Any], str | None]


@dataclass(frozen=True)
class FetchResult:
    status_code: int
    body: Any
    from_cache: bool
    error: str | None = None


def http_error(status_code: int, body: Any) -> str | None:
    """Default detector: any HTTP status >= 400 is an error."""
    if status_code >= 400:
        return f"HTTP {status_code}: {str(body)[:300]}"
    return None


def _parse_body(response: requests.Response) -> Any:
    content_type = response.headers.get("Content-Type", "")
    if "json" in content_type:
        try:
            return response.json()
        except ValueError:
            return response.text
    return response.text


def cached_get(
    session: requests.Session,
    cache: RawCache,
    source: str,
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    detect_error: ErrorDetector = http_error,
) -> FetchResult:
    """GET `url` once; later calls with the same public params are served from disk.

    Secrets must be passed in `params` under a name listed in SECRET_PARAM_NAMES, or in
    `headers`; neither is ever written to the cache or the error log.
    """
    params = dict(params or {})
    hit = cache.get(source, url, params)
    if hit is not None:
        return FetchResult(hit["status_code"], hit["body"], from_cache=True)

    merged_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    response = session.get(url, params=params, headers=merged_headers, timeout=DEFAULT_TIMEOUT_S)
    body = _parse_body(response)
    error = detect_error(response.status_code, body)
    if error:
        cache.log_error(source, url, params, response.status_code, body)
        return FetchResult(response.status_code, body, from_cache=False, error=error)
    cache.put(source, url, params, response.status_code, body)
    return FetchResult(response.status_code, body, from_cache=False)
