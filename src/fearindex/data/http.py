"""Cached HTTP GET: return the cached response if present, otherwise fetch and store it.

Only successful responses are cached. Errors (HTTP >= 400, network failures, or an
API-specific error detected by `detect_error`) are appended to an error log and never served
as cache hits, so a transient failure can't poison the immutable raw layer. Cache hits are
validated with the same detector: an invalid entry is reported (naming the file), never served.

Secrets: every error message and logged body is scrubbed of secret parameter values, including
exception text that embeds the request URL.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from fearindex.data.cache import RawCache, scrub, secret_values

DEFAULT_TIMEOUT_S = 30
NETWORK_ERROR_STATUS = 0  # pseudo-status for connection errors / timeouts (no HTTP response)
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


def _from_cache(
    cache: RawCache, source: str, url: str, params: dict[str, Any], detect_error: ErrorDetector
) -> FetchResult | None:
    hit = cache.get(source, url, params)
    if hit is None:
        return None
    problem = detect_error(hit["status_code"], hit["body"])
    if problem:
        path = cache.existing_path(source, url, params)
        message = f"invalid cached entry {path} ({problem[:120]}); move it aside and re-run"
        return FetchResult(hit["status_code"], None, from_cache=True, error=message)
    return FetchResult(hit["status_code"], hit["body"], from_cache=True)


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

    Secrets must be passed in `params` under a name listed in SECRET_PARAM_NAMES; they are
    excluded from the cache key, the stored record, and (scrubbed) from every error message.
    """
    params = dict(params or {})
    secrets = secret_values(params)
    cached = _from_cache(cache, source, url, params, detect_error)
    if cached is not None:
        return cached

    merged_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    try:
        response = session.get(
            url, params=params, headers=merged_headers, timeout=DEFAULT_TIMEOUT_S
        )
    except requests.RequestException as exc:
        # The exception text usually contains the full URL, i.e. the key: scrub before use.
        message = scrub(f"network error: {type(exc).__name__}: {str(exc)[:300]}", secrets)
        cache.log_error(source, url, params, NETWORK_ERROR_STATUS, message)
        return FetchResult(NETWORK_ERROR_STATUS, None, from_cache=False, error=message)
    body = _parse_body(response)
    error = detect_error(response.status_code, body)
    if error:
        cache.log_error(source, url, params, response.status_code, body)
        clean_body = scrub(body, secrets)
        return FetchResult(response.status_code, clean_body, False, error=scrub(error, secrets))
    cache.put(source, url, params, response.status_code, body)
    return FetchResult(response.status_code, body, from_cache=False)
