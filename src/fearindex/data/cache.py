"""Immutable raw-response cache.

Every API response is written once to data/raw/<source>/<sha256>.json, keyed by the
request parameters with secrets removed. Existing entries are never overwritten, so
the raw layer is an append-only record of exactly what each API returned.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SECRET_PARAM_NAMES = frozenset({"apikey", "api_key", "apiKey", "api-key", "token", "access_token"})
ERRORS_DIR = "_errors"


class CacheWriteError(RuntimeError):
    """Raised when attempting to overwrite an existing raw cache entry."""


def public_params(params: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `params` without secret values (safe to store and hash)."""
    return {k: v for k, v in sorted(params.items()) if k not in SECRET_PARAM_NAMES}


def cache_key(source: str, endpoint: str, params: dict[str, Any]) -> str:
    payload = json.dumps(
        {"source": source, "endpoint": endpoint, "params": public_params(params)},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RawCache:
    root: Path

    def path_for(self, source: str, endpoint: str, params: dict[str, Any]) -> Path:
        return self.root / source / f"{cache_key(source, endpoint, params)}.json"

    def get(self, source: str, endpoint: str, params: dict[str, Any]) -> dict[str, Any] | None:
        path = self.path_for(source, endpoint, params)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(
        self,
        source: str,
        endpoint: str,
        params: dict[str, Any],
        status_code: int,
        body: Any,
    ) -> Path:
        path = self.path_for(source, endpoint, params)
        if path.exists():
            raise CacheWriteError(f"Refusing to overwrite immutable cache entry {path}")
        _write_atomic(path, _record(source, endpoint, params, status_code, body))
        return path

    def log_error(
        self,
        source: str,
        endpoint: str,
        params: dict[str, Any],
        status_code: int,
        body: Any,
    ) -> Path:
        """Append a failed response to <source>/_errors/ (kept for the record, never a hit)."""
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        key = cache_key(source, endpoint, params)[:16]
        path = self.root / source / ERRORS_DIR / f"{stamp}_{key}.json"
        _write_atomic(path, _record(source, endpoint, params, status_code, body))
        return path


def _record(
    source: str, endpoint: str, params: dict[str, Any], status_code: int, body: Any
) -> dict[str, Any]:
    return {
        "source": source,
        "endpoint": endpoint,
        "params": public_params(params),
        "status_code": status_code,
        "fetched_at": datetime.now(UTC).isoformat(),
        "body": body,
    }


def _write_atomic(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)
