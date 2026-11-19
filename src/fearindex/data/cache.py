"""Immutable raw-response cache.

Every API response is written once to data/raw/<source>/<sha256>.json[.gz], keyed by the
request parameters with secrets removed. Existing entries are never overwritten, so the raw
layer is an append-only record of exactly what each API returned. Writes are fsync'ed before
the atomic rename so a crash can't leave a truncated file that looks like a valid entry.

Assumes a single writer process per cache directory (the CLI runs one job per source).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd

SECRET_PARAM_NAMES = frozenset({"apikey", "api_key", "apiKey", "api-key", "token", "access_token"})
ERRORS_DIR = "_errors"
REDACTED = "***"


class CacheWriteError(RuntimeError):
    """Raised when attempting to overwrite an existing raw cache entry."""


class CacheCorruptError(RuntimeError):
    """A cache file exists but can't be decoded (e.g. truncated by a crash)."""


def secret_values(params: dict[str, Any]) -> tuple[str, ...]:
    """The secret values in `params` (and their URL-encoded forms), longest first."""
    raw = {str(v) for k, v in params.items() if k in SECRET_PARAM_NAMES and v}
    return tuple(sorted(raw | {quote(s, safe="") for s in raw}, key=len, reverse=True))


def scrub(value: Any, secrets: tuple[str, ...]) -> Any:
    """Return a copy of `value` (str / dict / list, nested) with every secret replaced."""
    if not secrets:
        return value
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, REDACTED)
        return value
    if isinstance(value, dict):
        return {k: scrub(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v, secrets) for v in value]
    return value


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
    """`compress=True` writes new entries as .json.gz; reads accept either form, so entries
    written uncompressed earlier (e.g. Phase 0 probes) remain valid hits."""

    root: Path
    compress: bool = False

    def _stem(self, source: str, endpoint: str, params: dict[str, Any]) -> Path:
        return self.root / source / cache_key(source, endpoint, params)

    def path_for(self, source: str, endpoint: str, params: dict[str, Any]) -> Path:
        suffix = ".json.gz" if self.compress else ".json"
        return self._stem(source, endpoint, params).with_suffix(suffix)

    def existing_path(self, source: str, endpoint: str, params: dict[str, Any]) -> Path | None:
        stem = self._stem(source, endpoint, params)
        for suffix in (".json.gz", ".json"):
            candidate = stem.with_suffix(suffix)
            if candidate.exists():
                return candidate
        return None

    def has(self, source: str, endpoint: str, params: dict[str, Any]) -> bool:
        return self.existing_path(source, endpoint, params) is not None

    def get(self, source: str, endpoint: str, params: dict[str, Any]) -> dict[str, Any] | None:
        path = self.existing_path(source, endpoint, params)
        if path is None:
            return None
        return _read(path)

    def put(
        self,
        source: str,
        endpoint: str,
        params: dict[str, Any],
        status_code: int,
        body: Any,
    ) -> Path:
        existing = self.existing_path(source, endpoint, params)
        if existing is not None:
            raise CacheWriteError(f"Refusing to overwrite immutable cache entry {existing}")
        path = self.path_for(source, endpoint, params)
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
        clean = scrub(body, secret_values(params))  # some APIs echo the key in error bodies
        _write_atomic(path, _record(source, endpoint, params, status_code, clean))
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


def _read(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        if path.suffix == ".gz":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))
    except (OSError, EOFError, ValueError) as exc:  # BadGzipFile is an OSError
        raise CacheCorruptError(
            f"Corrupt cache file {path} ({type(exc).__name__}); move it aside and re-run"
        ) from exc


def write_bytes_durable(path: Path, data: bytes) -> None:
    """Write to <path>.tmp, fsync, then atomically rename (no half-written final files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def write_parquet_durable(frame: pd.DataFrame, path: Path) -> None:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    write_bytes_durable(path, buffer.getvalue())


def _write_atomic(path: Path, record: dict[str, Any]) -> None:
    data = json.dumps(record, ensure_ascii=False, default=str).encode("utf-8")
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=6)
    write_bytes_durable(path, data)
