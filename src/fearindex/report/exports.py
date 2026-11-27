"""Website exports (PLAN 1.11): derived numbers only, plus the approved event headlines.

data/exports/<version>/ holds daily_index.{csv,json}, model_comparison.json,
predictive_tests.json, backtests.json, sectors.json, funnel.json, events.json and
manifest.json. Each results file says which runs it comes from: in-sample only until the
final out-of-sample run is logged, then both. Nothing here contains article text.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fearindex.config import PROJECT_ROOT

INDEX_COLUMNS = ("kalman", "kalman_lo", "kalman_hi", "z_kalman", "raw", "n_scored")


class ExportError(ValueError):
    """Exports that break the size limit or miss an input."""


def to_jsonable(obj):
    """Records from frames; NaN -> null; timestamps -> ISO dates."""
    if isinstance(obj, pd.DataFrame):
        return [to_jsonable(r) for r in obj.to_dict(orient="records")]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.date().isoformat()
    if isinstance(obj, float | np.floating):
        return None if not np.isfinite(obj) else round(float(obj), 6)
    if isinstance(obj, np.integer | np.bool_):
        return obj.item()
    return obj


def daily_index(processed: Path, models, attention_model: str) -> pd.DataFrame:
    """One row per session: each model's filtered index, band, z-score, raw value and count."""
    frames = []
    for key in models:
        daily = pd.read_parquet(processed / f"daily_{key}.parquet").set_index("session")
        frames.append(daily[list(INDEX_COLUMNS)].add_prefix(f"{key}_"))
        if key == attention_model:
            frames.append(daily[["attention"]])
    out = pd.concat(frames, axis=1).reset_index()
    out["session"] = out["session"].dt.date.astype(str)
    return out


def read_parquets(eval_dir: Path, prefix: str, names) -> dict:
    out = {}
    for name in names:
        path = eval_dir / f"{prefix}_{name}.parquet"
        if path.exists():
            out[name] = pd.read_parquet(path)
    return out


def results(eval_dir: Path, family: str, names) -> dict:
    """{insample: {...}, oos: {...} or None} for one result family."""
    block = {}
    for mode in ("insample", "oos"):
        summary = eval_dir / f"{family}_{mode}.json"
        tables = read_parquets(eval_dir, f"{family}_{mode}", names)
        if summary.exists() or tables:
            block[mode] = {"summary": json.loads(summary.read_text()) if summary.exists() else None}
            block[mode] |= tables
        else:
            block[mode] = None
    return block


def git_state(root: Path = PROJECT_ROOT) -> dict:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(to_jsonable(payload), indent=1, allow_nan=False), encoding="utf-8")


def manifest(out_dir: Path, meta: dict, max_mb: float) -> dict:
    files = []
    for path in sorted(p for p in out_dir.iterdir() if p.name != "manifest.json"):
        data = path.read_bytes()
        files.append(
            {"file": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
    total_mb = sum(f["bytes"] for f in files) / 1e6
    if total_mb > max_mb:
        raise ExportError(f"exports are {total_mb:.1f} MB; the limit is {max_mb} MB")
    return meta | {
        "built_at": datetime.now(UTC).isoformat(),
        "total_mb": round(total_mb, 3),
        "files": files,
    }
