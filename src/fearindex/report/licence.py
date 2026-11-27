"""Licence check (PLAN Phase 10, CLAUDE.md): no NYT headline or abstract text outside data/.

Every headline and abstract in the article table is fingerprinted as runs of `shingle_words`
consecutive words (lower-cased, punctuation dropped), plus each whole headline of at least
`min_headline_words` words. Files are scanned for those fingerprints; whole headlines are
looked for in each line, each quoted string and each comma-separated field. A finding reports the
file, line and article id only; the matched text is never printed. The one allowance is the
`headline` field of approved events in the exported events.json (at most ~30, with links).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

WORD = re.compile(r"[a-z0-9]+")
NEWLINE = re.compile(r"\n")
QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"')  # JSON-style double-quoted strings
EVENTS_FILE = "events.json"
MAX_SCAN_BYTES = 20_000_000


@dataclass(frozen=True)
class Fingerprints:
    hashes: np.ndarray  # sorted int64 hashes of shingles and whole headlines
    owners: np.ndarray  # article index per hash (same order)
    ids: np.ndarray  # article ids
    n: int  # shingle length


def words(text: str) -> list[str]:
    return WORD.findall(str(text).lower())


def _shingles(ws: list[str], n: int) -> list[str]:
    return [" ".join(ws[i : i + n]) for i in range(len(ws) - n + 1)]


def fingerprints(articles: pd.DataFrame, n: int, min_headline_words: int) -> Fingerprints:
    """From (article_id, headline, abstract); hashes are only valid within this process."""
    hashes, owners = [], []
    for i, (head, abstract) in enumerate(
        zip(articles["headline"], articles["abstract"], strict=True)
    ):
        hw, aw = words(head or ""), words(abstract or "")
        keys = _shingles(hw, n) + _shingles(aw, n)
        if len(hw) >= min_headline_words:
            keys.append("|h| " + " ".join(hw))
        hashes += [hash(k) for k in keys]
        owners += [i] * len(keys)
    h, o = np.array(hashes, dtype=np.int64), np.array(owners, dtype=np.int64)
    order = np.argsort(h, kind="stable")
    return Fingerprints(h[order], o[order], articles["article_id"].to_numpy(), n)


def _lookup(fp: Fingerprints, keys: list[str]) -> np.ndarray:
    """Article index per key, or -1."""
    if not keys:
        return np.array([], dtype=np.int64)
    h = np.array([hash(k) for k in keys], dtype=np.int64)
    pos = np.searchsorted(fp.hashes, h).clip(max=len(fp.hashes) - 1)
    hit = fp.hashes[pos] == h
    return np.where(hit, fp.owners[pos], -1)


def scan_text(text: str, fp: Fingerprints) -> list[tuple[int, str]]:
    """(line number, article id) for each fingerprint found; one finding per line and article."""
    newlines = np.array([m.start() for m in NEWLINE.finditer(text)], dtype=np.int64)
    matches = list(WORD.finditer(text.lower()))
    starts = np.array([m.start() for m in matches], dtype=np.int64)
    line_of = np.searchsorted(newlines, starts) + 1  # 1-based line of each word
    keys = _shingles([m.group() for m in matches], fp.n)
    found = {
        (int(line_of[k]), str(fp.ids[owner]))
        for k, owner in enumerate(_lookup(fp, keys))
        if owner >= 0
    }
    segments = [(n + 1, seg) for n, line in enumerate(text.splitlines()) for seg in _segments(line)]
    keys = ["|h| " + " ".join(words(seg)) for _, seg in segments]
    found |= {
        (segments[k][0], str(fp.ids[owner]))
        for k, owner in enumerate(_lookup(fp, keys))
        if owner >= 0
    }
    return sorted(found)


def _segments(line: str) -> list[str]:
    """Candidate whole headlines on a line: the line, each quoted string and each CSV field
    (so a short headline stored as a JSON value or a CSV cell is still caught)."""
    return [line, *QUOTED.findall(line), *line.split(",")]


def _events_text(raw: str, allowed: set[str]) -> str:
    """events.json without the headline fields of allowed events (everything else is scanned)."""
    events = json.loads(raw)
    rows = events.get("events", events) if isinstance(events, dict) else events
    kept = []
    for e in rows:
        if e.get("article_id") in allowed or e.get("web_url") in allowed:
            e = {k: v for k, v in e.items() if k != "headline"}
        kept.append(e)
    return json.dumps(kept, indent=1)


def scan_files(paths, fp: Fingerprints, allowed: set[str], root: Path) -> list[dict]:
    """Findings over text files; binary or very large files are skipped."""
    findings = []
    for path in sorted(set(paths)):
        if not path.is_file() or path.stat().st_size > MAX_SCAN_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if path.name == EVENTS_FILE:
            text = _events_text(text, allowed)
        rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        findings += [{"file": rel, "line": ln, "article_id": a} for ln, a in scan_text(text, fp)]
    return findings
