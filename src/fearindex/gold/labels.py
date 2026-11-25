"""Gold labels: an append-only JSONL event log (one line per click), never rewritten.

The latest event per (article_id, pass) is the current label, so a correction is a new event.
Rows hold `article_id` + labels + notes only, never NYT text (CLAUDE.md); notes that quote the
article are refused before they are written.
"""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

NEWLINE = "\n"
STANCES = ("fear", "neutral_mixed", "no_fear")
PASSES = ("first", "relabel", "adjudicate")
WORD_RE = re.compile(r"[a-z0-9']+")
LABEL_COLUMNS = (
    "article_id",
    "pass_",
    "relevant",
    "stance",
    "unsure",
    "note",
    "guide_version",
    "annotator",
    "labelled_at",
)


class LabelError(ValueError):
    """A label that would break the schema or the licence rule."""


class LabelEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    article_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    pass_: Literal["first", "relabel", "adjudicate"]
    relevant: bool
    stance: Literal["fear", "neutral_mixed", "no_fear"] | None
    unsure: bool = False
    note: str = ""
    guide_version: str = Field(pattern=r"^v\d+$")
    annotator: str = Field(min_length=1)
    labelled_at: datetime

    @model_validator(mode="after")
    def _stance_iff_relevant(self) -> LabelEvent:
        if self.relevant != (self.stance is not None):
            raise ValueError("stance is required when relevant, and must be empty otherwise")
        if self.labelled_at.tzinfo is None:
            raise ValueError("labelled_at must be timezone-aware")
        return self


def now_utc() -> datetime:
    return datetime.now(UTC)


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = WORD_RE.findall(text.casefold())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def quotes_article(note: str, article_text: str, n: int) -> bool:
    """True when the note shares any run of `n` words with the article text."""
    return bool(_ngrams(note, n) & _ngrams(article_text, n))


def check_note(note: str, article_text: str, max_chars: int, ngram: int) -> str:
    """The cleaned note, or LabelError if it is too long or quotes the article."""
    clean = " ".join(note.split())
    if len(clean) > max_chars:
        raise LabelError(f"note is {len(clean)} characters; the limit is {max_chars}")
    if quotes_article(clean, article_text, ngram):
        raise LabelError(f"note repeats {ngram}+ words of the article; use your own words")
    return clean


def append_jsonl(path: Path, event: BaseModel) -> None:
    """Append one event as a single O_APPEND write, then fsync.

    One write call per line keeps concurrent appends (phone + PC) from interleaving. If a crash
    left the last line unterminated, a newline is written first so the new line stays intact.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (event.model_dump_json() + NEWLINE).encode("utf-8")
    if path.exists() and path.stat().st_size and not _ends_with_newline(path):
        data = NEWLINE.encode("utf-8") + data
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0))
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def _ends_with_newline(path: Path) -> bool:
    with path.open("rb") as fh:
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) == NEWLINE.encode("utf-8")


def append_label(path: Path, event: LabelEvent) -> None:
    append_jsonl(path, event)


def read_events(path: Path, model: type[BaseModel]) -> list[dict]:
    """Validated events in file order, each with its 1-based line number as `seq`.

    A line that is not JSON at all is a torn write (crash mid-write, or a write still in
    progress) and is skipped; `torn_lines` counts them for `gold status`. A line that is JSON
    but breaks the schema is a real bug and fails loudly with its line number.
    """
    rows = []
    for i, line in _lines(path):
        try:
            data = json.loads(line)
        except ValueError:
            continue
        try:
            rows.append(model.model_validate(data).model_dump() | {"seq": i})
        except ValueError as exc:
            raise LabelError(f"{path.name} line {i}: {exc}") from exc
    return rows


def _lines(path: Path) -> list[tuple[int, str]]:
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8").split(NEWLINE)
    return [(i, line) for i, line in enumerate(raw, start=1) if line.strip()]


def torn_lines(path: Path) -> int:
    """Lines skipped as torn writes (not parseable JSON)."""
    count = 0
    for _, line in _lines(path):
        try:
            json.loads(line)
        except ValueError:
            count += 1
    return count


def load_labels(path: Path) -> pd.DataFrame:
    """Every human label event, validated, in file order (`seq`)."""
    return pd.DataFrame(read_events(path, LabelEvent), columns=[*LABEL_COLUMNS, "seq"])


def current(labels: pd.DataFrame, pass_: str) -> pd.DataFrame:
    """Latest event per article for one pass. "Latest" is file order, never the clock, so a
    system clock step can't let an older click win over a correction."""
    if pass_ not in PASSES:
        raise ValueError(f"unknown pass {pass_!r}")
    rows = labels[labels["pass_"] == pass_].sort_values("seq", kind="stable")
    return rows.drop_duplicates("article_id", keep="last").reset_index(drop=True)


def label_class(relevant: pd.Series, stance: pd.Series) -> pd.Series:
    """Single 4-way class: not_relevant, fear, neutral_mixed, no_fear."""
    return stance.where(relevant.astype(bool), "not_relevant")


def final_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """The gold labels: your first-pass label, replaced by your adjudication where one exists.

    `source` says which one each row is. Re-labels never enter the gold set (they only
    measure agreement)."""
    first = current(labels, "first").assign(source="first")
    adjudicated = current(labels, "adjudicate").assign(source="adjudicated")
    keep = first[~first["article_id"].isin(adjudicated["article_id"])]
    out = pd.concat([keep, adjudicated], ignore_index=True)
    return out.sort_values("article_id").reset_index(drop=True)
