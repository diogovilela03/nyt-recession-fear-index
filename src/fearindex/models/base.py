"""Scorer interface and the resumable score store (PLAN.md 2: batched, cached, resumable).

A score row is keyed by (article_id, model, model_rev, prompt_ver) and holds probabilities only:
p_relevant (NaN for tone models, which don't measure relevance) and p_fear / p_neutral_mixed /
p_no_fear, which sum to 1. No article text is ever stored.

The store is a directory of parquet chunks, one per batch, written durably; a crash loses at
most the batch in flight, and a rerun skips every key already on disk.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from fearindex.data.cache import write_parquet_durable

SCORE_COLUMNS = (
    "article_id",
    "model",
    "model_rev",
    "prompt_ver",
    "p_relevant",
    "p_fear",
    "p_neutral_mixed",
    "p_no_fear",
)
PROB_COLUMNS = ("p_fear", "p_neutral_mixed", "p_no_fear")
NO_PROMPT = "none"  # prompt_ver for models without a prompt (tone classifiers)


class ScoreError(ValueError):
    """Scores that break the schema (probabilities out of range or not summing to 1)."""


@dataclass(frozen=True)
class ModelId:
    key: str  # A, B, C, D, E
    model_rev: str
    prompt_ver: str = NO_PROMPT


class Scorer(Protocol):
    """Scores a batch of texts; returns a frame with p_relevant and the three stance columns."""

    model_id: ModelId

    def score(self, texts: list[str]) -> pd.DataFrame: ...


def validate_scores(frame: pd.DataFrame, tol: float = 1e-4) -> pd.DataFrame:
    probs = frame[list(PROB_COLUMNS)].to_numpy(dtype=float)
    if np.isnan(probs).any() or (probs < -tol).any() or (probs > 1 + tol).any():
        raise ScoreError("stance probabilities must be within [0, 1]")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        raise ScoreError("stance probabilities must sum to 1")
    rel = frame["p_relevant"].to_numpy(dtype=float)
    if ((rel < -tol) | (rel > 1 + tol)).any():
        raise ScoreError("p_relevant must be within [0, 1] or NaN")
    return frame


class ScoreStore:
    """Chunked parquet store for one model's scores: `<root>/<key>/part-NNNNNN.parquet`.

    `columns` defaults to the stance score schema; the Phase 8 sector tags use their own."""

    def __init__(self, root: Path, key: str, columns: tuple[str, ...] = SCORE_COLUMNS) -> None:
        self.dir = root / key
        self.columns = list(columns)

    def _parts(self) -> list[Path]:
        return sorted(self.dir.glob("part-*.parquet")) if self.dir.exists() else []

    def load(self) -> pd.DataFrame:
        parts = [pd.read_parquet(p) for p in self._parts()]
        if not parts:
            return pd.DataFrame(columns=self.columns)
        return pd.concat(parts, ignore_index=True)[self.columns]

    def done(self, model_id: ModelId) -> set[str]:
        rows = self.load()
        same = (rows["model_rev"] == model_id.model_rev) & (
            rows["prompt_ver"] == model_id.prompt_ver
        )
        return set(rows.loc[same, "article_id"])

    def append(self, frame: pd.DataFrame) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        index = len(self._parts())
        write_parquet_durable(frame[self.columns], self.dir / f"part-{index:06d}.parquet")

    def current(self, model_id: ModelId) -> pd.DataFrame:
        """Scores for exactly this model revision and prompt version, one row per article."""
        rows = self.load()
        same = (rows["model_rev"] == model_id.model_rev) & (
            rows["prompt_ver"] == model_id.prompt_ver
        )
        return rows[same].drop_duplicates("article_id", keep="last").reset_index(drop=True)


def batches(items: pd.DataFrame, size: int) -> Iterable[pd.DataFrame]:
    for start in range(0, len(items), size):
        yield items.iloc[start : start + size]


def _score_batch(
    scorer: Scorer, batch: pd.DataFrame, validate: Callable[[pd.DataFrame], pd.DataFrame]
) -> pd.DataFrame:
    probs = scorer.score(batch["text"].tolist()).reset_index(drop=True)
    mid = scorer.model_id
    frame = probs.assign(
        article_id=batch["article_id"].to_numpy(),
        model=mid.key,
        model_rev=mid.model_rev,
        prompt_ver=mid.prompt_ver,
    )
    return validate(frame)


def score_items(
    scorer: Scorer,
    items: pd.DataFrame,
    store: ScoreStore,
    batch_size: int,
    on_batch: Callable[[int, int], None] = lambda done, total: None,
    chunk_rows: int = 1,
    validate: Callable[[pd.DataFrame], pd.DataFrame] = validate_scores,
) -> int:
    """Score every item (article_id, text) not yet in the store; returns how many were scored.

    Batches are buffered and written as one parquet chunk once `chunk_rows` rows are pending
    (default: every batch), so a crash loses at most one chunk and a rerun resumes.
    """
    todo = items[~items["article_id"].isin(store.done(scorer.model_id))]
    scored, pending = 0, []
    for batch in batches(todo, batch_size):
        pending.append(_score_batch(scorer, batch, validate))
        scored += len(batch)
        if sum(map(len, pending)) >= chunk_rows:
            store.append(pd.concat(pending, ignore_index=True))
            pending = []
        on_batch(scored, len(todo))
    if pending:
        store.append(pd.concat(pending, ignore_index=True))
    return scored


def by_length(items: pd.DataFrame) -> pd.DataFrame:
    """Items ordered by text length (less padding per batch); ties keep their order."""
    order = items["text"].str.len().to_numpy().argsort(kind="stable")
    return items.iloc[order].reset_index(drop=True)
