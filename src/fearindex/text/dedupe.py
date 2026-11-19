"""Near-duplicate removal (republished/updated versions of the same story).

Two texts are duplicates when the Jaccard similarity of their word shingles reaches the
threshold. Comparisons run only against articles already kept within the last `window_days`,
in publication order, so the **earliest** version survives: a later copy adds no new
information and dropping it never uses the future. Exact repeats of an earlier kept text
(recurring series templates) are dropped at any distance, again looking backwards only.
Casefolding and punctuation removal apply to the comparison key only; the stored text is
unchanged.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence

import numpy as np
import pandas as pd

WORD_RE = re.compile(r"\w+")


def words_of(text: str) -> tuple[str, ...]:
    """Comparison key: casefolded word tokens (punctuation and spacing ignored)."""
    return tuple(WORD_RE.findall(text.casefold()))


def shingles(text: str, size: int) -> frozenset[tuple[str, ...]]:
    return shingles_of(words_of(text), size)


def shingles_of(words: tuple[str, ...], size: int) -> frozenset[tuple[str, ...]]:
    if len(words) < size:
        return frozenset({words}) if words else frozenset()
    return frozenset(words[i : i + size] for i in range(len(words) - size + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _check_sorted(stamps: np.ndarray) -> None:
    if len(stamps) > 1 and (np.diff(stamps) < np.timedelta64(0)).any():
        raise ValueError("times must be sorted ascending")


def repeat_mask(texts: Sequence[str]) -> np.ndarray:
    """True where a text exactly repeats an earlier one (any distance; input in time order)."""
    seen: set[tuple[str, ...]] = set()
    mask = np.zeros(len(texts), dtype=bool)
    for i, text in enumerate(texts):
        key = words_of(text)
        mask[i] = key in seen
        seen.add(key)
    return mask


def duplicate_mask(
    texts: Sequence[str],
    times: Sequence[np.datetime64],
    shingle_words: int,
    threshold: float,
    window_days: int,
) -> np.ndarray:
    """True where an item near-duplicates an earlier kept item within the window.
    `times` must be non-decreasing."""
    stamps = np.asarray(times, dtype="datetime64[ns]")
    _check_sorted(stamps)
    window = np.timedelta64(window_days, "D")
    kept: deque[tuple[np.datetime64, frozenset, int]] = deque()
    mask = np.zeros(len(texts), dtype=bool)
    for i, (text, stamp) in enumerate(zip(texts, stamps, strict=True)):
        while kept and stamp - kept[0][0] > window:
            kept.popleft()
        current = shingles(text, shingle_words)
        mask[i] = _matches_any(current, kept, threshold)
        if not mask[i]:
            kept.append((stamp, current, len(current)))
    return mask


def _matches_any(
    current: frozenset, kept: deque[tuple[np.datetime64, frozenset, int]], threshold: float
) -> bool:
    size = len(current)
    for _, other, other_size in kept:
        # Jaccard <= min/max of the set sizes, so skip pairs that can't reach the threshold.
        if min(size, other_size) < threshold * max(size, other_size):
            continue
        if jaccard(current, other) >= threshold:
            return True
    return False


def _in_time_order(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["published_utc", "article_id"], kind="mergesort")


def drop_exact_repeats(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = _in_time_order(frame)
    return ordered[~repeat_mask(ordered["text"].tolist())].reset_index(drop=True)


def drop_near_duplicates(
    frame: pd.DataFrame, shingle_words: int, threshold: float, window_days: int
) -> pd.DataFrame:
    ordered = _in_time_order(frame)
    mask = duplicate_mask(
        ordered["text"].tolist(),
        ordered["published_utc"].dt.tz_localize(None).to_numpy(),
        shingle_words,
        threshold,
        window_days,
    )
    return ordered[~mask].reset_index(drop=True)
