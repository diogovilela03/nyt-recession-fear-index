"""Adjudication of disagreements between your first-pass labels and the reference model.

- **Queue:** articles where your first-pass class differs from the reference class, in draw
  order. Articles in the re-label set wait until you have re-labelled them, so seeing the
  reference label can't influence the blind re-label.
- **Blind:** the two candidate labels are shown as "Option A" and "Option B", in an order fixed
  by a hash of the article id, without saying which one is yours. You may also pick a label
  that neither option has.
- Decisions are `adjudicate` events in the same append-only label log; `final_labels` applies
  them on top of the first pass.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from fearindex.gold.agreement import paired

CLASS_TEXT = {
    "not_relevant": "Not relevant",
    "fear": "Relevant · fear",
    "neutral_mixed": "Relevant · neutral / mixed",
    "no_fear": "Relevant · no fear",
}


def disagreement_queue(
    first: pd.DataFrame,
    reference: pd.DataFrame,
    order: pd.Series,
    waiting: set[str],
) -> list[str]:
    """Ids where you and the reference disagree, by draw order, minus `waiting` ids."""
    both = paired(first, reference)
    ids = both.loc[both["class_a"] != both["class_b"], "article_id"]
    ids = [a for a in ids if a not in waiting]
    return sorted(ids, key=lambda a: int(order[a]))


def candidate_classes(first: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Per disagreeing article: your class (`class_a`) and the reference class (`class_b`)."""
    return paired(first, reference).set_index("article_id")[["class_a", "class_b"]]


def blind_options(article_id: str, yours: str, reference: str) -> tuple[str, str]:
    """The two classes as (Option A, Option B), order fixed by a hash of the id."""
    flip = int(hashlib.sha256(article_id.encode("utf-8")).hexdigest(), 16) % 2 == 1
    return (reference, yours) if flip else (yours, reference)
