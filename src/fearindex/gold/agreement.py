"""Label agreement: Cohen's kappa between two passes (self re-label, or human vs reference).

Three views, as fixed in PLAN.md 1.5: relevance on all shared articles, stance on articles both
passes call relevant, and the single 4-way class. The disagreement log holds ids and labels only.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from fearindex.gold.labels import label_class


def cohen_kappa(a: Sequence, b: Sequence) -> float | None:
    """Cohen's kappa; None when undefined (no items, or both raters use a single class)."""
    if len(a) != len(b):
        raise ValueError("both raters must label the same items")
    if not len(a):
        return None
    table = pd.crosstab(pd.Series(list(a), name="a"), pd.Series(list(b), name="b"))
    labels = table.index.union(table.columns)
    table = table.reindex(index=labels, columns=labels, fill_value=0)
    n = table.to_numpy().sum()
    observed = table.to_numpy().trace() / n
    expected = (table.sum(axis=1) * table.sum(axis=0)).sum() / n**2
    if expected == 1:
        return None
    return float((observed - expected) / (1 - expected))


def paired(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Shared articles with both passes' labels side by side."""
    cols = ["article_id", "relevant", "stance"]
    both = first[cols].merge(second[cols], on="article_id", suffixes=("_a", "_b"))
    return both.assign(
        class_a=label_class(both["relevant_a"], both["stance_a"]),
        class_b=label_class(both["relevant_b"], both["stance_b"]),
    )


def agreement(first: pd.DataFrame, second: pd.DataFrame) -> dict:
    both = paired(first, second)
    rel = both[both["relevant_a"].astype(bool) & both["relevant_b"].astype(bool)]
    return {
        "n": len(both),
        "relevance_kappa": cohen_kappa(both["relevant_a"], both["relevant_b"]),
        "stance_kappa": cohen_kappa(rel["stance_a"], rel["stance_b"]),
        "stance_n": len(rel),
        "class_kappa": cohen_kappa(both["class_a"], both["class_b"]),
        "class_agreement": float((both["class_a"] == both["class_b"]).mean())
        if len(both)
        else None,
    }


def disagreements(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    both = paired(first, second)
    return both.loc[both["class_a"] != both["class_b"], ["article_id", "class_a", "class_b"]]


def meets_target(result: dict, target: float, required_n: int) -> bool:
    """All `required_n` re-labels done, and both relevance and stance kappa >= target."""
    if result["n"] < required_n:
        return False
    values = (result["relevance_kappa"], result["stance_kappa"])
    return all(v is not None and v >= target for v in values)
