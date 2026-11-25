"""Which article to label next: first pass in draw order, then the fixed re-label set.

Paths for every gold artifact live here too, so the CLI and the labeller agree on them.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GoldPaths:
    root: Path
    version: str

    @property
    def draw(self) -> Path:
        return self.root / f"draw_{self.version}.parquet"

    @property
    def draw_summary(self) -> Path:
        return self.root / f"draw_{self.version}.json"

    @property
    def labels(self) -> Path:
        return self.root / f"labels_{self.version}.jsonl"

    @property
    def relabel(self) -> Path:
        return self.root / f"relabel_{self.version}.parquet"

    @property
    def agreement(self) -> Path:
        return self.root / f"agreement_{self.version}.json"

    @property
    def disagreements(self) -> Path:
        return self.root / f"disagreements_{self.version}.csv"

    @property
    def reference(self) -> Path:
        return self.root / f"reference_{self.version}.jsonl"

    def agreement_for(self, against: str) -> tuple[Path, Path]:
        """(agreement json, disagreement csv) for `relabel` or `reference`."""
        if against == "relabel":
            return self.agreement, self.disagreements
        return (
            self.root / f"agreement_{against}_{self.version}.json",
            self.root / f"disagreements_{against}_{self.version}.csv",
        )


class RelabelNotReady(RuntimeError):
    """Too few first labels to fix the re-label set."""


def select_relabel(first: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """A random, fixed set of `n` first-pass labelled articles, in a random re-label order.

    Fixing the set early is harmless (you never see which articles are in it while
    labelling); the pass itself opens only once every article in it is `min_days` old."""
    if len(first) < n:
        raise RelabelNotReady(f"{len(first)} first labels; label {n} articles first")
    pool = first.sort_values("article_id")
    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(len(pool), size=n, replace=False))
    order = rng.permutation(n) + 1
    return pd.DataFrame(
        {"relabel_order": order, "article_id": pool.iloc[picks]["article_id"].to_numpy()}
    )


def relabel_opens_at(first: pd.DataFrame, relabel_ids: list[str], min_days: int) -> datetime:
    """When the newest first label in the set is `min_days` old (the pass opens then)."""
    times = first.loc[first["article_id"].isin(relabel_ids), "labelled_at"]
    return max(times) + timedelta(days=min_days)
