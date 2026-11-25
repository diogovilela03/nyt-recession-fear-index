"""Gold-set draw (PLAN.md 1.5): a uniform arm plus a stratified, keyword-enriched arm.

- **Uniform arm:** simple random sample of all articles, so the relevance rate is unbiased.
- **Enriched arm:** articles carrying a macro subject keyword, stratified by quarter x section
  group with proportional allocation (largest remainder), excluding the uniform picks.
- Every row stores its inclusion probability `pi` and design weight `1 / pi`:
  `pi = p_u + (1 - p_u) * p_h` inside the keyword pool, `p_u` outside it, where `p_u` is the
  uniform sampling rate and `p_h` the enriched rate among the stratum's pool articles left after
  the uniform draw (approximate: the uniform picks per stratum are themselves random).
- Weights are heavy-tailed (strata with no enriched quota keep weight ~N/200), so population
  rates should use the ratio (Hajek) estimator sum(w*y)/sum(w), not totals. Only the labelled
  subset enters an estimate; for a ratio estimator no rescaling for it is needed.
- The draw is shuffled into a random **labelling order**; order 1..dev is the dev split.

Only ids and design columns are stored; article text is joined locally at labelling time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fearindex.gold_config import DrawConfig

DRAW_COLUMNS = (
    "draw_order",
    "article_id",
    "split",
    "arm",
    "in_pool",
    "stratum",
    "quarter",
    "section_group",
    "pi",
    "weight",
)


class DrawError(ValueError):
    """The article table can't support the configured draw."""


def design_frame(articles: pd.DataFrame, subjects: tuple[str, ...]) -> pd.DataFrame:
    """One row per article with its stratum and keyword-pool flag, in a stable order."""
    wanted = set(subjects)
    in_pool = articles["subjects"].map(lambda s: bool(wanted.intersection(s)))
    quarter = pd.PeriodIndex(articles["session"], freq="Q").astype(str)
    out = pd.DataFrame(
        {
            "article_id": articles["article_id"].to_numpy(),
            "quarter": quarter,
            "section_group": articles["section_group"].to_numpy(),
            "in_pool": in_pool.to_numpy(),
        }
    )
    out = out.assign(stratum=out["quarter"] + "|" + out["section_group"])
    return out.sort_values("article_id", kind="stable").reset_index(drop=True)


def allocate(sizes: pd.Series, total: int) -> pd.Series:
    """Proportional allocation with largest-remainder rounding, capped at stratum size."""
    if total > sizes.sum():
        raise DrawError(f"enriched arm needs {total} articles, pool has {sizes.sum()}")
    exact = sizes / sizes.sum() * total
    base = np.floor(exact).astype(int)
    order = (exact - base).sort_values(ascending=False, kind="stable").index
    extra = pd.Series(0, index=sizes.index)
    extra.loc[order[: total - base.sum()]] = 1
    return (base + extra).clip(upper=sizes)


def _uniform(frame: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.Index:
    if n > len(frame):
        raise DrawError(f"uniform arm needs {n} articles, table has {len(frame)}")
    return pd.Index(rng.choice(frame.index.to_numpy(), size=n, replace=False))


def _enriched(
    frame: pd.DataFrame, taken: pd.Index, n: int, rng: np.random.Generator
) -> tuple[pd.Index, pd.Series]:
    """Stratified picks from the pool minus the uniform picks, and each stratum's rate p_h.

    p_h = quota / (pool rows left in the stratum after the uniform draw): the probability that
    a pool article not taken by the uniform arm is picked by the enriched arm."""
    left = frame[frame["in_pool"]].drop(taken, errors="ignore")
    sizes = left.groupby("stratum").size()
    quota = allocate(sizes, n)
    picks = [
        rng.choice(rows.index.to_numpy(), size=int(quota.get(s, 0)), replace=False)
        for s, rows in left.groupby("stratum", sort=True)
    ]
    rate = (quota / sizes).rename("p_h")
    return pd.Index(np.concatenate(picks) if picks else []), rate


def draw_gold(articles: pd.DataFrame, cfg: DrawConfig, dev: int) -> pd.DataFrame:
    """The gold draw: ids, arm, stratum, inclusion probability, weight, labelling order."""
    frame = design_frame(articles, cfg.enrich_subjects)
    rng = np.random.default_rng(cfg.seed)
    uniform = _uniform(frame, cfg.uniform, rng)
    enriched, rate = _enriched(frame, uniform, cfg.enriched, rng)
    p_u = cfg.uniform / len(frame)
    p_h = frame["stratum"].map(rate).fillna(0.0).where(frame["in_pool"], 0.0)
    pi = p_u + (1 - p_u) * p_h
    arm = pd.Series("uniform", index=uniform).reindex(
        uniform.append(enriched), fill_value="enriched"
    )
    drawn = frame.loc[arm.index].assign(arm=arm, pi=pi.loc[arm.index])
    order = rng.permutation(len(drawn)) + 1
    drawn = drawn.assign(
        draw_order=order,
        split=np.where(order <= dev, "dev", "test"),
        weight=1.0 / drawn["pi"],
    )
    return drawn.sort_values("draw_order")[list(DRAW_COLUMNS)].reset_index(drop=True)


def draw_summary(draw: pd.DataFrame) -> dict:
    """Counts only (no text): arms, splits, pool share, quarters and groups covered."""
    return {
        "rows": len(draw),
        "by_arm": draw["arm"].value_counts().to_dict(),
        "by_split": draw["split"].value_counts().to_dict(),
        "by_section_group": draw["section_group"].value_counts().to_dict(),
        "in_pool": int(draw["in_pool"].sum()),
        "quarters": int(draw["quarter"].nunique()),
        "weight_range": [float(draw["weight"].min()), float(draw["weight"].max())],
    }
