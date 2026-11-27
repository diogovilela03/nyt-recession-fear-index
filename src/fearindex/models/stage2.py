"""Phase 5 stage 2: which articles the LLM (E) scores, from D's relevance scores.

Per trading session, E takes the articles D rates most relevant: those with
p_relevant >= threshold, best first, at most `cap` per session, and always the session's top
`floor` articles, so no session goes unobserved. Each session's pick uses only
that session's articles, so there is no look-ahead. The threshold and cap are chosen from
in-sample sessions only (`in_sample_report`), then frozen in configs/models.yaml.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class Stage2Error(ValueError):
    """Stage-2 inputs are incomplete (articles without D scores) or the plan is not frozen."""


def with_sessions(d_scores: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    """D's p_relevant joined to each article's session; every article must have a D score."""
    base = articles[["article_id", "session"]]
    out = base.merge(d_scores[["article_id", "p_relevant"]], on="article_id", how="left")
    if (missing := int(out["p_relevant"].isna().sum())) > 0:
        raise Stage2Error(f"{missing} articles have no D score: finish `score corpus -m D` first")
    return out


def select(scored: pd.DataFrame, threshold: float, cap: int, floor: int = 0) -> pd.DataFrame:
    """Per session, ranked by p_relevant (ties by article_id): the top `floor` articles, plus
    any others with p_relevant >= threshold; never more than `cap` in total."""
    ranked = scored.sort_values(
        ["session", "p_relevant", "article_id"], ascending=[True, False, True]
    )
    rank = ranked.groupby("session", sort=False).cumcount()
    above = ranked["p_relevant"] >= threshold
    keep = (rank < cap) & ((rank < floor) | above)
    return ranked[keep.to_numpy()].reset_index(drop=True)


def coverage(scored: pd.DataFrame, chosen: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per session: filtered articles, articles above threshold, and articles E scores."""
    counts = scored.groupby("session").agg(
        n_articles=("article_id", "size"),
        n_above=("p_relevant", lambda p: int((p >= threshold).sum())),
    )
    n_e = chosen.groupby("session").size().rename("n_llm")
    out = counts.join(n_e, how="left").fillna({"n_llm": 0}).astype(int)
    return out.reset_index()


def in_sample_report(
    scored: pd.DataFrame,
    in_sample_end: pd.Timestamp,
    thresholds: tuple[float, ...],
    caps: tuple[int, ...],
    floor: int = 0,
) -> list[dict[str, float]]:
    """For each (threshold, cap) at the given floor, in-sample sessions only: articles above
    threshold per session, how many E would score, the share of above-threshold articles it
    covers, and the shares of sessions the cap cuts and that get no E article at all."""
    sample = scored[scored["session"] <= in_sample_end]
    return [_report_row(sample, t, cap, floor) for t in thresholds for cap in caps]


def _report_row(sample: pd.DataFrame, t: float, cap: int, floor: int) -> dict[str, float]:
    cov = coverage(sample, select(sample, t, cap, floor), t)
    above, taken = cov["n_above"].to_numpy(), cov["n_llm"].to_numpy()
    any_rows = len(cov) > 0
    return {
        "threshold": t,
        "cap": cap,
        "floor": floor,
        "articles_per_session": float(above.sum() / max(len(cov), 1)),
        "llm_articles_in_sample": int(taken.sum()),
        "share_covered": float(np.minimum(above, cap).sum() / max(above.sum(), 1)),
        "share_days_capped": float((above > cap).mean()) if any_rows else 0.0,
        "share_days_empty": float((taken == 0).mean()) if any_rows else 0.0,
    }
