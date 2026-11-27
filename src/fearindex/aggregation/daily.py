"""Per-session raw values (PLAN.md 1.6).

Article score s = P(fear) - P(no_fear), in [-1, 1], positive = fear. A session's raw value is
the weighted mean of its article scores, weighted by P(relevant). `n_rel` is the sum of the
weights (an expected count of relevant articles); `n_eff` = (sum w)^2 / sum w^2 is the Kish
effective sample size of the weighted mean, and sets the Kalman observation variance r / n_eff
(the variance of a weighted mean of independent scores with common variance r).
Attention share is the mean P(relevant) over all of a session's articles. Every session of the
study window is a row; sessions without scored articles have NaN values and zero counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class AggregationError(ValueError):
    """Inputs that can't form a daily index (unweighted scores, sessions off the grid)."""


def article_scores(scores: pd.DataFrame) -> pd.Series:
    """s = P(fear) - P(no_fear) per row."""
    return scores["p_fear"] - scores["p_no_fear"]


def _grid(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(index=pd.DatetimeIndex(sessions, name="session"))


def _on_grid(articles: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    base = articles[["article_id", "session"]]
    if (off := int((~base["session"].isin(sessions)).sum())) > 0:
        raise AggregationError(f"{off} articles have a session outside the trading-day grid")
    return base


def daily_values(
    scores: pd.DataFrame,
    weights: pd.DataFrame,
    articles: pd.DataFrame,
    sessions: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Per session: n_articles, n_scored, n_rel, n_eff, raw (weighted) and raw_unweighted.

    `scores` holds one model's rows (article_id, p_fear, p_no_fear); `weights` holds
    (article_id, w) with w = P(relevant) from the weighting model."""
    base = _on_grid(articles, sessions)
    rows = scores[["article_id", "p_fear", "p_no_fear"]].merge(base, on="article_id")
    rows = rows.merge(weights[["article_id", "w"]], on="article_id", how="left")
    if (unweighted := int(rows["w"].isna().sum())) > 0:
        raise AggregationError(f"{unweighted} scored articles have no relevance weight")
    rows = rows.assign(score=article_scores(rows)).assign(
        ws=lambda f: f["w"] * f["score"], w2=lambda f: f["w"] ** 2
    )
    per = rows.groupby("session").agg(
        n_scored=("article_id", "size"),
        n_rel=("w", "sum"),
        w2=("w2", "sum"),
        ws=("ws", "sum"),
        raw_unweighted=("score", "mean"),
    )
    out = _grid(sessions).join(base.groupby("session").size().rename("n_articles")).join(per)
    counts = out[["n_articles", "n_scored"]].fillna(0).astype(int)
    n_rel = out["n_rel"].fillna(0.0)
    positive = n_rel.where(n_rel > 0)
    raw = np.where(n_rel > 0, out["ws"] / positive, np.nan)
    n_eff = (positive**2 / out["w2"]).fillna(0.0)
    return counts.assign(n_rel=n_rel, n_eff=n_eff, raw=raw, raw_unweighted=out["raw_unweighted"])


def attention_share(
    relevance: pd.DataFrame, articles: pd.DataFrame, sessions: pd.DatetimeIndex
) -> pd.Series:
    """Mean P(relevant) over each session's articles (NaN where a session has none).

    `relevance` must cover every article: (article_id, p_relevant)."""
    base = _on_grid(articles, sessions)
    rows = base.merge(relevance[["article_id", "p_relevant"]], on="article_id", how="left")
    if (missing := int(rows["p_relevant"].isna().sum())) > 0:
        raise AggregationError(f"{missing} articles have no relevance score for attention share")
    share = rows.groupby("session")["p_relevant"].mean()
    return _grid(sessions).join(share.rename("attention"))["attention"]
