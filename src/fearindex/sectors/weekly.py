"""Weekly sector fear series (PLAN 1.9).

An article i with E relevance w_i, fear score s_i = p_fear - p_no_fear and sector probabilities
p_ik adds, in its week, w_i p_ik s_i to sector k's fear sum, w_i p_ik to its weight sum and p_ik
to its volume (an expected count of articles about k). Weekly fear for k is an EWM of the fear
sums divided by an EWM of the weight sums: a weighted mean over recent weeks that is causal and
copes with the many weeks that have no article about k. A week is labelled by its last session,
the close at which its value is known.
"""

from __future__ import annotations

import pandas as pd

from fearindex.sectors_config import SectorsConfig


def week_last_session(sessions: pd.DatetimeIndex, week_end: str) -> pd.Series:
    """Map each session to the last session of its week (e.g. Thursday when Friday is a holiday)."""
    period = sessions.to_period(week_end)
    last = pd.Series(sessions, index=sessions).groupby(period).transform("max")
    return pd.Series(last.to_numpy(), index=sessions, name="week")


def weekly_sums(
    tags: pd.DataFrame,
    relevant: pd.DataFrame,
    articles: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    cfg: SectorsConfig,
) -> pd.DataFrame:
    """Per week and sector: fear sum S_<k>, weight sum W_<k>, volume V_<k> (zero when empty)."""
    weeks = week_last_session(sessions, cfg.weekly.week_end)
    rows = relevant.merge(tags, on="article_id").merge(articles[["article_id", "session"]])
    rows = rows[rows["session"].isin(sessions)]
    week = weeks.reindex(rows["session"]).to_numpy()
    score = rows["p_fear"] - rows["p_no_fear"]
    parts = {}
    for k in cfg.sectors:
        mass = rows[f"p_{k}"]
        parts[f"S_{k}"] = (rows["p_relevant"] * mass * score).groupby(week).sum()
        parts[f"W_{k}"] = (rows["p_relevant"] * mass).groupby(week).sum()
        parts[f"V_{k}"] = mass.groupby(week).sum()
    grid = pd.DatetimeIndex(weeks.unique(), name="week")
    return pd.DataFrame(parts).reindex(grid).fillna(0.0)


def sector_fear(sums: pd.DataFrame, cfg: SectorsConfig) -> pd.DataFrame:
    """EWM-weighted fear per sector (NaN until the sector's first article)."""
    hl = cfg.weekly.ewm_halflife_weeks
    out = {}
    for k in cfg.sectors:
        num = sums[f"S_{k}"].ewm(halflife=hl).mean()
        den = sums[f"W_{k}"].ewm(halflife=hl).mean()
        out[k] = (num / den.where(den > 0)).rename(k)
    return pd.DataFrame(out, index=sums.index)


def volume_table(
    sums: pd.DataFrame, in_sample_end: pd.Timestamp, cfg: SectorsConfig
) -> pd.DataFrame:
    """In-sample expected articles per week for each sector, and whether it is kept."""
    sample = sums[sums.index <= in_sample_end]
    rows = []
    for k, sector in cfg.sectors.items():
        per_week = float(sample[f"V_{k}"].mean())
        rows.append(
            {
                "letter": k,
                "sector": sector.name,
                "etf": sector.etf,
                "articles_in_sample": float(sample[f"V_{k}"].sum()),
                "per_week": per_week,
                "share_weeks_with_any": float((sample[f"V_{k}"] >= 0.5).mean()),
                "kept": per_week >= cfg.weekly.min_volume_per_week,
            }
        )
    return pd.DataFrame(rows)
