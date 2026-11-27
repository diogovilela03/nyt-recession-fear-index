"""Causal smoothers and scores: EWMA benchmark and expanding-window z-scores (PLAN.md 1.6).

Both use only values up to each session: the EWMA carries its last value over missing
sessions, and the z-score's mean and standard deviation come from an expanding window.
"""

from __future__ import annotations

import pandas as pd


def ewma(values: pd.Series, halflife: float) -> pd.Series:
    """Exponentially weighted mean with the given half-life in sessions; NaNs are skipped."""
    smoothed = values.ewm(halflife=halflife, ignore_na=True).mean()
    return smoothed.ffill()


def expanding_z(values: pd.Series, min_periods: int) -> pd.Series:
    """(x_t - mean(x_<=t)) / std(x_<=t); NaN until `min_periods` values have been seen."""
    window = values.expanding(min_periods=min_periods)
    return (values - window.mean()) / window.std()
