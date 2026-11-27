"""One model's daily index: raw values -> in-sample Kalman fit -> filtered index and benchmarks.

Output columns per session: n_articles, n_scored, n_rel, n_eff, raw, raw_unweighted, attention,
kalman, kalman_sd, kalman_lo, kalman_hi, ewma, z_kalman, z_attention. Every column at session t
uses data up to t only; the Kalman parameter comes from in-sample sessions and is then fixed.
"""

from __future__ import annotations

import pandas as pd

from fearindex.aggregation.daily import attention_share, daily_values
from fearindex.aggregation.kalman import KalmanFit, fit_lambda, kalman_filter
from fearindex.aggregation.smooth import ewma, expanding_z
from fearindex.aggregation_config import AggregationConfig


def fit_in_sample(daily: pd.DataFrame, in_sample_end: pd.Timestamp, bounds) -> KalmanFit:
    """Fit lambda on sessions up to `in_sample_end` only."""
    sample = daily[daily.index <= in_sample_end]
    return fit_lambda(sample["raw"].to_numpy(float), sample["n_eff"].to_numpy(float), bounds)


def build_index(
    daily: pd.DataFrame, attention: pd.Series, fit: KalmanFit, cfg: AggregationConfig
) -> pd.DataFrame:
    """Filtered index, band, EWMA and expanding z-scores from fixed parameters."""
    level, sd = kalman_filter(daily["raw"].to_numpy(float), daily["n_eff"].to_numpy(float), fit)
    band = cfg.kalman.band_z * sd
    out = daily.assign(
        attention=attention,
        kalman=level,
        kalman_sd=sd,
        kalman_lo=level - band,
        kalman_hi=level + band,
        ewma=ewma(daily["raw"], cfg.ewma_halflife),
    )
    return out.assign(
        z_kalman=expanding_z(out["kalman"], cfg.zscore_min_periods),
        z_attention=expanding_z(out["attention"], cfg.zscore_min_periods),
    )


def model_index(
    scores: pd.DataFrame,
    weights: pd.DataFrame,
    relevance: pd.DataFrame,
    articles: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    cfg: AggregationConfig,
) -> tuple[pd.DataFrame, KalmanFit]:
    """Daily index for one model's scores; `weights` is (article_id, w), `relevance` is the
    attention model's (article_id, p_relevant) for every article."""
    daily = daily_values(scores, weights, articles, sessions)
    fit = fit_in_sample(daily, pd.Timestamp(cfg.in_sample_end), cfg.kalman.log10_lambda_bounds)
    attention = attention_share(relevance, articles, sessions)
    return build_index(daily, attention, fit, cfg), fit
