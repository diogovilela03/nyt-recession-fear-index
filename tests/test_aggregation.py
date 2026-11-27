"""Phase 6: daily values, Kalman filter (closed-form cases), smoothers and the truncation test."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from fearindex.aggregation import daily, kalman, pipeline, smooth
from fearindex.aggregation_config import load_aggregation_config
from fearindex.trading_calendar import SessionCalendar

ACFG = load_aggregation_config()
SESSIONS = SessionCalendar.load("XNYS", date(2022, 1, 3), date(2023, 12, 29)).sessions(
    date(2022, 1, 3), date(2023, 12, 29)
)


def synthetic(seed: int = 0, per_session: int = 6):
    """Articles on real NYSE sessions with a slowly moving true fear level (no real text)."""
    rng = np.random.default_rng(seed)
    sess = np.repeat(SESSIONS[::2], per_session)  # every other session has articles
    n = len(sess)
    ids = [f"art{i:05d}" for i in range(n)]
    level = np.cumsum(rng.normal(0, 0.02, len(SESSIONS[::2])))
    fear = np.clip(0.3 + np.repeat(level, per_session) + rng.normal(0, 0.1, n), 0.01, 0.9)
    no_fear = (1 - fear) * 0.5
    articles = pd.DataFrame({"article_id": ids, "session": sess})
    scores = pd.DataFrame({"article_id": ids, "p_fear": fear, "p_no_fear": no_fear})
    relevance = pd.DataFrame({"article_id": ids, "p_relevant": rng.uniform(0, 1, n)})
    weights = relevance.rename(columns={"p_relevant": "w"})
    return articles, scores, weights, relevance


# --- daily values -----------------------------------------------------------------------------


def test_daily_values_weighted_mean_counts_and_empty_sessions() -> None:
    grid = SESSIONS[:3]
    arts = pd.DataFrame({"article_id": ["a", "b", "c"], "session": [grid[0], grid[0], grid[2]]})
    scores = pd.DataFrame({"article_id": ["a", "b"], "p_fear": [0.8, 0.2], "p_no_fear": [0.1, 0.6]})
    weights = pd.DataFrame({"article_id": ["a", "b", "c"], "w": [0.75, 0.25, 0.5]})
    out = daily.daily_values(scores, weights, arts, grid)
    first = out.loc[grid[0]]
    assert first["raw"] == pytest.approx(0.75 * 0.7 + 0.25 * -0.4)
    assert first["raw_unweighted"] == pytest.approx(0.15) and first["n_rel"] == 1.0
    assert first["n_eff"] == pytest.approx(1.0 / (0.75**2 + 0.25**2))  # Kish: 1.6
    assert out["n_eff"].iloc[1:].eq(0.0).all()
    assert out["n_articles"].tolist() == [2, 0, 1] and out["n_scored"].tolist() == [2, 0, 0]
    assert np.isnan(out.loc[grid[1], "raw"]) and np.isnan(out.loc[grid[2], "raw"])


def test_daily_values_refuses_unweighted_scores_and_off_grid_sessions() -> None:
    arts, scores, weights, _ = synthetic()
    with pytest.raises(daily.AggregationError, match="no relevance weight"):
        daily.daily_values(scores, weights.head(10), arts, SESSIONS)
    with pytest.raises(daily.AggregationError, match="outside the trading-day grid"):
        daily.daily_values(scores, weights, arts, SESSIONS[:100])


def test_attention_share_is_mean_relevance_and_needs_every_article() -> None:
    arts, _, _, rel = synthetic()
    share = daily.attention_share(rel, arts, SESSIONS)
    first = arts["session"].iloc[0]
    expected = rel[arts["session"] == first]["p_relevant"].mean()
    assert share.loc[first] == pytest.approx(expected) and np.isnan(share.loc[SESSIONS[1]])
    with pytest.raises(daily.AggregationError, match="no relevance score"):
        daily.attention_share(rel.head(5), arts, SESSIONS)


# --- Kalman -----------------------------------------------------------------------------------


def test_kalman_with_zero_state_noise_is_the_running_weighted_mean() -> None:
    y = np.array([1.0, np.nan, 3.0, 2.0])
    n = np.array([1.0, 0.0, 3.0, 2.0])
    level, sd = kalman.kalman_filter(y, n, kalman.KalmanFit(lam=0.0, r=2.0, n_obs=2, loglik=0))
    assert level[2] == pytest.approx((1 + 9) / 4) and level[3] == pytest.approx((1 + 9 + 4) / 6)
    assert sd[3] == pytest.approx(np.sqrt(2.0 / 6)) and level[1] == level[0]


def test_kalman_variance_converges_to_the_riccati_steady_state() -> None:
    fit = kalman.KalmanFit(lam=0.05, r=0.4, n_obs=0, loglik=0)
    y, n = np.zeros(500), np.full(500, 4.0)
    _, sd = kalman.kalman_filter(y, n, fit)
    assert sd[-1] ** 2 == pytest.approx(kalman.steady_state_variance(0.05, 0.4, 4.0), rel=1e-9)


def test_kalman_gap_keeps_the_level_and_widens_the_band() -> None:
    fit = kalman.KalmanFit(lam=0.1, r=1.0, n_obs=0, loglik=0)
    y = np.array([np.nan, 0.5, np.nan, np.nan])
    level, sd = kalman.kalman_filter(y, np.array([0.0, 2.0, 0.0, 0.0]), fit)
    assert np.isnan(level[0]) and level[1] == level[3] == 0.5
    assert sd[3] ** 2 == pytest.approx(0.5 + 2 * 0.1)


def test_fit_lambda_recovers_the_signal_to_noise_ratio() -> None:
    rng = np.random.default_rng(1)
    lam, r, n = 0.05, 0.5, np.full(4000, 3.0)
    x = np.cumsum(rng.normal(0, np.sqrt(lam * r), len(n)))
    y = x + rng.normal(0, np.sqrt(r / n))
    fit = kalman.fit_lambda(y, n, ACFG.kalman.log10_lambda_bounds)
    assert fit.lam == pytest.approx(lam, rel=0.35) and fit.r == pytest.approx(r, rel=0.15)


def test_fit_lambda_needs_observations() -> None:
    with pytest.raises(kalman.KalmanError):
        kalman.fit_lambda(np.array([1.0, np.nan]), np.array([1.0, 0.0]), (-3.0, 1.0))


def test_pipeline_sets_observation_variance_from_n_eff_not_the_weight_sum() -> None:
    """Many small equal weights: n_rel is small but n_eff is the article count."""
    arts, scores, weights, rel = synthetic()
    small = weights.assign(w=0.01)
    frame, fit = pipeline.model_index(scores, small, rel, arts, SESSIONS, ACFG)
    obs = frame["n_scored"] > 0
    assert np.allclose(frame.loc[obs, "n_eff"], 6.0) and frame.loc[obs, "n_rel"].lt(0.1).all()
    sample = frame[frame.index <= pd.Timestamp(ACFG.in_sample_end)]
    expected = kalman.fit_lambda(
        sample["raw"].to_numpy(float),
        sample["n_eff"].to_numpy(float),
        ACFG.kalman.log10_lambda_bounds,
    )
    assert fit == expected


# --- smoothers --------------------------------------------------------------------------------


def test_ewma_carries_over_gaps_and_zscore_waits_for_min_periods() -> None:
    s = pd.Series([np.nan, 1.0, np.nan, 3.0, 2.0])
    e = smooth.ewma(s, halflife=1.0)
    assert np.isnan(e.iloc[0]) and e.iloc[2] == e.iloc[1] == 1.0
    z = smooth.expanding_z(pd.Series([1.0, 2.0, 3.0, 4.0]), min_periods=3)
    assert z.iloc[:2].isna().all() and z.iloc[2] == pytest.approx(1.0)


# --- truncation (no look-ahead) ----------------------------------------------------------------


def _truncate(frame: pd.DataFrame, arts: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    keep = set(arts.loc[arts["session"] <= t, "article_id"])
    return frame[frame["article_id"].isin(keep)]


@pytest.mark.parametrize("t_index", [300, 420, len(SESSIONS) - 1])
def test_index_at_t_from_data_up_to_t_equals_the_full_run(t_index: int) -> None:
    """Sessions after in_sample_end: the whole pipeline, refit included, on data <= t
    reproduces the full run's row t exactly (PLAN Phase 6 acceptance)."""
    arts, scores, weights, rel = synthetic()
    t = SESSIONS[t_index]
    assert t > pd.Timestamp(ACFG.in_sample_end)
    full, fit_full = pipeline.model_index(scores, weights, rel, arts, SESSIONS, ACFG)
    a_t = arts[arts["session"] <= t]
    part, fit_part = pipeline.model_index(
        _truncate(scores, arts, t),
        _truncate(weights, arts, t),
        _truncate(rel, arts, t),
        a_t,
        SESSIONS[t >= SESSIONS],
        ACFG,
    )
    assert fit_part == fit_full
    pd.testing.assert_series_equal(part.loc[t], full.loc[t])


def test_fixed_parameters_make_every_in_sample_row_causal_too() -> None:
    arts, scores, weights, rel = synthetic()
    full, fit = pipeline.model_index(scores, weights, rel, arts, SESSIONS, ACFG)
    t = SESSIONS[100]
    a_t = arts[arts["session"] <= t]
    grid = SESSIONS[t >= SESSIONS]
    d_t = daily.daily_values(_truncate(scores, arts, t), _truncate(weights, arts, t), a_t, grid)
    part = pipeline.build_index(
        d_t, daily.attention_share(_truncate(rel, arts, t), a_t, grid), fit, ACFG
    )
    pd.testing.assert_frame_equal(part, full.loc[:t])
