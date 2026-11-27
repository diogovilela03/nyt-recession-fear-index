"""Local-level Kalman filter with per-session observation variance r / n_t (PLAN.md 1.6).

n_t is the effective number of articles behind y_t (the pipeline passes Kish n_eff).

    state:        x_t = x_{t-1} + eta_t,   eta_t ~ N(0, lambda * r)
    observation:  y_t = x_t + eps_t,       eps_t ~ N(0, r / n_t)

One parameter, the signal-to-noise ratio lambda, is fitted by maximum likelihood with r
concentrated out; the fit uses in-sample sessions only. Sessions without an observation
(n_t = 0 or y_t missing) get the prediction step only, so the band widens. The first
observation initialises the state exactly (a diffuse prior), and is not part of the likelihood.
Only filtered estimates are produced: each value uses observations up to that session.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


class KalmanError(ValueError):
    """Too few observations to fit or run the filter."""


@dataclass(frozen=True)
class KalmanFit:
    lam: float  # lambda = state variance / per-article observation variance
    r: float  # per-article observation variance (variance of one article-weight unit)
    n_obs: int  # observations in the likelihood (excludes the initialising one)
    loglik: float  # concentrated log-likelihood, constants dropped


@dataclass(frozen=True)
class _Pass:
    level: np.ndarray  # filtered mean (NaN before the first observation)
    scaled_var: np.ndarray  # filtered variance divided by r
    sum_v2_f: float
    sum_log_f: float
    m: int


def _observed(y: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.isfinite(y) & (n > 0)


def _filter_pass(y: np.ndarray, n: np.ndarray, lam: float) -> _Pass:
    """One forward pass at r = 1 (variances scale linearly with r)."""
    level, var = np.full(len(y), np.nan), np.full(len(y), np.nan)
    obs = _observed(y, n)
    a = p = None
    sum_v2_f = sum_log_f = 0.0
    m = 0
    for t in range(len(y)):
        if a is None:
            if obs[t]:
                a, p = float(y[t]), 1.0 / float(n[t])
        else:
            p = p + lam
            if obs[t]:
                f = p + 1.0 / float(n[t])
                v = float(y[t]) - a
                a, p = a + p / f * v, p - p * p / f
                sum_v2_f, sum_log_f, m = sum_v2_f + v * v / f, sum_log_f + np.log(f), m + 1
        if a is not None:
            level[t], var[t] = a, p
    return _Pass(level, var, sum_v2_f, sum_log_f, m)


def _concentrated(run: _Pass) -> tuple[float, float]:
    """(r_hat, concentrated log-likelihood)."""
    r_hat = run.sum_v2_f / run.m
    return r_hat, -0.5 * (run.m * np.log(r_hat) + run.sum_log_f)


def fit_lambda(y: np.ndarray, n: np.ndarray, log10_bounds: tuple[float, float]) -> KalmanFit:
    """Maximum-likelihood lambda within the bounds (searched on log10 scale)."""
    if int(_observed(y, n).sum()) < 3:
        raise KalmanError("need at least 3 observed sessions to fit the Kalman filter")

    def neg_loglik(log10_lam: float) -> float:
        return -_concentrated(_filter_pass(y, n, 10.0**log10_lam))[1]

    best = minimize_scalar(
        neg_loglik, bounds=log10_bounds, method="bounded", options={"xatol": 1e-4}
    )
    lam = 10.0 ** float(best.x)
    run = _filter_pass(y, n, lam)
    r_hat, loglik = _concentrated(run)
    return KalmanFit(lam=lam, r=float(r_hat), n_obs=run.m, loglik=float(loglik))


def kalman_filter(y: np.ndarray, n: np.ndarray, fit: KalmanFit) -> tuple[np.ndarray, np.ndarray]:
    """Filtered level and its standard deviation per session, with fixed parameters."""
    run = _filter_pass(y, n, fit.lam)
    return run.level, np.sqrt(fit.r * run.scaled_var)


def steady_state_variance(lam: float, r: float, n: float) -> float:
    """Closed-form filtered variance for constant n (solution of the scalar Riccati equation)."""
    q, h = lam * r, r / n
    prior = (q + np.sqrt(q * q + 4.0 * q * h)) / 2.0
    return prior * h / (prior + h)
