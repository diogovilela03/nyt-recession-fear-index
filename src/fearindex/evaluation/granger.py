"""Granger causality F-test: do lags of `cause` improve an AR model of `effect`?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class GrangerResult:
    f: float
    p: float
    n: int


def _lags(series: pd.Series, lags: int, name: str) -> pd.DataFrame:
    return pd.DataFrame({f"{name}_l{k}": series.shift(k) for k in range(1, lags + 1)})


def _rss(y: np.ndarray, x: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    return float(resid @ resid)


def granger(cause: pd.Series, effect: pd.Series, lags: int) -> GrangerResult:
    """F-test of the restriction that all `lags` lags of `cause` have zero coefficients."""
    data = pd.concat(
        [effect.rename("y"), _lags(effect, lags, "y"), _lags(cause, lags, "x")], axis=1
    ).dropna()
    n = len(data)
    k_u = 1 + 2 * lags
    if n <= k_u + 10:
        return GrangerResult(np.nan, np.nan, n)
    y = data["y"].to_numpy(float)
    const = np.ones((n, 1))
    own = data[[c for c in data if c.startswith("y_l")]].to_numpy(float)
    other = data[[c for c in data if c.startswith("x_l")]].to_numpy(float)
    rss_r = _rss(y, np.hstack([const, own]))
    rss_u = _rss(y, np.hstack([const, own, other]))
    f = ((rss_r - rss_u) / lags) / (rss_u / (n - k_u))
    return GrangerResult(f=float(f), p=float(stats.f.sf(f, lags, n - k_u)), n=n)
