"""Predictive regressions with Newey-West (HAC) errors, rank IC and the Holm correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

MIN_ROWS_PER_REGRESSOR = 10  # refuse a regression with fewer rows than this per coefficient


class RegressionError(ValueError):
    """Too few complete rows for a regression."""


@dataclass(frozen=True)
class SignalFit:
    coef: float  # coefficient on the signal
    se: float  # HAC standard error
    t: float
    p: float  # two-sided
    n: int
    r2: float


def hac_lags(horizon: int, min_lags: int) -> int:
    """Newey-West lags: at least the horizon (overlapping targets), never below the floor."""
    return max(horizon, min_lags)


def complete_rows(y: pd.Series, x: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    data = pd.concat([y.rename("__y"), x], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < MIN_ROWS_PER_REGRESSOR * (x.shape[1] + 1):
        raise RegressionError(f"only {len(data)} complete rows for {x.shape[1] + 1} coefficients")
    return data["__y"], data.drop(columns="__y")


def hac_fit(y: pd.Series, x: pd.DataFrame, signal: str, lags: int) -> SignalFit:
    """OLS of y on a constant and x; inference on column `signal` with HAC errors."""
    y_c, x_c = complete_rows(y, x)
    res = sm.OLS(y_c, sm.add_constant(x_c, has_constant="add")).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}
    )
    return SignalFit(
        coef=float(res.params[signal]),
        se=float(res.bse[signal]),
        t=float(res.tvalues[signal]),
        p=float(res.pvalues[signal]),
        n=int(res.nobs),
        r2=float(res.rsquared),
    )


def rank_ic(signal: pd.Series, target: pd.Series) -> tuple[float, int]:
    """Spearman correlation of the signal with the target (descriptive; no p-value)."""
    data = pd.concat([signal, target], axis=1).dropna()
    if len(data) < 3:
        return float("nan"), len(data)
    rho = stats.spearmanr(data.iloc[:, 0], data.iloc[:, 1]).statistic
    return float(rho), len(data)


def holm(pvalues: pd.Series) -> pd.Series:
    """Holm-adjusted p-values (NaN inputs stay NaN and don't count towards the family)."""
    out = pd.Series(np.nan, index=pvalues.index)
    ok = pvalues.notna()
    if ok.any():
        out[ok] = multipletests(pvalues[ok].to_numpy(float), method="holm")[1]
    return out
