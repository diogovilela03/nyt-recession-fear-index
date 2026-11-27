"""Performance metrics and the deflated Sharpe ratio (Bailey and Lopez de Prado, 2014).

Sharpe and Sortino use returns in excess of the T-bill; both are annualised with sqrt(252).
The deflated Sharpe ratio is the probability that the true Sharpe exceeds the best Sharpe
expected from `n_trials` unskilled variants with the observed spread of trial Sharpes,
corrected for the skewness and kurtosis of the strategy's returns (all per-period, not annual).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe(excess: pd.Series, periods: int) -> float:
    sd = excess.std()
    return float(excess.mean() / sd * np.sqrt(periods)) if sd > 0 else float("nan")


def sortino(excess: pd.Series, periods: int) -> float:
    downside = np.sqrt((np.minimum(excess, 0.0) ** 2).mean())
    return float(excess.mean() / downside * np.sqrt(periods)) if downside > 0 else float("nan")


def max_drawdown(net: pd.Series) -> float:
    """Largest peak-to-trough fall of the compounded wealth curve (a negative number)."""
    wealth = (1.0 + net).cumprod()
    return float((wealth / wealth.cummax() - 1.0).min())


def cagr(net: pd.Series, periods: int) -> float:
    years = len(net) / periods
    return float((1.0 + net).prod() ** (1.0 / years) - 1.0) if years > 0 else float("nan")


def summary(result: pd.DataFrame, cash: pd.Series, periods: int) -> dict[str, float]:
    excess = result["net"] - cash.reindex(result.index)
    return {
        "sharpe": sharpe(excess, periods),
        "sortino": sortino(excess, periods),
        "max_drawdown": max_drawdown(result["net"]),
        "cagr": cagr(result["net"], periods),
        "turnover_per_year": float(result["turnover"].mean() * periods),
        "cost_per_year": float(result["cost"].mean() * periods),
        "days": len(result),
    }


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum per-period Sharpe of n unskilled trials (the DSR benchmark SR0)."""
    if n_trials < 2 or sharpe_variance <= 0:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(sharpe_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(excess: pd.Series, n_trials: int, trial_sharpes: np.ndarray) -> float:
    """P(true Sharpe > SR0) given n_trials variants (per-period Sharpes in `trial_sharpes`)."""
    x = excess.dropna().to_numpy(float)
    t = len(x)
    if t < 3 or x.std(ddof=1) == 0:
        return float("nan")
    sr = x.mean() / x.std(ddof=1)
    skew, kurt = stats.skew(x), stats.kurtosis(x, fisher=False)
    sr0 = expected_max_sharpe(
        n_trials, float(np.var(trial_sharpes, ddof=1)) if len(trial_sharpes) > 1 else 0.0
    )
    denom = np.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(t - 1) / denom))
