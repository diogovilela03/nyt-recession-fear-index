"""HAR-RV forecasts (log form), expanding-window out-of-sample scoring, QLIKE and Diebold-Mariano.

    log RV(t+1..t+h) = b0 + sum_w b_w log RVbar_w(t) + b_v log VIX2(t) [+ b_f fear(t)] + e

The forecast of the variance level is exp(fitted) times Duan's smearing factor, the training
mean of exp(residual). (The normal-theory factor exp(s^2 / 2) over-forecasts badly here: log
squared returns are strongly left-skewed, so any regressor that trims s^2 looked like a gain.)
At origin t a fit uses only rows whose target window has ended by t (origins <= t-h), so no
forecast sees a realised value from after its origin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252
MIN_TRAIN_ROWS = 252  # about a year of complete rows before the first forecast


@dataclass(frozen=True)
class DMResult:
    stat: float  # HLN-corrected DM statistic; positive = the alternative has lower loss
    p_one_sided: float  # H: the alternative forecasts better
    p_two_sided: float
    mean_loss_diff: float  # mean(base loss - alternative loss)
    n: int


def har_design(daily_var: pd.Series, vix: pd.Series, windows: tuple[int, ...]) -> pd.DataFrame:
    """Log trailing means of daily variance (one per window) and log daily VIX-implied variance."""
    cols = {f"har_{w}": np.log(daily_var.rolling(w, min_periods=w).mean()) for w in windows}
    cols["log_vix2"] = np.log((vix / 100.0) ** 2 / TRADING_DAYS)
    return pd.DataFrame(cols, index=daily_var.index)


def expanding_forecasts(
    y_log: pd.Series, x: pd.DataFrame, origins: pd.DatetimeIndex, h: int
) -> pd.Series:
    """Variance forecasts at each origin from an OLS refitted on all rows available by then."""
    xs = np.column_stack([np.ones(len(x)), x.to_numpy(float)])
    ys = y_log.to_numpy(float)
    row_ok = np.isfinite(ys) & np.isfinite(xs).all(axis=1)
    pos = {ts: i for i, ts in enumerate(x.index)}
    min_rows = max(MIN_TRAIN_ROWS, 2 * xs.shape[1])
    out = pd.Series(np.nan, index=origins)
    for origin in origins:
        i = pos[origin]
        train = np.flatnonzero(row_ok[: max(i - h + 1, 0)])  # target windows ended by t
        if len(train) < min_rows or not np.isfinite(xs[i]).all():
            continue
        beta, *_ = np.linalg.lstsq(xs[train], ys[train], rcond=None)
        smear = float(np.mean(np.exp(ys[train] - xs[train] @ beta)))
        out[origin] = float(np.exp(xs[i] @ beta) * smear)
    return out


def qlike(realised: pd.Series, forecast: pd.Series) -> pd.Series:
    """QLIKE loss RV/F - log(RV/F) - 1 (zero for a perfect forecast; robust to RV noise)."""
    ratio = realised / forecast
    return ratio - np.log(ratio) - 1.0


def diebold_mariano(loss_base: pd.Series, loss_alt: pd.Series, h: int) -> DMResult:
    """DM test with Newey-West variance (h-1 lags) and the Harvey-Leybourne-Newbold correction."""
    d = (loss_base - loss_alt).dropna().to_numpy(float)
    n = len(d)
    if n < 10:
        return DMResult(np.nan, np.nan, np.nan, np.nan, n)
    mean = d.mean()
    lrv = _newey_west_variance(d - mean, h - 1)
    if lrv <= 0:
        return DMResult(np.nan, np.nan, np.nan, float(mean), n)
    dm = mean / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(dm * hln)
    return DMResult(
        stat=stat,
        p_one_sided=float(stats.t.sf(stat, df=n - 1)),
        p_two_sided=float(2 * stats.t.sf(abs(stat), df=n - 1)),
        mean_loss_diff=float(mean),
        n=n,
    )


def _newey_west_variance(u: np.ndarray, lags: int) -> float:
    var = float(u @ u) / len(u)
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        var += 2.0 * weight * float(u[lag:] @ u[:-lag]) / len(u)
    return var
