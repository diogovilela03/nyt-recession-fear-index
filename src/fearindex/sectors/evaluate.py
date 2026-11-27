"""Phase 8 weekly tests: H2 and the exploratory sector-vs-ETF regressions.

H2 (pre-registered, PLAN 1.7): each model's filtered index at a week's last session predicts the
XLY - XLP log return over the next h weeks with a *negative* sign (one-sided p). Exploratory:
each kept sector's fear predicts its ETF's return relative to SPY. Controls: the target spread's
own return over the past week, VIX, term spread and credit spread at the week's close; HAC
errors. The primary H2 row is never Holm-adjusted; the rest are, within each model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from fearindex.evaluation.market_data import MarketDataError, fred_on_sessions
from fearindex.evaluation.regression import RegressionError, hac_fit, hac_lags, holm
from fearindex.evaluation_config import EvaluationConfig
from fearindex.sectors_config import SectorsConfig

SIGNAL = "fear"


def etf_closes(prices: pd.DataFrame, tickers, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Dividend-adjusted closes; NaN before a fund's first day, an error for later gaps."""
    out = {}
    for t in tickers:
        rows = prices[prices["ticker"] == t].set_index("date").sort_index()
        close = rows["adj_close"].reindex(sessions)
        started = close.notna().cummax()
        if (started & close.isna()).any():
            raise MarketDataError(f"{t}: sessions without prices after its first day")
        out[t] = close
    return pd.DataFrame(out, index=sessions)


def weekly_panel(prices, fred, sessions, weeks: pd.DatetimeIndex, ecfg, scfg) -> pd.DataFrame:
    """Closes of SPY and the sector ETFs plus FRED controls, at each week's last session."""
    tickers = [ecfg.market.spy, *(s.etf for s in scfg.sectors.values())]
    closes = etf_closes(prices, tickers, sessions).reindex(weeks)
    m = ecfg.market
    controls = {
        name: fred_on_sessions(fred, getattr(m, name), sessions, m.max_fill).reindex(weeks)
        for name in ("vix", "curve", "credit")
    }
    return closes.assign(**controls)


def spread_returns(
    panel: pd.DataFrame, long: str, short: str, h: int
) -> tuple[pd.Series, pd.Series]:
    """(forward h-week log return of long - short, the past one-week return as a control)."""
    log_ratio = np.log(panel[long]) - np.log(panel[short])
    return log_ratio.shift(-h) - log_ratio, log_ratio - log_ratio.shift(1)


def one_sided_negative(t: float) -> float:
    """p-value for H: coefficient < 0 (normal reference, as the HAC fit uses)."""
    return float(stats.norm.cdf(t))


def _row(family, target, h, signal, panel, long, short, cfg: SectorsConfig, sample) -> dict:
    fwd, past = spread_returns(panel, long, short, h)
    x = pd.concat(
        [signal.rename(SIGNAL), past.rename("past"), panel[["vix", "curve", "credit"]]], axis=1
    )
    keep = (panel.index >= sample[0]) & (panel.index <= sample[1])
    base = {"family": family, "target": target, "horizon": h}
    try:
        fit = hac_fit(fwd[keep], x[keep], SIGNAL, hac_lags(h, cfg.weekly.hac_min_lags))
    except RegressionError as exc:
        return base | {"note": str(exc)}
    return base | {
        "stat": fit.t,
        "p_two_sided": fit.p,
        "coef": fit.coef,
        "se": fit.se,
        "n": fit.n,
        "r2": fit.r2,
    }


def h2_rows(signal: pd.Series, panel, scfg: SectorsConfig, sample) -> list[dict]:
    rows = []
    for h in scfg.weekly.horizons_weeks:
        row = _row(
            "h2",
            f"{scfg.h2.long}-{scfg.h2.short}",
            h,
            signal,
            panel,
            scfg.h2.long,
            scfg.h2.short,
            scfg,
            sample,
        )
        if "stat" in row:
            row["p"] = one_sided_negative(row["stat"])
        row["is_h2"] = h == scfg.h2.horizon_weeks
        rows.append(row)
    return rows


def sector_rows(fear: pd.DataFrame, panel, spy: str, scfg: SectorsConfig, sample) -> list[dict]:
    rows = []
    for k in fear.columns:
        etf = scfg.sectors[k].etf
        for h in scfg.weekly.horizons_weeks:
            row = _row("sector", f"{etf}-{spy}", h, fear[k], panel, etf, spy, scfg, sample)
            if "stat" in row:
                row["p"] = row["p_two_sided"]
            rows.append(row | {"sector": scfg.sectors[k].name})
    return rows


def scale(series: pd.Series, in_sample_end: pd.Timestamp) -> pd.Series:
    return series / series[series.index <= in_sample_end].std()


def weekly_tests(signals, fear, panel, ecfg: EvaluationConfig, scfg, sample) -> pd.DataFrame:
    """H2 for every model, sector rows for E's kept sectors; Holm within each model."""
    end = pd.Timestamp(ecfg.in_sample_end)
    frames = []
    for key, daily in signals.items():
        rows = h2_rows(scale(daily.reindex(panel.index), end), panel, scfg, sample)
        if key == scfg.tagger:
            scaled = fear.apply(lambda col: scale(col, end))
            rows += sector_rows(scaled.reindex(panel.index), panel, ecfg.market.spy, scfg, sample)
        frames.append(pd.DataFrame(rows).assign(model=key))
    out = pd.concat(frames, ignore_index=True)
    for col in ("p", "note"):  # absent when every row (or no row) failed to fit
        if col not in out:
            out[col] = np.nan if col == "p" else None
    out["is_h2"] = out["is_h2"].astype("boolean").fillna(False).astype(bool)
    adjusted = [holm(g["p"].where(~g["is_h2"])) for _, g in out.groupby("model", sort=False)]
    return out.assign(p_holm=pd.concat(adjusted))
