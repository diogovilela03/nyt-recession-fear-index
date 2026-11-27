"""Market panel on the index's trading sessions, and daily realised-variance estimators.

Validation and controls only (CLAUDE.md): nothing here feeds a scoring model. Every value at
session t is known at that session's close; FRED gaps are carried forward a few sessions only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fearindex.evaluation_config import MarketSeries

GK_CLOSE_OPEN = 2.0 * np.log(2.0) - 1.0  # Garman-Klass weight on the open-to-close term
VARIANCE_FLOOR = 1e-8  # (1 bp)^2: keeps logs finite on unchanged-close days (cc only, in practice)


class MarketDataError(ValueError):
    """Missing or invalid market data for the evaluation window."""


def ticker_on_sessions(
    prices: pd.DataFrame, ticker: str, sessions: pd.DatetimeIndex
) -> pd.DataFrame:
    """Dividend-adjusted OHLC of one ticker on every session (adjusted by adj_close / close)."""
    rows = prices[prices["ticker"] == ticker].set_index("date").sort_index()
    rows = rows.reindex(sessions)
    cols = ["open", "high", "low", "close", "adj_close"]
    if rows[cols].isna().any().any():
        raise MarketDataError(
            f"{ticker}: {int(rows['close'].isna().sum())} sessions without prices"
        )
    if (rows[cols] <= 0).any().any():
        raise MarketDataError(f"{ticker}: non-positive prices")
    factor = rows["adj_close"] / rows["close"]
    return pd.DataFrame(
        {c: rows[c] * factor for c in ("open", "high", "low", "close")}, index=sessions
    )


def fred_on_sessions(
    fred: pd.DataFrame, series_id: str, sessions: pd.DatetimeIndex, max_fill: int
) -> pd.Series:
    """A FRED series on sessions, carried forward at most `max_fill` sessions."""
    rows = fred[fred["series_id"] == series_id].set_index("date")["value"].sort_index()
    if rows.empty:
        raise MarketDataError(f"FRED series {series_id} not in the data")
    out = rows.reindex(rows.index.union(sessions)).ffill(limit=max_fill).reindex(sessions)
    if out.isna().any():
        raise MarketDataError(f"{series_id}: {int(out.isna().sum())} sessions without a value")
    return out.rename(series_id)


def daily_variances(ohlc: pd.DataFrame) -> pd.DataFrame:
    """Per-session variance estimators: gk (Garman-Klass), gk_gap (+ squared overnight gap),
    cc (squared close-to-close log return), each floored at VARIANCE_FLOOR. The first session
    has no gap or cc value."""
    hl = np.log(ohlc["high"] / ohlc["low"])
    co = np.log(ohlc["close"] / ohlc["open"])
    gk = 0.5 * hl**2 - GK_CLOSE_OPEN * co**2
    prev_close = ohlc["close"].shift(1)
    gap = np.log(ohlc["open"] / prev_close) ** 2
    cc = np.log(ohlc["close"] / prev_close) ** 2
    out = pd.DataFrame({"gk": gk, "gk_gap": gk + gap, "cc": cc}, index=ohlc.index)
    return out.clip(lower=VARIANCE_FLOOR)  # NaN (first session) stays NaN


def market_panel(
    prices: pd.DataFrame, fred: pd.DataFrame, sessions: pd.DatetimeIndex, cfg: MarketSeries
) -> pd.DataFrame:
    """One row per session: closes, log returns, variance estimators and FRED controls."""
    closes = {t: ticker_on_sessions(prices, t, sessions)["close"] for t in _return_tickers(cfg)}
    spy = ticker_on_sessions(prices, cfg.spy, sessions)
    out = pd.DataFrame(index=sessions)
    for ticker, close in closes.items():
        out[f"close_{label(ticker)}"] = close
        out[f"r_{label(ticker)}"] = np.log(close / close.shift(1))
    out = out.join(daily_variances(spy).add_prefix("var_"))
    for name in ("vix", "curve", "credit", "epu"):
        out[name] = fred_on_sessions(fred, getattr(cfg, name), sessions, cfg.max_fill)
    return out


def _return_tickers(cfg: MarketSeries) -> list[str]:
    return [cfg.spx, *cfg.other_returns]


def label(ticker: str) -> str:
    """Column-safe ticker name (^GSPC -> GSPC)."""
    return ticker.lstrip("^")
