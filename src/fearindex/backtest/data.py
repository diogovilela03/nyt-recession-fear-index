"""Daily asset returns for the backtests, on the trading-session grid.

Close-to-close simple returns from dividend-adjusted closes; NaN before a fund exists (VXX
from 2018-01). SVXY returns before its 2018-02-27 change from -1x to -0.5x VIX futures are
scaled down so the whole sample is the current product (owner decision, configs/backtest.yaml).
Cash earns the previous session's 3-month T-bill rate / 252, so it is known when it is held.
"""

from __future__ import annotations

import pandas as pd

from fearindex.backtest.engine import CASH
from fearindex.backtest_config import BacktestConfig
from fearindex.evaluation.market_data import fred_on_sessions
from fearindex.sectors.evaluate import etf_closes


def asset_returns(
    prices: pd.DataFrame,
    fred: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    cfg: BacktestConfig,
    max_fill: int,
) -> pd.DataFrame:
    a = cfg.assets
    closes = etf_closes(prices, [a.equity, a.short_vol, a.long_vol], sessions)
    rets = closes.pct_change(fill_method=None)
    before = rets.index < pd.Timestamp(cfg.svxy.change_date)
    rets.loc[before, a.short_vol] = rets.loc[before, a.short_vol] * cfg.svxy.pre_change_scale
    rate = fred_on_sessions(fred, a.cash, sessions, max_fill) / 100.0 / cfg.trading_days
    rets[CASH] = rate.shift(1)
    return rets.iloc[1:]  # the first session has no return
