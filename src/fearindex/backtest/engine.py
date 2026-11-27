"""Portfolio accounting for target-weight strategies.

`targets` holds the weights a strategy chooses at the close of each session (one column per
asset, including "cash"; rows sum to 1). With `lag` = 2 the trade happens at the next session's
close, so the weights earn the close-to-close return two rows later; `lag` = 1 is the same-day
variant (trade at the decision session's close). There is never same-bar execution: the return a
weight earns always starts after the trade.

Each session's gross return is the held weights times the asset returns. Costs are charged per
side on the traded weight, |held_t - held_{t-1}| per asset, on the return of the first session the
new weights earn (the trade sits at the close just before it). Weights are reset to target every
session, which is exact for the all-in / all-out positions used here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CASH = "cash"
BP = 1e-4


class BacktestError(ValueError):
    """Targets or returns that can't be backtested."""


def held_weights(targets: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Weights earning each session's return; cash before the first trade."""
    sums = targets.sum(axis=1)
    if not np.allclose(sums[targets.notna().all(axis=1)], 1.0):
        raise BacktestError("target weights must sum to 1")
    held = targets.shift(lag)
    first = held.notna().all(axis=1)
    out = held.where(first, 0.0)
    out[CASH] = out[CASH].where(first, 1.0)
    return out


def run(
    targets: pd.DataFrame, returns: pd.DataFrame, lag: int, costs_bp: dict[str, float]
) -> pd.DataFrame:
    """Per session: gross, cost, net return and one-way turnover."""
    if missing := set(targets) - set(returns):
        raise BacktestError(f"no returns for {sorted(missing)}")
    held = held_weights(targets.reindex(returns.index), lag)
    rets = returns[held.columns]
    traded_assets = held.notna() & rets.notna()
    if (held.gt(0) & ~traded_assets).any().any():
        raise BacktestError("a position is held on a session without a return for that asset")
    gross = (held * rets.fillna(0.0)).sum(axis=1)
    trades = held.diff().abs()
    trades.iloc[0] = held.iloc[0] - _start_weights(held)
    trades = trades.abs()
    rate = pd.Series({a: costs_bp.get(a, 0.0) * BP for a in held.columns})
    cost = (trades * rate).sum(axis=1)
    turnover = trades.drop(columns=CASH).sum(axis=1)
    return pd.DataFrame(
        {"gross": gross, "cost": cost, "net": gross - cost, "turnover": turnover},
        index=returns.index,
    )


def _start_weights(held: pd.DataFrame) -> pd.Series:
    """Every backtest starts fully in cash."""
    start = pd.Series(0.0, index=held.columns)
    start[CASH] = 1.0
    return start
