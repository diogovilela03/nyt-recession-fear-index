"""Target weights of the pre-registered strategies (PLAN 1.8, configs/backtest.yaml).

    S1  SPY while z <= threshold, T-bills when z > threshold (fear high).
    S2  SVXY while z < low_below and z_t - z_{t-w} <= 0 (fear low, not rising); otherwise
        T-bills, or VXX in the VXX variant (cash while VXX doesn't exist yet).

    C1  (Phase 9b) SPY for 22 sessions after fear peaks and starts to ease; C2 the same in SVXY.

`z` is a causal signal known at each session's close: the expanding z-score of a filtered index
(or of VIX for the benchmark). Sessions without a signal hold cash. Weekly rebalancing decides
on a week's last session only and keeps that choice through the next week.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fearindex.backtest.engine import CASH
from fearindex.sectors.weekly import week_last_session


def _weights(choice: pd.Series, assets: list[str]) -> pd.DataFrame:
    """One-hot weights from a per-session asset name (NaN -> cash)."""
    picked = choice.fillna(CASH)
    return pd.DataFrame(
        {a: (picked == a).astype(float) for a in [*assets, CASH]}, index=choice.index
    )


def s1(z: pd.Series, threshold: float, equity: str) -> pd.DataFrame:
    choice = pd.Series(np.where(z > threshold, CASH, equity), index=z.index).where(z.notna())
    return _weights(choice, [equity])


def s2(z: pd.Series, low_below: float, window: int, short_vol: str, alt: str, alt_ok: pd.Series):
    """`alt` is CASH or the long-vol fund; `alt_ok` says on which sessions it can be held."""
    calm = (z < low_below) & (z - z.shift(window) <= 0)
    other = alt if alt == CASH else pd.Series(np.where(alt_ok, alt, CASH), index=z.index)
    choice = pd.Series(np.where(calm, short_vol, other), index=z.index).where(z.notna())
    assets = [short_vol] if alt == CASH else [short_vol, alt]
    return _weights(choice, assets)


def contrarian(z: pd.Series, trigger_above: float, window: int, hold: int, asset: str):
    """Phase 9b: `asset` for `hold` sessions after each trigger (z > trigger_above and
    z_t < z_{t-window}; a new trigger restarts the count), cash otherwise."""
    trigger = ((z > trigger_above) & (z < z.shift(window))).astype(float)
    on = trigger.rolling(hold, min_periods=1).max() > 0
    choice = pd.Series(np.where(on, asset, CASH), index=z.index).where(z.notna() | on)
    return _weights(choice, [asset])


def weekly(targets: pd.DataFrame, week_end: str) -> pd.DataFrame:
    """Keep each week's last-session weights until the next week's last session."""
    last = week_last_session(targets.index, week_end)
    decide = targets.index == last.to_numpy()
    return targets.where(pd.Series(decide, index=targets.index), np.nan).ffill()
