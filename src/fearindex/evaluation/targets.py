"""Forward targets for origin session t (all strictly after the session-t close).

    ret_<ticker>_<h>  log return close t -> close t+h
    rv_<est>_<h>      mean daily variance over sessions t+1..t+h (a level, not a log)
    dvix_<h>          VIX_{t+h} - VIX_t

A target is NaN when its window runs past the end of the panel, so truncating the panel at
the in-sample end drops every target that would need later data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fearindex.evaluation.market_data import label
from fearindex.evaluation_config import EvaluationConfig


def forward_return(close: pd.Series, h: int) -> pd.Series:
    return np.log(close.shift(-h) / close)


def forward_mean(values: pd.Series, h: int) -> pd.Series:
    """Mean over t+1..t+h; NaN if any of those values is missing or beyond the panel."""
    return values.rolling(h, min_periods=h).mean().shift(-h)


def forward_change(values: pd.Series, h: int) -> pd.Series:
    return values.shift(-h) - values


def build_targets(panel: pd.DataFrame, cfg: EvaluationConfig) -> pd.DataFrame:
    m = cfg.market
    out: dict[str, pd.Series] = {}
    for ticker in (m.spx, *m.other_returns):
        for h in cfg.horizons.returns:
            name = label(ticker)
            out[f"ret_{name}_{h}"] = forward_return(panel[f"close_{name}"], h)
    for est in cfg.rv_estimators:
        for h in cfg.horizons.vol:
            out[f"rv_{est}_{h}"] = forward_mean(panel[f"var_{est}"], h)
    for h in cfg.horizons.vix:
        out[f"dvix_{h}"] = forward_change(panel["vix"], h)
    return pd.DataFrame(out, index=panel.index)
