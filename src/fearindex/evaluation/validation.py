"""External validation: does each index co-move with independent fear measures? (descriptive)

Primary: each model's filtered index against VIX and EPU (EPU smoothed over a trailing window,
as the daily series is very noisy). Exploratory: NYT attention share against the GDELT
recession-attention share (2017+; missing GDELT days are left out). Agreement matrix across
models. Each pair reports Pearson and Spearman on levels and Pearson on trailing-window changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def correlate(a: pd.Series, b: pd.Series, window: int) -> dict[str, float]:
    data = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(data) < 3:
        nan = float("nan")
        return {"pearson": nan, "spearman": nan, "pearson_changes": nan, "n": len(data)}
    changes = data.diff(window).dropna()
    return {
        "pearson": float(data["a"].corr(data["b"])),
        "spearman": float(data["a"].corr(data["b"], method="spearman")),
        "pearson_changes": float(changes["a"].corr(changes["b"])) if len(changes) > 2 else np.nan,
        "n": len(data),
    }


def gdelt_on_sessions(gdelt: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.Series:
    rows = gdelt.set_index("date").sort_index()
    share = rows["share"].where(~rows["missing"])
    return share.reindex(sessions).rename("gdelt_share")


def validation_table(
    signals: dict[str, pd.Series],
    attention: pd.Series,
    panel: pd.DataFrame,
    gdelt: pd.Series,
    window: int,
) -> pd.DataFrame:
    """One row per (left, right) pair of series."""
    epu = panel["epu"].rolling(window, min_periods=window).mean()
    rows = []
    for model, sig in signals.items():
        rows.append({"left": model, "right": "VIX", **correlate(sig, panel["vix"], window)})
        rows.append({"left": model, "right": "EPU", **correlate(sig, epu, window)})
    gd = gdelt.rolling(window, min_periods=window // 2).mean()
    rows.append({"left": "attention", "right": "GDELT", **correlate(attention, gd, window)})
    keys = list(signals)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            rows.append({"left": a, "right": b, **correlate(signals[a], signals[b], window)})
    return pd.DataFrame(rows)
