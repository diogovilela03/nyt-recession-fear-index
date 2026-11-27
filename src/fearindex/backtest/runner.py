"""All Phase 9 variants for a set of signals, plus benchmarks, random signals and cost sensitivity.

A variant is (model, strategy, rebalance, timing). Fear variants run for every model; the same
rules driven by VIX's expanding z-score are the key benchmark; buy-and-hold SPY and SVXY are the
naive ones. The walk-forward S1 picks, each January, the threshold whose net Sharpe was best on
the sample so far (the primary threshold in the first year). Metrics cover `sample` only; the
engine runs on the whole return history so positions carry into it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fearindex.backtest import engine, metrics, strategies
from fearindex.backtest.engine import CASH
from fearindex.backtest_config import BacktestConfig

NEXT_CLOSE, SAME_DAY = "next_close", "same_day"
CONTRARIAN = ("c1_spy", "c2_svxy")  # Phase 9b: daily decisions, next-close execution only


@dataclass(frozen=True)
class Variant:
    model: str
    strategy: str
    rebalance: str
    timing: str

    @property
    def id(self) -> str:
        return f"{self.model}|{self.strategy}|{self.rebalance}|{self.timing}"


def strategy_names(cfg: BacktestConfig) -> list[str]:
    thresholds = sorted({cfg.s1.threshold, *cfg.s1.sensitivity})
    return [*(f"s1_z{t:g}" for t in thresholds), "s1_wf", "s2_cash", "s2_vxx", *CONTRARIAN]


def is_contrarian(strategy: str) -> bool:
    return strategy in CONTRARIAN


def _lag(timing: str, cfg: BacktestConfig) -> int:
    return cfg.same_day.execution_lag if timing == SAME_DAY else cfg.execution_lag


def base_targets(z: pd.Series, strategy: str, rets: pd.DataFrame, cfg: BacktestConfig):
    a = cfg.assets
    if is_contrarian(strategy):
        c = cfg.contrarian
        asset = a.equity if strategy == "c1_spy" else a.short_vol
        return strategies.contrarian(z, c.trigger_above, c.falling_window, c.hold_sessions, asset)
    if strategy.startswith("s1_z"):
        return strategies.s1(z, float(strategy.removeprefix("s1_z")), a.equity)
    alt = CASH if strategy == "s2_cash" else a.long_vol
    alt_ok = rets[a.long_vol].reindex(z.index).notna()
    return strategies.s2(z, cfg.s2.low_below, cfg.s2.rising_window, a.short_vol, alt, alt_ok)


def _rebalanced(targets: pd.DataFrame, rebalance: str, cfg: BacktestConfig) -> pd.DataFrame:
    return strategies.weekly(targets, cfg.week_end) if rebalance == "weekly" else targets


def _net_excess(result: pd.DataFrame, rets: pd.DataFrame) -> pd.Series:
    return result["net"] - rets[CASH]


def walk_forward(z, rets, cfg, rebalance, lag, sample) -> tuple[pd.DataFrame, dict[int, float]]:
    """S1 targets that use, in year Y, the threshold with the best net Sharpe before Y."""
    cands = {
        t: _rebalanced(base_targets(z, f"s1_z{t:g}", rets, cfg), rebalance, cfg)
        for t in cfg.s1.walk_forward
    }
    results = {t: engine.run(tg, rets, lag, cfg.costs_bp) for t, tg in cands.items()}
    start, end = sample
    picks, rows = {}, []
    for year in range(start.year, end.year + 1):
        past = (rets.index >= start) & (rets.index < pd.Timestamp(year, 1, 1))
        scores = {
            t: metrics.sharpe(_net_excess(r, rets)[past], cfg.trading_days)
            for t, r in results.items()
        }
        valid = {t: s for t, s in scores.items() if np.isfinite(s)}
        picks[year] = max(valid, key=valid.get) if valid else cfg.s1.threshold
        rows.append(cands[picks[year]][cands[picks[year]].index.year == year])
    before = cands[cfg.s1.threshold][cands[cfg.s1.threshold].index.year < start.year]
    return pd.concat([before, *rows]).sort_index(), picks


def run_variant(z, variant: Variant, rets, cfg: BacktestConfig, sample):
    """(daily result, walk-forward picks or None)."""
    lag = _lag(variant.timing, cfg)
    if variant.strategy == "s1_wf":
        targets, picks = walk_forward(z, rets, cfg, variant.rebalance, lag, sample)
    else:
        targets = _rebalanced(base_targets(z, variant.strategy, rets, cfg), variant.rebalance, cfg)
        picks = None
    return engine.run(targets, rets, lag, cfg.costs_bp), picks, targets


def in_sample(frame: pd.DataFrame, sample) -> pd.DataFrame:
    return frame[(frame.index >= sample[0]) & (frame.index <= sample[1])]


def buy_and_hold(asset: str, rets: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    targets = pd.DataFrame(0.0, index=rets.index, columns=[asset, CASH])
    targets[asset] = 1.0
    return engine.run(targets, rets, cfg.execution_lag, cfg.costs_bp)


def random_markov(choice: pd.Series, rng: np.random.Generator) -> np.ndarray:
    """A random in/out path with the same switching probabilities as `choice` (bool series)."""
    x = choice.to_numpy(bool)
    stay_in = (x[1:] & x[:-1]).sum() / max(x[:-1].sum(), 1)
    stay_out = (~x[1:] & ~x[:-1]).sum() / max((~x[:-1]).sum(), 1)
    path = np.empty(len(x), bool)
    path[0] = rng.random() < x.mean()
    draws = rng.random(len(x))
    for i in range(1, len(x)):
        path[i] = draws[i] < (stay_in if path[i - 1] else 1.0 - stay_out)
    return path


def random_benchmark(targets, asset, rets, cfg, lag, sample, rng) -> np.ndarray:
    """Net Sharpes of `cfg.random.n` turnover-matched random in/out strategies on `asset`."""
    window = in_sample(targets, sample)
    risky = window[asset] > 0.5
    out = []
    for _ in range(cfg.random.n):
        path = random_markov(risky, rng)
        rand = pd.DataFrame(
            {asset: path.astype(float), CASH: (~path).astype(float)}, index=window.index
        )
        full = pd.concat([targets.loc[targets.index < sample[0], [asset, CASH]], rand])
        res = in_sample(engine.run(full, rets, lag, cfg.costs_bp), sample)
        out.append(metrics.sharpe(_net_excess(res, rets), cfg.trading_days))
    return np.array(out)
