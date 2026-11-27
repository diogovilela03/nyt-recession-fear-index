"""Phase 9 tables: every variant's metrics (with deflated Sharpe and the gap to VIX), the
walk-forward picks, turnover-matched random signals and cost sensitivity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fearindex.backtest import metrics
from fearindex.backtest.engine import CASH
from fearindex.backtest.runner import (
    NEXT_CLOSE,
    SAME_DAY,
    Variant,
    _lag,
    buy_and_hold,
    in_sample,
    is_contrarian,
    random_benchmark,
    run_variant,
    strategy_names,
)
from fearindex.backtest_config import BacktestConfig

VIX = "VIX"


def fear_variants(models, cfg: BacktestConfig) -> list[Variant]:
    """Every (model, strategy, rebalance, timing); the Phase 9b contrarian rules are daily and
    next-close only, as pre-registered."""
    return [
        Variant(m, s, r, t)
        for m in models
        for s in strategy_names(cfg)
        for r in cfg.rebalance
        for t in (NEXT_CLOSE, SAME_DAY)
        if not is_contrarian(s) or (r == "daily" and t == NEXT_CLOSE)
    ]


def primary_strategy(cfg: BacktestConfig) -> tuple[str, str]:
    return (f"s1_z{cfg.s1.threshold:g}", "s2_cash")


def random_pairs(cfg: BacktestConfig) -> list[tuple[str, str]]:
    """(strategy, traded asset) pairs that get turnover-matched random benchmarks."""
    a = cfg.assets
    s1, s2 = primary_strategy(cfg)
    return [(s1, a.equity), (s2, a.short_vol), ("c1_spy", a.equity), ("c2_svxy", a.short_vol)]


def _metrics_row(variant: Variant, kind: str, result, rets, cfg, sample) -> dict:
    window = in_sample(result, sample)
    return {
        "variant": variant.id,
        "model": variant.model,
        "strategy": variant.strategy,
        "rebalance": variant.rebalance,
        "timing": variant.timing,
        "kind": kind,
        **metrics.summary(window, rets[CASH], cfg.trading_days),
    }


def variant_tables(signals: dict, rets, cfg: BacktestConfig, models, sample, n_trials: int):
    """(metrics table, walk-forward picks, {variant id: (result, targets)})."""
    rows, picks, kept = [], [], {}
    for model in [*models, VIX]:
        for v in fear_variants([model], cfg):
            result, wf, targets = run_variant(signals[(model, v.timing)], v, rets, cfg, sample)
            kind = "vix" if model == VIX else "fear"
            rows.append(_metrics_row(v, kind, result, rets, cfg, sample))
            kept[v.id] = (result, targets)
            if wf:
                picks += [{"variant": v.id, "year": y, "threshold": t} for y, t in wf.items()]
    for asset in (cfg.assets.equity, cfg.assets.short_vol):
        v = Variant("buy_hold", asset, "none", NEXT_CLOSE)
        rows.append(_metrics_row(v, "buy_hold", buy_and_hold(asset, rets, cfg), rets, cfg, sample))
    table = _add_dsr(pd.DataFrame(rows), kept, rets, sample, n_trials, cfg)
    return _add_vix_gap(table), pd.DataFrame(picks), kept


def _add_dsr(table, kept, rets, sample, n_trials, cfg) -> pd.DataFrame:
    fear = table["kind"] == "fear"
    trial_sharpes = (table.loc[fear, "sharpe"] / np.sqrt(cfg.trading_days)).dropna().to_numpy()
    dsr = pd.Series(np.nan, index=table.index)
    for i in table.index[fear]:
        result, _ = kept[table.at[i, "variant"]]
        excess = in_sample(result, sample)["net"] - rets[CASH]
        dsr[i] = metrics.deflated_sharpe(excess.dropna(), n_trials, trial_sharpes)
    return table.assign(deflated_sharpe=dsr)


def _add_vix_gap(table: pd.DataFrame) -> pd.DataFrame:
    keys = ["strategy", "rebalance", "timing"]
    vix = table[table["kind"] == "vix"].set_index(keys)["sharpe"].rename("vix_sharpe")
    out = table.join(vix, on=keys)
    gap = (out["sharpe"] - out["vix_sharpe"]).where(out["kind"] == "fear")
    return out.assign(sharpe_minus_vix=gap)


def random_table(kept, models, rets, cfg: BacktestConfig, sample) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.random.seed)
    rows = []
    pairs = random_pairs(cfg)
    # Phase 9's primary pairs first, then 9b's: one random stream, so adding 9b leaves the
    # earlier rows' random paths unchanged.
    order = [(m, s, a) for m in [*models, VIX] for s, a in pairs[:2]]
    order += [(m, s, a) for m in [*models, VIX] for s, a in pairs[2:]]
    for model, strategy, asset in order:
        v = Variant(model, strategy, "daily", NEXT_CLOSE)
        result, targets = kept[v.id]
        sharpes = random_benchmark(targets, asset, rets, cfg, _lag(NEXT_CLOSE, cfg), sample, rng)
        own = metrics.sharpe(in_sample(result, sample)["net"] - rets[CASH], cfg.trading_days)
        rows.append(
            {
                "variant": v.id,
                "sharpe": own,
                "random_mean": float(np.nanmean(sharpes)),
                "random_p5": float(np.nanpercentile(sharpes, 5)),
                "random_p95": float(np.nanpercentile(sharpes, 95)),
                "share_random_below": float(np.mean(sharpes < own)),
                "n": len(sharpes),
            }
        )
    return pd.DataFrame(rows)


def cost_table(signals, models, rets, cfg: BacktestConfig, sample) -> pd.DataFrame:
    """Primary variants re-run at each cost level of their traded asset."""
    rows = []
    for model in [*models, VIX]:
        for strategy, asset in zip(
            primary_strategy(cfg), (cfg.assets.equity, cfg.assets.short_vol), strict=True
        ):
            v = Variant(model, strategy, "daily", NEXT_CLOSE)
            for bp in cfg.cost_sensitivity_bp[asset]:
                costs = {**cfg.costs_bp, asset: bp}
                result, _, _ = run_variant(
                    signals[(model, NEXT_CLOSE)],
                    v,
                    rets,
                    cfg.model_copy(update={"costs_bp": costs}),
                    sample,
                )
                summ = metrics.summary(in_sample(result, sample), rets[CASH], cfg.trading_days)
                rows.append({"variant": v.id, "asset": asset, "cost_bp": bp, **summ})
    return pd.DataFrame(rows)
