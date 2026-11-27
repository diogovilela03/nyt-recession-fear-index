"""Phase 7 tests for every model: predictive regressions, HAR forecasts + DM, Granger, Holm.

Each model's signal is its filtered index divided by its in-sample standard deviation, so
coefficients read "per 1 SD of fear". `sample` selects the origins the regressions and Granger
tests use; HAR forecasts are fitted on an expanding window from the start of the panel and
scored on their own window of origins. H1 is reported unadjusted; every other p-value is
Holm-adjusted within the model's family of exploratory tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fearindex.evaluation.granger import granger
from fearindex.evaluation.har import diebold_mariano, expanding_forecasts, har_design, qlike
from fearindex.evaluation.market_data import label
from fearindex.evaluation.regression import RegressionError, hac_fit, hac_lags, holm, rank_ic
from fearindex.evaluation_config import EvaluationConfig

SIGNAL = "fear"


@dataclass(frozen=True)
class Sample:
    start: pd.Timestamp
    end: pd.Timestamp

    def mask(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index >= self.start) & (index <= self.end)


def scale_signal(level: pd.Series, in_sample_end: pd.Timestamp) -> pd.Series:
    """Divide by the in-sample standard deviation (a fixed scale; no look-ahead in inference)."""
    sd = level[level.index <= in_sample_end].std()
    return (level / sd).rename(SIGNAL)


def _fit_row(family, target, h, y, x, cfg, sig) -> dict:
    base = {"family": family, "target": target, "horizon": h}
    try:
        fit = hac_fit(y, x, SIGNAL, hac_lags(h, cfg.hac_min_lags))
    except RegressionError as exc:
        return base | {"note": str(exc)}
    ic, _ = rank_ic(sig, y)
    return base | {
        "stat": fit.t,
        "p": fit.p,
        "coef": fit.coef,
        "se": fit.se,
        "n": fit.n,
        "r2": fit.r2,
        "rank_ic": ic,
    }


def regression_rows(sig, panel, targets, cfg: EvaluationConfig, sample: Sample) -> list[dict]:
    """Returns and delta-VIX on fear with controls r_t, VIX_t, term spread and credit spread."""
    keep = sample.mask(panel.index)
    p, t, s = panel[keep], targets[keep], sig[keep]
    controls = p[["vix", "curve", "credit"]]
    rows = []
    for ticker in (cfg.market.spx, *cfg.market.other_returns):
        x = pd.concat([s, p[f"r_{label(ticker)}"], controls], axis=1)
        for h in cfg.horizons.returns:
            name = f"ret_{label(ticker)}_{h}"
            rows.append(_fit_row("returns", name, h, t[name], x, cfg, s))
    x = pd.concat([s, p[f"r_{label(cfg.market.spx)}"], controls], axis=1)
    for h in cfg.horizons.vix:
        rows.append(_fit_row("dvix", f"dvix_{h}", h, t[f"dvix_{h}"], x, cfg, s))
    return rows


def har_fit_rows(sig, panel, targets, cfg: EvaluationConfig, sample: Sample) -> list[dict]:
    """HAR + VIX + fear on the sample: HAC t-stat of fear on log future realised variance."""
    keep = sample.mask(panel.index)
    rows = []
    for est in cfg.rv_estimators:
        design = har_design(panel[f"var_{est}"], panel["vix"], cfg.har_windows)
        x = pd.concat([sig, design], axis=1)[keep]
        for h in cfg.horizons.vol:
            y = np.log(targets[f"rv_{est}_{h}"])[keep]
            rows.append(_fit_row("har_fit", f"rv_{est}_{h}", h, y, x, cfg, sig[keep]))
    return rows


def forecast_rows(sig, panel, targets, cfg, sample: Sample, base_cache: dict) -> list[dict]:
    """Expanding-window HAR + VIX forecasts with and without fear, scored on `sample` origins."""
    origins = panel.index[sample.mask(panel.index)]
    rows = []
    for est in cfg.rv_estimators:
        design = har_design(panel[f"var_{est}"], panel["vix"], cfg.har_windows)
        for h in cfg.horizons.vol:
            realised = targets[f"rv_{est}_{h}"]
            y = np.log(realised)
            key = (est, h)
            if key not in base_cache:
                base_cache[key] = expanding_forecasts(y, design, origins, h)
            alt = expanding_forecasts(y, pd.concat([design, sig], axis=1), origins, h)
            rows.append(_forecast_row(est, h, realised[origins], base_cache[key], alt, cfg))
    return rows


def _forecast_row(est, h, realised, base, alt, cfg: EvaluationConfig) -> dict:
    both = realised.notna() & base.notna() & alt.notna()
    loss_b, loss_a = qlike(realised[both], base[both]), qlike(realised[both], alt[both])
    dm = diebold_mariano(loss_b, loss_a, h)
    return {
        "family": "forecast",
        "target": f"rv_{est}_{h}",
        "horizon": h,
        "stat": dm.stat,
        "p": dm.p_one_sided,
        "p_two_sided": dm.p_two_sided,
        "qlike_base": float(loss_b.mean()),
        "qlike_fear": float(loss_a.mean()),
        "n": dm.n,
        "is_h1": est == cfg.h1.estimator and h == cfg.h1.horizon,
    }


def granger_rows(sig, panel, cfg: EvaluationConfig, sample: Sample) -> list[dict]:
    """Both directions between daily fear changes and returns, log variance and VIX changes."""
    keep = sample.mask(panel.index)
    fear = sig.diff()[keep]
    market = {
        f"r_{label(cfg.market.spx)}": panel[f"r_{label(cfg.market.spx)}"],
        f"logvar_{cfg.h1.estimator}": np.log(panel[f"var_{cfg.h1.estimator}"]),
        "dvix_daily": panel["vix"].diff(),
    }
    rows = []
    for name, series in market.items():
        for cause, effect, target in (
            (fear, series[keep], f"fear->{name}"),
            (series[keep], fear, f"{name}->fear"),
        ):
            g = granger(cause, effect, cfg.granger_lags)
            rows.append(
                {
                    "family": "granger",
                    "target": target,
                    "horizon": cfg.granger_lags,
                    "stat": g.f,
                    "p": g.p,
                    "n": g.n,
                }
            )
    return rows


def model_tests(
    sig, panel, targets, cfg, sample: Sample, base_cache: dict, scoring: Sample
) -> pd.DataFrame:
    """All of one model's tests; forecasts are scored on `scoring` origins, the rest on `sample`.

    `base_cache` holds the model-free HAR + VIX forecasts, shared across models."""
    rows = [
        *regression_rows(sig, panel, targets, cfg, sample),
        *har_fit_rows(sig, panel, targets, cfg, sample),
        *forecast_rows(sig, panel, targets, cfg, scoring, base_cache),
        *granger_rows(sig, panel, cfg, sample),
    ]
    out = pd.DataFrame(rows)
    out["is_h1"] = [row.get("is_h1", False) for row in rows]
    exploratory = out["p"].where(~out["is_h1"])
    return out.assign(p_holm=holm(exploratory))
