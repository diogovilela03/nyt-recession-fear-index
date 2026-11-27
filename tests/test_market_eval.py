"""Phase 7 building blocks on synthetic data: variance estimators, targets, HAC regressions,
HAR forecasts (no look-ahead), QLIKE / Diebold-Mariano, Granger, Holm and validation."""

import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import grangercausalitytests

from fearindex.evaluation import granger, har, market_data, regression, targets, validation

IDX = pd.bdate_range("2020-01-01", periods=600)


# --- market data ------------------------------------------------------------------------------


def test_daily_variances_match_the_garman_klass_formula_and_the_floor() -> None:
    ohlc = pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0],
            "high": [102.0, 103.0, 102.0],
            "low": [99.0, 100.0, 102.0],
            "close": [101.0, 102.0, 102.0],
        },
        index=IDX[:3],
    )
    v = market_data.daily_variances(ohlc)
    gk = 0.5 * np.log(103 / 100) ** 2 - (2 * np.log(2) - 1) * np.log(102 / 101) ** 2
    assert v["gk"].iloc[1] == pytest.approx(gk)
    assert v["gk_gap"].iloc[1] == pytest.approx(gk + np.log(101 / 101) ** 2)
    assert v["cc"].iloc[1] == pytest.approx(np.log(102 / 101) ** 2)
    assert v["cc"].iloc[2] == market_data.VARIANCE_FLOOR  # unchanged close, flat bar
    assert np.isnan(v["cc"].iloc[0]) and np.isnan(v["gk_gap"].iloc[0])


def test_ticker_on_sessions_adjusts_for_dividends_and_refuses_gaps() -> None:
    prices = pd.DataFrame(
        {
            "ticker": "X",
            "date": IDX[:2],
            "open": [10.0, 10.0],
            "high": [11.0, 11.0],
            "low": [9.0, 9.0],
            "close": [10.0, 10.0],
            "adj_close": [9.0, 10.0],
            "volume": 1,
        }
    )
    out = market_data.ticker_on_sessions(prices, "X", IDX[:2])
    assert out["open"].tolist() == [9.0, 10.0] and out["close"].tolist() == [9.0, 10.0]
    with pytest.raises(market_data.MarketDataError, match="without prices"):
        market_data.ticker_on_sessions(prices, "X", IDX[:3])


def test_fred_on_sessions_carries_forward_only_a_few_sessions() -> None:
    fred = pd.DataFrame({"series_id": "S", "date": IDX[[0, 5]], "value": [1.0, 2.0]})
    out = market_data.fred_on_sessions(fred, "S", IDX[:4], max_fill=3)
    assert out.tolist() == [1.0, 1.0, 1.0, 1.0]
    with pytest.raises(market_data.MarketDataError, match="without a value"):
        market_data.fred_on_sessions(fred, "S", IDX[:5], max_fill=3)
    with pytest.raises(market_data.MarketDataError, match="not in the data"):
        market_data.fred_on_sessions(fred, "T", IDX[:5], max_fill=3)


# --- targets ----------------------------------------------------------------------------------


def test_targets_start_after_the_origin_and_end_with_the_panel() -> None:
    close = pd.Series([100.0, 110.0, 121.0, 133.1], index=IDX[:4])
    r = targets.forward_return(close, 2)
    assert r.iloc[0] == pytest.approx(np.log(1.21)) and r.iloc[2:].isna().all()
    var = pd.Series([1.0, 2.0, 3.0, 4.0], index=IDX[:4])
    m = targets.forward_mean(var, 2)
    assert m.iloc[0] == pytest.approx(2.5) and m.iloc[1] == pytest.approx(3.5)
    assert m.iloc[2:].isna().all()
    assert targets.forward_change(var, 1).tolist()[:3] == [1.0, 1.0, 1.0]


# --- regressions ------------------------------------------------------------------------------


def test_hac_fit_recovers_a_planted_coefficient() -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"fear": rng.normal(size=600), "c": rng.normal(size=600)}, index=IDX)
    y = 0.5 * x["fear"] - 0.2 * x["c"] + rng.normal(0, 0.5, 600)
    fit = regression.hac_fit(y, x, "fear", lags=5)
    assert fit.coef == pytest.approx(0.5, abs=0.06) and fit.p < 1e-6 and fit.n == 600
    with pytest.raises(regression.RegressionError):
        regression.hac_fit(y.iloc[:20], x.iloc[:20], "fear", lags=5)
    assert regression.hac_lags(22, 5) == 22 and regression.hac_lags(1, 5) == 5


def test_holm_and_rank_ic() -> None:
    adj = regression.holm(pd.Series([0.01, 0.04, np.nan, 0.03]))
    assert adj.round(6).tolist()[:2] == [0.03, 0.06] and np.isnan(adj.iloc[2])
    assert adj.iloc[3] == pytest.approx(0.06)
    s = pd.Series(np.arange(10.0))
    assert regression.rank_ic(s, s**3)[0] == pytest.approx(1.0)
    assert np.isnan(regression.rank_ic(s[:2], s[:2])[0])


# --- HAR, QLIKE, DM ---------------------------------------------------------------------------


def _vol_panel(seed: int = 0):
    rng = np.random.default_rng(seed)
    log_sigma2 = np.empty(len(IDX))
    log_sigma2[0] = -9.0
    for t in range(1, len(IDX)):
        log_sigma2[t] = -9.0 + 0.95 * (log_sigma2[t - 1] + 9.0) + rng.normal(0, 0.3)
    daily_var = pd.Series(np.exp(log_sigma2) * rng.chisquare(1, len(IDX)), index=IDX) + 1e-7
    vix = pd.Series(100 * np.sqrt(252 * np.exp(log_sigma2)), index=IDX)
    return daily_var, vix


def test_expanding_forecasts_never_use_targets_that_end_after_the_origin() -> None:
    daily_var, vix = _vol_panel()
    h = 5
    design = har.har_design(daily_var, vix, (1, 5, 22))
    y = np.log(targets.forward_mean(daily_var, h))
    origins = IDX[400:420]
    full = har.expanding_forecasts(y, design, origins, h)
    origin = origins[10]
    i = IDX.get_loc(origin)
    tampered = y.copy()
    tampered.iloc[i - h + 1 :] = 99.0  # targets whose window ends after the origin
    again = har.expanding_forecasts(tampered, design, pd.DatetimeIndex([origin]), h)
    assert again[origin] == pytest.approx(full[origin])
    assert full.notna().all() and (full > 0).all()
    assert har.expanding_forecasts(y, design, IDX[10:12], h).isna().all()  # too little history


def test_smearing_makes_a_constant_model_unbiased_in_levels() -> None:
    rng = np.random.default_rng(3)
    level = np.exp(rng.normal(-9, 1.0, len(IDX)))
    y = pd.Series(np.log(level), index=IDX)
    x = pd.DataFrame(index=IDX)  # intercept only
    f = har.expanding_forecasts(y, x, IDX[-1:], h=1)
    assert f.iloc[0] == pytest.approx(level[:-1].mean(), rel=1e-9)


def test_qlike_and_diebold_mariano() -> None:
    rv = pd.Series([1.0, 2.0, 4.0])
    assert har.qlike(rv, rv).abs().max() == pytest.approx(0.0)
    rng = np.random.default_rng(1)
    base = pd.Series(1.0 + rng.uniform(0, 1, 300))
    better = base - 0.3 + rng.normal(0, 0.05, 300)
    dm = har.diebold_mariano(base, better, h=5)
    assert dm.stat > 5 and dm.p_one_sided < 1e-6 and dm.mean_loss_diff == pytest.approx(0.3, 0.1)
    worse = har.diebold_mariano(better, base, h=5)
    assert worse.stat < 0 and worse.p_one_sided > 0.99
    assert np.isnan(har.diebold_mariano(base[:5], better[:5], h=1).stat)
    assert np.isnan(har.diebold_mariano(base, base, h=1).stat)  # zero loss differential


# --- Granger and validation -------------------------------------------------------------------


def test_granger_finds_the_planted_direction_only() -> None:
    rng = np.random.default_rng(2)
    x = pd.Series(rng.normal(size=600), index=IDX)
    y = 0.6 * x.shift(1).fillna(0) + rng.normal(0, 0.5, 600)
    assert granger.granger(x, y, lags=3).p < 1e-10
    reverse = granger.granger(y, x, lags=3)  # same F as statsmodels' ssr F-test
    data = pd.concat([x, y], axis=1).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # its deprecated `verbose` default
        expected = grangercausalitytests(data, [3])[3][0]["ssr_ftest"]
    assert reverse.f == pytest.approx(expected[0]) and reverse.p == pytest.approx(expected[1])
    assert np.isnan(granger.granger(x[:10], y[:10], lags=3).f)


def test_validation_table_rows_and_correlations() -> None:
    rng = np.random.default_rng(4)
    vix = pd.Series(20 + rng.normal(0, 1, 600).cumsum(), index=IDX)
    panel = pd.DataFrame({"vix": vix, "epu": 100 + vix * 3})
    signals = {"A": vix * 2, "B": -vix}
    gdelt = pd.Series(
        np.where(np.arange(600) % 7 == 0, np.nan, rng.uniform(0, 0.01, 600)), index=IDX
    )
    table = validation.validation_table(signals, vix, panel, gdelt, window=22)
    a_vix = table[(table["left"] == "A") & (table["right"] == "VIX")].iloc[0]
    assert a_vix["pearson"] == pytest.approx(1.0) and a_vix["n"] == 600
    ab = table[(table["left"] == "A") & (table["right"] == "B")].iloc[0]
    assert ab["spearman"] == pytest.approx(-1.0)
    assert np.isnan(validation.correlate(vix[:2], vix[:2], 22)["pearson"])
    raw = pd.DataFrame({"date": IDX[:3], "share": [0.1, 0.2, 0.3], "missing": [False, True, False]})
    assert validation.gdelt_on_sessions(raw, IDX[:3]).isna().tolist() == [False, True, False]
