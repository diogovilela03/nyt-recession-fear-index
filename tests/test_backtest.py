"""Phase 9 acceptance: known-answer accounting, costs on turnover, no same-bar execution,
strategy rules, walk-forward causality, metrics / deflated Sharpe, and the same-day cutoff."""

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fearindex import cli_aggregate
from fearindex.backtest import data, engine, metrics, report, runner, strategies
from fearindex.backtest.engine import CASH
from fearindex.backtest_config import BacktestConfig, load_backtest_config
from fearindex.trading_calendar import SessionCalendar

BCFG = load_backtest_config()
IDX = pd.bdate_range("2020-01-01", periods=10)


def _rets(spy) -> pd.DataFrame:
    return pd.DataFrame({"SPY": spy, CASH: 0.0}, index=IDX[: len(spy)])


def _always(asset: str, n: int) -> pd.DataFrame:
    return pd.DataFrame({asset: 1.0, CASH: 0.0}, index=IDX[:n])


# --- engine ----------------------------------------------------------------------------------


def test_known_answer_buy_and_hold_with_lag_and_entry_cost() -> None:
    rets = _rets([0.01] * 5)
    out = engine.run(_always("SPY", 5), rets, lag=2, costs_bp={"SPY": 1})
    assert out["gross"].tolist() == pytest.approx([0, 0, 0.01, 0.01, 0.01])
    assert out["cost"].tolist() == pytest.approx([0, 0, 1e-4, 0, 0])  # one side, once
    assert out["net"].iloc[2] == pytest.approx(0.01 - 1e-4) and out["turnover"].sum() == 1.0


def test_costs_are_charged_on_every_switch_per_side() -> None:
    rets = _rets([0.0] * 6)
    targets = pd.DataFrame({"SPY": [1, 0, 1, 0, 1, 1.0]}, index=IDX[:6]).assign(
        cash=lambda f: 1 - f["SPY"]
    )
    out = engine.run(targets, rets, lag=1, costs_bp={"SPY": 10})
    assert out["turnover"].tolist() == [0, 1, 1, 1, 1, 1]  # held: cash, 1, 0, 1, 0, 1
    assert out["cost"].sum() == pytest.approx(5 * 10e-4)


def test_no_same_bar_execution() -> None:
    """A signal at close t never earns session t's or (with lag 2) t+1's return."""
    spy = [0.0, 0.0, 0.0, 0.05, 0.07, 0.0]  # big moves on sessions 3 and 4
    targets = pd.DataFrame({"SPY": [0, 0, 0, 1, 0, 0.0]}, index=IDX[:6]).assign(
        cash=lambda f: 1 - f["SPY"]
    )
    lag2 = engine.run(targets, _rets(spy), lag=2, costs_bp={})
    assert lag2["gross"].tolist() == pytest.approx([0, 0, 0, 0, 0, 0])  # in for session 5 only
    lag1 = engine.run(targets, _rets(spy), lag=1, costs_bp={})
    assert lag1["gross"].tolist() == pytest.approx([0, 0, 0, 0, 0.07, 0])


def test_engine_refuses_bad_weights_and_missing_returns() -> None:
    bad = pd.DataFrame({"SPY": 0.6, CASH: 0.6}, index=IDX[:3])
    with pytest.raises(engine.BacktestError, match="sum to 1"):
        engine.run(bad, _rets([0.0] * 3), lag=1, costs_bp={})
    with pytest.raises(engine.BacktestError, match="no returns"):
        engine.run(_always("VXX", 3), _rets([0.0] * 3), lag=1, costs_bp={})
    gap = _rets([0.0, np.nan, 0.0])
    with pytest.raises(engine.BacktestError, match="without a return"):
        engine.run(_always("SPY", 3), gap, lag=0, costs_bp={})


# --- strategies ------------------------------------------------------------------------------


def test_s1_and_s2_rules() -> None:
    z = pd.Series([np.nan, 0.5, 1.5, -0.2, -0.5, 0.1], index=IDX[:6])
    w1 = strategies.s1(z, 1.0, "SPY")
    assert w1["SPY"].tolist() == [0, 1, 0, 1, 1, 1] and w1[CASH].iloc[0] == 1
    ok = pd.Series([False, False, False, False, True, True], index=IDX[:6])
    w2 = strategies.s2(z, 0.0, 1, "SVXY", "VXX", ok)
    assert w2["SVXY"].tolist() == [0, 0, 0, 1, 1, 0]  # z < 0 and not above the day before
    assert w2["VXX"].tolist() == [0, 0, 0, 0, 0, 1] and w2[CASH].tolist() == [1, 1, 1, 0, 0, 0]
    w3 = strategies.s2(z, 0.0, 1, "SVXY", CASH, ok)
    assert list(w3.columns) == ["SVXY", CASH]


def test_contrarian_holds_for_a_fixed_window_after_each_trigger() -> None:
    days = pd.bdate_range("2021-01-04", periods=14)
    z = pd.Series([0, 0, 2.0, 1.5, 1.2, 1.1, 0, 0, 0, 0, 0, 0, 0, 0], index=days)
    w = strategies.contrarian(z, 1.0, 1, 3, "SPY")  # falling vs the day before, hold 3
    # triggers: day 3 (1.5 < 2.0), 4 and 5; day 2 is high but rising, so no trigger
    assert w["SPY"].tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    assert np.allclose(w.sum(axis=1), 1)
    nan_start = strategies.contrarian(z.where(z.index > days[1]), 1.0, 1, 3, "SVXY")
    assert nan_start[CASH].iloc[:2].eq(1).all() and nan_start["SVXY"].sum() == 5


def test_weekly_rebalancing_holds_each_weeks_last_decision() -> None:
    days = pd.bdate_range("2024-01-08", "2024-01-19")  # two Mon-Fri weeks
    targets = pd.DataFrame({"SPY": [1, 0, 1, 0, 0, 1, 1, 1, 1, 1.0]}, index=days).assign(
        cash=lambda f: 1 - f["SPY"]
    )
    held = strategies.weekly(targets, "W-FRI")
    assert held["SPY"].iloc[:4].isna().all() and held["SPY"].iloc[4:9].eq(0).all()
    assert held["SPY"].iloc[9] == 1


# --- data ------------------------------------------------------------------------------------


def test_asset_returns_halve_svxy_before_the_change_and_lag_cash() -> None:
    days = pd.bdate_range("2018-02-22", "2018-03-02")
    rows = []
    for t in ("SPY", "SVXY", "VXX"):
        close = np.cumprod(np.full(len(days), 1.1)) * 10
        rows.append(pd.DataFrame({"ticker": t, "date": days, "adj_close": close}))
    prices = pd.concat(rows)
    fred = pd.DataFrame({"series_id": "DTB3", "date": days, "value": np.arange(len(days)) + 1.0})
    out = data.asset_returns(prices, fred, days, BCFG, max_fill=5)
    change = pd.Timestamp(BCFG.svxy.change_date)
    assert out.loc[out.index < change, "SVXY"].to_numpy() == pytest.approx(0.05)
    assert out.loc[out.index >= change, "SVXY"].to_numpy() == pytest.approx(0.1)
    assert out["SPY"].to_numpy() == pytest.approx(0.1)
    assert out[CASH].iloc[0] == pytest.approx(1.0 / 100 / 252)  # yesterday's rate


# --- walk-forward and random -----------------------------------------------------------------


def _two_years():
    days = pd.bdate_range("2019-01-01", "2020-12-31")
    rng = np.random.default_rng(0)
    z = pd.Series(rng.normal(size=len(days)), index=days)
    spy = np.where(z.shift(2) > 1.0, -0.02, 0.002) + rng.normal(
        0, 0.001, len(days)
    )  # out above 1 helps
    rets = pd.DataFrame({"SPY": spy, "SVXY": 0.0, "VXX": 0.0, CASH: 0.0}, index=days)
    return z, rets


def test_walk_forward_picks_from_past_returns_only() -> None:
    z, rets = _two_years()
    sample = (rets.index[0], rets.index[-1])
    targets, picks = runner.walk_forward(z, rets, BCFG, "daily", 2, sample)
    assert picks[2019] == BCFG.s1.threshold  # no history in the first year
    assert picks[2020] == 0.5 or picks[2020] == 1.0  # exiting at z > 1.5 misses the losses
    tampered = rets.copy()
    tampered.loc[tampered.index.year == 2020, "SPY"] = 0.5
    _, again = runner.walk_forward(z, tampered, BCFG, "daily", 2, sample)
    assert again == picks  # 2020 returns can't change the 2020 pick
    assert targets.notna().all().all() and np.allclose(targets.sum(axis=1), 1)


def test_random_markov_matches_switching_and_time_in() -> None:
    rng = np.random.default_rng(1)
    choice = pd.Series(np.tile([True] * 9 + [False], 300))
    path = runner.random_markov(choice, rng)
    assert abs(path.mean() - 0.9) < 0.05 and abs(np.abs(np.diff(path)).mean() - 0.2) < 0.05


# --- metrics ---------------------------------------------------------------------------------


def test_metrics_known_answers() -> None:
    net = pd.Series([0.1, -0.5, 0.2])
    assert metrics.max_drawdown(net) == pytest.approx(-0.5)
    assert metrics.cagr(pd.Series([0.0] * 252), 252) == pytest.approx(0.0)
    x = pd.Series([0.01, -0.01, 0.02, 0.0])
    assert metrics.sharpe(x, 252) == pytest.approx(x.mean() / x.std() * math.sqrt(252))
    down = math.sqrt((0.01**2) / 4)
    assert metrics.sortino(x, 252) == pytest.approx(x.mean() / down * math.sqrt(252))
    assert math.isnan(metrics.sharpe(pd.Series([0.01] * 3), 252))
    assert math.isnan(metrics.sortino(pd.Series([0.01] * 3), 252))


def test_deflated_sharpe_falls_with_more_trials() -> None:
    rng = np.random.default_rng(2)
    excess = pd.Series(rng.normal(0.0005, 0.01, 1500))
    trials = rng.normal(0, 0.02, 50)
    one = metrics.deflated_sharpe(excess, 1, trials)
    many = metrics.deflated_sharpe(excess, 100, trials)
    assert 0 < many < one < 1
    assert metrics.expected_max_sharpe(1, 0.1) == 0.0 and metrics.expected_max_sharpe(10, 0) == 0.0
    assert math.isnan(metrics.deflated_sharpe(pd.Series([0.0, 0.0, 0.0]), 5, trials))


# --- same-day cutoff -------------------------------------------------------------------------


def test_with_cutoff_rolls_late_news_to_the_next_session() -> None:
    cal = SessionCalendar.load("XNYS", date(2024, 11, 25), date(2024, 12, 3))
    stamps = pd.Series(
        pd.to_datetime(
            [
                "2024-11-26 15:20",
                "2024-11-26 15:30",
                "2024-11-26 15:45",  # normal day, 16:00 close
                "2024-11-29 12:20",
                "2024-11-29 12:45",  # day after Thanksgiving: 13:00 close
            ]
        )
        .tz_localize("America/New_York")
        .tz_convert("UTC")
    )
    std = cal.assign(stamps).dt.strftime("%m-%d").tolist()
    cut = cal.with_cutoff(30).assign(stamps).dt.strftime("%m-%d").tolist()
    assert std == ["11-26", "11-26", "11-26", "11-29", "11-29"]
    assert cut == ["11-26", "11-26", "11-27", "11-29", "12-02"]
    with pytest.raises(ValueError):
        cal.with_cutoff(-1)


def test_same_day_signal_at_t_uses_only_news_before_the_cutoff() -> None:
    """Truncation on article timestamps: dropping every article published after session t's
    cutoff leaves the same-day buckets of sessions <= t unchanged."""
    grid = SessionCalendar.load("XNYS", date(2016, 3, 1), date(2016, 3, 31)).sessions(
        date(2016, 3, 1), date(2016, 3, 31)
    )
    rng = np.random.default_rng(3)
    stamps = pd.Timestamp("2016-03-01", tz="America/New_York") + pd.to_timedelta(
        rng.uniform(0, 29 * 24, 400), unit="h"
    )
    arts = pd.DataFrame(
        {"article_id": [f"a{i}" for i in range(400)], "published_utc": stamps.tz_convert("UTC")}
    )
    full = cli_aggregate.same_day_articles(arts.assign(session=pd.NaT), grid)
    t = grid[10]
    cutoff = (pd.Timestamp(f"{t.date()} 15:30", tz="America/New_York")).tz_convert("UTC")
    early = cli_aggregate.same_day_articles(
        arts[arts["published_utc"] <= cutoff].assign(session=pd.NaT), grid
    )
    a = full[full["session"] <= t].sort_values("article_id").reset_index(drop=True)
    b = early.sort_values("article_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    late = full[full["published_utc"] > cutoff]
    assert (late["session"] > t).all()


# --- config ----------------------------------------------------------------------------------


def test_config_checks() -> None:
    raw = BCFG.model_dump()
    with pytest.raises(ValueError, match="no cost"):
        BacktestConfig.model_validate(raw | {"costs_bp": {"SPY": 1}})
    with pytest.raises(ValueError, match="earlier"):
        BacktestConfig.model_validate(
            raw | {"same_day": {"minutes_before_close": 30, "execution_lag": 2}}
        )
    names = runner.strategy_names(BCFG)
    assert names == [
        "s1_z0.5",
        "s1_z1",
        "s1_z1.5",
        "s1_wf",
        "s2_cash",
        "s2_vxx",
        "c1_spy",
        "c2_svxy",
    ]
    variants = report.fear_variants(["E"], BCFG)
    contrarian = [v for v in variants if runner.is_contrarian(v.strategy)]
    assert len(variants) == 26 and len(contrarian) == 2  # 6 x 2 x 2 + 2 daily next-close
    assert {(v.rebalance, v.timing) for v in contrarian} == {("daily", "next_close")}
