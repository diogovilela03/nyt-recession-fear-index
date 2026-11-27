"""Typed, validated loader for configs/backtest.yaml (Phase 9 backtests)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, PositiveInt, model_validator

from fearindex.config import PROJECT_ROOT
from fearindex.data_config import _Frozen

BACKTEST_CONFIG_PATH = PROJECT_ROOT / "configs" / "backtest.yaml"


class Assets(_Frozen):
    equity: str
    short_vol: str
    long_vol: str
    cash: str


class SvxyConfig(_Frozen):
    change_date: date
    pre_change_scale: float = Field(gt=0, le=1)


class S1Config(_Frozen):
    threshold: float
    sensitivity: tuple[float, ...]
    walk_forward: tuple[float, ...] = Field(min_length=2)


class S2Config(_Frozen):
    low_below: float
    rising_window: PositiveInt


class ContrarianConfig(_Frozen):
    trigger_above: float
    falling_window: PositiveInt
    hold_sessions: PositiveInt


class SameDayConfig(_Frozen):
    minutes_before_close: PositiveInt
    execution_lag: PositiveInt


class RandomConfig(_Frozen):
    n: PositiveInt
    seed: int


class BacktestConfig(_Frozen):
    models: tuple[str, ...] = Field(min_length=1)
    signal: str
    vix_min_periods: PositiveInt
    assets: Assets
    svxy: SvxyConfig
    s1: S1Config
    s2: S2Config
    contrarian: ContrarianConfig
    rebalance: tuple[Literal["daily", "weekly"], ...] = Field(min_length=1)
    week_end: str
    execution_lag: PositiveInt
    same_day: SameDayConfig
    costs_bp: dict[str, float]
    cost_sensitivity_bp: dict[str, tuple[float, ...]]
    random: RandomConfig
    trading_days: PositiveInt

    @model_validator(mode="after")
    def _consistent(self) -> BacktestConfig:
        traded = {self.assets.equity, self.assets.short_vol, self.assets.long_vol}
        if missing := traded - set(self.costs_bp):
            raise ValueError(f"no cost for {sorted(missing)}")
        if self.same_day.execution_lag >= self.execution_lag:
            raise ValueError("the same-day variant must trade earlier than the default")
        return self


def load_backtest_config(path: Path = BACKTEST_CONFIG_PATH) -> BacktestConfig:
    return BacktestConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
