"""Typed, validated loader for configs/evaluation.yaml (Phase 7 market evaluation)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import Field, PositiveInt, model_validator

from fearindex.config import PROJECT_ROOT
from fearindex.data_config import _Frozen

EVALUATION_CONFIG_PATH = PROJECT_ROOT / "configs" / "evaluation.yaml"


class MarketSeries(_Frozen):
    spx: str
    spy: str
    other_returns: tuple[str, ...]
    vix: str
    curve: str
    credit: str
    epu: str
    max_fill: PositiveInt


class Horizons(_Frozen):
    returns: tuple[PositiveInt, ...] = Field(min_length=1)
    vol: tuple[PositiveInt, ...] = Field(min_length=1)
    vix: tuple[PositiveInt, ...] = Field(min_length=1)


class H1Config(_Frozen):
    estimator: str
    horizon: PositiveInt


class EvaluationConfig(_Frozen):
    in_sample_end: date
    pseudo_oos_start: date
    oos_start: date
    oos_end: date
    models: tuple[str, ...] = Field(min_length=1)
    signal: str
    attention_model: str
    market: MarketSeries
    horizons: Horizons
    rv_estimators: tuple[str, ...] = Field(min_length=1)
    hac_min_lags: PositiveInt
    har_windows: tuple[PositiveInt, ...] = Field(min_length=1)
    h1: H1Config
    granger_lags: PositiveInt
    validation_window: PositiveInt

    @model_validator(mode="after")
    def _consistent(self) -> EvaluationConfig:
        if not self.pseudo_oos_start <= self.in_sample_end < self.oos_start <= self.oos_end:
            raise ValueError("need pseudo_oos_start <= in_sample_end < oos_start <= oos_end")
        if self.h1.estimator not in self.rv_estimators:
            raise ValueError(f"h1.estimator {self.h1.estimator!r} is not in rv_estimators")
        if self.h1.horizon not in self.horizons.vol:
            raise ValueError(f"h1.horizon {self.h1.horizon} is not in horizons.vol")
        return self


def load_evaluation_config(path: Path = EVALUATION_CONFIG_PATH) -> EvaluationConfig:
    return EvaluationConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
