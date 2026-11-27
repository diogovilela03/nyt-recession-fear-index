"""Typed, validated loader for configs/aggregation.yaml (Phase 6 daily index)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import Field, PositiveInt, model_validator

from fearindex.config import PROJECT_ROOT
from fearindex.data_config import _Frozen

AGGREGATION_CONFIG_PATH = PROJECT_ROOT / "configs" / "aggregation.yaml"


class KalmanConfig(_Frozen):
    log10_lambda_bounds: tuple[float, float]
    band_z: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> KalmanConfig:
        lo, hi = self.log10_lambda_bounds
        if not lo < hi:
            raise ValueError("log10_lambda_bounds must be (low, high) with low < high")
        return self


class AggregationConfig(_Frozen):
    in_sample_end: date
    models: tuple[str, ...] = Field(min_length=1)
    weights: dict[str, str]
    attention_model: str
    kalman: KalmanConfig
    ewma_halflife: float = Field(gt=0)
    zscore_min_periods: PositiveInt

    @model_validator(mode="after")
    def _every_model_has_weights(self) -> AggregationConfig:
        if missing := [m for m in self.models if m not in self.weights]:
            raise ValueError(f"no weights source for models {missing}")
        return self


def load_aggregation_config(path: Path = AGGREGATION_CONFIG_PATH) -> AggregationConfig:
    return AggregationConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
