"""Typed, validated loader for configs/data.yaml (fails fast on bad values)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

from fearindex.config import PROJECT_ROOT

DATA_CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Window(_Frozen):
    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> Window:
        if self.start > self.end:
            raise ValueError(f"start {self.start} is after end {self.end}")
        return self


class History(Window):
    snapshot_end: date

    @model_validator(mode="after")
    def _snapshot_after_end(self) -> History:
        if self.snapshot_end < self.end:
            raise ValueError(f"snapshot_end {self.snapshot_end} is before end {self.end}")
        return self


class RetryPolicy(_Frozen):
    min_interval_s: PositiveFloat
    backoff_s: PositiveFloat
    max_attempts: PositiveInt


class NytConfig(RetryPolicy):
    compress: bool = True


class NytSearchConfig(RetryPolicy):
    """Article Search fill for days the Archive serves truncated (docs/PROBES.md)."""

    fill: Window  # days whose articles come from Article Search instead of the Archive
    overlap: Window  # days fetched from both endpoints to check they agree


class GdeltConfig(RetryPolicy):
    start: date
    query: str = Field(min_length=1)
    mode: str = "timelinevolraw"


class FredSeries(_Frozen):
    daily: tuple[str, ...]
    low_frequency: tuple[str, ...] = ()


class FredConfig(_Frozen):
    start: date
    series: FredSeries

    @property
    def all_series(self) -> tuple[str, ...]:
        return self.series.daily + self.series.low_frequency


class PriceTickers(_Frozen):
    core: tuple[str, ...]
    vol: tuple[str, ...] = ()
    sectors: tuple[str, ...] = ()


class PricesConfig(_Frozen):
    start: date
    tickers: PriceTickers

    @property
    def all_tickers(self) -> tuple[str, ...]:
        t = self.tickers
        return t.core + t.vol + t.sectors


class DataConfig(_Frozen):
    history: History
    nyt: NytConfig
    nyt_search: NytSearchConfig
    gdelt: GdeltConfig
    fred: FredConfig
    prices: PricesConfig


def load_data_config(path: Path = DATA_CONFIG_PATH) -> DataConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return DataConfig.model_validate(raw)
