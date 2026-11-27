"""Typed, validated loader for configs/sectors.yaml and the keyword cross-check table."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from fearindex.config import PROJECT_ROOT
from fearindex.data_config import _Frozen

SECTORS_CONFIG_PATH = PROJECT_ROOT / "configs" / "sectors.yaml"


class Sector(_Frozen):
    name: str
    etf: str


class WeeklyConfig(_Frozen):
    week_end: str
    ewm_halflife_weeks: PositiveFloat
    min_volume_per_week: PositiveFloat
    horizons_weeks: tuple[PositiveInt, ...] = Field(min_length=1)
    hac_min_lags: PositiveInt


class H2Config(_Frozen):
    long: str
    short: str
    horizon_weeks: PositiveInt


class SectorsConfig(_Frozen):
    tagger: str
    prompt: str = Field(pattern=r"^[a-z0-9_]+_v\d+\.txt$")
    min_relevance: float = Field(ge=0, le=1)
    sectors: dict[str, Sector] = Field(min_length=1)
    economy_wide: str
    keywords: str
    weekly: WeeklyConfig
    h2: H2Config

    @model_validator(mode="after")
    def _letters(self) -> SectorsConfig:
        letters = [*self.sectors, self.economy_wide]
        well_formed = all(len(k) == 1 and k.isupper() for k in letters)
        if not well_formed or len(set(letters)) != len(letters):
            raise ValueError("sector letters and economy_wide must be distinct single capitals")
        etfs = {s.etf for s in self.sectors.values()}
        if self.h2.long not in etfs or self.h2.short not in etfs:
            raise ValueError("h2.long and h2.short must be sector ETFs")
        if self.h2.horizon_weeks not in self.weekly.horizons_weeks:
            raise ValueError("h2.horizon_weeks must be one of weekly.horizons_weeks")
        return self

    @property
    def letters(self) -> tuple[str, ...]:
        return (*self.sectors, self.economy_wide)

    @property
    def prompt_ver(self) -> str:
        return self.prompt.removesuffix(".txt")


def load_sectors_config(path: Path = SECTORS_CONFIG_PATH) -> SectorsConfig:
    return SectorsConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_keywords(cfg: SectorsConfig, root: Path = PROJECT_ROOT / "configs") -> dict[str, str]:
    """Lower-cased NYT subject term -> sector letter; a term may map to one sector only."""
    table = yaml.safe_load((root / cfg.keywords).read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for letter, terms in table.items():
        if letter not in cfg.sectors:
            raise ValueError(f"keyword table letter {letter!r} is not a sector")
        for term in terms:
            if (key := term.lower()) in out:
                raise ValueError(f"keyword {term!r} maps to two sectors")
            out[key] = letter
    return out
