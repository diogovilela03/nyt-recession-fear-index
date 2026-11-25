"""Typed, validated loader for configs/gold.yaml (Phase 3 gold set)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from fearindex.config import PROJECT_ROOT
from fearindex.data_config import _Frozen

GOLD_CONFIG_PATH = PROJECT_ROOT / "configs" / "gold.yaml"


class DrawConfig(_Frozen):
    version: str = Field(pattern=r"^v\d+$")
    seed: int
    uniform: PositiveInt
    enriched: int = Field(ge=0)
    enrich_subjects: tuple[str, ...] = Field(min_length=1)

    @property
    def total(self) -> int:
        return self.uniform + self.enriched


class SplitConfig(_Frozen):
    dev: PositiveInt
    initial_target: PositiveInt


class LabellingConfig(_Frozen):
    guide_version: str = Field(pattern=r"^v\d+$")
    guide_approved: bool = False
    show_date: bool = False
    note_max_chars: PositiveInt
    quote_ngram: PositiveInt


class RelabelConfig(_Frozen):
    n: PositiveInt
    min_days: int = Field(ge=0)
    seed: int
    kappa_target: float = Field(gt=0, le=1)


class ReferenceConfig(_Frozen):
    model: str = Field(min_length=1)
    model_rev: str = Field(pattern=r"^[0-9a-f]{40}$")
    provider: str = Field(pattern=r"^[a-z0-9-]+$")
    endpoint: str = Field(pattern=r"^https://")
    prompt: str = Field(pattern=r"^[a-z0-9_]+_v\d+\.txt$")
    provider_approved: bool = False
    max_tokens: PositiveInt
    timeout_s: PositiveFloat
    min_interval_s: PositiveFloat
    backoff_s: PositiveFloat
    max_attempts: PositiveInt

    @property
    def prompt_ver(self) -> str:
        return self.prompt.removesuffix(".txt")

    @property
    def routed_model(self) -> str:
        """HF router syntax that pins the provider (no automatic fallback)."""
        return f"{self.model}:{self.provider}"


class GoldConfig(_Frozen):
    draw: DrawConfig
    splits: SplitConfig
    labelling: LabellingConfig
    relabel: RelabelConfig
    reference: ReferenceConfig

    @model_validator(mode="after")
    def _sizes(self) -> GoldConfig:
        if not self.splits.dev < self.splits.initial_target <= self.draw.total:
            raise ValueError("need dev < initial_target <= draw size")
        if self.relabel.n > self.splits.initial_target:
            raise ValueError("relabel.n exceeds the initial labelling target")
        return self


def load_gold_config(path: Path = GOLD_CONFIG_PATH) -> GoldConfig:
    return GoldConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
