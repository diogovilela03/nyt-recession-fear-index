"""Typed, validated loader for configs/models.yaml (Phase 4 scoring models)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, PositiveInt, model_validator

from fearindex.config import PROJECT_ROOT
from fearindex.data_config import _Frozen

MODELS_CONFIG_PATH = PROJECT_ROOT / "configs" / "models.yaml"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
STANCES = ("fear", "neutral_mixed", "no_fear")


class ScoringConfig(_Frozen):
    batch_size: PositiveInt
    max_length: PositiveInt
    device: Literal["auto", "cuda", "cpu"] = "auto"
    chunk_rows: PositiveInt = 4096


class HfModel(_Frozen):
    name: str = Field(pattern=r"^[a-z0-9_]+$")
    hf_id: str = Field(min_length=3)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")


class ToneModel(HfModel):
    labels: dict[str, Literal["fear", "neutral_mixed", "no_fear"]]

    @model_validator(mode="after")
    def _covers_all_stances(self) -> ToneModel:
        if sorted(self.labels.values()) != sorted(STANCES):
            raise ValueError("labels must map onto fear, neutral_mixed and no_fear exactly once")
        return self


class ZeroShotModel(HfModel):
    hypotheses: str = Field(pattern=r"^[a-z0-9_]+_v\d+\.yaml$")
    entailment_label: str = "entailment"

    @property
    def prompt_ver(self) -> str:
        return self.hypotheses.removesuffix(".yaml")


class Hypotheses(_Frozen):
    relevance: str = Field(min_length=10)
    stance: dict[Literal["fear", "neutral_mixed", "no_fear"], str]

    @model_validator(mode="after")
    def _all_stances(self) -> Hypotheses:
        if set(self.stance) != set(STANCES):
            raise ValueError("stance hypotheses must cover fear, neutral_mixed and no_fear")
        return self


class LlmModel(HfModel):
    """E: GGUF weights run by a local llama.cpp build (paths relative to the project root)."""

    gguf: str = Field(pattern=r"\.gguf$")
    base_model: str
    fallback: str
    runtime: str
    gpu_layers: int = Field(ge=0)
    device: str = "Vulkan0"
    prompt: str = Field(pattern=r"^[a-z0-9_]+_v\d+\.txt$")
    port: int = Field(ge=1024, le=65535)
    context: PositiveInt
    top_logprobs: int = Field(ge=4, le=50)
    timeout_s: PositiveInt

    @property
    def prompt_ver(self) -> str:
        return self.prompt.removesuffix(".txt")


class EvaluationConfig(_Frozen):
    baseline: str
    n_boot: PositiveInt
    seed: int


class Stage2Config(_Frozen):
    """Phase 5 stage 2. threshold and cap stay null until chosen from in-sample data; `floor`
    sends each session's top-`floor` articles to the LLM even when below the threshold."""

    in_sample_end: date
    report_thresholds: tuple[float, ...]
    report_caps: tuple[PositiveInt, ...]
    threshold: float | None = Field(default=None, ge=0, le=1)
    cap: PositiveInt | None = None
    floor: int = Field(default=0, ge=0)

    @property
    def frozen(self) -> bool:
        return self.threshold is not None and self.cap is not None


class ModelsConfig(_Frozen):
    scoring: ScoringConfig
    evaluation: EvaluationConfig
    tone: dict[str, ToneModel]
    zeroshot: dict[str, ZeroShotModel]
    llm: dict[str, LlmModel] = Field(default_factory=dict)
    stage2: Stage2Config | None = None

    @model_validator(mode="after")
    def _unique_keys(self) -> ModelsConfig:
        keys = list(self.tone) + list(self.zeroshot) + list(self.llm)
        if len(set(keys)) != len(keys):
            raise ValueError("model keys must be unique across tone and zeroshot")
        return self

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self.tone) + tuple(self.zeroshot) + tuple(self.llm)


def load_models_config(path: Path = MODELS_CONFIG_PATH) -> ModelsConfig:
    return ModelsConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_hypotheses(model: ZeroShotModel, root: Path = PROMPTS_DIR) -> Hypotheses:
    raw = yaml.safe_load((root / model.hypotheses).read_text(encoding="utf-8"))
    return Hypotheses.model_validate(raw)
