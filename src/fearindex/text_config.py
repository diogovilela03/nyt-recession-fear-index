"""Typed, validated loader for configs/text.yaml (Phase 2 text pipeline)."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import yaml
from pydantic import Field, PositiveInt, field_validator

from fearindex.config import PROJECT_ROOT
from fearindex.data_config import Window, _Frozen

TEXT_CONFIG_PATH = PROJECT_ROOT / "configs" / "text.yaml"


class CalendarConfig(_Frozen):
    exchange: str
    timezone: str


class OpinionConfig(_Frozen):
    desks: tuple[str, ...]
    types: tuple[str, ...]


class TextCleanConfig(_Frozen):
    min_chars: PositiveInt
    boilerplate: tuple[str, ...] = ()

    @field_validator("boilerplate")
    @classmethod
    def _compiles(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        for p in patterns:
            re.compile(p)
        return patterns


class DedupeConfig(_Frozen):
    shingle_words: PositiveInt
    jaccard_threshold: float = Field(gt=0, le=1)
    window_days: PositiveInt


class KnownGap(Window):
    reason: str = Field(min_length=1)

    def covers(self, day: date) -> bool:
        return self.start <= day <= self.end


class TextConfig(_Frozen):
    calendar: CalendarConfig
    sections: dict[str, str]
    opinion: OpinionConfig
    document_types: tuple[str, ...]
    exclude_types: tuple[str, ...]
    text: TextCleanConfig
    dedupe: DedupeConfig
    known_gaps: tuple[KnownGap, ...] = ()

    def is_known_gap(self, day: date) -> bool:
        return any(gap.covers(day) for gap in self.known_gaps)

    @field_validator("sections")
    @classmethod
    def _non_empty(cls, sections: dict[str, str]) -> dict[str, str]:
        if not sections:
            raise ValueError("sections allowlist is empty")
        return sections


def load_text_config(path: Path = TEXT_CONFIG_PATH) -> TextConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return TextConfig.model_validate(raw)
