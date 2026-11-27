"""Typed, validated loader for configs/report.yaml (Phase 10)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field, PositiveInt

from fearindex.config import PROJECT_ROOT
from fearindex.data_config import _Frozen

REPORT_CONFIG_PATH = PROJECT_ROOT / "configs" / "report.yaml"


class EventsConfig(_Frozen):
    model: str
    peaks: PositiveInt
    troughs: int = Field(ge=0)
    min_gap_days: PositiveInt
    max_published: PositiveInt


class LicenceConfig(_Frozen):
    shingle_words: PositiveInt
    min_headline_words: PositiveInt
    scan_globs: tuple[str, ...]


class ReportConfig(_Frozen):
    exports_version: str = Field(pattern=r"^v\d+$")
    max_export_mb: float = Field(gt=0)
    events: EventsConfig
    licence: LicenceConfig


def load_report_config(path: Path = REPORT_CONFIG_PATH) -> ReportConfig:
    return ReportConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
