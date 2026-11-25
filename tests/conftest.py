"""Shared fixtures: a synthetic data dir with an article table, gold CLI pointed at it."""

from pathlib import Path

import pytest
from tests.gold_helpers import approved, synthetic_articles

from fearindex import cli_gold
from fearindex.config import Settings
from fearindex.gold_config import load_gold_config


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    arts = synthetic_articles(500)
    arts = arts.assign(
        published_et=arts["session"].dt.tz_localize("America/New_York"),
        headline=[f"Synthetic headline number {i} about the economy" for i in range(len(arts))],
        abstract="A synthetic abstract written for tests.",
    )
    arts = arts.assign(text=arts["headline"] + ". " + arts["abstract"])
    (tmp_path / "interim").mkdir()
    arts.to_parquet(tmp_path / "interim" / "articles.parquet")
    cfg = approved(load_gold_config())
    monkeypatch.setattr(cli_gold, "Settings", lambda: Settings(_env_file=None, data_dir=tmp_path))
    monkeypatch.setattr(cli_gold, "load_gold_config", lambda: cfg)
    return tmp_path
