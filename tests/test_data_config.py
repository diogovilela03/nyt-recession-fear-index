from pathlib import Path

import pytest
from pydantic import ValidationError

from fearindex.data_config import load_data_config


def test_repo_config_loads_and_is_consistent() -> None:
    cfg = load_data_config()
    assert cfg.history.start.year == 2015
    assert cfg.history.snapshot_end >= cfg.history.end
    assert "USEPUINDXD" in cfg.fred.all_series
    assert "SPY" in cfg.prices.all_tickers
    assert cfg.gdelt.start.year == 2017


def test_config_rejects_reversed_window(tmp_path: Path) -> None:
    text = (Path(__file__).parents[1] / "configs" / "data.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "data.yaml"
    bad.write_text(text.replace("start: 2015-01-01", "start: 2030-01-01"), encoding="utf-8")
    with pytest.raises(ValidationError, match="after end"):
        load_data_config(bad)


def test_config_rejects_unknown_keys(tmp_path: Path) -> None:
    text = (Path(__file__).parents[1] / "configs" / "data.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "data.yaml"
    bad.write_text(
        text.replace("  mode: timelinevolraw\n", "  mode: timelinevolraw\n  typo_key: 1\n", 1),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="typo_key"):
        load_data_config(bad)
