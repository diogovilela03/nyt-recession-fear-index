import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fearindex import cli
from fearindex.config import KEY_FIELDS, Settings

runner = CliRunner()


@pytest.fixture
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in (field.upper() for field in KEY_FIELDS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FRED_KEY", "fred-secret")
    monkeypatch.setattr(
        cli, "Settings", lambda: Settings(_env_file=None, data_dir=tmp_path / "data")
    )
    return tmp_path


def test_check_env_never_prints_values(isolated_settings: Path) -> None:
    result = runner.invoke(cli.app, ["check-env"])
    assert result.exit_code == 0
    assert "FRED_KEY           set" in result.output
    assert "ALPHAVANTAGE_KEY   MISSING" in result.output
    assert "fred-secret" not in result.output


def test_probe_writes_summary_file(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli.probes, "probe_fred", lambda session, cache, key: {"ok": key == "fred-secret"}
    )
    result = runner.invoke(cli.app, ["probe", "fred"])
    assert result.exit_code == 0
    saved = json.loads((isolated_settings / "data" / "probes" / "fred.json").read_text())
    assert saved["results"] == {"ok": True}


def test_probe_without_key_fails_cleanly(isolated_settings: Path) -> None:
    result = runner.invoke(cli.app, ["probe", "alphavantage"])
    assert result.exit_code != 0
    assert "ALPHAVANTAGE_KEY is not set" in str(result.exception)
