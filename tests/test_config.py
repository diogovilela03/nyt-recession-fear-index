from pathlib import Path

import pytest

from fearindex.config import KEY_FIELDS, MissingSecretError, Settings


def make_settings(tmp_path: Path, content: str) -> Settings:
    env_file = tmp_path / ".env"
    env_file.write_text(content, encoding="utf-8")
    return Settings(_env_file=env_file, data_dir=tmp_path / "data")


@pytest.fixture(autouse=True)
def clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (field.upper() for field in KEY_FIELDS):
        monkeypatch.delenv(name, raising=False)


def test_require_returns_key_from_env_file(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, "ALPHAVANTAGE_KEY=abc123\n")
    assert settings.require("alphavantage_key") == "abc123"


def test_require_raises_clear_error_when_missing(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, "FRED_KEY=\n")
    with pytest.raises(MissingSecretError, match="FRED_KEY is not set"):
        settings.require("fred_key")


def test_require_rejects_unknown_field(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, "")
    with pytest.raises(ValueError, match="Unknown secret field"):
        settings.require("password")


def test_key_status_reports_booleans_only(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, "NEWSAPI_KEY=secret-value\n")
    status = settings.key_status()
    assert status["NEWSAPI_KEY"] is True
    assert status["FRED_KEY"] is False
    assert "secret-value" not in repr(status)


def test_secret_not_exposed_in_repr(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, "ALPHAVANTAGE_KEY=topsecret\n")
    assert "topsecret" not in repr(settings)
    assert settings.raw_dir == tmp_path / "data" / "raw"
