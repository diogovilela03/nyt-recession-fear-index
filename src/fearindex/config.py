"""Settings: secrets from .env (never hardcoded), paths derived from the project root."""

from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

KEY_FIELDS = (
    "nyt_key",
    "fred_key",
    "hf_token",
    "alphavantage_key",  # kept only to reproduce the Phase 0 probe (endpoint is premium)
    "newsapi_key",  # kept only to reproduce the Phase 0 NewsAPI probe
)


class MissingSecretError(RuntimeError):
    """Raised when a required API key is absent from the environment / .env."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    nyt_key: SecretStr | None = None
    fred_key: SecretStr | None = None
    hf_token: SecretStr | None = None
    alphavantage_key: SecretStr | None = None
    newsapi_key: SecretStr | None = None
    data_dir: Path = PROJECT_ROOT / "data"

    def require(self, field: str) -> str:
        """Return the secret value for `field`, or fail with a clear message."""
        if field not in KEY_FIELDS:
            raise ValueError(f"Unknown secret field: {field!r}")
        value: SecretStr | None = getattr(self, field)
        if value is None or not value.get_secret_value().strip():
            raise MissingSecretError(
                f"{field.upper()} is not set. Add it to {PROJECT_ROOT / '.env'} (see .env.example)."
            )
        return value.get_secret_value().strip()

    def key_status(self) -> dict[str, bool]:
        """Which keys are configured (booleans only, never the values)."""
        status = {}
        for field in KEY_FIELDS:
            value: SecretStr | None = getattr(self, field)
            status[field.upper()] = bool(value and value.get_secret_value().strip())
        return status

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"
