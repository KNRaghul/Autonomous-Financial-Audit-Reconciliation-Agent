"""Runtime settings, read from ``AUDIT_*`` environment variables.

Money is integer cents and percentages are integer basis points, so no float ever reaches
the reconciliation rules.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUDIT_", extra="ignore")

    # Ollama / model
    ollama_url: str = "http://localhost:11434"
    model: str = "qwen3:4b"
    seed: int = 0
    temperature: float = Field(default=0.0, ge=0.0)
    llm_timeout_s: float = Field(default=180.0, gt=0)
    llm_backend: Literal["ollama", "openai"] = "ollama"
    openai_base_url: str = "http://localhost:11434/v1"
    openai_api_key: SecretStr | None = None
    # "none" disables qwen3 thinking on OpenAI-compatible servers (Ollama /v1); "" omits it.
    openai_reasoning_effort: str = "none"

    # Storage
    db_path: Path = Path("data/ledger.db")
    checkpoint_path: Path = Path("data/checkpoints.db")

    # Reconciliation thresholds
    high_value_cents: int = Field(default=1_000_000, ge=0)
    overbill_tolerance_bp: int = Field(default=200, ge=0, le=10_000)
    overbill_tolerance_abs_cents: int = Field(default=10_000, ge=0)
    near_dup_window_days: int = Field(default=30, ge=0)

    # Graph loop bounds
    max_extract_retries: int = Field(default=2, ge=0)
    max_report_retries: int = Field(default=2, ge=0)

    # Optional services
    rag_url: str | None = None
    rag_timeout_s: float = Field(default=30.0, gt=0)
    privacy_backend: Literal["auto", "handoff", "local"] = "auto"
    handoff_db_path: Path = Path("data/handoff.db")

    # API
    # When set, /audit/* requires "Authorization: Bearer <token>".
    api_token: SecretStr | None = None
    shutdown_grace_s: int = Field(default=30, ge=1)  # in-flight audits get this long on SIGTERM

    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
