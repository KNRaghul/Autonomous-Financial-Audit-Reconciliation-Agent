import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from audit_agent.config import Settings, get_settings


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [k for k in os.environ if k.startswith("AUDIT_")]:
        monkeypatch.delenv(key)
    s = Settings()
    assert s.ollama_url == "http://localhost:11434"
    assert s.model == "qwen3:4b"
    assert s.seed == 0
    assert s.temperature == 0.0
    assert s.db_path == Path("data/ledger.db")
    assert s.checkpoint_path == Path("data/checkpoints.db")
    assert s.high_value_cents == 1_000_000
    assert s.overbill_tolerance_bp == 200
    assert s.overbill_tolerance_abs_cents == 10_000
    assert s.near_dup_window_days == 30
    assert s.max_extract_retries == 2
    assert s.max_report_retries == 2
    assert s.rag_url is None
    assert s.rag_timeout_s == 30.0
    assert s.privacy_backend == "auto"
    assert s.handoff_db_path == Path("data/handoff.db")


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUDIT_MODEL", "qwen3:1.7b")
    monkeypatch.setenv("AUDIT_HIGH_VALUE_CENTS", "500000")
    monkeypatch.setenv("AUDIT_OVERBILL_TOLERANCE_BP", "350")
    monkeypatch.setenv("AUDIT_DB_PATH", "/tmp/x.db")  # noqa: S108
    monkeypatch.setenv("AUDIT_RAG_URL", "http://localhost:8000")
    s = Settings()
    assert s.model == "qwen3:1.7b"
    assert s.high_value_cents == 500_000
    assert s.overbill_tolerance_bp == 350
    assert s.db_path == Path("/tmp/x.db")  # noqa: S108
    assert s.rag_url == "http://localhost:8000"


@pytest.mark.parametrize(
    ("env", "value"),
    [
        ("AUDIT_HIGH_VALUE_CENTS", "-1"),
        ("AUDIT_OVERBILL_TOLERANCE_BP", "-1"),
        ("AUDIT_OVERBILL_TOLERANCE_BP", "10001"),
        ("AUDIT_OVERBILL_TOLERANCE_ABS_CENTS", "-5"),
        ("AUDIT_NEAR_DUP_WINDOW_DAYS", "-1"),
        ("AUDIT_MAX_EXTRACT_RETRIES", "-1"),
        ("AUDIT_LLM_TIMEOUT_S", "0"),
        ("AUDIT_HIGH_VALUE_CENTS", "12.5"),
    ],
)
def test_rejects_invalid(monkeypatch: pytest.MonkeyPatch, env: str, value: str) -> None:
    monkeypatch.setenv(env, value)
    with pytest.raises(ValidationError):
        Settings()


def test_bp_upper_bound_inclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUDIT_OVERBILL_TOLERANCE_BP", "10000")
    assert Settings().overbill_tolerance_bp == 10_000


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    first = get_settings()
    monkeypatch.setenv("AUDIT_MODEL", "other")
    assert get_settings() is first
    get_settings.cache_clear()
    assert get_settings().model == "other"
