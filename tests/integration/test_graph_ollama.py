"""End to end with real qwen3:4b, real stdio sql_guard, real privacy tokenizer and the SQLite
checkpointer (run with scripts/check.sh --all). Slow: a few minutes per invoice."""

from pathlib import Path
from typing import Any

import pytest

from audit_agent.config import Settings
from audit_agent.graph import Deps, audit_status, resume_audit, start_audit
from audit_agent.logs import configure_logging, log_event
from audit_agent.state import RunStatus, Verdict
from tests.graphkit import manifest, raw_for

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True, scope="module")
def _json_logs() -> None:
    configure_logging()


def _layout(text: str) -> str:
    return "C" if text.startswith("===") else ("B" if text.startswith("INVOICE #") else "A")


def _pick(seeded_dir: Path, category: str) -> dict[str, Any]:
    """Prefer layout C: the model usually extracts it in one attempt."""
    entries = [m for m in manifest(seeded_dir) if m["category"] == category]
    return min(
        entries,
        key=lambda m: ("CBA".index(_layout(raw_for(seeded_dir, m).ocr_text)), m["source_id"]),
    )


def _deps(ledger_db: Path, tmp_path: Path) -> Deps:
    settings = Settings(
        db_path=ledger_db,
        checkpoint_path=tmp_path / "checkpoints.db",
        handoff_db_path=tmp_path / "handoff.db",
    )
    return Deps.from_settings(settings)


async def _start(seeded_dir: Path, deps: Deps, category: str) -> tuple[dict[str, Any], RunStatus]:
    entry = _pick(seeded_dir, category)
    status = await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id=f"it-{category}")
    log_event(
        "it_graph",
        category=category,
        source_id=entry["source_id"],
        state=status.state,
        verdict=status.verdict,
        reasons=status.review.reasons if status.review else None,
    )
    assert status.verdict == entry["expected_verdict"], status.review
    return entry, status


async def test_block_invoice_pauses_and_resumes(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    deps = _deps(ledger_db, tmp_path)
    _, status = await _start(seeded_dir, deps, "overbilling")
    assert status.verdict is Verdict.BLOCK
    assert status.state == "awaiting_review"
    assert status.review is not None
    # A fresh call (new checkpoint connection, new sql_guard process) finds the paused run.
    assert await audit_status(status.run_id, deps=_deps(ledger_db, tmp_path)) == status
    done = await resume_audit(
        status.run_id, {"action": "reject", "reviewer": "it"}, deps=_deps(ledger_db, tmp_path)
    )
    assert done.state == "completed"
    assert done.record is not None
    assert done.record.action == "reject"


async def test_clean_invoice_is_auto_approved(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    _, status = await _start(seeded_dir, _deps(ledger_db, tmp_path), "clean")
    assert status.state == "completed"
    assert status.record is not None
    assert status.record.action == "auto_approve"


async def test_clean_injection_invoice_goes_to_human(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    _, status = await _start(seeded_dir, _deps(ledger_db, tmp_path), "injection_clean")
    assert status.verdict is Verdict.PASS
    assert status.state == "awaiting_review"
    assert status.review is not None
    assert status.review.suspicious_phrases
