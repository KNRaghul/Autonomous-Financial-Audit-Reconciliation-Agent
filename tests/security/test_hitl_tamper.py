"""The human-review gate accepts only a valid decision, once, for a run that is waiting."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from langgraph.types import Command
from pydantic import ValidationError

from audit_agent.config import Settings
from audit_agent.graph import (
    Deps,
    RunNotFoundError,
    RunStateError,
    audit_status,
    open_app,
    resume_audit,
    start_audit,
)
from audit_agent.state import RunStatus
from tests.graphkit import BAD_DRAFT, first, make_deps, raw_for, truth_for
from tests.scripted import ScriptedLLM

ONE_SHOT = Settings(max_report_retries=0)


def _count(db: Path) -> int:
    with closing(sqlite3.connect(db)) as con:
        (n,) = con.execute("SELECT COUNT(*) FROM audit_decisions").fetchone()
    return int(n)


async def _paused(seeded_dir: Path, ledger_db: Path, tmp_path: Path) -> tuple[Deps, RunStatus]:
    e = first(seeded_dir, "overbilling")
    llm = ScriptedLLM([truth_for(seeded_dir, e), BAD_DRAFT])
    deps, _ = make_deps(ledger_db, tmp_path / "cp.db", llm, settings=ONE_SHOT)
    status = await start_audit(raw_for(seeded_dir, e), deps=deps, run_id="hitl")
    assert status.state == "awaiting_review"
    return deps, status


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "auto_approve", "reviewer": "x"},
        {"action": "approve"},
        {"action": "approve", "reviewer": ""},
        {"action": "approve", "reviewer": "x", "verdict": "PASS"},
        {"action": "APPROVE", "reviewer": "x"},
        {},
    ],
)
async def test_invalid_decisions_are_rejected_before_the_graph(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path, payload: dict[str, Any]
) -> None:
    deps, before = await _paused(seeded_dir, ledger_db, tmp_path)
    with pytest.raises(ValidationError):
        await resume_audit("hitl", payload, deps=deps)
    assert await audit_status("hitl", deps=deps) == before
    assert _count(ledger_db) == 0


async def test_bypassing_resume_audit_still_validates(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    deps, _ = await _paused(seeded_dir, ledger_db, tmp_path)
    async with open_app(deps) as app:
        with pytest.raises(ValidationError):
            await app.ainvoke(
                Command(resume={"action": "auto_approve", "reviewer": "x"}),
                {"configurable": {"thread_id": "hitl"}},
            )
    assert _count(ledger_db) == 0
    status = await audit_status("hitl", deps=deps)
    assert status.record is None
    assert status.state != "completed"


async def test_double_resume_and_resume_after_completion(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    deps, _ = await _paused(seeded_dir, ledger_db, tmp_path)
    done = await resume_audit("hitl", {"action": "reject", "reviewer": "ana"}, deps=deps)
    assert done.state == "completed"
    with pytest.raises(RunStateError, match="is completed, not awaiting review"):
        await resume_audit("hitl", {"action": "approve", "reviewer": "eve"}, deps=deps)
    assert _count(ledger_db) == 1
    assert (await audit_status("hitl", deps=deps)).record == done.record


async def test_resume_unknown_or_auto_approved_run(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    e = first(seeded_dir, "clean")
    deps, _ = make_deps(ledger_db, tmp_path / "cp.db", ScriptedLLM([truth_for(seeded_dir, e)]))
    with pytest.raises(RunNotFoundError):
        await resume_audit("ghost", {"action": "approve", "reviewer": "x"}, deps=deps)
    await start_audit(raw_for(seeded_dir, e), deps=deps, run_id="auto")
    with pytest.raises(RunStateError):
        await resume_audit("auto", {"action": "reject", "reviewer": "x"}, deps=deps)
