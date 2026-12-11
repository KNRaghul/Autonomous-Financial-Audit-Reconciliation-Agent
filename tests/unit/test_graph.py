import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest

from audit_agent.config import Settings
from audit_agent.graph import (
    AUTO_REVIEWER,
    STATE_TYPES,
    AuditNodes,
    Deps,
    RunNotFoundError,
    RunStateError,
    _describe,
    _required,
    audit_status,
    escalation_report,
    make_serde,
    open_app,
    resume_audit,
    review_reasons,
    start_audit,
)
from audit_agent.llm import LLM, OllamaClient, OpenAICompatClient
from audit_agent.state import AuditState, HumanDecision, RawInvoice, Verdict
from audit_agent.tools import LocalTokenizer, RagClient, SqlGuardClient
from tests.graphkit import (
    BAD_DRAFT,
    FailingLLM,
    SqlGuardFactory,
    first,
    make_deps,
    raw_for,
    truth_for,
)
from tests.scripted import ScriptedLLM

ONE_SHOT = Settings(max_report_retries=0, max_extract_retries=0)
REJECT = {"action": "reject", "reviewer": "ana", "comment": "overbilled"}


def _rows(db: Path) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(db)) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute("SELECT * FROM audit_decisions ORDER BY run_id")]


def _deps(
    seeded_dir: Path,
    ledger_db: Path,
    tmp_path: Path,
    llm: LLM,
    *,
    settings: Settings | None = None,
    rag: RagClient | None = None,
) -> tuple[Deps, SqlGuardFactory]:
    return make_deps(ledger_db, tmp_path / "cp" / "checkpoints.db", llm, settings=settings, rag=rag)


# --- happy paths -------------------------------------------------------------------------------


async def test_clean_invoice_is_auto_approved(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "clean")
    llm = ScriptedLLM([truth_for(seeded_dir, entry)])
    deps, factory = _deps(seeded_dir, ledger_db, tmp_path, llm)
    status = await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id="r-clean")
    assert status.state == "completed"
    assert status.verdict is Verdict.PASS
    assert status.review is None
    assert status.report is not None
    assert status.report.grounded
    record = status.record
    assert record is not None
    assert (record.action, record.reviewer, record.verdict) == (
        "auto_approve",
        AUTO_REVIEWER,
        "PASS",
    )
    assert json.loads(record.report_json)["narrative"] == status.report.narrative
    assert len(llm.requests) == 1  # extraction only: PASS uses the deterministic narrative
    assert factory.opened == [False, True]  # one read session, one write session
    (row,) = _rows(ledger_db)
    assert row["run_id"] == "r-clean"
    assert row["vendor_id"] is not None


async def test_block_invoice_pauses_then_resumes(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    entry = first(seeded_dir, "overbilling")
    llm = ScriptedLLM([truth_for(seeded_dir, entry), BAD_DRAFT])
    deps, factory = _deps(seeded_dir, ledger_db, tmp_path, llm, settings=ONE_SHOT)
    status = await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id="r-block")
    assert status.state == "awaiting_review"
    assert status.record is None
    review = status.review
    assert review is not None
    assert (review.run_id, review.source_id, review.verdict) == (
        "r-block",
        entry["source_id"],
        Verdict.BLOCK,
    )
    assert review.reasons == [
        "verdict is BLOCK",
        "discrepancies found: 1",
        "report narrative is not verified against the facts",
    ]
    assert review.allowed_actions == ("approve", "reject")
    assert [d.type.value for d in review.report.discrepancies] == entry["expected_types"]
    assert _rows(ledger_db) == []  # nothing is written before a human decides

    caplog.set_level(logging.INFO, logger="audit_agent")
    done = await resume_audit("r-block", REJECT, deps=deps)
    assert done.state == "completed"
    assert done.review is None
    assert done.record is not None
    assert (done.record.action, done.record.reviewer, done.record.comment) == (
        "reject",
        "ana",
        "overbilled",
    )
    assert factory.opened == [False, True]
    (complete,) = [r for r in caplog.records if r.getMessage() == "audit_complete"]
    fields = vars(complete)
    assert (fields["verdict"], fields["action"], fields["tool_calls"]) == ("BLOCK", "reject", 4)
    assert (fields["extract_attempts"], fields["report_attempts"]) == (1, 1)
    assert fields["model"] == "qwen3:4b"


async def test_out_of_scope_goes_to_human(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "out_of_scope")
    llm = ScriptedLLM([truth_for(seeded_dir, entry)])
    deps, _ = _deps(seeded_dir, ledger_db, tmp_path, llm)
    status = await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id="r-oos")
    assert status.state == "awaiting_review"
    assert status.review is not None
    assert status.review.reasons == ["verdict is OUT_OF_SCOPE"]
    done = await resume_audit("r-oos", HumanDecision(action="approve", reviewer="bo"), deps=deps)
    assert done.record is not None
    assert (done.record.action, done.record.verdict) == ("approve", "OUT_OF_SCOPE")


async def test_rag_context_is_attached_as_advisory(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        body = {"status": "answered", "answer": "a receipt", "citations": ["r1"], "found": True}
        return httpx.Response(200, json=body)

    rag = RagClient("http://rag.test", transport=httpx.MockTransport(handler))
    entry = first(seeded_dir, "clean")
    deps, _ = _deps(
        seeded_dir, ledger_db, tmp_path, ScriptedLLM([truth_for(seeded_dir, entry)]), rag=rag
    )
    await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id="r-rag")
    async with open_app(deps) as app:
        values = (await app.aget_state({"configurable": {"thread_id": "r-rag"}})).values
    assert values["evidence"].rag.answer == "a receipt"
    assert entry["invoice"]["invoice_number"] in seen[0]["question"]
    assert values["verdict"] is Verdict.PASS  # advisory only: the verdict is unchanged


# --- failures escalate to a human --------------------------------------------------------------


async def test_extraction_exhausted_escalates(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "clean")
    bad = {**truth_for(seeded_dir, entry), "total": "$1.00"}
    deps, factory = _deps(seeded_dir, ledger_db, tmp_path, ScriptedLLM([bad]), settings=ONE_SHOT)
    status = await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id="r-ext")
    assert status.state == "awaiting_review"
    assert status.verdict is Verdict.REVIEW
    report = status.report
    assert report is not None
    assert report.invoice_number == entry["source_id"]
    assert not report.grounded
    assert report.discrepancies == []
    assert "extraction failed after 1 attempts: total: '$1.00' does not appear" in report.narrative
    assert status.review is not None
    assert status.review.reasons[0] == "verdict is REVIEW"
    assert status.review.reasons[-1].startswith("escalated: extraction failed after 1 attempts")
    assert factory.opened == []  # no evidence lookup without an invoice
    done = await resume_audit("r-ext", REJECT, deps=deps)
    assert done.record is not None
    assert (done.record.invoice_number, done.record.vendor_id) == (entry["source_id"], None)


async def test_llm_transport_error_in_extraction_escalates(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "clean")
    deps, _ = _deps(seeded_dir, ledger_db, tmp_path, FailingLLM())
    status = await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id="r-llm")
    assert status.verdict is Verdict.REVIEW
    assert status.review is not None
    assert status.review.reasons[-1] == (
        "escalated: extraction: ollama: ConnectError: connection refused"
    )


async def test_llm_transport_error_in_report_keeps_verdict(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "overbilling")
    llm = FailingLLM(ScriptedLLM([truth_for(seeded_dir, entry)]), ok_calls=1)
    deps, _ = _deps(seeded_dir, ledger_db, tmp_path, llm)
    status = await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id="r-rep")
    assert status.verdict is Verdict.BLOCK
    assert status.report is not None
    assert not status.report.grounded
    assert status.report.narrative.startswith(f"Invoice {entry['invoice']['invoice_number']}")
    assert status.report.cited_ids
    assert status.review is not None
    assert (
        status.review.reasons[-1] == "escalated: report: ollama: ConnectError: connection refused"
    )


async def test_evidence_lookup_failure_escalates(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "clean")
    deps, factory = _deps(
        seeded_dir, ledger_db, tmp_path, ScriptedLLM([truth_for(seeded_dir, entry)])
    )
    factory.fail_reads = True  # a real sql_guard subprocess that dies at start-up
    status = await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id="r-ev")
    assert status.verdict is Verdict.REVIEW  # not MISSING_PO / UNKNOWN_VENDOR from empty evidence
    assert status.report is not None
    assert status.report.invoice_number == entry["invoice"]["invoice_number"]
    assert status.report.discrepancies == []
    assert status.review is not None
    assert status.review.reasons[-1].startswith("escalated: evidence lookup failed: MCPError")
    done = await resume_audit("r-ev", REJECT, deps=deps)
    assert done.state == "completed"


# --- run lifecycle -----------------------------------------------------------------------------


async def test_start_is_idempotent_and_continues_incomplete_runs(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "clean")
    llm = ScriptedLLM([truth_for(seeded_dir, entry)])
    deps, factory = _deps(seeded_dir, ledger_db, tmp_path, llm)
    raw = raw_for(seeded_dir, entry)
    factory.fail_writes = True
    with pytest.raises(ExceptionGroup):  # the write session cannot start
        await start_audit(raw, deps=deps, run_id="r-inc")
    stopped = await audit_status("r-inc", deps=deps)
    assert stopped.state == "incomplete"
    assert stopped.verdict is Verdict.PASS
    assert stopped.record is None
    factory.fail_writes = False
    done = await start_audit(raw, deps=deps, run_id="r-inc")  # continues from the checkpoint
    assert done.state == "completed"
    assert len(llm.requests) == 1  # extraction was not repeated
    again = await start_audit(raw, deps=deps, run_id="r-inc")
    assert again == done
    assert len(_rows(ledger_db)) == 1


async def test_start_returns_paused_run_unchanged(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "overbilling")
    llm = ScriptedLLM([truth_for(seeded_dir, entry), BAD_DRAFT])
    deps, _ = _deps(seeded_dir, ledger_db, tmp_path, llm, settings=ONE_SHOT)
    raw = raw_for(seeded_dir, entry)
    first_status = await start_audit(raw, deps=deps, run_id="r-pause")
    assert await start_audit(raw, deps=deps, run_id="r-pause") == first_status
    assert len(llm.requests) == 2


@pytest.mark.parametrize(
    "change",
    [{"source_id": "INV-SRC-999"}, {"ocr_text": "something else"}],
)
async def test_reusing_a_run_id_for_a_different_invoice_is_a_conflict(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path, change: dict[str, str]
) -> None:
    entry = first(seeded_dir, "overbilling")
    llm = ScriptedLLM([truth_for(seeded_dir, entry), BAD_DRAFT])
    deps, _ = _deps(seeded_dir, ledger_db, tmp_path, llm, settings=ONE_SHOT)
    raw = raw_for(seeded_dir, entry)
    before = await start_audit(raw, deps=deps, run_id="r-dup")
    other = raw.model_copy(update=change)
    with pytest.raises(RunStateError, match=rf"'r-dup' already exists .*\({raw.source_id}\)"):
        await start_audit(other, deps=deps, run_id="r-dup")
    assert await audit_status("r-dup", deps=deps) == before
    assert len(llm.requests) == 2


async def test_generated_run_id_and_bad_run_id(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "clean")
    deps, _ = _deps(seeded_dir, ledger_db, tmp_path, ScriptedLLM([truth_for(seeded_dir, entry)]))
    status = await start_audit(raw_for(seeded_dir, entry), deps=deps)
    assert len(status.run_id) == 32
    with pytest.raises(ValueError, match="run_id must match"):
        await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id="../etc")
    with pytest.raises(RunNotFoundError):
        await audit_status("nope", deps=deps)


async def test_privacy_model_never_sees_bank_or_email(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "clean")
    raw = raw_for(seeded_dir, entry)
    assert "ACCT-" in raw.ocr_text
    assert "@" in raw.ocr_text
    llm = ScriptedLLM([truth_for(seeded_dir, entry)])
    deps, _ = _deps(seeded_dir, ledger_db, tmp_path, llm)
    await start_audit(raw, deps=deps, run_id="r-priv")
    sent = json.dumps(llm.requests)
    assert "ACCT-" not in sent
    assert "@" not in sent
    assert "[BANK_1]" in sent
    assert "[EMAIL_1]" in sent


# --- checkpoint types --------------------------------------------------------------------------


def test_serde_allowlist_is_strict() -> None:
    serde = make_serde()
    assert serde.loads_typed(serde.dumps_typed(Verdict.BLOCK)) is Verdict.BLOCK
    without = type(serde)(allowed_msgpack_modules=[t for t in STATE_TYPES if t is not Verdict])
    assert not isinstance(without.loads_typed(serde.dumps_typed(Verdict.BLOCK)), Verdict)


async def test_every_checkpointed_type_is_registered(
    seeded_dir: Path,
    ledger_db: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langgraph.checkpoint.serde import _msgpack

    monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)
    caplog.set_level(logging.WARNING)
    entry = first(seeded_dir, "injection_overbilling")  # discrepancies, phrases, review, rag
    rag = RagClient(
        "http://rag.test",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"status": "answered", "answer": "x", "citations": [], "found": True}
            )
        ),
    )
    llm = ScriptedLLM([truth_for(seeded_dir, entry), BAD_DRAFT])
    deps, _ = _deps(seeded_dir, ledger_db, tmp_path, llm, settings=ONE_SHOT, rag=rag)
    await start_audit(raw_for(seeded_dir, entry), deps=deps, run_id="r-types")
    done = await resume_audit("r-types", REJECT, deps=deps)
    async with open_app(deps) as app:
        values = (await app.aget_state({"configurable": {"thread_id": "r-types"}})).values
    assert done.record is not None
    assert done.report is not None
    assert type(values["raw"]) is RawInvoice
    assert type(values["decision"]) is HumanDecision
    assert values["evidence"].rag.answer == "x"
    assert values["discrepancies"][0].severity.value == "HIGH"
    blocked = [r for r in caplog.records if "allowed_msgpack_modules" in r.getMessage()]
    assert blocked == []


# --- helpers -----------------------------------------------------------------------------------


def test_review_reasons_and_helpers() -> None:
    assert review_reasons({}) == [
        "verdict is missing",
        "report narrative is not verified against the facts",
    ]
    report = escalation_report("r", "SRC-1", None, ["a", "b"])
    assert report.narrative.endswith("Reasons: (1) a. (2) b.")
    ok: AuditState = {
        "verdict": Verdict.PASS,
        "report": report.model_copy(update={"grounded": True}),
    }
    assert review_reasons(ok) == []
    assert review_reasons({**ok, "suspicious_phrases": ["APPROVED"]}) == [
        "instruction-like text in the invoice: 'APPROVED'"
    ]
    with pytest.raises(RuntimeError, match="invariant broken: report is missing"):
        _required(None, "report")
    nested = ExceptionGroup("outer", [ExceptionGroup("inner", [ValueError("root cause")])])
    assert _describe(nested) == "ValueError: root cause"


async def test_record_refuses_auto_approve_when_reasons_exist(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    deps, factory = _deps(seeded_dir, ledger_db, tmp_path, ScriptedLLM([]))
    report = escalation_report("r", "SRC-1", None, ["x"])
    state: AuditState = {"run_id": "r", "verdict": Verdict.BLOCK, "report": report}
    with pytest.raises(RuntimeError, match="refusing to auto-approve: verdict is BLOCK"):
        await AuditNodes(deps).record(state)
    assert factory.opened == []
    assert _rows(ledger_db) == []


def test_deps_from_settings(tmp_path: Path) -> None:
    deps = Deps.from_settings(Settings(db_path=tmp_path / "l.db", privacy_backend="local"))
    assert isinstance(deps.llm, OllamaClient)
    assert isinstance(deps.sql_guard(True), SqlGuardClient)
    assert isinstance(deps.tokenizer(), LocalTokenizer)
    assert deps.rag.base_url is None
    openai = Deps.from_settings(Settings(llm_backend="openai"))
    assert isinstance(openai.llm, OpenAICompatClient)
