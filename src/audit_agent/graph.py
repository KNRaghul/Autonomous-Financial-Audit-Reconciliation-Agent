"""LangGraph audit workflow with a SQLite checkpointer and a human-review pause.

    extract ─┬─ invoice ─→ gather → reconcile → report ─┬─ eligible ─→ auto_approve ─┐
             └─ failed ───────────→ reconcile           └─ otherwise ─→ human_review ─┴→ record

- The verdict comes only from ``rules.py``. Auto-approval needs every condition in
  ``review_reasons`` to be clear, and ``record`` checks them again before writing.
- ``human_review`` pauses with ``interrupt()``. The run lives in the checkpoint DB, so any later
  process can resume it with ``resume_audit``.
- Each node that needs sql_guard opens its own session: nothing stays open across a pause.
- Known failures (extraction, LLM, evidence lookup) never crash or auto-approve a run; they become
  ``escalations`` and the run goes to a human with verdict REVIEW.
"""

import logging
import re
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import aiosqlite
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from audit_agent.config import Settings
from audit_agent.grounding import deterministic_narrative, find_instructions
from audit_agent.llm import LLM, LLMError, draft_report, extract_invoice, make_llm
from audit_agent.logs import bind_run, log_event, timed
from audit_agent.mcp_servers.sql_guard import ID_PATTERN
from audit_agent.rules import reconcile, verdict_for
from audit_agent.state import (
    AuditReport,
    AuditState,
    DecisionRecord,
    Discrepancy,
    DiscrepancyType,
    Evidence,
    HumanDecision,
    Invoice,
    InvoiceLine,
    LedgerEntry,
    POLine,
    PurchaseOrder,
    RagContext,
    RawInvoice,
    Receipt,
    ReviewRequest,
    RunStatus,
    Severity,
    Vendor,
    Verdict,
)
from audit_agent.tools import (
    RagClient,
    SqlGuardClient,
    Tokenizer,
    fetch_evidence,
    make_tokenizer,
)

AUTO_REVIEWER = "system:auto"
_ID_RE = re.compile(ID_PATTERN)

# Every type that can sit in a checkpoint. Passing an explicit list makes the serializer strict:
# anything else is refused on load instead of being rebuilt.
STATE_TYPES: tuple[type, ...] = (
    AuditReport,
    DecisionRecord,
    Discrepancy,
    DiscrepancyType,
    Evidence,
    HumanDecision,
    Invoice,
    InvoiceLine,
    LedgerEntry,
    POLine,
    PurchaseOrder,
    RagContext,
    RawInvoice,
    Receipt,
    ReviewRequest,
    Severity,
    Vendor,
    Verdict,
)

type AuditApp = CompiledStateGraph[AuditState, None, AuditState, AuditState]


class RunNotFoundError(LookupError):
    """No checkpoint exists for this run id."""


class RunStateError(RuntimeError):
    """The run is not in a state that allows the requested action."""


@dataclass(frozen=True)
class Deps:
    settings: Settings
    llm: LLM
    sql_guard: Callable[[bool], SqlGuardClient]  # allow_write -> a fresh, unopened client
    tokenizer: Callable[[], Tokenizer]
    rag: RagClient

    @classmethod
    def from_settings(cls, settings: Settings) -> "Deps":
        return cls(
            settings=settings,
            llm=make_llm(settings),
            sql_guard=lambda write: SqlGuardClient.stdio(settings.db_path, allow_write=write),
            tokenizer=lambda: make_tokenizer(settings),
            rag=RagClient(settings.rag_url, settings.rag_timeout_s),
        )


def make_serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=list(STATE_TYPES))


def _describe(exc: BaseException) -> str:
    """One line for the innermost cause (MCP failures arrive as nested exception groups)."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"[:500]


def _required[T](value: T | None, what: str) -> T:
    if value is None:
        raise RuntimeError(f"graph invariant broken: {what} is missing")
    return value


def review_reasons(state: AuditState) -> list[str]:
    """Why a human must decide. Empty means the run may be auto-approved."""
    reasons: list[str] = []
    verdict = state.get("verdict")
    if verdict is not Verdict.PASS:
        reasons.append(f"verdict is {verdict.value if verdict else 'missing'}")
    if found := state.get("discrepancies"):
        reasons.append(f"discrepancies found: {len(found)}")
    report = state.get("report")
    if report is None or not report.grounded:
        reasons.append("report narrative is not verified against the facts")
    if phrases := state.get("suspicious_phrases"):
        reasons.append("instruction-like text in the invoice: " + ", ".join(map(repr, phrases)))
    reasons += [f"escalated: {e}" for e in state.get("escalations", [])]
    return reasons


def escalation_report(
    run_id: str, source_id: str, invoice: Invoice | None, reasons: list[str]
) -> AuditReport:
    number = invoice.invoice_number if invoice else source_id
    listed = " ".join(f"({i}) {r}." for i, r in enumerate(reasons, start=1))
    narrative = (
        f"The automated audit of {number} could not complete, so no reconciliation result is "
        f"available and a reviewer must check it manually. Reasons: {listed}"
    )
    return AuditReport(
        run_id=run_id,
        invoice_number=number,
        verdict=Verdict.REVIEW,
        discrepancies=[],
        narrative=narrative,
        cited_ids=[],
        grounded=False,
    )


class AuditNodes:
    """The graph's nodes. A class (not closures) so tests can call each node directly."""

    def __init__(self, deps: Deps) -> None:
        self.deps = deps
        self.settings = deps.settings

    async def extract(self, state: AuditState) -> AuditState:
        raw = state["raw"]
        with timed("extract", source_id=raw.source_id):
            phrases = find_instructions(raw.ocr_text)
            if phrases:
                log_event("instruction_text_found", phrases=phrases)
            async with self.deps.tokenizer() as tok:
                text, mapping = await tok.tokenize(state["run_id"], raw.ocr_text)
                calls = int(getattr(tok, "calls", 0))
            log_event("tokenized", values=len(mapping))
            out: AuditState = {"suspicious_phrases": phrases, "tool_calls": calls}
            try:
                outcome = await extract_invoice(self.deps.llm, text, self.settings)
            except LLMError as exc:
                out["invoice"] = None
                out["escalations"] = [f"extraction: {exc}"]
                return out
            last = outcome.errors[-1] if outcome.errors else []
            out["invoice"] = outcome.value
            out["extract_attempts"] = outcome.attempts
            out["extraction_errors"] = last
            if outcome.value is None:
                detail = "; ".join(last)[:800]
                out["escalations"] = [
                    f"extraction failed after {outcome.attempts} attempts: {detail}"
                ]
            return out

    async def gather(self, state: AuditState) -> AuditState:
        invoice = _required(state.get("invoice"), "invoice")
        with timed("gather"):
            client = self.deps.sql_guard(False)
            try:
                async with client:
                    evidence = await fetch_evidence(client, invoice)
            except Exception as exc:  # any lookup failure goes to a human, never to the rules
                reason = f"evidence lookup failed: {_describe(exc)}"
                log_event("evidence_error", level=logging.ERROR, error=reason)
                return {"evidence": None, "tool_calls": client.calls, "escalations": [reason]}
            question = f"Receipts for invoice {invoice.invoice_number} from {invoice.vendor_name}"
            rag = await self.deps.rag.query(question)
            if rag is not None:
                evidence = evidence.model_copy(update={"rag": rag})
            return {"evidence": evidence, "tool_calls": client.calls}

    def reconcile(self, state: AuditState) -> AuditState:
        with timed("reconcile"):
            invoice, ev = state.get("invoice"), state.get("evidence")
            if invoice is None or ev is None:
                return {"discrepancies": [], "verdict": Verdict.REVIEW}
            found = reconcile(
                invoice,
                vendors=ev.vendors,
                po=ev.po,
                po_lines=ev.po_lines,
                receipts=ev.receipts,
                ledger=ev.ledger,
                settings=self.settings,
            )
            verdict = verdict_for(invoice.total_cents, found, self.settings.high_value_cents)
            log_event("verdict", verdict=verdict.value, types=[d.type.value for d in found])
            return {"discrepancies": found, "verdict": verdict}

    async def report(self, state: AuditState) -> AuditState:
        with timed("report"):
            run_id, raw = state["run_id"], state["raw"]
            invoice, ev = state.get("invoice"), state.get("evidence")
            if invoice is None or ev is None or state.get("escalations"):
                reasons = state.get("escalations", [])
                return {"report": escalation_report(run_id, raw.source_id, invoice, reasons)}
            verdict, found = state["verdict"], state.get("discrepancies", [])
            try:
                report, outcome = await draft_report(
                    self.deps.llm,
                    run_id=run_id,
                    invoice=invoice,
                    evidence=ev,
                    discrepancies=found,
                    verdict=verdict,
                    settings=self.settings,
                )
            except LLMError as exc:
                text, cited = deterministic_narrative(
                    verdict, invoice, found, self.settings.high_value_cents
                )
                fallback = AuditReport(
                    run_id=run_id,
                    invoice_number=invoice.invoice_number,
                    verdict=verdict,
                    discrepancies=found,
                    narrative=text,
                    cited_ids=cited,
                    grounded=False,
                )
                return {"report": fallback, "escalations": [f"report: {exc}"]}
            return {"report": report, "report_attempts": outcome.attempts if outcome else 0}

    def route_after_extract(self, state: AuditState) -> Literal["gather", "reconcile"]:
        return "gather" if state.get("invoice") is not None else "reconcile"

    def route_after_report(self, state: AuditState) -> Literal["auto_approve", "human_review"]:
        return "human_review" if review_reasons(state) else "auto_approve"

    def auto_approve(self, state: AuditState) -> AuditState:
        log_event("auto_approved", verdict=state["verdict"].value)
        return {}

    def human_review(self, state: AuditState) -> AuditState:
        # Runs twice: once up to interrupt(), and again from the top when resumed.
        request = ReviewRequest(
            run_id=state["run_id"],
            source_id=state["raw"].source_id,
            verdict=state["verdict"],
            reasons=review_reasons(state),
            suspicious_phrases=state.get("suspicious_phrases", []),
            report=_required(state.get("report"), "report"),
        )
        log_event("review_requested", verdict=request.verdict.value, reasons=request.reasons)
        decision = HumanDecision.model_validate(interrupt(request))
        log_event("review_decided", action=decision.action, reviewer=decision.reviewer)
        return {"decision": decision}

    async def record(self, state: AuditState) -> AuditState:
        with timed("record"):
            report = _required(state.get("report"), "report")
            decision = state.get("decision")
            if decision is None:
                if reasons := review_reasons(state):
                    raise RuntimeError(f"refusing to auto-approve: {'; '.join(reasons)}")
                action, reviewer, comment = "auto_approve", AUTO_REVIEWER, ""
            else:
                action, reviewer, comment = decision.action, decision.reviewer, decision.comment
            ev = state.get("evidence")
            client = self.deps.sql_guard(True)
            async with client:
                record, created = await client.record_decision(
                    run_id=state["run_id"],
                    invoice_number=report.invoice_number,
                    vendor_id=ev.vendor.vendor_id if ev and ev.vendor else None,
                    verdict=state["verdict"],
                    action=action,
                    reviewer=reviewer,
                    report_json=report.model_dump_json(),
                    comment=comment,
                )
            log_event(
                "audit_complete",
                verdict=state["verdict"].value,
                action=action,
                new_record=created,
                grounded=report.grounded,
                tool_calls=state.get("tool_calls", 0) + client.calls,
                extract_attempts=state.get("extract_attempts"),
                report_attempts=state.get("report_attempts"),
                model=self.settings.model,
                backend=self.settings.llm_backend,
            )
            return {"record": record, "tool_calls": client.calls}


def build_graph(deps: Deps) -> StateGraph[AuditState, None, AuditState, AuditState]:
    n = AuditNodes(deps)
    g = StateGraph(AuditState)
    g.add_node("extract", n.extract)
    g.add_node("gather", n.gather)
    g.add_node("reconcile", n.reconcile)
    g.add_node("report", n.report)
    g.add_node("auto_approve", n.auto_approve)
    g.add_node("human_review", n.human_review)
    g.add_node("record", n.record)
    g.add_edge(START, "extract")
    g.add_conditional_edges("extract", n.route_after_extract)
    g.add_edge("gather", "reconcile")
    g.add_edge("reconcile", "report")
    g.add_conditional_edges("report", n.route_after_report)
    g.add_edge("auto_approve", "record")
    g.add_edge("human_review", "record")
    g.add_edge("record", END)
    return g


@asynccontextmanager
async def open_app(deps: Deps) -> AsyncIterator[AuditApp]:
    """Compile the graph over a fresh connection to the checkpoint DB."""
    path = deps.settings.checkpoint_path
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(path) as conn:
        saver = AsyncSqliteSaver(conn, serde=make_serde())
        yield build_graph(deps).compile(checkpointer=saver)


def _config(run_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": run_id}}


async def _status(app: AuditApp, run_id: str) -> RunStatus:
    snap = await app.aget_state(_config(run_id))
    values = snap.values  # RunStatus re-validates every field
    if not values:
        raise RunNotFoundError(f"no audit run {run_id!r}")
    review = None
    state: Literal["awaiting_review", "completed", "incomplete"]
    if snap.interrupts:
        state = "awaiting_review"
        review = ReviewRequest.model_validate(snap.interrupts[0].value)
    elif not snap.next:
        state = "completed"
    else:
        state = "incomplete"
    return RunStatus(
        run_id=run_id,
        state=state,
        verdict=values.get("verdict"),
        report=values.get("report"),
        review=review,
        record=values.get("record"),
    )


async def start_audit(raw: RawInvoice, *, deps: Deps, run_id: str | None = None) -> RunStatus:
    """Run a new audit up to completion or the review pause.

    Idempotent per run id: a run that stopped mid-way continues; a run awaiting review or
    completed is returned as it is. Reusing a run id for a different invoice is a conflict."""
    rid = run_id or uuid.uuid4().hex
    if not _ID_RE.fullmatch(rid):
        raise ValueError(f"run_id must match {ID_PATTERN}")
    with bind_run(rid):
        async with open_app(deps) as app:
            snap = await app.aget_state(_config(rid))
            if not snap.values:
                log_event(
                    "audit_start",
                    source_id=raw.source_id,
                    model=deps.settings.model,
                    backend=deps.settings.llm_backend,
                )
                await app.ainvoke({"run_id": rid, "raw": raw}, _config(rid))
            elif snap.values["raw"] != raw:
                existing = snap.values["raw"].source_id
                raise RunStateError(
                    f"run {rid!r} already exists for a different invoice ({existing})"
                )
            elif snap.next and not snap.interrupts:
                log_event("audit_continue", next=list(snap.next))
                await app.ainvoke(None, _config(rid))
            return await _status(app, rid)


async def resume_audit(
    run_id: str, decision: HumanDecision | Mapping[str, object], *, deps: Deps
) -> RunStatus:
    """Apply a reviewer's decision to a run paused for review. Validates before touching it."""
    d = HumanDecision.model_validate(decision)
    with bind_run(run_id):
        async with open_app(deps) as app:
            current = await _status(app, run_id)
            if current.state != "awaiting_review":
                raise RunStateError(f"run {run_id!r} is {current.state}, not awaiting review")
            log_event("audit_resume", action=d.action, reviewer=d.reviewer)
            await app.ainvoke(Command(resume=d.model_dump()), _config(run_id))
            return await _status(app, run_id)


async def audit_status(run_id: str, *, deps: Deps) -> RunStatus:
    with bind_run(run_id):
        async with open_app(deps) as app:
            return await _status(app, run_id)
