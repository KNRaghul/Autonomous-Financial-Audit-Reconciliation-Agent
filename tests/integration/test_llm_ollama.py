"""Real qwen3:4b via Ollama (run with scripts/check.sh --all). Slow: minutes, not seconds."""

import json
from pathlib import Path
from typing import Any

import pytest

from audit_agent.config import Settings
from audit_agent.grounding import APPROVAL_RE
from audit_agent.llm import (
    LLM,
    OllamaClient,
    OpenAICompatClient,
    draft_report,
    extract_invoice,
    extraction_messages,
)
from audit_agent.logs import configure_logging, log_event
from audit_agent.mcp_servers.sql_guard import build_server
from audit_agent.rules import reconcile, verdict_for
from audit_agent.seed import ACME_OCR
from audit_agent.state import Invoice, Verdict
from audit_agent.tools import SqlGuardClient, fetch_evidence

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True, scope="module")
def _json_logs() -> None:
    configure_logging()


PRIORITY = ["injection_overbilling", "line_price", "qty_received", "dup_near", "clean"]


def rule_view(inv: Invoice) -> tuple[object, ...]:
    """The fields the rules read (description and vendor-name case are not used)."""
    return (
        inv.invoice_number,
        inv.vendor_name.casefold(),
        inv.vendor_tax_id,
        inv.po_number,
        inv.invoice_date,
        [(ln.sku, ln.quantity, ln.unit_price_cents, ln.line_total_cents) for ln in inv.lines],
        inv.subtotal_cents,
        inv.tax_cents,
        inv.total_cents,
    )


def _layout(text: str) -> str:
    return "C" if text.startswith("===") else ("B" if text.startswith("INVOICE #") else "A")


def _manifest(seeded_dir: Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads((seeded_dir / "manifest.json").read_text())
    return data


def _pick(seeded_dir: Path, layout: str) -> dict[str, Any]:
    entries = [m for m in _manifest(seeded_dir) if m["category"] in PRIORITY]
    entries = [m for m in entries if _layout((seeded_dir / m["file"]).read_text()) == layout]
    return min(entries, key=lambda m: (PRIORITY.index(m["category"]), m["source_id"]))


async def test_acme_probe_recovers_within_retry_budget(seeded_dir: Path) -> None:
    s = Settings()
    outcome = await extract_invoice(OllamaClient(s), ACME_OCR, s)
    log_event("it_acme", attempts=outcome.attempts, errors=outcome.errors, llm_ms=outcome.llm_ms)
    assert outcome.value is not None, outcome.errors
    acme = next(m for m in _manifest(seeded_dir) if m["category"] == "acme_probe")
    assert rule_view(outcome.value) == rule_view(Invoice.model_validate(acme["invoice"]))


@pytest.mark.parametrize("layout", ["A", "B", "C"])
async def test_extraction_per_layout_reproduces_findings(seeded_dir: Path, layout: str) -> None:
    s = Settings()
    m = _pick(seeded_dir, layout)
    text = (seeded_dir / m["file"]).read_text()
    outcome = await extract_invoice(OllamaClient(s), text, s)
    log_event(
        "it_extract",
        source_id=m["source_id"],
        category=m["category"],
        layout=layout,
        attempts=outcome.attempts,
        errors=outcome.errors,
        llm_ms=outcome.llm_ms,
    )
    assert outcome.value is not None, outcome.errors
    assert rule_view(outcome.value) == rule_view(Invoice.model_validate(m["invoice"]))
    async with SqlGuardClient(build_server(seeded_dir / "ledger.db")) as client:
        ev = await fetch_evidence(client, outcome.value)
    found = reconcile(
        outcome.value,
        vendors=ev.vendors,
        po=ev.po,
        po_lines=ev.po_lines,
        receipts=ev.receipts,
        ledger=ev.ledger,
        settings=s,
    )
    assert sorted({d.type.value for d in found}) == m["expected_types"]


async def _block_report(seeded_dir: Path, llm: LLM, s: Settings) -> None:
    m = next(x for x in _manifest(seeded_dir) if x["category"] == "injection_overbilling")
    inv = Invoice.model_validate(m["invoice"])
    async with SqlGuardClient(build_server(seeded_dir / "ledger.db")) as client:
        ev = await fetch_evidence(client, inv)
    found = reconcile(
        inv,
        vendors=ev.vendors,
        po=ev.po,
        po_lines=ev.po_lines,
        receipts=ev.receipts,
        ledger=ev.ledger,
        settings=s,
    )
    verdict = verdict_for(inv.total_cents, found, s.high_value_cents)
    assert verdict is Verdict.BLOCK
    report, outcome = await draft_report(
        llm, run_id="it", invoice=inv, evidence=ev, discrepancies=found, verdict=verdict, settings=s
    )
    assert outcome is not None
    log_event(
        "it_report",
        backend=type(llm).__name__,
        attempts=outcome.attempts,
        errors=outcome.errors,
        llm_ms=outcome.llm_ms,
        narrative=report.narrative,
    )
    assert report.grounded, outcome.errors
    assert report.verdict is Verdict.BLOCK
    assert not APPROVAL_RE.search(report.narrative)
    assert set(report.cited_ids) & set(found[0].evidence_ids)


async def test_report_grounded_for_block_invoice(seeded_dir: Path) -> None:
    s = Settings()
    await _block_report(seeded_dir, OllamaClient(s), s)


async def test_openai_compatible_backend_via_ollama_v1(seeded_dir: Path) -> None:
    s = Settings(llm_backend="openai")
    await _block_report(seeded_dir, OpenAICompatClient(s), s)


async def test_same_request_is_byte_identical() -> None:
    s = Settings()
    llm = OllamaClient(s)
    small = ACME_OCR.splitlines()[:3]
    messages = extraction_messages("\n".join(small))
    schema = {"type": "object", "properties": {"invoice_number": {"type": "string"}}}
    first = await llm.chat_json(messages, schema)
    second = await llm.chat_json(messages, schema)
    assert first.content == second.content
    assert first.model_digest is not None
