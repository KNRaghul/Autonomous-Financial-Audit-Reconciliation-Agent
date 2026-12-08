import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.server.mcpserver import MCPServer
from mcp_suite.servers.privacy_handoff.server import build_server as build_handoff
from mcp_suite.servers.privacy_handoff.store import HandoffStore

from audit_agent.config import Settings
from audit_agent.mcp_servers.sql_guard import build_server
from audit_agent.rules import reconcile, verdict_for
from audit_agent.state import Invoice, Verdict
from audit_agent.tools import (
    HandoffTokenizer,
    LocalTokenizer,
    RagClient,
    SqlGuardClient,
    ToolCallError,
    fetch_evidence,
    find_sensitive,
    make_tokenizer,
)
from tests.factories import invoice

OCR = (
    "ACME INDUSTRIAL SUPPLY LTD  Tax ID: 77-4410233\n"
    "Invoice No: INV-2026-00417  Total $51,026.00  Big amount 1250000000.00\n"
    "Remit to: ACCT-4410233017 | ap@acmeindustrial.example\n"
    "Questions: ap@acmeindustrial.example, IBAN DE89370400440532013000\n"
)


def _manifest(seeded_dir: Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads((seeded_dir / "manifest.json").read_text())
    return data


# --- sql_guard client ------------------------------------------------------------------------


async def test_fetch_evidence_reproduces_manifest(seeded_dir: Path) -> None:
    """Over real MCP: for every planted invoice, evidence -> reconcile == ground truth."""
    settings = Settings()
    async with SqlGuardClient(build_server(seeded_dir / "ledger.db")) as client:
        for m in _manifest(seeded_dir):
            inv = Invoice.model_validate(m["invoice"])
            before = client.calls
            ev = await fetch_evidence(client, inv)
            assert client.calls - before <= 3
            found = reconcile(
                inv,
                vendors=ev.vendors,
                po=ev.po,
                po_lines=ev.po_lines,
                receipts=ev.receipts,
                ledger=ev.ledger,
                settings=settings,
            )
            assert sorted({d.type.value for d in found}) == m["expected_types"], m["source_id"]
            verdict = verdict_for(inv.total_cents, found, settings.high_value_cents)
            assert verdict.value == m["expected_verdict"], m["source_id"]


async def test_fetch_evidence_call_counts(seeded_dir: Path) -> None:
    db = seeded_dir / "ledger.db"
    async with SqlGuardClient(build_server(db)) as client:
        ev = await fetch_evidence(client, invoice(vendor_name="Ghost", tax_id=None, po_number=None))
        assert (client.calls, ev.vendor, ev.po, ev.ledger) == (1, None, None, [])
        ev = await fetch_evidence(
            client, invoice(vendor_name="Ghost", tax_id=None, po_number="PO 10233")
        )
        assert client.calls == 2  # malformed PO id: no lookup, rules will flag MISSING_PO
        assert ev.po is None
        acme = invoice(vendor_name="Acme Industrial Supply Ltd", tax_id=None, po_number="PO-10233")
        ev = await fetch_evidence(client, acme)
        assert client.calls == 5
        assert ev.vendor is not None
        assert ev.vendor.vendor_id == "V0041"
        assert ev.po is not None
        assert [ln.sku for ln in ev.po_lines] == ["HX-200", "SK-9"]


async def test_client_decisions_and_errors(ledger_db: Path) -> None:
    async with SqlGuardClient(build_server(ledger_db)) as ro:
        with pytest.raises(ToolCallError, match=r"sql_guard\.record_decision: .*Unknown tool"):
            await ro.record_decision(
                run_id="r1",
                invoice_number="I",
                vendor_id=None,
                verdict=Verdict.PASS,
                action="approve",
                reviewer="a",
                report_json="{}",
            )
        assert await ro.get_decision("r1") is None
    async with SqlGuardClient(build_server(ledger_db, allow_write=True)) as rw:
        kwargs: dict[str, Any] = {
            "run_id": "r1",
            "invoice_number": "INV-1",
            "vendor_id": None,
            "verdict": Verdict.BLOCK,
            "action": "reject",
            "reviewer": "bob",
            "report_json": "{}",
            "comment": "duplicate",
        }
        rec, created = await rw.record_decision(**kwargs)
        _, again = await rw.record_decision(**kwargs)
        assert (created, again) == (True, False)
        assert rec.verdict is Verdict.BLOCK
        assert await rw.get_decision("r1") == rec
        assert rw.calls == 3
        assert await rw.list_tool_names() >= {"record_decision"}


async def test_not_connected() -> None:
    client = SqlGuardClient.stdio(Path("unused.db"))
    with pytest.raises(ToolCallError, match="not connected"):
        await client.list_vendors()
    with pytest.raises(ToolCallError, match="not connected"):
        await client.list_tool_names()


def test_stdio_params() -> None:
    params = SqlGuardClient.stdio(Path("x.db"), allow_write=True)._target
    assert getattr(params, "args", None) == [
        "-m",
        "audit_agent.mcp_servers.sql_guard",
        "--db",
        "x.db",
        "--allow-write",
    ]


async def test_no_structured_result() -> None:
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("t")

    @server.tool(structured_output=False)
    def plain() -> str:
        return "text only"

    async with SqlGuardClient(server) as client:
        with pytest.raises(ToolCallError, match="no structured result"):
            await client._call("plain", {})


# --- tokenisation ----------------------------------------------------------------------------


def test_find_sensitive_kinds_and_exclusions() -> None:
    assert find_sensitive(OCR) == [
        ("BANK", "ACCT-4410233017"),
        ("EMAIL", "ap@acmeindustrial.example"),
        ("BANK", "DE89370400440532013000"),
    ]
    assert find_sensitive("Tax ID 77-4410233, INV-2026-00417, $1,250.00, 1250000000.00") == []


async def test_local_tokenizer() -> None:
    async with LocalTokenizer() as tok:
        text, used = await tok.tokenize("run-1", OCR)
        assert used == {
            "[BANK_1]": "ACCT-4410233017",
            "[EMAIL_1]": "ap@acmeindustrial.example",
            "[BANK_2]": "DE89370400440532013000",
        }
        assert "ACCT-4410233017" not in text
        assert "@" not in text
        assert text.count("[EMAIL_1]") == 2
        assert "77-4410233" in text
        assert "INV-2026-00417" in text
        assert "1250000000.00" in text
        again, _ = await tok.tokenize("run-2", "pay ACCT-4410233017 or ACCT-999999")
        assert again == "pay [BANK_1] or [BANK_3]"
        assert await tok.resolve("[BANK_3]") == "ACCT-999999"
        assert await tok.resolve("[BANK_99]") is None
        assert await tok.tokenize("r", "nothing here") == ("nothing here", {})


async def test_handoff_tokenizer_in_process(tmp_path: Path) -> None:
    store = HandoffStore(tmp_path / "handoff.db")
    server = build_handoff(store, "local")
    try:
        await _exercise_handoff(server)
    finally:
        store.db.close()


async def _exercise_handoff(server: MCPServer) -> None:
    async with HandoffTokenizer(server) as tok:
        text, used = await tok.tokenize("run-1", OCR)
        assert set(used.values()) == {
            "ACCT-4410233017",
            "ap@acmeindustrial.example",
            "DE89370400440532013000",
        }
        assert all(tok_ in text for tok_ in used)
        assert "ACCT-4410233017" not in text
        assert "77-4410233" in text
        for token, value in used.items():
            assert await tok.resolve(token) == value
        assert await tok.resolve("[BANK_99]") is None
        calls = tok.calls
        assert await tok.tokenize("run-1", "no secrets") == ("no secrets", {})
        assert tok.calls == calls
        await tok.tokenize("run-1", "ACCT-123456")
        assert tok.calls == calls + 1  # task already created for run-1


def test_make_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(make_tokenizer(Settings(privacy_backend="local")), LocalTokenizer)
    assert isinstance(make_tokenizer(Settings()), HandoffTokenizer)
    assert isinstance(make_tokenizer(Settings(privacy_backend="handoff")), HandoffTokenizer)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert isinstance(make_tokenizer(Settings()), LocalTokenizer)
    with pytest.raises(RuntimeError, match="needs the 'privacy' extra"):
        make_tokenizer(Settings(privacy_backend="handoff"))


# --- Rag -------------------------------------------------------------------------------------


async def test_rag_disabled() -> None:
    assert await RagClient(None).query("anything") is None


async def test_rag_parses_contract() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/query"
        assert json.loads(request.content) == {"question": "q"}
        return httpx.Response(
            200,
            json={
                "request_id": "x",
                "status": "not_found",
                "answer": "",
                "citations": [],
                "found": False,
                "sources": [],
                "attempts": 1,
                "timings_ms": {},
            },
        )

    rag = RagClient("http://rag.test/", transport=httpx.MockTransport(handler))
    ctx = await rag.query("q")
    assert ctx is not None
    assert (ctx.status, ctx.found, ctx.citations) == ("not_found", False, [])


@pytest.mark.parametrize(
    "response",
    [httpx.Response(503, json={"detail": "x"}), httpx.Response(200, text="not json")],
)
async def test_rag_failures_are_advisory(
    response: httpx.Response, capsys: pytest.CaptureFixture[str]
) -> None:
    from audit_agent.logs import configure_logging

    configure_logging()
    rag = RagClient("http://rag.test", transport=httpx.MockTransport(lambda _: response))
    assert await rag.query("q") is None
    assert '"event": "rag_unavailable"' in capsys.readouterr().err


async def test_rag_connection_refused() -> None:
    assert await RagClient("http://127.0.0.1:9", timeout_s=2).query("q") is None
