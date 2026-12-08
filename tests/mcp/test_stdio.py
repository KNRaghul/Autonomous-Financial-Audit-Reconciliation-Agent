"""Real stdio subprocesses: the exact transport the agent uses in production."""

import json
import subprocess
import sys
from pathlib import Path

from audit_agent.mcp_servers.sql_guard import READ_TOOLS, WRITE_TOOLS
from audit_agent.state import Invoice, Verdict
from audit_agent.tools import HandoffTokenizer, SqlGuardClient, fetch_evidence


async def test_sql_guard_stdio_read_only(seeded_dir: Path) -> None:
    manifest = json.loads((seeded_dir / "manifest.json").read_text())
    acme = next(m for m in manifest if m["category"] == "acme_probe")
    async with SqlGuardClient.stdio(seeded_dir / "ledger.db") as client:
        assert await client.list_tool_names() == READ_TOOLS
        ev = await fetch_evidence(client, Invoice.model_validate(acme["invoice"]))
    assert ev.vendor is not None
    assert ev.vendor.vendor_id == "V0041"
    assert ev.po is not None
    assert ev.po.total_cents == 5_102_600
    assert client.calls == 3


async def test_sql_guard_stdio_write(ledger_db: Path) -> None:
    async with SqlGuardClient.stdio(ledger_db, allow_write=True) as client:
        assert await client.list_tool_names() == READ_TOOLS | WRITE_TOOLS
        rec, created = await client.record_decision(
            run_id="stdio-1",
            invoice_number="INV-2026-00417",
            vendor_id="V0041",
            verdict=Verdict.PASS,
            action="auto_approve",
            reviewer="system:auto",
            report_json='{"ok": true}',
        )
    assert created
    assert rec.action == "auto_approve"
    async with SqlGuardClient.stdio(ledger_db) as client:
        assert await client.get_decision("stdio-1") == rec


async def test_handoff_stdio_roundtrip(seeded_dir: Path, tmp_path: Path) -> None:
    manifest = json.loads((seeded_dir / "manifest.json").read_text())
    entry = next(m for m in manifest if m["category"] == "clean")
    ocr = (seeded_dir / entry["file"]).read_text()
    async with HandoffTokenizer.stdio(tmp_path / "handoff.db") as tok:
        text, used = await tok.tokenize("run-stdio", ocr)
        assert {t.split("_")[0] for t in used} == {"[BANK", "[EMAIL"}
        for token, value in used.items():
            assert value not in text
            assert token in text
            assert await tok.resolve(token) == value
    assert entry["invoice"]["invoice_number"] in text


def test_sql_guard_missing_db_logs_json_to_stderr_only(tmp_path: Path) -> None:
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "audit_agent.mcp_servers.sql_guard", "--db", str(tmp_path / "x.db")],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 2
    assert proc.stdout == ""
    record = json.loads(proc.stderr.strip().splitlines()[-1])
    assert record["event"] == "sql_guard_error"
