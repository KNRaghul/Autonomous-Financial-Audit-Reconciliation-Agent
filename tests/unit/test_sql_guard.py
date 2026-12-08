"""sql_guard over the real MCP protocol, in-process (in-memory transport) for coverage."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer

from audit_agent.mcp_servers.sql_guard import READ_TOOLS, WRITE_TOOLS, build_server, main
from audit_agent.mcp_servers.sql_guard import read_connection as ro

DECISION: dict[str, Any] = {
    "run_id": "run-1",
    "invoice_number": "INV-2026-00417",
    "vendor_id": "V0041",
    "verdict": "PASS",
    "action": "approve",
    "reviewer": "alice",
    "report_json": '{"ok": true}',
}


async def _call(client: Client, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    result = await client.call_tool(tool, args)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return dict(result.structured_content)


async def _error(client: Client, tool: str, args: dict[str, Any]) -> str:
    result = await client.call_tool(tool, args)
    assert result.is_error
    return " ".join(getattr(b, "text", "") for b in result.content)


async def test_tool_surface_read_only_vs_write(ledger_db: Path) -> None:
    async with Client(build_server(ledger_db)) as c:
        assert {t.name for t in (await c.list_tools()).tools} == READ_TOOLS
        assert "Unknown tool" in await _error(c, "record_decision", DECISION)
    async with Client(build_server(ledger_db, allow_write=True)) as c:
        assert {t.name for t in (await c.list_tools()).tools} == READ_TOOLS | WRITE_TOOLS


async def test_no_tool_takes_sql(ledger_db: Path) -> None:
    async with Client(build_server(ledger_db, allow_write=True)) as c:
        for tool in (await c.list_tools()).tools:
            props = set(tool.input_schema.get("properties", {}))
            assert not props & {"sql", "query", "statement"}, tool.name


async def test_list_vendors(ledger_db: Path) -> None:
    async with Client(build_server(ledger_db)) as c:
        vendors = (await _call(c, "list_vendors", {}))["vendors"]
    assert len(vendors) == 41
    assert [v["vendor_id"] for v in vendors] == sorted(v["vendor_id"] for v in vendors)
    assert vendors[-1]["name"] == "Acme Industrial Supply Ltd"


async def test_get_purchase_order(ledger_db: Path) -> None:
    async with Client(build_server(ledger_db)) as c:
        out = await _call(c, "get_purchase_order", {"po_number": "PO-10233"})
        missing = await _call(c, "get_purchase_order", {"po_number": "PO-00000"})
    assert out["found"] is True
    assert out["po"]["total_cents"] == 5_102_600
    assert isinstance(out["po"]["total_cents"], int)
    assert [ln["sku"] for ln in out["lines"]] == ["HX-200", "SK-9"]
    assert sum(r["quantity_received"] for r in out["receipts"]) == 52
    assert missing == {"found": False, "po_number": "PO-00000"}


@pytest.mark.parametrize(
    "bad", ["PO 1; DROP TABLE vendors", "' OR 1=1 --", "", "-PO", "x" * 65, "PO-1\n"]
)
async def test_rejects_invalid_ids(ledger_db: Path, bad: str) -> None:
    async with Client(build_server(ledger_db)) as c:
        assert "validation error" in await _error(c, "get_purchase_order", {"po_number": bad})
        assert "validation error" in await _error(c, "get_ledger_entries", {"vendor_id": bad})


async def test_get_ledger_entries_union(ledger_db: Path) -> None:
    async with Client(build_server(ledger_db)) as c:
        by_vendor = (await _call(c, "get_ledger_entries", {"vendor_id": "V0001"}))["entries"]
        po = by_vendor[0]["po_number"]
        by_po = (await _call(c, "get_ledger_entries", {"po_number": po}))["entries"]
        both = (await _call(c, "get_ledger_entries", {"vendor_id": "V0001", "po_number": po}))[
            "entries"
        ]
        assert "give vendor_id and/or po_number" in await _error(c, "get_ledger_entries", {})
    assert by_vendor
    assert all(e["vendor_id"] == "V0001" for e in by_vendor)
    assert all(e["po_number"] == po for e in by_po)
    ids = [e["entry_id"] for e in both]
    assert ids == sorted({e["entry_id"] for e in by_vendor + by_po})


async def test_record_decision_idempotent_and_conflict(ledger_db: Path) -> None:
    async with Client(build_server(ledger_db, allow_write=True)) as c:
        assert await _call(c, "get_decision", {"run_id": "run-1"}) == {
            "found": False,
            "decision": None,
        }
        first = await _call(c, "record_decision", DECISION)
        again = await _call(c, "record_decision", DECISION)
        conflict = await _error(c, "record_decision", {**DECISION, "action": "reject"})
        got = await _call(c, "get_decision", {"run_id": "run-1"})
    assert first["created"] is True
    assert again["created"] is False
    assert again["decision"] == first["decision"]
    assert "different decision is already recorded for run-1" in conflict
    assert got["decision"]["reviewer"] == "alice"
    assert got["decision"]["comment"] == ""
    with closing(sqlite3.connect(ledger_db)) as con:
        assert con.execute("SELECT COUNT(*) FROM audit_decisions").fetchone() == (1,)


@pytest.mark.parametrize(
    ("override", "needle"),
    [
        ({"action": "APPROVED"}, "validation error"),
        ({"verdict": "APPROVED"}, "validation error"),
        ({"reviewer": ""}, "validation error"),
        ({"report_json": "not json"}, "report_json is not valid JSON"),
    ],
)
async def test_record_decision_validation(
    ledger_db: Path, override: dict[str, str], needle: str
) -> None:
    async with Client(build_server(ledger_db, allow_write=True)) as c:
        assert needle in await _error(c, "record_decision", {**DECISION, **override})
    with closing(sqlite3.connect(ledger_db)) as con:
        assert con.execute("SELECT COUNT(*) FROM audit_decisions").fetchone() == (0,)


def test_read_connection_is_read_only(ledger_db: Path) -> None:
    with ro(ledger_db) as con, pytest.raises(sqlite3.OperationalError, match="readonly"):
        con.execute("DELETE FROM vendors")


def test_write_rolls_back_on_error(ledger_db: Path) -> None:
    from audit_agent.mcp_servers.sql_guard import _write_connection

    def delete_then_fail() -> None:
        with _write_connection(ledger_db) as con:
            con.execute("DELETE FROM vendors")
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        delete_then_fail()
    with ro(ledger_db) as con:
        assert con.execute("SELECT COUNT(*) FROM vendors").fetchone()[0] == 41


def test_main_refuses_missing_db(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--db", str(tmp_path / "nope.db")])
    assert exc.value.code == 2
    record = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert record["event"] == "sql_guard_error"
    assert "database not found" in record["error"]


def test_main_starts_server(
    ledger_db: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    served: list[str] = []
    monkeypatch.setattr(MCPServer, "run", lambda self, transport: served.append(transport))
    main(["--db", str(ledger_db), "--allow-write"])
    assert served == ["stdio"]
    record = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert record["event"] == "sql_guard_start"
    assert record["allow_write"] is True
