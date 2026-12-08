"""sql_guard: stdio MCP server exposing named, parameterised queries over the ledger DB.

    python -m audit_agent.mcp_servers.sql_guard --db data/ledger.db [--allow-write]

- No tool accepts SQL. Every query below is fixed; arguments are bound parameters checked
  by pydantic (ID pattern, lengths, enums).
- Reads open the file read-only (``mode=ro``) with ``PRAGMA query_only=ON``.
- ``record_decision`` is the only write. It is registered only with ``--allow-write``, so a
  lookup session cannot even list it. It is idempotent per ``run_id``.
"""

import argparse
import json
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from audit_agent.config import get_settings
from audit_agent.logs import configure_logging, log_event

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
Id = Annotated[str, Field(pattern=ID_PATTERN)]
READ_TOOLS = frozenset({"list_vendors", "get_purchase_order", "get_ledger_entries", "get_decision"})
WRITE_TOOLS = frozenset({"record_decision"})
_DECISION_FIELDS = (
    "invoice_number",
    "vendor_id",
    "verdict",
    "action",
    "reviewer",
    "comment",
    "report_json",
)


@contextmanager
def read_connection(db: Path) -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA query_only = ON")
        yield con
    finally:
        con.close()


@contextmanager
def _write_connection(db: Path) -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(db, isolation_level=None)
    try:
        con.row_factory = sqlite3.Row
        con.execute("BEGIN IMMEDIATE")
        try:
            yield con
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")
    finally:
        con.close()


def _rows(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(r) for r in cursor.fetchall()]


def build_server(db: Path, *, allow_write: bool = False) -> MCPServer:
    server = MCPServer(
        "sql-guard",
        instructions=(
            "Read-only lookups over the purchase-order / ledger database. Amounts are integer "
            "cents; dates are ISO strings."
            + (" record_decision writes the final audit decision." if allow_write else "")
        ),
    )

    @server.tool()
    def list_vendors() -> dict[str, Any]:
        """The vendor master, ordered by vendor_id."""
        with read_connection(db) as con:
            return {"vendors": _rows(con.execute("SELECT * FROM vendors ORDER BY vendor_id"))}

    @server.tool()
    def get_purchase_order(po_number: Id) -> dict[str, Any]:
        """One purchase order with its lines and goods receipts; found=false if absent."""
        with read_connection(db) as con:
            po = con.execute(
                "SELECT * FROM purchase_orders WHERE po_number = ?", (po_number,)
            ).fetchone()
            if po is None:
                return {"found": False, "po_number": po_number}
            lines = con.execute(
                "SELECT * FROM po_lines WHERE po_number = ? ORDER BY line_no", (po_number,)
            )
            receipts = con.execute(
                "SELECT * FROM receipts WHERE po_number = ? ORDER BY receipt_id", (po_number,)
            )
            return {
                "found": True,
                "po": dict(po),
                "lines": _rows(lines),
                "receipts": _rows(receipts),
            }

    @server.tool()
    def get_ledger_entries(
        vendor_id: Id | None = None, po_number: Id | None = None
    ) -> dict[str, Any]:
        """Posted invoices for a vendor and/or a PO (the union, each entry once)."""
        if vendor_id is None and po_number is None:
            raise ToolError("give vendor_id and/or po_number")
        with read_connection(db) as con:
            cur = con.execute(
                "SELECT * FROM ledger_entries WHERE vendor_id = ? OR po_number = ? "
                "ORDER BY entry_id",
                (vendor_id, po_number),
            )
            return {"entries": _rows(cur)}

    @server.tool()
    def get_decision(run_id: Id) -> dict[str, Any]:
        """The recorded decision for a run, if any."""
        with read_connection(db) as con:
            row = con.execute(
                "SELECT * FROM audit_decisions WHERE run_id = ?", (run_id,)
            ).fetchone()
        return {"found": row is not None, "decision": dict(row) if row else None}

    if allow_write:

        @server.tool()
        def record_decision(
            run_id: Id,
            invoice_number: Annotated[str, Field(min_length=1, max_length=64)],
            vendor_id: Id | None,
            verdict: Literal["PASS", "REVIEW", "BLOCK", "OUT_OF_SCOPE"],
            action: Literal["approve", "reject", "auto_approve"],
            reviewer: Annotated[str, Field(min_length=1, max_length=128)],
            report_json: Annotated[str, Field(min_length=2, max_length=1_000_000)],
            comment: Annotated[str, Field(max_length=2_000)] = "",
        ) -> dict[str, Any]:
            """Record the final decision for a run. Replaying the same decision is a no-op;
            a different decision for an already-decided run is an error."""
            try:
                json.loads(report_json)
            except json.JSONDecodeError as exc:
                raise ToolError(f"report_json is not valid JSON: {exc}") from exc
            new = {
                "invoice_number": invoice_number,
                "vendor_id": vendor_id,
                "verdict": verdict,
                "action": action,
                "reviewer": reviewer,
                "comment": comment,
                "report_json": report_json,
            }
            with _write_connection(db) as con:
                row = con.execute(
                    "SELECT * FROM audit_decisions WHERE run_id = ?", (run_id,)
                ).fetchone()
                if row is not None:
                    if any(row[k] != new[k] for k in _DECISION_FIELDS):
                        raise ToolError(f"a different decision is already recorded for {run_id}")
                    return {"created": False, "decision": dict(row)}
                con.execute(
                    "INSERT INTO audit_decisions (run_id, invoice_number, vendor_id, verdict, "
                    "action, reviewer, comment, decided_at, report_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        invoice_number,
                        vendor_id,
                        verdict,
                        action,
                        reviewer,
                        comment,
                        datetime.now(UTC).isoformat(),
                        report_json,
                    ),
                )
                row = con.execute(
                    "SELECT * FROM audit_decisions WHERE run_id = ?", (run_id,)
                ).fetchone()
            log_event("decision_recorded", run_id=run_id, action=action, verdict=verdict)
            return {"created": True, "decision": dict(row)}

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sql_guard", description=__doc__)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--allow-write", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    db: Path = args.db or settings.db_path
    if not db.is_file():
        log_event("sql_guard_error", error=f"database not found: {db}")
        raise SystemExit(2)
    log_event("sql_guard_start", db=str(db), allow_write=args.allow_write)
    build_server(db, allow_write=args.allow_write).run("stdio")  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    main()
