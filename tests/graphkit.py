"""Test support for the graph: real SQLite + real in-process MCP sql_guard, scripted LLM."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from audit_agent.config import Settings
from audit_agent.graph import Deps
from audit_agent.llm import LLM, LLMError, LLMResult, Message
from audit_agent.mcp_servers.sql_guard import build_server
from audit_agent.seed import _date, _money
from audit_agent.state import Invoice, RawInvoice
from audit_agent.tools import LocalTokenizer, RagClient, SqlGuardClient, Tokenizer

BAD_DRAFT = {"narrative": "Unverifiable text citing PO-99999.", "cited_ids": ["PO-99999"]}


def manifest(seeded_dir: Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads((seeded_dir / "manifest.json").read_text())
    return data


def raw_for(seeded_dir: Path, entry: dict[str, Any]) -> RawInvoice:
    text = (seeded_dir / entry["file"]).read_text()
    return RawInvoice(source_id=entry["source_id"], ocr_text=text)


def first(seeded_dir: Path, category: str) -> dict[str, Any]:
    return next(m for m in manifest(seeded_dir) if m["category"] == category)


def truth_extraction(inv: Invoice, text: str) -> dict[str, Any]:
    """What a perfect model copies out of ``text``: seeded values in the text's own style."""
    style = next(s for s in (0, 2, 1) if _money(inv.total_cents, s) in text)
    when = next(_date(inv.invoice_date, s) for s in range(3) if _date(inv.invoice_date, s) in text)

    def m(cents: int) -> str:
        return _money(cents, style)

    return {
        "invoice_number": inv.invoice_number,
        "vendor_name": inv.vendor_name,
        "vendor_tax_id": inv.vendor_tax_id,
        "po_number": inv.po_number,
        "invoice_date": when,
        "lines": [
            {
                "sku": ln.sku,
                "description": ln.description,
                "quantity": ln.quantity,
                "unit_price": m(ln.unit_price_cents),
                "line_total": m(ln.line_total_cents),
            }
            for ln in inv.lines
        ],
        "subtotal": m(inv.subtotal_cents),
        "tax": m(inv.tax_cents),
        "total": m(inv.total_cents),
    }


def truth_for(seeded_dir: Path, entry: dict[str, Any]) -> dict[str, Any]:
    inv = Invoice.model_validate(entry["invoice"])
    return truth_extraction(inv, raw_for(seeded_dir, entry).ocr_text)


class FailingLLM:
    """Delegates to ``inner`` for ``ok_calls`` calls, then raises LLMError (a transport failure)."""

    def __init__(self, inner: LLM | None = None, ok_calls: int = 0) -> None:
        self.inner = inner
        self.ok_calls = ok_calls

    async def chat_json(self, messages: Sequence[Message], schema: dict[str, Any]) -> LLMResult:
        if self.inner is not None and self.ok_calls > 0:
            self.ok_calls -= 1
            return await self.inner.chat_json(messages, schema)
        raise LLMError("ollama: ConnectError: connection refused")


class SqlGuardFactory:
    """Fresh in-process sql_guard sessions; counts them and can be told to fail."""

    def __init__(self, db: Path) -> None:
        self.db = db
        self.opened: list[bool] = []
        self.fail_reads = False
        self.fail_writes = False

    def __call__(self, write: bool) -> SqlGuardClient:
        self.opened.append(write)
        broken = (write and self.fail_writes) or (not write and self.fail_reads)
        db = self.db.with_name("missing.db") if broken else self.db
        if broken:
            # A real subprocess that exits at start-up (missing DB), like a crashed server.
            return SqlGuardClient.stdio(db, allow_write=write)
        return SqlGuardClient(build_server(db, allow_write=write))


def make_deps(
    db: Path,
    checkpoints: Path,
    llm: LLM,
    *,
    settings: Settings | None = None,
    rag: RagClient | None = None,
    tokenizer: Callable[[], Tokenizer] = LocalTokenizer,
) -> tuple[Deps, SqlGuardFactory]:
    s = (settings or Settings()).model_copy(update={"db_path": db, "checkpoint_path": checkpoints})
    factory = SqlGuardFactory(db)
    deps = Deps(
        settings=s, llm=llm, sql_guard=factory, tokenizer=tokenizer, rag=rag or RagClient(None)
    )
    return deps, factory
