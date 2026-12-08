"""Tool adapters: sql_guard (MCP), privacy tokenisation (MCP or in-process), Rag (HTTP).

Every MCP call goes through ``McpTool._call``, which counts it and logs a ``tool_call`` event.
"""

import importlib.util
import re
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

import httpx
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

from audit_agent.config import Settings
from audit_agent.logs import log_event
from audit_agent.mcp_servers.sql_guard import ID_PATTERN
from audit_agent.rules import resolve_vendor
from audit_agent.state import (
    DecisionRecord,
    Evidence,
    Invoice,
    LedgerEntry,
    POLine,
    PurchaseOrder,
    RagContext,
    Receipt,
    Vendor,
    Verdict,
)

_ID_RE = re.compile(ID_PATTERN)


class ToolCallError(RuntimeError):
    """An MCP tool reported an error or returned no structured result."""


class McpTool:
    """Async context manager around one MCP connection (stdio subprocess or in-process)."""

    def __init__(self, target: MCPServer | StdioServerParameters, name: str) -> None:
        self.name = name
        self.calls = 0
        self._target = target
        self._stack = AsyncExitStack()
        self._client: Client | None = None

    async def __aenter__(self) -> Self:
        self._client = await self._stack.enter_async_context(Client(self._target))
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._client = None
        await self._stack.aclose()

    async def list_tool_names(self) -> set[str]:
        if self._client is None:
            raise ToolCallError(f"{self.name}: not connected")
        return {t.name for t in (await self._client.list_tools()).tools}

    async def _call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            raise ToolCallError(f"{self.name}: not connected")
        self.calls += 1
        start = time.perf_counter()
        result = await self._client.call_tool(tool, args)
        log_event(
            "tool_call",
            server=self.name,
            tool=tool,
            ok=not result.is_error,
            duration_ms=round((time.perf_counter() - start) * 1000, 3),
        )
        if result.is_error:
            text = " ".join(getattr(block, "text", "") for block in result.content)
            raise ToolCallError(f"{self.name}.{tool}: {text}")
        if result.structured_content is None:
            raise ToolCallError(f"{self.name}.{tool}: no structured result")
        return dict(result.structured_content)


# --- sql_guard -------------------------------------------------------------------------------


class SqlGuardClient(McpTool):
    def __init__(self, target: MCPServer | StdioServerParameters) -> None:
        super().__init__(target, "sql_guard")

    @classmethod
    def stdio(cls, db_path: Path, *, allow_write: bool = False) -> "SqlGuardClient":
        args = ["-m", "audit_agent.mcp_servers.sql_guard", "--db", str(db_path)]
        if allow_write:
            args.append("--allow-write")
        return cls(StdioServerParameters(command=sys.executable, args=args))

    async def list_vendors(self) -> list[Vendor]:
        out = await self._call("list_vendors", {})
        return [Vendor.model_validate(v) for v in out["vendors"]]

    async def get_purchase_order(
        self, po_number: str
    ) -> tuple[PurchaseOrder, list[POLine], list[Receipt]] | None:
        out = await self._call("get_purchase_order", {"po_number": po_number})
        if not out["found"]:
            return None
        return (
            PurchaseOrder.model_validate(out["po"]),
            [POLine.model_validate(r) for r in out["lines"]],
            [Receipt.model_validate(r) for r in out["receipts"]],
        )

    async def get_ledger_entries(
        self, vendor_id: str | None = None, po_number: str | None = None
    ) -> list[LedgerEntry]:
        out = await self._call(
            "get_ledger_entries", {"vendor_id": vendor_id, "po_number": po_number}
        )
        return [LedgerEntry.model_validate(e) for e in out["entries"]]

    async def get_decision(self, run_id: str) -> DecisionRecord | None:
        out = await self._call("get_decision", {"run_id": run_id})
        return DecisionRecord.model_validate(out["decision"]) if out["found"] else None

    async def record_decision(
        self,
        *,
        run_id: str,
        invoice_number: str,
        vendor_id: str | None,
        verdict: Verdict,
        action: str,
        reviewer: str,
        report_json: str,
        comment: str = "",
    ) -> tuple[DecisionRecord, bool]:
        out = await self._call(
            "record_decision",
            {
                "run_id": run_id,
                "invoice_number": invoice_number,
                "vendor_id": vendor_id,
                "verdict": verdict.value,
                "action": action,
                "reviewer": reviewer,
                "report_json": report_json,
                "comment": comment,
            },
        )
        return DecisionRecord.model_validate(out["decision"]), bool(out["created"])


async def fetch_evidence(client: SqlGuardClient, invoice: Invoice) -> Evidence:
    """Look up everything ``rules.reconcile`` needs: at most three sql_guard calls."""
    vendors = await client.list_vendors()
    vendor = resolve_vendor(invoice, vendors)
    bundle = None
    if invoice.po_number is not None and _ID_RE.fullmatch(invoice.po_number):
        bundle = await client.get_purchase_order(invoice.po_number)
    po, lines, receipts = bundle if bundle else (None, [], [])
    ledger: list[LedgerEntry] = []
    if vendor is not None or po is not None:
        ledger = await client.get_ledger_entries(
            vendor.vendor_id if vendor else None, po.po_number if po else None
        )
    return Evidence(
        vendors=vendors, vendor=vendor, po=po, po_lines=lines, receipts=receipts, ledger=ledger
    )


# --- privacy tokenisation --------------------------------------------------------------------

SENSITIVE_RE = re.compile(
    r"(?P<BANK>\bACCT-\d{6,}\b|\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b)"
    r"|(?P<EMAIL>\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b)"
)


def find_sensitive(text: str) -> list[tuple[str, str]]:
    """Unique (kind, value) pairs in order of first appearance: bank accounts and emails."""
    seen: dict[str, str] = {}
    for m in SENSITIVE_RE.finditer(text):
        kind = m.lastgroup or "SECRET"
        seen.setdefault(m.group(0), kind)
    return [(kind, value) for value, kind in seen.items()]


class Tokenizer(Protocol):
    async def __aenter__(self) -> Self: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...

    async def tokenize(self, run_id: str, text: str) -> tuple[str, dict[str, str]]:
        """Replace sensitive values with tokens; return the text and {token: value}."""
        ...

    async def resolve(self, token: str) -> str | None: ...


def _substitute(text: str, mapping: dict[str, str]) -> str:
    """mapping is value -> token."""
    return SENSITIVE_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


class LocalTokenizer:
    """In-process fallback with the same token format as privacy_handoff (``[BANK_1]``)."""

    def __init__(self) -> None:
        self._by_value: dict[str, str] = {}
        self._by_token: dict[str, str] = {}
        self._counts: dict[str, int] = {}

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    async def tokenize(self, run_id: str, text: str) -> tuple[str, dict[str, str]]:
        used: dict[str, str] = {}
        for kind, value in find_sensitive(text):
            token = self._by_value.get(value)
            if token is None:
                self._counts[kind] = self._counts.get(kind, 0) + 1
                token = f"[{kind}_{self._counts[kind]}]"
                self._by_value[value] = token
                self._by_token[token] = value
            used[token] = value
        return _substitute(text, self._by_value), used

    async def resolve(self, token: str) -> str | None:
        return self._by_token.get(token)


class HandoffTokenizer(McpTool):
    """Tokenises through the privacy_handoff MCP server (local mode): one task per run."""

    def __init__(self, target: MCPServer | StdioServerParameters) -> None:
        super().__init__(target, "privacy_handoff")
        self._tasks: set[str] = set()

    @classmethod
    def stdio(cls, db_path: Path) -> "HandoffTokenizer":
        args = ["-m", "mcp_suite.servers.privacy_handoff", "--mode", "local", "--db", str(db_path)]
        return cls(StdioServerParameters(command=sys.executable, args=args))

    async def tokenize(self, run_id: str, text: str) -> tuple[str, dict[str, str]]:
        found = find_sensitive(text)
        if not found:
            return text, {}
        if run_id not in self._tasks:
            await self._call("create_or_update_task", {"task_id": run_id, "goal": "invoice audit"})
            self._tasks.add(run_id)
        by_value: dict[str, str] = {}
        for kind, value in found:
            out = await self._call(
                "add_task_fact",
                {
                    "task_id": run_id,
                    "section": "verified_facts",
                    "value": value,
                    "tier": "local_only",
                    "kind": kind,
                },
            )
            by_value[value] = str(out["value"])
        return _substitute(text, by_value), {t: v for v, t in by_value.items()}

    async def resolve(self, token: str) -> str | None:
        try:
            out = await self._call("resolve_token", {"token": token})
        except ToolCallError:
            return None
        return str(out["value"])


def make_tokenizer(settings: Settings) -> Tokenizer:
    backend = settings.privacy_backend
    installed = importlib.util.find_spec("mcp_suite") is not None
    if backend == "handoff" and not installed:
        raise RuntimeError("privacy_backend=handoff needs the 'privacy' extra (mcp-suite)")
    if backend == "local" or not installed:
        log_event("privacy_backend", backend="local")
        return LocalTokenizer()
    log_event("privacy_backend", backend="handoff")
    return HandoffTokenizer.stdio(settings.handoff_db_path)


# --- Rag (advisory) --------------------------------------------------------------------------


class RagClient:
    """Optional HTTP client for the Rag service. Advisory only: never raises, never feeds rules."""

    def __init__(
        self,
        base_url: str | None,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.timeout_s = timeout_s
        self._transport = transport

    async def query(self, question: str) -> RagContext | None:
        if self.base_url is None:
            return None
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s, transport=self._transport) as http:
                resp = await http.post(f"{self.base_url}/query", json={"question": question})
                resp.raise_for_status()
                data = resp.json()
                return RagContext.model_validate({k: data.get(k) for k in RagContext.model_fields})
        except (httpx.HTTPError, ValueError, ValidationError) as exc:
            log_event("rag_unavailable", error_type=type(exc).__name__, error=str(exc)[:200])
            return None
