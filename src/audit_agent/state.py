"""Typed schemas and LangGraph state. Types only — all logic lives in ``rules.py``.

Money is integer cents everywhere. The verdict is set by ``rules.verdict_for`` and only copied
into ``AuditReport``; no LLM-facing schema carries a verdict field.
"""

import operator
from datetime import date
from enum import StrEnum
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

Cents = Annotated[int, Field(ge=0)]
Quantity = Annotated[int, Field(gt=0)]


class Severity(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Verdict(StrEnum):
    PASS = "PASS"  # noqa: S105 - verdict label, not a password
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class DiscrepancyType(StrEnum):
    DUPLICATE_EXACT = "DUPLICATE_EXACT"
    DUPLICATE_NEAR = "DUPLICATE_NEAR"
    OVERBILLING = "OVERBILLING"
    MISSING_PO = "MISSING_PO"
    PO_CLOSED = "PO_CLOSED"
    VENDOR_MISMATCH = "VENDOR_MISMATCH"
    UNKNOWN_VENDOR = "UNKNOWN_VENDOR"
    LINE_PRICE_VARIANCE = "LINE_PRICE_VARIANCE"
    QTY_EXCEEDS_RECEIVED = "QTY_EXCEEDS_RECEIVED"
    ARITHMETIC_MISMATCH = "ARITHMETIC_MISMATCH"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Ledger records (mirror the SQLite rows) -------------------------------------------------


class Vendor(_Frozen):
    vendor_id: str
    name: str
    tax_id: str
    bank_account: str
    contact_email: str
    status: Literal["ACTIVE", "INACTIVE"] = "ACTIVE"


class PurchaseOrder(_Frozen):
    po_number: str
    vendor_id: str
    status: Literal["OPEN", "CLOSED"]
    total_cents: Cents
    currency: Literal["USD"] = "USD"
    created_date: date


class POLine(_Frozen):
    po_number: str
    line_no: int
    sku: str
    description: str
    quantity: Quantity
    unit_price_cents: Cents


class Receipt(_Frozen):
    """Goods received against a PO line."""

    receipt_id: str
    po_number: str
    sku: str
    quantity_received: Annotated[int, Field(ge=0)]
    received_date: date


class LedgerEntry(_Frozen):
    """An invoice already posted to the ledger."""

    entry_id: str
    vendor_id: str
    invoice_number: str
    invoice_key: str
    po_number: str | None
    invoice_date: date
    subtotal_cents: Cents
    total_cents: Cents
    status: Literal["POSTED", "PAID"]


# --- Invoice ---------------------------------------------------------------------------------


class RawInvoice(_Frozen):
    source_id: str
    ocr_text: str


class InvoiceLine(_Frozen):
    sku: str | None = None
    description: str
    quantity: Quantity
    unit_price_cents: Cents
    line_total_cents: Cents


class Invoice(_Frozen):
    """Structured invoice. Types only: totals that don't add up are a finding, not invalid."""

    invoice_number: str = Field(min_length=1)
    vendor_name: str = Field(min_length=1)
    vendor_tax_id: str | None = None
    po_number: str | None = None
    invoice_date: date
    currency: Literal["USD"] = "USD"
    lines: list[InvoiceLine] = Field(min_length=1)
    subtotal_cents: Cents
    tax_cents: Cents
    total_cents: Cents


# --- Results ---------------------------------------------------------------------------------


class Discrepancy(_Frozen):
    type: DiscrepancyType
    severity: Severity
    message: str
    evidence_ids: list[str]
    expected_cents: Cents | None = None
    actual_cents: Cents | None = None
    variance_cents: int | None = None
    variance_bp: int | None = None


class AuditReport(_Frozen):
    run_id: str
    invoice_number: str
    verdict: Verdict
    discrepancies: list[Discrepancy]
    narrative: str
    cited_ids: list[str]
    grounded: bool


class HumanDecision(_Frozen):
    action: Literal["approve", "reject"]
    reviewer: str = Field(min_length=1)
    comment: str = ""


class DecisionRecord(_Frozen):
    """A row of ``audit_decisions`` as returned by sql_guard."""

    decision_id: int
    run_id: str
    invoice_number: str
    vendor_id: str | None
    verdict: Verdict
    action: Literal["approve", "reject", "auto_approve"]
    reviewer: str
    comment: str
    decided_at: str
    report_json: str


# --- Evidence (tool outputs) -----------------------------------------------------------------


class RagContext(_Frozen):
    """Advisory answer from the optional Rag service. Never used by ``rules.py``."""

    status: str
    answer: str
    citations: list[str]
    found: bool


class Evidence(_Frozen):
    vendors: list[Vendor]
    vendor: Vendor | None
    po: PurchaseOrder | None
    po_lines: list[POLine]
    receipts: list[Receipt]
    ledger: list[LedgerEntry]
    rag: RagContext | None = None


# --- LLM-facing schemas (no verdict / approval / status field, by design) ----------------------


class _LLMOut(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExtractedLine(_LLMOut):
    sku: str | None
    description: str
    quantity: int
    unit_price: str = Field(description="Copied exactly as written in the invoice text")
    line_total: str = Field(description="Copied exactly as written in the invoice text")


class ExtractedInvoice(_LLMOut):
    """What the model copies out of the OCR text. Money and dates stay verbatim strings;
    Python (``grounding.verify_extraction``) checks and converts them."""

    invoice_number: str
    vendor_name: str
    vendor_tax_id: str | None
    po_number: str | None
    invoice_date: str = Field(description="Copied exactly as written in the invoice text")
    lines: list[ExtractedLine]
    subtotal: str = Field(description="Copied exactly as written in the invoice text")
    tax: str = Field(description="Copied exactly as written in the invoice text")
    total: str = Field(description="Copied exactly as written in the invoice text")


class ReportDraft(_LLMOut):
    narrative: str
    cited_ids: list[str]


class ReviewRequest(_Frozen):
    """Payload of the human-review interrupt: everything a reviewer needs to decide."""

    run_id: str
    source_id: str
    verdict: Verdict
    reasons: list[str]
    suspicious_phrases: list[str]
    report: AuditReport
    allowed_actions: tuple[Literal["approve", "reject"], ...] = ("approve", "reject")


class RunStatus(_Frozen):
    """Where a run stands: returned by ``start_audit``, ``resume_audit`` and ``audit_status``."""

    run_id: str
    state: Literal["awaiting_review", "completed", "incomplete"]
    verdict: Verdict | None = None
    report: AuditReport | None = None
    review: ReviewRequest | None = None
    record: DecisionRecord | None = None


class AuditState(TypedDict, total=False):
    """LangGraph state. ``escalations`` and ``tool_calls`` accumulate across nodes."""

    run_id: str
    raw: RawInvoice
    suspicious_phrases: list[str]
    invoice: Invoice | None
    extraction_errors: list[str]
    extract_attempts: int
    evidence: Evidence | None
    discrepancies: list[Discrepancy]
    verdict: Verdict
    report: AuditReport | None
    report_attempts: int
    escalations: Annotated[list[str], operator.add]
    decision: HumanDecision | None
    record: DecisionRecord | None
    tool_calls: Annotated[int, operator.add]
