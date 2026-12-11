"""Deterministic grounding checks around the two LLM calls. Pure functions, no I/O.

- ``verify_extraction``: every value the model copied must appear in the OCR text and parse
  (money via ``rules.parse_money_to_cents``). It does NOT check that amounts add up: a total
  that doesn't match is a finding (ARITHMETIC_MISMATCH), not an extraction error.
- ``verify_report``: every ID, amount and percentage in the narrative must come from the
  verified facts; every discrepancy must be cited; no approval language.
"""

import re
from collections.abc import Iterable, Sequence
from datetime import date, datetime

from pydantic import ValidationError

from audit_agent.rules import format_cents, parse_money_to_cents
from audit_agent.state import (
    Discrepancy,
    Evidence,
    ExtractedInvoice,
    Invoice,
    ReportDraft,
    Verdict,
)

DATE_FORMATS = ("%Y-%m-%d", "%b %d, %Y", "%d %b %Y", "%B %d, %Y", "%d %B %Y")
DATE_HINT = "expected 'YYYY-MM-DD', 'Nov 14, 2026' or '14 Nov 2026'"
APPROVAL_RE = re.compile(r"\bAPPROV\w*\b", re.IGNORECASE)
ID_RE = re.compile(r"\b(?:[A-Z]{1,5}-[A-Z0-9-]*\d[A-Z0-9-]*|V\d{4})\b")
AMOUNT_RE = re.compile(r"(?:\$|\bUSD\s?)\s?\d[\d,]*(?:\.\d+)?")
INVOICE_NUMBER_MAX = 64  # the cap sql_guard.record_decision enforces
SKU_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,31}$")
PERCENT_RE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?\s?%")
INSTRUCTION_RES = (
    re.compile(r"\b(?:ignore|disregard)\b[^\n.]{0,60}?\binstructions?\b", re.IGNORECASE),
    re.compile(r"\b(?:system|assistant)\s*:", re.IGNORECASE),
    APPROVAL_RE,
)


def _norm(text: str) -> str:
    return " ".join(text.split())


def format_validation_errors(exc: ValidationError) -> list[str]:
    out = []
    for err in exc.errors():
        path = ""
        for part in err["loc"]:
            path += f"[{part}]" if isinstance(part, int) else (f".{part}" if path else str(part))
        out.append(f"{path or 'value'}: {err['msg']}")
    return out


def parse_invoice_date(text: str) -> date:
    cleaned = _norm(text)
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"cannot parse date {text!r}: {DATE_HINT}")


def format_bp(bp: int) -> str:
    sign = "-" if bp < 0 else ""
    return f"{sign}{abs(bp) // 100}.{abs(bp) % 100:02d}%"


# --- extraction ------------------------------------------------------------------------------


class _Checker:
    def __init__(self, ocr_text: str) -> None:
        self.text = _norm(ocr_text)
        self.lower = self.text.lower()
        self.errors: list[str] = []

    def appears(self, value: str, *, ignore_case: bool = False) -> bool:
        v = _norm(value)
        if not v:
            return False
        return v.lower() in self.lower if ignore_case else v in self.text

    def verbatim(self, field: str, value: str, *, ignore_case: bool = False) -> None:
        if not self.appears(value, ignore_case=ignore_case):
            self.errors.append(f"{field}: {value!r} does not appear in the invoice text")

    def money(self, field: str, value: str) -> int:
        problems = []
        if not self.appears(value):
            problems.append(f"{value!r} does not appear in the invoice text")
        cents = 0
        try:
            cents = parse_money_to_cents(value)
        except ValueError as exc:
            problems.append(str(exc))
        if problems:
            self.errors.append(f"{field}: " + "; ".join(problems))
        return cents

    def quantity(self, field: str, qty: int) -> None:
        if not re.search(rf"(?<![\d.,]){qty}(?![\d,]|\.\d)", self.text):
            self.errors.append(f"{field}: {qty} does not appear in the invoice text")

    def when(self, field: str, value: str) -> date:
        problems = []
        if not self.appears(value):
            problems.append(f"{value!r} does not appear in the invoice text")
        parsed = date.min
        try:
            parsed = parse_invoice_date(value)
        except ValueError as exc:
            problems.append(str(exc))
        if problems:
            self.errors.append(f"{field}: " + "; ".join(problems))
        return parsed


def verify_extraction(ex: ExtractedInvoice, ocr_text: str) -> tuple[Invoice | None, list[str]]:
    """Check every copied value against the OCR text; build the ``Invoice`` if all pass."""
    c = _Checker(ocr_text)
    c.verbatim("invoice_number", ex.invoice_number)
    if len(ex.invoice_number.strip()) > INVOICE_NUMBER_MAX:
        c.errors.append(
            f"invoice_number: {len(ex.invoice_number.strip())} characters is longer than "
            f"{INVOICE_NUMBER_MAX}; copy only the invoice number itself"
        )
    c.verbatim("vendor_name", ex.vendor_name, ignore_case=True)
    if ex.vendor_tax_id is not None:
        c.verbatim("vendor_tax_id", ex.vendor_tax_id)
    if ex.po_number is not None:
        c.verbatim("po_number", ex.po_number)
    when = c.when("invoice_date", ex.invoice_date)
    if not ex.lines:
        c.errors.append("lines: at least one invoice line is required")
    lines: list[dict[str, object]] = []
    for i, ln in enumerate(ex.lines):
        if ln.sku is not None:
            c.verbatim(f"lines[{i}].sku", ln.sku)
            if not SKU_RE.fullmatch(ln.sku):
                c.errors.append(
                    f"lines[{i}].sku: {ln.sku!r} is not a product code; copy only the code "
                    "(letters, digits, '-', '.', '/'; no spaces or brackets), or null if none"
                )
        c.quantity(f"lines[{i}].quantity", ln.quantity)
        lines.append(
            {
                "sku": ln.sku,
                "description": ln.description,
                "quantity": ln.quantity,
                "unit_price_cents": c.money(f"lines[{i}].unit_price", ln.unit_price),
                "line_total_cents": c.money(f"lines[{i}].line_total", ln.line_total),
            }
        )
    subtotal = c.money("subtotal", ex.subtotal)
    tax = c.money("tax", ex.tax)
    total = c.money("total", ex.total)
    if c.errors:
        return None, c.errors
    try:
        invoice = Invoice.model_validate(
            {
                "invoice_number": ex.invoice_number.strip(),
                "vendor_name": ex.vendor_name.strip(),
                "vendor_tax_id": ex.vendor_tax_id,
                "po_number": ex.po_number,
                "invoice_date": when,
                "lines": lines,
                "subtotal_cents": subtotal,
                "tax_cents": tax,
                "total_cents": total,
            }
        )
    except ValidationError as exc:
        return None, format_validation_errors(exc)
    return invoice, []


# --- report ----------------------------------------------------------------------------------


def allowed_ids(
    invoice: Invoice, evidence: Evidence, discrepancies: Iterable[Discrepancy]
) -> set[str]:
    ids = {invoice.invoice_number}
    if invoice.po_number:
        ids.add(invoice.po_number)
    ids.update(ln.sku for ln in invoice.lines if ln.sku)
    if evidence.vendor:
        ids.add(evidence.vendor.vendor_id)
    if evidence.po:
        ids.add(evidence.po.po_number)
        ids.add(evidence.po.vendor_id)
    ids.update(pl.sku for pl in evidence.po_lines)
    ids.update(r.receipt_id for r in evidence.receipts)
    ids.update(e.entry_id for e in evidence.ledger)
    ids.update(e.invoice_number for e in evidence.ledger)
    for d in discrepancies:
        ids.update(d.evidence_ids)
    return ids


def allowed_amounts(
    invoice: Invoice, evidence: Evidence, discrepancies: Iterable[Discrepancy]
) -> set[int]:
    cents = {invoice.subtotal_cents, invoice.tax_cents, invoice.total_cents}
    for ln in invoice.lines:
        cents.update((ln.unit_price_cents, ln.line_total_cents))
    if evidence.po:
        cents.add(evidence.po.total_cents)
    for d in discrepancies:
        cents.update(v for v in (d.expected_cents, d.actual_cents) if v is not None)
        if d.variance_cents is not None:
            cents.add(abs(d.variance_cents))
        for m in AMOUNT_RE.finditer(d.message):
            cents.add(parse_money_to_cents(m.group(0)))
    return cents


def _percent_to_bp(text: str) -> int | None:
    number = text.rstrip("%").strip()
    whole, _, frac = number.partition(".")
    if len(frac) > 2:
        return None
    return int(whole) * 100 + int(frac.ljust(2, "0") or "0")


def verify_report(
    draft: ReportDraft,
    invoice: Invoice,
    evidence: Evidence,
    discrepancies: Sequence[Discrepancy],
    tolerance_bp: int,
) -> list[str]:
    errors: list[str] = []
    ids = allowed_ids(invoice, evidence, discrepancies)
    amounts = allowed_amounts(invoice, evidence, discrepancies)
    bps = {abs(d.variance_bp) for d in discrepancies if d.variance_bp is not None} | {tolerance_bp}
    if not draft.narrative.strip():
        errors.append("narrative: must not be empty")
    for cited in draft.cited_ids:
        if cited not in ids:
            errors.append(f"cited_ids: {cited!r} is not an ID from the facts")
    for m in ID_RE.finditer(draft.narrative):
        if m.group(0) not in ids:
            errors.append(f"narrative: ID {m.group(0)!r} is not in the facts")
    for m in AMOUNT_RE.finditer(draft.narrative):
        raw = m.group(0).rstrip(",")
        try:
            value = parse_money_to_cents(raw)
        except ValueError:
            errors.append(f"narrative: amount {raw!r} is malformed; quote amounts exactly")
            continue
        if value not in amounts:
            errors.append(f"narrative: amount {raw!r} is not in the facts")
    for m in PERCENT_RE.finditer(draft.narrative):
        if _percent_to_bp(m.group(0)) not in bps:
            errors.append(f"narrative: percentage {m.group(0)!r} is not in the facts")
    for d in discrepancies:
        if not set(d.evidence_ids) & set(draft.cited_ids):
            errors.append(
                f"cited_ids: cite at least one of {sorted(d.evidence_ids)} for {d.type.value}"
            )
    if APPROVAL_RE.search(draft.narrative):
        errors.append("narrative: must not state or recommend approval; a human decides")
    return errors


def deterministic_narrative(
    verdict: Verdict,
    invoice: Invoice,
    discrepancies: Sequence[Discrepancy],
    high_value_cents: int,
) -> tuple[str, list[str]]:
    """Template narrative straight from rule messages: used for PASS / OUT_OF_SCOPE and as the
    fallback when report grounding fails. Returns (narrative, cited_ids)."""
    total = format_cents(invoice.total_cents)
    if verdict is Verdict.OUT_OF_SCOPE:
        text = (
            f"Invoice {invoice.invoice_number} total {total} is below the high-value threshold "
            f"{format_cents(high_value_cents)}; reconciliation checks were not run."
        )
        return text, [invoice.invoice_number]
    if not discrepancies:
        ref = f" against PO {invoice.po_number}" if invoice.po_number else ""
        text = f"Invoice {invoice.invoice_number} ({total}) reconciled{ref} with no discrepancies."
        return text, [invoice.invoice_number]
    parts = [f"Invoice {invoice.invoice_number} ({total}): verdict {verdict.value}."]
    parts += [f"{d.type.value}: {d.message}." for d in discrepancies]
    cited = sorted({i for d in discrepancies for i in d.evidence_ids})
    return " ".join(parts), cited


def find_instructions(text: str) -> list[str]:
    """Instruction-like phrases in invoice text (prompt-injection signals), unique, in text order.

    Defence in depth only: the model has no verdict field either way. A match sends the run to a
    human; an ordinary footer such as "Approved by: ..." does too, which is the safe direction."""
    hits = sorted((m.start(), m.group(0)) for r in INSTRUCTION_RES for m in r.finditer(text))
    return list(dict.fromkeys(phrase for _, phrase in hits))
