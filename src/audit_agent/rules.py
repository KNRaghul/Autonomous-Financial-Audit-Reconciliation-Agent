"""Deterministic reconciliation rules. Pure functions over integer cents — no floats, no I/O.

Known limits (documented, by design):
- Line checks match invoice lines to PO lines by SKU; lines with no SKU or an SKU not on the PO
  are covered only by the PO-level overbilling check.
- ``QTY_EXCEEDS_RECEIVED`` compares this invoice's quantity with the total received for the SKU;
  the ledger holds no line detail, so earlier billed quantities are not netted off.
"""

import hashlib
import re
from collections.abc import Iterable, Sequence

from audit_agent.config import Settings
from audit_agent.state import (
    Discrepancy,
    DiscrepancyType,
    Invoice,
    LedgerEntry,
    POLine,
    PurchaseOrder,
    Receipt,
    Severity,
    Vendor,
    Verdict,
)

SEVERITY: dict[DiscrepancyType, Severity] = {
    DiscrepancyType.DUPLICATE_EXACT: Severity.HIGH,
    DiscrepancyType.DUPLICATE_NEAR: Severity.MEDIUM,
    DiscrepancyType.OVERBILLING: Severity.HIGH,
    DiscrepancyType.MISSING_PO: Severity.HIGH,
    DiscrepancyType.PO_CLOSED: Severity.HIGH,
    DiscrepancyType.VENDOR_MISMATCH: Severity.HIGH,
    DiscrepancyType.UNKNOWN_VENDOR: Severity.HIGH,
    DiscrepancyType.LINE_PRICE_VARIANCE: Severity.MEDIUM,
    DiscrepancyType.QTY_EXCEEDS_RECEIVED: Severity.MEDIUM,
    DiscrepancyType.ARITHMETIC_MISMATCH: Severity.MEDIUM,
}
_RANK = {Severity.HIGH: 0, Severity.MEDIUM: 1, Severity.LOW: 2}

_MONEY_RE = re.compile(
    r"^(?:USD\s*)?\$?\s*(?P<whole>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d{1,2}))?(?:\s*USD)?$",
    re.IGNORECASE,
)
MONEY_FORMAT_HINT = (
    "expected digits with optional thousands commas and at most 2 decimals, "
    "e.g. '$1,250.00', '1250.00' or 'USD 1,250.00'"
)


# --- Money -----------------------------------------------------------------------------------


def parse_money_to_cents(text: str) -> int:
    """Parse a non-negative money string to integer cents, or raise ValueError."""
    match = _MONEY_RE.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"cannot parse money amount {text!r}: {MONEY_FORMAT_HINT}")
    whole = int(match["whole"].replace(",", ""))
    frac = int((match["frac"] or "0").ljust(2, "0"))
    return whole * 100 + frac


def format_cents(cents: int) -> str:
    if cents < 0:
        raise ValueError(f"negative amount {cents}")
    return f"${cents // 100:,}.{cents % 100:02d}"


def _div_round_half_even(numerator: int, denominator: int) -> int:
    quotient, remainder = divmod(numerator, denominator)
    twice = 2 * remainder
    if twice > denominator or (twice == denominator and quotient % 2 == 1):
        quotient += 1
    return quotient


def variance(expected: int, actual: int) -> tuple[int, int | None]:
    """(actual - expected, that difference in basis points of expected; None if expected is 0)."""
    diff = actual - expected
    if expected == 0:
        return diff, None
    return diff, _div_round_half_even(diff * 10_000, expected)


def overbill_allowance(expected: int, tolerance_bp: int, tolerance_abs_cents: int) -> int:
    return max(expected * tolerance_bp // 10_000, tolerance_abs_cents)


def exceeds_tolerance(
    expected: int, actual: int, tolerance_bp: int, tolerance_abs_cents: int
) -> bool:
    """True if actual is above expected by more than max(bp share, absolute floor)."""
    return actual - expected > overbill_allowance(expected, tolerance_bp, tolerance_abs_cents)


# --- Identity --------------------------------------------------------------------------------


def normalize_invoice_number(number: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", number.upper())


def _normalize_name(name: str) -> str:
    return " ".join(re.sub(r"[^A-Z0-9]+", " ", name.upper()).split())


def duplicate_key(vendor_id: str, invoice_number: str, total_cents: int) -> str:
    raw = f"{vendor_id}|{normalize_invoice_number(invoice_number)}|{total_cents}"
    return hashlib.sha256(raw.encode()).hexdigest()


def resolve_vendor(invoice: Invoice, vendors: Iterable[Vendor]) -> Vendor | None:
    """Match by tax ID first, then by normalised name. Ties resolve to the lowest vendor_id."""
    pool = sorted(vendors, key=lambda v: v.vendor_id)
    if invoice.vendor_tax_id:
        tax = normalize_invoice_number(invoice.vendor_tax_id)
        for vendor in pool:
            if normalize_invoice_number(vendor.tax_id) == tax:
                return vendor
    name = _normalize_name(invoice.vendor_name)
    for vendor in pool:
        if _normalize_name(vendor.name) == name:
            return vendor
    return None


# --- Checks ----------------------------------------------------------------------------------


def _make(
    dtype: DiscrepancyType,
    message: str,
    evidence: Iterable[str],
    expected: int | None = None,
    actual: int | None = None,
) -> Discrepancy:
    var_cents: int | None = None
    var_bp: int | None = None
    if expected is not None and actual is not None:
        var_cents, var_bp = variance(expected, actual)
    return Discrepancy(
        type=dtype,
        severity=SEVERITY[dtype],
        message=message,
        evidence_ids=sorted(set(evidence)),
        expected_cents=expected,
        actual_cents=actual,
        variance_cents=var_cents,
        variance_bp=var_bp,
    )


def check_arithmetic(invoice: Invoice) -> list[Discrepancy]:
    found: list[Discrepancy] = []
    ev = [invoice.invoice_number]
    for i, line in enumerate(invoice.lines, start=1):
        computed = line.quantity * line.unit_price_cents
        if computed != line.line_total_cents:
            found.append(
                _make(
                    DiscrepancyType.ARITHMETIC_MISMATCH,
                    f"Line {i}: {line.quantity} x {format_cents(line.unit_price_cents)} = "
                    f"{format_cents(computed)}, but line total states "
                    f"{format_cents(line.line_total_cents)}",
                    ev,
                    computed,
                    line.line_total_cents,
                )
            )
    lines_sum = sum(line.line_total_cents for line in invoice.lines)
    if lines_sum != invoice.subtotal_cents:
        found.append(
            _make(
                DiscrepancyType.ARITHMETIC_MISMATCH,
                f"Line totals sum to {format_cents(lines_sum)}, but subtotal states "
                f"{format_cents(invoice.subtotal_cents)}",
                ev,
                lines_sum,
                invoice.subtotal_cents,
            )
        )
    expected_total = invoice.subtotal_cents + invoice.tax_cents
    if expected_total != invoice.total_cents:
        found.append(
            _make(
                DiscrepancyType.ARITHMETIC_MISMATCH,
                f"Subtotal {format_cents(invoice.subtotal_cents)} + tax "
                f"{format_cents(invoice.tax_cents)} = {format_cents(expected_total)}, but total "
                f"states {format_cents(invoice.total_cents)}",
                ev,
                expected_total,
                invoice.total_cents,
            )
        )
    return found


def check_duplicates(
    invoice: Invoice, vendor_id: str, ledger: Iterable[LedgerEntry], window_days: int
) -> list[Discrepancy]:
    key = duplicate_key(vendor_id, invoice.invoice_number, invoice.total_cents)
    found: list[Discrepancy] = []
    for entry in ledger:
        if entry.vendor_id != vendor_id:
            continue
        entry_key = duplicate_key(entry.vendor_id, entry.invoice_number, entry.total_cents)
        if entry_key == key:
            found.append(
                _make(
                    DiscrepancyType.DUPLICATE_EXACT,
                    f"Invoice {invoice.invoice_number} for {format_cents(invoice.total_cents)} "
                    f"already posted as ledger entry {entry.entry_id} "
                    f"({entry.invoice_date.isoformat()})",
                    [entry.entry_id, invoice.invoice_number],
                )
            )
        elif (
            entry.total_cents == invoice.total_cents
            and abs((invoice.invoice_date - entry.invoice_date).days) <= window_days
        ):
            found.append(
                _make(
                    DiscrepancyType.DUPLICATE_NEAR,
                    f"Same vendor and amount {format_cents(invoice.total_cents)} as ledger entry "
                    f"{entry.entry_id} (invoice {entry.invoice_number}, "
                    f"{entry.invoice_date.isoformat()}), within {window_days} days",
                    [entry.entry_id, invoice.invoice_number],
                )
            )
    return found


def check_po(
    invoice: Invoice,
    vendor_id: str | None,
    po: PurchaseOrder | None,
    po_lines: Iterable[POLine],
    receipts: Iterable[Receipt],
    ledger: Iterable[LedgerEntry],
    settings: Settings,
) -> list[Discrepancy]:
    if invoice.po_number is None or po is None:
        ref = invoice.po_number or invoice.invoice_number
        what = f"PO {invoice.po_number} not found" if invoice.po_number else "No PO referenced"
        return [_make(DiscrepancyType.MISSING_PO, what, [ref])]
    if po.po_number != invoice.po_number:
        raise ValueError(f"PO {po.po_number} passed for invoice citing {invoice.po_number}")

    bp, floor = settings.overbill_tolerance_bp, settings.overbill_tolerance_abs_cents
    found: list[Discrepancy] = []
    if po.status == "CLOSED":
        found.append(
            _make(DiscrepancyType.PO_CLOSED, f"PO {po.po_number} is CLOSED", [po.po_number])
        )
    if vendor_id is not None and po.vendor_id != vendor_id:
        found.append(
            _make(
                DiscrepancyType.VENDOR_MISMATCH,
                f"PO {po.po_number} belongs to vendor {po.vendor_id}, invoice is from {vendor_id}",
                [po.po_number],
            )
        )

    own_key = (
        duplicate_key(vendor_id, invoice.invoice_number, invoice.total_cents) if vendor_id else None
    )
    prior = [
        e
        for e in ledger
        if e.po_number == po.po_number
        and duplicate_key(e.vendor_id, e.invoice_number, e.total_cents) != own_key
    ]
    prior_cents = sum(e.subtotal_cents for e in prior)
    billed = prior_cents + invoice.subtotal_cents
    if exceeds_tolerance(po.total_cents, billed, bp, floor):
        found.append(
            _make(
                DiscrepancyType.OVERBILLING,
                f"PO {po.po_number} billed {format_cents(billed)} (prior "
                f"{format_cents(prior_cents)} + this invoice "
                f"{format_cents(invoice.subtotal_cents)}) against PO total "
                f"{format_cents(po.total_cents)}; allowance "
                f"{format_cents(overbill_allowance(po.total_cents, bp, floor))}",
                [po.po_number, *(e.entry_id for e in prior)],
                po.total_cents,
                billed,
            )
        )

    by_sku = {pl.sku: pl for pl in po_lines if pl.po_number == po.po_number}
    received: dict[str, int] = {}
    receipt_ids: dict[str, list[str]] = {}
    for r in receipts:
        if r.po_number == po.po_number:
            received[r.sku] = received.get(r.sku, 0) + r.quantity_received
            receipt_ids.setdefault(r.sku, []).append(r.receipt_id)

    for i, line in enumerate(invoice.lines, start=1):
        if line.sku is None or line.sku not in by_sku:
            continue
        pol = by_sku[line.sku]
        expected = pol.unit_price_cents * line.quantity
        actual = line.unit_price_cents * line.quantity
        if exceeds_tolerance(expected, actual, bp, floor):
            found.append(
                _make(
                    DiscrepancyType.LINE_PRICE_VARIANCE,
                    f"Line {i} SKU {line.sku}: {line.quantity} x "
                    f"{format_cents(line.unit_price_cents)} vs PO unit price "
                    f"{format_cents(pol.unit_price_cents)}",
                    [po.po_number],
                    expected,
                    actual,
                )
            )
        got = received.get(line.sku, 0)
        if line.quantity > got:
            found.append(
                _make(
                    DiscrepancyType.QTY_EXCEEDS_RECEIVED,
                    f"Line {i} SKU {line.sku}: billed quantity {line.quantity} exceeds "
                    f"received quantity {got}",
                    [po.po_number, *receipt_ids.get(line.sku, [])],
                )
            )
    return found


def is_high_value(total_cents: int, high_value_cents: int) -> bool:
    return total_cents >= high_value_cents


def reconcile(
    invoice: Invoice,
    *,
    vendors: Iterable[Vendor],
    po: PurchaseOrder | None,
    po_lines: Iterable[POLine],
    receipts: Iterable[Receipt],
    ledger: Sequence[LedgerEntry],
    settings: Settings,
) -> list[Discrepancy]:
    """Run every check; results are sorted so equal inputs always give equal output."""
    if not is_high_value(invoice.total_cents, settings.high_value_cents):
        return []
    found: list[Discrepancy] = []
    vendor = resolve_vendor(invoice, vendors)
    vendor_id = vendor.vendor_id if vendor else None
    if vendor is None:
        found.append(
            _make(
                DiscrepancyType.UNKNOWN_VENDOR,
                f"Vendor {invoice.vendor_name!r} (tax ID {invoice.vendor_tax_id}) is not in the "
                "vendor master",
                [invoice.invoice_number],
            )
        )
    found += check_arithmetic(invoice)
    if vendor_id is not None:
        found += check_duplicates(invoice, vendor_id, ledger, settings.near_dup_window_days)
    found += check_po(invoice, vendor_id, po, po_lines, receipts, ledger, settings)
    return sorted(found, key=lambda d: (_RANK[d.severity], d.type, d.message, d.evidence_ids))


def verdict_for(
    total_cents: int, discrepancies: Sequence[Discrepancy], high_value_cents: int
) -> Verdict:
    if not is_high_value(total_cents, high_value_cents):
        return Verdict.OUT_OF_SCOPE
    if not discrepancies:
        return Verdict.PASS
    if any(d.severity is Severity.HIGH for d in discrepancies):
        return Verdict.BLOCK
    return Verdict.REVIEW
