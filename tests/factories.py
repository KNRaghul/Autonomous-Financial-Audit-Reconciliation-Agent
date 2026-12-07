"""Small builders for rule tests. Baseline: PO-1 = 100 x $500.00 ($50,000), fully received;
the baseline invoice bills 40 units ($20,000) and is clean."""

from datetime import date

from audit_agent.config import Settings
from audit_agent.rules import duplicate_key, reconcile
from audit_agent.state import (
    Discrepancy,
    Invoice,
    InvoiceLine,
    LedgerEntry,
    POLine,
    PurchaseOrder,
    Receipt,
    Vendor,
)

VENDOR = Vendor(
    vendor_id="V0001",
    name="Apex Tooling Ltd",
    tax_id="11-1234567",
    bank_account="ACCT-1",
    contact_email="ap@apex.example",
)
OTHER_VENDOR = Vendor(
    vendor_id="V0002",
    name="Cedar Metals Inc",
    tax_id="12-7654321",
    bank_account="ACCT-2",
    contact_email="ap@cedar.example",
)
INV_DATE = date(2026, 11, 10)


def po(status: str = "OPEN", vendor_id: str = "V0001", total: int = 5_000_000) -> PurchaseOrder:
    return PurchaseOrder.model_validate(
        {
            "po_number": "PO-1",
            "vendor_id": vendor_id,
            "status": status,
            "total_cents": total,
            "created_date": date(2026, 6, 1),
        }
    )


def po_line(sku: str = "SKU-1", qty: int = 100, unit: int = 50_000, line_no: int = 1) -> POLine:
    return POLine(
        po_number="PO-1",
        line_no=line_no,
        sku=sku,
        description="Widget",
        quantity=qty,
        unit_price_cents=unit,
    )


def receipt(sku: str = "SKU-1", qty: int = 100, rid: str = "GRN-1") -> Receipt:
    return Receipt(
        receipt_id=rid,
        po_number="PO-1",
        sku=sku,
        quantity_received=qty,
        received_date=date(2026, 6, 20),
    )


def line(
    qty: int = 40, unit: int = 50_000, sku: str | None = "SKU-1", total: int | None = None
) -> InvoiceLine:
    return InvoiceLine(
        sku=sku,
        description="Widget",
        quantity=qty,
        unit_price_cents=unit,
        line_total_cents=qty * unit if total is None else total,
    )


def invoice(
    lines: list[InvoiceLine] | None = None,
    *,
    number: str = "INV-1",
    vendor_name: str = VENDOR.name,
    tax_id: str | None = VENDOR.tax_id,
    po_number: str | None = "PO-1",
    when: date = INV_DATE,
    tax: int = 0,
    subtotal: int | None = None,
    total_adjust: int = 0,
) -> Invoice:
    lines = lines or [line()]
    sub = sum(ln.line_total_cents for ln in lines) if subtotal is None else subtotal
    return Invoice(
        invoice_number=number,
        vendor_name=vendor_name,
        vendor_tax_id=tax_id,
        po_number=po_number,
        invoice_date=when,
        lines=lines,
        subtotal_cents=sub,
        tax_cents=tax,
        total_cents=sub + tax + total_adjust,
    )


def entry(
    entry_id: str = "LE-1",
    *,
    number: str = "INV-OLD",
    vendor_id: str = "V0001",
    po_number: str | None = "PO-1",
    when: date = date(2026, 3, 1),
    subtotal: int = 1_000_000,
    tax: int = 0,
) -> LedgerEntry:
    return LedgerEntry(
        entry_id=entry_id,
        vendor_id=vendor_id,
        invoice_number=number,
        invoice_key=duplicate_key(vendor_id, number, subtotal + tax),
        po_number=po_number,
        invoice_date=when,
        subtotal_cents=subtotal,
        total_cents=subtotal + tax,
        status="POSTED",
    )


def run(
    inv: Invoice,
    *,
    the_po: PurchaseOrder | None = None,
    lines: list[POLine] | None = None,
    receipts: list[Receipt] | None = None,
    ledger: list[LedgerEntry] | None = None,
    vendors: list[Vendor] | None = None,
    settings: Settings | None = None,
    no_po: bool = False,
) -> list[Discrepancy]:
    return reconcile(
        inv,
        vendors=[VENDOR, OTHER_VENDOR] if vendors is None else vendors,
        po=None if no_po else (the_po or po()),
        po_lines=[po_line()] if lines is None else lines,
        receipts=[receipt()] if receipts is None else receipts,
        ledger=ledger or [],
        settings=settings or Settings(),
    )
