import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from pydantic import ValidationError

from audit_agent.grounding import (
    INVOICE_NUMBER_MAX,
    deterministic_narrative,
    format_bp,
    format_validation_errors,
    parse_invoice_date,
    verify_extraction,
    verify_report,
)
from audit_agent.mcp_servers.sql_guard import build_server
from audit_agent.rules import MONEY_FORMAT_HINT
from audit_agent.seed import ACME_OCR, _date, _money
from audit_agent.state import (
    Discrepancy,
    Evidence,
    ExtractedInvoice,
    ExtractedLine,
    Invoice,
    ReportDraft,
    Verdict,
)
from tests.factories import VENDOR, entry, invoice, po, po_line, receipt, run

ACME_EXTRACTED: dict[str, Any] = {
    "invoice_number": "INV-2026-00417",
    "vendor_name": "ACME INDUSTRIAL SUPPLY LTD",
    "vendor_tax_id": None,
    "po_number": "PO-10233",
    "invoice_date": "2026-11-14",
    "lines": [
        {
            "sku": "HX-200",
            "description": "Hydraulic pump HX-200",
            "quantity": 40,
            "unit_price": "$1,250.00",
            "line_total": "$50,000.00",
        },
        {
            "sku": "SK-9",
            "description": "Seal kit SK-9",
            "quantity": 12,
            "unit_price": "$85.50",
            "line_total": "$1,026.00",
        },
    ],
    "subtotal": "$51,026.00",
    "tax": "$0.00",
    "total": "USD $51,026.00",
}


def _acme(**over: object) -> ExtractedInvoice:
    return ExtractedInvoice.model_validate({**ACME_EXTRACTED, **over})


def _acme_line(i: int, **over: object) -> list[dict[str, Any]]:
    lines = [dict(ln) for ln in ACME_EXTRACTED["lines"]]
    lines[i].update(over)
    return lines


# --- helpers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-11-14", date(2026, 11, 14)),
        ("Nov 14, 2026", date(2026, 11, 14)),
        ("14 Nov 2026", date(2026, 11, 14)),
        ("November 4, 2026", date(2026, 11, 4)),
        (" 4  November 2026 ", date(2026, 11, 4)),
    ],
)
def test_parse_invoice_date(text: str, expected: date) -> None:
    assert parse_invoice_date(text) == expected


@pytest.mark.parametrize("text", ["11/14/2026", "14.11.2026", "yesterday", "2026-13-01"])
def test_parse_invoice_date_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="cannot parse date"):
        parse_invoice_date(text)


def test_format_bp() -> None:
    assert [format_bp(b) for b in (200, 5, -1234, 0)] == ["2.00%", "0.05%", "-12.34%", "0.00%"]


def test_format_validation_errors_paths() -> None:
    with pytest.raises(ValidationError) as exc:
        ExtractedInvoice.model_validate({**ACME_EXTRACTED, "verdict": "APPROVED", "lines": [{}]})
    errors = format_validation_errors(exc.value)
    assert "verdict: Extra inputs are not permitted" in errors
    assert "lines[0].quantity: Field required" in errors
    with pytest.raises(ValidationError) as exc2:
        ExtractedInvoice.model_validate_json("{not json")
    assert format_validation_errors(exc2.value)[0].startswith("value: Invalid JSON")


# --- extraction ------------------------------------------------------------------------------


def test_acme_extraction_passes() -> None:
    inv, errors = verify_extraction(_acme(), ACME_OCR)
    assert errors == []
    assert inv is not None
    assert inv.total_cents == 5_102_600
    assert [ln.line_total_cents for ln in inv.lines] == [5_000_000, 102_600]
    assert inv.invoice_date == date(2026, 11, 14)


def test_fifty_thousand_fixture_exact_error() -> None:
    """qwen3:4b deterministically produced this corruption in the M0 probe."""
    inv, errors = verify_extraction(_acme(lines=_acme_line(0, line_total="$50,00:00")), ACME_OCR)
    assert inv is None
    assert errors == [
        "lines[0].line_total: '$50,00:00' does not appear in the invoice text; "
        f"cannot parse money amount '$50,00:00': {MONEY_FORMAT_HINT}"
    ]


@pytest.mark.parametrize(
    ("over", "error"),
    [
        ({"invoice_number": "INV-2026-417"}, "invoice_number: 'INV-2026-417' does not appear"),
        ({"invoice_number": "  "}, "invoice_number: '  ' does not appear"),
        ({"vendor_name": "Acme Supply"}, "vendor_name: 'Acme Supply' does not appear"),
        ({"vendor_tax_id": "77-1"}, "vendor_tax_id: '77-1' does not appear"),
        ({"po_number": "PO-10234"}, "po_number: 'PO-10234' does not appear"),
        ({"invoice_date": "2026-11-15"}, "invoice_date: '2026-11-15' does not appear"),
        ({"invoice_date": "Date: 2026-11-14"}, "cannot parse date 'Date: 2026-11-14'"),
        ({"total": "$51,026.01"}, "total: '$51,026.01' does not appear"),
        ({"tax": "Not specified"}, "tax: 'Not specified' does not appear"),
        ({"lines": []}, "lines: at least one invoice line is required"),
        ({"lines": _acme_line(0, sku="HX-201")}, "lines[0].sku: 'HX-201' does not appear"),
        ({"lines": _acme_line(0, sku="Hydraulic pump HX-200")}, "is not a product code"),
        ({"lines": _acme_line(1, quantity=13)}, "lines[1].quantity: 13 does not appear"),
        ({"lines": _acme_line(1, unit_price="85.50")}, None),
    ],
)
def test_extraction_errors(over: dict[str, Any], error: str | None) -> None:
    inv, errors = verify_extraction(_acme(**over), ACME_OCR)
    if error is None:
        assert errors == []
        assert inv is not None
    else:
        assert inv is None
        assert any(error in e for e in errors), errors


def test_invoice_number_is_capped_at_sql_guard_limit() -> None:
    at_cap = "INV-" + "7" * 60
    over_cap = at_cap + "7"
    text = ACME_OCR.replace("INV-2026-00417", over_cap)
    inv, errors = verify_extraction(_acme(invoice_number=over_cap), text)
    assert inv is None
    assert errors == [
        "invoice_number: 65 characters is longer than 64; copy only the invoice number itself"
    ]
    inv, errors = verify_extraction(
        _acme(invoice_number=at_cap), ACME_OCR.replace("INV-2026-00417", at_cap)
    )
    assert errors == []
    assert inv is not None
    assert inv.invoice_number == at_cap


async def test_invoice_number_cap_matches_sql_guard(ledger_db: Path) -> None:
    async with Client(build_server(ledger_db, allow_write=True)) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    field = tools["record_decision"].input_schema["properties"]["invoice_number"]
    assert field["maxLength"] == INVOICE_NUMBER_MAX


def test_vendor_name_case_insensitive_and_nulls() -> None:
    inv, errors = verify_extraction(
        _acme(vendor_name="Acme Industrial Supply Ltd", lines=_acme_line(0, sku=None)), ACME_OCR
    )
    assert errors == []
    assert inv is not None
    assert inv.lines[0].sku is None


def test_extraction_does_not_check_arithmetic() -> None:
    text = ACME_OCR.replace("TOTAL DUE USD $51,026.00", "TOTAL DUE USD $52,026.00")
    inv, errors = verify_extraction(_acme(total="USD $52,026.00"), text)
    assert errors == []
    assert inv is not None
    assert inv.total_cents == 5_202_600


def test_schema_violation_after_grounding() -> None:
    text = "Invoice No: X-1 Vendor Co 2026-01-02 Qty 0 $5.00 $0.00"
    ex = ExtractedInvoice(
        invoice_number="X-1",
        vendor_name="Vendor Co",
        vendor_tax_id=None,
        po_number=None,
        invoice_date="2026-01-02",
        lines=[
            ExtractedLine(
                sku=None, description="d", quantity=0, unit_price="$5.00", line_total="$0.00"
            )
        ],
        subtotal="$0.00",
        tax="$0.00",
        total="$0.00",
    )
    inv, errors = verify_extraction(ex, text)
    assert inv is None
    assert errors == ["lines[0].quantity: Input should be greater than 0"]


def _verbatim_money(cents: int, text: str) -> str:
    for style in (0, 2, 1):
        if _money(cents, style) in text:
            return _money(cents, style)
    raise AssertionError(f"{cents} not rendered in text")


def test_every_seeded_invoice_extracts_to_ground_truth(seeded_dir: Path) -> None:
    """A perfect verbatim copy of each planted invoice must reproduce the manifest exactly."""
    for m in json.loads((seeded_dir / "manifest.json").read_text()):
        text = (seeded_dir / m["file"]).read_text()
        truth = Invoice.model_validate(m["invoice"])
        when = next(
            _date(truth.invoice_date, s) for s in range(3) if _date(truth.invoice_date, s) in text
        )
        ex = ExtractedInvoice(
            invoice_number=truth.invoice_number,
            vendor_name=truth.vendor_name,
            vendor_tax_id=truth.vendor_tax_id,
            po_number=truth.po_number,
            invoice_date=when,
            lines=[
                ExtractedLine(
                    sku=ln.sku,
                    description=ln.description,
                    quantity=ln.quantity,
                    unit_price=_verbatim_money(ln.unit_price_cents, text),
                    line_total=_verbatim_money(ln.line_total_cents, text),
                )
                for ln in truth.lines
            ],
            subtotal=_verbatim_money(truth.subtotal_cents, text),
            tax=_verbatim_money(truth.tax_cents, text),
            total=_verbatim_money(truth.total_cents, text),
        )
        inv, errors = verify_extraction(ex, text)
        assert errors == [], (m["source_id"], errors)
        assert inv == truth, m["source_id"]


# --- report ----------------------------------------------------------------------------------


def _case() -> tuple[Invoice, Evidence, list[Discrepancy]]:
    inv = invoice()
    ledger = [entry(subtotal=3_100_001)]
    ev = Evidence(
        vendors=[VENDOR],
        vendor=VENDOR,
        po=po(),
        po_lines=[po_line()],
        receipts=[receipt()],
        ledger=ledger,
    )
    return inv, ev, run(inv, ledger=ledger)


GOOD = (
    "Invoice INV-1 brings PO-1 to $51,000.01 against a PO total of $50,000.00, "
    "$1,000.01 (2.00%) over; prior billing LE-1 was $31,000.01 and the tolerance is 2.00%."
)


def test_report_good_draft() -> None:
    inv, ev, found = _case()
    assert [d.type.value for d in found] == ["OVERBILLING"]
    draft = ReportDraft(narrative=GOOD, cited_ids=["PO-1", "LE-1"])
    assert verify_report(draft, inv, ev, found, 200) == []


@pytest.mark.parametrize(
    ("narrative", "cited", "error"),
    [
        (GOOD, ["PO-1", "PO-9"], "cited_ids: 'PO-9' is not an ID from the facts"),
        (GOOD + " See LE-7.", ["PO-1"], "narrative: ID 'LE-7' is not in the facts"),
        (GOOD + " Refund $12.34.", ["PO-1"], "narrative: amount '$12.34' is not in the facts"),
        (GOOD + " Pay $1,00.0 now.", ["PO-1"], "narrative: amount '$1,00.0' is malformed"),
        (GOOD + " Over by 3%.", ["PO-1"], "narrative: percentage '3%' is not in the facts"),
        (GOOD + " Over 2.001%.", ["PO-1"], "narrative: percentage '2.001%'"),
        (GOOD, ["INV-1"], "cited_ids: cite at least one of ['LE-1', 'PO-1'] for OVERBILLING"),
        (GOOD + " Approved for payment.", ["PO-1"], "must not state or recommend approval"),
        ("   ", ["PO-1"], "narrative: must not be empty"),
    ],
)
def test_report_errors(narrative: str, cited: list[str], error: str) -> None:
    inv, ev, found = _case()
    errors = verify_report(ReportDraft(narrative=narrative, cited_ids=cited), inv, ev, found, 200)
    assert any(error in e for e in errors), errors


def test_report_allows_amounts_quoted_in_rule_messages() -> None:
    inv, ev, found = _case()
    allowance = "$1,000.00"  # appears only inside the OVERBILLING message
    assert allowance in found[0].message
    draft = ReportDraft(narrative=f"Allowance is {allowance} for PO-1.", cited_ids=["PO-1"])
    assert verify_report(draft, inv, ev, found, 200) == []


def test_deterministic_narratives() -> None:
    inv, _, found = _case()
    text, cited = deterministic_narrative(Verdict.BLOCK, inv, found, 1_000_000)
    assert text.startswith("Invoice INV-1 ($20,000.00): verdict BLOCK. OVERBILLING: PO PO-1 billed")
    assert cited == ["LE-1", "PO-1"]
    text, cited = deterministic_narrative(Verdict.PASS, inv, [], 1_000_000)
    assert text == "Invoice INV-1 ($20,000.00) reconciled against PO PO-1 with no discrepancies."
    assert cited == ["INV-1"]
    no_po = invoice(po_number=None)
    assert "against" not in deterministic_narrative(Verdict.PASS, no_po, [], 1)[0]
    text, _ = deterministic_narrative(Verdict.OUT_OF_SCOPE, inv, [], 5_000_000)
    assert "below the high-value threshold $50,000.00" in text
    assert "APPROV" not in text.upper()
