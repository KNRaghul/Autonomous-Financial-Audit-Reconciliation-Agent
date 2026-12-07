from datetime import date

import pytest
from pydantic import ValidationError

from audit_agent.state import (
    AuditReport,
    Discrepancy,
    DiscrepancyType,
    HumanDecision,
    Invoice,
    InvoiceLine,
    Severity,
    Verdict,
)
from tests.factories import invoice, line


def _line(**kw: object) -> dict[str, object]:
    return {
        "description": "x",
        "quantity": 1,
        "unit_price_cents": 1,
        "line_total_cents": 1,
        **kw,
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"unit_price_cents": -1},
        {"line_total_cents": -1},
        {"quantity": 0},
        {"quantity": -3},
        {"quantity": 1.5},
        {"unit_price_cents": 1.25},
    ],
)
def test_invoice_line_rejects(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        InvoiceLine.model_validate(_line(**bad))


def test_invoice_rejects_empty_lines_and_foreign_currency() -> None:
    good = invoice().model_dump()
    with pytest.raises(ValidationError):
        Invoice.model_validate({**good, "lines": []})
    with pytest.raises(ValidationError):
        Invoice.model_validate({**good, "currency": "EUR"})
    with pytest.raises(ValidationError):
        Invoice.model_validate({**good, "total_cents": -1})
    with pytest.raises(ValidationError):
        Invoice.model_validate({**good, "invoice_number": ""})


def test_invoice_types_only_no_cross_field_validation() -> None:
    inv = invoice(total_adjust=999)
    assert inv.total_cents == inv.subtotal_cents + inv.tax_cents + 999


def test_models_are_frozen_and_closed() -> None:
    inv = invoice()
    with pytest.raises(ValidationError):
        inv.total_cents = 1  # type: ignore[misc]
    with pytest.raises(ValidationError):
        InvoiceLine.model_validate(_line(verdict="APPROVED"))


def test_invoice_parses_json_dates() -> None:
    inv = Invoice.model_validate_json(invoice().model_dump_json())
    assert inv.invoice_date == date(2026, 11, 10)
    assert inv.lines == [line()]


def test_audit_report_roundtrip() -> None:
    d = Discrepancy(
        type=DiscrepancyType.OVERBILLING,
        severity=Severity.HIGH,
        message="m",
        evidence_ids=["PO-1"],
        expected_cents=100,
        actual_cents=150,
        variance_cents=50,
        variance_bp=5000,
    )
    report = AuditReport(
        run_id="r1",
        invoice_number="INV-1",
        verdict=Verdict.BLOCK,
        discrepancies=[d],
        narrative="n",
        cited_ids=["PO-1"],
        grounded=True,
    )
    assert AuditReport.model_validate_json(report.model_dump_json()) == report


def test_discrepancy_allows_negative_variance_only() -> None:
    base = {"type": "OVERBILLING", "severity": "HIGH", "message": "m", "evidence_ids": []}
    assert Discrepancy.model_validate({**base, "variance_cents": -5}).variance_cents == -5
    with pytest.raises(ValidationError):
        Discrepancy.model_validate({**base, "expected_cents": -5})


def test_human_decision() -> None:
    assert HumanDecision(action="approve", reviewer="alice").comment == ""
    with pytest.raises(ValidationError):
        HumanDecision.model_validate({"action": "APPROVED", "reviewer": "a"})
    with pytest.raises(ValidationError):
        HumanDecision(action="reject", reviewer="")


def test_enum_values_are_stable_strings() -> None:
    assert [v.value for v in Verdict] == ["PASS", "REVIEW", "BLOCK", "OUT_OF_SCOPE"]
    assert len(DiscrepancyType) == 10
