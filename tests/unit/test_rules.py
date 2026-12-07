from datetime import timedelta

import pytest

from audit_agent.config import Settings
from audit_agent.rules import (
    MONEY_FORMAT_HINT,
    duplicate_key,
    exceeds_tolerance,
    format_cents,
    normalize_invoice_number,
    overbill_allowance,
    parse_money_to_cents,
    resolve_vendor,
    variance,
    verdict_for,
)
from audit_agent.state import Discrepancy, DiscrepancyType, Severity, Verdict
from tests.factories import (
    INV_DATE,
    OTHER_VENDOR,
    VENDOR,
    entry,
    invoice,
    line,
    po,
    po_line,
    receipt,
    run,
)

T = DiscrepancyType


def types(found: list[Discrepancy]) -> list[DiscrepancyType]:
    return [d.type for d in found]


# --- money -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "cents"),
    [
        ("$1,250.00", 125_000),
        ("1250", 125_000),
        ("USD 1,250.00", 125_000),
        ("1250.00 USD", 125_000),
        ("usd 5", 500),
        ("1,250.5", 125_050),
        ("$0.99", 99),
        (" $12 ", 1_200),
        ("$1,000,000.00", 100_000_000),
        ("$ 85.50", 8_550),
    ],
)
def test_parse_money_accepts(text: str, cents: int) -> None:
    assert parse_money_to_cents(text) == cents


@pytest.mark.parametrize(
    "text",
    ["$50,00:00", "1,25,000.00", "12.345", "-5.00", "$", "", "abc", "1,2345", "12,50", "1.2.3"],
)
def test_parse_money_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="cannot parse money amount") as err:
        parse_money_to_cents(text)
    assert repr(text) in str(err.value)
    assert MONEY_FORMAT_HINT in str(err.value)


def test_format_cents() -> None:
    assert format_cents(0) == "$0.00"
    assert format_cents(125_050) == "$1,250.50"
    with pytest.raises(ValueError, match="negative"):
        format_cents(-1)


@pytest.mark.parametrize(
    ("expected", "actual", "result"),
    [
        (10_000, 10_200, (200, 200)),
        (10_000, 9_800, (-200, -200)),
        (0, 5, (5, None)),
        (20_000, 20_001, (1, 0)),  # 0.5 bp -> 0 (half-even)
        (20_000, 20_003, (3, 2)),  # 1.5 bp -> 2
        (20_000, 19_999, (-1, 0)),  # -0.5 bp -> 0
        (20_000, 19_997, (-3, -2)),  # -1.5 bp -> -2
        (20_000, 20_005, (5, 2)),  # 2.5 bp -> 2
    ],
)
def test_variance(expected: int, actual: int, result: tuple[int, int | None]) -> None:
    assert variance(expected, actual) == result


def test_tolerance_percentage_wins_on_large_po() -> None:
    expected = 10_000_000  # $100,000 -> 2% = $2,000 > $100 floor
    assert overbill_allowance(expected, 200, 10_000) == 200_000
    assert not exceeds_tolerance(expected, expected + 200_000, 200, 10_000)
    assert exceeds_tolerance(expected, expected + 200_001, 200, 10_000)


def test_tolerance_floor_wins_on_small_po() -> None:
    expected = 100_000  # $1,000 -> 2% = $20 < $100 floor
    assert overbill_allowance(expected, 200, 10_000) == 10_000
    assert not exceeds_tolerance(expected, expected + 10_000, 200, 10_000)
    assert exceeds_tolerance(expected, expected + 10_001, 200, 10_000)


# --- identity --------------------------------------------------------------------------------


def test_duplicate_key_normalises_number() -> None:
    assert normalize_invoice_number(" inv-00/42 ") == "INV0042"
    assert duplicate_key("V1", "inv-0042", 100) == duplicate_key("V1", "INV 0042", 100)
    assert duplicate_key("V1", "INV-0042", 100) != duplicate_key("V1", "INV-0042", 101)
    assert duplicate_key("V1", "INV-0042", 100) != duplicate_key("V2", "INV-0042", 100)
    assert len(duplicate_key("V1", "X", 1)) == 64


def test_resolve_vendor() -> None:
    vendors = [OTHER_VENDOR, VENDOR]
    by_tax = invoice(vendor_name="Totally Different", tax_id="111234567")
    assert resolve_vendor(by_tax, vendors) == VENDOR
    by_name = invoice(vendor_name="APEX  TOOLING, LTD.", tax_id=None)
    assert resolve_vendor(by_name, vendors) == VENDOR
    unknown_tax_known_name = invoice(vendor_name="Apex Tooling Ltd", tax_id="99-0000000")
    assert resolve_vendor(unknown_tax_known_name, vendors) == VENDOR
    assert resolve_vendor(invoice(vendor_name="Nobody", tax_id=None), vendors) is None


def test_resolve_vendor_tie_breaks_on_lowest_id() -> None:
    twin = VENDOR.model_copy(update={"vendor_id": "V0000", "tax_id": "00-0000000"})
    found = resolve_vendor(invoice(tax_id=None), [VENDOR, twin])
    assert found is not None
    assert found.vendor_id == "V0000"


# --- reconcile: baseline and scope -----------------------------------------------------------


def test_clean_baseline() -> None:
    found = run(invoice())
    assert found == []
    assert verdict_for(invoice().total_cents, found, Settings().high_value_cents) is Verdict.PASS


def test_out_of_scope_runs_no_checks() -> None:
    small = invoice([line(qty=1)], po_number=None, total_adjust=7)  # $500, broken totals, no PO
    assert run(small, no_po=True) == []
    assert verdict_for(small.total_cents, [], 1_000_000) is Verdict.OUT_OF_SCOPE


def test_high_value_threshold_is_inclusive() -> None:
    exactly = invoice([line(qty=20)])  # $10,000.00
    assert exactly.total_cents == 1_000_000
    assert verdict_for(exactly.total_cents, [], 1_000_000) is Verdict.PASS


# --- vendor ----------------------------------------------------------------------------------


def test_unknown_vendor_skips_duplicate_and_mismatch_checks() -> None:
    inv = invoice(vendor_name="Ghost Corp", tax_id="99-1")
    dup = entry(number="INV-1", subtotal=inv.total_cents, when=INV_DATE)
    found = run(inv, ledger=[dup], the_po=po(vendor_id="V0002"))
    assert types(found) == [T.UNKNOWN_VENDOR]
    assert found[0].evidence_ids == ["INV-1"]


def test_vendor_mismatch() -> None:
    found = run(invoice(), the_po=po(vendor_id="V0002"))
    assert types(found) == [T.VENDOR_MISMATCH]
    assert found[0].evidence_ids == ["PO-1"]


# --- arithmetic ------------------------------------------------------------------------------


def test_arithmetic_line_total_wrong() -> None:
    found = run(invoice([line(total=2_000_001)], subtotal=2_000_001))
    assert types(found) == [T.ARITHMETIC_MISMATCH]
    assert found[0].expected_cents == 2_000_000
    assert found[0].actual_cents == 2_000_001
    assert found[0].variance_cents == 1


def test_arithmetic_subtotal_wrong() -> None:
    found = run(invoice(subtotal=1_900_000))
    assert types(found) == [T.ARITHMETIC_MISMATCH]
    assert "subtotal" in found[0].message


def test_arithmetic_total_wrong() -> None:
    found = run(invoice(tax=10_000, total_adjust=45_000))
    assert types(found) == [T.ARITHMETIC_MISMATCH]
    assert found[0].expected_cents == 2_010_000
    assert found[0].actual_cents == 2_055_000


# --- duplicates ------------------------------------------------------------------------------


def test_duplicate_exact() -> None:
    inv = invoice()
    dup = entry(number="inv 1", subtotal=inv.total_cents, when=INV_DATE - timedelta(days=200))
    found = run(inv, ledger=[dup])
    assert types(found) == [T.DUPLICATE_EXACT]
    assert found[0].evidence_ids == ["INV-1", "LE-1"]
    assert found[0].severity is Severity.HIGH


def test_duplicate_near_window_boundaries() -> None:
    inv = invoice()
    at_30 = entry(subtotal=inv.total_cents, when=INV_DATE - timedelta(days=30))
    at_31 = entry("LE-2", subtotal=inv.total_cents, when=INV_DATE - timedelta(days=31))
    after = entry("LE-3", subtotal=inv.total_cents, when=INV_DATE + timedelta(days=5))
    found = run(inv, ledger=[at_30, at_31, after], the_po=po(total=10_000_000))
    near = [d for d in found if d.type is T.DUPLICATE_NEAR]
    assert [d.evidence_ids for d in near] == [["INV-1", "LE-1"], ["INV-1", "LE-3"]]


def test_duplicate_ignores_other_vendor_and_other_amount() -> None:
    inv = invoice()
    other_vendor = entry(vendor_id="V0002", subtotal=inv.total_cents, when=INV_DATE)
    other_amount = entry("LE-2", subtotal=inv.total_cents + 1, when=INV_DATE)
    found = run(inv, ledger=[other_vendor, other_amount], the_po=po(total=10_000_000))
    assert found == []


# --- PO --------------------------------------------------------------------------------------


def test_missing_po_none_and_not_found() -> None:
    none = run(invoice(po_number=None), no_po=True)
    assert types(none) == [T.MISSING_PO]
    assert none[0].evidence_ids == ["INV-1"]
    assert none[0].message == "No PO referenced"
    absent = run(invoice(po_number="PO-404"), no_po=True)
    assert absent[0].evidence_ids == ["PO-404"]
    assert absent[0].message == "PO PO-404 not found"


def test_wrong_po_object_is_a_caller_error() -> None:
    with pytest.raises(ValueError, match="PO-1 passed for invoice citing PO-2"):
        run(invoice(po_number="PO-2"))


def test_po_closed() -> None:
    assert types(run(invoice(), the_po=po(status="CLOSED"))) == [T.PO_CLOSED]


def test_overbilling_cumulative_with_boundary() -> None:
    inv = invoice()  # $20,000 against a $50,000 PO; allowance = $1,000
    at_limit = entry(subtotal=3_100_000)  # 31,000 + 20,000 = 51,000 -> exactly at allowance
    assert run(inv, ledger=[at_limit]) == []
    over = entry(subtotal=3_100_001)
    found = run(inv, ledger=[over])
    assert types(found) == [T.OVERBILLING]
    assert found[0].evidence_ids == ["LE-1", "PO-1"]
    assert found[0].expected_cents == 5_000_000
    assert found[0].actual_cents == 5_100_001
    assert found[0].variance_bp == 200


def test_overbilling_excludes_exact_duplicate_from_prior() -> None:
    inv = invoice([line(qty=100)])  # bills the full PO
    dup = entry(number="INV-1", subtotal=inv.total_cents, when=INV_DATE)
    assert types(run(inv, ledger=[dup])) == [T.DUPLICATE_EXACT]


def test_overbilling_ignores_other_pos() -> None:
    inv = invoice()
    elsewhere = entry(po_number="PO-9", subtotal=9_000_000)
    assert run(inv, ledger=[elsewhere]) == []


# --- lines -----------------------------------------------------------------------------------


def test_line_price_variance_and_tolerance() -> None:
    # 40 units: PO $500.00 -> expected $20,000; allowance = max($400, $100) = $400 -> $10/unit
    assert run(invoice([line(unit=51_000)])) == []
    found = run(invoice([line(unit=51_001)]))
    assert types(found) == [T.LINE_PRICE_VARIANCE]
    assert found[0].expected_cents == 2_000_000
    assert found[0].actual_cents == 2_040_040


def test_line_checks_skip_missing_or_unknown_sku() -> None:
    assert run(invoice([line(sku=None, unit=60_000)])) == []
    assert run(invoice([line(sku="NOT-ON-PO", qty=40, unit=60_000)])) == []


def test_qty_exceeds_received() -> None:
    partial = [receipt(qty=30, rid="GRN-1"), receipt(qty=5, rid="GRN-2")]
    found = run(invoice(), receipts=partial)
    assert types(found) == [T.QTY_EXCEEDS_RECEIVED]
    assert found[0].evidence_ids == ["GRN-1", "GRN-2", "PO-1"]
    assert "received quantity 35" in found[0].message
    exact = [receipt(qty=40)]
    assert run(invoice(), receipts=exact) == []
    assert types(run(invoice(), receipts=[])) == [T.QTY_EXCEEDS_RECEIVED]


def test_receipts_for_other_pos_are_ignored() -> None:
    other = receipt().model_copy(update={"po_number": "PO-9"})
    assert types(run(invoice(), receipts=[other])) == [T.QTY_EXCEEDS_RECEIVED]


def test_multi_line_invoice() -> None:
    lines = [line(), line(sku="SKU-2", qty=10, unit=20_000)]
    po_lines = [po_line(), po_line(sku="SKU-2", qty=10, unit=20_000, line_no=2)]
    receipts = [receipt(), receipt(sku="SKU-2", qty=10, rid="GRN-2")]
    assert run(invoice(lines), lines=po_lines, receipts=receipts) == []


# --- verdict & ordering ----------------------------------------------------------------------


def test_verdict_mapping() -> None:
    medium = run(invoice(subtotal=1_900_000))
    assert verdict_for(1_900_000, medium, 1_000_000) is Verdict.REVIEW
    high = run(invoice(), the_po=po(status="CLOSED"))
    assert verdict_for(2_000_000, high, 1_000_000) is Verdict.BLOCK
    assert verdict_for(2_000_000, medium + high, 1_000_000) is Verdict.BLOCK


def test_results_sorted_high_first() -> None:
    inv = invoice(subtotal=1_900_000)  # MEDIUM arithmetic
    found = run(inv, the_po=po(status="CLOSED", vendor_id="V0002"))
    assert types(found) == [T.PO_CLOSED, T.VENDOR_MISMATCH, T.ARITHMETIC_MISMATCH]
    assert [d.severity for d in found] == [Severity.HIGH, Severity.HIGH, Severity.MEDIUM]


def test_custom_thresholds_from_settings() -> None:
    strict = Settings(overbill_tolerance_bp=0, overbill_tolerance_abs_cents=0)
    found = run(invoice([line(unit=50_001)]), settings=strict)
    assert types(found) == [T.LINE_PRICE_VARIANCE]
    loose = Settings(high_value_cents=10**12)
    assert run(invoice(po_number=None), settings=loose, no_po=True) == []
