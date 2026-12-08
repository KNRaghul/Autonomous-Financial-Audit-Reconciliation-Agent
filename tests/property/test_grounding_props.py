from hypothesis import assume, given
from hypothesis import strategies as st

from audit_agent.grounding import allowed_amounts, allowed_ids, verify_extraction, verify_report
from audit_agent.seed import ACME_OCR, _money
from audit_agent.state import Evidence, ExtractedInvoice, ReportDraft
from tests.factories import VENDOR, entry, invoice, po, po_line, receipt, run
from tests.unit.test_grounding import ACME_EXTRACTED

INV = invoice()
LEDGER = [entry(subtotal=3_100_001)]
EV = Evidence(
    vendors=[VENDOR],
    vendor=VENDOR,
    po=po(),
    po_lines=[po_line()],
    receipts=[receipt()],
    ledger=LEDGER,
)
FOUND = run(INV, ledger=LEDGER)
AMOUNTS = sorted(allowed_amounts(INV, EV, FOUND))
IDS = allowed_ids(INV, EV, FOUND)
CITED = ["PO-1"]


def _report_errors(narrative: str) -> list[str]:
    draft = ReportDraft(narrative=f"PO-1 review. {narrative}", cited_ids=CITED)
    return verify_report(draft, INV, EV, FOUND, 200)


@given(st.sampled_from(AMOUNTS), st.sampled_from([0, 2]))
def test_allowed_amount_passes_in_any_style(cents: int, style: int) -> None:
    assert _report_errors(f"Amount {_money(cents, style)} noted.") == []


@given(st.integers(min_value=0, max_value=10**10), st.sampled_from([0, 2]))
def test_unknown_amount_fails(cents: int, style: int) -> None:
    assume(cents not in AMOUNTS)
    errors = _report_errors(f"Amount {_money(cents, style)} noted.")
    assert any("is not in the facts" in e for e in errors)


@given(st.sampled_from(["PO", "LE", "GRN", "INV", "XY"]), st.integers(min_value=0, max_value=99999))
def test_unknown_id_fails(prefix: str, number: int) -> None:
    ident = f"{prefix}-{number}"
    assume(ident not in IDS)
    errors = _report_errors(f"See {ident} for details.")
    assert f"narrative: ID {ident!r} is not in the facts" in errors


@given(st.integers(min_value=0, max_value=10**10), st.sampled_from([0, 1, 2]))
def test_extraction_rejects_amount_not_in_text(cents: int, style: int) -> None:
    rendered = _money(cents, style)
    assume(rendered not in ACME_OCR)
    ex = ExtractedInvoice.model_validate({**ACME_EXTRACTED, "total": rendered})
    inv, errors = verify_extraction(ex, ACME_OCR)
    assert inv is None
    assert any(e.startswith("total: ") and "does not appear" in e for e in errors)
