from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st

from audit_agent.rules import (
    duplicate_key,
    exceeds_tolerance,
    format_cents,
    parse_money_to_cents,
    variance,
)
from audit_agent.seed import _money
from audit_agent.state import Discrepancy, LedgerEntry, Receipt
from tests.factories import INV_DATE, entry, invoice, line, receipt, run

cents = st.integers(min_value=0, max_value=10**13)
positive = st.integers(min_value=1, max_value=10**13)
bp = st.integers(min_value=0, max_value=10_000)


@given(cents)
def test_format_parse_roundtrip(c: int) -> None:
    assert parse_money_to_cents(format_cents(c)) == c


@given(cents, st.integers(min_value=0, max_value=2))
def test_every_ocr_money_style_parses(c: int, style: int) -> None:
    assert parse_money_to_cents(_money(c, style)) == c


@given(cents, cents)
def test_variance_cents_antisymmetric(a: int, b: int) -> None:
    assert variance(a, b)[0] == -variance(b, a)[0]


@given(positive, cents)
def test_variance_bp_sign_matches_diff(expected: int, actual: int) -> None:
    diff, vbp = variance(expected, actual)
    assert vbp is not None
    if diff > 0:
        assert vbp >= 0
    elif diff < 0:
        assert vbp <= 0
    else:
        assert vbp == 0


@given(cents, cents, st.integers(min_value=0, max_value=10**9), bp, cents)
def test_tolerance_monotonic(expected: int, actual: int, extra: int, tol: int, floor: int) -> None:
    if exceeds_tolerance(expected, actual, tol, floor):
        assert exceeds_tolerance(expected, actual + extra, tol, floor)


@given(cents, bp, cents)
def test_never_flags_at_or_below_expected(expected: int, tol: int, floor: int) -> None:
    assert not exceeds_tolerance(expected, expected, tol, floor)


_alnum = st.text(alphabet="ABCDEFGHJKLMNPQRSTUVWXYZ0123456789", min_size=1, max_size=12)


@given(_alnum, st.lists(st.sampled_from(["-", " ", "/", ".", "_"]), max_size=12), cents)
def test_duplicate_key_ignores_case_and_punctuation(raw: str, seps: list[str], total: int) -> None:
    chars = list(raw.lower())
    for i, sep in enumerate(seps):
        chars.insert(i % (len(chars) + 1), sep)
    assert duplicate_key("V1", "".join(chars), total) == duplicate_key("V1", raw, total)


def _ledger() -> list[LedgerEntry]:
    total = invoice().total_cents
    return [
        entry("LE-1", number="INV-1", subtotal=total, when=INV_DATE),
        entry("LE-2", subtotal=total, when=INV_DATE - timedelta(days=3)),
        entry("LE-3", subtotal=total, when=INV_DATE + timedelta(days=9)),
        entry("LE-4", subtotal=500_000, when=INV_DATE - timedelta(days=90)),
        entry("LE-5", vendor_id="V0002", subtotal=total, when=INV_DATE),
    ]


_RECEIPTS = [receipt(qty=20, rid="GRN-1"), receipt(qty=0, rid="GRN-2")]
_EXPECTED = run(invoice(), ledger=_ledger(), receipts=_RECEIPTS)


def test_order_baseline_is_non_trivial() -> None:
    assert sorted(d.type.value for d in _EXPECTED) == [
        "DUPLICATE_EXACT",
        "DUPLICATE_NEAR",
        "DUPLICATE_NEAR",
        "OVERBILLING",
        "QTY_EXCEEDS_RECEIVED",
    ]


@given(st.permutations(_ledger()), st.permutations(_RECEIPTS))
def test_reconcile_order_independent(ledger: list[LedgerEntry], receipts: list[Receipt]) -> None:
    assert run(invoice(), ledger=list(ledger), receipts=list(receipts)) == _EXPECTED


def _money_fields_are_int(found: list[Discrepancy]) -> bool:
    for d in found:
        for value in (d.expected_cents, d.actual_cents, d.variance_cents, d.variance_bp):
            if value is not None and type(value) is not int:
                return False
    return True


@given(
    st.integers(min_value=1, max_value=500),
    st.integers(min_value=0, max_value=10**8),
    st.integers(min_value=0, max_value=10**8),
    st.integers(min_value=0, max_value=10**9),
)
def test_outputs_are_integer_money(qty: int, unit: int, adjust: int, prior: int) -> None:
    inv = invoice([line(qty=qty, unit=unit)], total_adjust=adjust)
    found = run(inv, ledger=[entry(subtotal=prior)], receipts=[receipt(qty=qty // 2)])
    assert _money_fields_are_int(found)
