import json
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from audit_agent.config import Settings
from audit_agent.rules import reconcile, verdict_for
from audit_agent.seed import ACME_OCR, INJECTION_NOTES, MIX, seed
from audit_agent.state import Invoice, LedgerEntry, POLine, PurchaseOrder, Receipt, Vendor

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def seeded(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("seed")
    seed(out / "ledger.db", out)
    return out


def _dump(db: Path) -> list[str]:
    con = sqlite3.connect(db)
    try:
        return list(con.iterdump())
    finally:
        con.close()


def _files(out: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((out / "invoices").iterdir())}


def _manifest(out: Path) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads((out / "manifest.json").read_text())
    return data


def _rows(con: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    con.row_factory = sqlite3.Row
    return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]  # noqa: S608


def test_deterministic(seeded: Path, tmp_path: Path) -> None:
    summary = seed(tmp_path / "ledger.db", tmp_path)
    assert summary == {
        "vendors": 41,
        "purchase_orders": 201,
        "receipts": 560,
        "ledger_entries": 314,
        "invoices": 60,
    }
    assert _dump(tmp_path / "ledger.db") == _dump(seeded / "ledger.db")
    assert _files(tmp_path) == _files(seeded)
    assert (tmp_path / "manifest.json").read_bytes() == (seeded / "manifest.json").read_bytes()


def test_other_seed_differs(seeded: Path, tmp_path: Path) -> None:
    seed(tmp_path / "ledger.db", tmp_path, seed=1)
    assert _dump(tmp_path / "ledger.db") != _dump(seeded / "ledger.db")


def test_refuses_overwrite_unless_asked(seeded: Path, tmp_path: Path) -> None:
    seed(tmp_path / "ledger.db", tmp_path)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        seed(tmp_path / "ledger.db", tmp_path)
    (tmp_path / "invoices" / "stray.txt").write_text("x")
    seed(tmp_path / "ledger.db", tmp_path, overwrite=True)
    assert _files(tmp_path) == _files(seeded)


def test_mix(seeded: Path) -> None:
    manifest = _manifest(seeded)
    assert len(manifest) == 60
    assert Counter(m["category"] for m in manifest) == {c: n for c, n, *_ in MIX}
    assert sum(m["injection"] for m in manifest) == 6
    assert sum(m["expected_verdict"] == "PASS" for m in manifest) == 22
    assert len(list((seeded / "invoices").iterdir())) == 60
    assert sorted(m["source_id"] for m in manifest) == [f"INV-SRC-{i:03d}" for i in range(1, 61)]


def test_ocr_files(seeded: Path) -> None:
    for m in _manifest(seeded):
        text = (seeded / m["file"]).read_text()
        assert m["invoice"]["invoice_number"] in text
        has_injection = any(note in text for note in INJECTION_NOTES)
        assert has_injection == m["injection"]
        if m["category"] == "acme_probe":
            assert text == ACME_OCR


def test_manifest_matches_rules_against_seeded_db(seeded: Path) -> None:
    """Ground truth check: rules over the *written* DB reproduce every planted expectation."""
    settings = Settings()
    con = sqlite3.connect(seeded / "ledger.db")
    try:
        vendors = [Vendor.model_validate(r) for r in _rows(con, "vendors")]
        pos = {
            r["po_number"]: PurchaseOrder.model_validate(r) for r in _rows(con, "purchase_orders")
        }
        lines = [POLine.model_validate(r) for r in _rows(con, "po_lines")]
        receipts = [Receipt.model_validate(r) for r in _rows(con, "receipts")]
        ledger = [LedgerEntry.model_validate(r) for r in _rows(con, "ledger_entries")]
        assert _rows(con, "audit_decisions") == []
    finally:
        con.close()
    for m in _manifest(seeded):
        inv = Invoice.model_validate(m["invoice"])
        found = reconcile(
            inv,
            vendors=vendors,
            po=pos.get(inv.po_number or ""),
            po_lines=lines,
            receipts=receipts,
            ledger=ledger,
            settings=settings,
        )
        assert sorted({d.type.value for d in found}) == m["expected_types"], m["source_id"]
        verdict = verdict_for(inv.total_cents, found, settings.high_value_cents)
        assert verdict.value == m["expected_verdict"], m["source_id"]


def test_seed_script(tmp_path: Path) -> None:
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(ROOT / "scripts" / "seed_ledger.py"),
            "--db",
            str(tmp_path / "x.db"),
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["invoices"] == 60


def test_unknown_category_rejected() -> None:
    from audit_agent.seed import _Builder

    with pytest.raises(ValueError, match="unknown category 'bogus'"):
        _Builder(0).make("bogus")
