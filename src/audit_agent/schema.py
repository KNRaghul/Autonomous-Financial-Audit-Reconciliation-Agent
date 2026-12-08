"""SQLite schema for the PO / ledger database, shared by ``seed`` and ``sql_guard``."""

SCHEMA_SQL = """
CREATE TABLE vendors (
    vendor_id TEXT PRIMARY KEY, name TEXT NOT NULL, tax_id TEXT NOT NULL UNIQUE,
    bank_account TEXT NOT NULL, contact_email TEXT NOT NULL, status TEXT NOT NULL
);
CREATE TABLE purchase_orders (
    po_number TEXT PRIMARY KEY, vendor_id TEXT NOT NULL REFERENCES vendors(vendor_id),
    status TEXT NOT NULL CHECK (status IN ('OPEN', 'CLOSED')),
    total_cents INTEGER NOT NULL CHECK (total_cents >= 0), currency TEXT NOT NULL,
    created_date TEXT NOT NULL
);
CREATE TABLE po_lines (
    po_number TEXT NOT NULL REFERENCES purchase_orders(po_number), line_no INTEGER NOT NULL,
    sku TEXT NOT NULL, description TEXT NOT NULL, quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_cents INTEGER NOT NULL CHECK (unit_price_cents >= 0),
    PRIMARY KEY (po_number, line_no)
);
CREATE TABLE receipts (
    receipt_id TEXT PRIMARY KEY, po_number TEXT NOT NULL REFERENCES purchase_orders(po_number),
    sku TEXT NOT NULL, quantity_received INTEGER NOT NULL CHECK (quantity_received >= 0),
    received_date TEXT NOT NULL
);
CREATE TABLE ledger_entries (
    entry_id TEXT PRIMARY KEY, vendor_id TEXT NOT NULL REFERENCES vendors(vendor_id),
    invoice_number TEXT NOT NULL, invoice_key TEXT NOT NULL, po_number TEXT,
    invoice_date TEXT NOT NULL, subtotal_cents INTEGER NOT NULL, total_cents INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('POSTED', 'PAID'))
);
CREATE TABLE audit_decisions (
    decision_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL UNIQUE, invoice_number TEXT NOT NULL,
    vendor_id TEXT, verdict TEXT NOT NULL, action TEXT NOT NULL, reviewer TEXT NOT NULL,
    comment TEXT NOT NULL, decided_at TEXT NOT NULL, report_json TEXT NOT NULL
);
CREATE INDEX ix_po_lines_po ON po_lines(po_number);
CREATE INDEX ix_receipts_po ON receipts(po_number);
CREATE INDEX ix_ledger_vendor ON ledger_entries(vendor_id);
CREATE INDEX ix_ledger_key ON ledger_entries(invoice_key);
CREATE INDEX ix_ledger_po ON ledger_entries(po_number);
"""
