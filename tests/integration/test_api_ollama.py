"""The real ``audit-agent serve`` process with real qwen3:4b, stdio sql_guard, privacy_handoff
and a bearer token: start -> awaiting_review -> resume -> completed over HTTP."""

from pathlib import Path

import httpx
import pytest

from tests.graphkit import manifest, raw_for
from tests.servekit import serve

pytestmark = pytest.mark.integration

TOKEN = "it-token"  # noqa: S105 - test credential for a throwaway local server


def test_http_audit_flow(seeded_dir: Path, ledger_db: Path, tmp_path: Path) -> None:
    entries = [m for m in manifest(seeded_dir) if m["category"] == "overbilling"]
    entry = min(entries, key=lambda m: (not raw_for(seeded_dir, m).ocr_text.startswith("==="),))
    raw = raw_for(seeded_dir, entry)
    env = {
        "AUDIT_DB_PATH": str(ledger_db),
        "AUDIT_CHECKPOINT_PATH": str(tmp_path / "cp.db"),
        "AUDIT_HANDOFF_DB_PATH": str(tmp_path / "handoff.db"),
        "AUDIT_API_TOKEN": TOKEN,
    }
    auth = {"Authorization": f"Bearer {TOKEN}"}
    with serve(env) as (_, base), httpx.Client(base_url=base, timeout=900) as c:
        health = c.get("/health")
        assert health.status_code == 200, health.json()
        body = {"source_id": raw.source_id, "ocr_text": raw.ocr_text, "run_id": "it-api"}
        assert c.post("/audit/start", json=body).status_code == 401
        started = c.post("/audit/start", json=body, headers=auth)
        assert started.status_code == 200, started.text
        assert started.json()["state"] == "awaiting_review"
        assert started.json()["verdict"] == entry["expected_verdict"]
        assert c.get("/audit/it-api/status", headers=auth).json() == started.json()
        decision = {"action": "reject", "reviewer": "it", "comment": "overbilled"}
        done = c.post("/audit/it-api/resume", json=decision, headers=auth)
        assert done.status_code == 200, done.text
        assert done.json()["state"] == "completed"
        assert done.json()["record"]["action"] == "reject"
