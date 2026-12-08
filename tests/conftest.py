import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from audit_agent.config import get_settings
from audit_agent.logs import run_id_var, trace_id_var
from audit_agent.seed import seed


@pytest.fixture(autouse=True)
def _reset_state() -> Iterator[None]:
    get_settings.cache_clear()
    run_token = run_id_var.set(None)
    trace_token = trace_id_var.set(None)
    yield
    trace_id_var.reset(trace_token)
    run_id_var.reset(run_token)
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def seeded_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One seeded ledger DB + invoices + manifest per test session. Treat as read-only."""
    out = tmp_path_factory.mktemp("seeded")
    seed(out / "ledger.db", out)
    return out


@pytest.fixture
def ledger_db(seeded_dir: Path, tmp_path: Path) -> Path:
    """A private, writable copy of the seeded ledger DB."""
    db = tmp_path / "ledger.db"
    shutil.copyfile(seeded_dir / "ledger.db", db)
    return db
