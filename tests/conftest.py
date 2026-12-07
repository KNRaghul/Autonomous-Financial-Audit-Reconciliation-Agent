from collections.abc import Iterator

import pytest

from audit_agent.config import get_settings
from audit_agent.logs import run_id_var, trace_id_var


@pytest.fixture(autouse=True)
def _reset_state() -> Iterator[None]:
    get_settings.cache_clear()
    run_token = run_id_var.set(None)
    trace_token = trace_id_var.set(None)
    yield
    trace_id_var.reset(trace_token)
    run_id_var.reset(run_token)
    get_settings.cache_clear()
