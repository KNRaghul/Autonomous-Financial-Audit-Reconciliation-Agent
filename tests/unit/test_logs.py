import asyncio
import json
import logging
from typing import Any

import pytest

from audit_agent.logs import (
    LOGGER_NAME,
    JsonFormatter,
    bind_run,
    configure_logging,
    log_event,
    run_id_var,
    timed,
    trace_id_var,
)


def _records(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    err = capsys.readouterr().err
    return [json.loads(line) for line in err.splitlines() if line.strip()]


def test_json_shape(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("DEBUG")
    log_event("hello", tool_calls=3, model="qwen3:4b")
    (rec,) = _records(capsys)
    assert rec["event"] == "hello"
    assert rec["level"] == "INFO"
    assert rec["logger"] == LOGGER_NAME
    assert rec["tool_calls"] == 3
    assert rec["model"] == "qwen3:4b"
    assert rec["run_id"] is None
    assert rec["trace_id"] is None
    assert rec["ts"].endswith("+00:00")


def test_bind_run_sets_and_resets(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    with bind_run("run-1", trace_id="t-1") as tid:
        assert tid == "t-1"
        log_event("inside")
    log_event("outside")
    inside, outside = _records(capsys)
    assert inside["run_id"] == "run-1"
    assert inside["trace_id"] == "t-1"
    assert outside["run_id"] is None
    assert outside["trace_id"] is None


def test_bind_run_generates_trace_id() -> None:
    with bind_run("r") as tid:
        assert len(tid) == 32
        assert trace_id_var.get() == tid


async def test_context_isolated_across_tasks(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()

    async def worker(name: str) -> None:
        with bind_run(name):
            await asyncio.sleep(0.01)
            log_event("work", who=name)

    await asyncio.gather(*(worker(f"run-{i}") for i in range(5)))
    recs = _records(capsys)
    assert len(recs) == 5
    assert all(r["run_id"] == r["who"] for r in recs)
    assert run_id_var.get() is None


def test_timed_success(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    with timed("extract", attempt=1):
        pass
    start, end = _records(capsys)
    assert start["event"] == "node_start"
    assert start["node"] == "extract"
    assert end["event"] == "node_end"
    assert end["attempt"] == 1
    assert isinstance(end["duration_ms"], float)
    assert end["duration_ms"] >= 0


def test_timed_error(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    with pytest.raises(ValueError, match="boom"), timed("reconcile"):
        raise ValueError("boom")
    start, err = _records(capsys)
    assert start["event"] == "node_start"
    assert err["event"] == "node_error"
    assert err["level"] == "ERROR"
    assert err["error_type"] == "ValueError"
    assert "duration_ms" in err


def test_configure_idempotent(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    configure_logging()
    logger = configure_logging("warning")
    json_handlers = [h for h in logger.handlers if getattr(h, "_audit_json", False)]
    assert len(json_handlers) == 1
    assert logger.level == logging.WARNING
    log_event("dropped")
    log_event("kept", level=logging.WARNING)
    recs = _records(capsys)
    assert [r["event"] for r in recs] == ["kept"]


def test_exception_info_serialised() -> None:
    try:
        raise RuntimeError("bad")
    except RuntimeError:
        import sys

        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "oops", None, sys.exc_info())
    out = json.loads(JsonFormatter().format(record))
    assert "RuntimeError: bad" in out["exc"]


def test_non_json_values_stringified() -> None:
    record = logging.makeLogRecord({"msg": "m", "obj": object()})
    out = json.loads(JsonFormatter().format(record))
    assert out["obj"].startswith("<object object")
