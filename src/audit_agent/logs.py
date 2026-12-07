"""Structured JSON logging to stderr with per-run context.

``run_id`` and ``trace_id`` live in ``ContextVar``s, so they follow each asyncio task and
never leak between concurrent runs.
"""

import json
import logging
import sys
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

LOGGER_NAME = "audit_agent"

run_id_var: ContextVar[str | None] = ContextVar("run_id", default=None)
trace_id_var: ContextVar[str | None] = ContextVar("trace_id", default=None)

_RESERVED = frozenset(vars(logging.makeLogRecord({})).keys()) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            "run_id": run_id_var.get(),
            "trace_id": trace_id_var.get(),
        }
        for key, value in vars(record).items():
            if key not in _RESERVED:
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Attach one JSON stderr handler to the package logger. Safe to call repeatedly."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level.upper())
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_audit_json", False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    handler._audit_json = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    return logger


def _emit(level: int, event: str, fields: Mapping[str, object]) -> None:
    logging.getLogger(LOGGER_NAME).log(level, event, extra=dict(fields))


def log_event(event: str, *, level: int = logging.INFO, **fields: object) -> None:
    _emit(level, event, fields)


@contextmanager
def bind_run(run_id: str, trace_id: str | None = None) -> Iterator[str]:
    """Set run/trace ids for the enclosed block; yields the trace id."""
    tid = trace_id or uuid.uuid4().hex
    run_token = run_id_var.set(run_id)
    trace_token = trace_id_var.set(tid)
    try:
        yield tid
    finally:
        trace_id_var.reset(trace_token)
        run_id_var.reset(run_token)


@contextmanager
def timed(node: str, **fields: object) -> Iterator[None]:
    """Log node_start / node_end (with duration_ms), or node_error if the block raises."""
    _emit(logging.INFO, "node_start", {"node": node, **fields})
    start = time.perf_counter()
    try:
        yield
    except BaseException as exc:
        duration_ms = round((time.perf_counter() - start) * 1000, 3)
        _emit(
            logging.ERROR,
            "node_error",
            {"node": node, "duration_ms": duration_ms, "error_type": type(exc).__name__, **fields},
        )
        raise
    duration_ms = round((time.perf_counter() - start) * 1000, 3)
    _emit(logging.INFO, "node_end", {"node": node, "duration_ms": duration_ms, **fields})
