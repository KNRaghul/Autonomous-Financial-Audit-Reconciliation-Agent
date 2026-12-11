"""Shutdown never loses or corrupts a run: a stopped audit stays checkpointed and continues later.

(a) and (b) run the real ``audit-agent serve`` process and send it SIGTERM; (c) cancels a run in
process during its model call, which is what the server's grace timeout does to in-flight audits."""

import asyncio
import signal
import socket
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from audit_agent.config import Settings
from audit_agent.graph import Deps, audit_status, start_audit
from audit_agent.llm import LLMResult, Message
from tests.graphkit import BAD_DRAFT, first, make_deps, raw_for, truth_for
from tests.scripted import ScriptedLLM
from tests.servekit import events, free_port, serve

# uvicorn finishes its graceful shutdown, then re-raises the signal so the exit status reports it.
STOPPED_BY_SIGTERM = -signal.SIGTERM


@contextmanager
def _hanging_llm() -> Iterator[tuple[str, threading.Event]]:
    """Accepts connections and never answers: a model call that is still running."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    accepted = threading.Event()
    held: list[socket.socket] = []

    def loop() -> None:
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            held.append(conn)
            accepted.set()

    threading.Thread(target=loop, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.getsockname()[1]}", accepted
    finally:
        server.close()
        for conn in held:
            conn.close()


def _env(ledger_db: Path, tmp_path: Path, ollama_url: str) -> dict[str, str]:
    return {
        "AUDIT_DB_PATH": str(ledger_db),
        "AUDIT_CHECKPOINT_PATH": str(tmp_path / "cp.db"),
        "AUDIT_OLLAMA_URL": ollama_url,
        "AUDIT_PRIVACY_BACKEND": "local",
        "AUDIT_SHUTDOWN_GRACE_S": "2",
    }


def test_idle_server_stops_cleanly_on_sigterm(ledger_db: Path, tmp_path: Path) -> None:
    closed = f"http://127.0.0.1:{free_port()}"  # nothing listens: the LLM check must fail
    with serve(_env(ledger_db, tmp_path, closed)) as (proc, base):
        health = httpx.get(f"{base}/health", timeout=10)
        assert health.status_code == 503
        assert health.json()["failing"] == ["llm"]
        proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate(timeout=15)
    assert proc.returncode == STOPPED_BY_SIGTERM
    names = [e["event"] for e in events(stderr)]
    assert names[0] == "api_start"
    assert names[-1] == "api_stop"
    assert "http_request" in names


def test_sigterm_during_an_audit_leaves_it_resumable(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "clean")
    raw = raw_for(seeded_dir, entry)
    outcome: dict[str, Any] = {}

    with _hanging_llm() as (url, accepted), serve(_env(ledger_db, tmp_path, url)) as (proc, base):

        def post() -> None:
            body = {"source_id": raw.source_id, "ocr_text": raw.ocr_text, "run_id": "sd-1"}
            try:
                outcome["response"] = httpx.post(f"{base}/audit/start", json=body, timeout=60)
            except httpx.HTTPError as exc:
                outcome["error"] = exc

        client = threading.Thread(target=post)
        client.start()
        assert accepted.wait(timeout=30), "the audit never reached the model call"
        started = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate(timeout=30)
        client.join(timeout=30)
        stopped_after = time.monotonic() - started

    assert proc.returncode == STOPPED_BY_SIGTERM
    assert stopped_after < 15  # grace (2 s) then the in-flight audit is cancelled
    assert "response" not in outcome or outcome["response"].status_code >= 500
    assert events(stderr)[-1]["event"] == "api_stop"

    settings = Settings(checkpoint_path=tmp_path / "cp.db", db_path=ledger_db)
    status = asyncio.run(audit_status("sd-1", deps=Deps.from_settings(settings)))
    assert status.state == "incomplete"
    assert status.record is None


class StopAtReport:
    """Answers the extraction, then hangs in the report call until the task is cancelled."""

    def __init__(self, extraction: dict[str, Any]) -> None:
        self.inner = ScriptedLLM([extraction])
        self.in_report = asyncio.Event()

    async def chat_json(self, messages: Sequence[Message], schema: dict[str, Any]) -> LLMResult:
        if self.inner.requests:
            self.in_report.set()
            await asyncio.Event().wait()
        return await self.inner.chat_json(messages, schema)


async def test_cancelled_run_continues_without_repeating_finished_steps(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "overbilling")
    raw = raw_for(seeded_dir, entry)
    settings = Settings(max_report_retries=0)
    hanging = StopAtReport(truth_for(seeded_dir, entry))
    deps, _ = make_deps(ledger_db, tmp_path / "cp.db", hanging, settings=settings)
    task = asyncio.create_task(start_audit(raw, deps=deps, run_id="sd-2"))
    await hanging.in_report.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    stopped = await audit_status("sd-2", deps=deps)
    assert stopped.state == "incomplete"
    assert stopped.verdict is not None  # extract, gather and reconcile were checkpointed

    report_only = ScriptedLLM([BAD_DRAFT])  # no extraction response: a repeat would fail
    deps2, factory = make_deps(ledger_db, tmp_path / "cp.db", report_only, settings=settings)
    resumed = await start_audit(raw, deps=deps2, run_id="sd-2")
    assert resumed.state == "awaiting_review"
    assert len(report_only.requests) == 1
    assert factory.opened == []  # evidence was not fetched again
    assert resumed.verdict == stopped.verdict
