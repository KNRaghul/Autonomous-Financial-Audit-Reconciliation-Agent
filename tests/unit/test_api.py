import asyncio
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from audit_agent.api import create_app, probe_llm
from audit_agent.config import Settings
from audit_agent.graph import Deps
from audit_agent.llm import LLM, LLMResult, Message
from tests.graphkit import BAD_DRAFT, SqlGuardFactory, first, make_deps, raw_for, truth_for
from tests.scripted import ScriptedLLM

ONE_SHOT = Settings(max_report_retries=0, max_extract_retries=0)
TAGS = {"models": [{"name": "qwen3:4b", "digest": "359d7dd4bcda0123"}]}


def _ollama_up(_: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=TAGS)


def _client(deps: Deps, probe: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    app = create_app(deps, probe_transport=probe or httpx.MockTransport(_ollama_up))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api")


def _start_body(seeded_dir: Path, entry: dict[str, Any], run_id: str) -> dict[str, Any]:
    raw = raw_for(seeded_dir, entry)
    return {"source_id": raw.source_id, "ocr_text": raw.ocr_text, "run_id": run_id}


def _setup(
    seeded_dir: Path,
    ledger_db: Path,
    tmp_path: Path,
    category: str,
    llm: LLM | None = None,
    settings: Settings = ONE_SHOT,
) -> tuple[Deps, SqlGuardFactory, dict[str, Any]]:
    entry = first(seeded_dir, category)
    llm = llm or ScriptedLLM([truth_for(seeded_dir, entry), BAD_DRAFT])
    deps, factory = make_deps(ledger_db, tmp_path / "cp.db", llm, settings=settings)
    return deps, factory, entry


# --- audit flow -------------------------------------------------------------------------------


async def test_start_status_resume_flow(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="audit_agent")
    deps, _, entry = _setup(seeded_dir, ledger_db, tmp_path, "overbilling")
    async with _client(deps) as c:
        r = await c.post("/audit/start", json=_start_body(seeded_dir, entry, "api-1"))
        assert r.status_code == 200
        body = r.json()
        assert (body["state"], body["verdict"]) == ("awaiting_review", "BLOCK")
        assert body["review"]["allowed_actions"] == ["approve", "reject"]
        assert (await c.get("/audit/api-1/status")).json() == body
        decision = {"action": "reject", "reviewer": "ana", "comment": "no"}
        r = await c.post("/audit/api-1/resume", json=decision)
        assert r.status_code == 200
        assert r.json()["state"] == "completed"
        assert r.json()["record"]["action"] == "reject"
        r = await c.post("/audit/api-1/resume", json=decision)
        assert r.status_code == 409
        assert "is completed, not awaiting review" in r.json()["detail"]
    requests = [vars(x) for x in caplog.records if x.getMessage() == "http_request"]
    assert [(x["method"], x["path"], x["status"]) for x in requests] == [
        ("POST", "/audit/start", 200),
        ("GET", "/audit/api-1/status", 200),
        ("POST", "/audit/api-1/resume", 200),
        ("POST", "/audit/api-1/resume", 409),
    ]
    assert all(x["duration_ms"] >= 0 for x in requests)


async def test_generated_run_id_and_auto_approval(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    deps, _, entry = _setup(seeded_dir, ledger_db, tmp_path, "clean")
    body = _start_body(seeded_dir, entry, "x")
    del body["run_id"]
    async with _client(deps) as c:
        r = await c.post("/audit/start", json=body)
    assert r.status_code == 200
    assert len(r.json()["run_id"]) == 32
    assert r.json()["record"]["action"] == "auto_approve"


async def test_errors_map_to_status_codes(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    deps, _, entry = _setup(seeded_dir, ledger_db, tmp_path, "overbilling")
    good = _start_body(seeded_dir, entry, "api-2")
    async with _client(deps) as c:
        assert (await c.get("/audit/ghost/status")).status_code == 404
        r = await c.post("/audit/ghost/resume", json={"action": "approve", "reviewer": "x"})
        assert r.status_code == 404
        for bad in (
            {**good, "source_id": "../etc/passwd"},
            {**good, "source_id": "x" * 65},
            {**good, "run_id": "a b"},
            {**good, "ocr_text": ""},
            {**good, "verdict": "PASS"},
        ):
            assert (await c.post("/audit/start", json=bad)).status_code == 422, bad
        assert (await c.post("/audit/start", json=good)).status_code == 200
        conflict = await c.post("/audit/start", json={**good, "ocr_text": "other"})
        assert conflict.status_code == 409
        assert "already exists for a different invoice" in conflict.json()["detail"]
        for decision in (
            {"action": "auto_approve", "reviewer": "x"},
            {"action": "approve", "reviewer": ""},
            {"action": "approve", "reviewer": "x", "verdict": "PASS"},
        ):
            r = await c.post("/audit/api-2/resume", json=decision)
            assert r.status_code == 422, decision
        assert (await c.get("/audit/api-2/status")).json()["state"] == "awaiting_review"
        assert (await c.get("/audit/bad%20id/status")).status_code == 422


async def test_unexpected_failure_returns_500_and_retry_continues(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    deps, factory, entry = _setup(seeded_dir, ledger_db, tmp_path, "clean")
    factory.fail_writes = True
    body = _start_body(seeded_dir, entry, "api-3")
    async with _client(deps) as c:
        r = await c.post("/audit/start", json=body)
        assert r.status_code == 500
        assert r.json() == {"detail": "audit failed: ExceptionGroup", "run_id": "api-3"}
        assert (await c.get("/audit/api-3/status")).json()["state"] == "incomplete"
        factory.fail_writes = False
        r = await c.post("/audit/start", json=body)
        assert r.status_code == 200
        assert r.json()["state"] == "completed"


class GatedLLM:
    """Blocks inside the model call until released, so a request stays in flight."""

    def __init__(self, inner: ScriptedLLM) -> None:
        self.inner = inner
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def chat_json(self, messages: Sequence[Message], schema: dict[str, Any]) -> LLMResult:
        self.entered.set()
        await self.release.wait()
        return await self.inner.chat_json(messages, schema)


async def test_concurrent_requests_for_one_run_get_409(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    entry = first(seeded_dir, "clean")
    llm = GatedLLM(ScriptedLLM([truth_for(seeded_dir, entry)]))
    deps, _, _ = _setup(seeded_dir, ledger_db, tmp_path, "clean", llm=llm)
    body = _start_body(seeded_dir, entry, "api-4")
    async with _client(deps) as c:
        first_request = asyncio.create_task(c.post("/audit/start", json=body))
        await llm.entered.wait()
        second = await c.post("/audit/start", json=body)
        assert second.status_code == 409
        assert second.json()["detail"] == "run 'api-4' is already being processed"
        busy_resume = await c.post(
            "/audit/api-4/resume", json={"action": "approve", "reviewer": "x"}
        )
        assert busy_resume.status_code == 409
        llm.release.set()
        done = await first_request
        assert done.status_code == 200
        assert done.json()["state"] == "completed"
        again = await c.post("/audit/start", json=body)  # the claim was released
        assert again.status_code == 200


# --- auth -------------------------------------------------------------------------------------


async def test_bearer_token_required_when_configured(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path
) -> None:
    settings = ONE_SHOT.model_copy(update={"api_token": SecretStr("s3cret")})
    deps, _, entry = _setup(seeded_dir, ledger_db, tmp_path, "clean", settings=settings)
    body = _start_body(seeded_dir, entry, "api-5")
    async with _client(deps) as c:
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "s3cret"}):
            r = await c.post("/audit/start", json=body, headers=headers)
            assert r.status_code == 401, headers
            assert r.headers["www-authenticate"] == "Bearer"
        assert (await c.get("/audit/api-5/status")).status_code == 401
        assert (await c.get("/health")).status_code == 200  # health stays open
        ok = {"Authorization": "Bearer s3cret"}
        r = await c.post("/audit/start", json=body, headers=ok)
        assert r.status_code == 200
        assert (await c.get("/audit/api-5/status", headers=ok)).status_code == 200


# --- health -----------------------------------------------------------------------------------


async def test_health_ok_and_degraded(seeded_dir: Path, ledger_db: Path, tmp_path: Path) -> None:
    deps, _, _ = _setup(seeded_dir, ledger_db, tmp_path, "clean")
    async with _client(deps) as c:
        r = await c.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "failing": [],
        "model": "qwen3:4b",
        "backend": "ollama",
        "checks": {
            "ledger_db": {"ok": True, "detail": "present"},
            "llm": {"ok": True, "detail": "qwen3:4b 359d7dd4bcda"},
        },
    }

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    missing_db = deps.settings.model_copy(update={"db_path": tmp_path / "nope.db"})
    broken = Deps(
        settings=missing_db,
        llm=deps.llm,
        sql_guard=deps.sql_guard,
        tokenizer=deps.tokenizer,
        rag=deps.rag,
    )
    async with _client(broken, httpx.MockTransport(down)) as c:
        r = await c.get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "degraded"
    assert r.json()["failing"] == ["ledger_db", "llm"]
    assert r.json()["checks"]["llm"]["detail"] == "ollama unreachable: ConnectError: refused"


@pytest.mark.parametrize(
    ("settings", "payload", "ok", "detail"),
    [
        (Settings(model="other"), TAGS, False, "model 'other' is not served by ollama"),
        (
            Settings(model="llama3"),
            {"models": [{"name": "llama3:latest", "digest": "abc"}]},
            True,
            "llama3 abc",
        ),
        (Settings(), {"unexpected": []}, False, "ollama unreachable: KeyError: 'models'"),
        (Settings(), ["not", "a", "dict"], False, "ollama unreachable: TypeError"),
        (
            Settings(llm_backend="openai", openai_api_key=SecretStr("k")),
            {"data": [{"id": "qwen3:4b"}]},
            True,
            "qwen3:4b",
        ),
    ],
)
async def test_probe_llm(settings: Settings, payload: object, ok: bool, detail: str) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=payload)

    result = await probe_llm(settings, httpx.MockTransport(handler))
    assert result[0] is ok
    assert result[1].startswith(detail)
    if settings.llm_backend == "openai":
        assert str(seen[0].url) == "http://localhost:11434/v1/models"
        assert seen[0].headers["authorization"] == "Bearer k"
    else:
        assert seen[0].url.path == "/api/tags"


async def test_lifespan_logs_start_and_stop(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="audit_agent")
    deps, _, _ = _setup(seeded_dir, ledger_db, tmp_path, "clean")
    app = create_app(deps)
    async with app.router.lifespan_context(app):
        pass
    events = [r.getMessage() for r in caplog.records]
    assert events == ["api_start", "api_stop"]
    assert json.loads(json.dumps(vars(caplog.records[1])["busy_runs"])) == []
