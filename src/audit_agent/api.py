"""HTTP API over the audit graph.

    POST /audit/start               {source_id, ocr_text, run_id?}  -> RunStatus
    POST /audit/{run_id}/resume     HumanDecision                   -> RunStatus
    GET  /audit/{run_id}/status                                     -> RunStatus
    GET  /health                    ledger DB + LLM backend check (503 names what failed)

- ``/audit/start`` is synchronous: it returns when the run pauses for review or completes.
- When ``AUDIT_API_TOKEN`` is set, ``/audit/*`` needs ``Authorization: Bearer <token>``.
- One request per run at a time: a second concurrent request for the same run gets 409.
- An unexpected failure returns 500 with the run id; the checkpoint keeps the run, and posting
  ``/audit/start`` again with the same run id continues it.
"""

import hmac
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from audit_agent.config import Settings
from audit_agent.graph import (
    Deps,
    RunNotFoundError,
    RunStateError,
    audit_status,
    resume_audit,
    start_audit,
)
from audit_agent.logs import log_event
from audit_agent.mcp_servers.sql_guard import ID_PATTERN
from audit_agent.state import HumanDecision, RawInvoice, RunStatus

RunId = Annotated[str, Field(pattern=ID_PATTERN)]


class StartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: RunId
    ocr_text: str = Field(min_length=1, max_length=100_000)
    run_id: RunId | None = None


async def probe_llm(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> tuple[bool, str]:
    """Is the configured backend up, and does it serve the configured model?"""
    if settings.llm_backend == "ollama":
        url, key = f"{settings.ollama_url.rstrip('/')}/api/tags", "models"
    else:
        url, key = f"{settings.openai_base_url.rstrip('/')}/models", "data"
    headers = {}
    if settings.llm_backend == "openai" and settings.openai_api_key is not None:
        headers["Authorization"] = f"Bearer {settings.openai_api_key.get_secret_value()}"
    try:
        async with httpx.AsyncClient(timeout=5.0, transport=transport) as http:
            resp = await http.get(url, headers=headers)
            resp.raise_for_status()
            models = {m.get("name") or m.get("id"): m for m in resp.json()[key]}
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return False, f"{settings.llm_backend} unreachable: {type(exc).__name__}: {exc}"[:300]
    found = models.get(settings.model) or models.get(f"{settings.model}:latest")
    if found is None:
        return False, f"model {settings.model!r} is not served by {settings.llm_backend}"
    digest = str(found.get("digest", ""))[:12]
    return True, f"{settings.model} {digest}".strip()


def create_app(deps: Deps, *, probe_transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    settings = deps.settings
    busy: set[str] = set()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        log_event("api_start", model=settings.model, backend=settings.llm_backend)
        yield
        log_event("api_stop", busy_runs=sorted(busy))

    app = FastAPI(title="audit-agent", lifespan=lifespan)

    @app.middleware("http")
    async def log_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        log_event(
            "http_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round((time.perf_counter() - start) * 1000, 3),
        )
        return response

    def require_token(authorization: Annotated[str | None, Header()] = None) -> None:
        if settings.api_token is None:
            return
        expected = f"Bearer {settings.api_token.get_secret_value()}".encode()
        if authorization is None or not hmac.compare_digest(authorization.encode(), expected):
            raise HTTPException(
                401, "missing or invalid bearer token", {"WWW-Authenticate": "Bearer"}
            )

    @contextmanager
    def claim(run_id: str) -> Iterator[None]:
        # Single event loop: the check and the add cannot interleave with another request.
        if run_id in busy:
            raise HTTPException(409, f"run {run_id!r} is already being processed")
        busy.add(run_id)
        try:
            yield
        finally:
            busy.discard(run_id)

    async def guarded(run_id: str, call: Awaitable[RunStatus]) -> RunStatus | JSONResponse:
        try:
            return await call
        except RunNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except RunStateError as exc:
            raise HTTPException(409, str(exc)) from exc
        except Exception as exc:  # the run stays checkpointed; report instead of crashing
            log_event(
                "api_error", run_id=run_id, error_type=type(exc).__name__, error=str(exc)[:300]
            )
            body = {"detail": f"audit failed: {type(exc).__name__}", "run_id": run_id}
            return JSONResponse(body, status_code=500)

    router = APIRouter(prefix="/audit", dependencies=[Depends(require_token)])

    @router.post("/start", response_model=None)
    async def start(body: StartRequest) -> RunStatus | JSONResponse:
        run_id = body.run_id or uuid.uuid4().hex
        raw = RawInvoice(source_id=body.source_id, ocr_text=body.ocr_text)
        with claim(run_id):
            return await guarded(run_id, start_audit(raw, deps=deps, run_id=run_id))

    @router.post("/{run_id}/resume", response_model=None)
    async def resume(run_id: RunId, decision: HumanDecision) -> RunStatus | JSONResponse:
        with claim(run_id):
            return await guarded(run_id, resume_audit(run_id, decision, deps=deps))

    @router.get("/{run_id}/status", response_model=None)
    async def status(run_id: RunId) -> RunStatus | JSONResponse:
        return await guarded(run_id, audit_status(run_id, deps=deps))

    app.include_router(router)

    @app.get("/health")
    async def health() -> JSONResponse:
        llm_ok, llm_detail = await probe_llm(settings, probe_transport)
        db_ok = settings.db_path.is_file()
        checks: dict[str, Any] = {
            "ledger_db": {"ok": db_ok, "detail": "present" if db_ok else "missing"},
            "llm": {"ok": llm_ok, "detail": llm_detail},
        }
        failing = [name for name, c in checks.items() if not c["ok"]]
        body = {
            "status": "degraded" if failing else "ok",
            "failing": failing,
            "model": settings.model,
            "backend": settings.llm_backend,
            "checks": checks,
        }
        return JSONResponse(body, status_code=503 if failing else 200)

    return app
