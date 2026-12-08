"""Contract test against a running Rag service; skipped when it isn't up."""

import os

import httpx
import pytest

from audit_agent.tools import RagClient

RAG_URL = os.environ.get("AUDIT_RAG_URL", "http://127.0.0.1:8000")
pytestmark = pytest.mark.integration


def _rag_up() -> bool:
    try:
        return httpx.get(f"{RAG_URL}/health", timeout=3).status_code in (200, 503)
    except httpx.HTTPError:
        return False


@pytest.mark.skipif(not _rag_up(), reason=f"Rag service not reachable at {RAG_URL}")
async def test_rag_query_contract() -> None:
    ctx = await RagClient(RAG_URL, timeout_s=300).query("Which receipts are from Acme Industrial?")
    assert ctx is not None
    assert ctx.status in {"answered", "not_found", "could_not_verify", "llm_error"}
    assert isinstance(ctx.citations, list)
