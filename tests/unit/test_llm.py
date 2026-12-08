import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from audit_agent.config import Settings
from audit_agent.llm import (
    EXTRACT_SYSTEM,
    LLMError,
    OllamaClient,
    OpenAICompatClient,
    draft_report,
    extract_invoice,
    feedback_message,
    make_llm,
    report_facts,
)
from audit_agent.rules import MONEY_FORMAT_HINT
from audit_agent.seed import ACME_OCR
from audit_agent.state import Evidence, ExtractedInvoice, Verdict
from tests.factories import VENDOR, entry, invoice, po, po_line, receipt, run
from tests.scripted import ScriptedLLM
from tests.unit.test_grounding import ACME_EXTRACTED, GOOD, _acme_line

CORRUPT = {**ACME_EXTRACTED, "lines": _acme_line(0, line_total="$50,00:00")}


# --- retry loop: the $50,00:00 fixture --------------------------------------------------------


async def test_fifty_thousand_fixture_retry_feeds_back_exact_error() -> None:
    llm = ScriptedLLM([CORRUPT, ACME_EXTRACTED])
    outcome = await extract_invoice(llm, ACME_OCR, Settings())
    assert outcome.value is not None
    assert outcome.value.lines[0].line_total_cents == 5_000_000
    assert outcome.attempts == 2
    expected_error = (
        "lines[0].line_total: '$50,00:00' does not appear in the invoice text; "
        f"cannot parse money amount '$50,00:00': {MONEY_FORMAT_HINT}"
    )
    assert outcome.errors == [[expected_error]]
    first, second = llm.requests
    assert first[0] == {"role": "system", "content": EXTRACT_SYSTEM}
    assert first[1]["content"] == f"<invoice_text>\n{ACME_OCR}\n</invoice_text>"
    assert second[:2] == first
    assert second[2] == {"role": "assistant", "content": json.dumps(CORRUPT)}
    assert second[3] == {"role": "user", "content": feedback_message([expected_error])}
    assert f"1. {expected_error}" in second[3]["content"]
    assert (outcome.prompt_tokens, outcome.completion_tokens) == (20, 10)


async def test_retries_exhausted() -> None:
    llm = ScriptedLLM([CORRUPT] * 3)
    outcome = await extract_invoice(llm, ACME_OCR, Settings(max_extract_retries=2))
    assert outcome.value is None
    assert outcome.attempts == 3
    assert len(outcome.errors) == 3
    assert len(llm.requests[2]) == 6


async def test_zero_retries() -> None:
    outcome = await extract_invoice(
        ScriptedLLM([CORRUPT]), ACME_OCR, Settings(max_extract_retries=0)
    )
    assert (outcome.value, outcome.attempts) == (None, 1)


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ("{not json", "value: Invalid JSON"),
        ({**ACME_EXTRACTED, "verdict": "APPROVED"}, "verdict: Extra inputs are not permitted"),
        ({**ACME_EXTRACTED, "total": 51026}, "total: Input should be a valid string"),
    ],
)
async def test_schema_errors_are_fed_back(bad: str | dict[str, Any], error: str) -> None:
    llm = ScriptedLLM([bad, ACME_EXTRACTED])
    outcome = await extract_invoice(llm, ACME_OCR, Settings())
    assert outcome.value is not None
    assert error in outcome.errors[0][0]
    assert error in llm.requests[1][3]["content"]


def test_extraction_schema_has_no_decision_fields() -> None:
    schema = json.dumps(ExtractedInvoice.model_json_schema()).lower()
    for word in ("verdict", "approv", "status", "decision"):
        assert word not in schema
    assert ExtractedInvoice.model_json_schema()["additionalProperties"] is False


# --- report ----------------------------------------------------------------------------------


def _case() -> tuple[Any, Evidence, Any]:
    inv = invoice()
    ledger = [entry(subtotal=3_100_001)]
    ev = Evidence(
        vendors=[VENDOR],
        vendor=VENDOR,
        po=po(),
        po_lines=[po_line()],
        receipts=[receipt()],
        ledger=ledger,
    )
    return inv, ev, run(inv, ledger=ledger)


@pytest.mark.parametrize("verdict", [Verdict.PASS, Verdict.OUT_OF_SCOPE])
async def test_report_skips_llm_for_pass_and_out_of_scope(verdict: Verdict) -> None:
    llm = ScriptedLLM([])
    report, outcome = await draft_report(
        llm,
        run_id="r1",
        invoice=invoice(),
        evidence=_case()[1],
        discrepancies=[],
        verdict=verdict,
        settings=Settings(),
    )
    assert outcome is None
    assert llm.requests == []
    assert report.grounded is True
    assert report.verdict is verdict


async def test_report_grounded_after_retry() -> None:
    inv, ev, found = _case()
    bad = {"narrative": GOOD + " Approved.", "cited_ids": ["PO-1"]}
    good = {"narrative": GOOD, "cited_ids": ["PO-1", "LE-1", "PO-1"]}
    llm = ScriptedLLM([bad, good])
    report, outcome = await draft_report(
        llm,
        run_id="r1",
        invoice=inv,
        evidence=ev,
        discrepancies=found,
        verdict=Verdict.BLOCK,
        settings=Settings(),
    )
    assert outcome is not None
    assert outcome.attempts == 2
    assert report.grounded is True
    assert report.narrative == GOOD
    assert report.cited_ids == ["LE-1", "PO-1"]
    assert report.verdict is Verdict.BLOCK
    facts = json.loads(llm.requests[0][1]["content"])
    assert facts["verdict"] == "BLOCK"
    assert ACME_OCR not in llm.requests[0][1]["content"]
    assert "must not state or recommend approval" in llm.requests[1][3]["content"]


async def test_report_fallback_when_grounding_fails() -> None:
    inv, ev, found = _case()
    bad = {"narrative": "Refund $12.34 via PO-9.", "cited_ids": ["PO-9"]}
    report, outcome = await draft_report(
        ScriptedLLM([bad] * 3),
        run_id="r1",
        invoice=inv,
        evidence=ev,
        discrepancies=found,
        verdict=Verdict.BLOCK,
        settings=Settings(),
    )
    assert outcome is not None
    assert outcome.value is None
    assert report.grounded is False
    assert report.narrative.startswith("Invoice INV-1 ($20,000.00): verdict BLOCK.")
    assert report.cited_ids == ["LE-1", "PO-1"]


def test_report_facts() -> None:
    inv, ev, found = _case()
    facts = report_facts(inv, ev, found, Verdict.BLOCK, Settings())
    assert facts["overbilling_tolerance"] == "2.00% or $100.00, whichever is larger"
    (d,) = facts["discrepancies"]
    assert (d["expected"], d["actual"], d["variance"], d["variance_pct"]) == (
        "$50,000.00",
        "$51,000.01",
        "$1,000.01",
        "2.00%",
    )
    assert d["evidence_ids"] == ["LE-1", "PO-1"]
    no_vendor = report_facts(
        inv, ev.model_copy(update={"vendor": None}), [], Verdict.PASS, Settings()
    )
    assert no_vendor["vendor_id"] is None
    assert no_vendor["discrepancies"] == []


# --- HTTP clients (MockTransport is a test-only stand-in for the server) ---------------------

Handler = Callable[[httpx.Request], httpx.Response]
TAGS = {"models": [{"name": "qwen3:4b", "digest": "359d7dd4bcda"}, {"name": "x", "digest": "y"}]}
CHAT = {
    "model": "qwen3:4b",
    "message": {"role": "assistant", "content": '{"a": 1}'},
    "prompt_eval_count": 7,
    "eval_count": 3,
}


def _ollama(handler: Handler, model: str = "qwen3:4b") -> OllamaClient:
    return OllamaClient(Settings(model=model), transport=httpx.MockTransport(handler))


async def test_ollama_request_shape_and_digest_cache() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=TAGS if request.url.path == "/api/tags" else CHAT)

    client = _ollama(handler)
    schema = {"type": "object"}
    r1 = await client.chat_json([{"role": "user", "content": "hi"}], schema)
    await client.chat_json([{"role": "user", "content": "hi"}], schema)
    assert [r.url.path for r in seen] == ["/api/tags", "/api/chat", "/api/chat"]
    body = json.loads(seen[1].content)
    assert body == {
        "model": "qwen3:4b",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
        "think": False,
        "format": schema,
        "options": {"temperature": 0.0, "seed": 0},
    }
    assert (r1.content, r1.model_digest, r1.prompt_tokens, r1.completion_tokens) == (
        '{"a": 1}',
        "359d7dd4bcda",
        7,
        3,
    )


async def test_ollama_digest_unknown_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=TAGS if request.url.path == "/api/tags" else CHAT)

    r = await _ollama(handler, model="other").chat_json([], {})
    assert r.model_digest is None


@pytest.mark.parametrize(
    "handler",
    [
        lambda req: httpx.Response(500, text="boom"),
        lambda req: httpx.Response(200, json=TAGS if req.url.path == "/api/tags" else {"x": 1}),
        lambda req: httpx.Response(200, json=TAGS if req.url.path == "/api/tags" else []),
        lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=req)),
    ],
)
async def test_ollama_errors(handler: Handler) -> None:
    with pytest.raises(LLMError, match=r"^ollama: "):
        await _ollama(handler).chat_json([], {})


async def test_openai_request_shape() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "model": "qwen3:4b",
                "system_fingerprint": "fp_ollama",
                "choices": [{"message": {"content": '{"a": 1}'}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
        )

    settings = Settings(llm_backend="openai", openai_api_key=SecretStr("k"))
    client = OpenAICompatClient(settings, transport=httpx.MockTransport(handler))
    r = await client.chat_json([{"role": "user", "content": "hi"}], {"type": "object"})
    (req,) = seen
    assert str(req.url) == "http://localhost:11434/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer k"
    body = json.loads(req.content)
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "output", "schema": {"type": "object"}, "strict": True},
    }
    assert (body["temperature"], body["seed"]) == (0.0, 0)
    assert body["reasoning_effort"] == "none"
    assert (r.content, r.model_digest, r.prompt_tokens, r.completion_tokens) == (
        '{"a": 1}',
        "fp_ollama",
        4,
        2,
    )


async def test_openai_errors_and_missing_usage() -> None:
    def ok(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    sent: list[httpx.Request] = []

    def record(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return ok(req)

    client = OpenAICompatClient(
        Settings(openai_reasoning_effort=""), transport=httpx.MockTransport(record)
    )
    r = await client.chat_json([], {})
    assert "reasoning_effort" not in json.loads(sent[0].content)
    assert (r.prompt_tokens, r.model, r.model_digest) == (0, "qwen3:4b", None)
    bad = OpenAICompatClient(
        Settings(),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"choices": []})),
    )
    with pytest.raises(LLMError, match=r"^openai: IndexError"):
        await bad.chat_json([], {})


def test_make_llm() -> None:
    assert isinstance(make_llm(Settings()), OllamaClient)
    assert isinstance(make_llm(Settings(llm_backend="openai")), OpenAICompatClient)
