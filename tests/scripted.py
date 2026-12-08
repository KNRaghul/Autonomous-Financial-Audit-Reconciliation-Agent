"""Test-only LLM: replays queued responses and records every request. Never used in src/."""

import json
from collections.abc import Sequence
from typing import Any

from audit_agent.llm import LLMResult, Message


class ScriptedLLM:
    def __init__(self, responses: Sequence[str | dict[str, Any]]) -> None:
        self._responses = [r if isinstance(r, str) else json.dumps(r) for r in responses]
        self.requests: list[list[Message]] = []
        self.schemas: list[dict[str, Any]] = []

    async def chat_json(self, messages: Sequence[Message], schema: dict[str, Any]) -> LLMResult:
        if not self._responses:
            raise AssertionError("ScriptedLLM: no responses left")
        self.requests.append([dict(m) for m in messages])
        self.schemas.append(schema)
        return LLMResult(
            content=self._responses.pop(0),
            model="scripted",
            model_digest=None,
            prompt_tokens=10,
            completion_tokens=5,
            duration_ms=1.0,
        )
