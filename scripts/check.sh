#!/usr/bin/env bash
# Quality gates. Plain run: lint, format, types, fast tests with coverage.
# --all: also run the real-Ollama integration tests (fails if Ollama is unreachable).
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync --all-groups --all-extras --quiet

uv run ruff check .
uv run ruff format --check .
shopt -s nullglob
uv run mypy --strict src tests scripts/*.py
uv run pytest -m "not integration" --cov=audit_agent --cov-report=term-missing --cov-fail-under=85

if [[ "${1:-}" == "--all" ]]; then
    url="${AUDIT_OLLAMA_URL:-http://localhost:11434}"
    if ! curl -sf "$url/api/tags" >/dev/null; then
        echo "check.sh --all: Ollama not reachable at $url" >&2
        exit 1
    fi
    uv run pytest -m integration -s --durations=0
fi
