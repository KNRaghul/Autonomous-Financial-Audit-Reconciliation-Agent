"""Command line: ``audit-agent seed | run | resume | status | serve``.

Results are JSON on stdout; logs are JSON on stderr.
Exit codes: 0 completed or awaiting review, 1 failure, 2 usage / invalid input,
4 unknown run, 5 conflict (run not awaiting review, or its id used for another invoice).
"""

import argparse
import asyncio
import json
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from audit_agent.config import Settings, get_settings
from audit_agent.graph import (
    Deps,
    RunNotFoundError,
    RunStateError,
    audit_status,
    resume_audit,
    start_audit,
)
from audit_agent.logs import configure_logging, log_event
from audit_agent.mcp_servers.sql_guard import ID_PATTERN
from audit_agent.seed import seed
from audit_agent.state import HumanDecision, RawInvoice, RunStatus

EXIT_FAILURE, EXIT_USAGE, EXIT_NOT_FOUND, EXIT_CONFLICT = 1, 2, 4, 5


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="audit-agent", description="Autonomous invoice audit agent.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("seed", help="write the seeded ledger DB, invoices and manifest")
    s.add_argument("--db", type=Path, default=None, help="default: AUDIT_DB_PATH")
    s.add_argument("--out", type=Path, default=Path("data"))
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--force", action="store_true", help="overwrite existing output")

    r = sub.add_parser("run", help="audit one OCR text file")
    r.add_argument("file", type=Path)
    r.add_argument("--source-id", default=None, help="default: the file name without extension")
    r.add_argument("--run-id", default=None)

    d = sub.add_parser("resume", help="record a reviewer's decision for a paused run")
    d.add_argument("run_id")
    d.add_argument("--action", choices=["approve", "reject"], required=True)
    d.add_argument("--reviewer", required=True)
    d.add_argument("--comment", default="")

    st = sub.add_parser("status", help="show a run")
    st.add_argument("run_id")

    sv = sub.add_parser("serve", help="start the HTTP API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    return p


def _print(status: RunStatus) -> None:
    print(status.model_dump_json(indent=2))


async def _dispatch(args: argparse.Namespace, deps: Deps) -> RunStatus:
    if args.command == "run":
        source_id = args.source_id or args.file.stem
        if not re.fullmatch(ID_PATTERN, source_id):
            raise ValueError(f"source id must match {ID_PATTERN}")
        raw = RawInvoice(source_id=source_id, ocr_text=args.file.read_text())
        return await start_audit(raw, deps=deps, run_id=args.run_id)
    if args.command == "resume":
        decision = HumanDecision(action=args.action, reviewer=args.reviewer, comment=args.comment)
        return await resume_audit(args.run_id, decision, deps=deps)
    return await audit_status(args.run_id, deps=deps)


def _serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from audit_agent.api import create_app

    uvicorn.run(
        create_app(Deps.from_settings(settings)),
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=settings.shutdown_grace_s,
        log_config=None,  # our JSON events cover start, stop and every request
        access_log=False,
    )
    return 0


def main(argv: Sequence[str] | None = None, *, deps: Deps | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = deps.settings if deps else get_settings()
    configure_logging(settings.log_level)
    try:
        if args.command == "seed":
            summary = seed(
                args.db or settings.db_path, args.out, seed=args.seed, overwrite=args.force
            )
            print(json.dumps(summary, sort_keys=True))
            return 0
        if args.command == "serve":
            return _serve(args, settings)
        _print(asyncio.run(_dispatch(args, deps or Deps.from_settings(settings))))
        return 0
    except (ValidationError, ValueError, FileExistsError, FileNotFoundError) as exc:
        log_event("cli_error", error_type=type(exc).__name__, error=str(exc)[:500])
        return EXIT_USAGE
    except RunNotFoundError as exc:
        log_event("cli_error", error_type=type(exc).__name__, error=str(exc))
        return EXIT_NOT_FOUND
    except RunStateError as exc:
        log_event("cli_error", error_type=type(exc).__name__, error=str(exc))
        return EXIT_CONFLICT
    except Exception as exc:  # the run stays checkpointed; `run` with the same --run-id continues
        log_event("cli_error", error_type=type(exc).__name__, error=str(exc)[:500])
        return EXIT_FAILURE
