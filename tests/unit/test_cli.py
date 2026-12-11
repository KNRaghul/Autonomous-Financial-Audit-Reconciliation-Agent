import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from audit_agent import cli
from audit_agent.config import Settings
from audit_agent.graph import Deps
from tests.graphkit import BAD_DRAFT, SqlGuardFactory, first, make_deps, raw_for, truth_for
from tests.scripted import ScriptedLLM

ONE_SHOT = Settings(max_report_retries=0, max_extract_retries=0)


def _setup(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path, category: str
) -> tuple[Deps, SqlGuardFactory, Path]:
    entry = first(seeded_dir, category)
    llm = ScriptedLLM([truth_for(seeded_dir, entry), BAD_DRAFT])
    deps, factory = make_deps(ledger_db, tmp_path / "cp.db", llm, settings=ONE_SHOT)
    file = tmp_path / f"{entry['source_id']}.txt"
    file.write_text(raw_for(seeded_dir, entry).ocr_text)
    return deps, factory, file


def _out(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(capsys.readouterr().out)
    return data


def test_run_status_resume(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    deps, _, file = _setup(seeded_dir, ledger_db, tmp_path, "overbilling")
    assert cli.main(["run", str(file), "--run-id", "cli-1"], deps=deps) == 0
    paused = _out(capsys)
    assert (paused["state"], paused["verdict"]) == ("awaiting_review", "BLOCK")
    assert paused["review"]["source_id"] == file.stem
    assert cli.main(["status", "cli-1"], deps=deps) == 0
    assert _out(capsys) == paused
    argv = ["resume", "cli-1", "--action", "reject", "--reviewer", "ana", "--comment", "x"]
    assert cli.main(argv, deps=deps) == 0
    done = _out(capsys)
    assert done["record"]["action"] == "reject"
    assert done["record"]["comment"] == "x"
    assert cli.main(argv, deps=deps) == cli.EXIT_CONFLICT


def test_exit_codes(
    seeded_dir: Path, ledger_db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    deps, factory, file = _setup(seeded_dir, ledger_db, tmp_path, "clean")
    assert cli.main(["status", "ghost"], deps=deps) == cli.EXIT_NOT_FOUND
    assert cli.main(["run", str(tmp_path / "missing.txt")], deps=deps) == cli.EXIT_USAGE
    bad = ["run", str(file), "--source-id", "../x"]
    assert cli.main(bad, deps=deps) == cli.EXIT_USAGE
    bad_id = ["run", str(file), "--run-id", "a b"]
    assert cli.main(bad_id, deps=deps) == cli.EXIT_USAGE
    reviewer = ["resume", "ghost", "--action", "approve", "--reviewer", ""]
    assert cli.main(reviewer, deps=deps) == cli.EXIT_USAGE
    factory.fail_writes = True
    assert cli.main(["run", str(file), "--run-id", "cli-2"], deps=deps) == cli.EXIT_FAILURE
    factory.fail_writes = False
    assert cli.main(["run", str(file), "--run-id", "cli-2"], deps=deps) == 0  # continues
    assert _out(capsys)["record"]["action"] == "auto_approve"
    with pytest.raises(SystemExit) as usage:
        cli.main(["resume", "x", "--action", "auto_approve", "--reviewer", "r"], deps=deps)
    assert usage.value.code == 2


def test_status_with_settings_from_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUDIT_CHECKPOINT_PATH", str(tmp_path / "cp.db"))
    assert cli.main(["status", "nothing-here"]) == cli.EXIT_NOT_FOUND


def test_seed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    deps, _ = make_deps(tmp_path / "ledger.db", tmp_path / "cp.db", ScriptedLLM([]))
    assert cli.main(["seed", "--out", str(tmp_path)], deps=deps) == 0
    assert _out(capsys)["invoices"] == 60
    assert (tmp_path / "ledger.db").is_file()
    assert cli.main(["seed", "--out", str(tmp_path)], deps=deps) == cli.EXIT_USAGE
    assert cli.main(["seed", "--out", str(tmp_path), "--force"], deps=deps) == 0


def test_serve_passes_shutdown_grace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_run(app: object, **kwargs: object) -> None:  # test stand-in for the blocking server
        seen.update(kwargs, app=app)

    monkeypatch.setattr("uvicorn.run", fake_run)
    deps, _ = make_deps(
        tmp_path / "l.db",
        tmp_path / "cp.db",
        ScriptedLLM([]),
        settings=Settings(shutdown_grace_s=7),
    )
    assert cli.main(["serve", "--port", "8123"], deps=deps) == 0
    assert (seen["host"], seen["port"], seen["timeout_graceful_shutdown"]) == ("127.0.0.1", 8123, 7)
    assert seen["access_log"] is False
    assert type(seen["app"]).__name__ == "FastAPI"


def test_installed_entry_point(tmp_path: Path) -> None:
    exe = Path(sys.executable).parent / "audit-agent"
    assert exe.is_file()
    help_text = subprocess.run(  # noqa: S603 - fixed argv, our own entry point
        [str(exe), "--help"], capture_output=True, text=True, check=True
    ).stdout
    for command in ("seed", "run", "resume", "status", "serve"):
        assert command in help_text
    result = subprocess.run(  # noqa: S603
        [str(exe), "seed", "--db", str(tmp_path / "l.db"), "--out", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["invoices"] == 60
