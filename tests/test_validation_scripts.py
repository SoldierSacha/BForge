"""Tests of the scripts in ``validation/`` that run other scripts and count their results.

A battery that stops with an error has made only some of its calls, and a table that
counted them would look complete. These tests run a battery that raises and one that
finishes, and check what the runner and its table make of each. No physics is involved,
so none of the invariants CLAUDE.md lists applies.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPOSITORY = Path(__file__).resolve().parent.parent
COMPARISON = "refinement:HEAD"
# One pair of results, with the fields the table reads.
RECORD = {
    "call": 0,
    "limits": [[0.0, 1.0]],
    "iteration_limit": 10,
    "before": {"converged": True, "message": "", "iterations": 1, "values": [0.5]},
    "after": {"converged": True, "message": "", "iterations": 1, "values": [0.5]},
}


def load_script(name: str) -> ModuleType:
    """Import one script of ``validation/``, which is not a package, by its file name."""
    specification = importlib.util.spec_from_file_location(
        name, REPOSITORY / "validation" / f"{name}.py"
    )
    assert specification is not None
    assert specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@pytest.fixture
def revisions() -> list[str]:
    """Collect the revisions that the runner is asked to compare with."""
    return []


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, revisions: list[str]) -> ModuleType:
    """Load the runner with two batteries, one that raises and one that finishes.

    Instead of making each call two ways, the runner writes one pair of results to the
    file of the job before the battery starts, and adds the revision it was given to
    ``revisions``. The battery itself makes no call.
    """
    module = load_script("optimizer_before_after")
    raising = tmp_path / "raising.py"
    raising.write_text("raise RuntimeError('the battery stopped')\n")
    finishing = tmp_path / "finishing.py"
    finishing.write_text("")
    monkeypatch.setattr(module, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(
        module,
        "JOBS",
        [("raising", str(raising), [], True), ("finishing", str(finishing), [], True)],
    )

    def write_one_record(handle: Any, revision: str) -> None:
        revisions.append(revision)
        handle.write(json.dumps(RECORD) + "\n")

    monkeypatch.setattr(module, "_refinement", write_one_record)
    # `run` puts the battery's folder on the path and its arguments in sys.argv.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    return module


def test_a_battery_that_raises_is_not_counted_by_the_table(
    runner: ModuleType, revisions: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(RuntimeError, match="the battery stopped"):
        runner.run(COMPARISON, "raising")
    runner.run(COMPARISON, "finishing")

    with pytest.raises(SystemExit, match="raising") as stopped:
        runner.table(COMPARISON, [])
    printed = capsys.readouterr().out

    assert revisions == ["HEAD", "HEAD"]
    assert "finishing" not in str(stopped.value)
    assert "| finishing | 1 |" in printed
    assert "| raising |" not in printed
    assert "| all | 1 |" in printed


def test_the_table_of_finished_batteries_is_given_without_error(
    runner: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    runner.run(COMPARISON, "finishing")

    runner.table(COMPARISON, ["finishing"])

    assert "| all | 1 |" in capsys.readouterr().out


def start_jobs(
    monkeypatch: pytest.MonkeyPatch, runner: ModuleType, exit_codes: dict[str, int]
) -> list[tuple[str, str]]:
    """Make the runner start each job by noting it and returning its exit code."""
    started: list[tuple[str, str]] = []

    def run_job(comparison: str, job: str) -> int:
        started.append((comparison, job))
        return exit_codes[job]

    monkeypatch.setattr(runner, "_run_job", run_job)
    return started


def test_a_job_that_exits_with_an_error_makes_the_whole_run_fail(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started = start_jobs(monkeypatch, runner, {"raising": 1, "finishing": 0})

    with pytest.raises(SystemExit, match="raising") as stopped:
        runner.run_all(COMPARISON)

    assert sorted(started) == [(COMPARISON, "finishing"), (COMPARISON, "raising")]
    assert "finishing" not in str(stopped.value)
    printed = capsys.readouterr().out
    assert "done finishing" in printed
    assert "FAILED raising, exit code 1" in printed


def test_a_run_whose_jobs_all_finish_ends_without_error(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started = start_jobs(monkeypatch, runner, {"raising": 0, "finishing": 0})

    runner.run_all(COMPARISON)

    assert sorted(started) == [(COMPARISON, "finishing"), (COMPARISON, "raising")]

    assert capsys.readouterr().out == "done raising\ndone finishing\n"
