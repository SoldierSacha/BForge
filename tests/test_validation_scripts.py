"""Tests of the scripts in ``validation/`` that run other scripts and count their results.

A battery that stops with an error has made only some of its calls, and a table that
counted them would look complete. These tests run a battery that raises and one that
finishes, and check what the runner and its table make of each. No physics is involved,
so none of the invariants CLAUDE.md lists applies.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPOSITORY = Path(__file__).resolve().parent.parent
COMPARISON = "refinement:HEAD"
# One pair of results, with the fields the table reads.
RECORD: dict[str, Any] = {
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


def write_calls(
    runner: ModuleType, comparison: str, job: str, records: list[dict[str, Any]]
) -> None:
    """Write the lines that a battery which finished leaves for a job."""
    folder = runner.output_folder(comparison)
    folder.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record) for record in [*records, runner.FINISHED]]
    (folder / f"{job}.calls.jsonl").write_text("\n".join(lines) + "\n")


def test_the_table_counts_the_pairs_that_are_the_same_in_every_number(
    runner: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    # Three pairs that all converge at the same point within the tolerance of the
    # table. The first is the same in every number, the second differs in the last
    # digit of its point, and the third has a result that is not a number both times,
    # which counts as the same.
    shifted = {**RECORD, "call": 1, "after": {**RECORD["after"], "values": [0.5000000000000001]}}
    undefined = {
        **RECORD,
        "call": 2,
        "before": {**RECORD["before"], "values": [float("nan")]},
        "after": {**RECORD["after"], "values": [float("nan")]},
    }
    write_calls(runner, COMPARISON, "finishing", [RECORD, shifted, undefined])

    runner.table(COMPARISON, ["finishing"])
    row = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("| finishing")
    )

    assert runner.KINDS[-1] == "the same in every number"
    assert [cell.strip() for cell in row.strip("|").split("|")][1] == "3"
    assert [cell.strip() for cell in row.strip("|").split("|")][-1] == "2"


def test_a_package_comparison_is_made_with_the_package_of_its_revision(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, revisions: list[str]
) -> None:
    packages: list[str] = []

    def write_one_record(handle: Any, revision: str) -> None:
        packages.append(revision)
        handle.write(json.dumps(RECORD) + "\n")

    monkeypatch.setattr(runner, "_package", write_one_record)

    runner.run("package:HEAD", "finishing")

    assert packages == ["HEAD"]
    assert revisions == []


@pytest.mark.parametrize(
    ("comparison", "expected"),
    [
        ("package:HEAD", ["calling"]),
        ("half_share", ["calling"]),
        (COMPARISON, ["calling", "other"]),
    ],
)
def test_only_a_comparison_of_the_refinement_runs_the_batteries_that_do_not_call_optimize(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, comparison: str, expected: list[str]
) -> None:
    monkeypatch.setattr(
        runner, "JOBS", [("calling", "calling.py", [], True), ("other", "other.py", [], False)]
    )
    written: list[str] = []
    monkeypatch.setattr(runner, "package_at", written.append)
    started = start_jobs(monkeypatch, runner, {"calling": 0, "other": 0})

    runner.run_all(comparison)

    assert sorted(job for _, job in started) == expected
    assert written == (["HEAD"] if comparison == "package:HEAD" else [])


IMPORT_BESIDE = """
import importlib.util, json, sys
from pathlib import Path

import bforge
from bforge import _active_set, optimization

specification = importlib.util.spec_from_file_location("runner", sys.argv[1])
runner = importlib.util.module_from_spec(specification)
specification.loader.exec_module(runner)
runner.OUTPUT = Path(sys.argv[2])
def of_the_package():
    return {name: id(module) for name, module in sys.modules.items() if name.startswith("bforge")}

modules_before = of_the_package()
before = runner.package_at("HEAD")
again = runner.package_at("HEAD")
written = runner.OUTPUT / "bforge_HEAD" / "src" / "bforge" / "optimization.py"
print(json.dumps({
    "is written": written.is_file(),
    "comes from there": Path(before.__file__) == written and Path(again.__file__) == written,
    "is another module": before is not optimization,
    "has its own optimize": before.optimize is not optimization.optimize,
    "has its own refine": before.refine is not _active_set.refine,
    "leaves the package": sys.modules["bforge"] is bforge
    and sys.modules["bforge.optimization"] is optimization,
    "leaves every module": modules_before == of_the_package(),
    "leaves the path": str(written.parent.parent) not in sys.path,
}))
"""


def test_the_package_of_a_revision_is_imported_beside_the_one_that_is_checked_out(
    tmp_path: Path,
) -> None:
    # The package as it is at HEAD is written below the output folder and imported
    # from there. The package that is checked out is the one every name still gives.
    # It runs in a process of its own: a second package of the name of the one under
    # test would be measured with it.
    run = subprocess.run(
        [
            sys.executable,
            "-c",
            IMPORT_BESIDE,
            str(REPOSITORY / "validation" / "optimizer_before_after.py"),
            str(tmp_path / "output"),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPOSITORY,
    )

    assert run.returncode == 0, run.stderr
    found = json.loads(run.stdout.splitlines()[-1])
    assert found == dict.fromkeys(found, True)
    assert len(found) == 8
