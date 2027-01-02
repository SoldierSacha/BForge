"""Tests of the scripts in ``validation/`` that run other scripts and count their results.

A battery that stops with an error has made only some of its calls, and a table that
counted them would look complete. These tests run a battery that raises and one that
finishes, and check what the runner and its table make of each. No physics is involved,
so none of the invariants CLAUDE.md lists applies.
"""

import collections
import importlib.util
import io
import itertools
import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import _active_set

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

    def write_one_record(handle: Any, revision: str, is_only_moved: bool = False) -> None:
        revisions.append(f"{revision}, and only what moved" if is_only_moved else revision)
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

    cells = [cell.strip() for cell in row.strip("|").split("|")]

    assert runner.KINDS[-1] == "the same in every number"
    assert cells[1] == "3"
    assert cells[-1] == "2"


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


@pytest.mark.parametrize(
    ("comparison", "expected"),
    [("derivatives:HEAD", ["calling", "coils"]), ("split:HEAD", ["calling"])],
)
def test_only_the_derivatives_comparison_runs_the_coils_after_the_batteries(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, comparison: str, expected: list[str]
) -> None:
    monkeypatch.setattr(runner, "JOBS", [("calling", "calling.py", [], True)])
    monkeypatch.setattr(runner, "COIL_JOBS", [("coils", "coils.py", [], True)])
    written: list[str] = []
    monkeypatch.setattr(runner, "write_reverse_packages", written.append)
    started = start_jobs(monkeypatch, runner, {"calling": 0, "coils": 0})

    runner.run_all(comparison)

    assert [job for _, job in started] == expected
    assert written == [comparison]


# The lines of ``optimize`` that the two comparisons of the derivatives replace, as
# they were while the minimized quantity was taken along 32 variables at a time, and
# as they are since it is taken along 8.
ALONG_32 = """_FORWARD_VARIABLE_LIMIT = 32
_CONSTRAINT_DIRECTION_BATCH = 8
    is_forward = point.size <= _FORWARD_VARIABLE_LIMIT
            else _second_derivatives(_objective, _FORWARD_VARIABLE_LIMIT)
"""
ALONG_8 = """_FORWARD_VARIABLE_LIMIT = 32
_DIRECTION_BATCH = 8
    is_forward = point.size <= _FORWARD_VARIABLE_LIMIT
            else _second_derivatives(_objective, _DIRECTION_BATCH)
"""


def two_packages(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, checked_out: str
) -> None:
    """Give the runner a package of one module at every revision, and another checked out."""

    def write_revision(revision: str, folder: Path) -> None:
        assert revision == "HEAD"
        (folder / "src" / "bforge").mkdir(parents=True)
        (folder / "src" / "bforge" / "optimization.py").write_text(ALONG_32)

    (tmp_path / "src" / "bforge").mkdir(parents=True)
    (tmp_path / "src" / "bforge" / "optimization.py").write_text(checked_out)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "_write_revision", write_revision)


@pytest.mark.parametrize(
    ("comparison", "expected"),
    [
        (
            "derivatives:HEAD",
            [
                ALONG_32.replace("point.size <= _FORWARD_VARIABLE_LIMIT", "False"),
                ALONG_8.replace("point.size <= _FORWARD_VARIABLE_LIMIT", "False"),
            ],
        ),
        (
            "split:HEAD",
            [
                "_FORWARD_VARIABLE_LIMIT = 32\n_CONSTRAINT_DIRECTION_BATCH = 1\n"
                "    is_forward = False\n"
                "            else _second_derivatives(_objective, 4)\n",
                "_FORWARD_VARIABLE_LIMIT = 32\n_DIRECTION_BATCH = 1\n"
                "    is_forward = False\n"
                "            else _second_derivatives(_objective, _DIRECTION_BATCH)\n",
            ],
        ),
    ],
)
def test_the_two_packages_are_written_always_in_reverse_and_split_at_an_eighth(
    runner: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    comparison: str,
    expected: list[str],
) -> None:
    # Both comparisons replace the line that chooses the mode. `split` replaces the
    # numbers of variables taken at once as well: 4 for 32 and 1 for 8 at the revision,
    # and 1 for 8 in the package checked out, where one number serves both.
    two_packages(runner, monkeypatch, tmp_path, ALONG_8)

    runner.write_reverse_packages(comparison)

    written = [
        (folder / "src" / "bforge" / "optimization.py").read_text()
        for folder in runner.reverse_folders(comparison)
    ]
    assert written == expected


def test_a_split_comparison_stops_if_a_text_is_not_found_once(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A package checked out that still takes the minimized quantity along 32 variables
    # has no number that serves both, and the comparison would not be the one it names.
    # The name of its number for the constraints ends as the name of the number that
    # serves both does, and is not taken for it.
    two_packages(runner, monkeypatch, tmp_path, ALONG_32)

    with pytest.raises(SystemExit, match=r"_DIRECTION_BATCH = 8.*is not found once"):
        runner.write_reverse_packages("split:HEAD")

    # Neither package is left, so that no later run takes a copy that was not replaced.
    assert not any(folder.exists() for folder in runner.reverse_folders("split:HEAD"))


def decided(
    multiplier: float, working_sets: list[Any], coordinate: float = 0.25, variable_count: int = 2
) -> dict[str, Any]:
    """What a comparison of the derivatives keeps of one call of ``optimize``."""
    return {
        "converged": True,
        "message": "",
        "iterations": 3,
        "steps": 1,
        "working_sets": working_sets,
        "point": [coordinate] * variable_count,
        "multipliers": [multiplier, 4.0],
        "ranges": [[multiplier, multiplier], [4.0, float("inf")]],
    }


SMALL = 2.9e-5
WORKING_SETS = [[[], [0]]]


def pair(after: dict[str, Any], variable_count: int = 2, **kept: Any) -> dict[str, Any]:
    """One line of a comparison of the derivatives: a call made with the two packages."""
    return {
        "call": 0,
        "before": decided(SMALL, WORKING_SETS, variable_count=variable_count),
        "after": after,
        "seconds": [0.0, 0.0],
        "batches": [[32, 8], [8, 8]],
        "second_derivatives": None,
        **kept,
    }


def test_the_table_of_the_derivatives_gives_what_agrees_by_the_absolute_tolerance_alone(
    runner: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    # In the first call a multiplier of 2.9e-5 and both ends of its range change by
    # 3e-8 of themselves, 8.7e-13. The tolerance is 1e-9 of 2.9e-5 plus 1e-12,
    # 1.029e-12, of which that is 0.85: the call agrees, by the absolute tolerance
    # alone. The table counts the three numbers, and gives their size and their change
    # over it. The second call has 8 variables and the third 9, and both are the same
    # in every number. The first package was asked for 32 variables at a time for the
    # minimized quantity and the second for 8. The two hand their refinements other
    # second derivatives in the first call, the same in the second, and reach no
    # refinement in the third. The times are 1.2 s and 2.7 s, which round apart.
    records = [
        pair(
            decided(SMALL * (1.0 + 3.0e-8), WORKING_SETS),
            seconds=[1.2, 2.7],
            second_derivatives={"same": False, "objective": 2.0e-16, "constraints": 0.0},
        ),
        pair(
            decided(SMALL, WORKING_SETS, variable_count=8),
            variable_count=8,
            second_derivatives={"same": True, "objective": 0.0, "constraints": 0.0},
        ),
        pair(decided(SMALL, WORKING_SETS, variable_count=9), variable_count=9),
    ]
    write_calls(runner, "split:HEAD", "finishing", records)

    runner.derivatives_table("split:HEAD", ["finishing"])
    row = capsys.readouterr().out.splitlines()[1]

    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells == [
        "finishing",
        "3",
        "2 to 9",
        "1 and 1",
        "3",
        "3",
        "2",
        "0.0e+00",
        "8.5e-01",
        "3",
        "2.9e-05",
        "3.0e-08",
        "32 and 8",
        "1 of 2",
        "2.0e-16",
        "0.0e+00",
        "1",
        "3",
    ]


@pytest.mark.parametrize(
    ("after", "expected"),
    [
        # Another working set at the one point of the refinement.
        (decided(SMALL, [[[], [0, 1]]]), "differ in working_sets"),
        # A multiplier that changes by 4e-8 of itself, 1.16e-12, which is 1.13 of the
        # 1.029e-12 that 1e-9 of 2.9e-5 plus 1e-12 allow.
        (decided(SMALL * (1.0 + 4.0e-8), WORKING_SETS), "differ in no decision"),
        # A coordinate that changes by 2e-9, twice the 1e-9 that is allowed.
        (decided(SMALL, WORKING_SETS, coordinate=0.25 + 2.0e-9), "differ in no decision"),
        # A second call that raised.
        (
            {"raised": "RuntimeError('the second package stopped')"},
            "differ in raised the second time",
        ),
    ],
)
def test_the_table_of_the_derivatives_fails_on_a_decision_or_a_number_that_differs(
    runner: ModuleType, capsys: pytest.CaptureFixture[str], after: dict[str, Any], expected: str
) -> None:
    write_calls(runner, "derivatives:HEAD", "finishing", [pair(after)])

    with pytest.raises(SystemExit, match="1 calls differ"):
        runner.derivatives_table("derivatives:HEAD", ["finishing"])

    assert f"finishing call 0: {expected}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("comparison", "missing"),
    [("derivatives:HEAD", "raising, coils"), ("split:HEAD", "raising"), (COMPARISON, "raising")],
)
def test_a_table_fails_if_a_job_of_its_comparison_did_not_start(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, comparison: str, missing: str
) -> None:
    # Only one of the two batteries has kept its calls. Without jobs named, a table
    # expects every job that `all` runs: the two batteries, and for `derivatives` the
    # runs of the coils that follow them.
    monkeypatch.setattr(runner, "COIL_JOBS", [("coils", "coils.py", [], True)])
    kept = RECORD if comparison == COMPARISON else pair(decided(SMALL, WORKING_SETS))
    write_calls(runner, comparison, "finishing", [kept])

    with pytest.raises(SystemExit, match=f"did not finish or did not start: {missing}$"):
        runner.COMMANDS["table"]([comparison])


def handing(objective: Any, margins: Any, start: list[float]) -> dict[str, Any]:
    """What a comparison keeps of a package that hands its refinement these second derivatives.

    The package gives them at the point (0.5, 0.25) alone, and hands its refinement
    the point that is given here.
    """

    def at_the_point(matrix: Any) -> Any:
        def second_derivatives(point: Any) -> Any:
            assert np.asarray(point).tolist() == [0.5, 0.25]
            return np.array(matrix, dtype=np.float64)

        return second_derivatives

    problem = SimpleNamespace(
        objective_hessian=at_the_point(objective), margins_hessian=at_the_point(margins)
    )
    return {"problem": problem, "start": np.array(start)}


@pytest.mark.parametrize(
    ("objective", "margins", "expected"),
    [
        # The same in every bit.
        (
            [[2.0, 0.0], [0.0, 1.0]],
            [[[0.0, 4.0], [4.0, 0.0]], [[4096.0, 0.0], [0.0, 0.0]]],
            {"same": True, "objective": 0.0, "constraints": 0.0},
        ),
        # A zero of the other sign is another number, at no distance.
        (
            [[2.0, -0.0], [0.0, 1.0]],
            [[[0.0, 4.0], [4.0, 0.0]], [[4096.0, 0.0], [0.0, 0.0]]],
            {"same": False, "objective": 0.0, "constraints": 0.0},
        ),
        # 2**-51 on an entry of the minimized quantity, whose largest is 2, and 2**-49
        # on an entry of the first constraint, whose largest stays 4: it counts over
        # that 4, and not over the 4096 of the second constraint.
        (
            [[2.0, 0.0], [0.0, 1.0 + 2.0**-51]],
            [[[2.0**-49, 4.0], [4.0, 0.0]], [[4096.0, 0.0], [0.0, 0.0]]],
            {"same": False, "objective": 2.0**-52, "constraints": 2.0**-51},
        ),
        # An entry that is a number in one alone is not the same, and is left out of
        # the difference.
        (
            [[2.0, float("nan")], [0.0, 1.0]],
            [[[0.0, 4.0], [4.0, 0.0]], [[4096.0, 0.0], [0.0, 0.0]]],
            {"same": False, "objective": 0.0, "constraints": 0.0},
        ),
    ],
)
def test_the_second_derivatives_handed_to_two_refinements_are_compared_bit_for_bit(
    runner: ModuleType, objective: Any, margins: Any, expected: dict[str, Any]
) -> None:
    # Both packages are asked at the point that the first hands its refinement, and not
    # at the one that the second does.
    first = handing(
        [[2.0, 0.0], [0.0, 1.0]],
        [[[0.0, 4.0], [4.0, 0.0]], [[4096.0, 0.0], [0.0, 0.0]]],
        [0.5, 0.25],
    )
    second = handing(objective, margins, [0.75, 0.25])

    assert runner._handed(first, second) == expected


def test_nothing_is_compared_if_a_package_did_not_reach_its_refinement(
    runner: ModuleType,
) -> None:
    first = handing(
        [[2.0, 0.0], [0.0, 1.0]],
        [[[0.0, 4.0], [4.0, 0.0]], [[4096.0, 0.0], [0.0, 0.0]]],
        [0.5, 0.25],
    )

    assert runner._handed(first, {"problem": None, "start": None}) is None
    assert runner._handed({"problem": None, "start": None}, first) is None


DERIVATIVES_RECORD = """
import importlib.util, json, shutil, sys
from pathlib import Path

specification = importlib.util.spec_from_file_location("runner", sys.argv[1])
runner = importlib.util.module_from_spec(specification)
specification.loader.exec_module(runner)
runner.OUTPUT = Path(sys.argv[2]) / "output"
battery = Path(sys.argv[2]) / "battery.py"
battery.write_text(sys.argv[3])
runner.JOBS = [("battery", str(battery), [], True)]
constant = "\\n_DIRECTION_BATCH = 8\\n"


def write_the_working_tree(revision, folder):
    package = folder / "src" / "bforge"
    shutil.copytree(
        runner.ROOT / "src" / "bforge", package, ignore=shutil.ignore_patterns("__pycache__")
    )
    module = package / "optimization.py"
    source = module.read_text()
    assert source.count(constant) == 1
    module.write_text(source.replace(constant, constant.replace("8", "4")))


runner._write_revision = write_the_working_tree
runner.run("derivatives:copy", "battery")
kept = (runner.output_folder("derivatives:copy") / "battery.calls.jsonl").read_text()
(runner.reverse_folders("derivatives:copy")[1] / runner.DIGEST_FILE).write_text("another tree")
try:
    runner.run("derivatives:copy", "battery")
except SystemExit as stopped:
    print(json.dumps({"lines": kept.splitlines(), "stopped": str(stopped)}))
"""
# Two calls on two variables, the second without an iteration.
TWO_CALLS = """
import bforge

plane = bforge.assemble(
    {"squared_distance": lambda x, y: x**2 + y**2, "total": lambda x, y: x + y}
)
limits = {"x": (-5.0, 5.0), "y": (-5.0, 5.0)}
bforge.optimize(plane, "squared_distance", limits, constraints=[bforge.at_least("total", 1.0)])
bforge.optimize(plane, "squared_distance", limits, iteration_limit=0)
"""


def test_a_comparison_of_the_derivatives_keeps_what_each_package_was_asked_and_handed(
    tmp_path: Path,
) -> None:
    # Both packages are copies of the working tree, each taking every second derivative
    # forward over reverse, and the first is made to take them along 4 variables at a
    # time where the second takes them along 8. With the two variables of the battery
    # either number is one pass over both, so that the two packages run the same
    # computation: the lines say which number each was asked for, for the minimized
    # quantity and for the one constraint, and that the second derivatives handed to
    # the two refinements are the same. The call without an iteration has no
    # constraint and reaches no refinement. A copy that is no longer that of the
    # working tree stops the next run. It runs in a process of its own, as the test
    # below does.
    run = subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore",
            "-c",
            DERIVATIVES_RECORD,
            str(REPOSITORY / "validation" / "optimizer_before_after.py"),
            str(tmp_path),
            TWO_CALLS,
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPOSITORY,
    )

    assert run.returncode == 0, run.stderr
    found = json.loads(run.stdout.splitlines()[-1])
    first, second, last = (json.loads(line) for line in found["lines"])
    assert first["batches"] == [[4, 4], [8, 8]]
    assert first["second_derivatives"] == {"same": True, "objective": 0.0, "constraints": 0.0}
    assert first["before"] == first["after"]
    assert first["before"]["converged"]
    assert first["before"]["working_sets"] == [[[], [0]]]
    assert all(seconds > 0.0 for seconds in first["seconds"])
    assert second["batches"] == [[4], [8]]
    assert second["second_derivatives"] is None
    assert last == {"finished": True}
    assert "is not a copy of the working tree" in found["stopped"]


def kept_second_derivatives(
    case: ModuleType, runner: ModuleType, revision: str | None, matrix: Any, batch: int
) -> None:
    """Keep a matrix as the stage-two script keeps the second derivatives of a package."""
    case.KEPT.mkdir(parents=True, exist_ok=True)
    np.save(case.second_derivatives_file(revision), matrix)
    taken = {"variables_at_a_time": batch, "working_tree": runner.working_tree_digest()}
    case.second_derivatives_file(revision).with_suffix(".json").write_text(json.dumps(taken))


@pytest.mark.parametrize(
    ("change", "batch", "stops_with", "printed_difference"),
    [
        # 5e-13 of the largest entry, 2, is within the 1e-12 allowed, and 2e-12 is not.
        (1.0e-12, 32, None, "5.000e-13 of the largest entry"),
        (4.0e-12, 32, "differ beyond the tolerance", "2.000e-12 of the largest entry"),
        (float("nan"), 32, "is not a number", "every entry a number: False"),
        # Two matrices taken the same way compare nothing, however close they are.
        (0.0, 8, "nothing is compared", "and along 8"),
    ],
)
def test_the_two_sets_of_second_derivatives_of_the_flux_are_compared_by_the_largest_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: float,
    batch: int,
    stops_with: str | None,
    printed_difference: str,
) -> None:
    case, runner = load_script("stage_two_optimization"), load_script("optimizer_before_after")
    monkeypatch.setattr(case, "KEPT", tmp_path)
    matrix = np.array([[2.0, 0.5], [0.5, 1.0]])
    changed = matrix.copy()
    changed[1, 1] += change
    kept_second_derivatives(case, runner, None, matrix, 8)
    kept_second_derivatives(case, runner, "old", changed, batch)

    if stops_with is None:
        case.compare_second_derivatives("old")
    else:
        with pytest.raises(SystemExit, match=stops_with):
            case.compare_second_derivatives("old")

    printed = capsys.readouterr().out
    assert f"taken along {batch} variables at a time at old, and along 8" in printed
    assert printed_difference in printed


def test_second_derivatives_kept_of_another_working_tree_are_not_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case, runner = load_script("stage_two_optimization"), load_script("optimizer_before_after")
    monkeypatch.setattr(case, "KEPT", tmp_path)
    matrix = np.eye(2)
    kept_second_derivatives(case, runner, None, matrix, 8)
    kept_second_derivatives(case, runner, "old", matrix, 32)
    note = case.second_derivatives_file(None).with_suffix(".json")
    note.write_text(json.dumps({"variables_at_a_time": 8, "working_tree": "another tree"}))

    with pytest.raises(SystemExit, match="of the working tree as it is"):
        case.compare_second_derivatives("old")
    with pytest.raises(SystemExit, match="of the working tree as it is"):
        case.main(["second_derivatives", "old"])


def test_second_derivatives_of_another_shape_are_not_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case, runner = load_script("stage_two_optimization"), load_script("optimizer_before_after")
    monkeypatch.setattr(case, "KEPT", tmp_path)
    kept_second_derivatives(case, runner, None, np.eye(2), 8)
    kept_second_derivatives(case, runner, "old", np.eye(3), 32)

    with pytest.raises(SystemExit, match=r"the shapes \(3, 3\) and \(2, 2\)"):
        case.compare_second_derivatives("old")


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


@pytest.fixture
def turned_results(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the script that judges the results that turn, with its neighbours on the path."""
    monkeypatch.syspath_prepend(str(REPOSITORY / "validation"))
    return load_script("optimizer_turned_results")


CLEAR = [0.0, 0.0, 1e-15, 8e-15, 8e-15, 8e-15]
FAR = [0.0, 0.0, 0.0, 0.0, 1e-9, 1e-9]
NEAR = [9e-15, 0.0, 0.0, 0.0, 0.0, 0.0]
FAILED = [0.0, 0.0, -np.inf, 0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("whole", "kept", "is_curved", "curves_upward", "kind"),
    [
        # Nothing beyond 8 roundings of 1e-15 at any radius.
        (CLEAR, CLEAR, False, False, "CLEAN"),
        # A fall within the first radius is judged as one within any other. No radius is
        # before it at which the fall beside a saddle would have been seen, so that along a
        # curved constraint only an upward curvature shows that the point is none.
        (NEAR, CLEAR, True, False, "PAST_A_HOLD"),
        (NEAR, CLEAR, False, False, "PAST_A_HOLD"),
        (NEAR, NEAR, False, False, "UNHELD"),
        (NEAR, NEAR, False, True, "UNHELD"),
        (CLEAR, NEAR, True, False, "SHALLOW"),
        (NEAR, NEAR, True, False, "SHALLOW"),
        (NEAR, NEAR, True, True, "HIGHER_ORDER"),
        # What keeps everything that clearly holds the point is told from what does not.
        (FAR, CLEAR, False, False, "PAST_A_HOLD"),
        (FAR, FAR, False, False, "UNHELD"),
        (CLEAR, FAR, False, False, "UNHELD"),
        # Along a curved constraint, from 3e-5 to 1e-4 the square of the distance grows by
        # 100 / 9. A first fall of 1e-13 within 1e-4 would be 9e-15 within 3e-5 beside a
        # saddle, and seen there. One of 8e-14 would be 7.2e-15, and not seen. The first
        # fall decides: within 1e-6, where the square grows by 100 / 9 as well.
        (FAR, [0.0, 0.0, 0.0, 0.0, 0.0, 1e-13], True, False, "HIGHER_ORDER"),
        (FAR, [0.0, 0.0, 0.0, 0.0, 0.0, 8e-14], True, False, "SHALLOW"),
        (FAR, [0.0, 8e-14, 1e-9, 1e-9, 1e-9, 1e-9], True, False, "SHALLOW"),
        # Where the Lagrangian curves upward the point is no saddle, whatever the fall.
        (FAR, [0.0, 0.0, 0.0, 0.0, 0.0, 8e-14], True, True, "HIGHER_ORDER"),
        (FAR, FAR, False, True, "UNHELD"),
        # Nothing as low as the point the search starts from, which is in every box. A failed
        # search of the kept problem matters only where either problem has a lower point.
        (FAILED, CLEAR, False, False, "NOT_SEARCHED"),
        ([0.0, 0.0, 0.0, 0.0, -9e-15, 1e-9], CLEAR, False, False, "NOT_SEARCHED"),
        (FAR, FAILED, False, False, "NOT_SEARCHED"),
        (CLEAR, FAILED, False, False, "CLEAN"),
        # A search of the kept problem that failed and found a lower point says nothing of
        # the radius at which it failed.
        (CLEAR, [9e-15, 0.0, -np.inf, 0.0, 0.0, 0.0], False, False, "NOT_SEARCHED"),
        # No exactly feasible point beside it. Where only the kept problem has none, it has
        # no fall to show, as a search of it that failed: with nothing lower in the whole
        # problem nothing is lower in the kept one, whose points all meet the whole problem.
        (None, CLEAR, False, False, "NOT_FEASIBLE"),
        (FAR, None, False, False, "NOT_SEARCHED"),
        (CLEAR, None, False, False, "CLEAN"),
    ],
)
def test_a_result_that_turns_is_judged_by_where_the_lower_points_are(
    turned_results: ModuleType,
    whole: list[float] | None,
    kept: list[float] | None,
    is_curved: bool,
    curves_upward: bool,
    kind: str,
) -> None:
    verdicts = [
        turned_results.Verdict(moved=np.nan, polish=np.nan, falls=(), noise=np.nan)
        if falls is None
        else turned_results.Verdict(moved=0.0, polish=0.0, falls=tuple(falls), noise=1e-15)
        for falls in (whole, kept)
    ]

    found = turned_results.standing(*verdicts, is_curved, curves_upward)

    assert found == getattr(turned_results, kind)


def test_constraints_are_moved_to_a_point_only_where_it_violates_them(
    turned_results: ModuleType,
) -> None:
    # Margins u0 - 1/2 of an equality, u0 - 3/4 and u0 - 1/8 of two inequalities, at
    # u0 = 5/8: 1/8, -1/8 and 1/2. The first two are violated and moved to the point, the
    # inequality by two rounding errors of its terms 5/8 + 3/4 more, and the third keeps its
    # room.
    problem = turned_results.QuadraticProblem(
        curvature=np.zeros((1, 1)),
        slope=np.zeros(1),
        rates=np.ones((3, 1)),
        bounds=np.array([0.5, 0.75, 0.125]),
        bends=np.zeros((3, 1, 1)),
        is_equality=np.array([True, False, False]),
    )

    moved = turned_results.moved_to(problem, np.array([0.625]))

    further = 2.75 * np.finfo(np.float64).eps
    assert_allclose(moved.margins(np.array([0.625])), [0.0, further, 0.5], rtol=0.0, atol=1e-16)


def test_the_judge_measures_from_the_feasible_point_that_is_at_hand(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seed 5000227, start 2, of `sloped`, on which the third rehearsal of the bar failed. The
    # result violates a constraint by 7e-9, and the point of its proof is that far from it and
    # meets every one. By itself the judge begins from a point 4e-7 away that is 8e-14 higher,
    # comes down by half of that within 1e-7, and finds the rest of the way back as a fall.
    problem, point, proof = kept_result_of(turned_results, "sloped", 5000227, 2)
    known = turned_results.feasible_beside(problem, point, proof)

    def fall(known_point: np.ndarray | None) -> float:
        generator = np.random.default_rng(1)
        verdict = turned_results.judge(problem, point, generator, 4, 200, (3.0e-7,), known_point)
        assert verdict.cost == problem.cost(proof.point) or known_point is None
        (found,) = verdict.falls
        return float(found / verdict.noise)

    assert problem.violation(point) > 7.0e-9
    assert_allclose(known, proof.point, rtol=0.0, atol=0.0)
    assert fall(None) > 8.0
    assert_allclose(fall(known), 0.0, rtol=0.0, atol=1.0)
    given: list[Any] = []

    def judge(*_: Any, known: Any, **__: Any) -> Any:
        given.append(known)
        return turned_results.Verdict(0.0, 0.0, (0.0,) * 6, 1.0e-15)

    monkeypatch.setattr(turned_results, "judge", judge)
    turned_results.searched(problem, point, proof, 0)
    assert_allclose(given, [proof.point], rtol=0.0, atol=0.0)


def test_the_rounding_of_a_margin_counts_at_the_most_that_its_multiplier_can_be(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An equality and two inequalities in two variables that are off their limits, with the
    # gradients (3, 4), (1, 0) and (0, -1) and no curvature of their own. At (1/4, 1/4) the
    # first inequality is 0.75e-7 away and the second 1.5e-7, where a move of 1e-7 in each
    # variable changes either margin by 1e-7 at the most: it reaches the first and not the
    # second. The equality is 2e-6 off, further than such a move changes it by, and counts
    # all the same: it holds wherever the point is. The multipliers m of those two solve G' m = g,
    # with G their gradients as rows and g the gradient of the cost. A move dx changes g by
    # L dx, with L = [[2, 1/2], [1/2, 1]] the second derivatives of the cost, and so m by
    # inv(G') L dx. That matrix is [[1/8, 1/4], [13/8, -1/4]]: such a move changes the first
    # multiplier by at most 3/8 of 1e-7 and the second by 15/8 of it. The proof gives the
    # equality -1/4, whose size counts, and the inequality nothing: within 1e-7 it may hold
    # the minimum with 1.875e-7 all the same.
    problem = turned_results.QuadraticProblem(
        curvature=np.array([[2.0, 0.5], [0.5, 1.0]]),
        slope=np.zeros(2),
        rates=np.array([[3.0, 4.0], [1.0, 0.0], [0.0, -1.0]]),
        bounds=np.array([1.75 - 2.0e-6, 0.25 - 0.75e-7, -0.25 - 1.5e-7]),
        bends=np.zeros((3, 2, 2)),
        is_equality=np.array([True, False, False]),
    )
    point = np.array([0.25, 0.25])
    proof = turned_results.proof_of(problem, np.array([-0.25, 0.0, 0.0]), point)
    clean = turned_results.Verdict(0.0, 0.0, (0.0,) * 6, 0.0)
    monkeypatch.setattr(turned_results, "judge", lambda *_, **__: clean)

    largest = turned_results.largest_multipliers(problem, proof)
    verdict = turned_results.searched(problem, point, proof, 0)

    assert_allclose(problem.margins(point), [2.0e-6, 0.75e-7, 1.5e-7], rtol=1e-8)
    assert_allclose(largest[:2], [0.25 + 0.375e-7, 1.875e-7], rtol=1e-12)
    assert largest[2] == 0.0
    # The terms of the two margins that count are 3/4 + 1 + 7/4, less the 2e-6 of the bound,
    # and 1/4 + 1/4. Eight rounding errors of each are added to the noise of the cost, times
    # those multipliers.
    eight_roundings = 8.0 * np.finfo(np.float64).eps
    expected = eight_roundings * ((0.25 + 0.375e-7) * (3.5 - 2.0e-6) + 1.875e-7 * 0.5)
    assert_allclose(verdict.noise, expected, rtol=1e-7)


def test_a_fall_that_the_rounding_of_a_margin_buys_is_none(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seed 8008992, start 4, of `weak`, the one failure of the rehearsal of 2026-12-22 for
    # issue 84. The result has a cost of exactly zero, and its proof gives the curved
    # constraint no multiplier: the point of the proof is where the cost is least without the
    # constraint, 2.7e-8 past it. In rational arithmetic no feasible point is lower than the
    # result by more than 1.84e-20 (section 13.7 of docs/validation.md). The falls below are
    # those that the judge found on the problem with the constraint moved to the result,
    # between points whose margins are not negative as computed and are negative without
    # rounding, and its noise of the cost there. Within 1e-7 the constraint holds the minimum,
    # with a multiplier of up to what a move of 1e-7 changes it by: its gradient g along the
    # two variables off their limits, times the second derivatives L of the cost, over
    # g @ g, which is 4.0e-7 for a move of 1e-7 in every variable. Eight rounding errors of
    # the terms of the margin buy 2.6e-17 at that multiplier, and a fall counts from eight
    # times that on: 2.1e-16, as issue 101 of the repository has it.
    problem, point, proof = kept_result_of(turned_results, "weak", 8008992, 4)
    moved = turned_results.moved_to(problem, point)
    falls = (1.9e-20, 0.0, 1.4e-20, 1.0e-20, 1.8e-20, 2.3e-20)
    found = turned_results.Verdict(0.0, 0.0, falls, 1.0e-32)
    monkeypatch.setattr(turned_results, "judge", lambda *_, **__: found)

    verdict = turned_results.searched(moved, point, proof, 0)

    is_off = (proof.point > 0.0) & (proof.point < 1.0)
    gradient = problem.jacobian(proof.point)[0, is_off]
    turned = np.sum(np.abs(gradient @ problem.curvature[is_off]))
    by_a_move = 1.0e-7 * turned / (gradient @ gradient)
    assert not proof.multipliers.any()
    assert turned_results.first_fall(found) == 0
    assert_allclose(by_a_move, 4.0e-7, rtol=2e-2)
    assert_allclose(turned_results.largest_multipliers(moved, proof), [by_a_move], rtol=1e-12)
    # Kept on the two limits that hold the result, the problem has two constraints more than
    # the proof has multipliers, and the constraint counts with the same.
    kept = turned_results.kept_on(moved, point, proof.clear)
    assert kept.bounds.size == 3
    assert_allclose(turned_results.largest_multipliers(kept, proof), [by_a_move], rtol=1e-12)
    assert turned_results.searched(kept, point, proof, 0).noise == verdict.noise
    assert_allclose(8.0 * verdict.noise, 2.1e-16, rtol=2e-2)
    assert turned_results.has_searched(verdict)
    assert turned_results.first_fall(verdict) is None


def kept_like(name: str, scale: float) -> tuple[Any, np.ndarray]:
    """Return a result made of the numbers of a name, as `refined_with_proof` returns one."""
    _, numbers = name.split()
    seed, index = (float(number) for number in numbers.split("/"))
    result = SimpleNamespace(
        converged=seed != 13.0,
        point=np.array([seed, index]),
        multipliers=np.array([seed / scale]),
        message="not this one",
    )
    return result, np.array([seed + 0.5, index + 0.5])


def test_the_kept_results_are_made_again_in_the_order_of_their_names(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Two results that a file keeps and one named besides. Each is refined again, here by a
    # stand-in that makes its numbers of the seed and the start, with a scale of the cost of
    # 4 for which the refinement returns a quarter of the multiplier in the units of the
    # problem. The file then holds the three by family, seed and start, and the multipliers
    # in those units. Seed 13 is not converged by the stand-in: the run ends, and the file
    # is as it was.
    path = tmp_path / "kept.json"
    path.write_text(json.dumps({"weak 20/1": {}, "coupled 7/0": {}}))
    refined: list[str] = []

    def posed(family: str, seed: int) -> Any:
        starts = [(f"{family} {seed}/{index}", 4.0) for index in range(6)]
        return SimpleNamespace(problem=None, starts=starts)

    def refined_with_proof(_: Any, start: str, scale: float) -> Any:
        refined.append(start)
        return kept_like(start, scale)

    monkeypatch.setattr(turned_results, "posed", posed)
    monkeypatch.setattr(turned_results, "refined_with_proof", refined_with_proof)

    turned_results.keep(path, ["weak 3/5"])

    assert refined == ["coupled 7/0", "weak 3/5", "weak 20/1"]
    assert json.loads(path.read_text()) == {
        "coupled 7/0": {"point": [7.0, 0.0], "multipliers": [7.0], "held_point": [7.5, 0.5]},
        "weak 3/5": {"point": [3.0, 5.0], "multipliers": [3.0], "held_point": [3.5, 5.5]},
        "weak 20/1": {"point": [20.0, 1.0], "multipliers": [20.0], "held_point": [20.5, 1.5]},
    }
    assert list(json.loads(path.read_text())) == refined
    written = path.read_text()
    with pytest.raises(SystemExit, match="weak 13/2 is not verified by a proof: not this one"):
        turned_results.keep(path, ["weak 13/2"])
    assert path.read_text() == written


def test_the_command_that_keeps_results_takes_the_file_and_the_names(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[Path, list[str]]] = []
    monkeypatch.setattr(turned_results, "keep", lambda path, more: asked.append((path, more)))
    monkeypatch.setattr(sys, "argv", ["script", "keep", "kept.json", "weak 3/5", "weak 4/0"])

    turned_results.main()

    assert asked == [(Path("kept.json"), ["weak 3/5", "weak 4/0"])]


def test_a_constraint_that_is_violated_by_rounding_alone_is_moved_to_the_point(
    turned_results: ModuleType,
) -> None:
    # Seed 112, start 0, of `sloped`, at which the fifth run of the bar ended. Without rounding
    # both margins are zero at the result, and the second is computed as -1e-17. Its bound is
    # 0.51 and does not change by that, so that the judge began from a point 6.5e-7 away that
    # is 2.1e-13 higher, and found the way back.
    problem, point, proof = kept_result_of(turned_results, "sloped", 112, 0)

    moved = turned_results.moved_to(problem, point)
    kept = turned_results.kept_on(moved, point, proof.clear)

    assert list(turned_results.exact_margins(problem, point)) == [0, 0]
    assert problem.margins(point)[1] < 0.0
    assert not turned_results.is_exactly_feasible(problem, point)
    assert turned_results.is_exactly_feasible(moved, point)
    assert turned_results.is_exactly_feasible(kept, point)
    assert_allclose(moved.bounds, problem.bounds, rtol=1e-14)


def falling_bowl(turned_results: ModuleType, pull: float) -> Any:
    """Return the cost ``pull t - t**2`` over ``t >= 0``, with ``t`` one variable less 1/2."""
    return turned_results.QuadraticProblem(
        curvature=np.array([[-2.0]]),
        slope=np.array([pull + 1.0]),
        rates=np.ones((1, 1)),
        bounds=np.array([0.5]),
        bends=np.zeros((1, 1, 1)),
        is_equality=np.array([False]),
    )


@pytest.mark.parametrize(
    ("pull", "is_proven"), [(1.0, True), (0.5, True), (0.5 - 2.0e-12, False), (1.0e-3, False)]
)
def test_the_exact_proof_refuses_a_minimum_that_has_lower_ground_anywhere(
    turned_results: ModuleType, pull: float, is_proven: bool
) -> None:
    # t = 0 is a minimum that the constraint clearly holds, with the multiplier `pull`. The
    # cost at the limit t = 1/2 is pull / 2 - 1/4, and nowhere lower: it is above zero for a
    # pull of 1, zero for 1/2, and then 1e-12 and 0.2495 below zero. A fall counts from eight
    # times the noise that is given, 8e-15.
    problem = falling_bowl(turned_results, pull)
    point = np.array([0.5])
    proof = turned_results.proof_of(problem, np.array([pull]), point)

    assert (problem.cost(np.array([1.0])) < problem.cost(point) - 8.0e-15) != is_proven
    assert turned_results.is_proven(problem, point, proof, 1.0e-15) == is_proven


@pytest.mark.parametrize(
    ("pull", "is_proven"), [(1.0, True), (0.5, True), (0.5 - 1.0e-12, False), (0.3, False)]
)
def test_the_exact_proof_counts_the_pull_of_a_limit_once(
    turned_results: ModuleType, pull: float, is_proven: bool
) -> None:
    # pull t - t**2 / 2 for t from 0 to 1, which is the variable: t = 0 is a minimum that the
    # limit clearly holds, and the cost at t = 1 is pull - 1/2.
    problem = turned_results.QuadraticProblem(
        curvature=np.array([[-1.0]]),
        slope=np.array([pull]),
        rates=np.zeros((0, 1)),
        bounds=np.zeros(0),
        bends=np.zeros((0, 1, 1)),
        is_equality=np.zeros(0, dtype=bool),
    )
    point = np.array([0.0])
    proof = turned_results.proof_of(problem, np.zeros(0), point)

    assert turned_results.is_proven(problem, point, proof, 1.0e-15) == is_proven


def test_the_exact_proof_is_of_a_feasible_point_beside_the_result(
    turned_results: ModuleType,
) -> None:
    # Over t >= 0 the cost t + t**2 / 2 is least at zero. From t = -5e-8, which violates the
    # constraint within tolerance and whose cost is lower, the feasible point is zero, and the
    # multiplier answers for the difference.
    def over(curvature: float, slope: list[float], rates: list[float]) -> Any:
        size = len(slope)
        second = np.zeros((size, size))
        second[0, 0] = curvature
        half = np.full(size, 0.5)
        return turned_results.QuadraticProblem(
            curvature=second,
            slope=np.array(slope) - second @ half,
            rates=np.array([rates]),
            bounds=np.array([np.array(rates) @ half]),
            bends=np.zeros((1, size, size)),
            is_equality=np.array([False]),
        )

    problem, point = over(1.0, [1.0], [1.0]), np.array([0.5 - 5.0e-8])
    proof = turned_results.proof_of(problem, np.array([1.0 - 5.0e-8]), point)

    assert turned_results.is_proven(problem, point, proof, 1.0e-15)

    # The cost 1e8 t**2 / 2 over t + s / 1000 >= 0, from t = -5e-8 and s = 0 with the
    # multiplier zero. The feasible point beside it has a cost of up to 1.25e-7, and with
    # s = 5e-5 one of zero is within reach.
    problem, point = over(1.0e8, [0.0, 0.0], [1.0, 1.0e-3]), np.array([0.5, 0.5])
    beside = replace(problem, bounds=problem.bounds + 5.0e-8)
    proof = turned_results.proof_of(beside, np.zeros(1), point)

    assert beside.cost(np.array([0.5, 0.5 + 5.0e-5])) == beside.cost(point)
    assert not turned_results.is_proven(beside, point, proof, 1.0e-15)


def test_a_point_at_hand_that_is_feasible_needs_no_search(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # t >= 0 for t = x - 1/2. Where no search for a point on the constraint brings one, the
    # result is taken if it is feasible, else the point of its proof, else nothing.
    problem = turned_results.QuadraticProblem(
        curvature=np.zeros((1, 1)),
        slope=np.ones(1),
        rates=np.ones((1, 1)),
        bounds=np.array([0.5]),
        bends=np.zeros((1, 1, 1)),
        is_equality=np.array([False]),
    )
    met, missed = np.array([0.5]), np.array([0.5 - 5.0e-8])
    monkeypatch.setattr(turned_results, "onto_constraints", lambda *_: None)

    def beside(point: np.ndarray, of_the_proof: np.ndarray) -> Any:
        proof = turned_results.proof_of(problem, np.ones(1), of_the_proof)
        return turned_results.feasible_beside(problem, point, proof)

    np.testing.assert_array_equal(beside(met, missed), met)
    np.testing.assert_array_equal(beside(missed, met), met)
    assert beside(missed, missed) is None


@pytest.mark.parametrize("seed", range(20))
def test_the_bound_of_the_exact_proof_is_below_every_change(
    turned_results: ModuleType, seed: int
) -> None:
    # Second derivatives and a slope of small whole numbers, of any sign and with zeros, at
    # 300 steps of sixteenths, each evaluated without rounding.
    generator = np.random.default_rng(seed)
    size = int(generator.integers(1, 5))
    drawn = generator.integers(-3, 4, size=(size, size))
    second = turned_results.exact(drawn + drawn.T + 4.0 * np.diag(generator.integers(0, 3, size)))
    slope = turned_results.exact(generator.integers(-2, 3, size))

    bound = turned_results.least_change(second, slope, [False] * slope.size)

    for step in generator.integers(-16, 17, size=(300, size)):
        move = turned_results.exact(step / 16.0)
        assert slope @ move + move @ second @ move / 2 >= bound


def test_the_bound_of_the_exact_proof_is_the_least_change_of_a_bowl(
    turned_results: ModuleType,
) -> None:
    # (4 a**2 + 2 a b + 2 b**2) / 2 - a is least at (2, -1) / 7, where it is -1/7.
    second = turned_results.exact([[4.0, 1.0], [1.0, 2.0]])
    slope = turned_results.exact([-1.0, 0.0])

    bound = turned_results.least_change(second, slope, [False] * slope.size)

    assert (bound.numerator, bound.denominator) == (-1, 7)


def test_the_bound_of_the_exact_proof_puts_no_variable_further_than_it_can_move(
    turned_results: ModuleType,
) -> None:
    # 2 a**2 + 2**-60 b**2 / 2 - 2**-40 b is least at b = 2**20, where it is -1/2**21. For b of
    # at most 1 it is above -2**-40, which is what the rounding error of a curvature leaves.
    second = turned_results.exact([[4.0, 0.0], [0.0, 2.0**-60]])
    slope = turned_results.exact([0.0, -(2.0**-40)])

    assert turned_results.least_change(second, slope, [False] * slope.size) == -Fraction(1, 2**40)


REFINED_RESULTS: dict[str, dict[str, list[float]]] = json.loads(
    (REPOSITORY / "tests" / "data" / "refined_results.json").read_text()
)


def kept_result_of(turned_results: ModuleType, family: str, seed: int, index: int) -> Any:
    """Return the problem, the point and the proof of a result that is kept by its name.

    The point, the multipliers and the point of the proof are those that the refinement gave
    on the machine of the bar, where the command ``keep`` of the script writes them. Where
    sums are rounded otherwise the refinement of a seeded problem can end at another point,
    as runs of the tests on Linux showed of seed 401, start 0, of `coupled` and of seed
    4001408, start 2, of `tangled`. A test that judges a result, or proves something of it,
    takes it from here: none needs the refinement of a seeded problem to end where it did.
    """
    kept = REFINED_RESULTS[f"{family} {seed}/{index}"]
    point, multipliers, held_point = (
        np.array(kept[part]) for part in ("point", "multipliers", "held_point")
    )
    problem = turned_results.posed(family, seed).problem
    return problem, point, turned_results.proof_of(problem, multipliers, held_point)


@pytest.mark.parametrize("size", [1.0, 1.0e3, 1.0e6])
def test_the_exact_proof_is_not_content_with_a_point_that_is_feasible_but_for_rounding(
    turned_results: ModuleType, size: float
) -> None:
    # Minimize w over a p + b q - c + w + k u >= 0, from u = w = 0 and p = q = 1, with c the
    # sum of a and b as floating-point numbers give it, which is larger than it is. The margin
    # there is zero but for rounding, and below zero. Every feasible point within 1e-7 has a
    # cost above zero, and with u = 2e-5 one of zero is feasible.
    generator = np.random.default_rng(1)
    pairs = size * generator.uniform(1.0, 2.0, (300, 2))
    lost = [Fraction(float(a)) + Fraction(float(b)) - Fraction(float(a + b)) for a, b in pairs]
    first, second = pairs[lost.index(min(lost))]
    problem = turned_results.QuadraticProblem(
        curvature=np.zeros((4, 4)),
        slope=np.array([0.0, 1.0, 0.0, 0.0]),
        rates=np.array([[-float(min(lost)) * 1.0e5, 1.0, first, second]]),
        bounds=np.array([first + second]),
        bends=np.zeros((1, 4, 4)),
        is_equality=np.array([False]),
    )
    point = np.array([0.0, 0.0, 1.0, 1.0])
    proof = turned_results.proof_of(problem, np.zeros(1), point)

    assert problem.margins(point)[0] == 0.0
    assert turned_results.exact_margins(problem, point)[0] < 0
    further = np.array([2.0e-5, 0.0, 1.0, 1.0])
    assert turned_results.exact_margins(problem, further)[0] >= 0
    assert problem.cost(further) == 0.0
    assert not turned_results.is_proven(problem, point, proof, 0.0)


def answers_of_the_rule(problem: Any, point: Any) -> list[Any]:
    """Ask the rule of every set of limits and constraints that balances the gradient."""
    expansion = _active_set._expand(problem.scaled(), point, 1.0)
    working = _active_set._working_set(expansion)
    candidates = _active_set._release(expansion, working, 0).candidates
    assert candidates
    return [
        _active_set._multipliers_once_held(expansion, working.limit_sign, candidate)
        for candidate in candidates
    ]


@pytest.mark.parametrize(
    ("held_count", "place"), [(50, 0.07), (100, 0.07), (100, 0.1), (100, 0.15)]
)
def test_what_rounding_loses_over_many_held_variables_counts(
    turned_results: ModuleType, held_count: int, place: float
) -> None:
    # `weakly_held_minimum` of tests/test_active_set.py beside p, which is level, and variables
    # that the limit 1 holds. The first of them is coupled to p by -1, and the others by just
    # less than half a rounding error of 1 each, all of which a sum over them loses. The slope
    # along p that is left is up to 5e-15, where the cost is known to 2e-15.
    size, half_rounding = held_count + 3, 2.0**-53
    curvature = np.zeros((size, size))
    curvature[1, 1], curvature[0, 1], curvature[1, 0] = 1.0, 0.1, 0.1
    curvature[2, 3:] = curvature[3:, 2] = -0.99 * half_rounding
    curvature[2, 3] = curvature[3, 2] = -1.0
    point = np.concatenate([[0.01, 0.01, place], np.ones(held_count)])
    slope = np.full(size, -1.0e-6)
    slope[:2] = np.array([0.0, 1.0e-7]) - curvature[:2, :2] @ point[:2]
    slope[2] = -(curvature @ point)[2]
    bends = np.zeros((1, size, size))
    bends[0, 0, 0] = -2.0e5
    rates = np.zeros((1, size))
    rates[0, :2] = 2.0e5 * 0.01, 1.0
    bounds = rates @ point + 0.5 * np.einsum("i,kij,j->k", point, bends, point)
    problem = turned_results.QuadraticProblem(
        curvature, slope, rates, bounds, bends, np.array([False])
    )

    assert answers_of_the_rule(problem, point) == [None]


@pytest.mark.parametrize(("held_count", "bend"), [(2, 0.0), (50, 1.7)])
def test_the_margins_at_the_point_of_a_proof_are_known_to_their_rounding(
    turned_results: ModuleType, held_count: int, bend: float
) -> None:
    # `weakly_held_minimum` beside the cost t - c s**2 / 2 over t >= s**2 / 2 - g(z), with the
    # multiplier 1, for c = 1/2 and for 0.95, and g a function of variables on their upper
    # limits that is zero at the point as it is computed. Without rounding it is R there, for a
    # linear g of two terms of 1e6 and for a quadratic one of 2,500 terms. A step of s by
    # sqrt(2 R) is then feasible, and lower by c R. The rule takes the margins as they are
    # computed, and this is what it cannot see: no more than the rounding of their terms.
    size = held_count + 4
    curvature, rates, bends = np.zeros((size, size)), np.zeros((2, size)), np.zeros((2, size, size))
    curvature[:2, :2] = [[0.0, 0.1], [0.1, 1.0]]
    curvature[2, 2] = -0.95 if bend else -0.5
    point = np.array([0.5] * 4 + [1.0] * held_count)
    bends[0, 0, 0], bends[1, 2, 2], bends[1, 4:, 4:] = -2.0e5, -1.0, bend
    rates[0, :2], rates[1, 2:4] = (1.0e5, 1.0), (0.5, 1.0)
    rates[1, 4:] = 1.0 - bend * held_count if bend else (1200000.1, 1500000.7)
    slope = np.zeros(size)
    slope[1], slope[3] = 1.0e-7, 1.0
    problem = turned_results.QuadraticProblem(
        curvature, slope - curvature @ point, rates, np.zeros(2), bends, np.zeros(2, dtype=bool)
    )
    problem = replace(problem, bounds=problem.margins(point))

    (multipliers,) = answers_of_the_rule(problem, point)

    margin = float(turned_results.exact_margins(problem, point)[1])
    terms = turned_results.margin_terms(problem, point)[1]
    assert multipliers is not None
    assert_allclose(multipliers, [1.0e-7, 1.0], rtol=1e-6)
    assert_allclose(problem.margins(point), np.zeros(2), rtol=0.0, atol=0.0)
    assert margin > 1.0e-11
    assert margin < 0.5 * (size**2 + size + 1) * np.finfo(np.float64).eps * terms


def nearly_dependent_equalities(turned_results: ModuleType, is_met: bool) -> tuple[Any, Any]:
    """Return the kept problem with 60 equalities, or the one that no step closes, and `lower`."""
    kept = np.load(REPOSITORY / "tests" / "data" / "nearly_dependent_equalities.npz")
    count, size = kept["rates"].shape
    bends = np.zeros((count, size, size))
    bends[0, 0, 0] = float(kept["bend"])
    prefix = "" if is_met else "unmet_"
    problem = turned_results.QuadraticProblem(
        curvature=kept[f"{prefix}curvature"],
        slope=kept[f"{prefix}slope"],
        rates=kept["rates"],
        bounds=kept[f"{prefix}bounds"],
        bends=bends,
        is_equality=np.arange(count) > 0,
    )
    return problem, kept["lower"]


@pytest.mark.parametrize("is_met", [True, False])
def test_equalities_that_nearly_depend_on_one_another_prove_nothing(
    turned_results: ModuleType, is_met: bool
) -> None:
    # 60 equalities on 61 variables beside `weakly_held_minimum`, from the reader who was asked
    # to break the rule during the third run of its bar. Their gradients are independent as far
    # as the refinement can tell, and their least singular value is 7e-15. Along the one
    # direction that they leave open the cost falls by 2e-6, at the point `lower`. And with
    # other bounds, which are off by 5e-8, no step closes the equalities, and nothing said so.
    problem, lower = nearly_dependent_equalities(turned_results, is_met)
    point = np.full(lower.size, 0.5)

    if is_met:
        assert problem.violation(lower) < 1.0e-15
        assert problem.cost(lower) < problem.cost(point) - 2.0e-6
    else:
        assert problem.violation(point) > 1.0e-8
    assert answers_of_the_rule(problem, point) == [None]


def test_the_multipliers_of_a_proof_balance_the_gradient_at_its_point(
    turned_results: ModuleType,
) -> None:
    # Without rounding, at the point of the proof of a result whose cost has terms of about
    # 1/2. The multipliers of the point that a last step of 1e-13 leads to leave 3e-13.
    problem, point, proof = kept_result_of(turned_results, "tangled", 1000788, 5)
    x, multipliers = map(turned_results.exact, (proof.point, proof.multipliers))
    curvature, rates, bends = map(
        turned_results.exact, (problem.curvature, problem.rates, problem.bends)
    )

    left = curvature @ x + turned_results.exact(problem.slope)
    left = left - multipliers @ (rates + bends @ x)

    is_free = (point > 0.0) & (point < 1.0)
    largest = float(max(abs(component) for component in left[is_free]))
    assert_allclose(largest, 0.0, rtol=0.0, atol=1e-13)


COUNTEREXAMPLES = json.loads(
    (REPOSITORY / "tests" / "data" / "weak_bound_counterexamples.json").read_text()
)


def kept_problem(turned_results: ModuleType, entry: dict[str, Any]) -> Any:
    """Return the problem of one of `COUNTEREXAMPLES`."""
    return turned_results.QuadraticProblem(
        curvature=np.array(entry["H"]),
        slope=np.array(entry["g"]),
        rates=np.array(entry["A"]),
        bounds=np.array(entry["b"]),
        bends=np.array(entry["C"]),
        is_equality=np.array(entry["is_equality"]),
    )


def assert_nothing_verified_can_fall(
    scripts: tuple[ModuleType, ModuleType], problem: Any, start: Any, scale: float
) -> None:
    """Refine from a start, and ask every condition of a proof that verifies the point.

    Where the point is verified without a proof, the judge is asked: it finds no lower point
    within 1e-4. ``scripts`` has the script of the results that turn and that of those that
    leave.
    """
    turned_results, left_results = scripts
    result, held_point = turned_results.refined_with_proof(problem, np.array(start), scale)
    if not result.converged:
        return
    if held_point is None:
        assert left_results.new_ground(problem, result, scale, 0).kind == left_results.NOTHING
        return
    multipliers = np.asarray(result.multipliers) * scale
    proof = turned_results.proof_of(problem, multipliers, held_point)
    assert turned_results.failing_condition(problem, result.point, proof) is None


@pytest.mark.parametrize(
    ("conclusions", "is_noted"),
    [
        # A search that asks for the point and proves nothing by it.
        ([[False]], False),
        # A proof, alone and after a candidate for which it does not hold.
        ([[True]], True),
        ([[False, True]], True),
        # A proof at a conclusion that the run goes on from, and none at the last.
        ([[True], [False]], False),
    ],
)
def test_the_point_of_a_proof_is_noted_with_its_multipliers_and_for_the_last_conclusion(
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    conclusions: list[list[bool]],
    is_noted: bool,
) -> None:
    # Stand-ins for the refinement. Each conclusion asks `_multipliers_once_held` of some
    # candidates, which are True here where the proof holds, and then asks `_held_point` for
    # the point as the search for a lower point does, which proves nothing by it. The point
    # is that of a proof only where multipliers came with it, in the conclusion that ends the
    # run.
    module = turned_results._active_set
    held = (SimpleNamespace(point=np.array([0.25])), None)

    def conclusion(candidates: list[bool]) -> None:
        for candidate in candidates:
            module._multipliers_once_held(None, None, candidate)
        module._held_point(None, None)

    def refine(*_: Any) -> str:
        for candidates in conclusions:
            module._conclusion(candidates)
        return "the result"

    monkeypatch.setattr(module, "_held_point", lambda *_: held)
    monkeypatch.setattr(
        module, "_multipliers_once_held", lambda *asked: np.ones(1) if asked[2] else None
    )
    monkeypatch.setattr(module, "_conclusion", conclusion)
    monkeypatch.setattr(module, "refine", refine)
    problem = SimpleNamespace(scaled=lambda: "the problem as refine takes it")

    result, point = turned_results.refined_with_proof(problem, np.zeros(1), 1.0)

    assert result == "the result"
    assert (point is not None) == is_noted
    assert point is None or point.tolist() == [0.25]


@pytest.mark.parametrize(
    ("held_point", "kind", "is_met"),
    [
        (None, "NOTHING", True),
        (None, "LOWER", False),
        (None, "UNDECIDED", False),
        # With a proof the judge is not asked, and the conditions of the proof are.
        ([0.5], "LOWER", True),
    ],
)
def test_a_result_that_is_verified_without_a_proof_is_put_to_the_judge(
    turned_results: ModuleType,
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    held_point: list[float] | None,
    kind: str,
    is_met: bool,
) -> None:
    # What `assert_nothing_verified_can_fall` asks of a converged result, with stand-ins for
    # the refinement, for the judge and for the conditions of a proof, which hold here.
    result = SimpleNamespace(converged=True, point=np.array([0.5]), multipliers=np.ones(1))
    held = None if held_point is None else np.array(held_point)
    ground = left_results.Ground(getattr(left_results, kind), 0.0, 0.0, 0.0)
    monkeypatch.setattr(turned_results, "refined_with_proof", lambda *_: (result, held))
    monkeypatch.setattr(turned_results, "proof_of", lambda *_: "the proof")
    monkeypatch.setattr(turned_results, "failing_condition", lambda *_: None)
    monkeypatch.setattr(left_results, "new_ground", lambda *_: ground)
    scripts = (turned_results, left_results)

    if is_met:
        assert_nothing_verified_can_fall(scripts, "the problem", [0.5], 2.0)
    else:
        with pytest.raises(AssertionError):
            assert_nothing_verified_can_fall(scripts, "the problem", [0.5], 2.0)


@pytest.mark.parametrize(
    "entry", COUNTEREXAMPLES, ids=[entry["found"] for entry in COUNTEREXAMPLES]
)
def test_the_counterexamples_of_the_searches_are_not_verified(
    turned_results: ModuleType, left_results: ModuleType, entry: dict[str, Any]
) -> None:
    # Problems of the generators that the reviewer of the pull request and the searches after
    # the review wrote, named by the generator, the seed and the start. An earlier form of the
    # rule verified each, where the Lagrangian of its proof falls by `fall` along what is open,
    # in 40-digit arithmetic. Section 13.7 of docs/validation.md has what let each pass. A
    # start that is left for a lower place may converge there, by a proof or without one.
    problem = kept_problem(turned_results, entry)
    scripts = (turned_results, left_results)

    assert_nothing_verified_can_fall(scripts, problem, entry["start"], entry["scale"])


@pytest.mark.parametrize(
    ("family", "seed", "index"),
    [
        ("sloped", 1000079, 2),
        ("sloped", 1000108, 3),
        ("sloped", 1000219, 2),
        ("sloped", 1000537, 2),
        ("sloped", 1000619, 5),
        ("sloped", 1000669, 5),
        ("sloped", 1000732, 4),
        ("sloped", 1000804, 3),
        ("sloped", 1000837, 4),
        ("sloped", 1001126, 3),
        ("sloped", 1001315, 2),
        ("sloped", 1001566, 5),
        ("sloped", 1001574, 5),
        ("sloped", 1001629, 2),
        ("sloped", 1001648, 2),
        ("sloped", 1001674, 5),
        ("sloped", 1001688, 2),
        ("tangled", 1000788, 5),
        ("tangled", 1001372, 4),
        ("tangled", 1001512, 3),
        ("tangled", 1003148, 1),
        ("tangled", 1004483, 3),
        ("tangled", 1004702, 3),
        ("tangled", 1004926, 4),
        ("tangled", 1004958, 1),
    ],
)
def test_the_counterexamples_of_the_families_are_not_verified(
    turned_results: ModuleType, left_results: ModuleType, family: str, seed: int, index: int
) -> None:
    # As above, of the two families that were added to the bar for them. Seeds from 1,000,000
    # on are in no case of the bar.
    case = turned_results.posed(family, seed)
    start, scale = case.starts[index]

    assert_nothing_verified_can_fall((turned_results, left_results), case.problem, start, scale)


@pytest.mark.parametrize("index", [0, 1, 2, 3, 5])
def test_a_point_is_verified_by_nothing_that_holds_it_the_wrong_way(
    turned_results: ModuleType, index: int
) -> None:
    # Seed 22589 of `weak`, at which the fourth run of the bar ended. With the first constraint
    # alone and the third variable on its limit, the cost pulls that variable off the limit by
    # 1.6e-8. Its curvature there is 8, so that the minimum is 2e-9 from the limit and lower by
    # 3.3e-17, which no measure of the fall can tell. The set that leaves the variable free
    # verifies the point, with a multiplier that differs by 2e-5 of itself. The results are
    # those that the refinement gave on the machine of the bar.
    problem, point, proof = kept_result_of(turned_results, "weak", 22589, index)

    assert_allclose(point, [0.5, 0.75, 1.0], rtol=0.0, atol=1.0e-7)
    assert proof.point[2] < 1.0
    assert turned_results.failing_condition(problem, point, proof) is None


@pytest.mark.parametrize("seed", range(20))
def test_the_bound_over_steps_of_one_sign_is_below_every_change(
    turned_results: ModuleType, seed: int
) -> None:
    # As for steps of both signs, with the components of every other variable from 0 to 1.
    generator = np.random.default_rng(seed)
    size = int(generator.integers(2, 6))
    drawn = generator.integers(-3, 4, size=(size, size))
    second = turned_results.exact(drawn + drawn.T + 4.0 * np.diag(generator.integers(0, 3, size)))
    slope = turned_results.exact(generator.integers(-2, 5, size))
    is_one_sided = [index % 2 == 0 for index in range(size)]

    bound = turned_results.least_change(second, slope, is_one_sided)

    for drawn_step in generator.integers(-16, 17, size=(300, size)):
        step = np.where(is_one_sided, np.abs(drawn_step), drawn_step)
        move = turned_results.exact(step / 16.0)
        assert slope @ move + move @ second @ move / 2 >= bound


@pytest.mark.parametrize("is_kept", [True, False])
@pytest.mark.parametrize("seed", range(12))
def test_no_feasible_step_is_lower_than_the_bound_of_any_multipliers(
    turned_results: ModuleType, seed: int, is_kept: bool
) -> None:
    # Random problems of four variables in eighths, with the point at 1/2 in three of them and at
    # 0 in the last, and two constraints that it meets with a margin of up to 1/32: w >= or = a
    # quadratic of the others. For steps of up to 1/4 that are feasible without rounding, the
    # cost changes by no less than the bound, whatever multipliers it is worked out with. One of
    # an inequality that would be negative is taken for zero.
    bound_module = sys.modules[turned_results.is_proven_within.__module__]
    generator = np.random.default_rng(seed)
    drawn = generator.integers(-8, 9, size=(3, 4, 4)) / 8.0
    second = drawn[0] + drawn[0].T
    bends = drawn[1:] + np.transpose(drawn[1:], (0, 2, 1))
    bends[:, 2:] = bends[:, :, 2:] = 0.0
    point = np.array([0.5, 0.5, 0.5, 0.0])
    rates = np.hstack([generator.integers(-8, 9, size=(2, 2)) / 8.0, np.eye(2)])
    values = rates @ point + 0.5 * np.einsum("i,kij,j->k", point, bends, point)
    values -= generator.integers(0, 3, size=2) / 64.0
    slope = generator.integers(-8, 9, size=4) / 8.0
    problem = turned_results.QuadraticProblem(
        second, slope, rates, values, bends, np.array([False, False])
    )
    hold = turned_results.Hold(np.array([True, True]), np.zeros(4, dtype=bool))
    multipliers = generator.integers(0, 9, size=2) / 8.0
    steps = bound_module._Steps(problem, point, multipliers, hold, 0.25, is_kept)
    shifts = generator.integers(-16, 17, size=(12, 2)) / 8.0
    highest = max(steps.exact_bound(shift, steps.box) for shift in shifts)

    feasible_count = 0
    for first in generator.integers(-16, 17, size=(400, 4)) / 64.0:
        place = point + first
        room = 0.0 if is_kept else np.abs(generator.integers(0, 5, size=2)) / 64.0
        place[2:] += np.array(room) - problem.margins(place)
        if np.any(np.abs(place - point) > 0.25) or place[3] < 0.0:
            continue
        margins = turned_results.exact_margins(problem, place)
        assert np.all(margins == 0) if is_kept else np.all(margins >= 0)
        feasible_count += 1
        ends = [turned_results.exact(end) for end in (place, point)]
        matrix, line = turned_results.exact(second), turned_results.exact(slope)
        costs = [line @ end + end @ matrix @ end / 2 for end in ends]
        assert costs[0] - costs[1] >= highest
    assert feasible_count > 10


def test_the_bound_counts_the_room_of_the_point_and_takes_no_negative_multiplier(
    turned_results: ModuleType,
) -> None:
    # The cost t over t >= 0 from t = 1/4 with the multiplier 1: the Lagrangian is level, and the
    # cost can fall by 1/4, which is the margin there times the multiplier. With the multiplier
    # zero it can fall by the slope times the step of 1/2. One of -1 would be no multiplier of
    # an inequality, and counts as zero.
    bound_module = sys.modules[turned_results.is_proven_within.__module__]
    problem = turned_results.QuadraticProblem(
        curvature=np.zeros((1, 1)),
        slope=np.ones(1),
        rates=np.ones((1, 1)),
        bounds=np.array([0.5]),
        bends=np.zeros((1, 1, 1)),
        is_equality=np.array([False]),
    )
    hold = turned_results.Hold(np.array([False]), np.array([False]))
    steps = bound_module._Steps(problem, np.array([0.75]), np.ones(1), hold, 0.5, False)

    assert steps.exact_bound(np.zeros(1), steps.box) == -Fraction(1, 4)
    assert steps.exact_bound(np.array([-1.0]), steps.box) == -Fraction(1, 2)
    assert steps.exact_bound(np.array([-2.0]), steps.box) == -Fraction(1, 2)


def along_a_curve(turned_results: ModuleType, second: float, third: float) -> tuple[Any, Any]:
    """Return a problem that falls by a given power along a curved constraint, and its proof.

    With ``u``, ``z`` and ``q`` the variables less 1/2, the cost ``q - (1 + second) u**2 / 2 -
    third u z`` over ``q >= u**2 / 2`` and ``z = u**2 / 2``. On the two it is
    ``-second u**2 / 2 - third u**3 / 2``.
    """
    half = np.full(3, 0.5)
    curvature = np.zeros((3, 3))
    curvature[0, 0] = -1.0 - second
    curvature[0, 1] = curvature[1, 0] = -third
    bends = np.zeros((2, 3, 3))
    bends[:, 0, 0] = -1.0
    rates = np.array([[0.5, 0.0, 1.0], [0.5, 1.0, 0.0]])
    problem = turned_results.QuadraticProblem(
        curvature=curvature,
        slope=np.array([0.0, 0.0, 1.0]) - curvature @ half,
        rates=rates,
        bounds=rates @ half - 0.125,
        bends=bends,
        is_equality=np.array([False, True]),
    )
    return problem, turned_results.proof_of(problem, np.array([1.0, 0.0]), half)


def test_a_saddle_along_a_curved_constraint_still_fails(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fall c u**2 / 2 of a saddle, for c = 2e-3, is 1e-13 within 1e-5 and 9e-15 within 3e-6,
    # where the judge sees no less than 1.4e-14. The search alone cannot tell it from the fall
    # 2e2 u**3 / 2 = 1e-13, which is 2.7e-15 there. Exact arithmetic can. The falls are those of
    # the two costs, and the noise is eight rounding errors of 1.
    # The last saddle falls by 2e-14 within 1e-5, and the judge finds that and eight times its
    # noise. As a square from there it would fall by 3.1e-15 within 3e-6, where it does by 2e-15.
    # The proof is looked for from the first start alone here. No start gives one of a saddle,
    # each start that fails takes seconds, and the other starts have a test of their own.
    monkeypatch.setattr(turned_results, "OTHER_STARTS", 0)

    def kind_of(second: float, third: float, found_too_much: float = 0.0) -> str:
        problem, proof = along_a_curve(turned_results, second, third)
        falls = tuple(
            0.5 * second * radius**2 + 0.5 * third * radius**3 + found_too_much * (radius > 5.0e-6)
            for radius in turned_results.RADII
        )
        verdict = turned_results.Verdict(
            moved=0.0, polish=0.0, falls=falls, noise=1.8e-15, cost=problem.cost(proof.point)
        )
        monkeypatch.setattr(turned_results, "searched", lambda *_: verdict)
        kind: str = turned_results.found_by_judge(problem, proof.point, proof, 0)[0]
        return kind

    assert kind_of(2.0e-3, 0.0) == turned_results.SHALLOW
    assert kind_of(0.0, 2.0e2) == turned_results.HIGHER_ORDER + turned_results.BY_PROOF
    assert kind_of(4.0e-4, 0.0, 8.0 * 1.8e-15) == turned_results.SHALLOW


@pytest.mark.parametrize(
    ("seed", "index", "radius", "limit", "is_proven"),
    [
        (3000745, 5, 3.2e-6, 4.3e-15, True),
        (3000745, 5, 1.0e-5, 5.3e-14, False),
        (4001408, 2, 3.2e-6, 2.6e-15, True),
        (4001408, 2, 3.0e-5, 7.8e-14, False),
    ],
)
def test_the_exact_bound_within_a_radius_tells_where_lower_ground_begins(
    turned_results: ModuleType,
    seed: int,
    index: int,
    radius: float,
    limit: float,
    is_proven: bool,
) -> None:
    # The two results of `tangled` that line 6 could not tell from a saddle in two rehearsals of
    # the bar. Along the kept constraints the first falls as the cube of the distance, by 5.4e-14
    # within 1e-5, and the second not at all within 1e-5 and by 7.9e-14 within 3e-5, where
    # another minimum is. For the second the proof within 1.02e-5 is found in 23 boxes on the
    # machine of the bar, and not from the first start of the search on another, where sums are
    # rounded otherwise: it is asked for within 3.2e-6 here, where the first box does. The
    # multipliers and the point of each proof are kept as the refinement gave them on the machine
    # of the bar: on four of the five runners of the tests on Linux the refinement of the second
    # ended at another point and did not verify it.
    problem, _, proof = kept_result_of(turned_results, "tangled", seed, index)

    found = turned_results.is_proven_within(
        problem, proof.point, proof.multipliers, proof.clear, radius, limit, is_kept=True
    )

    assert found == is_proven


def held_with_a_coupling(turned_results: ModuleType, ratio: float) -> tuple[Any, Any]:
    """Return a problem whose lower ground begins a given distance past a bound, and a proof.

    With ``a`` and ``v`` the variables less 1/2, the cost ``m v - a v`` over ``v >= 0``. A move
    of 1e-7 changes the multiplier ``m`` by 1e-7, and ``m`` is ``ratio`` times that. With
    ``a = v = t`` the cost is ``t (m - t)``, which is lower than at zero from ``t = m`` on.
    """
    multiplier = ratio * 1.0e-7
    half = np.full(2, 0.5)
    curvature = np.array([[0.0, -1.0], [-1.0, 0.0]])
    problem = turned_results.QuadraticProblem(
        curvature=curvature,
        slope=np.array([0.0, multiplier]) - curvature @ half,
        rates=np.array([[0.0, 1.0]]),
        bounds=np.array([0.5]),
        bends=np.zeros((1, 2, 2)),
        is_equality=np.array([False]),
    )
    return problem, turned_results.proof_of(problem, np.array([multiplier]), half)


@pytest.mark.parametrize("further", [1.0e-12, 0.0])
@pytest.mark.parametrize(
    ("ratio", "radius"), [(2.5, 2.0e-7), (2.05, 2.0e-7), (1.9, 1.0e-7), (0.63, 5.0e-8)]
)
def test_a_lower_point_within_the_first_radius_past_a_hold_is_listed_with_a_proven_radius(
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    ratio: float,
    radius: float,
    further: float,
) -> None:
    # Off the bound, on its feasible side, the cost is lower from ``ratio`` times 1e-7 on, and
    # within r by r (r - ratio 1e-7), which counts from 8e-16 on. The judge finds the lower
    # point within 3e-7, in the whole problem alone, and exact arithmetic shows that none is
    # within 2e-7 of the first two, within 1e-7 of the third and within 5e-8 of the last,
    # which the script is made to take for clearly held. A lower point within 3e-7 is one
    # that leaves the bound also where the wider searches of the judge did not come back to it.
    problem, proof = held_with_a_coupling(turned_results, ratio)
    held = turned_results.Hold(np.array([True]), np.zeros(2, dtype=bool))
    proof = proof._replace(clear=held)
    lower = 3.0e-7 * (3.0e-7 - ratio * 1.0e-7)
    found = turned_results.Verdict(0.0, 0.0, (lower, *(further,) * 5), 1.0e-16)
    nothing = turned_results.Verdict(0.0, 0.0, (0.0,) * 6, 1.0e-16)
    verdicts = iter([found, nothing])
    monkeypatch.setattr(turned_results, "searched", lambda *_: next(verdicts))

    kind, detail = turned_results.found_by_judge(problem, proof.point, proof, 0)

    assert lower > 8.0e-16
    assert kind == turned_results.PAST_A_HOLD + turned_results.WITHIN_FIRST
    assert detail.endswith(f"proven radius: {radius:.0e}")


def test_a_proven_radius_is_about_the_feasible_point_beside_the_result(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The point of a proof may be off the feasible point beside the result, from which a fall
    # is counted. Here it violates the bound by 2e-9, and so is lower than the result by
    # 1.97e-7 * 2e-9 = 3.9e-16. Within 2e-7 of the result, which is 2.02e-7 of that point along
    # a, the cost falls by 2e-7 * (2.02e-7 - 1.97e-7) = 1e-15 from the result, which counts, so
    # that the radius is 1e-7. From the point of the proof the fall is 6.1e-16, which would not
    # count, and within 2e-7 of that point it is less.
    problem, proof = held_with_a_coupling(turned_results, 1.97)
    result = proof.point
    held = turned_results.Hold(np.array([True]), np.zeros(2, dtype=bool))
    moved = turned_results.proof_of(problem, proof.multipliers, result + np.array([0.0, -2.0e-9]))
    found = turned_results.Verdict(0.0, 0.0, (2.0e-14, *(0.0,) * 5), 1.0e-16)
    nothing = turned_results.Verdict(0.0, 0.0, (0.0,) * 6, 1.0e-16)
    verdicts = iter([found, nothing])
    monkeypatch.setattr(turned_results, "searched", lambda *_: next(verdicts))

    kind, detail = turned_results.found_by_judge(problem, result, moved._replace(clear=held), 0)

    assert kind == turned_results.PAST_A_HOLD + turned_results.WITHIN_FIRST
    assert detail.endswith("proven radius: 1e-07")


def test_a_lower_point_within_the_first_radius_is_listed_where_no_radius_is_proven(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With the multiplier 5e-10 the cost is lower from 5e-10 on, and within 1e-8 by 9.5e-17,
    # which counts where the judge has the noise 1e-18: no radius is left. No distance follows
    # from the conditions of a proof, so that the result passes and is listed as that.
    problem, proof = held_with_a_coupling(turned_results, 5.0e-3)
    held = turned_results.Hold(np.array([True]), np.zeros(2, dtype=bool))
    proof = proof._replace(clear=held)
    found = turned_results.Verdict(0.0, 0.0, (8.0e-14, *(0.0,) * 5), 1.0e-18)
    nothing = turned_results.Verdict(0.0, 0.0, (0.0,) * 6, 1.0e-18)
    verdicts = iter([found, nothing])
    monkeypatch.setattr(turned_results, "searched", lambda *_: next(verdicts))

    kind, detail = turned_results.found_by_judge(problem, proof.point, proof, 0)

    assert kind == turned_results.PAST_A_HOLD + turned_results.WITHIN_FIRST
    assert not kind.startswith(turned_results.FAILS)
    assert detail.endswith("proven radius: none down to 1e-8")


def test_a_lower_point_along_what_holds_the_result_is_none_past_it(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The same with the lower point in the kept problem too. It is not past a bound, and no
    # constraint is curved: the result fails, and no proof is asked.
    problem, proof = held_with_a_coupling(turned_results, 2.5)
    found = turned_results.Verdict(0.0, 0.0, (1.5e-14,) * 6, 1.0e-16)
    monkeypatch.setattr(turned_results, "searched", lambda *_: found)
    monkeypatch.setattr(turned_results, "is_proven_within", lambda *_, **__: True)

    assert turned_results.found_by_judge(problem, proof.point, proof, 0)[0] == turned_results.UNHELD


@pytest.mark.parametrize(
    ("level", "first", "kept_falls", "radius"),
    [
        (0.1, 9.0e-15, (2.4e-14, 6.0e-13, 7.1e-12, 4.4e-11, 2.3e-10, 1.4e-9), "1e-07"),
        (0.1, 0.0, (2.4e-14, 6.0e-13, 7.1e-12, 4.4e-11, 2.3e-10, 1.4e-9), "1e-07"),
        (0.22, 3.6e-15, (3.6e-15, 3.9e-13, 6.7e-12, 4.3e-11, 2.3e-10, 1.4e-9), "2e-07"),
    ],
)
def test_a_minimum_with_lower_ground_along_the_curved_constraint_that_holds_it_passes(
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    level: float,
    first: float,
    kept_falls: tuple[float, ...],
    radius: str,
) -> None:
    # A result that passes line 5 only since the first radius is judged as every other, from
    # the review of 2026-12-22. With u, v the first two variables less 0.02 and s, w the others
    # less 0.05, the cost is m1 v + v**2 / 2 + u v / 10 + m w + (e - m k) s**2 / 2 + s w, over
    # v >= k1 u**2 / 2, which holds the point weakly, so that the result turns, and
    # w >= k s**2 / 2, which holds it clearly: m = 1e-6 is five times what a move of 1e-7 of s
    # and of w changes it by. Along that constraint the cost is e s**2 / 2 + k s**3 / 2, a
    # strict minimum at s = 0 that is lower again from s = -e / k = -1e-7 on, by 5.6e-16 at
    # -1.5e-7 and 2e-15 at -2e-7, where 1.7e-16 counts. The falls are those that the judge
    # found. The Lagrangian curves upward along what is open, and it is proven that nothing is
    # lower within 1e-7. That is asked as well where only the search of the kept problem came
    # to the lower point within the first radius. With e = 0.22 the cost is lower from -2.2e-7
    # on, by s**2 (k s - e) / 2 at -s, where s is the radius or, from 3e-6 on, the square root
    # of twice the radius over k, at which w is that radius away. Nothing is lower within 2e-7.
    weak, weak_bend, multiplier, bend = 1.0e-7, 2.0e5, 1.0e-6, 1.0e6
    minimum = np.array([0.02, 0.02, 0.05, 0.05])
    curvature = np.zeros((4, 4))
    curvature[0, 1] = curvature[1, 0] = 0.1
    curvature[1, 1] = 1.0
    curvature[2, 2] = level - multiplier * bend
    curvature[2, 3] = curvature[3, 2] = 1.0
    bends = np.zeros((2, 4, 4))
    bends[0, 0, 0], bends[1, 2, 2] = -weak_bend, -bend
    rates = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]) - bends @ minimum
    problem = turned_results.QuadraticProblem(
        curvature=curvature,
        slope=np.array([0.0, weak, 0.0, multiplier]) - curvature @ minimum,
        rates=rates,
        bounds=rates @ minimum + 0.5 * np.einsum("i,kij,j->k", minimum, bends, minimum),
        bends=bends,
        is_equality=np.array([False, False]),
    )
    proof = turned_results.proof_of(problem, np.array([weak, multiplier]), minimum)
    whole = turned_results.Verdict(0.0, 0.0, (first, *kept_falls[1:]), 2.15e-17)
    kept = turned_results.Verdict(0.0, 0.0, kept_falls, 2.15e-17)
    verdicts = iter([whole, kept])
    monkeypatch.setattr(turned_results, "searched", lambda *_: next(verdicts))

    kind, detail = turned_results.found_by_judge(problem, minimum, proof, 0)

    assert turned_results.failing_condition(problem, minimum, proof) is None
    assert proof.clear.constraints.tolist() == [False, True]
    assert proof.least_curvature > 1.0e-3
    assert kind == turned_results.HIGHER_ORDER + turned_results.WITHIN_FIRST
    assert detail.endswith(f"proven radius: {radius}")


@pytest.mark.parametrize(("is_proven", "kind"), [(True, "UNHELD"), (False, "NOT_SEARCHED")])
def test_a_failed_search_of_the_kept_problem_is_settled_where_it_found_a_lower_point(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch, is_proven: bool, kind: str
) -> None:
    # The whole problem has nothing lower. The search of the kept one found a lower point
    # within the first radius and failed within the third, of which it then says nothing. A
    # proof has to settle that radius, or the result fails. With it settled, the lower point of
    # the kept problem counts, and fails the result, as no constraint is curved.
    problem, proof = held_with_a_coupling(turned_results, 2.5)
    clean = turned_results.Verdict(0.0, 0.0, (0.0,) * 6, 1.0e-16)
    failed = turned_results.Verdict(0.0, 0.0, (1.5e-14, 0.0, -1.0e-14, 0.0, 0.0, 0.0), 1.0e-16)
    verdicts = iter([clean, failed])
    monkeypatch.setattr(turned_results, "searched", lambda *_: next(verdicts))
    monkeypatch.setattr(turned_results, "is_proven_within", lambda *_, **__: is_proven)

    found = turned_results.found_by_judge(problem, proof.point, proof, 0)[0]

    settled = turned_results.BY_PROOF if is_proven else ""
    assert found == getattr(turned_results, kind) + settled


@pytest.mark.parametrize(("proven_within", "kind"), [(1.0e-4, "CLEAN"), (2.0e-6, "NOT_SEARCHED")])
def test_a_proof_settles_only_the_radius_that_it_is_of(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch, proven_within: float, kind: str
) -> None:
    # The search of the whole problem failed within 1e-6 and within 1e-5, and found no lower
    # point. No proof holds at every distance. Where it is proven within each of the two radii
    # that no feasible point is lower by as much as counts, the result is clean, by the
    # proofs. Where that is proven within the first of the two alone, the second is left, and
    # the result fails.
    problem, proof = held_with_a_coupling(turned_results, 2.5)
    failed = turned_results.Verdict(0.0, 0.0, (0.0, -1.0e-14, 0.0, -1.0e-14, 0.0, 0.0), 1.0e-16)
    clean = turned_results.Verdict(0.0, 0.0, (0.0,) * 6, 1.0e-16)
    verdicts = iter([failed, clean])
    monkeypatch.setattr(turned_results, "searched", lambda *_: next(verdicts))
    monkeypatch.setattr(turned_results, "is_proven", lambda *_: False)

    def is_proven_within(*arguments: Any, **_: Any) -> bool:
        radius: float = arguments[4]
        return radius < proven_within

    monkeypatch.setattr(turned_results, "is_proven_within", is_proven_within)

    found = turned_results.found_by_judge(problem, proof.point, proof, 0)[0]

    settled = turned_results.BY_PROOF if kind == "CLEAN" else ""
    assert found == getattr(turned_results, kind) + settled


@pytest.mark.parametrize(
    ("found_from", "other_starts", "is_proven", "tried"),
    [
        (0, 10, True, [0]),
        (3, 10, True, [0, 1, 2, 3]),
        (3, 2, False, [0, 1, 2]),
        (10, 10, True, list(range(11))),
        (11, 10, False, list(range(11))),
        (1, 0, False, [0]),
    ],
)
def test_a_proof_is_looked_for_from_other_starts_where_the_first_finds_none(
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    found_from: int,
    other_starts: int,
    is_proven: bool,
    tried: list[int],
) -> None:
    # Whether the search for the multipliers of a proof finds them depends on the random
    # places that it begins from, and on how the machine rounds its sums. The search is made
    # from the first start, which is always the same, and then from as many others as are
    # allowed, one after another, until one of them finds the proof.
    exact_bound = sys.modules[turned_results.is_proven_within.__module__]
    problem, proof = held_with_a_coupling(turned_results, 2.5)
    starts: list[int] = []

    def from_one(*arguments: Any) -> bool:
        starts.append(arguments[-1])
        return bool(arguments[-1] == found_from)

    monkeypatch.setattr(exact_bound, "_is_proven_from", from_one)

    found = turned_results.is_proven_within(
        problem,
        proof.point,
        proof.multipliers,
        proof.clear,
        1.0e-7,
        1.0e-16,
        is_kept=False,
        other_starts=other_starts,
    )

    assert found == is_proven
    assert starts == tried


def test_a_proof_is_looked_for_from_the_first_start_alone_unless_others_are_asked_for(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Asked without a number of other starts, as for the radius that is only listed, the search
    # is made once.
    exact_bound = sys.modules[turned_results.is_proven_within.__module__]
    problem, proof = held_with_a_coupling(turned_results, 2.5)
    starts: list[int] = []

    def finds_nothing(*arguments: Any) -> bool:
        starts.append(arguments[-1])
        return False

    monkeypatch.setattr(exact_bound, "_is_proven_from", finds_nothing)

    found = turned_results.is_proven_within(
        problem, proof.point, proof.multipliers, proof.clear, 1.0e-7, 1.0e-16, is_kept=False
    )

    assert not found
    assert starts == [0]


def test_each_start_of_a_proof_draws_the_places_of_its_search_from_its_own_seed(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first start has the seed 0, which every run before had, and each other start its own
    # seed: with the same seed it would look where the first did. The search of the first box is
    # replaced by one that draws a number and finds nothing, and no box is cut.
    exact_bound = sys.modules[turned_results.is_proven_within.__module__]
    problem, proof = held_with_a_coupling(turned_results, 2.5)
    drawn: list[float] = []

    def finds_nothing(*arguments: Any) -> tuple[float, Any]:
        drawn.append(float(arguments[-1].random()))
        return -1.0, arguments[2]

    monkeypatch.setattr(exact_bound, "_best_shift", finds_nothing)
    monkeypatch.setattr(exact_bound, "MOST_BOXES", 0)

    found = turned_results.is_proven_within(
        problem,
        proof.point,
        proof.multipliers,
        proof.clear,
        1.0e-7,
        1.0e-16,
        is_kept=False,
        other_starts=2,
    )

    assert not found
    assert drawn == [float(np.random.default_rng(seed).random()) for seed in (0, 1, 2)]
    assert len(set(drawn)) == 3


def test_the_other_starts_are_for_the_two_proofs_that_a_result_can_fail_without(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A result can fail where no proof settles a radius at which a search failed, and where
    # none shows a fall along a curved constraint to be none of a saddle: those two proofs are
    # looked for from ten other starts. The radius that is listed for a lower point within the
    # first radius fails nothing, and is looked for from the first start alone.
    problem, proof = held_with_a_coupling(turned_results, 2.5)
    cost = problem.cost(proof.point)
    failed = turned_results.Verdict(0.0, 0.0, (0.0, -1.0e-14, 0.0, 0.0, 0.0, 0.0), 1.0e-16, cost)
    falling = turned_results.Verdict(0.0, 0.0, (0.0, 5.0e-15, 0.0, 0.0, 0.0, 0.0), 1.0e-16, cost)
    asked: list[int] = []

    def is_proven_within(*arguments: Any, other_starts: int = 0, **_: Any) -> bool:
        asked.append(arguments[7] if len(arguments) > 7 else other_starts)
        return False

    monkeypatch.setattr(turned_results, "is_proven_within", is_proven_within)

    turned_results.settled_by_proof(problem, proof.point, proof, failed, is_kept=False)
    turned_results.is_proven_no_saddle(problem, proof, falling)
    turned_results.proven_radius(problem, proof.point, proof, 1.0e-16)

    assert turned_results.OTHER_STARTS == 10
    assert asked == [10, 10, 0, 0, 0, 0, 0]


CLEAN_FOUND, LOWER_FOUND, FAILED_FOUND = "clean", "lower", "failed"


def by_lines_5_and_6(
    whole: tuple[str, ...],
    kept: tuple[str, ...],
    is_curved: bool,
    curves_upward: bool,
    proofs: SimpleNamespace,
) -> tuple[str, bool, bool]:
    """Return what lines 5 and 6 of the bar of section 13.7 say of a result that turned.

    ``whole`` and ``kept`` say what the search of the whole problem and of the kept one found
    within each radius, the first radius first. ``proofs`` says which proofs succeed:
    ``anywhere``, that nothing is lower at any distance; ``whole`` and ``kept``, that nothing
    is lower within a radius at which the search of that problem failed; ``no_saddle``, that
    the fall along a curved constraint is none of a saddle. The falls are taken to be no
    steeper than the square of the distance. Returned are the kind, whether a proof stood in
    for a search, and whether the result is listed as having a lower point within the first
    radius.
    """
    has_lower = LOWER_FOUND in whole + kept
    # A search that failed says nothing of its radius. With no lower point anywhere, a proof
    # that nothing is lower at any distance passes the result.
    if FAILED_FOUND in whole and not has_lower and proofs.anywhere:
        return "PROVEN", False, False
    # Otherwise a proof has to settle each such radius: of the whole problem always, of the
    # kept problem where either problem has a lower point. A radius that is left fails.
    is_asked_of_kept = FAILED_FOUND in kept and has_lower
    stood_in = FAILED_FOUND in whole or is_asked_of_kept
    if (FAILED_FOUND in whole and not proofs.whole) or (is_asked_of_kept and not proofs.kept):
        return "NOT_SEARCHED", False, False
    in_whole = whole.index(LOWER_FOUND) if LOWER_FOUND in whole else None
    in_kept = kept.index(LOWER_FOUND) if LOWER_FOUND in kept else None
    if in_kept is None:
        # A lower point of the whole problem alone is past what clearly holds the result.
        kind = "CLEAN" if in_whole is None else "PAST_A_HOLD"
    elif not is_curved:
        # The identity excludes a lower point along what holds the result.
        kind = "UNHELD"
    elif curves_upward:
        kind = "HIGHER_ORDER"
    elif in_kept > 0 and proofs.no_saddle:
        # No radius is before the first, so that no proof shows a fall within it to be none
        # of a saddle.
        kind, stood_in = "HIGHER_ORDER", True
    else:
        kind = "SHALLOW"
    is_within_first = kind in ("PAST_A_HOLD", "HIGHER_ORDER") and 0 in (in_whole, in_kept)
    return kind, stood_in, is_within_first


def test_the_93312_paths_of_the_judging_give_what_lines_5_and_6_say(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three radii, at each of which the search of the whole problem and that of the kept one
    # found nothing lower, a lower point or failed; a kept constraint that is curved or not;
    # a Lagrangian that curves upward or not; and five proofs that succeed or not: of nothing
    # lower anywhere, within a failed radius of the whole problem, within one of the kept
    # problem, of no saddle, and of a radius with nothing lower. That is 3**6 * 2**7 = 93,312
    # paths. The searches and the proofs are given their answers, and what the script says
    # of each path is compared with `by_lines_5_and_6`. A fall of 5e-14 with the noise 1e-15
    # counts, and would be 4.5e-15 or 5.6e-15 within the radius before if it grew as the
    # square: less than the 8e-15 that would be seen, so that no fall is steeper than that.
    radii = (3.0e-7, 1.0e-6, 3.0e-6)
    falls = {CLEAN_FOUND: 0.0, LOWER_FOUND: 5.0e-14, FAILED_FOUND: -5.0e-14}
    straight, proof = held_with_a_coupling(turned_results, 2.5)
    bent = replace(straight, bends=np.array([[[-1.0, 0.0], [0.0, 0.0]]]))
    held = turned_results.Hold(np.array([True]), np.zeros(2, dtype=bool))
    answer = SimpleNamespace(within=False)
    proofs = SimpleNamespace(anywhere=False, whole=False, kept=False, no_saddle=False, radius=False)
    verdicts: list[Any] = []
    settle, no_saddle, radius_of = (
        turned_results.settled_by_proof,
        turned_results.is_proven_no_saddle,
        turned_results.proven_radius,
    )

    def settled(*arguments: Any, is_kept: bool) -> Any:
        answer.within = proofs.kept if is_kept else proofs.whole
        return settle(*arguments, is_kept=is_kept)

    def is_no_saddle(*arguments: Any) -> bool:
        answer.within = proofs.no_saddle
        return bool(no_saddle(*arguments))

    def radius(*arguments: Any) -> float | None:
        answer.within = proofs.radius
        found: float | None = radius_of(*arguments)
        return found

    monkeypatch.setattr(turned_results, "RADII", radii)
    monkeypatch.setattr(turned_results, "searched", lambda *_: verdicts.pop(0))
    monkeypatch.setattr(turned_results, "feasible_beside", lambda *_: proof.point)
    monkeypatch.setattr(turned_results, "is_proven", lambda *_: proofs.anywhere)
    monkeypatch.setattr(turned_results, "is_proven_within", lambda *_, **__: answer.within)
    monkeypatch.setattr(turned_results, "settled_by_proof", settled)
    monkeypatch.setattr(turned_results, "is_proven_no_saddle", is_no_saddle)
    monkeypatch.setattr(turned_results, "proven_radius", radius)
    found_at_each = list(itertools.product(falls, repeat=len(radii)))
    wrong, count = [], 0
    for (whole, kept), flags in itertools.product(
        itertools.product(found_at_each, found_at_each), itertools.product((False, True), repeat=7)
    ):
        is_curved, curves_upward, *succeeding = flags
        proofs.anywhere, proofs.whole, proofs.kept, proofs.no_saddle, proofs.radius = succeeding
        problem = bent if is_curved else straight
        cost = problem.cost(proof.point)
        verdicts[:] = [
            turned_results.Verdict(0.0, 0.0, tuple(falls[each] for each in found), 1.0e-15, cost)
            for found in (whole, kept)
        ]
        given = proof._replace(clear=held, least_curvature=1.0 if curves_upward else 0.0)

        label, detail = turned_results.found_by_judge(problem, proof.point, given, 0)

        kind, stood_in, is_within_first = by_lines_5_and_6(
            whole, kept, is_curved, curves_upward, proofs
        )
        expected = getattr(turned_results, kind)
        expected += turned_results.BY_PROOF if stood_in else ""
        expected += turned_results.WITHIN_FIRST if is_within_first else ""
        within = "2e-07" if proofs.radius else "none down to 1e-8"
        has_radius = detail.endswith(f"proven radius: {within}")
        count += 1
        if label != expected or has_radius != is_within_first:
            wrong.append((whole, kept, is_curved, curves_upward, succeeding, label))

    assert count == 93312
    assert not wrong, f"{len(wrong)} paths, the first of them {wrong[:3]}"


@pytest.mark.parametrize(
    ("violation", "first", "is_within_first", "has_point", "is_judged_again"),
    [
        # A result that meets every constraint is judged once.
        (0.0, "UNHELD", False, False, False),
        (0.0, "NOT_SEARCHED", False, True, False),
        # One that violates a constraint is judged again where its search failed or had no
        # feasible point.
        (1.0e-17, "NOT_SEARCHED", False, True, True),
        (1.0e-17, "NOT_FEASIBLE", False, False, True),
        # So is one with a lower point within any radius, the first or a later one, where the
        # judge had no feasible point at hand to measure from: what it found may be the way
        # back from where it began. That holds of a lower point that passes and of one that
        # fails.
        (1.0e-17, "PAST_A_HOLD", True, False, True),
        (1.0e-17, "PAST_A_HOLD", False, False, True),
        (1.0e-17, "HIGHER_ORDER", False, False, True),
        (1.0e-17, "UNHELD", False, False, True),
        (1.0e-17, "SHALLOW", False, False, True),
        # A lower point that was found from a feasible point at hand is real. The result is
        # not judged again, whether the point lets it pass or makes it fail: on the moved
        # problem the fall may be smaller, and could count no more.
        (1.0e-17, "PAST_A_HOLD", True, True, False),
        (1.0e-17, "UNHELD", False, True, False),
        (1.0e-17, "SHALLOW", False, True, False),
        # Neither is a result with nothing lower.
        (1.0e-17, "CLEAN", False, False, False),
    ],
)
def test_a_result_that_violates_a_constraint_is_judged_again_where_the_first_judging_may_mislead(
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    violation: float,
    first: str,
    is_within_first: bool,
    has_point: bool,
    is_judged_again: bool,
) -> None:
    point = np.full(2, 0.5)
    case = SimpleNamespace(problem=SimpleNamespace(violation=lambda _: violation))
    result = SimpleNamespace(point=point)
    first_kind = getattr(turned_results, first) + turned_results.WITHIN_FIRST * is_within_first
    judgings = iter([(first_kind, "first"), (turned_results.CLEAN, "second")])
    monkeypatch.setattr(turned_results, "found_by_numbers", lambda *_: None)
    monkeypatch.setattr(turned_results, "is_beside_a_saddle", lambda *_: False)
    monkeypatch.setattr(turned_results, "moved_to", lambda problem, _: problem)
    monkeypatch.setattr(turned_results, "found_by_judge", lambda *_: next(judgings))
    monkeypatch.setattr(turned_results, "feasible_beside", lambda *_: point if has_point else None)

    kind, _ = turned_results.judged(case, result, 1.0, SimpleNamespace(), 0)

    again = turned_results.CLEAN + turned_results.MOVED_TO_IT
    assert kind == (again if is_judged_again else first_kind)


def test_the_result_at_which_the_sixth_run_ended_is_listed_with_its_radius(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seed 38, start 2, of `tangled`: the multiplier is 2.11 times what a move of 1e-7 changes
    # it by, and the cost is lower from 2.1e-7 on past the constraint. The falls are those that
    # the judge found. Along the kept constraint the fall is of third order, which line 6 passes.
    problem, point, proof = kept_result_of(turned_results, "tangled", 38, 2)
    whole = turned_results.Verdict(
        0.0, 0.0, (4.3e-15, 1.7e-13, 1.8e-12, 1.3e-11, 6.7e-11, 4.1e-10), 3.0e-16
    )
    kept = turned_results.Verdict(
        0.0, 0.0, (1.2e-16, 4.4e-14, 1.5e-12, 1.3e-11, 6.7e-11, 4.1e-10), 3.0e-16
    )
    verdicts = iter([whole, kept])
    monkeypatch.setattr(turned_results, "searched", lambda *_: next(verdicts))
    changes, _ = turned_results.changes_by_a_move(
        problem, proof.point, proof.multipliers, proof.holding
    )

    kind, detail = turned_results.found_by_judge(problem, point, proof, 0)

    assert_allclose(proof.multipliers / changes, [2.11], rtol=2e-3)
    assert kind == turned_results.HIGHER_ORDER + turned_results.WITHIN_FIRST
    assert detail.endswith("proven radius: 2e-07")
    assert not turned_results.is_proven_within(
        problem, proof.point, proof.multipliers, proof.clear, 3.0e-7, 2.4e-15, is_kept=False
    )


def test_nothing_is_proven_on_the_word_of_the_search_for_the_multipliers(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first of the two results above within 1e-5, where it falls by 5.4e-14, with a search
    # that says of every box that nothing in it is lower. The rational arithmetic refuses it.
    bound_module = sys.modules[turned_results.is_proven_within.__module__]
    problem, _, proof = kept_result_of(turned_results, "tangled", 3000745, 5)
    monkeypatch.setattr(bound_module._Steps, "near_bound", lambda *_: 0.0)

    assert not turned_results.is_proven_within(
        problem, proof.point, proof.multipliers, proof.clear, 1.0e-5, 5.3e-14, is_kept=True
    )


@pytest.mark.parametrize(("fall_at_the_end", "is_settled"), [(0.0, True), (1.0e-3, False)])
def test_a_proof_settles_a_failed_search_and_explains_no_lower_point_away(
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    fall_at_the_end: float,
    is_settled: bool,
) -> None:
    # t**2 / 2 + t over t >= 0, whose only minimum is zero, with a search that fails within 1e-5
    # and 3e-5. No point within them is lower. Where the search says that it found one at 1e-4,
    # a proof does not say otherwise: nothing that clearly holds the result is past there.
    problem = turned_results.QuadraticProblem(
        curvature=np.ones((1, 1)),
        slope=np.array([0.5]),
        rates=np.ones((1, 1)),
        bounds=np.array([0.5]),
        bends=np.zeros((1, 1, 1)),
        is_equality=np.array([False]),
    )
    point = np.array([0.5])
    proof = turned_results.proof_of(problem, np.ones(1), point)
    falls = (0.0, 0.0, 0.0, -1.0e-9, -1.0e-9, fall_at_the_end)
    verdict = turned_results.Verdict(
        moved=0.0, polish=0.0, falls=falls, noise=1.0e-15, cost=problem.cost(point)
    )
    monkeypatch.setattr(turned_results, "searched", lambda *_: verdict)
    monkeypatch.setattr(turned_results, "is_proven", lambda *_: False)

    kind, _ = turned_results.found_by_judge(problem, point, proof, 0)

    assert (kind == turned_results.CLEAN + turned_results.BY_PROOF) == is_settled
    assert kind.startswith(turned_results.FAILS) != is_settled


def test_multipliers_are_compared_at_the_point_of_the_proof(turned_results: ModuleType) -> None:
    # Seed 3002591, start 3, of `shared`: the result is 8e-8 from the point of its proof, where
    # least squares gives the same multipliers. At the result it gives others by 3e-4.
    problem, point, proof = kept_result_of(turned_results, "shared", 3002591, 3)
    case = turned_results.posed("shared", 3002591)
    _, scale = case.starts[3]
    # Of a result the two functions below read the point and the multipliers alone.
    result = _active_set.Refinement(
        point=point,
        multipliers=proof.multipliers / scale,
        multiplier_ranges=np.zeros((proof.multipliers.size, 2)),
        converged=True,
        step_count=0,
        message="",
    )

    assert turned_results.has_other_multipliers(problem, result, scale)
    assert np.max(np.abs(point - proof.point)) > 5.0e-8
    assert turned_results.found_by_numbers(case, result, scale, proof) is None


KNOWN_WRONG_RESULTS = json.loads(
    (REPOSITORY / "tests" / "data" / "known_wrong_results.json").read_text()
)


def problem_called(turned_results: ModuleType, name: str) -> Any:
    """Return a problem by its generator and seed, or by its name among those kept."""
    if name.startswith("equalities"):
        return nearly_dependent_equalities(turned_results, is_met=False)[0]
    family, seed = name.split("-")[:2]
    if family in turned_results.KNOWN_FAMILIES:
        return turned_results.posed(family, int(seed)).problem
    (entry, *_) = [
        entry
        for entry in COUNTEREXAMPLES
        if entry["found"] == name or f"{family}-{seed}" == entry["found"].rpartition("-")[0]
    ]
    return kept_problem(turned_results, entry)


@pytest.mark.parametrize(
    "wrong",
    KNOWN_WRONG_RESULTS,
    ids=[f"{wrong['run']}-{wrong['problem']}" for wrong in KNOWN_WRONG_RESULTS],
)
def test_the_script_flags_every_result_that_is_known_to_be_wrong(
    turned_results: ModuleType, wrong: dict[str, Any]
) -> None:
    # What the rules of the first four runs of the bar verified wrongly, with the point and the
    # multipliers that they gave: of 14,700 problems with six starts, the 80 and 20 results of
    # the first two from which the cost falls in 40-digit arithmetic, the 9 of the fourth with a
    # limit that pulls the wrong way, and the problems by which reviewers and readers broke the
    # first three. Section 13.7 of docs/validation.md has the history. The script has to flag
    # each, whatever is changed about it. One of them, the start of `wilder-2071-0`, is a point
    # that `refine` reports as converged again since rule 1 of
    # validation-what-ends-a-run-of-the-refinement, by its test and without this proof, and
    # that section says why it may: the proof that is kept here is still none.
    problem = problem_called(turned_results, wrong["problem"])
    proof = turned_results.proof_of(problem, np.array(wrong["multipliers"]), np.array(wrong["x"]))

    assert turned_results.failing_condition(problem, np.array(wrong["point"]), proof) is not None


@pytest.mark.parametrize(
    ("family", "seed", "index"),
    [
        ("weak", 2008143, 0),
        ("weak", 2009061, 0),
        ("weak", 2009061, 3),
        ("tangled", 2000569, 2),
        ("tangled", 2000569, 5),
        ("tangled", 2006613, 1),
        ("weak", 3007641, 2),
        ("weak", 3007641, 3),
    ],
)
def test_the_script_does_not_flag_results_that_are_right(
    turned_results: ModuleType, family: str, seed: int, index: int
) -> None:
    # Of 24,977 results on seeds that are in no case of the bar, 13 failed line 3 as it was
    # first written, on the first four problems, each with a limit that pulls with nothing.
    # On the last the multipliers leave 4e-13 and 5e-11 of the gradient, all of it along a
    # direction with the curvature 2.3, so that a step of 2e-11 takes it off. It was compared
    # variable by variable, without what the step changes the multipliers by.
    problem, point, proof = kept_result_of(turned_results, family, seed, index)

    assert turned_results.failing_condition(problem, point, proof) is None


def test_a_result_whose_search_fails_passes_only_if_it_is_proven(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seed 16300, start 0, of `weak` is the result at which the second run of the bar ended:
    # the search finds nothing as low as it, from 640 starts. The cost p t - t**2 of the others
    # is lower from t = p on, by 0.25 at the limit, and a search that has failed says nothing of
    # it. For p = 1e-3 that is outside every radius of lines 5 and 6, within which it is proven
    # that nothing is lower. For p = 5e-5 it is not. The noise is that of the first problem.
    failed = turned_results.Verdict(
        moved=0.0, polish=0.0, falls=(0.0,) * 5 + (-1e-9,), noise=2.6e-14
    )
    monkeypatch.setattr(turned_results, "searched", lambda *_: failed)
    point = np.array([0.5])

    def kind_of_the_bowl(pull: float) -> str:
        bowl = falling_bowl(turned_results, pull)
        proof = turned_results.proof_of(bowl, np.array([pull]), point)
        kind: str = turned_results.found_by_judge(bowl, point, proof, 0)[0]
        return kind

    proven, _ = turned_results.found_by_judge(*kept_result_of(turned_results, "weak", 16300, 0), 0)
    refused = kind_of_the_bowl(5.0e-5)

    assert proven == turned_results.PROVEN
    assert kind_of_the_bowl(1.0e-3) == turned_results.CLEAN + turned_results.BY_PROOF
    assert refused == turned_results.NOT_SEARCHED
    assert refused.startswith(turned_results.FAILS)
    assert not proven.startswith(turned_results.FAILS)


def test_a_lower_point_that_the_search_found_is_never_explained_away(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The search failed at the last radius and found a lower point before it, on the kept
    # problem too. A proof may settle the last radius, but the result fails for that point,
    # whatever a proof at any distance would say.
    found = turned_results.Verdict(
        moved=0.0, polish=0.0, falls=(0.0,) * 4 + (1e-9, -1e-9), noise=1e-15
    )
    monkeypatch.setattr(turned_results, "searched", lambda *_: found)
    monkeypatch.setattr(turned_results, "is_proven", lambda *_: True)

    kind, _ = turned_results.found_by_judge(*kept_result_of(turned_results, "weak", 16300, 0), 0)

    assert kind == turned_results.UNHELD + turned_results.BY_PROOF
    assert kind.startswith(turned_results.FAILS)


@pytest.mark.parametrize(
    ("seed", "index"), [(42, 2), (266, 4), (401, 0), (573, 3), (625, 0), (1854, 3)]
)
def test_the_exact_proof_refuses_the_results_with_a_lower_point_further_out(
    turned_results: ModuleType, seed: int, index: int
) -> None:
    # The results of the first run of the bar for which the judge found a lower point between
    # 3e-7 and 1e-4 away: one start of each of six seeds of `coupled`.
    problem, point, proof = kept_result_of(turned_results, "coupled", seed, index)

    assert not turned_results.is_proven(problem, point, proof, 1.0e-15)


@pytest.mark.parametrize(
    ("family", "largest_slope"),
    [("weak", 1.0e-13), ("coupled", 1.0e-13), ("sloped", 3.2e-7), ("tangled", 1.5e-6)],
)
def test_the_families_with_known_answers_are_stationary_at_their_nice_points(
    turned_results: ModuleType, family: str, largest_slope: float
) -> None:
    # What the multipliers leave of the gradient of the cost is nothing along a variable
    # off its limits, but for the slope that two of the families draw along their level
    # variables, and pulls one that is on a limit against it. The bends are up to 3e7 in
    # `coupled` and some 1e8 in `tangled`, whose roundings are 4e-9 and 1e-8, and one of the
    # constraints of `coupled` may leave room.
    for seed in range(40):
        case = turned_results.posed(family, seed)
        point = case.nice_point
        pulls = case.problem.gradient(point) - case.multipliers @ case.problem.jacobian(point)
        inward = np.where(point == 0.0, pulls, np.where(point == 1.0, -pulls, 1.0))
        margins = case.problem.margins(point)

        assert np.sum((case.multipliers > 0.0) & (case.multipliers <= 1.0e-6)) >= 1
        assert_allclose(margins[case.multipliers > 0.0], 0.0, rtol=0.0, atol=1e-7)
        assert np.all(margins[case.multipliers == 0.0] > 0.0)
        free_pulls = pulls[(point > 0.0) & (point < 1.0)]
        assert_allclose(free_pulls, 0.0, rtol=0.0, atol=largest_slope)
        assert np.all(inward > 0.0)


def bent_bound(turned_results: ModuleType, multiplier: float, bend: float, pull: float) -> Any:
    """The cost -(u - 1/2)**2 / 2 + m v + v**2 / 2 + p w over v >= 1/2 + b (u - 1/2)**2 / 2.

    The point u = v = 1/2, w = 0 is stationary, with the multiplier ``m`` on the
    constraint and the pull ``p`` on the lower limit of w.
    """
    bends = np.zeros((1, 3, 3))
    bends[0, 0, 0] = -bend
    problem = turned_results.QuadraticProblem(
        curvature=np.diag([-1.0, 1.0, 0.0]),
        slope=np.array([0.5, multiplier - 0.5, pull]),
        rates=np.array([[0.5 * bend, 1.0, 0.0]]),
        bounds=np.array([0.5 + 0.125 * bend]),
        bends=bends,
        is_equality=np.array([False]),
    )
    point = np.array([0.5, 0.5, 0.0])
    assert_allclose(problem.margins(point), [0.0], rtol=0.0, atol=1e-12)
    return problem, point, np.array([multiplier])


@pytest.mark.parametrize(
    ("multiplier", "pull", "constraint", "limit"),
    [
        # A move of 1e-7 changes the multiplier by 1e-7, through the second derivative of
        # v, and twice that is asked of it. The pull on the limit of w does not change.
        (2.1e-7, 1.0, True, True),
        (1.9e-7, 1e-12, False, True),
        (1.0, 0.0, True, False),
        (1.0, -1.0, True, False),
    ],
)
def test_what_clearly_holds_a_point_is_worked_out_from_how_its_multipliers_change(
    turned_results: ModuleType, multiplier: float, pull: float, constraint: bool, limit: bool
) -> None:
    bound = bent_bound(turned_results, multiplier, 0.0, pull)

    hold = turned_results.held_clearly(*bound, turned_results.everything_holding(*bound))

    assert hold.constraints.tolist() == [constraint]
    assert hold.limits.tolist() == [False, False, limit]


@pytest.mark.parametrize(
    ("bend", "is_held", "least"),
    [
        # With v held by the constraint only u is left, along which the Lagrangian has the
        # curvature b m - 1 with m = 1. Its terms are 1, 1 and b.
        (3.0, True, 2.0 / 5.0),
        (0.5, True, -0.5 / 2.5),
        # With the constraint open v is left as well, with the curvature 1.
        (3.0, False, 1.0 / 5.0),
    ],
)
def test_the_least_curvature_is_that_of_the_lagrangian_along_what_is_open(
    turned_results: ModuleType, bend: float, is_held: bool, least: float
) -> None:
    hold = turned_results.Hold(np.array([is_held]), np.array([False, False, True]))

    found = turned_results.least_curvature(*bent_bound(turned_results, 1.0, bend, 1.0), hold)

    assert_allclose(found[0], least, rtol=1e-14)
    assert found[1]


@pytest.mark.parametrize(
    ("multiplier", "bend", "pull", "shift", "condition"),
    [
        # The Lagrangian has the curvature b m - 1 along u, 1 along v and 0 along w.
        (1.0, 3.0, 1.0, 0.0, None),
        (1.0, 0.5, 1.0, 0.0, "the least curvature is"),
        # With v beside 1/2 by 5e-8 the constraint is off by as much, and by 2e-7 the point
        # is further than the tolerance.
        (1.0, 3.0, 1.0, 5.0e-8, "a constraint with a multiplier is off by 5.0e-08"),
        (1.0, 3.0, 1.0, 2.0e-7, "the point of the proof is 2.0e-07 away"),
        (1.0, 3.0, -1.0, 0.0, "of the gradient"),
        (-1.0e-9, -2.0e9, 1.0, 0.0, "the multipliers are"),
    ],
)
def test_the_conditions_of_the_proof_are_worked_out_from_the_problem(
    turned_results: ModuleType,
    multiplier: float,
    bend: float,
    pull: float,
    shift: float,
    condition: str | None,
) -> None:
    problem, point, multipliers = bent_bound(turned_results, multiplier, bend, pull)
    held_point = point + np.array([0.0, shift, 0.0])

    proof = turned_results.proof_of(problem, multipliers, held_point)
    found = turned_results.failing_condition(problem, point, proof)

    assert found is None if condition is None else condition in found


def test_multipliers_that_do_not_balance_the_gradient_prove_nothing(
    turned_results: ModuleType,
) -> None:
    problem, point, multipliers = bent_bound(turned_results, 1.0, 3.0, 1.0)

    proof = turned_results.proof_of(problem, multipliers - 3.0e-7, point)

    assert "of the gradient" in turned_results.failing_condition(problem, point, proof)


def test_a_problem_is_kept_on_the_constraints_and_the_limits_that_hold_a_point(
    turned_results: ModuleType,
) -> None:
    problem, point, _ = bent_bound(turned_results, 1.0, 3.0, 1.0)
    hold = turned_results.Hold(np.array([True]), np.array([False, False, True]))

    kept = turned_results.kept_on(problem, point, hold)

    assert kept.is_equality.tolist() == [True, True]
    beside = np.array([0.5, 0.75, 0.25])
    assert_allclose(kept.margins(beside), [0.25, 0.25], rtol=1e-14)
    assert not problem.is_equality.any()


def test_the_case_of_the_published_coils_notes_what_a_weak_bound_is_worth(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # With u and v the variables less 1/2, the cost m v + v**2 / 2 + u v / 10 over
    # v >= k u**2 / 2, with m = 1e-7 and k m = 1/50, from u = v = 0. Once the constraint is
    # released both variables are open, and with the share s of its multiplier kept the
    # second derivatives of the Lagrangian are s / 50, 1/10 and 1: their determinant is
    # s / 50 - 1/100, so that half of the multiplier is enough. The way down without the
    # constraint is tried, and the cost rises along it.
    case = load_script("stage_two_optimization")
    active_set = case._active_set
    multiplier, bend = 1.0e-7, 2.0e5
    problem = turned_results.QuadraticProblem(
        curvature=np.array([[0.0, 0.1], [0.1, 1.0]]),
        slope=np.array([-0.05, multiplier - 0.55]),
        rates=np.array([[0.5 * bend, 1.0]]),
        bounds=np.array([0.5 + 0.125 * bend]),
        bends=np.array([[[-bend, 0.0], [0.0, 0.0]]]),
        is_equality=np.array([False]),
    )
    recorder = case._Recorder(tmp_path / "run.jsonl", 10)
    for name, wrap in (
        ("_try_move", recorder.trial),
        ("_multipliers_once_held", recorder.hold),
    ):
        monkeypatch.setattr(active_set, name, wrap(getattr(active_set, name)))

    result = active_set.refine(problem.scaled(), np.array([0.5, 0.5]), 1.0, 10)

    assert result.converged
    (hold,) = recorder.holds
    assert hold["is_minimum"]
    assert (hold["weakly_held"], hold["directions"]) == ([0], 2)
    for key, kept in (("least_curvature", 0.02), ("least_curvature_without", 0.0)):
        expected = np.linalg.eigvalsh([[kept, 0.1], [0.1, 1.0]])[0]
        assert_allclose(hold[key], expected, rtol=1e-7)
    assert (hold["negative_count"], hold["negative_count_without"]) == (0, 1)
    assert_allclose(hold["share_that_is_enough"], 0.5, rtol=4e-4)
    changes = np.concatenate([note["changes"] for note in recorder.tried])
    by_the_model = np.concatenate([note["changes_by_the_whole_set"] for note in recorder.tried])
    assert not any(note["taken"] for note in recorder.tried)
    assert np.all(changes > 0.0)
    # The problem is quadratic, so that the two are the same but for the roundings of the cost.
    assert_allclose(by_the_model, changes, rtol=0.0, atol=1e-15)


def test_verdicts_count_together_from_the_lowest_point_that_any_found(
    turned_results: ModuleType,
) -> None:
    # The second starts 3 lower than the first, and what the first found within 3e-7, 2
    # lower than its own start, is then no fall. Within 1e-6 the first failed, and within
    # 1e-4 it found a point 6 below the first start, 1 below the second.
    # Together they are measured from the point that the second found, which is the lowest.
    first, second = (
        turned_results.Verdict(
            moved=0.0, polish=polish, falls=falls, noise=1.0, measured_from=np.array([place])
        )
        for polish, falls, place in (
            (2.0, (2.0, -np.inf, 0.0, 0.0, 0.0, 4.0), 0.25),
            (5.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.75),
        )
    )

    together = turned_results.pooled([first, second])

    assert together.polish == 5.0
    assert_allclose(together.falls, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0], atol=0.0, rtol=1e-15)
    assert_allclose(together.measured_from, [0.75], rtol=0.0, atol=0.0)
    assert_allclose(
        turned_results.pooled([second, first]).measured_from, [0.75], rtol=0.0, atol=0.0
    )
    # The point that is kept for a radius is that of the search which found the lowest within
    # it: the second within the first five, and the first within 1e-4. A search that kept no
    # points has none to give.
    assert together.found == (None,) * 6
    places = [tuple(np.array([10.0 * search + radius]) for radius in range(6)) for search in (1, 2)]
    kept = turned_results.pooled(
        [replace(first, found=places[0]), replace(second, found=places[1])]
    )
    assert [float(place[0]) for place in kept.found] == [20.0, 21.0, 22.0, 23.0, 24.0, 15.0]


def test_the_judge_gives_the_feasible_point_that_it_measures_from(
    turned_results: ModuleType,
) -> None:
    # x0 + x1 over x1 >= 1/4, from (1/2, 1/4 - 3e-8), which violates the bound within the
    # tolerance. The judge brings it onto the bound and measures from the lowest exactly
    # feasible point that it finds within 1e-7 of that: on the bound, and up to 1e-7 lower
    # along x0. The verdict has that point, and its cost is the cost of the verdict.
    problem = bound_on_one_variable(turned_results)
    point = np.array([0.5, 0.25 - 3.0e-8])

    verdict = turned_results.judge(problem, point, np.random.default_rng(0), 4, 100, ())

    assert verdict.measured_from is not None
    assert turned_results.is_exactly_feasible(problem, verdict.measured_from)
    assert verdict.cost == problem.cost(verdict.measured_from)
    assert_allclose(verdict.measured_from, [0.5 - 1.0e-7, 0.25], rtol=0.0, atol=2.0e-9)
    assert verdict == replace(verdict, measured_from=None)
    assert verdict.found == ()
    # Within each radius that it is asked of, it gives the lowest exactly feasible point
    # that it found too: the cost falls along x0, so that this is the far side of the
    # radius, on the bound, and its cost is that of the fall.
    radii = (1.0e-6, 1.0e-4)
    wider = turned_results.judge(problem, point, np.random.default_rng(0), 4, 100, radii)
    assert wider.measured_from is not None
    assert len(wider.found) == 2
    for radius, place, fall in zip(radii, wider.found, wider.falls, strict=True):
        assert place is not None
        assert turned_results.is_exactly_feasible(problem, place)
        assert_allclose(place, wider.measured_from - [radius, 0.0], rtol=0.0, atol=0.02 * radius)
        assert_allclose(wider.cost - problem.cost(place), fall, rtol=0.0, atol=1e-18)
    assert wider == replace(wider, found=())


@pytest.fixture
def left_results(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the script that judges the results that leave, with its neighbours on the path."""
    monkeypatch.syspath_prepend(str(REPOSITORY / "validation"))
    return load_script("optimizer_left_results")


def centred_pair(turned_results: ModuleType) -> tuple[Any, Any, np.ndarray]:
    """Return a problem with a curved constraint, the same counted from a centre, and the centre."""
    plain = turned_results.QuadraticProblem(
        curvature=np.array([[2.0, 0.5], [0.5, 1.0]]),
        slope=np.array([0.25, -0.5]),
        rates=np.array([[3.0, 4.0]]),
        bounds=np.array([0.125]),
        bends=np.array([[[1.0, 0.0], [0.0, -2.0]]]),
        is_equality=np.array([False]),
    )
    centre = np.array([0.5, 0.25])
    return plain, replace(plain, centre=centre), centre


def test_a_problem_with_a_centre_counts_its_variables_from_there(
    turned_results: ModuleType,
) -> None:
    # The cost, its gradient, the margins and their gradients of a problem with the centre c
    # are those of the same arrays without a centre at x - c. Here c = (1/2, 1/4) and x - c =
    # (1/4, 1/2), where the cost is (2 / 16 + 2 * 1/16 + 1 / 4) / 2 + 1 / 16 - 1 / 4 = 1 / 16
    # and the margin 3 / 4 + 2 - 1 / 8 + (1 / 16 - 1 / 2) / 2 = 2.40625. For `refine` the
    # variables then have the offsets -c, and none without a centre.
    plain, centred, centre = centred_pair(turned_results)
    point = np.array([0.75, 0.75])

    assert_allclose(centred.cost(point), 0.0625, rtol=1e-15)
    assert_allclose(centred.margins(point), [2.40625], rtol=1e-15)
    assert centred.cost(point) == plain.cost(point - centre)
    assert_allclose(centred.gradient(point), plain.gradient(point - centre), rtol=0.0, atol=0.0)
    assert_allclose(centred.jacobian(point), plain.jacobian(point - centre), rtol=0.0, atol=0.0)
    assert_allclose(centred.scaled().offsets, [-0.5, -0.25], rtol=0.0, atol=0.0)
    assert_allclose(plain.scaled().offsets, [0.0, 0.0], rtol=0.0, atol=0.0)
    assert plain.displaced(point) is not None
    assert_allclose(plain.displaced(point), point, rtol=0.0, atol=0.0)


def test_the_rounding_of_a_problem_with_a_centre_is_that_of_its_own_terms(
    turned_results: ModuleType, left_results: ModuleType
) -> None:
    # At the centre itself every term of the cost and of the margin but the bound is zero:
    # the terms of the margin are the bound, 1/8, and the cost has none. At x - c = (1/4, 1/2)
    # the terms of the margin are 3 / 4 + 2 + 1 / 8 + (1 / 16 + 1 / 2) / 2 = 3.15625 and those
    # of the cost 1 / 16 + 1 / 4 + (2 / 16 + 1 / 8 + 1 / 4) / 2 = 0.5625. A floor is added to
    # each, for a problem that is the model of another: 10 to the cost and 100 to the margin.
    _, centred, centre = centred_pair(turned_results)
    point = np.array([0.75, 0.75])
    eight_roundings = 8.0 * np.finfo(np.float64).eps
    modelled = replace(centred, cost_floor=10.0, margin_floors=np.array([100.0]))

    assert_allclose(left_results.margin_terms(centred, centre), [0.125], rtol=1e-15)
    assert left_results.cost_noise(centred, centre) == 0.0
    assert_allclose(left_results.margin_terms(centred, point), [3.15625], rtol=1e-15)
    assert_allclose(left_results.cost_noise(centred, point), eight_roundings * 0.5625, rtol=1e-15)
    assert_allclose(left_results.margin_terms(modelled, point), [103.15625], rtol=1e-15)
    assert_allclose(left_results.cost_noise(modelled, point), eight_roundings * 10.5625, rtol=1e-15)


def test_exact_margins_and_kept_limits_follow_the_centre(turned_results: ModuleType) -> None:
    # The margin of the problem above at x - c = (1/4, 1/2) is 2.40625 without rounding. Kept
    # on the limit of its first variable at x = (1, 3/4), the problem has the equality
    # x0 - c0 = 1/2 more, whose margin there is zero.
    _, centred, _ = centred_pair(turned_results)
    hold = turned_results.Hold(np.array([False]), np.array([True, False]))
    on_a_limit = np.array([1.0, 0.75])

    kept = turned_results.kept_on(centred, on_a_limit, hold)

    assert list(turned_results.exact_margins(centred, np.array([0.75, 0.75]))) == [Fraction(77, 32)]
    assert_allclose(kept.bounds, [0.125, 0.5], rtol=0.0, atol=0.0)
    assert_allclose(kept.margins(on_a_limit)[1], 0.0, rtol=0.0, atol=0.0)
    assert_allclose(kept.margins(np.array([0.75, 0.75]))[1], -0.25, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("family", ["plain", "box", "saddle", "two"])
def test_a_problem_of_issue_101_is_stationary_at_its_start_with_the_multiplier_drawn(
    left_results: ModuleType, family: str
) -> None:
    # Minimize m v + c.u v + v**2 / 2 + u E u / 2 over v >= u K u / 2, centred on u = v = 0.
    # There the cost and the margin of the bound are zero, the gradient of the cost is m
    # along v, which is m times that of the bound, and a second constraint, where there is
    # one, is R**2 / 2 away. With u = t w for the eigenvector w of the least eigenvalue L of
    # E + m K, and v = u K u / 2, which is on the bound, the cost is L t**2 / 2 and terms of
    # the third and fourth order in t: the start is a saddle where L is below zero. The
    # arrays give that cost and that margin at the point as it is stored.
    for seed in range(40):
        generator = np.random.default_rng(seed)
        problem, least, rounding = left_results.small_multiplier_problem(generator, family)
        count = problem.variable_count - 1
        start = np.full(count + 1, 0.5)
        multiplier, couplings = problem.slope[count], problem.curvature[:count, count]
        level = problem.curvature[:count, :count]
        held = -problem.bends[0][:count, :count]
        values, vectors = np.linalg.eigh(level + multiplier * held)
        along = 2.0**-20 * vectors[:, 0]
        on_the_bound = start + np.append(along, 0.5 * along @ held @ along)
        others, last = on_the_bound[:count] - 0.5, on_the_bound[count] - 0.5
        cost = multiplier * last + (couplings @ others) * last + last**2 / 2
        cost += others @ level @ others / 2

        assert count == 1 or family != "two"
        assert 10.0**-7.6 <= multiplier <= 1.0e-6
        assert problem.cost(start) == 0.0
        assert problem.margins(start)[0] == 0.0
        assert np.all(problem.margins(start)[1:] > 0.0)
        assert_allclose(
            problem.gradient(start), multiplier * problem.jacobian(start)[0], rtol=0.0, atol=0.0
        )
        assert_allclose(problem.scaled().offsets, -start, rtol=0.0, atol=0.0)
        assert least == values[0]
        assert rounding >= 0.0
        assert_allclose(problem.cost(on_the_bound), cost, rtol=1e-9, atol=1e-30)
        # The floors are the terms of the cost and of the margins 1e-4 from the start in
        # every variable, where the judge still looks: without them the terms are those.
        bare = replace(problem, cost_floor=0.0, margin_floors=0.0)
        beside = start + 1.0e-4
        assert_allclose(
            left_results.cost_noise(problem, start),
            left_results.cost_noise(bare, beside),
            rtol=1e-9,
        )
        assert_allclose(
            left_results.margin_terms(problem, start),
            left_results.margin_terms(bare, beside),
            rtol=1e-9,
        )
        # The two terms of the margin cancel on the bound, and leave their rounding errors.
        margin = last - others @ held @ others / 2
        terms = abs(last) + np.abs(others) @ np.abs(held) @ np.abs(others) / 2
        assert abs(problem.margins(on_the_bound)[0] - margin) <= 4.0e-16 * terms
        assert abs(margin) <= 1.0e-15 * (1.0 + np.sum(np.abs(held)) * 2.0**-20)


def refinement(
    point: Any, multipliers: Any = (0.0,), converged: bool = True, message: str = "", steps: int = 1
) -> _active_set.Refinement:
    """Return a result of ``refine`` made by hand, each range at its multiplier."""
    values = np.asarray(multipliers, dtype=np.float64)
    return _active_set.Refinement(
        point=np.asarray(point, dtype=np.float64),
        multipliers=values,
        multiplier_ranges=np.stack([values, values], axis=1),
        converged=converged,
        step_count=steps,
        message=message,
    )


def test_the_message_of_an_earlier_revision_is_read_as_the_one_of_today(
    left_results: ModuleType,
) -> None:
    # The change for issue 101 corrects the text of the message of a verified result. A result
    # of a revision before it, with the text of then, is the same in every number as the
    # result that has the text of today, and no other difference passes.
    earlier = "the second-order conditions for a local minimum hold"
    before = refinement([0.5, float("nan")], message=earlier)
    after = refinement([0.5, float("nan")], message=_active_set.MESSAGE_VERIFIED)

    assert earlier == left_results.EARLIER_VERIFIED
    assert earlier != _active_set.MESSAGE_VERIFIED
    assert left_results.is_the_same(before, after)
    assert not left_results.is_the_same(before, replace(after, message="another"))
    assert not left_results.is_the_same(before, replace(after, step_count=2))
    assert not left_results.is_the_same(before, replace(after, converged=False))
    assert not left_results.is_the_same(before, replace(after, point=np.array([0.5, 0.25])))
    assert not left_results.is_the_same(before, replace(after, multipliers=np.array([1.0])))
    assert not left_results.is_the_same(
        before, replace(after, multiplier_ranges=np.array([[0.0, 1.0]]))
    )


@pytest.mark.parametrize(
    ("old", "fall", "new", "kind"),
    [
        # No feasible point to measure from, at either end.
        ("NO_POINT", 1.0, "NOTHING", "UNMEASURED"),
        ("NOTHING", float("nan"), "NOTHING", "UNMEASURED"),
        # Higher than the feasible point beside the old result by more than the 1e-3 that
        # counts, whatever was beside it.
        ("LOWER", -2.0e-3, "NOTHING", "HIGHER"),
        ("NOTHING", -2.0e-3, None, "HIGHER"),
        # The old result had a lower point beside it: it was no right result.
        ("LOWER", 0.0, None, "HAD_LOWER"),
        ("LOWER", -0.5e-3, "LOWER", "HAD_LOWER"),
        ("LOWER", 5.0, "NOTHING", "HAD_LOWER"),
        # Nothing lower beside the old result: the new end is lower by what counts, or it is
        # converged with nothing lower beside it either, or a right result is lost.
        ("NOTHING", 2.0e-3, None, "FOR_LOWER"),
        ("NOTHING", 2.0e-3, "LOWER", "FOR_LOWER"),
        ("NOTHING", 0.5e-3, "NOTHING", "FOR_AS_GOOD"),
        ("NOTHING", -0.5e-3, "NOTHING", "FOR_AS_GOOD"),
        ("NOTHING", 0.5e-3, None, "LOST"),
        ("NOTHING", 0.5e-3, "LOWER", "LOST"),
        # A search that failed and found nothing lower: beside the old result it is read as
        # nothing lower, and beside the new end as not shown.
        ("UNDECIDED", 2.0e-3, None, "FOR_LOWER"),
        ("UNDECIDED", 0.0, "NOTHING", "FOR_AS_GOOD"),
        ("UNDECIDED", 0.0, None, "LOST"),
        ("NOTHING", 0.0, "UNDECIDED", "LOST"),
        ("NOTHING", 0.0, "NO_POINT", "LOST"),
    ],
)
def test_a_result_that_left_is_sorted_by_what_the_judge_found_beside_its_two_ends(
    left_results: ModuleType, old: str, fall: float, new: str | None, kind: str
) -> None:
    beside_old = left_results.Ground(getattr(left_results, old), 0.0, 0.0, 0.0)
    beside_new = None
    if new is not None:
        beside_new = left_results.Ground(getattr(left_results, new), 0.0, 0.0, 0.0)

    found = left_results.kind_of_leaving(beside_old, fall, 1.0e-3, beside_new, False)

    assert found == getattr(left_results, kind)
    assert found.startswith("FAILS") == (kind in ("UNMEASURED", "HIGHER", "LOST"))


@pytest.mark.parametrize(
    ("old", "fall", "new", "kind"),
    [
        # Nothing lower beside the old result, and the new end, at which the moves were
        # refused, is neither lower nor higher by the 1e-3 that counts: kind C of line 3.
        ("NOTHING", 0.5e-3, None, "REFUSED"),
        ("NOTHING", -0.5e-3, None, "REFUSED"),
        ("UNDECIDED", 0.0, None, "REFUSED"),
        # Every other kind is as it is without the refusal: an end that is lower by what
        # counts or higher by it, an old result that had a lower point, and no feasible
        # point to measure from.
        ("NOTHING", 2.0e-3, None, "FOR_LOWER"),
        ("NOTHING", -2.0e-3, None, "HIGHER"),
        ("LOWER", 0.0, None, "HAD_LOWER"),
        ("NO_POINT", 0.0, None, "UNMEASURED"),
        # An end that is converged is none at which the moves were refused, whatever is said
        # of it: it is as good with nothing lower beside it, and the result is lost otherwise.
        ("NOTHING", 0.0, "NOTHING", "FOR_AS_GOOD"),
        ("NOTHING", 0.0, "LOWER", "LOST"),
    ],
)
def test_a_right_result_left_for_an_end_where_the_moves_are_refused_is_of_kind_c(
    left_results: ModuleType, old: str, fall: float, new: str | None, kind: str
) -> None:
    beside_old = left_results.Ground(getattr(left_results, old), 0.0, 0.0, 0.0)
    beside_new = None
    if new is not None:
        beside_new = left_results.Ground(getattr(left_results, new), 0.0, 0.0, 0.0)

    found = left_results.kind_of_leaving(beside_old, fall, 1.0e-3, beside_new, True)

    assert found == getattr(left_results, kind)
    assert not left_results.REFUSED.startswith("FAILS")


def test_the_moves_are_refused_at_an_end_that_is_not_converged_with_the_message_of_it(
    left_results: ModuleType,
) -> None:
    # Kind C of line 3 is for a run that ends because no step which the derivatives point to
    # lowers the minimized quantity, as issue 129 has it. A run that ends at its limit of
    # steps is none, and neither is a result that is converged.
    refused = refinement([0.5, 0.25], converged=False, message=_active_set.MESSAGE_NO_DECREASE)

    assert _active_set.MESSAGE_NO_DECREASE.startswith("no step that the derivatives point to")
    assert left_results.ends_refused(refused)
    assert not left_results.ends_refused(replace(refused, message=_active_set.MESSAGE_LIMIT))
    assert not left_results.ends_refused(replace(refused, converged=True))


@pytest.mark.parametrize(
    ("message", "kind"), [("MESSAGE_NO_DECREASE", "REFUSED"), ("MESSAGE_LIMIT", "LOST")]
)
def test_a_result_left_for_an_end_where_the_moves_are_refused_does_not_fail(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    message: str,
    kind: str,
) -> None:
    # Nothing is lower beside the old result, and the new end, which is not converged, is as
    # low as it within what counts. Where the run ended because the moves were refused, the
    # result is of kind C. Where it ended at its limit of steps, a right result is lost.
    problem = bound_on_one_variable(turned_results)
    before = refinement([0.5, 0.25], [1.0])
    ended = getattr(_active_set, message)
    after = refinement([0.25, 0.25], [0.0], converged=False, message=ended)
    beside = left_results.Ground(left_results.NOTHING, 0.0, 0.0, 0.0)
    monkeypatch.setattr(left_results, "measured_on", lambda *_: (beside, problem, problem, ""))
    monkeypatch.setattr(left_results, "fall_between", lambda *_: 0.0)
    monkeypatch.setattr(left_results, "counted_between", lambda *_: 1.0e-6)

    found, *_ = left_results.judged_leaving(problem, before, after, 1.0, 0)

    assert found == getattr(left_results, kind)
    assert found.startswith("FAILS") == (kind == "LOST")


def test_what_counts_as_a_fall_is_eight_times_the_larger_noise_of_the_two_ends(
    left_results: ModuleType, turned_results: ModuleType
) -> None:
    # The cost x0 has the terms |x0|, and the margin x1 - 1/4 the terms |x1| + 1/4. The old
    # result is on that constraint with the multiplier 2, which no move changes: the cost has
    # no curvature. The noise at an end is eight rounding errors of |x0| + 2 (|x1| + 1/4):
    # of 3/2 at (1/2, 1/4) and of 3 at (1, 3/4). A fall counts from eight times the larger.
    problem = turned_results.QuadraticProblem(
        curvature=np.zeros((2, 2)),
        slope=np.array([1.0, 0.0]),
        rates=np.array([[0.0, 1.0]]),
        bounds=np.array([0.25]),
        bends=np.zeros((1, 2, 2)),
        is_equality=np.array([False]),
    )
    old, new = np.array([0.5, 0.25]), np.array([1.0, 0.75])
    proof = turned_results.proof_of(problem, np.array([2.0]), old)
    largest = np.array([2.0])
    rounding = 8.0 * 8.0 * np.finfo(np.float64).eps

    counts = left_results.what_counts(largest, [(problem, old), (problem, new)])

    assert_allclose(counts, rounding * 3.0, rtol=1e-12)
    assert_allclose(left_results.what_counts(largest, [(problem, old)]), rounding * 1.5, rtol=1e-12)
    # Between the two ends of a result on one problem, the most that the multiplier can be
    # is taken from the proof of the old result: the 2 that it has.
    assert_allclose(turned_results.largest_multipliers(problem, proof), largest, rtol=1e-12)
    assert_allclose(
        left_results.counted_between(problem, proof, old, new), rounding * 3.0, rtol=1e-12
    )
    # Each end is measured on the problem that it is given with. With the bound at 5/4 the
    # margin has the terms |x1| + 5/4, and the noise at (1, 3/4) is that of 1 + 2 (3/4 + 5/4).
    further = replace(problem, bounds=np.array([1.25]))
    assert_allclose(
        left_results.what_counts(largest, [(problem, old), (further, new)]),
        rounding * 5.0,
        rtol=1e-12,
    )


def test_a_point_counts_beside_another_within_the_tolerance_where_it_is_feasible(
    left_results: ModuleType, turned_results: ModuleType
) -> None:
    # x0 + x1 over x1 >= 1/4, beside (1/2, 1/4): a point 9e-8 away on the bound counts, and
    # none does that is 1.1e-7 away in one variable, or below the bound, or is no point.
    problem = bound_on_one_variable(turned_results)
    point = np.array([0.5, 0.25])

    def counts(other: Any) -> bool:
        place = None if other is None else np.array(other)
        return bool(left_results.counts_beside(problem, point, place))

    assert counts([0.5 - 9.0e-8, 0.25])
    assert counts([0.5, 0.25 + 9.0e-8])
    assert not counts([0.5 - 1.1e-7, 0.25])
    assert not counts([0.5, 0.25 - 1.0e-12])
    assert not counts(None)


@pytest.mark.parametrize(
    ("old_found", "new_end", "new_found", "fall"),
    [
        # The search beside the new end is the poorer one, and the point that the other found
        # is within 1e-7 of the new end too: it is given to the judge, which then has nothing
        # lower, and the ends are as good as each other.
        (-5.0e-8, 4.0e-8, -3.0e-8, 0.0),
        # The point found beside the old result is 1.3e-7 from the new end, and is no point
        # beside it. What the judge finds there is 6e-8 higher, which the new end is.
        (-9.0e-8, 4.0e-8, -3.0e-8, -6.0e-8),
        # The search beside the old result was the poorer one, and the point found beside
        # the new end is within 1e-7 of the old result too: the ends are as good.
        (-2.0e-8, -4.0e-8, -9.0e-8, 0.0),
        # The point found beside the new end is 1.3e-7 from the old result, and the new end
        # is lower by what it has more.
        (-2.0e-8, -8.0e-8, -1.3e-7, 1.1e-7),
    ],
)
def test_a_point_found_beside_one_end_counts_beside_the_other_within_the_tolerance(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    old_found: float,
    new_end: float,
    new_found: float,
    fall: float,
) -> None:
    # x0 + x1 over x1 >= 1/4, with every point on the bound and given by how far it is from
    # 1/2 along x0, which is how much higher its cost is. The old result is at 0, and the
    # judge found the point `old_found` beside it. By itself the judge would find the point
    # `new_found` beside the new end: it is made by hand here, and takes a point that it is
    # given as known if that is lower. The feasible point at hand beside an end is the end.
    problem = bound_on_one_variable(turned_results)

    def on_the_bound(place: float) -> np.ndarray:
        return np.array([0.5 + place, 0.25])

    given: list[Any] = []

    def judge(*request: Any) -> Any:
        known = request[-1]
        given.append(known)
        found = on_the_bound(new_found)
        if known is not None and problem.cost(known) < problem.cost(found):
            found = known
        return turned_results.Verdict(0.0, 0.0, (), 0.0, problem.cost(found), found)

    monkeypatch.setattr(left_results, "judge", judge)
    monkeypatch.setattr(left_results, "feasible_beside", lambda _problem, point, _proof: point)
    beside_the_old = on_the_bound(old_found)
    old = left_results.Ground(
        left_results.NOTHING, problem.cost(beside_the_old), 0.0, 0.0, beside_the_old
    )
    old_end = left_results.End(problem, on_the_bound(0.0))
    new_point = on_the_bound(new_end)

    found = left_results.fall_between(old, old_end, left_results.End(problem, new_point), 3)

    assert_allclose(found, fall, rtol=0.0, atol=1e-15)
    # The judge is given the lowest feasible point at hand within 1e-7 of the new end: the
    # one found beside the old result where that is near enough and lower, and else the end.
    is_near = abs(old_found - new_end) <= 1.0e-7
    is_given = is_near and old_found < new_end
    assert_allclose(given, [beside_the_old if is_given else new_point], rtol=0.0, atol=0.0)
    # Each end may be measured on a problem of its own, whose costs count from another level:
    # a point found beside one end then counts beside the other only if it is feasible on the
    # problem of that end. With the bound of the old result 1e-9 higher, nothing of the new
    # end is, and the fall is what the two searches found, with the levels added.
    higher = replace(problem, bounds=problem.bounds + 1.0e-9)
    raised = np.array([0.5 + old_found, 0.25 + 1.0e-9])
    old = left_results.Ground(left_results.NOTHING, higher.cost(raised), 0.0, 0.0, raised)
    old_end = left_results.End(higher, np.array([0.5, 0.25 + 1.0e-9]), 1.0)
    given.clear()

    apart = left_results.fall_between(old, old_end, left_results.End(problem, new_point, 3.0), 3)

    lowest = min(new_found, old_found + 1.0e-9) if is_near else new_found
    assert_allclose(apart, (old_found + 1.0e-9) - lowest - 2.0, rtol=0.0, atol=1e-15)
    # With the cost of the old result's problem twice that of the new end's, a point that
    # counts beside the old result has the cost of that problem there: twice 3/4 and its
    # place. The point that the judge ends at beside the new end is the lowest of what it
    # finds and what it is given, and counts beside the old result within 1e-7 of it.
    doubled = replace(problem, slope=2.0 * problem.slope)
    old = left_results.Ground(
        left_results.NOTHING, doubled.cost(beside_the_old), 0.0, 0.0, beside_the_old
    )
    old_end = left_results.End(doubled, on_the_bound(0.0))

    twice = left_results.fall_between(old, old_end, left_results.End(problem, new_point), 3)

    ended_at = min(new_found, old_found) if is_near else new_found
    beside_old = min(old_found, ended_at) if abs(ended_at) <= 1.0e-7 else old_found
    assert_allclose(twice, 2.0 * (0.75 + beside_old) - (0.75 + ended_at), rtol=1e-14)


def test_a_new_end_with_no_feasible_point_beside_it_has_no_fall_to_measure(
    left_results: ModuleType, turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The judge finds no exactly feasible point within 1e-6 of the new end: there is no cost
    # to compare, and no point to count beside the old result.
    problem = bound_on_one_variable(turned_results)
    nothing = turned_results.Verdict(float("nan"), float("nan"), (), float("nan"))
    monkeypatch.setattr(left_results, "judge", lambda *_: nothing)
    old_point = np.array([0.5, 0.25])
    old = left_results.Ground(left_results.NOTHING, 0.75, 0.0, 0.0, old_point)
    ends = [left_results.End(problem, point) for point in (old_point, np.array([0.5, 0.2]))]

    assert np.isnan(left_results.fall_between(old, *ends, 0))


def verdict_of(turned_results: ModuleType, falls: Any, cost: float = 0.0) -> Any:
    """Return a verdict of the judge with given falls and a noise of 1e-15, or one with no point."""
    if falls is None:
        return turned_results.Verdict(float("nan"), float("nan"), (), float("nan"))
    return turned_results.Verdict(0.0, 0.0, tuple(falls), 1.0e-15, cost)


def test_what_is_beside_a_point_is_read_from_the_searches_together(
    left_results: ModuleType, turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Four verdicts with a noise of 1e-15, so that a fall counts from 8e-15: no exactly
    # feasible point, a fall of 3e-12 within the last radius, nothing beyond the noise, and a
    # search that ends 1e-13 above where it started and finds nothing lower. The cost is
    # x / 64 in one variable, whose one term at x = n has eight rounding errors of n / 64:
    # with the noise of the cost alone a fall would count from one rounding error times n.
    # The third verdict has falls of 8e-15, which count as none and are more than that.
    verdicts = [None, (0.0, 0.0, 9e-15, 1e-13, 2e-12, 3e-12), CLEAR, (0.0, 0.0, -1e-13, 0, 0, 0)]
    asked: list[tuple[int, ...]] = []
    problem = turned_results.QuadraticProblem(
        curvature=np.zeros((1, 1)),
        slope=np.array([1.0 / 64.0]),
        rates=np.zeros((0, 1)),
        bounds=np.zeros(0),
        bends=np.zeros((0, 1, 1)),
        is_equality=np.zeros(0, dtype=bool),
    )

    def searched(*request: Any) -> Any:
        asked.append(request[4])
        verdict = verdict_of(turned_results, verdicts[len(asked) - 1], 0.25)
        place = np.array([float(len(asked))])
        return replace(verdict, measured_from=place, found=(None, place + 0.5, None))

    monkeypatch.setattr(left_results, "searched", searched)

    grounds = [left_results.ground_of(problem, None, None, 0, (1,)) for _ in verdicts]

    assert [ground.kind for ground in grounds] == [
        left_results.NO_POINT,
        left_results.LOWER,
        left_results.NOTHING,
        left_results.UNDECIDED,
    ]
    assert [ground.fall for ground in grounds] == [0.0, 3e-12, 0.0, 0.0]
    assert np.isnan(grounds[0].cost)
    assert [ground.cost for ground in grounds[1:]] == [0.25, 0.25, 0.25]
    assert [ground.counted_as_none for ground in grounds[1:]] == [8e-15, 8e-15, 8e-15]
    rounding = np.finfo(np.float64).eps
    assert_allclose(
        [ground.counted_by_cost for ground in grounds[1:]],
        [2.0 * rounding, 3.0 * rounding, 4.0 * rounding],
        rtol=1e-12,
    )
    assert grounds[0].counted_by_cost == 0.0
    assert [ground.hidden for ground in grounds] == [0.0, 0.0, 8e-15, 0.0]
    # The point that the falls are measured from comes with each, but with the first, which
    # has none.
    assert grounds[0].measured_from is None
    assert [float(ground.measured_from[0]) for ground in grounds[1:]] == [2.0, 3.0, 4.0]
    # So do the points that the judge found within its radii, without the radii at which it
    # found none.
    assert grounds[0].found == ()
    assert [[float(place[0]) for place in ground.found] for ground in grounds[1:]] == [
        [2.5],
        [3.5],
        [4.5],
    ]
    assert asked == [(1,)] * 4


def bound_on_one_variable(turned_results: ModuleType) -> Any:
    """Return the cost x0 + x1 over x1 >= 1/4, in two variables."""
    return turned_results.QuadraticProblem(
        curvature=np.zeros((2, 2)),
        slope=np.array([1.0, 1.0]),
        rates=np.array([[0.0, 1.0]]),
        bounds=np.array([0.25]),
        bends=np.zeros((1, 2, 2)),
        is_equality=np.array([False]),
    )


@pytest.mark.parametrize(
    ("violation", "falls", "has_point_at_hand", "is_moved"),
    [
        # A result that meets the constraint is judged on the problem, whatever is found.
        (0.0, FAILED, True, False),
        (0.0, NEAR, False, False),
        (0.0, None, True, False),
        # One that violates it, within the tolerance, is judged once more with the constraint
        # moved to it where the judge failed or had no point, and where it found a lower
        # point with no feasible point at hand beside the result to measure from.
        (1.0e-8, CLEAR, True, False),
        (1.0e-8, FAILED, True, True),
        (1.0e-8, None, True, True),
        (1.0e-8, NEAR, True, False),
        (1.0e-8, NEAR, False, True),
    ],
)
def test_an_old_result_is_judged_with_its_constraints_moved_only_where_the_judge_may_mislead(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    violation: float,
    falls: list[float] | None,
    has_point_at_hand: bool,
    is_moved: bool,
) -> None:
    problem = bound_on_one_variable(turned_results)
    point = np.array([0.5, 0.25 - violation])
    proof = turned_results.proof_of(problem, np.array([1.0]), point)
    judged_on: list[Any] = []

    def searched(target: Any, *_: Any) -> Any:
        judged_on.append(target)
        return verdict_of(turned_results, falls if len(judged_on) == 1 else CLEAR)

    monkeypatch.setattr(left_results, "searched", searched)
    monkeypatch.setattr(
        left_results, "feasible_beside", lambda *_: point if has_point_at_hand else None
    )

    ground, target = left_results.old_ground(problem, point, proof, 0, (1,))

    assert len(judged_on) == (2 if is_moved else 1)
    assert judged_on[0] is problem
    assert (target is problem) == (not is_moved)
    assert target is judged_on[-1]
    assert target.margins(point)[0] >= 0.0 or not is_moved
    if is_moved:
        assert ground.kind == left_results.NOTHING


@pytest.mark.parametrize(
    ("new_cost", "second_kind", "asked", "kind"),
    [
        # Lower by 1e-3 where 1e-6 counts: the judge is asked of the old result once, and the
        # result passes whatever more searches would find.
        (-1.0e-3, "LOWER", [(1,)], "HAD_LOWER"),
        # No lower by what counts: it is asked as often as `searched` asks, and what it then
        # finds beside the old result decides.
        (0.0, "LOWER", [(1,), (1, 4, 16)], "HAD_LOWER"),
        (0.0, "NOTHING", [(1,), (1, 4, 16)], "LOST"),
        (1.0e-3, "NOTHING", [(1,), (1, 4, 16)], "HIGHER"),
    ],
)
def test_the_judge_is_asked_of_an_old_result_once_where_the_new_end_is_lower_by_what_counts(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    new_cost: float,
    second_kind: str,
    asked: list[tuple[int, ...]],
    kind: str,
) -> None:
    # The first search finds a lower point beside the old result, whose feasible point has
    # the cost 0. The new end is not converged.
    problem = bound_on_one_variable(turned_results)
    before = refinement([0.5, 0.25], [1.0])
    after = refinement([0.25, 0.25], [0.0], converged=False)
    efforts: list[tuple[int, ...]] = []

    def old_ground(target: Any, *request: Any) -> Any:
        efforts.append(request[-1])
        found = "LOWER" if len(efforts) == 1 else second_kind
        return left_results.Ground(getattr(left_results, found), 0.0, 1.0e-3, 0.0), target

    monkeypatch.setattr(left_results, "old_ground", old_ground)
    monkeypatch.setattr(left_results, "fall_between", lambda old, *_: old.cost - new_cost)
    monkeypatch.setattr(left_results, "counted_between", lambda *_: 1.0e-6)

    found, detail, new, counts, higher = left_results.judged_leaving(problem, before, after, 1.0, 0)

    assert efforts == asked
    assert left_results.EFFORTS == (1, 4, 16)
    assert found == getattr(left_results, kind)
    assert "not converged" in detail
    assert new is None
    assert counts == 1.0e-6
    # The feasible point beside the old result has the cost 0: the new end is above it by
    # its own cost where that is more, and by nothing where it is lower.
    assert higher == max(new_cost, 0.0)


def test_a_violation_is_of_rounding_up_to_what_the_spacing_of_the_variables_changes(
    left_results: ModuleType, turned_results: ModuleType
) -> None:
    # x0 + x1 over x1 / 128 >= 1 / 512, at x1 below 1/4. One rounding error of x1 changes the
    # margin by x1 / 128 of it, and the margin has the terms |x1| / 128 + 1 / 512: together
    # (1 + 16) / 512 rounding errors, which is 7.4e-18. A violation of two spacings of x1,
    # 1.1e-16 / 128, is within that. One of 1e-9 is not, and neither is no violation.
    problem = replace(
        bound_on_one_variable(turned_results),
        rates=np.array([[0.0, 1.0 / 128.0]]),
        bounds=np.array([1.0 / 512.0]),
    )
    spacing = np.spacing(0.25)

    def is_off(below: float) -> bool:
        return bool(left_results.is_off_by_rounding(problem, np.array([0.5, 0.25 - below])))

    assert_allclose(17.0 / 512.0 * np.finfo(np.float64).eps, 7.4e-18, rtol=1e-2)
    assert is_off(2.0 * spacing)
    assert not is_off(1.0e-9)
    # A spacing of x1 is a quarter of a rounding error, and changes the margin by 1/512 of
    # one: 16 spacings below the bound are within the 17/512, and 18 are not. With seven of
    # the terms of the margin in the place of eight the bound would be at 15, and with nine
    # at 19.
    assert is_off(16.0 * spacing)
    assert not is_off(18.0 * spacing)
    assert not is_off(0.0)
    assert not is_off(-2.0 * spacing)
    # An equality is off from either side, and by its terms alone it would be met within four
    # rounding errors: a point two spacings above it is off by rounding as well.
    equality = replace(problem, is_equality=np.array([True]))
    assert left_results.is_off_by_rounding(equality, np.array([0.5, 0.25 + 2.0 * spacing]))
    # A problem that counts its variables from the point, as the four families of issue 101
    # do: the margin x1 - 1/2 has no terms there but a floor of 1e-8, of which eight rounding
    # errors are 1.8e-23. The variable is stored as 1/2, whose rounding changes the margin by
    # 1.1e-16, which is all the rest. A point one spacing of the variable below the bound,
    # 5.6e-17, is off by rounding for that alone.
    centred = replace(
        bound_on_one_variable(turned_results),
        bounds=np.array([0.0]),
        centre=np.array([0.5, 0.5]),
        margin_floors=np.array([1.0e-8]),
    )
    assert left_results.is_off_by_rounding(centred, np.array([0.5, 0.5 - spacing]))
    assert not left_results.is_off_by_rounding(centred, np.array([0.5, 0.5 - 4.0 * spacing]))


def test_a_violation_is_of_rounding_up_to_what_the_refinement_allows_a_margin_to_be_off(
    left_results: ModuleType, turned_results: ModuleType
) -> None:
    # x0 + x1 over x1 >= 1/4, at x1 below 1/4 by d. As the refinement counts them, the terms
    # of the margin are |x1 - 1/4| + |x1| = d + (1/4 - d) = 1/4, of which it allows 64
    # rounding errors: 16 errors. The judge takes for rounding one error of x1, which is
    # 1/4, and eight of the terms |x1| + 1/4 = 1/2 as it counts them: 4.25 errors.
    problem = bound_on_one_variable(turned_results)
    error = np.finfo(np.float64).eps

    def place(errors: float) -> np.ndarray:
        return np.array([0.5, 0.25 - errors * error])

    def is_off(errors: float, is_allowed: bool) -> bool:
        allowed = None
        if is_allowed:
            allowed = left_results.refined_allowances(problem.scaled(), place(errors), 1.0)
        return bool(left_results.is_off_by_rounding(problem, place(errors), allowed))

    for errors in (4.0, 10.0, 16.0):
        allowance = left_results.refined_allowances(problem.scaled(), place(errors), 1.0)
        assert_allclose(allowance, [16.0 * error], rtol=1e-12)
    # A violation of 10 errors is rounding by what the refinement allows, and none by what
    # the judge takes alone. 16 are the most that the refinement allows, and 17 are not.
    assert is_off(4.0, False)
    assert not is_off(4.5, False)
    assert not is_off(10.0, False)
    assert is_off(10.0, True)
    assert is_off(16.0, True)
    assert not is_off(17.0, True)
    assert not is_off(0.0, True)
    # What the refinement allows widens what the judge takes and does not narrow it: with an
    # allowance of nothing, 4 errors are rounding as before.
    assert left_results.is_off_by_rounding(problem, place(4.0), np.zeros(1))
    # The terms are those of the problem as the refinement is given it. One that counts its
    # variables from a centre at 1/2 gives offsets of -1/2: at a point d below the bound of
    # x1 - 1/2 the terms are d + d. Given with no offset, as the family `bent` is, the
    # variable counts as its value, and the terms are d + (1/2 - d) = 1/2.
    centred = replace(problem, bounds=np.array([0.0]), centre=np.array([0.5, 0.5]))
    below = np.array([0.5, 0.5 - 8.0 * error])
    from_the_centre = left_results.refined_allowances(centred.scaled(), below, 1.0)
    with_no_offset = left_results.refined_allowances(
        replace(centred.scaled(), offsets=np.zeros(2)), below, 1.0
    )
    assert_allclose(from_the_centre, [64.0 * error * 16.0 * error], rtol=1e-12)
    assert_allclose(with_no_offset, [32.0 * error], rtol=1e-12)


@pytest.mark.parametrize(("is_allowed", "label"), [(True, "MOVED_TO_END"), (False, None)])
def test_the_constraints_are_moved_to_a_new_end_that_is_off_by_what_the_refinement_allows(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    is_allowed: bool,
    label: str | None,
) -> None:
    # x0 + x1 over x1 >= 1/4, with the old result at (1/2, 1/4) and the new end 10 rounding
    # errors below the bound: more than the 4.25 that the judge takes for rounding, and less
    # than the 16 that the refinement allows there. The judge finds no feasible point beside
    # the new end. With the allowance of the refinement the bound is moved to that end, and
    # without it nothing is moved.
    problem = bound_on_one_variable(turned_results)
    ends = (np.array([0.5, 0.25]), np.array([0.25, 0.25 - 10.0 * np.finfo(np.float64).eps]))
    allowed = None
    if is_allowed:
        allowed = left_results.refined_allowances(problem.scaled(), ends[1], 1.0)
    beside = left_results.Ground(left_results.NOTHING, 0.75, 0.0, 0.0, ends[0])

    def lowest_beside(_target: Any, point: Any, *_: Any) -> Any:
        return (0.625, ends[0]) if point is ends[0] else (np.nan, None)

    monkeypatch.setattr(left_results, "old_ground", lambda *_: (beside, problem))
    monkeypatch.setattr(left_results, "lowest_beside", lowest_beside)

    _, judged_on, beside_new, moved = left_results.measured_on(
        problem, ends, None, 0, (1,), None, allowed
    )

    assert moved == ("" if label is None else getattr(left_results, label))
    assert (judged_on is problem) == (label is None)
    assert beside_new is judged_on
    assert (judged_on.margins(ends[1])[0] >= 0.0) == (label is not None)


def test_a_result_that_left_is_measured_with_what_the_refinement_allows_at_its_new_end(
    left_results: ModuleType, turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # x0 + x1 over x1 >= 1/4. The allowance is that of the problem as the refinement was
    # given it, at the new end, and it is given to both askings of the judge. At the new end
    # (1/4, 3/4) the terms of the margin are |x1 - 1/4| + |x1| = 1/2 + 3/4, of which 64
    # rounding errors are 80. At the old result they are 1/4, which would give 16. Without
    # that problem there is no allowance.
    problem = bound_on_one_variable(turned_results)
    error = np.finfo(np.float64).eps
    before = refinement([0.5, 0.25], [1.0])
    after = refinement([0.25, 0.75], [0.0], converged=False)
    beside = left_results.Ground(left_results.NOTHING, 0.0, 0.0, 0.0)
    given: list[Any] = []

    def measured_on(*request: Any) -> Any:
        given.append(request[6])
        return beside, problem, problem, ""

    monkeypatch.setattr(left_results, "measured_on", measured_on)
    monkeypatch.setattr(left_results, "fall_between", lambda *_: 0.0)
    monkeypatch.setattr(left_results, "counted_between", lambda *_: 1.0e-6)

    left_results.judged_leaving(problem, before, after, 1.0, 0, problem.scaled())
    left_results.judged_leaving(problem, before, after, 1.0, 0)

    assert len(given) == 4
    for allowed in given[:2]:
        assert_allclose(allowed, [80.0 * error], rtol=1e-12)
    assert given[2:] == [None, None]


@pytest.mark.parametrize(("is_only_counted", "offset"), [(False, -0.5), (True, 0.0)])
def test_a_result_that_left_is_judged_with_the_problem_as_the_refinement_was_given_it(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    is_only_counted: bool,
    offset: float,
) -> None:
    # What the refinement allows for the rounding of a margin depends on the offsets of the
    # problem as it was given, so the script hands that problem to the judging of a result
    # that left. A problem that counts its variables from a centre at 1/2 is given with
    # offsets of -1/2, and one of the family that is only counted with no offset.
    given: list[Any] = []

    def judged_leaving(*request: Any) -> Any:
        given.append(request)
        return "judged", "why", None, 0.0, 0.0

    problem = replace(bound_on_one_variable(turned_results), centre=np.array([0.5, 0.5]))
    case = left_results.Posed(problem, [(np.array([0.5, 0.5]), 1.0)], False, is_only_counted)
    before = refinement([0.25, 0.25], message=_active_set.MESSAGE_VERIFIED)
    after = refinement([0.375, 0.25], converged=False, message="stopped")
    monkeypatch.setattr(left_results, "judged_leaving", judged_leaving)

    finding = left_results.finding_of(case, "box 3/0", case.starts[0], before, after, 3, False)

    assert finding.kind == "judged"
    ((judged, old, new, scale, seed, scaled),) = given
    assert judged is problem
    assert (old, new, scale, seed) == (before, after, 1.0, 3)
    assert_allclose(scaled.offsets, [offset, offset], rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("below", "is_found", "is_old_moved", "label"),
    [
        # Two spacings below the bound, which is rounding, and the judge finds no feasible
        # point beside the new end: the bound is moved to that end, for both ends.
        (2.0 * np.spacing(0.25), False, False, "MOVED_TO_END"),
        (2.0 * np.spacing(0.25), False, True, "MOVED_TO_BOTH"),
        # The judge finds one: nothing more is moved.
        (2.0 * np.spacing(0.25), True, False, None),
        (2.0 * np.spacing(0.25), True, True, "MOVED_TO_IT"),
        # 3e-8 below, which is within the tolerance of the refinement and far more than
        # rounding: moving the bound there would credit the end with what the violation buys.
        # And on the bound, where nothing is violated. Nothing is moved, and the end has no
        # feasible point to measure from.
        (3.0e-8, False, False, None),
        (0.0, False, False, None),
    ],
)
def test_the_ends_are_compared_with_the_constraints_moved_to_a_new_end_that_is_off_by_rounding(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    below: float,
    is_found: bool,
    is_old_moved: bool,
    label: str | None,
) -> None:
    # x0 + x1 over x1 >= 1/4, with the old result at (1/2, 1/4). What the judge finds is
    # made by hand: beside the old result nothing lower,
    # on the problem or on the problem with a bound that was moved 1e-9 to that result, and
    # beside the new end a feasible point or none. The new end is below the bound of that
    # problem. On a problem whose bound was moved to the new end the judge finds a point of
    # cost 5/8 beside the old result.
    problem = bound_on_one_variable(turned_results)
    for_the_old = replace(problem, bounds=problem.bounds - 1.0e-9) if is_old_moved else problem
    ends = (np.array([0.5, 0.25]), np.array([0.25, float(for_the_old.bounds[0]) - below]))
    beside_the_old = np.array([0.5, 0.25 + 1.0e-9])
    asked: list[tuple[Any, Any]] = []

    def old_ground(*_: Any) -> Any:
        beside = left_results.Ground(left_results.NOTHING, 0.75, 0.0, 0.0, beside_the_old)
        return beside, for_the_old

    def lowest_beside(target: Any, point: Any, _seed: int, at_hand: Any) -> Any:
        # The feasible point that was found beside the old result, which is not that result,
        # is at hand in every search.
        assert at_hand is beside_the_old
        asked.append((target, point))
        if point is ends[0]:
            return 0.625, np.array([0.375, 0.25])
        return (0.5, ends[1]) if is_found else (np.nan, None)

    monkeypatch.setattr(left_results, "old_ground", old_ground)
    monkeypatch.setattr(left_results, "lowest_beside", lowest_beside)

    old, judged_on, beside_new, moved = left_results.measured_on(problem, ends, None, 0, (1,))

    is_moved = label in ("MOVED_TO_END", "MOVED_TO_BOTH")
    assert moved == ("" if label is None else getattr(left_results, label))
    assert (judged_on is for_the_old) == (not is_moved)
    assert beside_new is judged_on
    # What is beside the old result is as it was judged, on the problem before the move. Its
    # feasible point is the one of the moved problem, which the two ends are compared on.
    assert old.kind == left_results.NOTHING
    assert old.cost == (0.625 if is_moved else 0.75)
    if is_moved:
        assert judged_on.margins(ends[1])[0] >= 0.0
        assert judged_on.margins(ends[1])[0] < 1.0e-12
        assert asked[-1][0] is judged_on
        assert asked[-1][1] is ends[0]
        assert_allclose(old.measured_from, [0.375, 0.25], rtol=0.0, atol=0.0)

    # Where the new end is measured on a problem of its own, the model at that end of a
    # problem that is not quadratic, its bound is moved as far as the old result's was, and
    # where it is moved to the new end, the old result's is moved as far again.
    at_the_end = replace(problem, slope=np.array([2.0, 3.0]))

    old, judged_on, beside_new, moved = left_results.measured_on(
        problem, ends, None, 0, (1,), at_the_end
    )

    assert moved == ("" if label is None else getattr(left_results, label))
    assert_allclose(beside_new.slope, [2.0, 3.0], rtol=0.0, atol=0.0)
    assert_allclose(judged_on.slope, problem.slope, rtol=0.0, atol=0.0)
    assert_allclose(beside_new.bounds, judged_on.bounds, rtol=0.0, atol=0.0)
    # It is moved by what the new end violates it by, and by two rounding errors of the terms
    # of the margin, 1/2, more.
    further = below + np.finfo(np.float64).eps if is_moved else 0.0
    assert_allclose(judged_on.bounds - for_the_old.bounds, [-further], rtol=1e-9, atol=0.0)


@pytest.mark.parametrize(("fall", "kind"), [(1.0e-3, "HAD_LOWER"), (-1.0e-3, "HIGHER")])
def test_a_result_that_is_measured_on_a_moved_problem_says_so_unless_it_fails(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    fall: float,
    kind: str,
) -> None:
    # The old result had a lower point beside it, by the judge on the problem with the
    # constraints moved to the new end. Where the new end is lower the result passes, and its
    # kind says on which problem it was measured. Where it is higher it fails, and is listed
    # as failing and no more.
    problem = bound_on_one_variable(turned_results)
    before = refinement([0.5, 0.25], [1.0])
    after = refinement([0.25, 0.25], [0.0], converged=False)
    beside = left_results.Ground(left_results.LOWER, 0.0, 1.0e-3, 0.0)
    moved = left_results.MOVED_TO_END
    monkeypatch.setattr(left_results, "measured_on", lambda *_: (beside, problem, problem, moved))
    monkeypatch.setattr(left_results, "fall_between", lambda *_: fall)
    monkeypatch.setattr(left_results, "counted_between", lambda *_: 1.0e-6)

    found, *_ = left_results.judged_leaving(problem, before, after, 1.0, 0)

    assert found == getattr(left_results, kind) + ("" if kind == "HIGHER" else moved)
    assert found.startswith("FAILS") == (kind == "HIGHER")


def test_a_new_end_that_is_converged_is_judged_with_the_constraints_moved_to_it(
    left_results: ModuleType, turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A new end 3e-8 below the constraint x1 >= 1/4, which is within the tolerance. The judge
    # is given the problem with that constraint moved to the end, which then meets it, and
    # the multiplier of the result in the units of the problem: 1/2 times the scale 4.
    problem = bound_on_one_variable(turned_results)
    after = refinement([0.5, 0.25 - 3.0e-8], [0.5])
    given: list[Any] = []

    def searched(*request: Any) -> Any:
        given.append(request)
        return verdict_of(turned_results, CLEAR)

    monkeypatch.setattr(left_results, "searched", searched)

    ground = left_results.new_ground(problem, after, 4.0, 7)

    (target, point, proof, seed, efforts) = given[0]
    assert ground.kind == left_results.NOTHING
    assert problem.margins(after.point)[0] < 0.0
    assert target.margins(after.point)[0] >= 0.0
    assert_allclose(point, after.point, rtol=0.0, atol=0.0)
    assert_allclose(proof.multipliers, [2.0], rtol=0.0, atol=0.0)
    assert (seed, efforts) == (7, (1, 4, 16))


def test_a_problem_of_issue_101_is_posed_with_its_one_start_and_whether_that_is_a_saddle(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The start of a problem of the four families is its centre, and it is a saddle where the
    # least eigenvalue is below zero by more than its rounding. A family of the script of
    # section 13.7 is posed as that script poses it, with six starts and no saddle known.
    problem = SimpleNamespace(variable_count=3)
    drawn: list[tuple[float, float]] = [(-2.0e-9, 1.0e-9), (-1.0e-9, 1.0e-9), (1.0, 1.0e-9)]
    monkeypatch.setattr(
        left_results, "small_multiplier_problem", lambda *_: (problem, *drawn.pop(0))
    )

    cases = [left_results.posed_for_leaving("box", seed) for seed in range(3)]
    other = left_results.posed_for_leaving("weak", 5)

    assert [case.is_saddle for case in cases] == [True, False, False]
    for case in cases:
        assert case.problem is problem
        ((start, scale),) = case.starts
        assert_allclose(start, [0.5, 0.5, 0.5], rtol=0.0, atol=0.0)
        assert scale == 1.0
    assert len(other.starts) == 6
    assert not other.is_saddle


def test_the_counts_of_the_judged_points_give_the_largest_fall(left_results: ModuleType) -> None:
    # Five points. Beside the third and the fourth the judge found a fall that counted as none
    # and is more than the rounding of the cost explains, 5e-13 and 2e-12: issue 137, part 3.
    grounds = [
        left_results.Ground(left_results.LOWER, 0.0, 2.0e-10, 8.0e-15),
        left_results.Ground(left_results.LOWER, 0.0, 3.0e-10, 4.0e-12),
        left_results.Ground(left_results.NOTHING, 0.0, 0.0, 8.0e-13, hidden=5.0e-13),
        left_results.Ground(left_results.UNDECIDED, 0.0, 0.0, 3.0e-12, hidden=2.0e-12),
        left_results.Ground(left_results.NO_POINT, float("nan"), 0.0, 0.0),
    ]

    assert left_results.counted(grounds) == (
        "2 of 5 have a lower point within 1e-4, by 3.0e-10 at the most; 2 more have a search "
        "that failed or no feasible point; the largest fall that would have counted as none is "
        "4.0e-12; 2 have a fall that counted as none by the rounding of the margins alone, by "
        "2.0e-12 at the most"
    )
    assert left_results.counted([]) == (
        "0 of 0 have a lower point within 1e-4; 0 more have a search that failed or no feasible "
        "point; the largest fall that would have counted as none is 0.0e+00; 0 have a fall that "
        "counted as none by the rounding of the margins alone"
    )


@pytest.mark.parametrize(
    ("fall", "by_cost", "hidden"),
    [
        # More than the rounding of the cost explains, and no more than counts: hidden.
        (5.0e-13, 1.0e-15, 5.0e-13),
        (1.0e-12, 1.0e-15, 1.0e-12),
        # Within the rounding of the cost, or a fall that counts, or no fall.
        (1.0e-15, 1.0e-15, 0.0),
        (2.0e-12, 1.0e-15, 0.0),
        (0.0, 1.0e-15, 0.0),
        # What the cost alone counts is not known.
        (5.0e-13, 0.0, 0.0),
    ],
)
def test_a_fall_that_only_the_rounding_of_the_margins_counts_as_none_is_told(
    left_results: ModuleType, fall: float, by_cost: float, hidden: float
) -> None:
    # Issue 137, part 3: a fall counts from 1e-12 here, with the margins and the most that
    # their multipliers can be, which has no bound.
    assert left_results.hidden_by_margins(fall, by_cost, 1.0e-12) == hidden


def findings_of(
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    before: _active_set.Refinement,
    after: _active_set.Refinement,
    is_saddle: bool,
    is_staying_judged: bool = False,
) -> Any:
    """Return what the script finds of one start at 1/2 whose two results are given."""
    case = left_results.Posed(one_variable(left_results), [(np.array([0.5]), 1.0)], is_saddle)
    module = SimpleNamespace(refine=lambda *_: after, MESSAGE_VERIFIED=_active_set.MESSAGE_VERIFIED)
    monkeypatch.setattr(left_results, "posed_for_leaving", lambda *_: case)
    monkeypatch.setattr(left_results, "load", lambda _: SimpleNamespace(refine=lambda *_: before))
    monkeypatch.setattr(left_results, "_active_set", module)
    monkeypatch.setattr(left_results, "new_ground", lambda *_: beside_the_new_end(left_results))
    monkeypatch.setattr(
        left_results,
        "judged_leaving",
        lambda *_: ("judged", "why", beside_it(left_results), 2.0e-9, 3.0e-9),
    )
    monkeypatch.setattr(left_results, "refined_allowances", lambda *_: np.zeros(1))
    (finding,), _, _ = left_results.sorted_seed(("revision", "box", 3, is_staying_judged, []))
    assert finding.case == "box 3/0"
    return finding


def one_variable(left_results: ModuleType) -> Any:
    """Return the cost x over x >= 1/4, in one variable, which the tests of the starts pose."""
    return left_results.QuadraticProblem(
        curvature=np.zeros((1, 1)),
        slope=np.ones(1),
        rates=np.ones((1, 1)),
        bounds=np.array([0.25]),
        bends=np.zeros((1, 1, 1)),
        is_equality=np.array([False]),
    )


def beside_the_new_end(left_results: ModuleType) -> Any:
    """Return what a judge made by hand finds beside a new end or a result that stays."""
    return left_results.Ground(left_results.LOWER, 0.25, 1.0e-9, 8.0e-15)


def beside_it(left_results: ModuleType) -> Any:
    """Return what a judge made by hand gives with a result that left."""
    return left_results.Ground(left_results.NOTHING, 0.25, 0.0, 8.0e-15, np.array([0.25]))


def test_every_start_is_sorted_by_what_became_of_its_result(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One start at 1/2, with the results of the revision and of today made by hand. A saddle
    # by the numbers drawn must not be verified at the start, also where the revision did not
    # verify it. A result that is the same in every number is judged only where the staying
    # results are asked for and it is converged. One that was not converged must be the same.
    # A saddle that is left is counted, and its new end judged where it is converged. Any
    # other result that was converged and is no more the same is judged as one that left.
    verified = _active_set.MESSAGE_VERIFIED
    at_start = refinement([0.5], message=verified)
    elsewhere = refinement([0.25], message=verified)
    stopped = refinement([0.25], converged=False, message="stopped")

    def found(*arguments: Any) -> Any:
        return findings_of(left_results, monkeypatch, *arguments)

    kept = found(at_start, at_start, True)
    kept_again = found(stopped, at_start, True)
    same = found(at_start, at_start, False)
    same_and_judged = found(at_start, at_start, False, True)
    same_and_stopped = found(stopped, stopped, False, True)
    changed = found(stopped, elsewhere, False)
    saddle_left = found(at_start, elsewhere, True)
    saddle_left_for_nothing = found(at_start, stopped, True)
    left = found(elsewhere, stopped, True)

    assert kept.kind == kept_again.kind == left_results.SADDLE_KEPT
    assert (same.kind, same.stayed_ground) == (left_results.UNCHANGED, None)
    assert same_and_judged.stayed_ground == beside_the_new_end(left_results)
    assert (same_and_stopped.kind, same_and_stopped.stayed_ground) == (left_results.UNCHANGED, None)
    assert (changed.kind, changed.detail) == (left_results.CHANGED, f"stopped -> {verified}")
    assert (saddle_left.kind, saddle_left.new_ground) == (
        left_results.SADDLE_LEFT,
        beside_the_new_end(left_results),
    )
    assert (saddle_left_for_nothing.kind, saddle_left_for_nothing.new_ground) == (
        left_results.SADDLE_LEFT,
        None,
    )
    assert left[:3] == ("judged", "box 3/0", "why")
    assert left.new_ground.kind == left_results.NOTHING
    assert_allclose(left.new_ground.measured_from, [0.25], rtol=0.0, atol=0.0)
    assert left[4:] == (None, 2.0e-9, 3.0e-9)


@pytest.mark.parametrize(
    ("raising", "kind"),
    [((True, True), "RAISED"), ((True, False), "RAISED_BEFORE"), ((False, True), "RAISED_ONCE")],
)
def test_a_start_from_which_the_refinement_raises_fails_only_if_it_did_not_raise_before(
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    raising: tuple[bool, bool],
    kind: str,
) -> None:
    # The error of issue 109 came from the search of SciPy that brings a start back to its
    # constraints, before any step, and was the same for every module with that search, up
    # to the change that goes on from the start where SciPy raises. A start that raises with
    # both modules is listed and not judged. One that raised with the module of the revision
    # alone had no result to compare with, and is listed with what it gives now. One that
    # raises with the module that is checked out alone fails.
    result = refinement([0.5], message=_active_set.MESSAGE_VERIFIED)

    def refining(is_raising: bool) -> Any:
        def refine(*_: Any) -> Any:
            if is_raising:
                raise ValueError("`x` is not within the trust region.")
            return result

        return refine

    case = left_results.Posed(one_variable(left_results), [(np.array([0.5]), 1.0)], False)
    module = SimpleNamespace(
        refine=refining(raising[1]), MESSAGE_VERIFIED=_active_set.MESSAGE_VERIFIED
    )
    monkeypatch.setattr(left_results, "posed_for_leaving", lambda *_: case)
    monkeypatch.setattr(
        left_results, "load", lambda _: SimpleNamespace(refine=refining(raising[0]))
    )
    monkeypatch.setattr(left_results, "_active_set", module)

    (finding,), _, _ = left_results.sorted_seed(("revision", "shared", 3, True, []))

    error = "`x` is not within the trust region."
    now = f" -> {_active_set.MESSAGE_VERIFIED}" if kind == "RAISED_BEFORE" else ""
    assert finding.kind == getattr(left_results, kind)
    assert finding.detail == error + now
    assert finding.kind.startswith("FAILS") == (kind == "RAISED_ONCE")


def scaled_cubic(cubic: float) -> _active_set.ScaledProblem:
    """Return x0**2 + x0 x1 + x1 + cubic x1**3 over x0 + x1**2 >= 1/2, with a cost scale of 4."""

    def cost(x: jax.Array) -> jax.Array:
        return x[0] ** 2 + x[0] * x[1] + x[1] + cubic * x[1] ** 3

    def margins(x: jax.Array) -> jax.Array:
        return jnp.stack([x[0] + x[1] ** 2 - 0.5])

    return _active_set.ScaledProblem(
        objective_and_gradient=jax.value_and_grad(cost),
        objective_hessian=jax.hessian(cost),
        margins=margins,
        margins_jacobian=jax.jacfwd(margins),
        margins_hessian=jax.jacfwd(jax.jacfwd(margins)),
        is_equality=np.array([False]),
        offsets=np.zeros(2),
    )


def test_the_model_of_a_quadratic_problem_at_a_point_is_the_problem(
    left_results: ModuleType,
) -> None:
    # x0**2 + x0 x1 + x1 over x0 + x1**2 >= 1/2, at (1/2, 1/4), where the cost is 5/8, its
    # gradient (5/4, 3/2) and the margin 1/16 with the gradient (1, 1/2). The model counts
    # from that point, in the units of the cost, whatever the scale that `refine` is given:
    # at (3/4, 1) it gives the cost 37/16 less the 5/8, and the margin 5/4. Its floors are the
    # sums of the magnitudes of the terms at the point: of the cost, its value and
    # 5/8 + 3/8 + (2/4 + 2/8) / 2, which is 2, and of the margin 1/16 + 1/2 + 1/8 + 1/16.
    problem = scaled_cubic(0.0)
    point, other = np.array([0.5, 0.25]), np.array([0.75, 1.0])

    model = left_results.model_at(problem, point, 4.0)

    assert_allclose(model.centre, point, rtol=0.0, atol=0.0)
    assert_allclose(model.cost(other), 37.0 / 16.0 - 0.625, rtol=1e-14)
    assert_allclose(model.gradient(point), [1.25, 1.5], rtol=1e-14)
    assert_allclose(model.margins(point), [0.0625], rtol=1e-14)
    assert_allclose(model.margins(other), [1.25], rtol=1e-14)
    assert_allclose(model.jacobian(other), [[1.0, 2.0]], rtol=1e-14)
    assert_allclose(model.cost_floor, 2.0, rtol=1e-14)
    assert_allclose(model.margin_floors, [0.75], rtol=1e-14)
    assert_allclose(model.scaled().offsets, -point, rtol=0.0, atol=0.0)
    assert left_results.is_the_model(problem, model, other, 4.0)
    assert not left_results.is_the_model(scaled_cubic(1.0e-6), model, other, 4.0)


@pytest.mark.parametrize(("cubic", "is_converged"), [(0.0, True), (1.0, False)])
def test_a_call_that_left_is_judged_on_the_models_of_its_problem_at_its_two_ends(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch, cubic: float, is_converged: bool
) -> None:
    # The old result is at (1/2, 1/4) and the new end at (1/4, 1/2), where the cost of the
    # problem itself, with the cubic term or without, is taken: the model at the old result
    # says nothing of a point that far. Without the term the costs are 5/8 and 11/16, so
    # that the new end is 1/16 higher, and with it 41/64 and 13/16. The feasible point beside
    # the old result is 1/1000 lower than the result, by the judge, and the one beside the new
    # end 2/1000 lower than that end: both are taken off, which leaves the new end 1/1000 less
    # high. The new end is measured on the model at the old result where the problem is
    # quadratic, which is then the problem, and on the model at the new end where it is not.
    problem = scaled_cubic(cubic)
    before = refinement([0.5, 0.25], [1.0])
    after = refinement([0.25, 0.5], [1.0], converged=is_converged)
    judged_on: list[Any] = []

    def old_ground(model: Any, *_: Any) -> Any:
        judged_on.append(model)
        return left_results.Ground(left_results.NOTHING, -1.0e-3, 0.0, 0.0), model

    def lowest_beside(model: Any, point: Any, *_: Any) -> tuple[float, None]:
        judged_on.append(model)
        return float(model.cost(point)) - 2.0e-3, None

    def new_ground(model: Any, *_: Any) -> Any:
        judged_on.append(model)
        return left_results.Ground(left_results.NOTHING, 0.0, 0.0, 0.0)

    counted: list[tuple[Any, Any]] = []

    def what_counts(_largest: Any, ends: list[tuple[Any, Any]]) -> float:
        counted.extend(ends)
        return 1.0e-6

    monkeypatch.setattr(left_results, "old_ground", old_ground)
    monkeypatch.setattr(left_results, "lowest_beside", lowest_beside)
    monkeypatch.setattr(left_results, "new_ground", new_ground)
    monkeypatch.setattr(left_results, "what_counts", what_counts)

    kind, detail = left_results.judged_call(problem, before, after, 4.0, 0)

    higher = (0.0625 if cubic == 0.0 else 0.8125 - 0.640625) + 1.0e-3 - 2.0e-3
    assert kind == left_results.HIGHER
    assert f"lower by {-higher:.1e}" in detail
    assert detail.endswith("the problem is quadratic" if cubic == 0.0 else "not quadratic")
    assert_allclose(judged_on[0].centre, [0.5, 0.25], rtol=0.0, atol=0.0)
    at_the_new_end = [0.5, 0.25] if cubic == 0.0 else [0.25, 0.5]
    assert_allclose(judged_on[1].centre, at_the_new_end, rtol=0.0, atol=0.0)
    # What counts as a fall has the noise of both ends, each on the problem that it is
    # measured on.
    (old_problem, old_place), (new_problem, new_place) = counted
    assert old_problem is judged_on[0]
    assert new_problem is judged_on[1]
    assert_allclose(old_place, [0.5, 0.25], rtol=0.0, atol=0.0)
    assert_allclose(new_place, [0.25, 0.5], rtol=0.0, atol=0.0)
    assert len(judged_on) == (3 if is_converged else 2)
    if is_converged:
        assert_allclose(judged_on[2].centre, [0.25, 0.5], rtol=0.0, atol=0.0)


def over_a_bound_at_a_half() -> _active_set.ScaledProblem:
    """Return the cost x1 + 1e-8 x0 over x1 >= 1/2, with a cost scale of 1."""

    def cost(x: jax.Array) -> jax.Array:
        return x[1] + 1.0e-8 * x[0]

    def margins(x: jax.Array) -> jax.Array:
        return jnp.stack([x[1] - 0.5])

    return _active_set.ScaledProblem(
        objective_and_gradient=jax.value_and_grad(cost),
        objective_hessian=jax.hessian(cost),
        margins=margins,
        margins_jacobian=jax.jacfwd(margins),
        margins_hessian=jax.jacfwd(jax.jacfwd(margins)),
        is_equality=np.array([False]),
        offsets=np.zeros(2),
    )


@pytest.mark.parametrize(
    ("end", "kind", "fall"),
    [
        # 5e-8 below the bound, within the tolerance, and 0.6 along x0: the end itself has a
        # cost that is 5e-8 - 6e-9 lower than the old result, which the violation buys. The
        # feasible point beside it, on the bound, is 6e-9 higher.
        ([0.6, 0.5 - 5.0e-8], "HIGHER", "-6.0e-09"),
        # 1e-12 below the bound and nowhere else: the feasible point beside it is the old
        # result, and the end is as good, not lower.
        ([0.0, 0.5 - 1.0e-12], "FOR_AS_GOOD", "0.0e+00"),
    ],
)
def test_a_call_is_not_credited_with_what_a_violation_of_its_new_end_buys(
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    end: list[float],
    kind: str,
    fall: str,
) -> None:
    # x1 + 1e-8 x0 over x1 >= 1/2 is least at (0, 1/2), the old result, where nothing is
    # lower. Line 2 of the bar of validation-saddles-verified-as-minima compares the lowest
    # exactly feasible points beside the two ends, which the judge finds here itself. The
    # searches for a lower point within 1e-4, which are not what is tested, are made by hand:
    # nothing is found.
    before = refinement([0.0, 0.5], [1.0])
    after = refinement(end, [1.0])

    def old_ground(model: Any, point: Any, *_: Any) -> Any:
        return left_results.Ground(left_results.NOTHING, float(model.cost(point)), 0.0, 0.0), model

    monkeypatch.setattr(left_results, "old_ground", old_ground)
    monkeypatch.setattr(
        left_results,
        "new_ground",
        lambda *_: left_results.Ground(left_results.NOTHING, 0.0, 0.0, 0.0),
    )

    found, detail = left_results.judged_call(over_a_bound_at_a_half(), before, after, 1.0, 1)

    assert found == getattr(left_results, kind)
    assert f"the new end is lower by {fall}, where" in detail
    assert detail.endswith("the problem is quadratic")


def test_a_call_judged_with_its_constraints_moved_has_them_moved_at_its_new_end_too(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The old result (0, 1/2 - 3e-8) violates the bound within the tolerance, and is judged
    # with the bound moved to it, 3e-8 lower. The new end, at the same height and 0.6 along
    # x0, then meets the moved bound and is its own feasible point: 6e-9 higher than the old
    # result. Measured on the bound as it is, the feasible point beside it would be 3e-8
    # higher than that.
    before = refinement([0.0, 0.5 - 3.0e-8], [1.0])
    after = refinement([0.6, 0.5 - 3.0e-8], [1.0])

    def old_ground(model: Any, point: Any, *_: Any) -> Any:
        moved = replace(model, bounds=model.bounds - 3.0e-8)
        return left_results.Ground(left_results.NOTHING, float(moved.cost(point)), 0.0, 0.0), moved

    monkeypatch.setattr(left_results, "old_ground", old_ground)
    monkeypatch.setattr(
        left_results,
        "new_ground",
        lambda *_: left_results.Ground(left_results.NOTHING, 0.0, 0.0, 0.0),
    )

    found, detail = left_results.judged_call(over_a_bound_at_a_half(), before, after, 1.0, 1)

    assert found == left_results.HIGHER
    assert "the new end is lower by -6.0e-09, where" in detail


@pytest.mark.parametrize(
    ("below", "kind"),
    [
        (2.0 * np.spacing(0.5), "MOVED"),
        (20.0 * np.finfo(np.float64).eps, "MOVED"),
        (40.0 * np.finfo(np.float64).eps, "UNMEASURED"),
        (1.0e-8, "UNMEASURED"),
    ],
)
def test_a_call_is_measured_with_the_constraints_moved_to_a_new_end_as_a_result_is(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch, below: float, kind: str
) -> None:
    # x1 over x1 >= 1/2 and x1 <= 1/2 - d + 1e-7 (x0 - 0.6)**2, after a problem that the
    # review of the script made: the old result is at (0, 1/2), and the new end, at
    # (0.6, 1/2 - d), is on the second bound and d below the first, with no point that meets
    # both within 4e-5 of it. With d two spacings of the variable, which is rounding, the
    # first bound is moved to the new end for the comparison, as for a result of a family:
    # on that problem the feasible points beside the two ends are as low as each other. With
    # d = 1e-8, within the tolerance of the refinement, nothing is moved: the end has no
    # feasible point to be measured from, and the call fails for that. Rounding is what the
    # judge takes for it, 4.5 rounding errors here, or what the refinement allows the margin
    # to be off, whichever is more: 64 errors of its terms, d + (1/2 - d) = 1/2, which are 32.
    # With d of 20 errors the bound is moved, and with 40 it is not.
    def cost(x: jax.Array) -> jax.Array:
        return x[1]

    def margins(x: jax.Array) -> jax.Array:
        return jnp.stack([x[1] - 0.5, 0.5 - below + 1.0e-7 * (x[0] - 0.6) ** 2 - x[1]])

    problem = _active_set.ScaledProblem(
        objective_and_gradient=jax.value_and_grad(cost),
        objective_hessian=jax.hessian(cost),
        margins=margins,
        margins_jacobian=jax.jacfwd(margins),
        margins_hessian=jax.jacfwd(jax.jacfwd(margins)),
        is_equality=np.array([False, False]),
        offsets=np.zeros(2),
    )
    before = refinement([0.0, 0.5], [1.0, 0.0])
    after = refinement([0.6, 0.5 - below], [1.0, 0.0])
    nothing = left_results.NOTHING

    def old_ground(model: Any, point: Any, *_: Any) -> Any:
        return left_results.Ground(nothing, float(model.cost(point)), 0.0, 0.0, point), model

    monkeypatch.setattr(left_results, "old_ground", old_ground)
    monkeypatch.setattr(
        left_results, "new_ground", lambda *_: left_results.Ground(nothing, 0.0, 0.0, 0.0)
    )

    found, detail = left_results.judged_call(problem, before, after, 1.0, 1)

    if kind == "MOVED":
        assert found == left_results.FOR_AS_GOOD + left_results.MOVED_TO_END
    else:
        assert found == left_results.UNMEASURED
    assert detail.endswith("the problem is quadratic")


@pytest.mark.parametrize(
    ("message", "kind"), [("MESSAGE_NO_DECREASE", "REFUSED"), ("MESSAGE_LIMIT", "LOST")]
)
def test_a_call_left_for_an_end_where_the_moves_are_refused_is_of_kind_c(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch, message: str, kind: str
) -> None:
    # x1 + 1e-8 x0 over x1 >= 1/2 from the old result (0, 1/2), where nothing is lower, to an
    # end 1e-12 below the bound that is not converged. The feasible point beside that end is
    # the old result, so that the end is as low and no lower. Where the call ended because
    # the moves were refused it is of kind C, and where it ended at its limit of steps a
    # right result is lost.
    before = refinement([0.0, 0.5], [1.0])
    ended = getattr(_active_set, message)
    after = refinement([0.0, 0.5 - 1.0e-12], [1.0], converged=False, message=ended)

    def old_ground(model: Any, point: Any, *_: Any) -> Any:
        return left_results.Ground(left_results.NOTHING, float(model.cost(point)), 0.0, 0.0), model

    monkeypatch.setattr(left_results, "old_ground", old_ground)

    found, detail = left_results.judged_call(over_a_bound_at_a_half(), before, after, 1.0, 1)

    assert found == getattr(left_results, kind)
    assert "the new end is lower by 0.0e+00, where" in detail


def test_a_call_is_measured_with_what_the_refinement_allows_at_its_new_end(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # x1 + 1e-8 x0 over x1 >= 1/2, from the old result (0, 1/2) to the end (0.6, 3/4). At
    # that end the terms of the margin are |x1 - 1/2| + |x1| = 1/4 + 3/4, of which the
    # refinement allows 64 rounding errors. At the old result they are 1/2, which would
    # give 32.
    before = refinement([0.0, 0.5], [1.0])
    after = refinement([0.6, 0.75], [1.0], converged=False)
    given: list[Any] = []

    def measured_on(model: Any, *request: Any) -> Any:
        given.append(request[5])
        return left_results.Ground(left_results.NOTHING, 0.0, 0.0, 0.0), model, model, ""

    monkeypatch.setattr(left_results, "measured_on", measured_on)
    monkeypatch.setattr(left_results, "fall_between", lambda *_: 0.0)

    left_results.judged_call(over_a_bound_at_a_half(), before, after, 1.0, 1)

    (allowed,) = given
    assert_allclose(allowed, [64.0 * np.finfo(np.float64).eps], rtol=1e-12)


# The two minima of the second and of the last example, by u, v and w. With
# BEND = 0.95 * 1e-2 / 4.2e-7 the least of the last has u = 1/2 - BEND**-0.5, v on its upper
# limit and w = 1e-4 BEND**-0.5. The second has u on the other side of 1/2 by as much but for
# 4e-9, v 6.4e-7 short of its limit, and w on its own. Those of the second example are the
# same less 1/2, since its variables run from -1/2 to 1/2.
ACROSS = (0.95 * 1.0e-2 / 4.2e-7) ** -0.5
THE_LEAST = (0.5 - ACROSS, 1.0, 1.0e-4 * ACROSS)
THE_SECOND = (0.5 + ACROSS, 1.0 - 6.4e-7, 0.0)
THE_LEAST_FROM_ZERO = (-ACROSS, 0.5, 1.0e-4 * ACROSS - 0.5)
THE_SECOND_FROM_ZERO = (ACROSS, 0.5 - 6.4e-7, -0.5)
EXAMPLE_RESULTS = [
    (True, -0.125 - 2.5e-10, (0.5,)),
    (True, -1.10528526e-8, (4.42105705e-7,), THE_LEAST_FROM_ZERO),
    (True, -4.5e-8, (0.5,)),
    (True, -5.6e-5, (0.0, 5.6e-5)),
    (True, -4.5e-8, (1.5,)),
    (True, -4.5e-8, (1.5, 0.0)),
    (True, -1.10528526e-8, (4.42105705e-7,)),
]


@pytest.mark.parametrize(
    ("changed", "failed"),
    [
        # What the examples are known to end at: the first at either of its two ends.
        ({}, 0),
        ({0: (True, -0.125 - 2.5e-10, (1.5,))}, 0),
        # The first at the cost of the saddle, or at its least with another multiplier, or not
        # converged there. The fourth not below the feasible point that is known, at -1e-8.
        ({0: (True, 0.0, (1.0,))}, 1),
        ({0: (True, -0.125 - 2.5e-10, (1.0,))}, 1),
        ({0: (False, -0.125 - 2.5e-10, (1.5,))}, 1),
        # The second, which is the example of issue 129: at its other minimum, then at the
        # saddle, at its least without converging, where rounding stopped it before the
        # change for that issue, and with the numbers of its least at the saddle.
        ({1: (True, -1.10528382e-8, (4.42105691e-7,), THE_SECOND_FROM_ZERO)}, 0),
        ({1: (True, 0.0, (4.2e-7,), (0.0, 0.0, 0.0))}, 1),
        ({1: (False, -1.10528526e-8, (4.42105705e-7,), THE_LEAST_FROM_ZERO)}, 1),
        ({1: (False, -1.0e-15, (0.0,), (2.8e-6, 0.0, 0.0))}, 1),
        ({1: (True, -1.10528526e-8, (4.42105705e-7,), (0.0, 0.0, 0.0))}, 1),
        ({3: (True, -0.9e-8, (0.0, 0.0)), 5: (True, -4.5e-8, (1.0, 0.0))}, 2),
        # The last, which is the second with every variable from 0 to 1: at its other
        # minimum, where w is on its limit and v 6.4e-7 short of its own, 1.4e-14 higher and
        # with a multiplier 1.5e-14 lower. Then at the saddle, with the multiplier there, and
        # at its least without converging.
        ({6: (True, -1.10528382e-8, (4.42105691e-7,), THE_SECOND)}, 0),
        ({6: (True, 0.0, (4.2e-7,))}, 1),
        ({6: (False, -1.10528526e-8, (4.42105705e-7,))}, 1),
        ({6: (True, -1.10528526e-8, (4.2e-7,))}, 1),
        # The last with the cost and the multiplier of its least, at the saddle or 1e-4 from
        # the least in one variable: at neither of its two minima (issue 137, part 6).
        ({6: (True, -1.10528526e-8, (4.42105705e-7,), (0.5, 0.5, 0.5))}, 1),
        ({6: (True, -1.10528526e-8, (4.42105705e-7,), (0.5 - ACROSS, 1.0 - 1.0e-4, 0.0))}, 1),
    ],
)
def test_the_examples_are_held_to_what_is_known_of_their_least(
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    changed: dict[int, tuple[Any, ...]],
    failed: int,
) -> None:
    results = [changed.get(index, known) for index, known in enumerate(EXAMPLE_RESULTS)]
    starts: list[dict[str, float]] = []

    def optimize(_: Any, minimized: str, limits: Any, constraints: Any, start: Any) -> Any:
        converged, cost, multipliers, *place = results[len(starts)]
        starts.append(start)
        assert minimized == "cost"
        assert set(start) == set(limits)
        assert len(constraints) == len(multipliers)
        values = dict(zip(limits, place[0] if place else THE_LEAST, strict=False))
        return SimpleNamespace(
            converged=converged, values={**values, "cost": cost}, multipliers=multipliers
        )

    monkeypatch.setattr(
        left_results,
        "bforge",
        SimpleNamespace(
            optimize=optimize,
            assemble=lambda functions: functions,
            at_least=lambda name, bound: (name, bound),
        ),
    )

    if failed:
        with pytest.raises(SystemExit):
            left_results.examples()
    else:
        left_results.examples()

    printed = capsys.readouterr().out
    assert len(starts) == len(left_results.EXAMPLES) == 7
    assert all(value == 0.0 for start in starts[:6] for value in start.values())
    assert starts[6] == {"u": 0.5, "v": 0.5, "w": 0.5}
    assert left_results.EXAMPLES[6].limits == dict.fromkeys(("u", "v", "w"), (0.0, 1.0))
    assert printed.count("FAILS") == failed
    assert printed.endswith(f"{failed} of 7 examples fail the bar\n")
    # The second and the last example say which of their two minima the result is at, and
    # no other does.
    lines = printed.splitlines()
    place_of_second = results[1][3]
    for line, at_the_least, at_the_second in (
        (lines[1], place_of_second == THE_LEAST_FROM_ZERO, place_of_second == THE_SECOND_FROM_ZERO),
        (lines[-2], len(results[6]) < 4, results[6][3:] == (THE_SECOND,)),
    ):
        assert line.endswith(", at the second minimum, 1.4e-14 higher") == at_the_second
        assert line.endswith(", at the least") == at_the_least
    at_a_minimum = (place_of_second in (THE_LEAST_FROM_ZERO, THE_SECOND_FROM_ZERO)) + (
        len(results[6]) < 4 or results[6][3] == THE_SECOND
    )
    assert printed.count(", at ") == at_a_minimum


def test_the_second_example_has_the_minima_of_the_last_less_a_half(
    left_results: ModuleType,
) -> None:
    # The last example is the second with 1/2 added to every variable: the two have the same
    # least cost and multiplier, and their minima differ by that 1/2 in every variable.
    second, last = left_results.EXAMPLES[1], left_results.EXAMPLES[6]

    assert second.cost == last.cost
    assert second.multipliers == last.multipliers
    assert second.below == last.below
    assert [name for name, _ in second.places] == [name for name, _ in last.places]
    for (_, from_zero), (_, from_a_half) in zip(second.places, last.places, strict=True):
        assert_allclose(from_zero, np.array(from_a_half) - 0.5, rtol=0.0, atol=1e-15)


def test_the_second_minimum_of_the_last_example_is_one(left_results: ModuleType) -> None:
    # The last example with w on its lower limit and the bound holding, v - 1/2 = BEND (u -
    # 1/2)**2 / 2, is a function of v alone. At the point that the script gives, the slope of
    # that function, taken here from the functions of the example themselves, is zero to the
    # rounding of v, 1.1e-16 at a curvature of 1, the bound holds, and what the example says of
    # that minimum is so: v is 6.4e-7 short of its limit, the cost is 1.4e-14 above the least,
    # and the place is the one that is named.
    example = left_results.EXAMPLES[6]
    across, height = left_results.second_minimum()

    def along_the_bound(height: jax.Array) -> jax.Array:
        across = jnp.sqrt(2.0 * (height - 0.5) / left_results.BEND)
        return jnp.asarray(example.functions["cost"](0.5 + across, height, 0.0))

    cost = float(along_the_bound(jnp.asarray(0.5 + height)))
    slope = float(jax.grad(along_the_bound)(jnp.asarray(0.5 + height)))
    curve = float(jax.grad(jax.grad(along_the_bound))(jnp.asarray(0.5 + height)))
    name, place = example.places[1]

    assert_allclose(slope, 0.0, rtol=0.0, atol=2.3e-16)
    assert_allclose(curve, 1.0, rtol=1e-5)
    # u - 1/2 is known to a rounding error of u, 1.7e-14 of itself, and the bent term of the
    # margin, which is 1/2, to twice as much of itself.
    margin = example.functions["margin"](0.5 + across, 0.5 + height)
    assert_allclose(margin, 0.0, rtol=0.0, atol=2e-14)
    assert_allclose(1.0 - (0.5 + height), 6.4e-7, rtol=2e-2)
    assert_allclose(cost - example.cost, 1.4e-14, rtol=5e-2)
    assert name == "the second minimum, 1.4e-14 higher"
    assert_allclose(place, THE_SECOND, rtol=0.0, atol=1e-8)
    assert_allclose(example.places[0][1], THE_LEAST, rtol=1e-12)
    assert left_results.place_of(example, dict(zip("uvw", THE_SECOND, strict=True))) == name
    assert left_results.place_of(left_results.EXAMPLES[0], {}) == ""


def test_the_judge_is_asked_as_often_as_the_efforts_say(
    turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A lower point within the first radius, which the judge is asked about again with four
    # and with sixteen times the starts and the points: 40 and 3000, 160 and 12000, 640 and
    # 48000. With one effort given it is asked once.
    problem = bound_on_one_variable(turned_results)
    point = np.array([0.5, 0.25])
    proof = turned_results.proof_of(problem, np.array([1.0]), point)
    asked: list[tuple[int, int]] = []

    def judge(*request: Any, **_: Any) -> Any:
        asked.append((request[3], request[4]))
        return verdict_of(turned_results, [1.0e-12, 0.0, 0.0, 0.0, 0.0, 0.0])

    monkeypatch.setattr(turned_results, "judge", judge)

    thrice = turned_results.searched(problem, point, proof, 0)
    once = turned_results.searched(problem, point, proof, 0, (1,))

    assert asked == [(40, 3000), (160, 12000), (640, 48000), (40, 3000)]
    assert turned_results.first_fall(thrice) == turned_results.first_fall(once) == 0


def test_a_call_of_the_batteries_that_leaves_is_judged_as_it_is_made(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three calls of `refine`, each made with the module of the revision and with the one that
    # is checked out, here two stand-ins. The first gives the same result both times. The
    # second was converged and ends elsewhere: it left, and is judged, with its number as the
    # seed. The third was not converged and ends elsewhere, which nothing here judges: the
    # table counts it among the pairs that changed. The battery is handed the first result.
    runner = load_script("optimizer_before_after")
    verified = _active_set.MESSAGE_VERIFIED
    before = [
        refinement([0.5], message=verified),
        refinement([0.5], message=verified),
        refinement([0.5], converged=False),
    ]
    after = [
        refinement([0.5], message=verified),
        refinement([0.25], converged=False),
        refinement([0.25], converged=False),
    ]
    judged: list[tuple[Any, ...]] = []
    written = io.StringIO()

    def judged_call(*request: Any) -> tuple[str, str]:
        judged.append(request)
        return "a kind", "what was found"

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(
        sys.modules,
        "optimizer_differential",
        SimpleNamespace(load=lambda _: SimpleNamespace(refine=lambda *_: before[len(handed)])),
    )
    monkeypatch.setitem(
        sys.modules,
        "optimizer_left_results",
        SimpleNamespace(is_the_same=left_results.is_the_same, judged_call=judged_call),
    )
    monkeypatch.setattr(runner._active_set, "refine", lambda *_: after[len(handed)])
    monkeypatch.setattr(runner.optimization, "refine", runner.optimization.refine)
    handed: list[Any] = []

    runner._refinement(written, "a revision")
    for _ in range(3):
        handed.append(runner._active_set.refine("the problem", np.array([0.5]), 2.0, 10))

    records = [json.loads(line) for line in written.getvalue().splitlines()]
    assert runner.optimization.refine is runner._active_set.refine
    assert all(result is given for result, given in zip(handed, before, strict=True))
    assert [record["call"] for record in records] == [0, 1, 2]
    assert ["left" in record for record in records] == [False, True, False]
    assert records[1]["left"] == {"kind": "a kind", "detail": "what was found"}
    assert judged == [("the problem", before[1], after[1], 2.0, 1)]


def test_the_table_lists_the_calls_that_left_and_fails_where_one_fails_the_bar(
    runner: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    # Three pairs. The first has the message of a verified result as a revision before issue
    # 101 gave it and as it is given now, and is the same in every number. The others left
    # their point and carry how they were judged: one meets the bar, and one fails it.
    earlier = {
        **RECORD["before"],
        "message": "the second-order conditions for a local minimum hold",
    }
    today = {**RECORD["after"], "message": _active_set.MESSAGE_VERIFIED}
    elsewhere = {**RECORD["after"], "values": [0.25]}
    same = {**RECORD, "before": earlier, "after": today}
    met = {**RECORD, "call": 1, "after": elsewhere, "left": {"kind": "left", "detail": "why"}}
    failing = {**met, "call": 2, "left": {"kind": "FAILS: left", "detail": "why not"}}
    write_calls(runner, COMPARISON, "finishing", [same, met])

    runner.table(COMPARISON, ["finishing"])
    printed = capsys.readouterr().out
    row = next(line for line in printed.splitlines() if line.startswith("| finishing"))
    write_calls(runner, COMPARISON, "finishing", [same, met, failing])
    with pytest.raises(SystemExit, match="1 calls that left their point fail the bar"):
        runner.table(COMPARISON, ["finishing"])

    assert [cell.strip() for cell in row.strip("|").split("|")][-1] == "1"
    assert printed.endswith(
        "finishing call 1: left: why\n0 calls that left are of kind C of line 3\n"
    )
    assert capsys.readouterr().out.endswith(
        "finishing call 1: left: why\nfinishing call 2: FAILS: left: why not\n"
        "0 calls that left are of kind C of line 3\n"
    )


def test_the_table_counts_the_calls_of_kind_c_and_the_script_adds_them_up(
    runner: ModuleType,
    left_results: ModuleType,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # Issue 137, part 6. Two calls of the batteries left their point for an end that is not
    # higher, where the moves are refused: kind C of line 3, one of them with the constraints
    # moved. The table says that it has two. With the outputs of two families, which have one
    # and none, the bar has three, which it allows, and with one more it has four and fails.
    # An output that does not give its number fails by its name.
    kinds = [left_results.REFUSED, left_results.REFUSED + left_results.MOVED_TO_IT, "left"]
    calls = [
        {**RECORD, "call": index, "left": {"kind": kind, "detail": "why"}}
        for index, kind in enumerate(kinds)
    ]
    write_calls(runner, COMPARISON, "finishing", calls)

    runner.table(COMPARISON, ["finishing"])
    table = tmp_path / "table.log"
    table.write_text(capsys.readouterr().out)
    outputs = [table]
    for name, number in (("box", 1), ("saddle", 0), ("tangled", 1)):
        outputs.append(tmp_path / f"{name}.log")
        outputs[-1].write_text(
            f"a line\n{number} results are of kind C of line 3, of which the whole bar allows 3\n"
        )
    silent = tmp_path / "silent.log"
    silent.write_text("0 results left or are saddles; 0 results fail the bar\n")

    left_results.refused_in([str(path) for path in outputs[:3]])
    allowed = capsys.readouterr().out
    with pytest.raises(SystemExit):
        left_results.refused_in([str(path) for path in outputs])
    too_many = capsys.readouterr().out
    with pytest.raises(SystemExit, match=r"silent\.log: 0 lines give a number"):
        left_results.refused_in([str(silent)])

    assert table.read_text().endswith("2 calls that left are of kind C of line 3\n")
    assert allowed == (
        "3 results are of kind C of line 3 in 3 outputs, of which the whole bar allows 3\n"
    )
    assert too_many == (
        "4 results are of kind C of line 3 in 4 outputs, of which the whole bar allows 3\n"
    )


def kept_below(folder: Path) -> Any:
    """Return where a test keeps the records of a revision and a family, as `folder_of` does."""
    return lambda revision, family: folder / "output" / "optimizer_kept" / revision / family


class InThisProcess:
    """A pool that maps in the process of the test."""

    def __init__(self, process_count: int) -> None:
        self.process_count = process_count

    def __enter__(self) -> "InThisProcess":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def imap(self, function: Any, jobs: Any) -> Any:
        """Return what a function gives for each job, in their order."""
        return map(function, jobs)


@pytest.mark.parametrize(
    ("family", "has_failure"), [("box", False), ("box", True), ("bent", False), ("bent", True)]
)
def test_the_script_of_the_results_that_leave_counts_and_lists_them(
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    family: str,
    has_failure: bool,
) -> None:
    # Three seeds of one start each, of which the staying results of the first two are
    # judged. The first stays, with a lower point 2e-10 below it. The second left a result
    # that had a lower point, for an end that is converged with one 3e-10 below it, which is
    # listed for that. Its new end is 2e-14 above the old one, which counted as none where a
    # fall counts from 5e-13. The third left for a point that is as good, which is listed
    # apart, or fails the bar. In `bent`, which is run for the record, a result that the
    # lines would fail is listed and counted as such, and the run does not fail.
    lower = left_results.Ground(left_results.LOWER, 0.0, 3.0e-10, 8.0e-15)
    stayed = left_results.Ground(left_results.LOWER, 0.0, 2.0e-10, 4.0e-15)
    clean = left_results.Ground(left_results.NOTHING, 0.0, 0.0, 8.0e-16)
    last = left_results.LOST if has_failure else left_results.FOR_AS_GOOD
    found = {
        0: left_results.Finding(left_results.UNCHANGED, "box 0/0", "", None, stayed),
        1: left_results.Finding(
            left_results.HAD_LOWER, "box 1/0", "why", lower, None, 5.0e-13, 2.0e-14
        ),
        2: left_results.Finding(last, "box 2/0", "why not", clean, None, 7.0e-13),
    }
    asked: list[tuple[str, str, int, bool]] = []

    def sorted_seed(job: tuple[str, str, int, bool, list[Any]]) -> Any:
        asked.append(job[:4])
        assert job[4] == []
        seconds = dict(zip(left_results.TIMED, (1.0, 2.0, 0.25 * job[2], 0.0), strict=True))
        return [found[job[2]]], [{"posed": "a mark", "before": {"raised": "an error"}}], seconds

    monkeypatch.setattr(left_results, "Pool", InThisProcess)
    monkeypatch.setattr(left_results, "load", lambda _: None)
    monkeypatch.setattr(left_results, "sorted_seed", sorted_seed)
    monkeypatch.setattr(left_results, "folder_of", kept_below(tmp_path))
    monkeypatch.setattr(left_results, "STAYING_SEEDS", 2)
    monkeypatch.setattr(sys, "argv", ["script", "a_revision", family, "0", "3"])

    if has_failure and family == "box":
        with pytest.raises(SystemExit):
            left_results.main()
    else:
        left_results.main()

    printed = capsys.readouterr().out
    assert asked == [("a_revision", family, seed, seed < 2) for seed in range(3)]
    assert printed.startswith(
        f"box 1/0: {left_results.HAD_LOWER}: why Beside the new end: {left_results.LOWER}, "
        f"by 3.0e-10.\nbox 2/0: {last}: why not Beside the new end: {left_results.NOTHING}, "
        f"by 0.0e+00.\n{family}, seeds 0 to 2, against a_revision:\n"
        f"read from output/optimizer_kept/a_revision/{family}: the result of the revision for "
        "0 of 3 starts, 0 of 0 judgements of a result that stays and 0 of 0 of a result that "
        "changed\n"
        "seconds of the processor, over the processes of the run: 3 refining with the module of "
        "the revision, 6 refining with the module that is checked out, 1 sorting and judging "
        "the results that stay, 0 sorting and judging the others\n"
    )
    kept = json.loads((kept_below(tmp_path)("a_revision", family) / "00000000.json").read_text())
    assert kept == {
        str(seed): [{"posed": "a mark", "before": {"raised": "an error"}}] for seed in range(3)
    }
    assert (
        "new ends that are converged: 1 of 2 have a lower point within 1e-4, by 3.0e-10" in printed
    )
    assert (
        "results that stay converged, on the first 2 seeds: 1 of 1 have a lower point within "
        "1e-4, by 2.0e-10 at the most"
    ) in printed
    assert (
        "between the two ends of a result that left, 7.0e-13 counted as none, and the most that "
        "a new end is above the old one is 2.0e-14\n"
    ) in printed
    ending = f"{int(has_failure)} results fail the bar\n"
    if family == "bent":
        ending = (
            f"{int(has_failure)} results are not as lines 1 to 3 ask, which no line asks of "
            "this family\n"
        )
    assert printed.endswith(f"2 results left or are saddles; {ending}")


@pytest.mark.parametrize(
    ("number", "family", "failing"), [(3, "box", 0), (4, "box", 1), (5, "box", 2), (4, "bent", 0)]
)
def test_the_script_allows_three_results_of_kind_c_and_fails_for_a_fourth(
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    number: int,
    family: str,
    failing: int,
) -> None:
    # Kind C of line 3: a right result left for an end that is not higher, where the moves
    # are refused. The bar allows three of them in all, each listed. A run with three passes
    # and says how many it has, and one with more fails by those that are too many. A result
    # of that kind with the constraints moved counts as one. Of `bent` no line is asked.
    kinds = [left_results.REFUSED] * (number - 1)
    kinds.append(left_results.REFUSED + left_results.MOVED_TO_IT)
    found = [left_results.Finding(kind, f"box {seed}/0", "why") for seed, kind in enumerate(kinds)]

    monkeypatch.setattr(left_results, "Pool", InThisProcess)
    monkeypatch.setattr(left_results, "load", lambda _: None)
    monkeypatch.setattr(left_results, "sorted_seed", lambda job: ([found[job[2]]], [], {}))
    monkeypatch.setattr(left_results, "folder_of", kept_below(tmp_path))
    monkeypatch.setattr(sys, "argv", ["script", "a_revision", family, "0", str(number)])

    if failing:
        with pytest.raises(SystemExit):
            left_results.main()
    else:
        left_results.main()

    printed = capsys.readouterr().out
    assert left_results.REFUSED_LIMIT == 3
    assert printed.count(f": {left_results.REFUSED}") == number
    assert f"{number} results are of kind C of line 3, of which the whole bar allows 3\n" in printed
    ending = f"{failing} results fail the bar\n"
    if family == "bent":
        ending = "0 results are not as lines 1 to 3 ask, which no line asks of this family\n"
    assert printed.endswith(f"{number} results left or are saddles; {ending}")


def test_the_script_of_the_results_that_leave_knows_its_families_and_its_examples(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    monkeypatch.setattr(left_results, "examples", lambda: ran.append("examples"))
    monkeypatch.setattr(sys, "argv", ["script", "examples"])

    left_results.main()
    monkeypatch.setattr(sys, "argv", ["script", "a_revision", "round", "0", "3"])
    with pytest.raises(
        SystemExit, match=r"no family 'round': one of weak, .*, plain, box, saddle, two, bent"
    ):
        left_results.main()

    assert ran == ["examples"]


def test_a_point_that_the_judge_found_beside_one_end_counts_beside_the_other(
    left_results: ModuleType, turned_results: ModuleType
) -> None:
    # x0 + x1 over x1 >= 1/4. One end is measured from (1/2, 1/4), where the cost is 0.75,
    # and nothing lower was found beside it: a fall counts there from 1e-9. Beside the other
    # end the judge found four points. One is 5e-5 lower along x0, within 1e-4 of the first
    # end and on the bound: the first end has a lower point within 1e-4 too, by 5e-5. One
    # 2e-4 away is beyond its reach, and one below the bound is not feasible. One that is
    # 5e-10 lower and as near is within 1e-7: it is the point that this end is measured from,
    # and no lower point beside it (issue 137, part 2).
    problem = bound_on_one_variable(turned_results)
    base = np.array([0.5, 0.25])
    ground = left_results.Ground(left_results.NOTHING, 0.75, 0.0, 1.0e-9, base)

    def beside(*places: list[float]) -> Any:
        found = tuple(base + np.array(place) for place in places)
        return left_results.Ground(left_results.LOWER, 0.7, 0.01, 1.0e-9, base, found)

    lower = left_results.with_the_points_of(ground, problem, beside([-5.0e-5, 0.0]))
    too_far = left_results.with_the_points_of(ground, problem, beside([-2.0e-4, 0.0]))
    outside = left_results.with_the_points_of(ground, problem, beside([0.0, -5.0e-5]))
    as_low = left_results.with_the_points_of(ground, problem, beside([-5.0e-10, 0.0]))
    several = left_results.with_the_points_of(
        ground, problem, beside([-2.0e-4, 0.0], [-3.0e-5, 0.0], [-5.0e-5, 0.0], [0.0, -5.0e-5])
    )

    assert left_results.JUDGED_REACH == 1.0e-4
    assert lower.kind == left_results.LOWER
    assert_allclose(lower.fall, 5.0e-5, rtol=1e-9)
    assert lower._replace(kind=ground.kind, fall=0.0) == ground
    assert too_far is ground
    assert outside is ground
    assert (as_low.kind, as_low.fall) == (left_results.NOTHING, 0.0)
    assert_allclose(as_low.cost, 0.75 - 5.0e-10, rtol=1e-15)
    assert_allclose(as_low.measured_from, [0.5 - 5.0e-10, 0.25], rtol=0.0, atol=0.0)
    assert several.kind == left_results.LOWER
    assert_allclose(several.fall, 5.0e-5, rtol=1e-9)
    # An end that already has a lower point keeps its own fall where that is the larger,
    # and takes the other where that is. One that the judge found no feasible point beside
    # has nothing to measure from, and one whose other end was not judged stays as it is.
    with_a_fall = ground._replace(kind=left_results.LOWER, fall=1.0e-3)
    with_a_small_fall = ground._replace(kind=left_results.LOWER, fall=1.0e-6)
    no_point = left_results.Ground(left_results.NO_POINT, float("nan"), 0.0, 0.0)
    points = beside([-5.0e-5, 0.0])
    assert left_results.with_the_points_of(with_a_fall, problem, points) is with_a_fall
    larger = left_results.with_the_points_of(with_a_small_fall, problem, points)
    assert_allclose(larger.fall, 5.0e-5, rtol=1e-9)
    assert left_results.with_the_points_of(no_point, problem, points) is no_point
    assert left_results.with_the_points_of(ground, problem, None) is ground


def test_two_ends_of_one_neighbourhood_are_measured_from_one_point(
    left_results: ModuleType, turned_results: ModuleType
) -> None:
    # Issue 137, part 2. x0 + x1 over x1 >= 1/4, where a fall counts from 1e-12. The judge
    # measured one end from (1/2, 1/4) and found a point 2e-9 lower beside it, and it measured
    # the other end from the point that is 3e-9 lower, 3e-9 away along x0. For the first end
    # that is the point within 1e-7 which its search was for: it is measured from there, its
    # own fall of 2e-9 is from a point that is now 1e-9 higher, and it has no lower point.
    # With a fall of 5e-9 of its own it keeps what is left of that, 2e-9. A point 1e-13 lower
    # than the one measured from, 5e-5 away, counts as none where the rounding of the cost
    # explains 1e-15: it is kept as a fall that the margins alone hide.
    problem = bound_on_one_variable(turned_results)
    base = np.array([0.5, 0.25])
    lower = base - np.array([3.0e-9, 0.0])
    other = left_results.Ground(left_results.NOTHING, 0.75 - 3.0e-9, 0.0, 1.0e-12, lower)
    small = left_results.Ground(left_results.LOWER, 0.75, 2.0e-9, 1.0e-12, base)
    large = small._replace(fall=5.0e-9)
    far = base - np.array([5.0e-5 + 1.0e-13, -5.0e-5])
    hiding = left_results.Ground(
        left_results.NOTHING, 0.75, 0.0, 1.0e-12, base, counted_by_cost=1.0e-15
    )
    found_far = other._replace(measured_from=None, found=(far,))

    polished = left_results.with_the_points_of(small, problem, other)
    still_lower = left_results.with_the_points_of(large, problem, other)
    hidden = left_results.with_the_points_of(hiding, problem, found_far)
    unknown = left_results.with_the_points_of(
        hiding._replace(counted_by_cost=0.0), problem, found_far
    )

    assert (polished.kind, polished.fall) == (left_results.NOTHING, 0.0)
    assert polished.measured_from is lower
    assert_allclose(polished.cost, 0.75 - 3.0e-9, rtol=1e-15)
    assert still_lower.kind == left_results.LOWER
    assert still_lower.measured_from is lower
    assert_allclose(still_lower.fall, 2.0e-9, rtol=1e-6)
    assert hidden.kind == left_results.NOTHING
    assert_allclose(hidden.hidden, 1.0e-13, rtol=1e-2)
    assert unknown.hidden == 0.0
    # A point that the other end is measured from 2e-7 away, and 2e-7 lower, is beyond the
    # 1e-7: it is a lower point beside this end, which is still measured from where it was.
    beyond = other._replace(cost=0.75 - 2.0e-7, measured_from=base - np.array([2.0e-7, 0.0]))
    nothing = left_results.Ground(left_results.NOTHING, 0.75, 0.0, 1.0e-12, base)
    beside = left_results.with_the_points_of(nothing, problem, beyond)
    assert beside.kind == left_results.LOWER
    assert beside.measured_from is base
    assert_allclose(beside.fall, 2.0e-7, rtol=1e-6)


@pytest.mark.parametrize(
    ("offset", "is_converged", "kind"),
    [
        # The lower point that the judge found beside the new end is 5e-5 from the old
        # result: that had a lower point too, and is no right result that is lost.
        (-5.0e-5, True, "HAD_LOWER"),
        # 2e-4 away it says nothing of the old result, which is then lost for a new end with
        # a lower point beside it.
        (-2.0e-4, True, "LOST"),
        # A new end that is not converged is not judged, and there is nothing to count.
        (-5.0e-5, False, "LOST"),
    ],
)
def test_what_the_judge_finds_beside_either_end_of_a_result_counts_beside_the_other(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    offset: float,
    is_converged: bool,
    kind: str,
) -> None:
    # x0 + x1 over x1 >= 1/4. The old result is at (1/2, 1/4), with nothing lower found beside
    # it, and the new end 5e-9 away is as low by the feasible points beside the two. Beside
    # the new end the judge found one lower point, along x0.
    problem = bound_on_one_variable(turned_results)
    old_point = np.array([0.5, 0.25])
    before = refinement(old_point, [1.0])
    after = refinement(old_point + np.array([0.0, 5.0e-9]), [1.0], converged=is_converged)
    lower = old_point + np.array([offset, 0.0])
    old = left_results.Ground(left_results.NOTHING, 0.75, 0.0, 1.0e-9, old_point)
    new = left_results.Ground(left_results.LOWER, 0.75, 1.0e-5, 1.0e-9, old_point, (lower,))
    monkeypatch.setattr(left_results, "old_ground", lambda target, *_: (old, target))
    monkeypatch.setattr(left_results, "fall_between", lambda *_: 0.0)
    monkeypatch.setattr(left_results, "counted_between", lambda *_: 1.0e-9)
    monkeypatch.setattr(left_results, "new_ground", lambda *_: new)

    found, detail, beside_new, _, _ = left_results.judged_leaving(problem, before, after, 1.0, 0)

    assert found == getattr(left_results, kind)
    assert ("the old result has a lower point within 1e-4" in detail) == (kind == "HAD_LOWER")
    assert (beside_new is None) == (not is_converged)


def test_the_points_beside_an_old_result_count_beside_its_new_end(
    left_results: ModuleType, turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The other way round: beside the old result the judge found a point 5e-5 lower, and
    # beside the new end, 5e-9 further inside the bound, nothing. The point that the old
    # result is measured from is within 1e-7 of the new end and 5e-9 lower, so that the new
    # end is measured from it too, and has the lower point within 1e-4 as well: that is 5e-9
    # inside the bound, and 5e-5 - 5e-9 below the point that both ends are measured from.
    problem = bound_on_one_variable(turned_results)
    old_point = np.array([0.5, 0.25])
    before = refinement(old_point, [1.0])
    after = refinement(old_point + np.array([0.0, 5.0e-9]), [1.0])
    lower = old_point + np.array([-5.0e-5, 5.0e-9])
    old = left_results.Ground(left_results.LOWER, 0.75, 5.0e-5, 1.0e-9, old_point, (lower,))
    new_point = np.asarray(after.point)
    new = left_results.Ground(left_results.NOTHING, 0.75 + 5.0e-9, 0.0, 1.0e-9, new_point)
    monkeypatch.setattr(left_results, "old_ground", lambda target, *_: (old, target))
    monkeypatch.setattr(left_results, "fall_between", lambda *_: 0.0)
    monkeypatch.setattr(left_results, "counted_between", lambda *_: 1.0e-9)
    monkeypatch.setattr(left_results, "new_ground", lambda *_: new)

    found, _, beside_new, _, _ = left_results.judged_leaving(problem, before, after, 1.0, 0)

    assert found == left_results.HAD_LOWER
    assert beside_new.kind == left_results.LOWER
    assert beside_new.measured_from is old_point
    assert_allclose(beside_new.fall, 5.0e-5 - 5.0e-9, rtol=1e-9)


def test_a_version_of_the_second_example_is_drawn_with_its_way_down_along_the_bound(
    left_results: ModuleType,
) -> None:
    # On the bound v = sum(k_i u_i**2) / 2, with w = -v - h.u, the cost m v + (v + w)**2 / 2 -
    # sum(c_i u_i**2) / 2 + (h.u) (v + w) is sum((m k_i - c_i) u_i**2) / 2 - (h.u)**2 / 2. The
    # arrays of a drawn problem give that at a point on the bound, and a margin of zero there.
    # The least of the m k_i - c_i comes with the problem, and the start is a saddle where
    # it is below zero by more than its rounding.
    problems = __import__("optimizer_problems")
    saddles = 0
    for seed in range(40):
        problem, least, rounding = problems.bent_way_problem(np.random.default_rng(seed))
        count = problem.variable_count - 2
        lacking = -np.diag(problem.curvature)[:count]
        couplings = problem.curvature[:count, count]
        multiplier = problem.slope[count]
        held = -np.diagonal(problem.bends[0])[:count]
        along = np.random.default_rng(seed + 1000).uniform(-1.0e-3, 1.0e-3, count)
        raised = held @ along**2 / 2
        point = 0.5 + np.concatenate([along, [raised, -raised - couplings @ along]])

        on_the_bound = (multiplier * held - lacking) @ along**2 / 2 - (couplings @ along) ** 2 / 2
        assert 1 <= count <= 3
        assert_allclose(problem.cost(point), on_the_bound, rtol=1e-6)
        assert_allclose(problem.margins(point), [0.0], rtol=0.0, atol=1e-12)
        assert_allclose(problem.margins(np.full(count + 2, 0.5)), [0.0], rtol=0.0, atol=0.0)
        assert_allclose(least, np.min(multiplier * held - lacking), rtol=1e-12)
        assert np.all((multiplier * held >= 0.6 * lacking) & (multiplier * held <= 1.2 * lacking))
        assert 0.0 < rounding < 1.0e-14
        saddles += least < -rounding
    # A share of m k_i / c_i below 1 makes a saddle: most starts are one, and not all.
    assert 20 < saddles < 40
    assert left_results.BENT_WAY_FAMILY == problems.BENT_WAY_FAMILY == "bent"


def test_a_problem_of_the_family_that_is_counted_is_given_to_the_refinement_with_no_offset(
    left_results: ModuleType,
) -> None:
    # A problem of `bent` has its one start at the centre and is counted only. The refinement
    # is told that its variables run from 0 to 1 with no offset, where the problem itself
    # counts them from the centre, as a problem of the four families is given.
    case = left_results.posed_for_leaving("bent", 3)
    centred = left_results.posed_for_leaving("box", 3)

    ((start, scale),) = case.starts
    count = case.problem.variable_count
    assert case.is_only_counted
    assert not centred.is_only_counted
    assert_allclose(start, np.full(count, 0.5), rtol=0.0, atol=0.0)
    assert scale == 1.0
    assert_allclose(case.scaled().offsets, np.zeros(count), rtol=0.0, atol=0.0)
    assert_allclose(case.problem.scaled().offsets, np.full(count, -0.5), rtol=0.0, atol=0.0)
    assert_allclose(centred.scaled().offsets, centred.problem.scaled().offsets, rtol=0.0, atol=0.0)
    value, _ = case.scaled().objective_and_gradient(start)
    assert value == case.problem.cost(start) == 0.0


@pytest.mark.parametrize(
    ("is_only_counted", "kind"), [(False, "SADDLE_KEPT"), (True, "SADDLE_COUNTED")]
)
def test_a_saddle_that_is_verified_at_the_start_fails_unless_its_family_is_only_counted(
    left_results: ModuleType, is_only_counted: bool, kind: str
) -> None:
    # A start at 1/2 that is a saddle by the numbers drawn, and a result that is converged
    # there. In the four families that fails the bar. In the family that is run for the
    # record it is counted, and is no failure.
    problem = SimpleNamespace(scaled=lambda: None)
    start = (np.array([0.5]), 1.0)
    case = left_results.Posed(problem, [start], True, is_only_counted)
    kept = refinement([0.5], message=_active_set.MESSAGE_VERIFIED)

    finding = left_results.finding_of(case, "a start", start, kept, kept, 0, False)

    assert finding.kind == getattr(left_results, kind)
    assert finding.kind.startswith(left_results.FAILS) == (not is_only_counted)


@pytest.fixture
def oracle(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the judge without slack, with its neighbours on the path."""
    monkeypatch.syspath_prepend(str(REPOSITORY / "validation"))
    return load_script("optimizer_oracle")


def over_a_bound(oracle: ModuleType, bound: float, centre: float | None = None) -> Any:
    """Return x0 + x1 to minimize in two variables, with x1 - centre at least a bound."""
    return oracle.QuadraticProblem(
        curvature=np.zeros((2, 2)),
        slope=np.ones(2),
        rates=np.array([[0.0, 1.0]]),
        bounds=np.array([bound]),
        bends=np.zeros((1, 2, 2)),
        is_equality=np.array([False]),
        centre=None if centre is None else np.full(2, centre),
    )


def test_a_point_is_drawn_back_to_the_first_float_that_meets_the_constraints(
    oracle: ModuleType,
) -> None:
    # x1 >= 1/2. A search wanted (0, 1/2 - 1e-12), which violates the bound, and (0, 1/2 +
    # 9e-16) is exactly feasible, four rounding errors inside the bound, as a point is that
    # the judge has brought onto a constraint. On the line between the two, the first float
    # that meets the bound is 1/2 itself.
    problem = over_a_bound(oracle, 0.5)
    exact = np.array([0.0, 0.5 + 4.0 * np.finfo(np.float64).eps])

    drawn = oracle.drawn_back(problem, np.array([0.0, 0.5 - 1.0e-12]), exact)

    assert_allclose(drawn, [0.0, 0.5], rtol=0.0, atol=0.0)
    assert oracle.is_exactly_feasible(problem, drawn)


def test_a_point_that_meets_the_constraints_is_not_drawn_back(oracle: ModuleType) -> None:
    # A wanted point that is exactly feasible is the point itself. One with no feasible
    # float between it and the feasible point gives that point: (0, 0.4) violates x1 >= 1/2,
    # and so does every float of the line to (0, 1/2) but 1/2.
    problem = over_a_bound(oracle, 0.5)
    inside, on_the_bound = np.array([0.25, 0.75]), np.array([0.0, 0.5])

    drawn = oracle.drawn_back(problem, np.array([0.0, 0.4]), on_the_bound)

    assert oracle.drawn_back(problem, inside, on_the_bound) is inside
    assert_allclose(drawn, on_the_bound, rtol=0.0, atol=0.0)


def test_the_floats_beside_a_point_are_tried_where_a_step_onto_a_constraint_changes_nothing(
    oracle: ModuleType,
) -> None:
    # Issue 137, part 4. With the variables counted from 1/2, x1 - 1/2 >= 1e-20 is violated at
    # (1/2, 1/2) by 1e-20, and the step onto it, of 1e-20, is far below the spacing of a
    # variable at 1/2, 1.1e-16: it changes nothing. The float above 1/2 meets the bound, and
    # of the points beside the point the lowest that does, for a cost that rises with both
    # variables, has x0 two spacings of 1/2 below it and x1 one above. Below 1/2 the floats
    # are twice as dense, so that x0 is four floats below. The floats are tried where the
    # judge asks for them, which it does for the point that it judges, and not for a candidate
    # of a search.
    problem = over_a_bound(oracle, 1.0e-20, 0.5)
    point = np.full(2, 0.5)
    lowest, highest = point - 1.0e-6, point + 1.0e-6
    spacing = np.spacing(0.5)

    found = oracle.onto_constraints(problem, point, lowest, highest, is_trying_neighbours=True)

    assert not oracle.is_exactly_feasible(problem, point)
    assert oracle.onto_constraints(problem, point, lowest, highest) is None
    assert found is not None
    assert_allclose(found, [0.5 - 2.0 * spacing, 0.5 + spacing], rtol=0.0, atol=0.0)
    assert oracle.is_exactly_feasible(problem, found)
    # With a cost that falls as x0 rises, the lowest has x0 two spacings above 1/2: it is
    # not the first of the feasible points in the order in which they are tried.
    falling = replace(problem, slope=np.array([-1.0, 1.0]))
    lowest_of_all = oracle.neighbouring_feasible(falling, point, lowest, highest)
    assert_allclose(lowest_of_all, [0.5 + 2.0 * spacing, 0.5 + spacing], rtol=0.0, atol=0.0)


def test_the_judge_tries_the_floats_beside_the_point_that_it_judges(oracle: ModuleType) -> None:
    # Issue 137, part 4, at the judge itself. The point of the test above, (1/2, 1/2), which no
    # step brings onto x1 - 1/2 >= 1e-20, has an exactly feasible float beside it, and the
    # judge measures from there: two spacings of 1/2 from the point. Without the floats it
    # would have no feasible point, and no verdict.
    problem = over_a_bound(oracle, 1.0e-20, 0.5)
    point = np.full(2, 0.5)

    verdict = oracle.judge(problem, point, np.random.default_rng(0), 2, 5, radii=())

    assert verdict.is_feasible
    assert_allclose(verdict.moved, 2.0 * np.spacing(0.5), rtol=1e-12)
    assert oracle.is_exactly_feasible(problem, verdict.measured_from)


def test_the_floats_beside_a_point_are_tried_one_variable_at_a_time_for_many_variables(
    oracle: ModuleType,
) -> None:
    # The same bound on the last of six variables, which is more than are tried together. One
    # variable at a time, the only floats that meet it have the last variable one or two
    # floats above 1/2, and the lower of them is one above. No float is feasible where the
    # bound is out of reach of two spacings.
    count = oracle.NEIGHBOUR_VARIABLES + 1
    rates = np.zeros((1, count))
    rates[0, -1] = 1.0
    problem = oracle.QuadraticProblem(
        curvature=np.zeros((count, count)),
        slope=np.ones(count),
        rates=rates,
        bounds=np.array([1.0e-20]),
        bends=np.zeros((1, count, count)),
        is_equality=np.array([False]),
        centre=np.full(count, 0.5),
    )
    point = np.full(count, 0.5)
    lowest, highest = point - 1.0e-6, point + 1.0e-6
    expected = point.copy()
    expected[-1] += np.spacing(0.5)

    found = oracle.neighbouring_feasible(problem, point, lowest, highest)
    out_of_reach = replace(problem, bounds=np.array([1.0e-15]))

    assert found is not None
    assert_allclose(found, expected, rtol=0.0, atol=0.0)
    assert oracle.neighbouring_feasible(out_of_reach, point, lowest, highest) is None


def nearly_flat(oracle: ModuleType) -> Any:
    """Return 1e-9 (x0 + ... + x7) to minimize, counted from 1/2, with no constraint."""
    count = 8
    return oracle.QuadraticProblem(
        curvature=np.zeros((count, count)),
        slope=np.full(count, 1.0e-9),
        rates=np.zeros((0, count)),
        bounds=np.zeros(0),
        bends=np.zeros((0, count, count)),
        is_equality=np.zeros(0, dtype=bool),
        centre=np.full(count, 0.5),
    )


def test_a_cost_that_changes_by_1e_16_within_a_box_is_searched_over_its_change(
    oracle: ModuleType,
) -> None:
    # Issue 137, part 5. 1e-9 (x0 + ... + x7) within 1e-7 of 1/2 changes by 1.6e-15, and is
    # least at the lowest corner. Given the problem as it is, SLSQP ends at its start. Given
    # it over the box, with every variable from 0 to 1 and the cost over its change, it ends
    # at the corner.
    problem = nearly_flat(oracle)
    start = np.full(8, 0.5)
    lowest, highest = start - 1.0e-7, start + 1.0e-7

    (as_given,) = oracle._descents(problem, [start], lowest, highest, 1.0e-16)
    (scaled,) = oracle._descents(problem, [start], lowest, highest, 1.0e-16, is_scaled=True)

    assert_allclose(as_given, start, rtol=0.0, atol=0.0)
    assert_allclose(scaled, lowest, rtol=0.0, atol=1e-20)


def test_the_precise_search_ends_at_the_lowest_corner_of_a_cost_that_changes_by_1e_16(
    oracle: ModuleType,
) -> None:
    # The cost of the test above, 1e-9 (x0 + ... + x7) within 1e-7 of 1/2, with no constraint.
    # The precise search gives SLSQP the problem over its box and finds the lowest corner,
    # 8e-16 below the middle. The search as it was has the random points alone, of which the
    # lowest of 50 is not within 1e-8 of the corner in every variable.
    problem = nearly_flat(oracle)
    middle = np.full(8, 0.5)

    def searched(is_precise: bool) -> Any:
        generator = np.random.default_rng(1)
        return oracle.lowest_exactly_feasible(problem, middle, 1.0e-7, generator, 4, 50, is_precise)

    cost, place = searched(True)
    plain_cost, plain_place = searched(False)

    assert_allclose(place, middle - 1.0e-7, rtol=0.0, atol=1e-20)
    assert_allclose(cost, -8.0e-16, rtol=1e-6)
    assert plain_cost > cost
    assert np.max(np.abs(plain_place - (middle - 1.0e-7))) > 1.0e-8


@pytest.mark.parametrize("is_precise", [True, False])
def test_the_precise_search_draws_its_lowest_candidate_back_onto_the_bound(
    oracle: ModuleType, monkeypatch: pytest.MonkeyPatch, is_precise: bool
) -> None:
    # x0 + x1 over x1 >= 1/2, searched within 1e-7 of (1/2, 1/2), with the one candidate made
    # by hand: the lowest x0 of the box, and x1 1e-13 below the bound. Brought onto the bound
    # it is eight rounding errors of the terms of the margin inside, which are 1/2 + 1/2:
    # 1.8e-15 above the bound. The precise search draws it back to the bound itself, which is
    # that much lower, and the search of a wider radius leaves it where it was brought.
    problem = over_a_bound(oracle, 0.5)
    point = np.array([0.5, 0.5])
    candidate = np.array([0.5 - 1.0e-7, 0.5 - 1.0e-13])
    monkeypatch.setattr(oracle, "_descents", lambda *_, **__: [candidate])
    inside = 8.0 * np.finfo(np.float64).eps

    cost, place = oracle.lowest_exactly_feasible(
        problem, point, 1.0e-7, np.random.default_rng(0), 1, 0, is_precise
    )

    assert_allclose(place, [candidate[0], 0.5 if is_precise else 0.5 + inside], rtol=0.0, atol=0.0)
    assert cost == problem.cost(place)


def test_the_change_of_a_cost_and_of_a_margin_within_a_box(oracle: ModuleType) -> None:
    # x0**2 + x0 - 3 x1 and the margin x0 + x1 over 0 <= x0 <= 1 and 1/2 <= x1 <= 1. At the
    # middle, (1/2, 3/4), the gradient is (2, -3), and the width is (1, 1/2): the cost changes
    # by at most 2 + 3/2 from the gradient and 2 * 1 / 2 from the curvature, 4.5, and the
    # margin by 1 + 1/2. A margin that does not change, as the second, has the scale 1.
    problem = oracle.QuadraticProblem(
        curvature=np.array([[2.0, 0.0], [0.0, 0.0]]),
        slope=np.array([1.0, -3.0]),
        rates=np.array([[1.0, 1.0], [0.0, 0.0]]),
        bounds=np.zeros(2),
        bends=np.zeros((2, 2, 2)),
        is_equality=np.array([False, False]),
    )
    lowest, highest = np.array([0.0, 0.5]), np.array([1.0, 1.0])

    of_the_cost, of_the_margins = oracle.variations(problem, lowest, highest)
    scaled = oracle.scaled_within(problem, lowest, highest)
    point = np.array([1.0, 0.5])
    shares = scaled.shares(point)

    assert_allclose(of_the_cost, 4.5, rtol=1e-15)
    assert_allclose(of_the_margins, [1.5, 1.0], rtol=1e-15)
    # (1, 1/2) is all the way across the box in x0 and at its lowest in x1.
    assert_allclose(shares, [1.0, 0.0], rtol=0.0, atol=0.0)
    assert_allclose(scaled.placed(shares), point, rtol=0.0, atol=0.0)
    # There the cost is 1/2 and at the middle -3/2: 2 more, over 4.5. The gradient, (3, -3),
    # is by the shares (3, -3/2), and that of the first margin, (1, 1), is (1, 1/2).
    assert_allclose(scaled.cost(shares), 4.0 / 9.0, rtol=1e-15)
    assert_allclose(scaled.gradient(shares), np.array([3.0, -1.5]) / 4.5, rtol=1e-15)
    assert_allclose(scaled.margins(shares), [1.0, 0.0], rtol=1e-15, atol=0.0)
    assert_allclose(scaled.jacobian(shares), [[2.0 / 3.0, 1.0 / 3.0], [0.0, 0.0]], rtol=1e-15)
    assert scaled.bounds is problem.bounds
    assert scaled.is_equality is problem.is_equality


def test_what_a_wider_search_finds_counts_within_every_radius_that_holds_it(
    oracle: ModuleType,
) -> None:
    # Three searches about the origin, within 1, 2 and 4. The first found a cost of 5 at a
    # distance of 1/2, the second 4 at 3/2, and the third 3 at 0.8: that point is within 1
    # too, so the lowest within every radius is 3. A search that found nothing, about a
    # centre that no point is near, keeps what it had: nothing.
    centre = np.zeros(2)
    places = [np.array([0.5, 0.0]), np.array([0.0, 1.5]), np.array([-0.8, 0.8])]
    searched = list(zip([5.0, 4.0, 3.0], places, strict=True))

    within = oracle.within_each(searched, centre, (1.0, 2.0, 4.0))
    nothing = oracle.within_each([(float("inf"), None)], centre, (1.0,))
    without_the_third = oracle.within_each(searched[:2], centre, (1.0, 2.0))

    assert [cost for cost, _ in within] == [3.0, 3.0, 3.0]
    assert all(place is places[2] for _, place in within)
    assert nothing == [(float("inf"), None)]
    assert [cost for cost, _ in without_the_third] == [5.0, 4.0]


def test_a_lower_point_within_the_tolerance_is_the_point_that_falls_are_measured_from(
    oracle: ModuleType,
) -> None:
    # The search within 1e-7 of a reference ended at a cost of 2. A wider search found 1 at a
    # point 5e-8 from the reference, which is the point that the first was for, and 0 at a
    # point 2e-7 away, which is a lower point beside the reference and not that.
    reference = np.array([0.5, 0.5])
    polished = reference + np.array([1.0e-8, 0.0])
    near, far = reference + np.array([0.0, 5.0e-8]), reference + np.array([2.0e-7, 0.0])

    cost, place = oracle.lowest_within_tolerance(
        [(1.0, near), (0.0, far), (float("inf"), None)], reference, 2.0, polished
    )
    unchanged = oracle.lowest_within_tolerance([(3.0, near), (0.0, far)], reference, 2.0, polished)

    assert (cost, place is near) == (1.0, True)
    assert unchanged[0] == 2.0
    assert unchanged[1] is polished


def test_the_judge_measures_from_what_a_wider_search_finds_within_the_tolerance(
    oracle: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue 137, part 5, with the searches made by hand. x0 + x1 with no constraint, judged at
    # (1/2, 1/2), where the cost is 1. The search within 1e-7 finds nothing lower. The search
    # within 3e-7 finds (1/2 - 5e-8, 1/2), which is within 1e-7 of the point and 5e-8 lower:
    # the falls are measured from it, and there is none within 3e-7. The search within 1e-6
    # finds a point that is 1e-6 lower, which is 1e-6 - 5e-8 below the one measured from.
    problem = over_a_bound(oracle, -1.0)
    point = np.array([0.5, 0.5])
    found = {
        oracle.TOLERANCE_ON_A_STEP: point,
        3.0e-7: point - np.array([5.0e-8, 0.0]),
        1.0e-6: point - np.array([0.0, 1.0e-6]),
    }

    precise: list[tuple[float, bool]] = []

    def lowest_exactly_feasible(given: Any, _: Any, radius: float, *more: Any) -> Any:
        precise.append((radius, len(more) == 4 and more[3]))
        return given.cost(found[radius]), found[radius]

    monkeypatch.setattr(oracle, "lowest_exactly_feasible", lowest_exactly_feasible)

    verdict = oracle.judge(problem, point, np.random.default_rng(0), radii=(3.0e-7, 1.0e-6))

    # The search within 1e-7 is the precise one, and those of the radii are as they were.
    assert precise == [(oracle.TOLERANCE_ON_A_STEP, True), (3.0e-7, False), (1.0e-6, False)]
    assert verdict.measured_from is found[3.0e-7]
    # The 1e-7 is taken from the point itself, which meets the constraints, and not from the
    # point that the search within 1e-7 found. Where that search finds a point 9e-8 lower
    # along x0, and the wider one a point 1.5e-7 lower, which is 6e-8 from the first and
    # more than 1e-7 from the point, the second is a lower point within 3e-7 and the falls
    # are measured from the first.
    found[oracle.TOLERANCE_ON_A_STEP] = point - np.array([9.0e-8, 0.0])
    found[3.0e-7] = point - np.array([1.5e-7, 0.0])
    further = oracle.judge(problem, point, np.random.default_rng(0), radii=(3.0e-7, 1.0e-6))
    assert further.measured_from is found[oracle.TOLERANCE_ON_A_STEP]
    assert_allclose(further.falls[0], 6.0e-8, rtol=1e-6)
    assert_allclose(verdict.cost, 1.0 - 5.0e-8, rtol=1e-15)
    assert_allclose(verdict.polish, 5.0e-8, rtol=1e-8)
    assert_allclose(verdict.falls, [0.0, 1.0e-6 - 5.0e-8], rtol=1e-8, atol=0.0)


LEFT_ENDS: dict[str, dict[str, Any]] = json.loads(
    (REPOSITORY / "tests" / "data" / "left_ends.json").read_text()
)


def test_a_better_end_in_a_corner_is_compared_on_the_problem_as_posed(
    left_results: ModuleType, turned_results: ModuleType
) -> None:
    # Issue 137, part 1: `shared` 15554, start 3, which failed line 2 of the bar of issue 101.
    # The two ends are those that the refinement gave at b879d2a and after the change of that
    # issue, on the machine of the bar, kept in tests/data/left_ends.json. The issue has the
    # working by hand: the old result is off an equality by 4.2e-8, the new end meets both to
    # 6e-16 and costs 6.5e-12 less, and with the equalities moved to the old result the new end
    # has to leave its corner, which costs 4.6e-9.
    kept = LEFT_ENDS["shared 15554/3"]
    problem = left_results.posed_for_leaving("shared", 15554).problem
    old_point, new_point = (np.array(kept[end]["point"]) for end in ("before", "after"))
    posed = (left_results.End(problem, old_point), left_results.End(problem, new_point))
    moved = turned_results.moved_to(problem, old_point)
    moved_ends = (left_results.End(moved, old_point), left_results.End(moved, new_point))
    cost, found = left_results.lowest_beside(moved, old_point, 15554)
    old = left_results.Ground(left_results.LOWER, cost, 0.0, 0.0, found)

    on_the_moved = left_results.fall_between(old, *moved_ends, 15554)
    fall, measured, how = left_results.compared(
        posed, moved_ends, old, 15554, left_results.MOVED_TO_IT
    )
    unmoved = left_results.compared(posed, moved_ends, old, 15554, left_results.MOVED_TO_BOTH)

    assert_allclose(problem.violation(old_point), 4.2e-8, rtol=2e-2)
    assert problem.violation(new_point) <= 6.0e-16
    assert_allclose(problem.cost(old_point) - problem.cost(new_point), 6.5e-12, rtol=1e-2)
    assert_allclose(on_the_moved, -4.6e-9, rtol=1e-2)
    assert_allclose(fall, 6.5e-12, rtol=1e-2)
    assert measured == posed
    assert how == left_results.MOVED_TO_IT + left_results.AS_POSED
    # With the constraints moved to the new end as well, the ends are compared as they were.
    assert_allclose(unmoved[0], on_the_moved, rtol=0.0, atol=0.0)
    assert unmoved[1:] == (moved_ends, left_results.MOVED_TO_BOTH)


def test_two_ends_are_compared_as_posed_only_where_both_have_a_feasible_point(
    left_results: ModuleType, turned_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # x0 + x1 over x1 >= 1/4. The old result, (1/2, 1/4 - 3e-8), is judged with the bound moved
    # to it. As posed, the judge brings it onto the bound, and the lowest feasible point within
    # 1e-7 of that is 1e-7 further down along x0. The new end, (1/2 - 1e-6, 1/4), meets the
    # bound, and the lowest point within 1e-7 of it is 1e-7 down along x0 too: the new end is
    # 1e-6 lower. Where the judge finds no feasible point of the posed problem beside an end,
    # the two are compared on the moved problem, which is made by hand to say that the new end
    # is 2e-6 lower.
    problem = bound_on_one_variable(turned_results)
    old_point = np.array([0.5, 0.25 - 3.0e-8])
    new_point = np.array([0.5 - 1.0e-6, 0.25])
    posed = (left_results.End(problem, old_point), left_results.End(problem, new_point))
    moved = turned_results.moved_to(problem, old_point)
    moved_ends = (left_results.End(moved, old_point), left_results.End(moved, new_point))
    old = left_results.Ground(left_results.NOTHING, 0.0, 0.0, 0.0)
    monkeypatch.setattr(left_results, "fall_between", lambda *_: 2.0e-6)

    fall, measured, how = left_results.compared(posed, moved_ends, old, 0, left_results.MOVED_TO_IT)
    monkeypatch.setattr(left_results, "lowest_beside", lambda *_: (float("nan"), None))
    without = left_results.compared(posed, moved_ends, old, 0, left_results.MOVED_TO_IT)

    assert_allclose(fall, 1.0e-6, rtol=1e-6)
    assert measured == posed
    assert how == left_results.MOVED_TO_IT + left_results.AS_POSED
    assert without == (2.0e-6, moved_ends, left_results.MOVED_TO_IT)


@pytest.mark.parametrize(
    ("new_end", "old_found", "new_found", "fall"),
    [
        # The new end is 1.5e-7 lower along x0. Each search ends at its own end: the new end
        # is that much lower.
        (-1.5e-7, [0.0, 0.0], [-1.5e-7, 0.0], 1.5e-7),
        # The search beside the new end ends 6e-8 short of it, at a point 9e-8 from the old
        # result, which is within 1e-7 of both: it is the lowest point beside the old result
        # too, and the fall is none.
        (-1.5e-7, [0.0, 0.0], [-9.0e-8, 0.0], 0.0),
        # The search beside the old result ends at that point, and the search beside the new
        # end is handed it and ends no lower: none either.
        (-1.5e-7, [-9.0e-8, 0.0], None, 0.0),
        # The new end is 5e-8 higher along x0. The search beside the old result ends 9e-8
        # lower than that result, which is 1.4e-7 from the new end and is not at hand there.
        # The search beside the new end ends 9e-8 lower than its end, 4e-8 lower than the old
        # result, which is within 1e-7 of the old result and 5e-8 above what the first search
        # found: the lower of the two counts beside the old result, and the new end is 5e-8
        # higher.
        (5.0e-8, [-9.0e-8, 0.0], [-4.0e-8, 0.0], -5.0e-8),
    ],
)
def test_the_fall_as_posed_counts_a_point_found_beside_one_end_beside_the_other(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    new_end: float,
    old_found: list[float],
    new_found: list[float] | None,
    fall: float,
) -> None:
    # x0 + x1 over x1 >= 1/4, with the old result at (1/2, 1/4) and the new end along x0 from
    # it, both on the bound. The two searches are made by hand, each given as where it ends,
    # from the old result. Two searches of one neighbourhood end at two points, and the
    # difference of their costs is no fall: a point that either finds counts beside the other
    # end where it is within 1e-7 of it.
    problem = bound_on_one_variable(turned_results)
    old_point = np.array([0.5, 0.25])
    new_point = old_point + np.array([new_end, 0.0])
    handed: list[Any] = []

    def lowest_beside(given: Any, point: Any, _: int, found: Any = None) -> Any:
        handed.append(found)
        if point is old_point:
            place = old_point + np.array(old_found)
        else:
            place = found if new_found is None else old_point + np.array(new_found)
        return given.cost(place), place

    monkeypatch.setattr(left_results, "lowest_beside", lowest_beside)

    found_fall = left_results.fall_as_posed(
        left_results.End(problem, old_point), left_results.End(problem, new_point), 0
    )

    assert handed[0] is None
    assert_allclose(handed[1], old_point + np.array(old_found), rtol=0.0, atol=0.0)
    assert_allclose(found_fall, fall, rtol=1e-6, atol=1e-16)


@pytest.mark.parametrize(
    ("change", "old_height", "fall"),
    [
        # The bound of the old result's problem is 1e-9 higher, and the old result on it. The
        # point beside the new end, on the bound as the new end has it, does not meet that
        # one, and counts for nothing beside the old result: 3/4 + 1e-9 less 3/4 - 9e-8.
        ({"bounds": np.array([0.25 + 1.0e-9])}, 0.25 + 1.0e-9, 9.1e-8),
        # The cost of the old result's problem is twice that of the new end's. The point
        # beside the new end counts beside the old result at the cost of that problem,
        # twice 3/4 - 9e-8, and the new end has its own, once that.
        ({"slope": np.array([2.0, 2.0])}, 0.25, 0.75 - 9.0e-8),
    ],
)
def test_the_fall_as_posed_takes_a_point_beside_the_old_result_on_its_own_problem(
    left_results: ModuleType,
    turned_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, Any],
    old_height: float,
    fall: float,
) -> None:
    # The two ends of a call that is not quadratic are measured on two models. Here the new
    # end is on x0 + x1 over x1 >= 1/4, at (1/2 - 1.5e-7, 1/4), and the search beside it ends
    # at (1/2 - 9e-8, 1/4), which is within 1e-7 of the old result. The old result is on a
    # problem of its own, and its search ends at the result itself. Whether the other point
    # counts beside it, and at what cost, is asked of the old result's problem.
    problem = bound_on_one_variable(turned_results)
    of_the_old = replace(problem, **change)
    old_point = np.array([0.5, old_height])
    new_point = np.array([0.5 - 1.5e-7, 0.25])
    beside_new = np.array([0.5 - 9.0e-8, 0.25])

    def lowest_beside(given: Any, point: Any, *_: Any) -> Any:
        place = old_point if point is old_point else beside_new
        return given.cost(place), place

    monkeypatch.setattr(left_results, "lowest_beside", lowest_beside)

    found_fall = left_results.fall_as_posed(
        left_results.End(of_the_old, old_point), left_results.End(problem, new_point), 0
    )

    # A cost near 3/4 is rounded to 1.1e-16, which is more than 1e-9 of the first fall.
    assert_allclose(found_fall, fall, rtol=1e-9, atol=1e-15)


def test_the_second_point_of_the_model_test_is_a_reach_away_within_the_limits(
    left_results: ModuleType,
) -> None:
    # A variable on its lower limit or below 1/2 is raised by 1e-4, and one at 1/2, above it
    # or on its upper limit is lowered, so that the point is within the limits.
    point = np.array([0.0, 0.3, 0.5, 0.7, 1.0])

    inward = left_results.a_reach_inward(point)

    assert_allclose(inward, [1.0e-4, 0.3001, 0.4999, 0.6999, 0.9999], rtol=1e-15)
    assert np.all((inward >= 0.0) & (inward <= 1.0))


@pytest.mark.parametrize(
    ("kind", "fall", "suffix"),
    [
        # 5e-13 higher, where the rounding of the cost explains 1.07e-14 and a fall counts from
        # 1e-12: listed as a rise that the margins alone count as none.
        ("FOR_AS_GOOD", -5.0e-13, "BY_THE_MARGINS"),
        # As high as the rounding of the cost explains, or lower: nothing is added.
        ("FOR_AS_GOOD", -1.0e-14, ""),
        ("FOR_LOWER", 5.0e-13, ""),
        # A kind that fails is given as it is, with nothing of how it was measured.
        ("HIGHER", -5.0e-12, None),
    ],
)
def test_a_rise_that_only_the_rounding_of_the_margins_counts_as_none_is_listed(
    left_results: ModuleType, turned_results: ModuleType, kind: str, fall: float, suffix: str | None
) -> None:
    # Issue 137, part 3. x0 + x1 at (1/2, 1/4) and beside it: the terms of the cost are 3/4,
    # eight rounding errors of which are 1.3e-15, and eight times that counts by the cost
    # alone: 1.07e-14.
    problem = bound_on_one_variable(turned_results)
    ends = (
        left_results.End(problem, np.array([0.5, 0.25])),
        left_results.End(problem, np.array([0.5, 0.25])),
    )
    moved = left_results.MOVED_TO_IT

    read = left_results.read_with(getattr(left_results, kind), moved, fall, 1.0e-12, ends)

    how = "" if suffix is None else moved + (getattr(left_results, suffix) if suffix else "")
    assert read == getattr(left_results, kind) + how
    by_cost = left_results.what_counts(np.zeros(0), [(problem, np.array([0.5, 0.25]))])
    assert_allclose(by_cost, 64.0 * np.finfo(np.float64).eps * 0.75, rtol=1e-12)


def test_a_problem_is_not_taken_for_its_model_on_two_ends_that_all_but_coincide(
    left_results: ModuleType,
) -> None:
    # Issue 137, part 6. With a cubic term of 1e-3 x1**3 the second derivative of the cost by
    # x1 changes by 6e-3 times the distance. Between two ends 1e-12 apart that is 6e-15, far
    # below 1e-9 of the size of the second derivatives, and a rounding error of the
    # derivatives themselves. 1e-4 from the centre, as far as the judge looks, it is 6e-7:
    # the problem is not its model there. A quadratic problem is, from any two ends.
    point = np.array([0.5, 0.25])
    beside = point + 1.0e-12
    cubic, quadratic = scaled_cubic(1.0e-3), scaled_cubic(0.0)

    assert not left_results.is_the_model(
        cubic, left_results.model_at(cubic, point, 4.0), beside, 4.0
    )
    assert left_results.is_the_model(
        quadratic, left_results.model_at(quadratic, point, 4.0), beside, 4.0
    )


@pytest.fixture
def kept_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the script that keeps the records of a bar between its runs."""
    monkeypatch.syspath_prepend(str(REPOSITORY / "validation"))
    return load_script("optimizer_kept")


def test_a_fingerprint_tells_values_apart_by_their_type_their_shape_and_their_bytes(
    kept_script: ModuleType,
) -> None:
    # Six numbers as a row of six, as two rows of three and as three rows of two have the same
    # bytes and three fingerprints. An array and the list of its numbers differ, and so do two
    # values in the other order. One rounding error in one number changes the fingerprint.
    row = np.arange(6.0)
    marks = [
        kept_script.fingerprint(row),
        kept_script.fingerprint(row.reshape(2, 3)),
        kept_script.fingerprint(row.reshape(3, 2)),
        kept_script.fingerprint(row.tolist()),
        kept_script.fingerprint(row.astype(np.float32)),
        kept_script.fingerprint(row, "a name"),
        kept_script.fingerprint("a name", row),
        kept_script.fingerprint(np.nextafter(row, 9.0)),
        kept_script.fingerprint({"start": 0.5, "is_saddle": True}),
        kept_script.fingerprint({"start": 0.5, "is_saddle": False}),
    ]

    assert len(set(marks)) == len(marks)
    assert all(len(mark) == 64 for mark in marks)
    assert kept_script.fingerprint(row) == kept_script.fingerprint(np.arange(6.0))
    assert kept_script.fingerprint({"a": 1, "b": 2}) == kept_script.fingerprint({"b": 2, "a": 1})


def test_what_is_kept_is_in_a_folder_named_after_the_module_of_the_revision(
    kept_script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The folder is named after the module at the revision as git names the file, so that the
    # revision that is checked out and its commit by another name share one. The state of the
    # judge is the fingerprint of its scripts: with one script left out it is another.
    folder = kept_script.folder_of("HEAD", "box")
    name = subprocess.run(
        ["git", "rev-parse", "HEAD:src/bforge/_active_set.py"],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    whole = kept_script.judge_state()
    assert "optimizer_exact_bound.py" in kept_script.JUDGE_FILES
    monkeypatch.setattr(kept_script, "JUDGE_FILES", kept_script.JUDGE_FILES[:-1])

    assert folder == REPOSITORY / "output" / "optimizer_kept" / name[:16] / "box"
    assert kept_script.folder_of("HEAD~0", "box") == folder
    assert kept_script.folder_of("HEAD", "saddle").name == "saddle"
    assert len(whole) == 64
    assert kept_script.judge_state() != whole
    assert kept_script.shown(folder) == f"output/optimizer_kept/{name[:16]}/box"


def test_the_records_of_a_hundred_seeds_are_kept_in_one_file(
    kept_script: ModuleType, tmp_path: Path
) -> None:
    # Seeds 98 to 101 are in two files, of the seeds from 0 and from 100. A file is written
    # when another is opened and when the store is asked to, and only if what it holds has
    # changed: one that is read and kept as it was is not written again.
    folder = tmp_path / "kept" / "box"
    store = kept_script.Store(folder)
    records = {
        seed: [{"posed": f"mark {seed}", "before": {"point": [float("nan"), 0.1]}}]
        for seed in range(98, 102)
    }

    assert store.of(98) == []
    for seed, kept in records.items():
        store.keep(seed, kept)
    store.write()
    first, second = folder / "00000000.json", folder / "00000100.json"
    written = (first.stat().st_mtime_ns, second.stat().st_mtime_ns)
    again = kept_script.Store(folder)
    read = {seed: again.of(seed) for seed in (*range(98, 102), 150, 7)}
    again.keep(101, read[101])
    again.write()

    assert sorted(path.name for path in folder.iterdir()) == ["00000000.json", "00000100.json"]
    assert set(json.loads(first.read_text())) == {"98", "99"}
    assert set(json.loads(second.read_text())) == {"100", "101"}
    assert json.dumps(read[98]) == json.dumps(records[98])
    assert [read[seed][0]["posed"] for seed in range(98, 102)] == [
        f"mark {seed}" for seed in range(98, 102)
    ]
    assert (read[150], read[7]) == ([], [])
    assert (first.stat().st_mtime_ns, second.stat().st_mtime_ns) == written
    again.keep(101, [{"posed": "another"}])
    again.write()
    assert json.loads(second.read_text())["101"] == [{"posed": "another"}]
    assert json.dumps(json.loads(second.read_text())["100"]) == json.dumps(records[100])


def test_a_result_and_what_the_judge_found_are_kept_as_they_are(
    left_results: ModuleType,
) -> None:
    # What a record keeps comes back the same in every number, through the text that is
    # written: a range that is infinite, a value that is nan, the error of a start that
    # raised, a point that the judge measured from and the points that it found.
    result = _active_set.Refinement(
        point=np.array([0.1, 1.0 / 3.0]),
        multipliers=np.array([0.0, float("nan")]),
        multiplier_ranges=np.array([[0.0, float("inf")], [float("nan"), float("nan")]]),
        converged=True,
        step_count=3,
        message="a message",
    )
    ground = left_results.Ground(
        left_results.LOWER,
        0.1 + 0.2,
        1.0e-9 / 3.0,
        8.0e-15,
        np.array([0.3, 0.7]),
        (np.array([0.25, 0.75]), np.array([1.0 / 3.0, 0.5])),
        1.0e-16,
        2.0e-15,
    )

    def through_text(kept: Any) -> Any:
        return json.loads(json.dumps(kept))

    back = left_results.result_from_kept(through_text(left_results.result_as_kept(result)))
    kept_again = left_results.result_from_kept(through_text(left_results.result_as_kept(back)))
    found = left_results.ground_from_kept(through_text(left_results.ground_as_kept(ground)))
    bare = left_results.Ground(left_results.NO_POINT, float("nan"), 0.0, 0.0)
    none = left_results.result_from_kept(
        {
            "multipliers": [],
            "point": [0.5],
            "ranges": [],
            "converged": False,
            "steps": 0,
            "message": "",
        }
    )

    assert left_results.is_the_same(result, back)
    assert left_results.is_the_same(back, kept_again)
    assert (back.converged, back.step_count, back.message) == (True, 3, "a message")
    assert left_results.result_from_kept(left_results.result_as_kept("an error")) == "an error"
    assert none.multiplier_ranges.shape == (0, 2)
    assert found[:4] == ground[:4]
    assert found[6:] == ground[6:]
    assert_allclose(found.measured_from, ground.measured_from, rtol=0.0, atol=0.0)
    assert len(found.found) == 2
    assert_allclose(np.array(found.found), np.array(ground.found), rtol=0.0, atol=0.0)
    kept_bare = left_results.ground_from_kept(through_text(left_results.ground_as_kept(bare)))
    assert np.isnan(kept_bare.cost)
    assert (kept_bare.measured_from, kept_bare.found) == (None, ())
    assert left_results.ground_as_kept(None) is None
    assert left_results.ground_from_kept(None) is None


def test_the_mark_of_a_start_is_that_of_everything_its_result_depends_on(
    left_results: ModuleType,
) -> None:
    # One problem and two starts. The mark changes with the start, with the scale of its cost,
    # with one number of the problem, and with whether the start is a saddle that is only
    # counted, and is the same for the same again.
    problem = one_variable(left_results)
    starts = [(np.array([0.5]), 1.0), (np.array([0.25]), 1.0)]
    case = left_results.Posed(problem, starts, False)
    other_scale = left_results.Posed(problem, [(np.array([0.5]), 2.0)], False)
    other_bound = left_results.Posed(replace(problem, bounds=np.array([0.125])), starts, False)
    saddle = left_results.Posed(problem, starts, True)
    counted = left_results.Posed(problem, starts, False, True)
    marks = [
        left_results.posed_mark(case, 0),
        left_results.posed_mark(case, 1),
        left_results.posed_mark(other_scale, 0),
        left_results.posed_mark(other_bound, 0),
        left_results.posed_mark(saddle, 0),
        left_results.posed_mark(counted, 0),
    ]

    assert len(set(marks)) == len(marks)
    again = left_results.Posed(one_variable(left_results), [(np.array([0.5]), 1.0)], False)
    assert left_results.posed_mark(again, 0) == marks[0]


def kept_run(
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    results: tuple[Any, Any],
    kept: list[dict[str, Any]],
    state: str = "a state of the judge",
    allowed: float = 0.0,
) -> tuple[Any, dict[str, Any], dict[str, int]]:
    """Sort one start at 1/2 of a seed whose staying results are judged, with records given.

    ``results`` has what the module of the revision and the one that is checked out give,
    ``state`` is the state of the judge, and ``allowed`` what the refinement allows the margin
    to be off at a new end. With the finding and the record come how often each module refined
    and how often the judge was asked beside a result that stays and of one that left.
    """
    calls = {"before": 0, "after": 0, "stays": 0, "left": 0}

    def refining(name: str, result: Any) -> Any:
        def refine(*_: Any) -> Any:
            calls[name] += 1
            return result

        return refine

    def new_ground(*_: Any) -> Any:
        calls["stays"] += 1
        return beside_the_new_end(left_results)

    def judged_leaving(*_: Any) -> Any:
        calls["left"] += 1
        return "judged", "why", beside_it(left_results), 2.0e-9, 3.0e-9

    case = left_results.Posed(one_variable(left_results), [(np.array([0.5]), 1.0)], False)
    module = SimpleNamespace(
        refine=refining("after", results[1]), MESSAGE_VERIFIED=_active_set.MESSAGE_VERIFIED
    )
    monkeypatch.setattr(left_results, "posed_for_leaving", lambda *_: case)
    monkeypatch.setattr(
        left_results, "load", lambda _: SimpleNamespace(refine=refining("before", results[0]))
    )
    monkeypatch.setattr(left_results, "_active_set", module)
    monkeypatch.setattr(left_results, "new_ground", new_ground)
    monkeypatch.setattr(left_results, "judged_leaving", judged_leaving)
    asked_at: list[Any] = []

    def refined_allowances(_: Any, point: Any, __: float) -> Any:
        asked_at.append(np.asarray(point))
        return np.array([allowed])

    monkeypatch.setattr(left_results, "JUDGE_STATE", state)
    monkeypatch.setattr(left_results, "refined_allowances", refined_allowances)

    (finding,), (record,), seconds = left_results.sorted_seed(("revision", "box", 3, True, kept))
    assert set(seconds) == set(left_results.TIMED)
    assert all(spent >= 0.0 for spent in seconds.values())
    # The allowance that a judgement of a result that left is kept with is that of the new
    # end, and it is asked for such a result alone.
    is_left = not left_results.is_the_same(*results)
    assert len(asked_at) == int(is_left)
    for point in asked_at:
        assert_allclose(point, np.asarray(results[1].point), rtol=0.0, atol=0.0)
    return finding, record, calls


def test_a_second_run_judges_only_what_has_changed_since_the_first(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One start, whose result at the revision is converged at 1/2. In the first run the result
    # stays: both modules refine, and the judge is asked what is beside it. A second run with
    # the record of the first refines with the module that is checked out alone and asks the
    # judge nothing. Then the module gives another result: the judge is asked of the result
    # that left, once, and not again while that result is the same. It is asked again for
    # another new result, for another state of the judge, for another allowance of the
    # refinement at the new end, and where the record is of another problem, which the module
    # of the revision then refines again. A record holds the judgements that its run needed:
    # once the result has left, what was beside it while it stayed is kept no longer.
    verified = _active_set.MESSAGE_VERIFIED
    stays = refinement([0.5], message=verified)
    moved, moved_on = refinement([0.25], message=verified), refinement([0.125], message=verified)

    def run(
        after: Any, kept: list[dict[str, Any]], state: str = "a state", allowed: float = 0.0
    ) -> Any:
        return kept_run(left_results, monkeypatch, (stays, after), kept, state, allowed)

    first, record, first_calls = run(stays, [])
    second, same_record, second_calls = run(stays, [record])
    left, left_record, left_calls = run(moved, [record])
    left_again, _, again_calls = run(moved, [left_record])
    _, _, further_calls = run(moved_on, [left_record])
    _, _, other_judge_calls = run(moved, [left_record], "another state")
    _, _, other_allowance_calls = run(moved, [left_record], "a state", 1.0e-14)
    back, back_record, back_calls = run(stays, [left_record])
    _, _, stays_other_judge = run(stays, [record], "another state")
    _, _, other_problem = run(stays, [{**record, "posed": "another mark"}])

    assert first_calls == {"before": 1, "after": 1, "stays": 1, "left": 0}
    assert second_calls == {"before": 0, "after": 1, "stays": 0, "left": 0}
    assert second == first
    assert json.dumps(same_record) == json.dumps(record)
    assert set(record) == {"posed", "before", "stays"}
    assert left_calls == {"before": 0, "after": 1, "stays": 0, "left": 1}
    assert again_calls == {"before": 0, "after": 1, "stays": 0, "left": 0}
    assert left_again[:3] == left[:3] == ("judged", "box 3/0", "why")
    assert left_again[4:] == left[4:] == (None, 2.0e-9, 3.0e-9)
    assert left_again.new_ground.kind == left_results.NOTHING
    assert set(left_record) == {"posed", "before", "left"}
    assert further_calls == {"before": 0, "after": 1, "stays": 0, "left": 1}
    assert other_judge_calls == {"before": 0, "after": 1, "stays": 0, "left": 1}
    assert other_allowance_calls == {"before": 0, "after": 1, "stays": 0, "left": 1}
    # The result that stays again is judged again, and what was kept of its leaving is dropped.
    assert back_calls == {"before": 0, "after": 1, "stays": 1, "left": 0}
    assert back == first
    assert set(back_record) == {"posed", "before", "stays"}
    assert stays_other_judge == {"before": 0, "after": 1, "stays": 1, "left": 0}
    assert other_problem == {"before": 1, "after": 1, "stays": 1, "left": 0}
    assert left_results.kept_before([], [record]) == {
        "starts": 1,
        "results read": 0,
        "stays judged": 1,
        "stays read": 0,
        "left judged": 0,
        "left read": 0,
    }
    # The run in which the result left needed no judgement of a result that stays, and read
    # none, although the record of the run before it had one.
    assert left_results.kept_before([record], [left_record]) == {
        "starts": 1,
        "results read": 1,
        "stays judged": 0,
        "stays read": 0,
        "left judged": 1,
        "left read": 0,
    }
    assert left_results.kept_before([left_record], [left_record])["left read"] == 1
    assert (
        left_results.kept_before([{**record, "posed": "another mark"}], [record])["results read"]
        == 0
    )
    # A judgement that has no feasible point, whose cost is nan, is read as any other.
    no_point = left_results.ground_as_kept(
        left_results.Ground(left_results.NO_POINT, float("nan"), 0.0, 0.0)
    )
    without = {**record, "stays": {"judge": "a state", "ground": no_point}}
    again = json.loads(json.dumps(without))
    assert left_results.kept_before([without], [again])["stays read"] == 1


def test_a_start_that_raised_at_the_revision_is_kept_as_one_that_raised(
    left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The module of the revision raises from the start, and the one that is checked out gives
    # a result. The record keeps the error, and a second run reads it and does not refine with
    # the module of the revision again.
    result = refinement([0.5], message=_active_set.MESSAGE_VERIFIED)

    def raising(*_: Any) -> Any:
        raise ValueError("an error of the search")

    case = left_results.Posed(one_variable(left_results), [(np.array([0.5]), 1.0)], False)
    module = SimpleNamespace(
        refine=lambda *_: result, MESSAGE_VERIFIED=_active_set.MESSAGE_VERIFIED
    )
    monkeypatch.setattr(left_results, "posed_for_leaving", lambda *_: case)
    monkeypatch.setattr(left_results, "load", lambda _: SimpleNamespace(refine=raising))
    monkeypatch.setattr(left_results, "_active_set", module)

    (first,), (record,), _ = left_results.sorted_seed(("revision", "box", 3, True, []))
    monkeypatch.setattr(left_results, "load", lambda _: pytest.fail("refined again"))
    (second,), _, _ = left_results.sorted_seed(("revision", "box", 3, True, [record]))

    assert record["before"] == {"raised": "an error of the search"}
    assert first == second
    assert first.kind == left_results.RAISED_BEFORE
    assert not first.kind.startswith(left_results.FAILS)


def test_the_pairs_of_the_batteries_keep_the_ranges_of_the_multipliers(
    runner: ModuleType,
) -> None:
    # A result of `refine` and one of `optimize`, each with a multiplier of 2 that can be
    # anything from 1 on and one that is zero. Both summaries keep the two ends of each
    # range, and a result of a revision before the ranges keeps none.
    ranges = ((1.0, float("inf")), (0.0, 0.0))
    refined = _active_set.Refinement(
        point=np.array([0.5]),
        multipliers=np.array([2.0, 0.0]),
        multiplier_ranges=np.array(ranges),
        converged=True,
        step_count=1,
        message="",
    )
    optimized = SimpleNamespace(
        converged=True,
        message="",
        iteration_count=3,
        values={"cost": 1.0, "x": 0.5},
        multipliers=(2.0, 0.0),
        multiplier_ranges=ranges,
    )
    earlier = SimpleNamespace(**vars(optimized))
    del earlier.multiplier_ranges

    assert runner._refinement_summary(refined)["ranges"] == [[1.0, float("inf")], [0.0, 0.0]]
    assert runner._optimize_summary(optimized, "cost", ["x"])["ranges"] == [
        [1.0, float("inf")],
        [0.0, 0.0],
    ]
    assert runner._optimize_summary(earlier, "cost", ["x"])["ranges"] == []


def test_a_second_run_of_the_script_is_given_what_the_first_kept(
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # Seeds 99 to 101, which are in two files, each with one start whose result stays and is
    # judged. The first run is given no record and keeps one of each start. The second is
    # given those records, start by start, and says that it read every result of the revision
    # and every judgement.
    ground = left_results.ground_as_kept(left_results.Ground(left_results.NOTHING, 0.0, 0.0, 0.0))
    given: list[list[dict[str, Any]]] = []

    def sorted_seed(job: tuple[str, str, int, bool, list[Any]]) -> Any:
        given.append(job[4])
        record = {
            "posed": f"mark {job[2]}",
            "before": {"raised": "an error"},
            "stays": {"judge": "a state", "ground": ground},
        }
        unchanged = left_results.Finding(left_results.UNCHANGED, f"box {job[2]}/0", "")
        return [unchanged], [record], {}

    monkeypatch.setattr(left_results, "Pool", InThisProcess)
    monkeypatch.setattr(left_results, "load", lambda _: None)
    monkeypatch.setattr(left_results, "sorted_seed", sorted_seed)
    monkeypatch.setattr(left_results, "folder_of", kept_below(tmp_path))
    monkeypatch.setattr(sys, "argv", ["script", "a_revision", "box", "99", "102"])

    left_results.main()
    first = capsys.readouterr().out
    left_results.main()
    second = capsys.readouterr().out

    folder = kept_below(tmp_path)("a_revision", "box")
    assert sorted(path.name for path in folder.iterdir()) == ["00000000.json", "00000100.json"]
    assert given[:3] == [[], [], []]
    assert [records[0]["posed"] for records in given[3:]] == ["mark 99", "mark 100", "mark 101"]
    read = "read from output/optimizer_kept/a_revision/box: the result of the revision for "
    assert read + "0 of 3 starts, 0 of 3 judgements of a result that stays and 0 of 0" in first
    assert read + "3 of 3 starts, 3 of 3 judgements of a result that stays and 0 of 0" in second


def test_the_state_of_the_judge_covers_every_script_that_its_functions_come_from(
    left_results: ModuleType, turned_results: ModuleType, kept_script: ModuleType
) -> None:
    # A judgement that is kept is read again only for the same state of the scripts of the
    # judge. Every function that the two scripts of the bars use, and that is defined in a
    # script of validation/, is therefore of a script whose text is in that state, but for
    # two scripts that decide nothing of a judgement: the one that keeps the records, and the
    # one that loads the module of a revision, whose problems and limit on the steps are in
    # the mark of a start. `feasible_beside`, which hands the judge its known point, takes
    # `exact_margins` from the script of the exact bound.
    apart = {"optimizer_kept", "optimizer_differential"}
    used = {
        value.__module__
        for script in (left_results, turned_results)
        for value in vars(script).values()
        if callable(value) and str(getattr(value, "__module__", "")).startswith("optimizer_")
    }

    assert turned_results.exact_margins.__module__ == "optimizer_exact_bound"
    assert {f"{name}.py" for name in used - apart} == set(kept_script.JUDGE_FILES)
    assert kept_script.judge_state() == left_results.JUDGE_STATE


def test_a_fall_that_the_margins_hide_is_counted_from_the_point_that_an_end_is_measured_from(
    left_results: ModuleType, turned_results: ModuleType
) -> None:
    # x0 + x1 over x1 >= 1/4. An end is measured from (1/2, 1/4), a fall counts from 1e-9
    # there, and the rounding of the cost explains 1e-15. The other end is measured from a
    # point 5e-10 lower, 5e-10 away along x0, which becomes the point that this end is
    # measured from. A fall of 5e-10 that the margins hid was counted from the old point: from
    # the new one it is none, and is hidden no longer. One of 8e-10 is 3e-10 from there, and
    # still hidden. And an end that had a lower point by 1.2e-9 has one by 7e-10 from the new
    # point, which no longer counts as a fall and is hidden by the margins in its turn.
    problem = bound_on_one_variable(turned_results)
    base = np.array([0.5, 0.25])
    lower = base - np.array([5.0e-10, 0.0])
    other = left_results.Ground(left_results.NOTHING, 0.75 - 5.0e-10, 0.0, 1.0e-9, lower)

    def ground(kind: str, fall: float, hidden: float) -> Any:
        return left_results.Ground(
            getattr(left_results, kind), 0.75, fall, 1.0e-9, base, (), 1.0e-15, hidden
        )

    gone = left_results.with_the_points_of(ground("NOTHING", 0.0, 5.0e-10), problem, other)
    less = left_results.with_the_points_of(ground("NOTHING", 0.0, 8.0e-10), problem, other)
    turned = left_results.with_the_points_of(ground("LOWER", 1.2e-9, 0.0), problem, other)

    assert gone.measured_from is lower
    assert_allclose(gone.hidden, 0.0, rtol=0.0, atol=1e-15)
    assert_allclose(less.hidden, 3.0e-10, rtol=1e-6)
    assert (turned.kind, turned.fall) == (left_results.NOTHING, 0.0)
    assert_allclose(turned.hidden, 7.0e-10, rtol=1e-6)


@pytest.fixture
def gained_and_lost(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the script that counts what is gained and lost, with its neighbours on the path."""
    monkeypatch.syspath_prepend(str(REPOSITORY / "validation"))
    return load_script("optimizer_gained_and_lost")


@pytest.mark.parametrize(
    ("was_converged", "is_converged", "shift", "is_judged"),
    [
        # Lost, at the point where it was.
        (True, False, (0.0, 0.0), True),
        # Converged both times, with no variable more than 1e-7 away, though the two
        # together are 1.1e-7 by their length, and then with one variable 1.5e-7 away.
        (True, True, (0.8e-7, 0.8e-7), False),
        (True, True, (0.0, 1.5e-7), True),
        # Gained, and converged neither time, each half the range away.
        (False, True, (0.0, 0.5), False),
        (False, False, (0.0, 0.5), False),
    ],
)
def test_a_result_is_judged_only_where_it_is_lost_or_has_moved(
    was_converged: bool, is_converged: bool, shift: tuple[float, float], is_judged: bool
) -> None:
    runner = load_script("optimizer_before_after")
    before = refinement([0.5, 0.25], converged=was_converged)
    after = refinement([0.5 + shift[0], 0.25 + shift[1]], converged=is_converged)

    assert runner.MOVED_BEYOND == 1.0e-7
    assert runner.is_lost_or_moved(before, after) is is_judged


@pytest.mark.parametrize(("is_only_moved", "judged"), [(False, [0, 1, 2]), (True, [1, 2])])
def test_a_comparison_of_what_moved_judges_no_call_that_changed_where_it_was(
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    is_only_moved: bool,
    judged: list[int],
) -> None:
    # Three calls of `refine` that were converged. The first is converged at the same point
    # after another number of steps: it is not the same in every number, and has not moved.
    # The second is not converged any more, and the third is converged 2e-7 away. A
    # comparison of the refinement judges all three, and one of what moved the last two.
    #
    # A comparison of the refinement calls the module of the revision first each time. One
    # of what moved calls the module that is checked out first for every other call, so
    # that neither always pays for what a first call compiles, and both keep the time of
    # the two calls, that of the revision first.
    runner = load_script("optimizer_before_after")
    verified = _active_set.MESSAGE_VERIFIED
    before = [refinement([0.5], message=verified) for _ in range(3)]
    after = [
        refinement([0.5], message=verified, steps=2),
        refinement([0.5], converged=False),
        refinement([0.5 + 2.0e-7], message=verified),
    ]
    written = io.StringIO()
    called: list[str] = []
    handed: list[Any] = []
    clock = [0.0]

    def refining(name: str, results: list[Any]) -> Any:
        def refine(*_: Any) -> Any:
            called.append(name)
            # The module of the revision takes 2 s by this clock, and the other 5 s.
            clock[0] += 2.0 if name == "then" else 5.0
            return results[len(handed)]

        return refine

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(
        sys.modules,
        "optimizer_differential",
        SimpleNamespace(load=lambda _: SimpleNamespace(refine=refining("then", before))),
    )
    monkeypatch.setitem(
        sys.modules,
        "optimizer_left_results",
        SimpleNamespace(is_the_same=left_results.is_the_same, judged_call=lambda *_: ("k", "d")),
    )
    monkeypatch.setattr(runner._active_set, "refine", refining("now", after))
    monkeypatch.setattr(runner.optimization, "refine", runner.optimization.refine)
    monkeypatch.setattr(runner.time, "perf_counter", lambda: clock[0])

    runner._refinement(written, "a revision", is_only_moved)
    for _ in range(3):
        handed.append(runner._active_set.refine("the problem", np.array([0.5]), 1.0, 10))

    records = [json.loads(line) for line in written.getvalue().splitlines()]
    assert [record["call"] for record in records if "left" in record] == judged
    assert all(result is given for result, given in zip(handed, before, strict=True))
    in_turn = ["then", "now", "now", "then", "then", "now"]
    assert called == (in_turn if is_only_moved else ["then", "now"] * 3)
    assert [record["seconds"] for record in records] == [[2.0, 5.0]] * 3


def test_a_comparison_of_what_moved_runs_the_batteries_of_the_refinement_and_fails_no_call(
    runner: ModuleType, revisions: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    # The batteries of a comparison of what moved are those of a comparison of the
    # refinement, the two that call `refine` alone among them. Its calls are made with the
    # revision after the colon, and only those that moved are judged. Its table lists how a
    # call was judged, and does not fail where the lines of the bar of issue 101 would fail
    # it: the bar that it is for asks nothing of a single call.
    #
    # The table adds up the time of the calls with each module: 3 s and 3.25 s here, and
    # those of a record without times as nothing. A table of another comparison says
    # nothing of the time.
    failing = {**RECORD, "left": {"kind": "FAILS: left", "detail": "why not"}}
    timed = [{**RECORD, "seconds": [1.0, 1.05]}, {**failing, "seconds": [2.0, 2.2]}, RECORD]

    runner.run("moved:HEAD", "finishing")
    write_calls(runner, COMPARISON, "finishing", timed[:1])
    runner.table(COMPARISON, ["finishing"])
    assert "the calls took" not in capsys.readouterr().out
    write_calls(runner, "moved:HEAD", "finishing", timed)
    runner.table("moved:HEAD", ["finishing"])

    assert revisions == ["HEAD, and only what moved"]
    with_its_own_jobs = load_script("optimizer_before_after")
    jobs = with_its_own_jobs.jobs_of("moved:HEAD")
    assert jobs == with_its_own_jobs.jobs_of("refinement:HEAD")
    assert set(jobs) - set(with_its_own_jobs.jobs_of("package:HEAD")) == {"curved", "mixed"}
    printed = capsys.readouterr().out
    assert "| finishing | 3 |" in printed
    assert "finishing call 0: FAILS: left: why not\n" in printed
    assert printed.endswith(
        "0 calls that left are of kind C of line 3\n"
        "the calls took 3.0 s with the module of the revision and 3.2 s with the one that is "
        "checked out, 1.083 times as long\n"
    )
    # Calls that were not timed have no ratio of their times.
    write_calls(runner, "moved:HEAD", "finishing", [RECORD])
    runner.table("moved:HEAD", ["finishing"])
    assert capsys.readouterr().out.endswith(
        "the calls took 0.0 s with the module of the revision and 0.0 s with the one that is "
        "checked out\n"
    )


@pytest.mark.parametrize(
    ("before", "after", "costs", "counted"),
    [
        # The same in every number, and converged.
        (((0.5, 0.25), True, 3), ((0.5, 0.25), True, 3), (1.0, 1.0), {"SAME", "BEFORE", "NOW"}),
        # Lost where it was, with a cost that is 2e-9 higher.
        (
            ((0.5, 0.25), True, 3),
            ((0.5, 0.25), False, 3),
            (1.0, 1.0 + 2.0e-9),
            {"BEFORE", "LOST", "JUDGED", "ENDS_HIGHER"},
        ),
        # Lost half the range away: it has not moved, which is said of a result that is
        # converged both times.
        (
            ((0.5, 0.25), True, 3),
            ((0.5, 0.75), False, 3),
            (1.0, 1.0),
            {"BEFORE", "LOST", "JUDGED"},
        ),
        # Gained, half the range away, with a cost that is 2e-9 lower.
        (
            ((0.5, 0.25), False, 3),
            ((0.5, 0.75), True, 3),
            (1.0, 1.0 - 2.0e-9),
            {"NOW", "GAINED", "ENDS_LOWER"},
        ),
        # Converged both times: 1.5e-7 away in one variable, 0.8e-7 away in both, and at the
        # same point after another number of steps. A cost that differs by 5e-10 is neither
        # lower nor higher.
        (
            ((0.5, 0.25), True, 3),
            ((0.5, 0.25 + 1.5e-7), True, 3),
            (1.0, 1.0 + 5.0e-10),
            {"BEFORE", "NOW", "MOVED", "JUDGED"},
        ),
        (
            ((0.5, 0.25), True, 3),
            ((0.5 + 0.8e-7, 0.25 + 0.8e-7), True, 3),
            (1.0, 1.0 - 5.0e-10),
            {"BEFORE", "NOW", "NEAR"},
        ),
        (((0.5, 0.25), True, 3), ((0.5, 0.25), True, 4), (1.0, 1.0), {"BEFORE", "NOW", "NEAR"}),
        # Converged neither time: changed, and the same after every step that it was given.
        (((0.5, 0.25), False, 3), ((0.5, 0.75), False, 3), (1.0, 1.0), {"NEITHER"}),
        (
            ((0.5, 0.25), False, 300),
            ((0.5, 0.25), False, 300),
            (1.0, 1.0),
            {"SAME", "LIMIT_BEFORE", "LIMIT_NOW"},
        ),
    ],
)
def test_a_pair_of_results_is_counted_by_what_became_of_it(
    gained_and_lost: ModuleType,
    before: tuple[Any, bool, int],
    after: tuple[Any, bool, int],
    costs: tuple[float, float],
    counted: set[str],
) -> None:
    old = refinement(before[0], converged=before[1], steps=before[2])
    new = refinement(after[0], converged=after[1], steps=after[2])

    counts = gained_and_lost.counted(old, new, costs)

    steps = {gained_and_lost.STEPS_BEFORE: before[2], gained_and_lost.STEPS_NOW: after[2]}
    wanted = {getattr(gained_and_lost, name) for name in counted} | {gained_and_lost.STARTS}
    assert gained_and_lost.STEP_LIMIT == 300
    assert {name for name, number in counts.items() if number and name not in steps} == wanted
    assert {name: counts[name] for name in steps} == steps
    assert all(int(number) == 1 for name, number in counts.items() if name in wanted)


def accounted(
    gained_and_lost: ModuleType,
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    results: tuple[Any, Any],
    is_sampled: bool,
    kinds: dict[float, str] | None = None,
    records: tuple[dict[str, Any], dict[str, Any]] | None = None,
    is_saddle: bool = False,
    is_only_counted: bool = False,
    again: str = "stays",
) -> tuple[Any, list[float], list[Any]]:
    """Account for one start at 1/2 with results made by hand, a judge and a revision too.

    ``kinds`` says what the judge finds beside a result, by its first variable, and nothing
    lower where it does not say. ``again`` says what the module of the revision does where it
    is started again at a point: it stays there not converged, is converged there, ends not
    converged elsewhere, or raises an error. With the account come the first variable of
    every result that the judge was asked of, in order, and the points that the module of
    the revision was started again at.
    """
    kinds = kinds or {}
    asked: list[float] = []
    started_at: list[Any] = []

    def new_ground(_: Any, result: Any, objective_scale: float, seed: int) -> Any:
        assert (objective_scale, seed) == (2.0, 7)
        asked.append(float(result.point[0]))
        kind = kinds.get(float(result.point[0]), gained_and_lost.NOTHING)
        return gained_and_lost.Ground(kind, 0.25, 0.0, 8.0e-15)

    def refined(module: Any, _: Any, point: Any, objective_scale: float) -> Any:
        assert module == "the module of the revision"
        assert objective_scale == 2.0
        started_at.append(np.asarray(point).tolist())
        if again == "raises":
            return "an error"
        end = [0.25] if again == "ends elsewhere" else point
        return refinement(end, converged=again == "is converged there")

    case = gained_and_lost.Posed(
        one_variable(left_results), [(np.array([0.5]), 2.0)], is_saddle, is_only_counted
    )
    monkeypatch.setattr(gained_and_lost, "new_ground", new_ground)
    monkeypatch.setattr(gained_and_lost, "refined", refined)
    monkeypatch.setattr(case.__class__, "scaled", lambda _: "the problem as refine takes it")
    account = gained_and_lost.account_of(
        case,
        "one 7/0",
        case.starts[0],
        results,
        7,
        is_sampled,
        ({}, {}) if records is None else records,
        "the module of the revision",
    )
    return account, asked, started_at


def test_a_result_that_is_the_same_is_judged_once_where_it_is_sampled_and_converged(
    gained_and_lost: ModuleType, left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A result that is the same in every number both times. Where the seed is sampled and
    # the result converged, the judge is asked once, and what it finds counts for the
    # revision and for now alike: a lower point, nothing, or a search that shows nothing,
    # which is counted apart on each side. Where the seed is not sampled, or the result not
    # converged, the judge is not asked.
    script = gained_and_lost
    result = refinement([0.75], message=_active_set.MESSAGE_VERIFIED)
    found = {}
    for kind in (script.LOWER, script.NOTHING, left_results.UNDECIDED, left_results.NO_POINT):
        account, asked, _ = accounted(
            script, left_results, monkeypatch, (result, result), True, {0.75: kind}
        )
        found[kind] = (
            {name for name, number in account.counts.items() if number and "sampled" in name},
            asked,
            account.line,
        )
    unsampled = accounted(script, left_results, monkeypatch, (result, result), False)
    open_result = refinement([0.75], converged=False)
    unconverged = accounted(script, left_results, monkeypatch, (open_result, open_result), True)

    both = {script.SAMPLED_BEFORE, script.SAMPLED_NOW}
    lower = {script.SAMPLED_BEFORE_LOWER, script.SAMPLED_NOW_LOWER}
    unshown = {script.SAMPLED_BEFORE_UNSHOWN, script.SAMPLED_NOW_UNSHOWN}
    assert found[script.LOWER] == (both | lower, [0.75], "")
    assert found[script.NOTHING] == (both, [0.75], "")
    assert found[left_results.UNDECIDED] == (both | unshown, [0.75], "")
    assert found[left_results.NO_POINT] == (both | unshown, [0.75], "")
    for account, asked, _ in (unsampled, unconverged):
        assert asked == []
        assert not any(number for name, number in account.counts.items() if "sampled" in name)
        assert account.line == ""


def falling_three_ways(left_results: ModuleType, centre: Any = None) -> Any:
    """Return the cost ``-u**2 - 4 v**2 + (u + v) / 2 - w`` of three variables, with no constraint.

    From the origin it first rises along ``u``, by 1/16 at ``u = 1/4``, and along ``v``, by
    1/64 at ``v = 1/16``, and it falls from the first along ``w``. It is 1/2 lower at
    ``u = 1``, 1/8 lower at ``v = 1/4``, as high as at the origin at ``v = 1/8``, and 1 lower
    at ``w = 1``. With a centre the variables are counted from it.
    """
    return left_results.QuadraticProblem(
        curvature=np.diag([-2.0, -8.0, 0.0]),
        slope=np.array([0.5, 0.5, -1.0]),
        rates=np.zeros((0, 3)),
        bounds=np.zeros(0),
        bends=np.zeros((0, 3, 3)),
        is_equality=np.zeros(0, dtype=bool),
        centre=None if centre is None else np.array(centre),
    )


@pytest.mark.parametrize(
    ("start", "lower", "fall", "rise"),
    [
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], Fraction(1, 2), Fraction(1, 16)),
        ([0.0, 0.0, 0.0], [0.0, 0.25, 0.0], Fraction(1, 8), Fraction(1, 64)),
        ([0.0, 0.0, 0.0], [0.0, 0.125, 0.0], Fraction(0), Fraction(1, 64)),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Fraction(1), Fraction(0)),
        # Along u and w together the slope is -1/2: the cost falls from the first.
        ([0.0, 0.0, 0.0], [1.0, 0.0, 1.0], Fraction(3, 2), Fraction(0)),
        # From u = 1/8, where the cost is 3/64 and its slope along u is 1/4 and no longer
        # 1/2: it is 1/16 at u = 1/4, which is 1/64 higher, and -1/2 at u = 1.
        ([0.125, 0.0, 0.0], [1.0, 0.0, 0.0], Fraction(35, 64), Fraction(1, 64)),
        # From u = 1/2, past the top, where the slope along u is -1/2.
        ([0.5, 0.0, 0.0], [1.0, 0.0, 0.0], Fraction(1, 2), Fraction(0)),
    ],
)
def test_the_rise_before_a_lower_point_is_that_of_the_cost_along_the_straight_way(
    gained_and_lost: ModuleType,
    left_results: ModuleType,
    start: list[float],
    lower: list[float],
    fall: Fraction,
    rise: Fraction,
) -> None:
    # The cost of `falling_three_ways`, from the origin and from two places beside it, where
    # the second derivatives take part in the slope, and the same counted from a centre with
    # the two points moved by it: the values are those of its docstring and, for the two
    # other places, of the comments beside their cases, to the letter.
    centre = np.array([0.25, 0.5, 0.125])
    plain = falling_three_ways(left_results)
    centred = falling_three_ways(left_results, centre)
    origin, end = np.array(start), np.array(lower)

    assert gained_and_lost.rise_before(plain, origin, end) == (fall, rise)
    assert gained_and_lost.rise_before(centred, centre + origin, centre + end) == (fall, rise)
    assert_allclose(plain.cost(origin) - plain.cost(end), float(fall), rtol=1e-15)


@pytest.mark.parametrize(
    ("found", "counted_as_none", "least"),
    [
        # The lowest point alone, and with a point that is lower by 1/8, which counts or not.
        ([[1.0, 0.0, 0.0]], 0.0, 1 / 16),
        ([[1.0, 0.0, 0.0], [0.0, 0.25, 0.0]], 0.0625, 1 / 64),
        ([[1.0, 0.0, 0.0], [0.0, 0.25, 0.0]], 0.125, 1 / 16),
        # The lowest point counts whatever counts as none, and so does a point as low.
        ([[0.0, 0.25, 0.0], [1.0, 0.0, 0.0]], 4.0, 1 / 16),
        ([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], 4.0, 1 / 16),
        # A point that the cost falls to from the first.
        ([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], 0.0, 0.0),
        # No point that the judge kept.
        ([], 0.0, float("nan")),
    ],
)
def test_the_least_rise_is_over_the_lowest_point_and_those_lower_by_more_than_counts(
    gained_and_lost: ModuleType,
    left_results: ModuleType,
    found: list[list[float]],
    counted_as_none: float,
    least: float,
) -> None:
    script = gained_and_lost
    problem = falling_three_ways(left_results)
    places = tuple(np.array(place) for place in found)
    ground = script.Ground(script.LOWER, 0.0, 0.5, counted_as_none, np.zeros(3), places)

    rise = script.least_rise(problem, ground)

    assert_allclose(rise, least, rtol=0.0, atol=0.0, equal_nan=True)
    # Without the point that the judge measures from there is no way to take.
    assert np.isnan(script.least_rise(problem, ground._replace(measured_from=None)))


@pytest.mark.parametrize(
    ("rise", "told", "is_direct"),
    [
        (2.5e-14, "first rises by 2.5e-14", False),
        (0.0, "is not shown to rise first", True),
        (float("nan"), "is not shown to rise first", True),
    ],
)
def test_a_lower_point_that_the_revision_did_not_have_is_listed_with_the_rise_before_it(
    gained_and_lost: ModuleType,
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    rise: float,
    told: str,
    is_direct: bool,
) -> None:
    # On a sampled seed: a result that is gained, and one that was converged with nothing
    # lower beside it and is converged 2e-7 away, each with a lower point beside its new end.
    # Each is listed with what the cost first rises by on the way to that point, here by a
    # stand-in, and counted, apart where the cost is not shown to rise. A result that had a
    # lower point at the revision too is not, and nor is any on a seed that is not sampled,
    # where the judge is asked only of a result that is lost or moved.
    script = gained_and_lost
    verified = _active_set.MESSAGE_VERIFIED
    before = refinement([0.75], message=verified)
    moved = refinement([0.75 + 2.0e-7], message=verified)
    open_result = refinement([0.75], converged=False)
    lower_now = {0.75 + 2.0e-7: script.LOWER}
    lower_both = lower_now | {0.75: script.LOWER}
    asked_of: list[Any] = []

    def least_rise(problem: Any, ground: Any) -> float:
        asked_of.append((problem.slope.tolist(), ground.kind))
        return rise

    monkeypatch.setattr(script, "least_rise", least_rise)

    gained = accounted(script, left_results, monkeypatch, (open_result, moved), True, lower_now)
    elsewhere = accounted(script, left_results, monkeypatch, (before, moved), True, lower_now)
    as_before = accounted(script, left_results, monkeypatch, (before, moved), True, lower_both)
    unsampled = accounted(script, left_results, monkeypatch, (open_result, moved), False, lower_now)
    judged = accounted(script, left_results, monkeypatch, (before, moved), False, lower_now)

    way = f"one 7/0: {script.NEWLY_LOWER}: on the straight way to it the cost {told}\n"
    assert asked_of == [([1.0], script.LOWER)] * 2
    assert gained[0].line == way
    assert elsewhere[0].line.startswith("one 7/0: moved: ")
    assert elsewhere[0].line.endswith(f"beside the new end: {script.LOWER}\n{way}")
    for account in (gained[0], elsewhere[0]):
        assert account.counts[script.SAMPLED_NEWLY_LOWER] == 1
        assert account.counts[script.SAMPLED_NEWLY_DIRECT] == is_direct
    assert judged[1] == [0.75, 0.75 + 2.0e-7]
    for account in (as_before[0], unsampled[0], judged[0]):
        assert script.NEWLY_LOWER not in account.line
        assert script.SAMPLED_NEWLY_LOWER not in account.counts
        assert script.SAMPLED_NEWLY_DIRECT not in account.counts


@pytest.mark.parametrize("again", ["stays", "is converged there", "ends elsewhere", "raises"])
def test_a_lost_result_is_judged_and_started_again_at_its_new_end_with_the_revision(
    gained_and_lost: ModuleType,
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    again: str,
) -> None:
    # A result that was converged at 3/4 and ends at 5/8, not converged, on a seed that is
    # not sampled. The judge is asked beside the old result, and of nothing else. The module
    # of the revision is started again at the new end. Where it stays there, not converged,
    # the run stopped at something that the revision has too. Where it is converged there,
    # ends elsewhere or raises an error, the result is one to trace.
    stays = again == "stays"
    script = gained_and_lost
    before = refinement([0.75], message=_active_set.MESSAGE_VERIFIED)
    after = refinement([0.625], converged=False, message="why it stopped")

    account, asked, started_at = accounted(
        script, left_results, monkeypatch, (before, after), False, {0.75: script.LOWER}, again=again
    )

    assert asked == [0.75]
    assert started_at == [[0.625]]
    assert account.counts[script.LOST] == account.counts[script.JUDGED] == 1
    assert account.counts[script.GOES_ON] == (not stays)
    assert not any(number for name, number in account.counts.items() if "sampled" in name)
    # The cost of the problem is its variable.
    told = "the cost changes by -1.2e-01, 1.2e-01 away, in 1 and 1 steps"
    from_there = "stays there" if stays else "leaves it: to be traced"
    assert account.line == (
        f"one 7/0: lost: why it stopped; {told}; beside the old result: {script.LOWER}; "
        f"from the new end the module of the revision {from_there}\n"
    )


def test_a_result_that_moved_is_judged_at_both_ends_and_one_that_is_near_at_neither(
    gained_and_lost: ModuleType, left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Converged both times, on a seed that is not sampled: 2e-7 apart, the judge is asked
    # beside each end, and the line says what it found. 5e-8 apart it is not asked. On a
    # sampled seed it is asked beside each end of a result that is near too, since the two
    # are not the same in every number, and beside the one end of a result that is gained.
    script = gained_and_lost
    verified = _active_set.MESSAGE_VERIFIED
    before = refinement([0.75], message=verified)
    moved = refinement([0.75 + 2.0e-7], message=verified)
    near = refinement([0.75 + 5.0e-8], message=verified)
    kinds = {0.75 + 2.0e-7: script.LOWER}

    far = accounted(script, left_results, monkeypatch, (before, moved), False, kinds)
    close = accounted(script, left_results, monkeypatch, (before, near), False)
    sampled = accounted(script, left_results, monkeypatch, (before, near), True)
    open_result = refinement([0.75], converged=False)
    gained = accounted(script, left_results, monkeypatch, (open_result, near), True)

    assert far[1] == [0.75, 0.75 + 2.0e-7]
    assert far[0].line == (
        "one 7/0: moved: the cost changes by +2.0e-07, 2.0e-07 away, in 1 and 1 steps; "
        f"beside the old result: {script.NOTHING}; beside the new end: {script.LOWER}\n"
    )
    assert far[0].counts[script.MOVED] == far[0].counts[script.JUDGED] == 1
    assert close[1] == []
    assert close[0].line == ""
    assert close[0].counts[script.NEAR] == 1
    assert sampled[1] == [0.75, 0.75 + 5.0e-8]
    assert sampled[0].counts[script.SAMPLED_BEFORE] == sampled[0].counts[script.SAMPLED_NOW] == 1
    assert gained[1] == [0.75 + 5.0e-8]
    assert gained[0].counts[script.SAMPLED_BEFORE] == 0
    assert gained[0].counts[script.SAMPLED_NOW] == gained[0].counts[script.GAINED] == 1
    # A result that is gained on a sampled seed is counted as such, with what is beside it,
    # and one that was converged before is not, whatever is beside its new end.
    with_lower = accounted(script, left_results, monkeypatch, (open_result, moved), True, kinds)
    moved_sampled = accounted(script, left_results, monkeypatch, (before, moved), True, kinds)
    assert gained[0].counts[script.SAMPLED_GAINED] == 1
    assert gained[0].counts[script.SAMPLED_GAINED_LOWER] == 0
    assert gained[0].counts[script.SAMPLED_GAINED_UNSHOWN] == 0
    # A search that shows nothing beside a result that is gained is counted apart, and as
    # no lower point.
    unshown = accounted(
        script,
        left_results,
        monkeypatch,
        (open_result, near),
        True,
        {0.75 + 5.0e-8: left_results.UNDECIDED},
    )
    assert unshown[0].counts[script.SAMPLED_GAINED] == 1
    assert unshown[0].counts[script.SAMPLED_GAINED_LOWER] == 0
    assert unshown[0].counts[script.SAMPLED_GAINED_UNSHOWN] == 1
    assert with_lower[0].counts[script.SAMPLED_GAINED] == 1
    assert with_lower[0].counts[script.SAMPLED_GAINED_LOWER] == 1
    assert with_lower[0].counts[script.SAMPLED_GAINED_UNSHOWN] == 0
    assert moved_sampled[0].counts[script.SAMPLED_NOW_LOWER] == 1
    assert moved_sampled[0].counts[script.SAMPLED_GAINED] == 0
    assert moved_sampled[0].counts[script.SAMPLED_GAINED_LOWER] == 0
    # Nor is a search that shows nothing beside its new end counted among the gained.
    moved_unshown = accounted(
        script,
        left_results,
        monkeypatch,
        (before, moved),
        True,
        {0.75 + 2.0e-7: left_results.UNDECIDED},
    )
    assert moved_unshown[0].counts[script.SAMPLED_NOW_UNSHOWN] == 1
    assert moved_unshown[0].counts[script.SAMPLED_GAINED_UNSHOWN] == 0
    assert all(started == [] for _, _, started in (far, close, sampled, gained, with_lower))


@pytest.mark.parametrize(
    ("is_saddle", "is_only_counted", "point", "converged", "fails"),
    [
        (True, False, 0.5, True, True),
        # A saddle that is only counted, one that is left, one that is not verified, and a
        # start that is no saddle.
        (True, True, 0.5, True, False),
        (True, False, 0.75, True, False),
        (True, False, 0.5, False, False),
        (False, False, 0.5, True, False),
    ],
)
def test_a_saddle_that_is_verified_at_its_start_fails(
    gained_and_lost: ModuleType,
    left_results: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    is_saddle: bool,
    is_only_counted: bool,
    point: float,
    converged: bool,
    fails: bool,
) -> None:
    script = gained_and_lost
    result = refinement([point], converged=converged)

    account, asked, _ = accounted(
        script,
        left_results,
        monkeypatch,
        (result, result),
        False,
        is_saddle=is_saddle,
        is_only_counted=is_only_counted,
    )

    assert account.counts.get(script.SADDLES, 0) == fails
    assert account.line == (f"one 7/0: FAILS: {script.SADDLES}\n" if fails else "")
    assert asked == []


def test_what_the_judge_found_beside_a_result_is_read_again_for_the_same_result_alone(
    gained_and_lost: ModuleType, left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A lost result, judged beside its old end. The record that the first run leaves is given
    # to a second: for the same result of the revision the judge is not asked again, and
    # what it found is read. For another result of the revision, or another state of the
    # judge, it is asked.
    script = gained_and_lost
    verified = _active_set.MESSAGE_VERIFIED
    before = refinement([0.75], message=verified)
    other = refinement([0.75], message=verified, steps=2)
    after = refinement([0.625], converged=False)
    first: dict[str, Any] = {}
    kinds = {0.75: script.LOWER}

    made = accounted(script, left_results, monkeypatch, (before, after), False, kinds, ({}, first))
    second: dict[str, Any] = {}
    read = accounted(
        script, left_results, monkeypatch, (before, after), False, None, (first, second)
    )
    again = accounted(script, left_results, monkeypatch, (other, after), False, None, (first, {}))
    monkeypatch.setattr(script, "JUDGE_STATE", "another state of the judge")
    anew = accounted(script, left_results, monkeypatch, (before, after), False, None, (first, {}))

    assert made[1] == [0.75]
    assert set(first) == {"old"}
    assert read[1] == []
    assert read[0].line == made[0].line
    assert script.LOWER in read[0].line
    assert second == first
    assert again[1] == [0.75]
    assert anew[1] == [0.75]


def test_every_start_of_a_seed_is_accounted_for_with_the_result_of_the_revision_kept(
    gained_and_lost: ModuleType, left_results: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A seed with four starts. From the first both modules raise an error, from the second
    # the module that is checked out alone, which fails, and from the third that of the
    # revision alone, whose result of now is counted with nothing to compare it with. The
    # fourth has a result both times. The result of the revision is read from a record that
    # has the mark of the start, and made where the record has another mark.
    script = gained_and_lost
    verified = _active_set.MESSAGE_VERIFIED
    starts = [(np.array([value]), 1.0) for value in (0.1, 0.2, 0.3, 0.4)]
    case = script.Posed(one_variable(left_results), starts, False)
    monkeypatch.setattr(case.__class__, "scaled", lambda _: "the problem")
    monkeypatch.setattr(script, "posed_for_leaving", lambda *_: case)
    monkeypatch.setattr(script, "load", lambda name: f"the module of {name}")
    refined_with: list[tuple[Any, float]] = []
    now = {0.1: "an error", 0.2: "an error of now", 0.3: refinement([0.3], message=verified)}
    then = {0.1: "an error", 0.3: "an error of then"}

    def refined(module: Any, _: Any, point: Any, __: float) -> Any:
        start = float(point[0])
        refined_with.append((module, start))
        given = then if module == "the module of git:a revision" else now
        return given.get(start, refinement([start], message=verified))

    monkeypatch.setattr(script, "refined", refined)
    of_another = {"posed": "the mark of another start", "before": {"raised": "an error of it"}}
    kept = [{"posed": script.posed_mark(case, 0), "before": {"raised": "an error"}}, of_another]

    accounts, records = script.sorted_seed(("a revision", "one", 7, False, kept))

    revision = "the module of git:a revision"
    assert [module == revision for module, _ in refined_with] == [False, True, False] + [
        True,
        False,
    ] * 2
    assert [start for _, start in refined_with] == [0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 0.4]
    assert [account.counts for account in accounts[:3]] == [
        {script.STARTS: 1, script.RAISED_BOTH: 1},
        {script.STARTS: 1, script.RAISED_NOW: 1},
        {script.STARTS: 1, script.RAISED_BEFORE: 1, script.NOW: True},
    ]
    assert accounts[1].line == f"one 7/1: FAILS: {script.RAISED_NOW}: an error of now\n"
    assert accounts[0].line == accounts[2].line == accounts[3].line == ""
    assert accounts[3].counts[script.SAME] == accounts[3].counts[script.BEFORE] == 1
    assert [record["posed"] for record in records] == [
        script.posed_mark(case, index) for index in range(4)
    ]
    assert records[0]["before"] == {"raised": "an error"}
    assert records[3]["before"]["point"] == [0.4]


def test_the_seeds_that_are_sampled_are_the_first_of_a_run(
    gained_and_lost: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A hundred seeds of each of the four families of issue 101 and twenty of any other.
    # A run asks every seed in turn, says which are sampled, keeps the record of each, and
    # adds up what they give. A second run reads what the first kept.
    script = gained_and_lost
    asked: list[tuple[int, bool, list[Any]]] = []

    def sorted_seed(arguments: tuple[Any, ...]) -> Any:
        revision, family, seed, is_sampled, kept = arguments
        assert (revision, family) == ("a revision", "tangled")
        asked.append((seed, is_sampled, kept))
        line = "a line\n" if seed == 30 else ""
        return [script.Account({script.STARTS: 1, script.LOST: seed == 30}, line)], [{"seed": seed}]

    monkeypatch.setattr(script, "Pool", InThisProcess)
    monkeypatch.setattr(script, "sorted_seed", sorted_seed)
    monkeypatch.setattr(script, "folder_of", lambda _, name: tmp_path / name)

    counts, folder = script.counted_family("a revision", "tangled", 10, 35)
    script.counted_family("a revision", "tangled", 10, 12)

    assert [script.sampled_seeds(family) for family in ("plain", "box", "saddle", "two")] == [
        100
    ] * 4
    assert [script.sampled_seeds(family) for family in ("tangled", "shared", "bent")] == [20] * 3
    assert folder == tmp_path / "gained_and_lost" / "tangled"
    assert [(seed, is_sampled) for seed, is_sampled, _ in asked[:25]] == [
        (seed, seed < 30) for seed in range(10, 35)
    ]
    assert all(kept == [] for _, _, kept in asked[:25])
    assert [kept for _, _, kept in asked[25:]] == [[{"seed": 10}], [{"seed": 11}]]
    assert counts == {script.STARTS: 25, script.LOST: 1}


TABLE_OF_THE_BATTERIES = (
    "| Job | Calls | converged before, not after | converged only after | "
    "converged both, at the same point | of which in another number of iterations | "
    "converged both, at another point | converged neither, with the same message | "
    "converged neither, with another message | raised the second time | "
    "the same in every number |\n"
    "| curved | 40 | 1 | 2 | 20 | 3 | 4 | 5 | 6 | 2 | 9 |\n"
    "| all | 100 | 3 | 7 | 60 | 5 | 11 | 9 | 8 | 2 | 50 |\n"
    "curved call 3: converged before, not after\n"
)


def output_of(script: ModuleType, family: str, counts: dict[str, int]) -> str:
    """Return the output of a run of a family as far as the total reads it."""
    header = f"{family}, seeds 0 to 9, against a revision:"
    return f"a line\n{header}\n{script.COUNTS}{json.dumps(counts)}\n"


def test_the_counts_of_the_cases_are_added_up_group_by_group(
    gained_and_lost: ModuleType,
) -> None:
    # Three outputs of the script, each with its header and its line of counts, and the
    # table of the batteries. An output is counted with the four families of issue 101 or
    # with the older ones by the family that its header names, and the table apart. Of its
    # last row the calls are the starts, those converged before and not after are lost,
    # those converged only after are gained, and those converged both times, at the same
    # point or at another, were converged and are.
    script = gained_and_lost
    box = output_of(script, "box", {script.STARTS: 10, script.LOST: 1})
    saddle = output_of(script, "saddle", {script.STARTS: 4, script.LOST: 2})
    tangled = output_of(script, "tangled", {script.STARTS: 5, script.GAINED: 2})

    of_the_batteries = script.battery_counts(TABLE_OF_THE_BATTERIES)
    totals = script.total_of([box, tangled, TABLE_OF_THE_BATTERIES, saddle])

    assert of_the_batteries == {
        script.STARTS: 100,
        script.BEFORE: 3 + 60 + 11,
        script.NOW: 7 + 60 + 11,
        script.LOST: 3,
        script.GAINED: 7,
    }
    assert totals == {
        script.FOUR: {script.STARTS: 14, script.LOST: 3},
        script.OLDER: {script.STARTS: 5, script.GAINED: 2},
        script.BATTERIES: of_the_batteries,
    }
    assert [script.group_of(output_of(script, family, {})) for family in ("plain", "two")] == [
        script.FOUR
    ] * 2
    assert script.group_of(output_of(script, "mixed", {})) == script.OLDER
    with pytest.raises(SystemExit, match="the family 'bent' is in no group of the bar"):
        script.total_of([output_of(script, "bent", {})])
    with pytest.raises(SystemExit, match="2 lines of one output give its counts"):
        script.total_of([box + tangled])
    # An output that is given twice would be counted twice.
    with pytest.raises(SystemExit, match="two outputs are of box"):
        script.total_of([box, tangled, box])
    with pytest.raises(SystemExit, match="two outputs are of the batteries"):
        script.total_of([TABLE_OF_THE_BATTERIES, box, TABLE_OF_THE_BATTERIES])
    with pytest.raises(SystemExit, match="0 rows of a table add up the calls"):
        script.total_of(["an output with neither\n"])
    another_row = "| all | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 |\n"
    with pytest.raises(SystemExit, match="2 rows of a table add up the calls"):
        script.total_of([TABLE_OF_THE_BATTERIES + another_row])


# What three groups of outputs add up to, by the names of the counts in the script: 400
# results were converged, of which 2 may be lost with 20 gained. In each group of families 1
# of 10 sampled results that were converged had a lower point, and 3 of the 30 that are gained
# in the first, and none of the 5 in the second, have one.
TOTALS_OF_A_BAR = {
    "FOUR": {
        "BEFORE": 100,
        "LOST": 1,
        "GAINED": 15,
        "SAMPLED_BEFORE": 10,
        "SAMPLED_BEFORE_LOWER": 1,
        "SAMPLED_GAINED": 30,
        "SAMPLED_GAINED_LOWER": 3,
    },
    "OLDER": {
        "BEFORE": 200,
        "LOST": 1,
        "GAINED": 3,
        "SAMPLED_BEFORE": 10,
        "SAMPLED_BEFORE_LOWER": 1,
        "SAMPLED_GAINED": 5,
    },
    "BATTERIES": {"BEFORE": 100, "GAINED": 2},
}


NAN = float("nan")
INFINITE = float("inf")


@pytest.mark.parametrize(
    ("old_ends", "new_ends", "others", "counted"),
    [
        # The same ends, ``nan`` for ``nan`` and an infinite end for an infinite one.
        ([[1.0, 2.0], [NAN, INFINITE]], [[1.0, 2.0], [NAN, INFINITE]], {}, {}),
        # Two ends that were not known are numbers, one of them infinite.
        ([[NAN, NAN], [0.0, 3.0]], [[1.0, INFINITE], [0.0, 3.0]], {}, {"ENDS_FOUND": 2}),
        # Three ends that were numbers are not known.
        ([[1.0, 2.0], [0.0, INFINITE]], [[NAN, NAN], [0.0, NAN]], {}, {"ENDS_UNKNOWN": 3}),
        # An end that is another number by its last digit, and one that was infinite.
        (
            [[1.0, 2.0], [0.0, INFINITE]],
            [[1.0, 2.0 + 2.0**-51], [0.0, 3.0]],
            {},
            {"ENDS_OTHER": 2},
        ),
        # One of each.
        (
            [[1.0, NAN], [0.0, 3.0]],
            [[2.0, 5.0], [NAN, 3.0]],
            {},
            {"ENDS_FOUND": 1, "ENDS_UNKNOWN": 1, "ENDS_OTHER": 1},
        ),
        # Other multipliers with the same ends.
        (
            [[1.0, 2.0], [0.0, 3.0]],
            [[1.0, 2.0], [0.0, 3.0]],
            {"multipliers": (1.5, 1.0)},
            {"MULTIPLIERS_OTHER": 1},
        ),
        # Another point by the last digit of a variable, or a result that is not converged
        # one of the two times: nothing is compared.
        ([[1.0, 2.0], [0.0, 3.0]], [[NAN, 7.0], [0.0, 3.0]], {"point": (0.5, 0.25 + 2.0**-54)}, {}),
        ([[1.0, 2.0], [0.0, 3.0]], [[NAN, 7.0], [0.0, 3.0]], {"converged": False}, {}),
    ],
)
def test_the_ends_of_the_ranges_are_compared_where_a_result_stayed_at_its_point(
    gained_and_lost: ModuleType,
    old_ends: list[list[float]],
    new_ends: list[list[float]],
    others: dict[str, Any],
    counted: dict[str, int],
) -> None:
    script = gained_and_lost
    before = replace(
        refinement((0.5, 0.25), multipliers=(1.0, 1.0)), multiplier_ranges=np.array(old_ends)
    )
    after = replace(
        refinement(
            others.get("point", (0.5, 0.25)),
            multipliers=others.get("multipliers", (1.0, 1.0)),
            converged=others.get("converged", True),
        ),
        multiplier_ranges=np.array(new_ends),
    )

    counts = script.ends_counted(before, after)
    the_other_way = script.ends_counted(after, before)

    names = ("ENDS_FOUND", "ENDS_UNKNOWN", "ENDS_OTHER", "MULTIPLIERS_OTHER")
    assert counts == {getattr(script, name): counted.get(name, 0) for name in names}
    # Compared the other way round, what was found is what is no longer known.
    turned = {"ENDS_FOUND": "ENDS_UNKNOWN", "ENDS_UNKNOWN": "ENDS_FOUND"}
    assert the_other_way == {
        getattr(script, turned.get(name, name)): counted.get(name, 0) for name in names
    }
    # The counts of a pair have them, with the rest.
    assert script.counted(before, after, (1.0, 1.0)).items() >= counts.items()


def named_totals(script: ModuleType, changed: dict[tuple[str, str], int]) -> dict[str, Any]:
    """Return `TOTALS_OF_A_BAR` under the names of the script, with some counts changed."""
    totals = {}
    for group, counts in TOTALS_OF_A_BAR.items():
        of_group = counts | {
            name: number for (where, name), number in changed.items() if where == group
        }
        totals[getattr(script, group)] = collections.Counter(
            {getattr(script, name): number for name, number in of_group.items()}
        )
    return totals


@pytest.mark.parametrize(
    ("changed", "met"),
    [
        ({}, [True] * 7),
        # Lost: three of 400, in whichever group, or two of 399.
        ({("FOUR", "LOST"): 2, ("BATTERIES", "GAINED"): 12}, [False] + [True] * 6),
        ({("BATTERIES", "LOST"): 1, ("BATTERIES", "GAINED"): 12}, [False] + [True] * 6),
        ({("OLDER", "BEFORE"): 199}, [False] + [True] * 6),
        # Gained: 19 for two that are lost.
        ({("BATTERIES", "GAINED"): 1}, [True, False, True, True, True, True, True]),
        # The share, in each group apart: 4 of 30 gained against 1 of 10, then 1 of 5 against
        # 1 of 10, and 3 of 30 against none of 10.
        ({("FOUR", "SAMPLED_GAINED_LOWER"): 4}, [True, True, False, True, True, True, True]),
        ({("OLDER", "SAMPLED_GAINED_LOWER"): 1}, [True, True, True, False, True, True, True]),
        ({("FOUR", "SAMPLED_BEFORE_LOWER"): 0}, [True, True, False, True, True, True, True]),
        ({("FOUR", "SAMPLED_GAINED"): 29}, [True, True, False, True, True, True, True]),
        ({("FOUR", "SAMPLED_GAINED"): 31}, [True] * 7),
        # What is converged now, gained or not, decides nothing of it.
        ({("OLDER", "SAMPLED_NOW"): 20, ("OLDER", "SAMPLED_NOW_LOWER"): 9}, [True] * 7),
        ({("OLDER", "SADDLES"): 1}, [True, True, True, True, False, True, True]),
        ({("FOUR", "RAISED_NOW"): 1}, [True, True, True, True, True, False, True]),
        # An end of a range that was a number and is another number, in whichever group. One
        # that was not known and is a number, or the other way round, decides nothing.
        ({("OLDER", "ENDS_OTHER"): 1}, [True] * 6 + [False]),
        ({("FOUR", "ENDS_FOUND"): 5, ("OLDER", "ENDS_UNKNOWN"): 3}, [True] * 7),
        # Nothing lost: nothing has to be gained.
        (
            {
                ("FOUR", "LOST"): 0,
                ("OLDER", "LOST"): 0,
                ("FOUR", "GAINED"): 0,
                ("OLDER", "GAINED"): 0,
                ("BATTERIES", "GAINED"): 0,
            },
            [True] * 7,
        ),
    ],
)
def test_the_lines_of_the_bar_are_decided_by_the_counts(
    gained_and_lost: ModuleType, changed: dict[tuple[str, str], int], met: list[bool]
) -> None:
    script = gained_and_lost
    totals = named_totals(script, changed)

    lines = script.lines_met(totals)

    counts: collections.Counter[str] = sum(totals.values(), collections.Counter())
    lost, before, gained = counts[script.LOST], counts[script.BEFORE], counts[script.GAINED]
    assert script.CONVERGED_FOR_A_LOSS == 200
    assert script.GAINED_FOR_A_LOSS == 10
    assert [is_met for _, is_met in lines] == met
    assert lines[0][0] == (
        f"{lost} of the {before} results that were converged are lost, of which the bar "
        f"allows {before // 200}"
    )
    assert lines[1][0] == f"{gained} are gained, and the bar asks for {10 * lost}"
    assert lines[2][0].startswith(f"in {script.FOUR}, ")
    assert lines[3][0].startswith(f"in {script.OLDER}, ")
    assert lines[6][0] == (
        f"{counts[script.ENDS_OTHER]} ends of ranges that were numbers are other numbers at "
        "the same point"
    )
    # A group that no output is of has no share, and its line is met.
    assert [is_met for _, is_met in script.lines_met({})] == [True] * 7


def test_the_share_among_all_that_are_converged_is_reported_and_is_no_line(
    gained_and_lost: ModuleType,
) -> None:
    # Of all the sampled results that are converged now, 9 of 20 have a lower point in the
    # older families, where 1 of 10 that were converged had one: more, by results that were
    # converged and are converged elsewhere, since none that is gained has one. That is
    # reported, for each group and for both, and no line of the bar is asked of it. With
    # it is reported how many results have a lower point now where the result of the
    # revision had none, 8 in the older families and 3 in the four, and for how many of
    # those the cost is not shown to rise first on the straight way to it, 2 and none.
    script = gained_and_lost
    changed = {
        ("OLDER", "SAMPLED_NOW"): 20,
        ("OLDER", "SAMPLED_NOW_LOWER"): 9,
        ("OLDER", "SAMPLED_NEWLY_LOWER"): 8,
        ("OLDER", "SAMPLED_NEWLY_DIRECT"): 2,
        ("FOUR", "SAMPLED_NOW"): 40,
        ("FOUR", "SAMPLED_NOW_LOWER"): 4,
        ("FOUR", "SAMPLED_NEWLY_LOWER"): 3,
    }
    totals = named_totals(script, changed)

    lines = script.reported(totals)

    assert all(is_met for _, is_met in script.lines_met(totals))
    start = "of all the sampled results that are converged now, "
    newly = "have one now where the result of the revision had none, and for"
    end = "of them the cost is not shown to rise first on the straight way to it\n"
    assert lines == [
        f"reported, in {script.FOUR}: {start}4 of 40 have a lower point within 1e-4, and of "
        f"those converged at the revision 1 of 10; 3 {newly} 0 {end}",
        f"reported, in {script.OLDER}: {start}9 of 20 have a lower point within 1e-4, and of "
        f"those converged at the revision 1 of 10; 8 {newly} 2 {end}",
        f"reported, in both: {start}13 of 60 have a lower point within 1e-4, and of those "
        f"converged at the revision 2 of 20; 11 {newly} 2 {end}",
    ]
    assert len(script.reported({})) == 3


@pytest.mark.parametrize("lost", [1, 2])
def test_the_total_of_a_bar_says_whether_its_lines_are_met_and_fails_where_one_is_not(
    gained_and_lost: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    lost: int,
) -> None:
    # Two outputs, with 300 results that were converged between them: one may be lost.
    script = gained_and_lost
    counts = [
        {script.BEFORE: 200, script.LOST: lost, script.GAINED: 30, script.GOES_ON: 1},
        {script.BEFORE: 100, script.STARTS: 150},
    ]
    paths = []
    for family, of_one in zip(("box", "tangled"), counts, strict=True):
        paths.append(tmp_path / f"{family}.log")
        paths[-1].write_text(output_of(script, family, of_one))

    if lost == 1:
        script.total([str(path) for path in paths])
    else:
        with pytest.raises(SystemExit):
            script.total([str(path) for path in paths])

    printed = capsys.readouterr().out
    assert printed.startswith("counted, 2 outputs: box, tangled\n")
    assert f"      300  {script.BEFORE}\n" in printed
    assert printed.count("FAILS: ") == (lost == 2)
    assert f"{'met' if lost == 1 else 'FAILS'}: {lost} of the 300 results" in printed
    assert printed.count("reported, in ") == 3
    assert printed.endswith(
        "1 lost results are to be traced by hand: the module of the revision leaves their new end\n"
    )


@pytest.mark.parametrize("failing", [None, "SADDLES", "RAISED_NOW"])
def test_a_run_of_a_family_ends_in_the_line_that_the_total_reads(
    gained_and_lost: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failing: str | None,
) -> None:
    # A run prints its counts and one line of them that `total_of` reads back. It fails for
    # a saddle that is verified at its start and for a start that raises now alone, and for
    # nothing else: a lost result fails no run.
    script = gained_and_lost
    given = {script.STARTS: 4, script.LOST: 1}
    if failing is not None:
        given[getattr(script, failing)] = 1
    loaded: list[str] = []
    monkeypatch.setattr(script, "load", loaded.append)
    monkeypatch.setattr(
        script,
        "counted_family",
        lambda *_: (collections.Counter(given), Path("a/b/c/d/e/f")),
    )
    monkeypatch.setattr(sys, "argv", ["the script", "a revision", "tangled", "10", "14"])

    if failing is None:
        script.main()
    else:
        with pytest.raises(SystemExit):
            script.main()

    printed = capsys.readouterr().out
    assert loaded == ["git:a revision"]
    assert printed.startswith("tangled, seeds 10 to 13, against a revision:\nkept in b/c/d/e/f\n")
    assert script.total_of([printed]) == {script.OLDER: given}
    monkeypatch.setattr(sys, "argv", ["the script", "a revision", "no such family", "10", "14"])
    with pytest.raises(SystemExit, match="no family 'no such family'"):
        script.main()
