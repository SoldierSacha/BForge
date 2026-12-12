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
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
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
