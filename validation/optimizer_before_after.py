r"""Run the batteries of the optimizer with every call made two ways, and tabulate the pairs.

Section 13.2 of ``docs/validation.md`` compares two shares of the iteration limit, and
section 13.5 two versions of the refinement. Run it from the root of the repository::

    uv run python -W ignore validation/optimizer_before_after.py all refinement:d42627c
    uv run python -W ignore validation/optimizer_before_after.py table refinement:d42627c

A comparison is one of:

``half_share``
    Each call of ``optimize`` is made with SLSQP given the whole iteration limit, as on
    commit ``887ab08``, and again with ``max(1, iteration_limit // 2)``. It needs
    ``bforge`` as it was on that commit, which no longer has the whole share::

        mkdir -p output/bforge_887ab08
        git archive 887ab08 src | tar -x -C output/bforge_887ab08
        PYTHONPATH=output/bforge_887ab08/src uv run python -W ignore \
            validation/optimizer_before_after.py all half_share

``refinement:`` and a revision
    Each call of ``refine``, from ``optimize`` or from a battery of the refinement
    itself, is made with ``src/bforge/_active_set.py`` as it was at that revision and
    again with the module that is checked out.

``package:`` and a revision
    Each call of ``optimize`` is made with the package ``bforge`` as it was at that
    revision, which ``git archive`` writes below ``output/optimizer_before_after/``,
    and again with the package that is checked out::

        uv run python -W ignore validation/optimizer_before_after.py all package:a6ce0d4
        uv run python -W ignore validation/optimizer_before_after.py table package:a6ce0d4

``derivatives:`` and a revision
    Each call of ``optimize`` is made with the package as it was at that revision and
    again with the package that is checked out, each in a copy below
    ``output/optimizer_before_after/`` in which the line of ``optimize`` that chooses
    how the second derivatives are taken by the number of variables is replaced, so
    that they are taken forward over reverse whatever that number. The batteries have
    at most 12 variables, and the two packages differ in how they take the second
    derivatives beyond 32: this is how the batteries meet the difference. After them
    it runs ``optimizer_coil_size.py`` three times, one after the other, which has more
    than 32 variables as it is. Each line keeps what the refinement decided as well:
    its steps, its working sets, and the point, the multipliers and their ranges in
    scaled variables. ``table`` then counts the calls whose decisions are the same and
    whose numbers agree within the tolerances of section 13.6 of
    ``docs/validation.md``, and fails if any call is not among them::

        uv run python -W ignore validation/optimizer_before_after.py all derivatives:89c05e2
        uv run python -W ignore validation/optimizer_before_after.py table derivatives:89c05e2

The battery is handed the first result, so that it draws the problems it always drew
whatever the second. ``run`` runs one job of `JOBS`. Both results of every call go to
``output/optimizer_before_after/<comparison>/<job>.calls.jsonl``, one line of JSON per
call, and a last line ``{"finished": true}`` once the battery has returned. ``all`` runs
every job that makes calls of that kind, six at a time, each with its output in
``<job>.log`` beside its calls, and fails if any of them exits with an error. ``table``
counts the pairs of each job whose battery finished, and fails naming the jobs whose
battery did not: an error cut those short, and their calls are not counted. Its last
column counts the pairs whose two results are the same in every number: the point, the
multipliers, the number of iterations and the message.
"""

import collections
import importlib
import json
import runpy
import shutil
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

import bforge
from bforge import _active_set, optimization

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output" / "optimizer_before_after"
PARALLEL_JOBS = 6
# Two converged results are at the same point if no variable differs by more than this
# fraction of the distance between its limits.
SAME_POINT = 1.0e-6
# The last line of the calls of a job whose battery returned.
FINISHED = {"finished": True}
# Each job: its name, the script, its arguments, and whether it calls ``optimize``.
JOBS = [
    ("smooth_a", "optimizer_assemblies.py", ["100", "350", "smooth"], True),
    ("smooth_b", "optimizer_assemblies.py", ["2000", "2150", "smooth"], True),
    ("poly_a", "optimizer_assemblies.py", ["1000", "1150", "polynomial"], True),
    ("poly_b", "optimizer_assemblies.py", ["2050", "2200", "polynomial"], True),
    ("poly_c", "optimizer_assemblies.py", ["5000", "5150", "polynomial"], True),
    ("generic", "optimizer_generic.py", ["generic", "3", "240"], True),
    ("steep", "optimizer_generic.py", ["steep", "3", "200"], True),
    ("e2e", "optimizer_end_to_end.py", ["3", "100"], True),
    ("st_convex", "optimizer_stress.py", ["convex", "0", "150"], True),
    ("st_nonconvex", "optimizer_stress.py", ["nonconvex", "0", "150"], True),
    ("st_degenerate", "optimizer_stress.py", ["degenerate", "0", "150"], True),
    ("st_large", "optimizer_stress.py", ["large", "0", "150"], True),
    ("curved", "optimizer_degenerate_starts.py", ["curved"], False),
    ("mixed", "optimizer_degenerate_starts.py", ["mixed"], False),
]
# The runs of ``optimizer_coil_size.py`` of the ``derivatives`` comparison, each with
# more than 32 variables: 60, 63 and 128.
COIL_JOBS = [
    ("coils_60", "optimizer_coil_size.py", ["3", "3", "48", "12", "800", "held"], True),
    ("coils_63", "optimizer_coil_size.py", ["3", "3", "48", "12", "800", "free"], True),
    ("coils_128", "optimizer_coil_size.py", ["4", "5", "64", "16", "3000", "held"], True),
]
# The line of ``optimize`` that chooses how the second derivatives are taken, and what
# the ``derivatives`` comparison puts in its place.
MODE_LINE = "    is_forward = point.size <= _FORWARD_VARIABLE_LIMIT\n"
ALWAYS_REVERSE = "    is_forward = False\n"
# The tolerances of the ``derivatives`` comparison, in the scaled variables of
# ``optimize``: on a coordinate of the point, and on a multiplier or an end of its
# range, over the larger of the two magnitudes and absolute.
COORDINATE_TOLERANCE = 1.0e-9
MULTIPLIER_RELATIVE_TOLERANCE = 1.0e-9
MULTIPLIER_ABSOLUTE_TOLERANCE = 1.0e-12
DECISIONS = ["converged", "message", "iterations", "steps", "working_sets"]
KINDS = [
    "converged before, not after",
    "converged only after",
    "converged both, at the same point",
    "  of which in another number of iterations",
    "converged both, at another point",
    "converged neither, with the same message",
    "converged neither, with another message",
    "raised the second time",
    "the same in every number",
]


def output_folder(comparison: str) -> Path:
    """Return the folder of the lines of a comparison."""
    return OUTPUT / comparison.replace(":", "_")


def _optimize_summary(
    result: bforge.OptimizationResult, minimize: str, names: list[str]
) -> dict[str, Any]:
    """Return what the table needs of a result of ``optimize``."""
    return {
        "converged": bool(result.converged),
        "message": result.message,
        "iterations": int(result.iteration_count),
        "cost": float(result.values[minimize]),
        "values": [float(result.values[name]) for name in names],
        "multipliers": [float(multiplier) for multiplier in result.multipliers],
    }


def _refinement_summary(result: _active_set.Refinement) -> dict[str, Any]:
    """Return what the table needs of a result of ``refine``."""
    return {
        "converged": bool(result.converged),
        "message": result.message,
        "iterations": int(result.step_count),
        "values": [float(value) for value in np.asarray(result.point)],
        "multipliers": [float(value) for value in np.asarray(result.multipliers)],
    }


def _half_share(handle: Any) -> None:
    """Make every call of ``optimize`` with the whole share of SLSQP, then with half."""
    if "iteration_limit // 2" in Path(optimization.__file__).read_text():
        raise SystemExit("half_share needs bforge as on commit 887ab08: see the docstring")
    original_optimize, original_run = optimization.optimize, optimization._run
    state = {"split": False, "calls": 0}

    def run(problem: Any, point: Any, objective_scale: float, iteration_limit: int) -> Any:
        limit = max(1, iteration_limit // 2) if state["split"] else iteration_limit
        return original_run(problem, point, objective_scale, limit)

    def both(assembly: Any, minimize: str, variables: Any, **options: Any) -> Any:
        names = list(variables)
        before = original_optimize(assembly, minimize, variables, **options)
        state["split"] = True
        try:
            after = _optimize_summary(
                original_optimize(assembly, minimize, variables, **options), minimize, names
            )
        except Exception as error:  # the second call must not stop the battery
            after = {"raised": repr(error)[:300]}
        finally:
            state["split"] = False
        record = {
            "call": state["calls"],
            "limits": [[float(low), float(high)] for low, high in variables.values()],
            "iteration_limit": options.get("iteration_limit"),
            "before": _optimize_summary(before, minimize, names),
            "after": after,
        }
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        state["calls"] += 1
        return before

    optimization._run = run
    optimization.optimize = both
    bforge.optimize = both


def package_at(revision: str) -> ModuleType:
    """Import ``bforge.optimization`` as it was at a revision, beside the package checked out.

    The package of the revision is written below `OUTPUT` once. It is imported under its
    own name, ``bforge``, with the modules of the package that is checked out set aside,
    and those are put back before this returns: the functions of the module returned keep
    to the modules of their revision, and every later import finds the package checked out.
    """
    folder = OUTPUT / f"bforge_{revision}"
    if not (folder / "src" / "bforge").is_dir():
        _write_revision(revision, folder)
    return _import_package(folder)


def _write_revision(revision: str, folder: Path) -> None:
    """Write ``src/bforge`` as it was at a revision below a folder."""
    folder.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "archive", revision, "src/bforge"], cwd=ROOT, check=True, capture_output=True
    ).stdout
    subprocess.run(["tar", "-x", "-C", str(folder)], input=archive, check=True)


def _import_package(folder: Path) -> ModuleType:
    """Import ``bforge.optimization`` from below a folder, beside the package checked out."""

    def of_the_package() -> list[str]:
        return [name for name in sys.modules if name == "bforge" or name.startswith("bforge.")]

    source = str(folder / "src")
    checked_out = {name: sys.modules.pop(name) for name in of_the_package()}
    sys.path.insert(0, source)
    try:
        return importlib.import_module("bforge.optimization")
    finally:
        sys.path.remove(source)
        for name in of_the_package():
            del sys.modules[name]
        sys.modules.update(checked_out)


def _package(handle: Any, revision: str) -> None:
    """Make every call of ``optimize`` with the package of a revision, then with the current one."""
    before_optimize = package_at(revision).optimize
    after_optimize = optimization.optimize
    calls = {"count": 0}

    def both(assembly: Any, minimize: str, variables: Any, **options: Any) -> Any:
        names = list(variables)
        before = before_optimize(assembly, minimize, variables, **options)
        try:
            after = _optimize_summary(
                after_optimize(assembly, minimize, variables, **options), minimize, names
            )
        except Exception as error:  # the second call must not stop the battery
            after = {"raised": repr(error)[:300]}
        record = {
            "call": calls["count"],
            "limits": [[float(low), float(high)] for low, high in variables.values()],
            "iteration_limit": options.get("iteration_limit"),
            "before": _optimize_summary(before, minimize, names),
            "after": after,
        }
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        calls["count"] += 1
        return before

    optimization.optimize = both
    bforge.optimize = both


def reverse_folders(revision: str) -> tuple[Path, Path]:
    """Return the folders of the two packages of the ``derivatives`` comparison."""
    return OUTPUT / f"bforge_{revision}_reverse", OUTPUT / "bforge_checked_out_reverse"


def write_reverse_packages(revision: str) -> None:
    """Write the package of a revision and the one checked out, each always in reverse.

    Each is written anew, so that the second follows the working tree. The line that
    chooses the mode must be found once in each, or this stops.
    """
    of_the_revision, checked_out = reverse_folders(revision)
    for folder in (of_the_revision, checked_out):
        shutil.rmtree(folder, ignore_errors=True)
    _write_revision(revision, of_the_revision)
    shutil.copytree(
        ROOT / "src" / "bforge",
        checked_out / "src" / "bforge",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for folder in (of_the_revision, checked_out):
        module = folder / "src" / "bforge" / "optimization.py"
        source = module.read_text()
        if source.count(MODE_LINE) != 1:
            raise SystemExit(f"the line that chooses the mode is not found once in {module}")
        module.write_text(source.replace(MODE_LINE, ALWAYS_REVERSE))


def _watch(module: ModuleType) -> dict[str, Any]:
    """Keep what the refinement of a package decides in each call of its ``optimize``."""
    kept: dict[str, Any] = {"refinement": None, "working_sets": []}
    of_the_refinement = module.refine.__globals__
    find_working_set, refine = of_the_refinement["_working_set"], module.refine

    def working_set(expansion: Any) -> Any:
        found = find_working_set(expansion)
        kept["working_sets"].append(
            [np.flatnonzero(~found.is_free).tolist(), np.flatnonzero(found.is_active).tolist()]
        )
        return found

    def watched_refine(problem: Any, point: Any, objective_scale: float, step_limit: int) -> Any:
        kept["refinement"] = refine(problem, point, objective_scale, step_limit)
        return kept["refinement"]

    of_the_refinement["_working_set"] = working_set
    module.refine = watched_refine
    return kept


def _decided(optimize: Any, kept: dict[str, Any], arguments: Any, options: Any) -> Any:
    """Call ``optimize`` of a package and return its result with what its refinement decided."""
    kept["refinement"], kept["working_sets"] = None, []
    result = optimize(*arguments, **options)
    refinement = kept["refinement"]
    steps: int | None = None
    point: list[float] = []
    multipliers: list[float] = []
    ranges: list[list[float]] = []
    if refinement is not None:
        steps = int(refinement.step_count)
        point = [float(value) for value in refinement.point]
        multipliers = [float(value) for value in refinement.multipliers]
        ranges = [[float(end) for end in ends] for ends in refinement.multiplier_ranges]
    summary = {
        "converged": bool(result.converged),
        "message": result.message,
        "iterations": int(result.iteration_count),
        "steps": steps,
        "working_sets": kept["working_sets"],
        "point": point,
        "multipliers": multipliers,
        "ranges": ranges,
    }
    return result, summary


def _derivatives(handle: Any, revision: str) -> None:
    """Make every call of ``optimize`` with the two packages that are always in reverse."""
    of_the_revision, checked_out = reverse_folders(revision)
    if not ((of_the_revision / "src").is_dir() and (checked_out / "src").is_dir()):
        write_reverse_packages(revision)
    before_module, after_module = _import_package(of_the_revision), _import_package(checked_out)
    before_kept, after_kept = _watch(before_module), _watch(after_module)
    calls = {"count": 0}

    def both(*arguments: Any, **options: Any) -> Any:
        before, before_summary = _decided(before_module.optimize, before_kept, arguments, options)
        try:
            after_summary = _decided(after_module.optimize, after_kept, arguments, options)[1]
        except Exception as error:  # the second call must not stop the battery
            after_summary = {"raised": repr(error)[:300]}
        record = {"call": calls["count"], "before": before_summary, "after": after_summary}
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        calls["count"] += 1
        return before

    optimization.optimize = both
    bforge.optimize = both


def _refinement(handle: Any, revision: str) -> None:
    """Make every call of ``refine`` with the module of a revision, then with the current one."""
    sys.path.insert(0, str(ROOT / "validation"))
    # Imported once validation/ is on the path, as the batteries are.
    from optimizer_differential import load

    before_refine = load(f"git:{revision}").refine
    after_refine = _active_set.refine
    calls = {"count": 0}

    def both(problem: Any, point: Any, objective_scale: float, step_limit: int) -> Any:
        before = before_refine(
            problem, np.array(point, dtype=np.float64), objective_scale, step_limit
        )
        after = after_refine(
            problem, np.array(point, dtype=np.float64), objective_scale, step_limit
        )
        record = {
            "call": calls["count"],
            "limits": [[0.0, 1.0]] * int(np.asarray(point).size),
            "iteration_limit": step_limit,
            "before": _refinement_summary(before),
            "after": _refinement_summary(after),
        }
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        calls["count"] += 1
        return before

    _active_set.refine = both
    optimization.refine = both


def run(comparison: str, job: str) -> None:
    """Run one job with every call made both ways, in this process."""
    _, script, arguments, _ = next(entry for entry in JOBS + COIL_JOBS if entry[0] == job)
    folder = output_folder(comparison)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{job}.calls.jsonl", "w") as handle:
        if comparison == "half_share":
            _half_share(handle)
        elif comparison.startswith("package:"):
            _package(handle, comparison.removeprefix("package:"))
        elif comparison.startswith("derivatives:"):
            _derivatives(handle, comparison.removeprefix("derivatives:"))
        else:
            _refinement(handle, comparison.removeprefix("refinement:"))
        path = ROOT / "validation" / script
        sys.path.insert(0, str(path.parent))
        sys.argv = [str(path), *arguments]
        runpy.run_path(str(path), run_name="__main__")
        handle.write(json.dumps(FINISHED) + "\n")


def _run_job(comparison: str, job: str) -> int:
    """Run one job in a process of its own, with its output in its log, and return its exit code."""
    with open(output_folder(comparison) / f"{job}.log", "w") as log:
        return subprocess.run(
            [sys.executable, "-W", "ignore", __file__, "run", comparison, job],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def run_all(comparison: str) -> None:
    """Run every job that makes calls of the kind compared, and fail if any exits with an error."""
    wanted = [
        job
        for job, _, _, calls_optimize in JOBS
        if calls_optimize or comparison.startswith("refinement:")
    ]
    folder = output_folder(comparison)
    folder.mkdir(parents=True, exist_ok=True)
    # Written once here, so that the jobs do not write them at the same time.
    if comparison.startswith("package:"):
        package_at(comparison.removeprefix("package:"))
    if comparison.startswith("derivatives:"):
        write_reverse_packages(comparison.removeprefix("derivatives:"))
    failed = []
    with ThreadPoolExecutor(PARALLEL_JOBS) as pool:
        exit_codes = list(pool.map(lambda job: _run_job(comparison, job), wanted))
    if comparison.startswith("derivatives:"):
        # One after the other: a run of the coils holds several GB at the revision.
        for job, _, _, _ in COIL_JOBS:
            wanted.append(job)
            exit_codes.append(_run_job(comparison, job))
    for job, exit_code in zip(wanted, exit_codes, strict=True):
        if exit_code == 0:
            sys.stdout.write(f"done {job}\n")
        else:
            sys.stdout.write(f"FAILED {job}, exit code {exit_code}: see {folder / job}.log\n")
            failed.append(job)
    if failed:
        raise SystemExit("failed, so the table will not count them: " + ", ".join(failed))


def kind_of(record: dict[str, Any]) -> tuple[str, float]:
    """Return the kind of a pair of results and how far apart their points are."""
    before, after = record["before"], record["after"]
    if "raised" in after:
        return KINDS[7], float("nan")
    spans = np.array([high - low for low, high in record["limits"]])
    shift = float(np.max(np.abs(np.subtract(before["values"], after["values"])) / spans))
    if before["converged"] != after["converged"]:
        return (KINDS[0] if before["converged"] else KINDS[1]), shift
    if before["converged"]:
        return (KINDS[2] if shift <= SAME_POINT else KINDS[4]), shift
    return (KINDS[5] if before["message"] == after["message"] else KINDS[6]), shift


def table(comparison: str, jobs: list[str]) -> None:
    """Print the number of pairs of each kind for each finished job, then every pair that changed.

    A job whose battery did not finish is left out, and the table then fails naming it.
    """
    folder = output_folder(comparison)
    jobs = jobs or [job for job, _, _, _ in JOBS if (folder / f"{job}.calls.jsonl").exists()]
    total: collections.Counter[str] = collections.Counter()
    sys.stdout.write("| Job | Calls | " + " | ".join(kind.strip() for kind in KINDS) + " |\n")
    changes = []
    unfinished = []
    for job in jobs:
        lines = (folder / f"{job}.calls.jsonl").read_text().splitlines()
        if not lines or json.loads(lines[-1]) != FINISHED:
            unfinished.append(job)
            continue
        counts: collections.Counter[str] = collections.Counter()
        for line in lines[:-1]:
            record = json.loads(line)
            kind, shift = kind_of(record)
            counts["calls"] += 1
            counts[kind] += 1
            iterations = record["before"]["iterations"], record["after"].get("iterations")
            if kind == KINDS[2] and iterations[0] != iterations[1]:
                counts[KINDS[3]] += 1
            # As text, so that two results that are not numbers count as the same.
            if json.dumps(record["before"]) == json.dumps(record["after"]):
                counts[KINDS[8]] += 1
            if kind not in (KINDS[2], KINDS[5]):
                changes.append(
                    f"{job} call {record['call']}: {kind}; iterations {iterations[0]} -> "
                    f"{iterations[1]}; shift {shift:.1e}; {record['before']['message']} -> "
                    f"{record['after'].get('message', record['after'].get('raised'))}\n"
                )
        total.update(counts)
        sys.stdout.write(_table_row(job, counts))
    sys.stdout.write(_table_row("all", total))
    sys.stdout.write("".join(changes))
    if unfinished:
        raise SystemExit("not counted, their batteries did not finish: " + ", ".join(unfinished))


def differences(before: dict[str, Any], after: dict[str, Any]) -> tuple[list[str], float, float]:
    """Compare two results of the ``derivatives`` comparison.

    Returns the decisions that differ, the largest difference of a coordinate of the
    point, and the largest difference of a multiplier or of an end of a range that is
    a number, over its tolerance.
    """
    if "raised" in after:
        return ["raised the second time"], float("nan"), float("nan")
    differing = [name for name in DECISIONS if before[name] != after[name]]
    numbers = []
    for result in (before, after):
        ends = np.array(result["ranges"], dtype=np.float64).reshape(-1)
        numbers.append(np.concatenate([np.array(result["multipliers"], dtype=np.float64), ends]))
    points = [np.array(result["point"], dtype=np.float64) for result in (before, after)]
    if numbers[0].shape != numbers[1].shape or points[0].shape != points[1].shape:
        return [*differing, "the number of variables or of constraints"], float("nan"), float("nan")
    if not np.array_equal(np.isnan(numbers[0]), np.isnan(numbers[1])):
        differing.append("which ends are nan")
    is_infinite = np.isinf(numbers[0])
    if not np.array_equal(is_infinite, np.isinf(numbers[1])) or not np.array_equal(
        numbers[0][is_infinite], numbers[1][is_infinite]
    ):
        differing.append("which ends are infinite")
    is_number = np.isfinite(numbers[0]) & np.isfinite(numbers[1])
    first, second = numbers[0][is_number], numbers[1][is_number]
    allowed = (
        MULTIPLIER_RELATIVE_TOLERANCE * np.maximum(np.abs(first), np.abs(second))
        + MULTIPLIER_ABSOLUTE_TOLERANCE
    )
    shift = float(np.max(np.abs(points[0] - points[1]), initial=0.0))
    return differing, shift, float(np.max(np.abs(first - second) / allowed, initial=0.0))


def derivatives_table(comparison: str, jobs: list[str]) -> None:
    """Print, for each finished job, the calls whose two results agree, then every other call.

    A call agrees if its decisions are the same and its numbers are within the
    tolerances. This fails if a call does not agree, or if a battery did not finish.
    """
    folder = output_folder(comparison)
    jobs = jobs or [
        job for job, _, _, _ in JOBS + COIL_JOBS if (folder / f"{job}.calls.jsonl").exists()
    ]
    sys.stdout.write(
        "| Job | Calls | Variables | The same decisions | Numbers within the tolerances | "
        "The same in every number | Largest difference of a coordinate | "
        "Largest difference of a multiplier or an end, over its tolerance |\n"
    )
    failures, unfinished = [], []
    for job in jobs:
        lines = (folder / f"{job}.calls.jsonl").read_text().splitlines()
        if not lines or json.loads(lines[-1]) != FINISHED:
            unfinished.append(job)
            continue
        counts: collections.Counter[str] = collections.Counter()
        sizes, shifts, excesses = [], [0.0], [0.0]
        for line in lines[:-1]:
            record = json.loads(line)
            differing, shift, excess = differences(record["before"], record["after"])
            is_within = shift <= COORDINATE_TOLERANCE and excess <= 1.0
            counts["calls"] += 1
            counts["decisions"] += not differing
            counts["numbers"] += is_within
            # As text, so that two results that are not numbers count as the same.
            counts["same"] += json.dumps(record["before"]) == json.dumps(record["after"])
            sizes.append(len(record["before"]["point"]))
            shifts.append(shift)
            excesses.append(excess)
            if differing or not is_within:
                after_message = record["after"].get("message", record["after"].get("raised"))
                failures.append(
                    f"{job} call {record['call']}: differ in "
                    f"{', '.join(differing) or 'no decision'}; coordinates by {shift:.1e}; "
                    f"multipliers and ends by {excess:.1e} of their tolerance; "
                    f"{record['before']['message']} -> {after_message}\n"
                )
        sys.stdout.write(
            f"| {job} | {counts['calls']} | {min(sizes)} to {max(sizes)} | {counts['decisions']} | "
            f"{counts['numbers']} | {counts['same']} | {np.nanmax(shifts):.1e} | "
            f"{np.nanmax(excesses):.1e} |\n"
        )
    sys.stdout.write("".join(failures))
    if unfinished:
        raise SystemExit("not counted, their batteries did not finish: " + ", ".join(unfinished))
    if failures:
        raise SystemExit(f"{len(failures)} calls differ in a decision or beyond a tolerance")


def _table_row(job: str, counts: collections.Counter[str]) -> str:
    """Return the row of the table that gives the number of pairs of each kind for a job."""
    cells = " | ".join(str(counts[kind]) for kind in KINDS)
    return f"| {job} | {counts['calls']} | {cells} |\n"


def _table_command(arguments: list[str]) -> None:
    """Print the table of a comparison, by the kind of the comparison."""
    comparison, jobs = arguments[0], arguments[1:]
    if comparison.startswith("derivatives:"):
        derivatives_table(comparison, jobs)
    else:
        table(comparison, jobs)


COMMANDS: dict[str, Callable[[list[str]], None]] = {
    "run": lambda arguments: run(arguments[0], arguments[1]),
    "all": lambda arguments: run_all(arguments[0]),
    "table": _table_command,
}


if __name__ == "__main__":
    COMMANDS[sys.argv[1]](sys.argv[2:])
