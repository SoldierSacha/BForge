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

``moved:`` and a revision
    As ``refinement:``, for a change after which the refinement ends elsewhere on many
    calls (validation-what-ends-a-run-of-the-refinement of ``docs/validation.md``). A call
    is judged only where it was converged at the revision and is not now, or is converged
    more than 1e-7 away in a scaled variable (`is_lost_or_moved`). Every other call is
    made with the module that is checked out first, so that neither module is always the
    one that pays for what the first call of a problem compiles, and each call is timed:
    the table gives the time of all calls with each module. It lists how each was judged and
    does not fail for it: ``optimizer_gained_and_lost.py total`` adds its last row to the
    counts of that bar::

        uv run python -W ignore validation/optimizer_before_after.py all moved:5123edc
        uv run python -W ignore validation/optimizer_before_after.py table moved:5123edc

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
    scaled variables. It keeps besides the time of each of the two calls, the
    numbers of variables at a time that each package was asked for, whether the two
    packages hand their refinements the same second derivatives bit for bit, and the
    largest difference of one over the largest of its matrix, each taken at the point
    that the first package hands its refinement. ``table`` then counts the calls whose
    decisions are the same and whose numbers agree within the tolerances of section
    13.6 of ``docs/validation.md``, and fails if any call is not among them. A
    multiplier or an end below 1e-3 agrees by the absolute tolerance alone: the table
    counts those that differ by more than the relative one, and gives the largest of
    them with its difference over itself. It also counts the calls of 8 variables and
    of more: below 8, two packages that take the second derivatives along 8 and along
    32 variables at a time both take them in one pass::

        uv run python -W ignore validation/optimizer_before_after.py all derivatives:89c05e2
        uv run python -W ignore validation/optimizer_before_after.py table derivatives:89c05e2

``split:`` and a revision
    As ``derivatives:``, without the runs of ``optimizer_coil_size.py``, and with the
    numbers of variables taken at once replaced in the two copies as well. A package
    that takes the second derivatives along 8 variables at a time takes those of a
    problem of fewer than 8 in one pass, as one that takes them along 32 does, so
    that ``derivatives:`` runs the same computation twice in every such call. Here the
    copy of the revision takes those of the minimized quantity along 4 variables at a
    time and the copy of the package checked out along 1, an eighth of the 32 and the
    8 of the two packages, and both take those of each constraint along 1. The
    revision must be one whose ``optimize`` takes them along 32 and 8, and the package
    checked out one that takes every one along 8: a text that is not found once stops
    the run::

        uv run python -W ignore validation/optimizer_before_after.py all split:23b989f
        uv run python -W ignore validation/optimizer_before_after.py table split:23b989f

The battery is handed the first result, so that it draws the problems it always drew
whatever the second. ``run`` runs one job of `JOBS`. Both results of every call go to
``output/optimizer_before_after/<comparison>/<job>.calls.jsonl``, one line of JSON per
call, and a last line ``{"finished": true}`` once the battery has returned. ``all`` runs
every job that makes calls of that kind, six at a time, each with its output in
``<job>.log`` beside its calls, and fails if any of them exits with an error. ``table``
counts the pairs of each job whose battery finished, and fails naming the jobs whose
battery did not finish or did not start: their calls are not counted. Its last
column counts the pairs whose two results are the same in every number: the point, the
multipliers, the number of iterations and the message.
"""

import collections
import hashlib
import importlib
import json
import runpy
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

import jax.numpy as jnp
import numpy as np

import bforge
from bforge import _active_set, optimization

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output" / "optimizer_before_after"
PARALLEL_JOBS = 6
# Two converged results are at the same point if no variable differs by more than this
# fraction of the distance between its limits.
SAME_POINT = 1.0e-6
# A converged result promises a minimum within this of it, in a scaled variable: two
# converged results that are further apart are at two places.
MOVED_BEYOND = 1.0e-7
# The last line of the calls of a job whose battery returned.
FINISHED = {"finished": True}
# The message of a verified result at the revisions before the change for issue 101, which
# corrected its text. It is read as the message that the module gives now.
EARLIER_VERIFIED = "the second-order conditions for a local minimum hold"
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
# the ``derivatives`` and the ``split`` comparisons put in its place.
MODE_LINE = "    is_forward = point.size <= _FORWARD_VARIABLE_LIMIT\n"
ALWAYS_REVERSE = "    is_forward = False\n"
# What the ``split`` comparison replaces besides, in the package of its revision and in
# the one checked out. The second derivatives of the minimized quantity are then taken
# along 4 variables at a time and along 1, an eighth of 32 and of 8, and those of each
# constraint along 1 in both.
SPLIT_AT_THE_REVISION = [
    (
        "            else _second_derivatives(_objective, _FORWARD_VARIABLE_LIMIT)\n",
        "            else _second_derivatives(_objective, 4)\n",
    ),
    ("\n_CONSTRAINT_DIRECTION_BATCH = 8\n", "\n_CONSTRAINT_DIRECTION_BATCH = 1\n"),
]
SPLIT_CHECKED_OUT = [("\n_DIRECTION_BATCH = 8\n", "\n_DIRECTION_BATCH = 1\n")]
# The file, in the copy of the package checked out, that says which working tree it is
# a copy of.
DIGEST_FILE = "working_tree.sha256"
# The tolerances of the ``derivatives`` and the ``split`` comparisons, in the scaled
# variables of ``optimize``: on a coordinate of the point, and on a multiplier or an end
# of its range, over the larger of the two magnitudes and absolute.
COORDINATE_TOLERANCE = 1.0e-9
MULTIPLIER_RELATIVE_TOLERANCE = 1.0e-9
MULTIPLIER_ABSOLUTE_TOLERANCE = 1.0e-12
DECISIONS = ["converged", "message", "iterations", "steps", "working_sets"]
# The number of variables along which the library takes the second derivatives at a
# time beyond 32 variables. A problem of fewer has them taken in one pass, whether along
# 8 at a time or along 32.
LIBRARY_BATCH = 8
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
    """Return what the table needs of a result of ``optimize``.

    The ranges of the multipliers are kept with it, so that two results which are the same
    in every number here have the same ranges too. A revision whose results have no ranges
    gives none.
    """
    return {
        "converged": bool(result.converged),
        "message": result.message,
        "iterations": int(result.iteration_count),
        "cost": float(result.values[minimize]),
        "values": [float(result.values[name]) for name in names],
        "multipliers": [float(multiplier) for multiplier in result.multipliers],
        "ranges": _ranges(getattr(result, "multiplier_ranges", ())),
    }


def _ranges(ranges: Any) -> list[list[float]]:
    """Return the two ends of the range of every multiplier, as numbers."""
    return [[float(end) for end in ends] for ends in np.asarray(ranges, dtype=np.float64)]


def _refinement_summary(result: _active_set.Refinement) -> dict[str, Any]:
    """Return what the table needs of a result of ``refine``, the ranges with it."""
    return {
        "converged": bool(result.converged),
        "message": result.message,
        "iterations": int(result.step_count),
        "values": [float(value) for value in np.asarray(result.point)],
        "multipliers": [float(value) for value in np.asarray(result.multipliers)],
        "ranges": _ranges(getattr(result, "multiplier_ranges", ())),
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


def compares_derivatives(comparison: str) -> bool:
    """Say whether a comparison is ``derivatives:`` or ``split:`` and a revision."""
    return comparison.startswith(("derivatives:", "split:"))


def reverse_folders(comparison: str) -> tuple[Path, Path]:
    """Return the folders of the two packages of a ``derivatives`` or a ``split`` comparison."""
    kind, revision = comparison.split(":", 1)
    suffix = "reverse" if kind == "derivatives" else "split"
    return OUTPUT / f"bforge_{revision}_{suffix}", OUTPUT / f"bforge_checked_out_{suffix}"


def working_tree_digest() -> str:
    """Return a digest of the modules of the package that is checked out."""
    digest = hashlib.sha256()
    for module in sorted((ROOT / "src" / "bforge").rglob("*.py")):
        digest.update(module.relative_to(ROOT).as_posix().encode())
        digest.update(module.read_bytes())
    return digest.hexdigest()


def write_reverse_packages(comparison: str) -> None:
    """Write the package of a revision and the one checked out, each always in reverse.

    Each is written anew, so that the second follows the working tree, whose digest
    is written beside it. For ``split`` the numbers of variables taken at once are
    replaced as well. Every text that is replaced must be found once in its package,
    or this stops and leaves neither package.
    """
    folders = reverse_folders(comparison)
    of_the_revision, checked_out = folders
    for folder in folders:
        shutil.rmtree(folder, ignore_errors=True)
    _write_revision(comparison.split(":", 1)[1], of_the_revision)
    shutil.copytree(
        ROOT / "src" / "bforge",
        checked_out / "src" / "bforge",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    replaced_at_the_revision = [(MODE_LINE, ALWAYS_REVERSE)]
    replaced_checked_out = [(MODE_LINE, ALWAYS_REVERSE)]
    if comparison.startswith("split:"):
        replaced_at_the_revision += SPLIT_AT_THE_REVISION
        replaced_checked_out += SPLIT_CHECKED_OUT
    replaced = (replaced_at_the_revision, replaced_checked_out)
    for folder, texts in zip(folders, replaced, strict=True):
        module = folder / "src" / "bforge" / "optimization.py"
        source = module.read_text()
        for found, replacement in texts:
            if source.count(found) != 1:
                for written in folders:
                    shutil.rmtree(written, ignore_errors=True)
                raise SystemExit(f"{found!r} is not found once in {module}")
            source = source.replace(found, replacement)
        module.write_text(source)
    (checked_out / DIGEST_FILE).write_text(working_tree_digest())


def _watch(module: ModuleType) -> dict[str, Any]:
    """Keep what the refinement of a package is handed and decides in each call of ``optimize``.

    The numbers of variables at a time that ``optimize`` asks its second derivatives
    for are kept as well, that of the minimized quantity first.
    """
    kept: dict[str, Any] = {"refinement": None, "working_sets": [], "problem": None, "start": None}
    of_the_refinement = module.refine.__globals__
    find_working_set, refine = of_the_refinement["_working_set"], module.refine
    take_twice = module._second_derivatives

    def second_derivatives(function: Any, *batch_sizes: int) -> Any:
        kept["batches"].extend(batch_sizes)
        return take_twice(function, *batch_sizes)

    def working_set(expansion: Any) -> Any:
        found = find_working_set(expansion)
        kept["working_sets"].append(
            [np.flatnonzero(~found.is_free).tolist(), np.flatnonzero(found.is_active).tolist()]
        )
        return found

    def watched_refine(problem: Any, point: Any, objective_scale: float, step_limit: int) -> Any:
        kept["problem"], kept["start"] = problem, np.array(point, dtype=np.float64)
        kept["refinement"] = refine(problem, point, objective_scale, step_limit)
        return kept["refinement"]

    of_the_refinement["_working_set"] = working_set
    module.refine = watched_refine
    module._second_derivatives = second_derivatives
    return kept


def _decided(optimize: Any, kept: dict[str, Any], arguments: Any, options: Any) -> Any:
    """Call ``optimize`` of a package and return its result with what its refinement decided.

    The time of the call is kept beside what the refinement was handed.
    """
    kept.update(
        refinement=None, working_sets=[], problem=None, start=None, seconds=None, batches=[]
    )
    began = time.perf_counter()
    result = optimize(*arguments, **options)
    kept["seconds"] = time.perf_counter() - began
    refinement = kept["refinement"]
    steps: int | None = None
    point: list[float] = []
    multipliers: list[float] = []
    ranges: list[list[float]] = []
    if refinement is not None:
        steps = int(refinement.step_count)
        point = [float(value) for value in refinement.point]
        multipliers = [float(value) for value in refinement.multipliers]
        ranges = _ranges(refinement.multiplier_ranges)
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


def _largest_difference(first: Any, second: Any) -> float:
    """Return the largest difference of two matrices over their largest entry.

    Only the entries that are numbers in both count, and two matrices of zeros give zero.
    """
    is_number = np.isfinite(first) & np.isfinite(second)
    first, second = first[is_number], second[is_number]
    largest = max(np.max(np.abs(first), initial=0.0), np.max(np.abs(second), initial=0.0))
    if largest == 0.0:
        return 0.0
    return float(np.max(np.abs(first - second)) / largest)


def _handed(before_kept: dict[str, Any], after_kept: dict[str, Any]) -> dict[str, Any] | None:
    """Compare the second derivatives that two packages hand their refinements.

    Each package takes them at the point that the first hands its refinement. Returns
    whether every one is the same bit for bit, a zero of the other sign counting as
    another number, and the largest difference of one over the largest of its matrix,
    among the entries that are numbers in both, for the minimized quantity and for the
    constraints, or nothing if a package did not reach its refinement.
    """
    if before_kept["problem"] is None or after_kept["problem"] is None:
        return None
    point = jnp.asarray(before_kept["start"])
    matrices = [
        (
            np.asarray(kept["problem"].objective_hessian(point)),
            np.asarray(kept["problem"].margins_hessian(point)),
        )
        for kept in (before_kept, after_kept)
    ]
    (before_objective, before_margins), (after_objective, after_margins) = matrices
    return {
        "same": before_objective.tobytes() == after_objective.tobytes()
        and before_margins.tobytes() == after_margins.tobytes(),
        "objective": _largest_difference(before_objective, after_objective),
        "constraints": max(
            (
                _largest_difference(before, after)
                for before, after in zip(before_margins, after_margins, strict=True)
            ),
            default=0.0,
        ),
    }


def _derivatives(handle: Any, comparison: str) -> None:
    """Make every call of ``optimize`` with the two packages that are always in reverse.

    The packages are written if either is missing. This stops if the second is not a
    copy of the working tree as it is now.
    """
    of_the_revision, checked_out = reverse_folders(comparison)
    if not ((of_the_revision / "src").is_dir() and (checked_out / "src").is_dir()):
        write_reverse_packages(comparison)
    digest = checked_out / DIGEST_FILE
    if not digest.is_file() or digest.read_text() != working_tree_digest():
        raise SystemExit(f"{checked_out} is not a copy of the working tree: remove it, or run all")
    before_module, after_module = _import_package(of_the_revision), _import_package(checked_out)
    before_kept, after_kept = _watch(before_module), _watch(after_module)
    calls = {"count": 0}

    def both(*arguments: Any, **options: Any) -> Any:
        before, before_summary = _decided(before_module.optimize, before_kept, arguments, options)
        handed = None
        try:
            after_summary = _decided(after_module.optimize, after_kept, arguments, options)[1]
        except Exception as error:  # the second call must not stop the battery
            after_summary = {"raised": repr(error)[:300]}
        else:
            handed = _handed(before_kept, after_kept)
        record = {
            "call": calls["count"],
            "before": before_summary,
            "after": after_summary,
            "seconds": [before_kept["seconds"], after_kept["seconds"]],
            "batches": [before_kept["batches"], after_kept["batches"]],
            "second_derivatives": handed,
        }
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        calls["count"] += 1
        return before

    optimization.optimize = both
    bforge.optimize = both


def _refinement(handle: Any, revision: str, is_only_moved: bool = False) -> None:
    """Make every call of ``refine`` with the module of a revision, then with the current one.

    A call that was converged and is not the same in every number is judged, or with
    ``is_only_moved`` one that was converged and is not now or is converged more than 1e-7
    away. With ``is_only_moved`` every other call is made with the current module first.
    Each record has the time of the two calls, in s, that of the revision first.
    """
    sys.path.insert(0, str(ROOT / "validation"))
    # Imported once validation/ is on the path, as the batteries are.
    from optimizer_differential import load
    from optimizer_left_results import is_the_same, judged_call

    before_refine = load(f"git:{revision}").refine
    after_refine = _active_set.refine
    calls = {"count": 0}

    def both(problem: Any, point: Any, objective_scale: float, step_limit: int) -> Any:
        modules = [("before", before_refine), ("after", after_refine)]
        if is_only_moved and calls["count"] % 2:
            modules.reverse()
        results, seconds = {}, {}
        for name, refine in modules:
            began = time.perf_counter()
            results[name] = refine(
                problem, np.array(point, dtype=np.float64), objective_scale, step_limit
            )
            seconds[name] = time.perf_counter() - began
        before, after = results["before"], results["after"]
        record = {
            "call": calls["count"],
            "limits": [[0.0, 1.0]] * int(np.asarray(point).size),
            "iteration_limit": step_limit,
            "before": _refinement_summary(before),
            "after": _refinement_summary(after),
            "seconds": [seconds["before"], seconds["after"]],
        }
        # A call that was converged and is no more the same has left its point: it is judged
        # as validation-saddles-verified-as-minima of docs/validation.md has it, on the
        # quadratic model of its problem.
        if is_only_moved:
            is_judged = is_lost_or_moved(before, after)
        else:
            is_judged = before.converged and not is_the_same(before, after)
        if is_judged:
            kind, detail = judged_call(problem, before, after, objective_scale, calls["count"])
            record["left"] = {"kind": kind, "detail": detail}
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        calls["count"] += 1
        return before

    _active_set.refine = both
    optimization.refine = both


def distance(before: Any, after: Any) -> float:
    """Return how far apart two results are, by the scaled variable that differs most."""
    return float(np.max(np.abs(np.asarray(after.point) - np.asarray(before.point)), initial=0.0))


def is_lost_or_moved(before: Any, after: Any) -> bool:
    """Tell whether a result of ``refine`` that was converged is lost or has moved.

    ``before`` is the result that was and ``after`` the one that is. A result is lost if it
    was converged and is not, and has moved if it is converged both times at points that
    differ by more than `MOVED_BEYOND` in a scaled variable.
    """
    is_far = distance(before, after) > MOVED_BEYOND
    return bool(before.converged) and (not after.converged or is_far)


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
        elif compares_derivatives(comparison):
            _derivatives(handle, comparison)
        elif comparison.startswith("moved:"):
            _refinement(handle, comparison.removeprefix("moved:"), is_only_moved=True)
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


def jobs_of(comparison: str) -> list[str]:
    """Return the jobs that ``all`` runs for a comparison: its batteries, then the coils if any."""
    batteries = [
        job
        for job, _, _, calls_optimize in JOBS
        if calls_optimize or comparison.startswith(("refinement:", "moved:"))
    ]
    if comparison.startswith("derivatives:"):
        return batteries + [job for job, _, _, _ in COIL_JOBS]
    return batteries


def run_all(comparison: str) -> None:
    """Run every job that makes calls of the kind compared, and fail if any exits with an error."""
    wanted = jobs_of(comparison)
    coils = {job for job, _, _, _ in COIL_JOBS}
    batteries = [job for job in wanted if job not in coils]
    folder = output_folder(comparison)
    folder.mkdir(parents=True, exist_ok=True)
    # Written once here, so that the jobs do not write them at the same time.
    if comparison.startswith("package:"):
        package_at(comparison.removeprefix("package:"))
    if compares_derivatives(comparison):
        write_reverse_packages(comparison)
    failed = []
    with ThreadPoolExecutor(PARALLEL_JOBS) as pool:
        exit_codes = list(pool.map(lambda job: _run_job(comparison, job), batteries))
    # One after the other: a run of the coils holds several GB at the revision.
    exit_codes += [_run_job(comparison, job) for job in wanted if job in coils]
    for job, exit_code in zip(wanted, exit_codes, strict=True):
        if exit_code == 0:
            sys.stdout.write(f"done {job}\n")
        else:
            sys.stdout.write(f"FAILED {job}, exit code {exit_code}: see {folder / job}.log\n")
            failed.append(job)
    if failed:
        raise SystemExit("failed, so the table will not count them: " + ", ".join(failed))


def _lines_of(folder: Path, job: str) -> list[str]:
    """Return the lines that a job kept of its calls, none if it did not start."""
    calls = folder / f"{job}.calls.jsonl"
    return calls.read_text().splitlines() if calls.is_file() else []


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

    Without jobs named, the jobs are those that ``all`` runs. A job whose battery did
    not finish, or did not start, is left out, and the table then fails naming it. A call
    of ``refine`` that left its point comes last, with how it was judged as it was made,
    and the table fails if one of them fails that, unless the comparison is one of
    ``moved:``, whose bar asks nothing of a single call. The line after them says how many of
    them are of kind C of line 3 of the bar of validation-saddles-verified-as-minima, which that
    bar counts over all its cases: ``optimizer_left_results.py refused`` adds them up. A table
    of a comparison of ``moved:`` ends with the time of the calls with each module.
    """
    folder = output_folder(comparison)
    jobs = jobs or jobs_of(comparison)
    total: collections.Counter[str] = collections.Counter()
    seconds = np.zeros(2)
    sys.stdout.write("| Job | Calls | " + " | ".join(kind.strip() for kind in KINDS) + " |\n")
    changes = []
    left = []
    unfinished = []
    for job in jobs:
        lines = _lines_of(folder, job)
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
            if _as_text(record["before"]) == _as_text(record["after"]):
                counts[KINDS[8]] += 1
            seconds += record.get("seconds", [0.0, 0.0])
            if "left" in record:
                judged = record["left"]
                left.append(f"{job} call {record['call']}: {judged['kind']}: {judged['detail']}\n")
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
    sys.stdout.write("".join(left))
    sys.stdout.write(f"{_refused(left)} calls that left are of kind C of line 3\n")
    sys.stdout.write(_time_line(comparison, seconds))
    if unfinished:
        raise SystemExit(
            "not counted, they did not finish or did not start: " + ", ".join(unfinished)
        )
    failed = sum(": FAILS" in line for line in left)
    if failed and not comparison.startswith("moved:"):
        raise SystemExit(f"{failed} calls that left their point fail the bar")


def _time_line(comparison: str, seconds: Any) -> str:
    """Return the line of a table of what moved that gives the time of the calls, or nothing.

    ``seconds`` has the time of all calls with the module of the revision and with the one
    that is checked out, in s. Where no call was timed, the line gives no ratio.
    """
    if not comparison.startswith("moved:"):
        return ""
    times = (
        f"the calls took {seconds[0]:.1f} s with the module of the revision and "
        f"{seconds[1]:.1f} s with the one that is checked out"
    )
    if seconds[0] <= 0.0:
        return f"{times}\n"
    return f"{times}, {seconds[1] / seconds[0]:.3f} times as long\n"


def _refused(left: list[str]) -> int:
    """Return how many lines of calls that left are of kind C of line 3 of the bar."""
    sys.path.insert(0, str(ROOT / "validation"))
    # Imported once validation/ is on the path, as the batteries are.
    from optimizer_left_results import REFUSED

    return sum(f": {REFUSED}" in line for line in left)


def _as_text(result: dict[str, Any]) -> str:
    """Return a result as text, with the message of a verified result as it reads now.

    As text, so that two results that are not numbers count as the same.
    """
    return json.dumps(result).replace(EARLIER_VERIFIED, _active_set.MESSAGE_VERIFIED)


def _multipliers_and_ends(result: dict[str, Any]) -> Any:
    """Return the multipliers of a result and the ends of their ranges, as one array."""
    ends = np.array(result["ranges"], dtype=np.float64).reshape(-1)
    return np.concatenate([np.array(result["multipliers"], dtype=np.float64), ends])


def beyond_the_relative_tolerance(
    before: dict[str, Any], after: dict[str, Any]
) -> tuple[int, float, float]:
    """Find the multipliers and ends that agree by the absolute tolerance alone, if they agree.

    Returns how many of those that are numbers in both results differ by more than the
    relative tolerance, the larger magnitude of the largest of them, and its difference
    over that magnitude. Without any, and for a pair that `differences` cannot compare,
    the three are zero.
    """
    if "raised" in after:
        return 0, 0.0, 0.0
    first, second = _multipliers_and_ends(before), _multipliers_and_ends(after)
    if first.shape != second.shape:
        return 0, 0.0, 0.0
    is_number = np.isfinite(first) & np.isfinite(second)
    first, second = first[is_number], second[is_number]
    magnitude = np.maximum(np.abs(first), np.abs(second))
    gap = np.abs(first - second)
    is_beyond = gap > MULTIPLIER_RELATIVE_TOLERANCE * magnitude
    if not np.any(is_beyond):
        return 0, 0.0, 0.0
    largest = int(np.argmax(np.where(is_beyond, magnitude, -1.0)))
    return (
        int(np.sum(is_beyond)),
        float(magnitude[largest]),
        float(gap[largest] / magnitude[largest]),
    )


def differences(before: dict[str, Any], after: dict[str, Any]) -> tuple[list[str], float, float]:
    """Compare two results of a ``derivatives`` or a ``split`` comparison.

    Returns the decisions that differ, the largest difference of a coordinate of the
    point, and the largest difference of a multiplier or of an end of a range that is
    a number, over its tolerance.
    """
    if "raised" in after:
        return ["raised the second time"], float("nan"), float("nan")
    differing = [name for name in DECISIONS if before[name] != after[name]]
    numbers = [_multipliers_and_ends(result) for result in (before, after)]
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
    tolerances. Without jobs named, the jobs are those that ``all`` runs. This fails
    if a call does not agree, or if a job did not finish or did not start. The columns
    after the tolerances are reported and decide nothing: the multipliers and ends
    that differ by more than the relative tolerance, the numbers of variables at a
    time that the two packages were asked for, the second derivatives that they hand
    their refinements, and the time of the calls. Lines kept before these were added
    count as having none.
    """
    folder = output_folder(comparison)
    jobs = jobs or jobs_of(comparison)
    sys.stdout.write(
        f"| Job | Calls | Variables | Calls of {LIBRARY_BATCH} variables, and of more | "
        "The same decisions | Numbers within the tolerances | "
        "The same in every number | Largest difference of a coordinate | "
        "Largest difference of a multiplier or an end, over its tolerance | "
        "Multipliers and ends that differ by more than the relative tolerance | "
        "The largest of them | Its difference over itself | "
        "Variables at a time for the minimized quantity, with the revision and with the "
        "package checked out | "
        "Handed the same second derivatives bit for bit | "
        "Largest difference of a second derivative of the minimized quantity, over the "
        "largest of its matrix | The same of a constraint | "
        "Seconds with the revision | Seconds with the package checked out |\n"
    )
    failures, unfinished = [], []
    for job in jobs:
        lines = _lines_of(folder, job)
        if not lines or json.loads(lines[-1]) != FINISHED:
            unfinished.append(job)
            continue
        counts: collections.Counter[str] = collections.Counter()
        sizes, shifts, excesses = [], [0.0], [0.0]
        beyond, handed, seconds = [(0, 0.0, 0.0)], [(0.0, 0.0)], [(0.0, 0.0)]
        asked: set[str] = set()
        for line in lines[:-1]:
            record = json.loads(line)
            differing, shift, excess = differences(record["before"], record["after"])
            beyond.append(beyond_the_relative_tolerance(record["before"], record["after"]))
            compared = record.get("second_derivatives")
            if compared is not None:
                counts["handed"] += 1
                counts["handed the same"] += compared["same"]
                handed.append((compared["objective"], compared["constraints"]))
            seconds.append(tuple(taken or 0.0 for taken in record.get("seconds", (0.0, 0.0))))
            asked.add(
                " and ".join(str(batches[0]) for batches in record.get("batches", []) if batches)
            )
            is_within = shift <= COORDINATE_TOLERANCE and excess <= 1.0
            counts["calls"] += 1
            counts["decisions"] += not differing
            counts["numbers"] += is_within
            # As text, so that two results that are not numbers count as the same.
            counts["same"] += json.dumps(record["before"]) == json.dumps(record["after"])
            sizes.append(len(record["before"]["point"]))
            counts["of the batch"] += sizes[-1] == LIBRARY_BATCH
            counts["of more"] += sizes[-1] > LIBRARY_BATCH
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
        largest_beyond = max(beyond, key=lambda found: found[1])
        sys.stdout.write(
            f"| {job} | {counts['calls']} | {min(sizes)} to {max(sizes)} | "
            f"{counts['of the batch']} and {counts['of more']} | "
            f"{counts['decisions']} | {counts['numbers']} | {counts['same']} | "
            f"{np.nanmax(shifts):.1e} | "
            f"{np.nanmax(excesses):.1e} | {sum(found[0] for found in beyond)} | "
            f"{largest_beyond[1]:.1e} | {largest_beyond[2]:.1e} | "
            f"{'; '.join(sorted(asked - {''}))} | "
            f"{counts['handed the same']} of {counts['handed']} | "
            f"{max(pair[0] for pair in handed):.1e} | {max(pair[1] for pair in handed):.1e} | "
            f"{sum(pair[0] for pair in seconds):.0f} | {sum(pair[1] for pair in seconds):.0f} |\n"
        )
    sys.stdout.write("".join(failures))
    if unfinished:
        raise SystemExit(
            "not counted, they did not finish or did not start: " + ", ".join(unfinished)
        )
    if failures:
        raise SystemExit(f"{len(failures)} calls differ in a decision or beyond a tolerance")


def _table_row(job: str, counts: collections.Counter[str]) -> str:
    """Return the row of the table that gives the number of pairs of each kind for a job."""
    cells = " | ".join(str(counts[kind]) for kind in KINDS)
    return f"| {job} | {counts['calls']} | {cells} |\n"


def _table_command(arguments: list[str]) -> None:
    """Print the table of a comparison, by the kind of the comparison."""
    comparison, jobs = arguments[0], arguments[1:]
    if compares_derivatives(comparison):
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
