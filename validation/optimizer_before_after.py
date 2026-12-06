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
        folder.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(
            ["git", "archive", revision, "src/bforge"], cwd=ROOT, check=True, capture_output=True
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(folder)], input=archive, check=True)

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
    _, script, arguments, _ = next(entry for entry in JOBS if entry[0] == job)
    folder = output_folder(comparison)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{job}.calls.jsonl", "w") as handle:
        if comparison == "half_share":
            _half_share(handle)
        elif comparison.startswith("package:"):
            _package(handle, comparison.removeprefix("package:"))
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
    if comparison.startswith("package:"):
        # Written once here, so that the jobs do not write it at the same time.
        package_at(comparison.removeprefix("package:"))
    failed = []
    with ThreadPoolExecutor(PARALLEL_JOBS) as pool:
        exit_codes = pool.map(lambda job: _run_job(comparison, job), wanted)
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


def _table_row(job: str, counts: collections.Counter[str]) -> str:
    """Return the row of the table that gives the number of pairs of each kind for a job."""
    cells = " | ".join(str(counts[kind]) for kind in KINDS)
    return f"| {job} | {counts['calls']} | {cells} |\n"


COMMANDS: dict[str, Callable[[list[str]], None]] = {
    "run": lambda arguments: run(arguments[0], arguments[1]),
    "all": lambda arguments: run_all(arguments[0]),
    "table": lambda arguments: table(arguments[0], arguments[1:]),
}


if __name__ == "__main__":
    COMMANDS[sys.argv[1]](sys.argv[2:])
