"""The differential fuzz of the refinement, for section 13.4 of ``docs/validation.md``.

Run it from the root of the repository, with the first seed, the one after the last
and the variants to compare with the module as it is::

    uv run python -W ignore validation/optimizer_differential.py 0 2400 \
        margin_term reach_projection per_settling

A variant is ``src/bforge/_active_set.py`` with one rule changed, built by replacing
text that must be found exactly once: `VARIANTS` lists them. The three rules that
commit ``7ab42bd`` removed are restored one at a time, the factor of the stall rule of
``_restore`` is changed, and three rules that were tried for issues 13 and 51 and not
adopted are there to be tried again. A variant named ``git:`` and a revision is the
module as it was at that commit: ``git:d42627c`` is the module before the fix of issue
51. The built modules go to ``output/optimizer_variants/``.

Each seed draws one problem of `optimizer_problems.shared_gradient_problem` and six
starts. Where a variant ends otherwise than the module, in whether it converges, in its
message, in its point or in its number of steps, both ends are judged by
``optimizer_oracle.judge`` unless only the number of steps differs. The script prints,
for each variant, how many results differ in each way.

To see one start in full, with the arrays of its problem::

    uv run python -W ignore validation/optimizer_differential.py --replay 7962 0 \
        reach_projection

To judge every converged result of the module itself, with no variant::

    uv run python -W ignore validation/optimizer_differential.py --judge 0 1200

To look closer at some results of the module, given as seed/start, with the falls of
the judge without slack at more radii and against the cost of the result itself::

    uv run python -W ignore validation/optimizer_differential.py --examine 466/0 791/5
"""

import collections
import importlib.util
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path
from types import ModuleType

import numpy as np
from numpy.typing import NDArray
from optimizer_oracle import cost_noise, judge, lowest_exactly_feasible, onto_constraints
from optimizer_problems import (
    QuadraticProblem,
    Start,
    shared_gradient_problem,
    shared_gradient_starts,
)

import bforge
from bforge import _active_set

SOURCE = Path(bforge.__file__).parent / "_active_set.py"
ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "output" / "optimizer_variants"
EXAMINED_RADII = (1.0e-7, 2.0e-7, 3.0e-7, 1.0e-6, 3.0e-6, 1.0e-5, 1.0e-4)
STEP_LIMIT = 300
PROCESS_COUNT = 8

CURRENT_FALL = """\
    linear = float(solution.slope @ move)
    quadratic = float(move @ solution.hessian @ move)
    is_bound = expansion.is_equality | (is_held & solution.is_followed)
    rates = expansion.jacobian @ move
"""
FALL_WITH_MARGIN_TERM = """\
    is_bound = expansion.is_equality | (is_held & solution.is_followed)
    raw_rates = expansion.jacobian @ move
    is_meant = solution.is_followed & (
        np.abs(raw_rates) > _MARGIN_NOISE * (np.abs(expansion.jacobian) @ np.abs(move))
    )
    rates = np.where(is_meant, raw_rates, 0.0)
    linear = float(solution.slope @ move + (solution.multiplier_map @ expansion.gradient) @ rates)
    quadratic = float(move @ solution.hessian @ move)
"""
FALL_WITH_MARGIN_TERM_ALONE = """\
    is_bound = expansion.is_equality | (is_held & solution.is_followed)
    rates = expansion.jacobian @ move
    margin_term = (solution.multiplier_map @ expansion.gradient) @ np.where(
        solution.is_followed, rates, 0.0
    )
    linear = float(solution.slope @ move + margin_term)
    quadratic = float(move @ solution.hessian @ move)
"""
CURRENT_REACH = """\
    reach = np.sum(np.abs(expansion.jacobian), axis=1)
    is_active = expansion.is_equality | (
"""
PROJECTED_REACH = """\
    basis, triangle, _ = qr(expansion.jacobian[expansion.is_equality].T, pivoting=True)
    pivots = np.abs(np.diag(triangle))
    keeping = basis[:, int(np.sum(pivots > _RANK_TOLERANCE * np.max(pivots, initial=0.0))) :]
    reach = np.sum(np.abs(expansion.jacobian @ keeping @ keeping.T), axis=1)
    is_active = expansion.is_equality | (
"""
CURRENT_SETTLINGS = (
    """\
    settlings: list[_Way] = []
    rescued: list[tuple[_Way, _Release]] = []
""",
    """\
        settlings += release.settlings
""",
    """\
    for move, allowed in settlings + (_level_moves(expansion, working) if is_exploring else []):
        trial = try_move(move, allowed, working.base, working.is_free, working.is_active, False)
""",
)
SETTLINGS_WITH_THEIR_MODELS = (
    """\
    lasts: list[tuple[_Way, _Solution, NDArray[np.bool_], NDArray[np.bool_]]] = []
    rescued: list[tuple[_Way, _Release]] = []
""",
    """\
        lasts += [
            (way, release.solution, release.is_free, release.is_active) for way in release.settlings
        ]
""",
    """\
    lasts += [
        (way, working.base, working.is_free, working.is_active)
        for way in (_level_moves(expansion, working) if is_exploring else [])
    ]
    for (move, allowed), solution, is_free, is_active in lasts:
        trial = try_move(move, allowed, solution, is_free, is_active, False)
""",
)
CURRENT_CORRECTION = """\
        step = None
        for is_considered in (np.ones(margins.size, dtype=bool), excesses != 0.0):
            if step is None:
                rows, least = _range_conditions(
                    jacobian[:, movable],
                    lowest - margins,
                    highest - margins,
                    current[movable],
                    is_considered,
                )
"""
CORRECTION_THAT_KEEPS_A_MET_MARGIN = """\
        step = None
        is_met = np.abs(excesses) <= allowances
        floor = np.where(is_met, lowest - allowances, lowest)
        ceiling = np.where(is_met, highest + allowances, highest)
        for is_considered in (np.ones(margins.size, dtype=bool), ~is_met):
            if step is None:
                rows, least = _range_conditions(
                    jacobian[:, movable],
                    floor - margins,
                    ceiling - margins,
                    current[movable],
                    is_considered,
                )
"""
CURRENT_RELEASED = """\
        keeps_constraints = bool(np.all((expansion.jacobian @ within)[released_constraints] >= 0.0))
"""
RELEASED_BY_REACH = """\
        released_fraction = _constraint_fraction(expansion, within, released_constraints)
        keeps_constraints = (
            released_fraction >= 1.0 or _length(within) * released_fraction > POINT_TOLERANCE
        )
"""
RELEASED_BY_REACH_IF_SEEN = """\
        keeps_constraints = bool(np.all((expansion.jacobian @ within)[released_constraints] >= 0.0))
        if not keeps_constraints:
            released_fraction = _constraint_fraction(expansion, within, released_constraints)
            part = within * _constraint_fraction(expansion, within, ~is_active)
            change = float(solution.slope @ part + 0.5 * part @ solution.hessian @ part)
            noise = _VALUE_NOISE * (2.0 * abs(expansion.value) + expansion.value_terms)
            keeps_constraints = (
                _length(within) * released_fraction > POINT_TOLERANCE and change < -noise
            )
"""


def stall(factor: float) -> tuple[tuple[str, str], ...]:
    """Return the replacement that gives the stall rule of ``_restore`` another factor."""
    return (("        if worst > 0.5 * earlier:\n", f"        if worst > {factor} * earlier:\n"),)


VARIANTS: dict[str, tuple[tuple[str, str], ...]] = {
    "margin_term": ((CURRENT_FALL, FALL_WITH_MARGIN_TERM),),
    "margin_term_alone": ((CURRENT_FALL, FALL_WITH_MARGIN_TERM_ALONE),),
    "reach_projection": ((CURRENT_REACH, PROJECTED_REACH),),
    "per_settling": tuple(zip(CURRENT_SETTLINGS, SETTLINGS_WITH_THEIR_MODELS, strict=True)),
    "met_margin_kept": ((CURRENT_CORRECTION, CORRECTION_THAT_KEEPS_A_MET_MARGIN),),
    "released_by_reach": ((CURRENT_RELEASED, RELEASED_BY_REACH),),
    "released_by_reach_if_seen": ((CURRENT_RELEASED, RELEASED_BY_REACH_IF_SEEN),),
    "stall_0.2": stall(0.2),
    "stall_0.9": stall(0.9),
    "stall_0.99": stall(0.99),
}
LOADED: dict[str, ModuleType] = {}


def load(name: str) -> ModuleType:
    """Build the module of a variant, once, and import it under a name of its own."""
    if name == "main":
        return _active_set
    if name not in LOADED:
        text = source_of(name)
        BUILD.mkdir(parents=True, exist_ok=True)
        module_name = "active_set_" + name.replace(".", "_").replace(":", "_")
        path = BUILD / f"{module_name}.py"
        scratch = BUILD / f"{module_name}.{os.getpid()}.part"
        scratch.write_text(text)
        scratch.replace(path)
        specification = importlib.util.spec_from_file_location(module_name, path)
        if specification is None or specification.loader is None:
            raise ImportError(str(path))
        LOADED[name] = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(LOADED[name])
    return LOADED[name]


def source_of(name: str) -> str:
    """Return the text of a variant: the module at a revision, or the module with text replaced."""
    if name.startswith("git:"):
        revision = name.removeprefix("git:")
        return subprocess.run(
            ["git", "show", f"{revision}:src/bforge/_active_set.py"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    text = SOURCE.read_text()
    for old, new in VARIANTS[name]:
        if text.count(old) != 1:
            raise ValueError(f"{name}: text found {text.count(old)} times: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def drawn(seed: int) -> tuple[QuadraticProblem, list[Start]]:
    """Return the problem of a seed and its six starts."""
    generator = np.random.default_rng(seed)
    problem, nice_point = shared_gradient_problem(generator)
    return problem, list(shared_gradient_starts(generator, nice_point))


def end_of(
    name: str, problem: QuadraticProblem, start: NDArray[np.float64], objective_scale: float
) -> _active_set.Refinement:
    """Return where a variant, or the module itself as ``"main"``, ends from a start."""
    result = load(name).refine(problem.scaled(), start.copy(), objective_scale, STEP_LIMIT)
    multipliers = np.asarray(result.multipliers) * objective_scale
    # A variant from before the ranges of the multipliers has none: each is its multiplier.
    ranges = getattr(result, "multiplier_ranges", np.stack([result.multipliers] * 2, axis=1))
    return _active_set.Refinement(
        point=np.asarray(result.point),
        multipliers=multipliers,
        multiplier_ranges=np.asarray(ranges) * objective_scale,
        converged=bool(result.converged),
        step_count=int(result.step_count),
        message=result.message,
    )


def judged(problem: QuadraticProblem, end: _active_set.Refinement, seed: int) -> str:
    """Return what an end reports and what the judge without slack says of its point."""
    verdict = judge(problem, end.point, np.random.default_rng(seed + 1000003))
    reported = "converged" if end.converged else "not converged"
    if not verdict.is_feasible:
        return f"{reported}, no exactly feasible point within 1e-6"
    return f"{reported}, {'nothing' if verdict.is_minimum else 'a point'} lower within 3e-7"


def difference(
    problem: QuadraticProblem,
    ours: _active_set.Refinement,
    theirs: _active_set.Refinement,
    seed: int,
) -> str | None:
    """Return how two ends differ, with both judged if more than the steps differ."""
    is_moved = float(np.max(np.abs(ours.point - theirs.point))) > 1.0e-9
    if ours.converged == theirs.converged and ours.message == theirs.message and not is_moved:
        return None if ours.step_count == theirs.step_count else "number of steps only"
    return f"main: {judged(problem, ours, seed)} | variant: {judged(problem, theirs, seed)}"


def differences(arguments: tuple[int, tuple[str, ...]]) -> list[tuple[str, str, int, int]]:
    """Return, for one seed, every difference as variant, kind, seed and start."""
    seed, names = arguments
    problem, starts = drawn(seed)
    found = []
    for index, (_, start, objective_scale) in enumerate(starts):
        ours = end_of("main", problem, start, objective_scale)
        for name in names:
            kind = difference(problem, ours, end_of(name, problem, start, objective_scale), seed)
            if kind is not None:
                found.append((name, kind, seed, index))
    return found


def replay(seed: int, index: int, names: tuple[str, ...]) -> None:
    """Print the problem of a seed, one of its starts and where each variant ends from it."""
    problem, starts = drawn(seed)
    offset, start, objective_scale = starts[index]
    parts = {**problem.arrays(), "start": start}
    sys.stdout.write(f"seed {seed}, start {index}: offset {offset:g}, scale {objective_scale:g}\n")
    sys.stdout.write("".join(f"  {name} = {values.tolist()}\n" for name, values in parts.items()))
    for name in ("main", *names):
        end = end_of(name, problem, start, objective_scale)
        sys.stdout.write(
            f"{name}: {judged(problem, end, seed)}; {end.step_count} steps; {end.message}\n"
            f"  point {end.point.tolist()}\n  cost {problem.cost(end.point)!r}\n"
            f"  margins {problem.margins(end.point).tolist()}\n"
            f"  multipliers {end.multipliers.tolist()}\n"
        )


def judgements(seed: int) -> list[tuple[str, int, int]]:
    """Return, for one seed, what the judge says of each end of the module, with seed and start."""
    problem, starts = drawn(seed)
    found = []
    for index, (_, start, objective_scale) in enumerate(starts):
        end = end_of("main", problem, start, objective_scale)
        found.append((judged(problem, end, seed) if end.converged else end.message, seed, index))
    return found


def judge_alone(first: int, last: int) -> None:
    """Judge every converged end of the module on a range of seeds and print the flags."""
    counts: collections.Counter[str] = collections.Counter()
    flagged: dict[str, list[str]] = collections.defaultdict(list)
    with Pool(PROCESS_COUNT) as pool:
        for found in pool.imap_unordered(judgements, range(first, last), chunksize=8):
            for kind, seed, index in found:
                counts[kind] += 1
                if kind.startswith("converged") and "nothing lower" not in kind:
                    flagged[kind].append(f"{seed}/{index}")
    sys.stdout.write(f"seeds {first} to {last - 1}, {6 * (last - first)} starts\n")
    for kind, number in counts.most_common():
        sys.stdout.write(f"  {number:5d}  {kind}\n")
    for kind, where in flagged.items():
        ordered = sorted(where, key=lambda text: tuple(map(int, text.split("/"))))
        sys.stdout.write(f"{kind} (seed/start):\n  {', '.join(ordered)}\n")


def compare(first: int, last: int, names: tuple[str, ...]) -> None:
    """Run a range of seeds on the module and on variants of it and count the differences."""
    for name in names:
        load(name)
    counts: dict[str, collections.Counter[str]] = {name: collections.Counter() for name in names}
    examples: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    with Pool(PROCESS_COUNT) as pool:
        jobs = [(seed, names) for seed in range(first, last)]
        for found in pool.imap_unordered(differences, jobs, chunksize=8):
            for name, kind, seed, index in found:
                counts[name][kind] += 1
                examples[(name, kind)].append(f"{seed}/{index}")
    sys.stdout.write(f"seeds {first} to {last - 1}, {6 * (last - first)} starts\n")
    for name in names:
        sys.stdout.write(f"{name}: {sum(counts[name].values())} results differ\n")
        for kind, number in sorted(counts[name].items()):
            shown = ", ".join(sorted(examples[(name, kind)])[:6])
            sys.stdout.write(f"  {number:5d}  {kind}   (seed/start: {shown})\n")


def examined(case: str) -> str:
    """Describe one result of the module by the falls around it, at more radii than the judge.

    The falls are measured from the exactly feasible point nearest the result, and also
    against the cost of the result itself, which may violate a constraint within the
    tolerance: a negative fall there means that every exactly feasible point found is
    higher than the result.
    """
    seed, index = map(int, case.split("/"))
    problem, starts = drawn(seed)
    _, start, objective_scale = starts[index]
    end = end_of("main", problem, start, objective_scale)
    point = end.point
    lines = [f"{case}: {judged(problem, end, seed)}; {end.step_count} steps; {end.message}"]
    reference = onto_constraints(
        problem, point, np.maximum(point - 1.0e-6, 0.0), np.minimum(point + 1.0e-6, 1.0)
    )
    margins = problem.margins(point)
    violation = np.where(problem.is_equality, np.abs(margins), np.maximum(-margins, 0.0))
    lines.append(
        f"  violation {np.max(violation, initial=0.0):.1e}, "
        f"rounding error of the cost {cost_noise(problem, point):.1e}"
    )
    generator = np.random.default_rng(seed + 7)
    for name, base in (("nearest feasible", reference), ("result", point)):
        if base is None:
            lines.append(f"  from the {name}: no exactly feasible point within 1e-6")
            continue
        falls = []
        for radius in EXAMINED_RADII:
            lowest, where = lowest_exactly_feasible(problem, base, radius, generator, 16, 800)
            distance = np.nan if where is None else float(np.max(np.abs(where - base)))
            falls.append(f"{radius:.0e}: {problem.cost(base) - lowest:+.1e} at {distance:.1e}")
        lines.append(f"  falls from the {name}: " + ", ".join(falls))
    return "\n".join(lines) + "\n"


def main() -> None:
    """Do what the command line asks: a replay, a judgement, a closer look or a comparison."""
    if sys.argv[1] == "--replay":
        replay(int(sys.argv[2]), int(sys.argv[3]), tuple(sys.argv[4:]))
    elif sys.argv[1] == "--judge":
        judge_alone(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "--examine":
        with Pool(PROCESS_COUNT) as pool:
            for text in pool.imap(examined, sys.argv[2:]):
                sys.stdout.write(text)
    else:
        compare(int(sys.argv[1]), int(sys.argv[2]), tuple(sys.argv[3:]))


if __name__ == "__main__":
    main()
