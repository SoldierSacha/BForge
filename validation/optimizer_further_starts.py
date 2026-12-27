"""What a search of ``optimize`` meets: a constraint without a value, and no feasible point.

For ``validation-further-starts-and-undefined-constraints`` of ``docs/validation.md``.
Run it from the root of the repository, with a mode::

    uv run python -W ignore validation/optimizer_further_starts.py edge 0 150
    uv run python -W ignore validation/optimizer_further_starts.py raised
    uv run python -W ignore validation/optimizer_further_starts.py marked
    uv run python -W ignore validation/optimizer_further_starts.py unresolved 2127 5135
    uv run python -W ignore validation/optimizer_further_starts.py infeasible
    uv run python -W ignore validation/optimizer_further_starts.py bar package:97a5a03

``edge`` and two seeds
    Each seed draws a problem whose constraint has no value past an edge: the least of
    a convex quadratic cost in a ball, with a constrained quantity that is ``nan``
    beyond a larger ball. The quantity is the room left in the ball, cut off with
    ``where``, or the square root or the logarithm of the room left in the larger one,
    which end there by themselves. The right optimum is that of the same problem with
    the constraint defined everywhere, which SciPy's SLSQP finds from three starts
    without ``bforge``: the problem is convex, so it has one. ``optimize`` is run three
    times, with what SLSQP is given for a margin that is not finite: the margin as it
    is, -1e100, and minus infinity, which is what the package gives. A result is right
    if it is converged within 1e-6 of that optimum in the scaled variables.

``raised``
    The six starts of issue 109, of the family of ``optimizer_differential.py``, from
    which SciPy's ``least_squares`` raises ``ValueError``. For each: whether the search
    of SciPy raises, how ``refine`` ends, and the costs at which the other starts of the
    same problem end converged, with how far the nearest of them is.

``marked``
    The 22 results of the batteries of ``optimizer_assemblies.py`` that issue 53 lists
    as reported infeasible where a feasible point exists. For each: how the battery
    judges the result now, the number of searches for a feasible point, and whether a
    second run was made.

``unresolved`` and seeds of the ``polynomial`` family
    What the refinement makes of the first feasible point that the further starts
    reach, started there itself: whether it verifies the point, the largest slope that
    is left of the Lagrangian there, the change of the minimized quantity that it
    takes for rounding, and how it ends from the same point when told that every
    variable is of the size of its limits.

``infeasible``
    The time of ``optimize`` on two small problems without a feasible point, each run
    three times: the first run compiles. With ``PYTHONPATH`` set to ``src`` of an export
    of a revision, as ``optimizer_before_after.py`` says for ``half_share``, it times the
    package of that revision.

``bar`` and a comparison of ``optimizer_before_after.py``
    The bar of the change: of the pairs of results that ``optimizer_before_after.py all``
    kept for that comparison, every pair whose first result does not say that the
    constraints cannot all be met is to be the same in every number. It prints, for
    each job, the pairs, those whose first result has that message and those whose
    second has it, those that are the same in every number, and those that differ, by
    whether the first result has the message, then each pair that differs, and fails
    if one differs without the message or a job did not finish.
"""

import json
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import optimizer_assemblies
import optimizer_before_after
from numpy.typing import NDArray
from optimizer_differential import drawn
from optimizer_problems import NamedModel
from scipy.optimize import NonlinearConstraint, least_squares, minimize

import bforge
from bforge import _active_set, optimization

type VectorFunction = Callable[[NDArray[np.float64]], NDArray[np.float64]]

# A result is at the right optimum if no scaled variable is further from it than this.
SAME_POINT = 1.0e-6
# What SLSQP is given for a margin that is not finite, by the name of the treatment. The
# last is what the package gives, and is not replaced.
TREATMENTS: dict[str, float | None] = {
    "the margin as it is": np.nan,
    "-1e100": -1.0e100,
    "minus infinity": None,
}
RAISED_STARTS = [
    (3002787, 5),
    (5012781, 5),
    (6013035, 4),
    (6014534, 3),
    (6021825, 5),
    (7002108, 5),
]
STEP_LIMIT = 40
# The columns of the table of ``bar`` after the job.
PAIRS = "Pairs"
MESSAGE_BEFORE = "With the message before"
MESSAGE_AFTER = "With the message after"
SAME = "The same in every number"
DIFFER_WITH_MESSAGE = "Differ, with the message before"
DIFFER_WITHOUT_MESSAGE = "Differ, without it"
BAR_COLUMNS = (
    PAIRS,
    MESSAGE_BEFORE,
    MESSAGE_AFTER,
    SAME,
    DIFFER_WITH_MESSAGE,
    DIFFER_WITHOUT_MESSAGE,
)
MARKED_POLYNOMIAL = [
    1003,
    1026,
    1036,
    1055,
    2050,
    2051,
    2127,
    5006,
    5011,
    5030,
    5053,
    5058,
    5089,
    5103,
    5114,
    5135,
]
MARKED_SMOOTH = [100, 278, 336, 2040, 2093, 2137]
# The seeds of the polynomial family, among those marked, with a variable whose limits
# are 1e-9 apart at -1e6 (issue 53).
UNRESOLVED = {1036, 2051, 2127, 5011, 5030, 5053, 5089, 5135}


@dataclass(frozen=True)
class EdgeProblem:
    """A convex problem in scaled variables ``u`` whose constraint ends at an edge.

    The cost is ``sum(w (u - t)**2)``, and ``u`` is to stay within ``radius`` of
    ``centre``. The constrained quantity has no value further than ``edge`` from it.
    """

    kind: str
    centre: NDArray[np.float64]
    radius: float
    edge: float
    target: NDArray[np.float64]
    weights: NDArray[np.float64]
    lower: NDArray[np.float64]
    span: NDArray[np.float64]
    start: NDArray[np.float64]


def edge_problem(seed: int) -> EdgeProblem:
    """Draw the problem of one seed. The order of the draws is part of it."""
    generator = np.random.default_rng(seed)
    size = int(generator.integers(1, 5))
    kind = str(generator.choice(["where", "sqrt", "log"]))
    centre = generator.uniform(0.25, 0.75, size)
    radius = float(generator.uniform(0.1, 0.24))
    edge = radius * float(generator.uniform(1.05, 2.0))
    outward = generator.normal(size=size)
    outward /= np.linalg.norm(outward)
    target = centre + outward * radius * float(generator.uniform(1.5, 6.0))
    weights = 10.0 ** generator.uniform(-1.0, 1.0, size)
    lower = generator.choice(optimizer_assemblies.LOWER_LIMITS, size)
    span = generator.choice(optimizer_assemblies.SPANS, size)
    aside = generator.normal(size=size)
    aside /= np.linalg.norm(aside)
    start = np.clip(centre + aside * edge * float(generator.uniform(0.0, 0.95)), 0.0, 1.0)
    return EdgeProblem(kind, centre, radius, edge, target, weights, lower, span, start)


def right_optimum(problem: EdgeProblem) -> NDArray[np.float64]:
    """Return the least of the cost in the ball and the limits, in scaled variables.

    By SciPy's SLSQP from three starts, with the constraint as the room left in the
    ball, which has a value everywhere.
    """
    centre, radius = problem.centre, problem.radius

    def cost(point: NDArray[np.float64]) -> float:
        return float(np.sum(problem.weights * (point - problem.target) ** 2))

    def gradient(point: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(2.0 * problem.weights * (point - problem.target))

    room = NonlinearConstraint(
        lambda point: radius**2 - np.sum((point - centre) ** 2),
        0.0,
        np.inf,
        jac=lambda point: -2.0 * (point - centre),
    )
    starts = (
        centre,
        np.clip(centre + 0.5 * radius, 0.0, 1.0),
        np.clip(centre - 0.5 * radius, 0.0, 1.0),
    )
    ends = [
        minimize(
            cost,
            start,
            jac=gradient,
            bounds=[(0.0, 1.0)] * centre.size,
            constraints=[room],
            method="SLSQP",
            options={"ftol": 1.0e-15, "maxiter": 500},
        )
        for start in starts
    ]
    return np.asarray(min(ends, key=lambda end: float(end.fun)).x, dtype=np.float64)


def edge_result(problem: EdgeProblem) -> tuple[bforge.OptimizationResult, NDArray[np.float64]]:
    """Run ``optimize`` on a problem and return its result and its final scaled variables."""
    names = [f"v{index}" for index in range(problem.centre.size)]
    lower, span = jnp.asarray(problem.lower), jnp.asarray(problem.span)
    centre, target = jnp.asarray(problem.centre), jnp.asarray(problem.target)
    weights = jnp.asarray(problem.weights)
    radius, edge = problem.radius, problem.edge

    def cost(inputs: jax.Array) -> jax.Array:
        return jnp.sum(weights * ((inputs - lower) / span - target) ** 2)

    def room(inputs: jax.Array) -> jax.Array:
        squared_distance = jnp.sum(((inputs - lower) / span - centre) ** 2)
        if problem.kind == "where":
            return jnp.where(squared_distance < edge**2, radius**2 - squared_distance, jnp.nan)
        if problem.kind == "sqrt":
            return jnp.sqrt(edge**2 - squared_distance)
        return jnp.log(edge**2 - squared_distance)

    # The room left in the larger ball where the point is on the smaller one.
    left = edge**2 - radius**2
    bound = {"where": 0.0, "sqrt": float(np.sqrt(left)), "log": float(np.log(left))}[problem.kind]
    variables = {
        name: (float(low), float(low + width))
        for name, low, width in zip(names, problem.lower, problem.span, strict=True)
    }
    start = {
        name: float(low + width * at)
        for name, low, width, at in zip(
            names, problem.lower, problem.span, problem.start, strict=True
        )
    }
    result = bforge.optimize(
        bforge.assemble({"cost": NamedModel(names, cost), "room": NamedModel(names, room)}),
        "cost",
        variables,
        constraints=[bforge.at_least("room", bound)],
        start=start,
    )
    values = np.array([float(result.values[name]) for name in names])
    return result, (values - problem.lower) / problem.span


def given_for(replacement: float) -> Callable[[VectorFunction], VectorFunction]:
    """Return a wrapper of the margins that gives a number for each that is not finite."""

    def wrapped(margins: VectorFunction) -> VectorFunction:
        def for_the_optimizer(scaled_variables: NDArray[np.float64]) -> NDArray[np.float64]:
            values = margins(scaled_variables)
            return np.asarray(np.where(np.isfinite(values), values, replacement), dtype=np.float64)

        return for_the_optimizer

    return wrapped


def edge(first: int, last: int) -> None:
    """Count the problems of a range of seeds that each treatment takes to the right optimum."""
    for name, replacement in TREATMENTS.items():
        given = (
            optimization._violated_where_undefined
            if replacement is None
            else given_for(replacement)
        )
        right = 0
        with mock.patch.object(optimization, "_violated_where_undefined", given):
            for seed in range(first, last):
                problem = edge_problem(seed)
                result, point = edge_result(problem)
                distance = float(np.max(np.abs(point - right_optimum(problem))))
                is_right = bool(result.converged and distance <= SAME_POINT)
                right += is_right
                if not is_right:
                    sys.stdout.write(
                        f"  seed {seed}, {problem.kind}, {point.size} variables: converged "
                        f"{result.converged}, {distance:.1e} from the optimum, "
                        f"{result.iteration_count} iterations, {result.message}\n"
                    )
        sys.stdout.write(f"{name}: {right} of {last - first} at the right optimum\n")


def raised() -> None:
    """Print how the six starts of issue 109 end, and whether SciPy's search raises from them."""
    errors: list[str] = []

    def watched(*arguments: Any, **options: Any) -> Any:
        try:
            return least_squares(*arguments, **options)
        except ValueError as error:
            errors.append(str(error))
            raise

    for seed, number in RAISED_STARTS:
        problem, starts = drawn(seed)
        scaled = problem.scaled()
        errors.clear()
        _, start, scale = starts[number]
        with mock.patch.object(_active_set, "least_squares", watched):
            end = _active_set.refine(scaled, start, scale, STEP_LIMIT)
        cost = problem.cost(end.point)
        others = [
            _active_set.refine(scaled, other_start, other_scale, STEP_LIMIT)
            for index, (_, other_start, other_scale) in enumerate(starts)
            if index != number
        ]
        costs = [problem.cost(other.point) for other in others if other.converged]
        nearest = min(abs(other - cost) for other in costs)
        sys.stdout.write(
            f"seed {seed}, start {number}: SciPy raised {errors or 'nothing'}; converged "
            f"{end.converged} after {end.step_count} steps, cost {cost!r}; the nearest cost of "
            f"another start that converges is {nearest:.1e} away, of {costs}\n"
        )


def marked() -> None:
    """Print how the 22 marked results of issue 53 end, and what the further starts did."""
    run_two_stages = optimization._two_stages
    searches: list[bool] = []
    runs: list[str] = []

    def searching(problem: Any, point: NDArray[np.float64]) -> Any:
        found = _active_set.feasible_point(problem, point)
        searches.append(found is not None)
        return found

    def running(problem: Any, point: NDArray[np.float64], iteration_limit: int) -> Any:
        ended = run_two_stages(problem, point, iteration_limit)
        runs.append(f"{ended[1]} iterations, {ended[2].message}")
        return ended

    kinds: Counter[str] = Counter()
    families = (
        ("polynomial", MARKED_POLYNOMIAL, optimizer_assemblies.polynomial_statement),
        ("smooth", MARKED_SMOOTH, optimizer_assemblies.statement),
    )
    for family, seeds, draw in families:
        for seed in seeds:
            generator = np.random.default_rng(seed)
            searches.clear()
            runs.clear()
            with (
                mock.patch.object(optimization, "feasible_point", searching),
                mock.patch.object(optimization, "_two_stages", running),
            ):
                kind, _ = optimizer_assemblies.judged(draw(generator), generator)
            is_unresolved = family == "polynomial" and seed in UNRESOLVED
            group = "a variable that doubles cannot resolve" if is_unresolved else "the others"
            kinds[f"{group}: {kind}"] += 1
            sys.stdout.write(
                f"{family} {seed} ({group}): {kind}; {len(searches)} searches for a feasible "
                f"point, {sum(searches)} of them found one; runs: {'; '.join(runs)}\n"
            )
    for name, number in sorted(kinds.items()):
        sys.stdout.write(f"{number:4d}  {name}\n")


def unresolved(seeds: list[int]) -> None:
    """Print what the refinement makes of the feasible point that the further starts reach."""
    run_two_stages = optimization._two_stages
    kept: dict[str, Any] = {}

    def keeping(problem: Any, point: NDArray[np.float64], iteration_limit: int) -> Any:
        kept.setdefault("problem", problem)
        kept.setdefault("start", np.array(point))
        return run_two_stages(problem, point, iteration_limit)

    for seed in seeds:
        generator = np.random.default_rng(seed)
        stated = optimizer_assemblies.polynomial_statement(generator)
        kept.clear()
        with mock.patch.object(optimization, "_two_stages", keeping):
            optimizer_assemblies.judged(stated, generator)
        problem = kept["problem"]
        # The doubles are furthest apart at the limit that is larger in size.
        counts = [
            width / float(np.spacing(max(abs(low), abs(low + width))))
            for low, width in zip(stated.lower, stated.span, strict=True)
        ]
        sys.stdout.write(
            f"polynomial {seed}: lower limits {stated.lower.tolist()}, distances between the "
            f"limits {stated.span.tolist()}, doubles between the limits of each variable "
            f"{[f'{count:.3g}' for count in counts]}\n"
        )
        feasible = optimization._feasible_start(problem, kept["start"])
        if feasible is None:
            sys.stdout.write("  no further start reaches a feasible point\n")
            continue
        scale = optimization._free_gradient_scale(problem, feasible)
        expansion = _active_set._expand(problem, feasible, scale)
        slope = _active_set._working_set(expansion).base.slope
        end = _active_set.refine(problem, feasible, scale, 250)
        plain = _active_set.refine(
            replace(problem, offsets=np.zeros(feasible.size)), feasible, scale, 250
        )
        sys.stdout.write(
            f"  feasible point {feasible.tolist()}, margins {expansion.margins.tolist()}\n"
            f"  the refinement from there: converged {end.converged} after {end.step_count} "
            f"steps, {end.message}\n"
            f"  largest slope left of the Lagrangian {float(np.max(np.abs(slope))):.3g}, sizes "
            f"of the variables over the distances between their limits "
            f"{[f'{size:.3g}' for size in expansion.magnitude]}, change of the cost taken for "
            f"rounding {_active_set._VALUE_NOISE * expansion.value_terms:.3g} of its scale\n"
            f"  with every variable of the size of its limits: converged {plain.converged} "
            f"after {plain.step_count} steps, {plain.message}\n"
        )


def infeasible() -> None:
    """Time ``optimize`` on two small problems that have no feasible point."""
    plane = bforge.assemble(
        {
            "squared_distance": lambda first, second: first**2 + second**2,
            "total": lambda first, second: first + second,
        }
    )
    parabola = bforge.assemble(
        {"cost": lambda position: position**2, "copy": lambda position: position}
    )
    cases: dict[str, Callable[[], bforge.OptimizationResult]] = {
        "x + y >= 1 and x + y <= 0": lambda: bforge.optimize(
            plane,
            "squared_distance",
            {"first": (-5.0, 5.0), "second": (-5.0, 5.0)},
            constraints=[bforge.at_least("total", 1.0), bforge.at_most("total", 0.0)],
        ),
        "x >= 5 with x between 0 and 1": lambda: bforge.optimize(
            parabola, "cost", {"position": (0.0, 1.0)}, constraints=[bforge.at_least("copy", 5.0)]
        ),
    }
    for name, run in cases.items():
        seconds = []
        for _ in range(3):
            began = time.perf_counter()
            result = run()
            seconds.append(time.perf_counter() - began)
        sys.stdout.write(
            f"{name}: converged {result.converged}, {result.iteration_count} iterations, "
            f"{result.message}; {', '.join(f'{taken:.3f}' for taken in seconds)} s\n"
        )


def bar_row(name: str, counts: Counter[str]) -> str:
    """Return the row of the table of ``bar`` for a job, or for all of them."""
    return f"| {name} | " + " | ".join(str(counts[column]) for column in BAR_COLUMNS) + " |\n"


def bar(comparison: str) -> None:
    """Check that only results which had the message of issue 53 changed in a comparison."""
    folder = optimizer_before_after.output_folder(comparison)
    sys.stdout.write("| Job | " + " | ".join(BAR_COLUMNS) + " |\n")
    totals: Counter[str] = Counter()
    listed, unfinished = [], []
    for job in optimizer_before_after.jobs_of(comparison):
        calls = folder / f"{job}.calls.jsonl"
        lines = calls.read_text().splitlines() if calls.is_file() else []
        if not lines or json.loads(lines[-1]) != optimizer_before_after.FINISHED:
            unfinished.append(job)
            continue
        counts = Counter({PAIRS: len(lines) - 1})
        for line in lines[:-1]:
            record = json.loads(line)
            before, after = record["before"], record["after"]
            had_the_message = before["message"] == _active_set.MESSAGE_INFEASIBLE
            counts[MESSAGE_BEFORE] += had_the_message
            counts[MESSAGE_AFTER] += after.get("message") == _active_set.MESSAGE_INFEASIBLE
            if json.dumps(before) == json.dumps(after):
                counts[SAME] += 1
                continue
            counts[DIFFER_WITH_MESSAGE if had_the_message else DIFFER_WITHOUT_MESSAGE] += 1
            listed.append(
                f"{job} call {record['call']}"
                f"{'' if had_the_message else ' FAILS'}: converged {before['converged']} -> "
                f"{after.get('converged')}; iterations {before['iterations']} -> "
                f"{after.get('iterations')}; {before['message']} -> "
                f"{after.get('message', after.get('raised'))}\n"
            )
        totals.update(counts)
        sys.stdout.write(bar_row(job, counts))
    sys.stdout.write(bar_row("all", totals))
    sys.stdout.write("".join(listed))
    if unfinished:
        raise SystemExit(
            "not counted, they did not finish or did not start: " + ", ".join(unfinished)
        )
    if totals[DIFFER_WITHOUT_MESSAGE]:
        raise SystemExit(
            f"{totals[DIFFER_WITHOUT_MESSAGE]} pairs differ whose first result does not have "
            "the message"
        )


def main() -> None:
    """Run the mode of the command line."""
    mode = sys.argv[1]
    if mode == "edge":
        edge(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "raised":
        raised()
    elif mode == "marked":
        marked()
    elif mode == "unresolved":
        unresolved([int(seed) for seed in sys.argv[2:]])
    elif mode == "bar":
        bar(sys.argv[2])
    else:
        infeasible()


if __name__ == "__main__":
    main()
