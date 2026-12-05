"""Two batteries of ``optimize`` on random quadratic problems, for section 13.2.

Run it from the root of the repository, with the family, the seed and the number of
problems::

    uv run python -W ignore validation/optimizer_generic.py generic 3 240
    uv run python -W ignore validation/optimizer_generic.py steep 3 200

A ``generic`` problem has two to four variables, a quadratic cost and up to three
constraints that are linear or quadratic, a fifth of them equalities, all met with room
at a point drawn inside the limits: nothing in it is engineered to be degenerate. A
``steep`` one has one or two inequalities and one more variable, whose cost
``steep (s - c)**2`` has ``steep`` between 1e5 and 1e12 and its minimum ``c`` at 0.3
or beyond the upper limit, at 1.5. Each problem is solved from the middle of its limits
and from a random start.

A converged result is checked against SciPy's SLSQP from several starts around it, with
a feasibility slack of 1e-9 (``optimizer_oracle.lowest_with_slack``), and its multipliers
against those that balance the gradient on the constraints that hold
(``optimizer_oracle.independent_multipliers``). A ``steep`` result is checked on the
problem without its steep variable, which must end at ``min(c, 1)``. The checks draw
from the same random stream as the problems, so the problems that follow a converged
result depend on the version of ``bforge`` that is run. The script prints the number
of results of each kind.

These were scratch scripts of pull request 12 of release 1, rewritten here with the
order of their random draws kept: a seed names the same problem as it did then.
"""

import collections
import sys
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from optimizer_oracle import independent_multipliers, lowest_with_slack
from optimizer_problems import QuadraticProblem, optimize_quadratic

GENERIC_SEED = 500
STEEP_SEED = 900
# A result is flagged if a lower point is found within the first radius by more than
# the first fall, and then within the next two by more than the next two falls, each a
# fraction of 1 plus the largest component of the gradient.
CHECKED_RADII = (1.0e-2, 1.0e-3, 1.0e-4)
FLAGGED_FALLS = (5.0e-6, 2.0e-8, 2.0e-10)


def _symmetric_normal(generator: np.random.Generator, size: int) -> NDArray[np.float64]:
    """Draw a symmetric matrix of standard normal deviates, averaged with its transpose."""
    drawn = generator.normal(size=(size, size))
    return np.asarray(0.5 * (drawn + drawn.T), dtype=np.float64)


def _draw_quadratics(
    generator: np.random.Generator, size: int, count: int, convex_share: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Draw a cost curvature and slope, constraint gradients and constraint curvatures."""
    curvature = _symmetric_normal(generator, size)
    if generator.random() < convex_share:
        curvature = curvature @ curvature.T
    slope = generator.normal(size=size)
    rates = generator.normal(size=(count, size))
    bends = np.zeros((count, size, size))
    for row in range(count):
        if generator.random() < 0.6:
            drawn = generator.normal(size=(size, size)) * 0.7
            bends[row] = 0.5 * (drawn + drawn.T)
    return curvature, slope, rates, bends


def _bounds_with_room(
    generator: np.random.Generator,
    rates: NDArray[np.float64],
    bends: NDArray[np.float64],
    is_equality: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Draw the bounds that a point inside the limits meets, the inequalities with room."""
    inside = generator.uniform(0.15, 0.85, size=rates.shape[1])
    values = rates @ inside + 0.5 * np.einsum("i,kij,j->k", inside, bends, inside)
    room = generator.uniform(0.02, 0.5, size=rates.shape[0])
    return np.asarray(np.where(is_equality, values, values - room), dtype=np.float64)


def generic_problem(generator: np.random.Generator) -> QuadraticProblem:
    """Draw a problem of the ``generic`` family."""
    size = int(generator.integers(2, 5))
    count = int(generator.integers(0, 4))
    curvature, slope, rates, bends = _draw_quadratics(generator, size, count, 0.4)
    is_equality = generator.random(count) < 0.2
    if is_equality.sum() > size - 1:
        is_equality[:] = False
    bounds = _bounds_with_room(generator, rates, bends, is_equality)
    return QuadraticProblem(curvature, slope, rates, bounds, bends, is_equality)


def steep_problem(generator: np.random.Generator) -> tuple[QuadraticProblem, QuadraticProblem]:
    """Draw a problem of the ``steep`` family, with the same problem without its steep variable."""
    size = int(generator.integers(2, 4))
    count = int(generator.integers(1, 3))
    curvature, slope, rates, bends = _draw_quadratics(generator, size, count, 0.5)
    is_equality = np.zeros(count, dtype=bool)
    bounds = _bounds_with_room(generator, rates, bends, is_equality)
    steepness = 10.0 ** generator.integers(5, 13)
    centre = float(generator.choice([0.3, 1.5]))
    full_curvature = np.zeros((size + 1, size + 1))
    full_curvature[:size, :size] = curvature
    full_curvature[size, size] = 2.0 * steepness
    full_bends = np.zeros((count, size + 1, size + 1))
    full_bends[:, :size, :size] = bends
    steep = QuadraticProblem(
        full_curvature,
        np.concatenate([slope, [-2.0 * steepness * centre]]),
        np.hstack([rates, np.zeros((count, 1))]),
        bounds,
        full_bends,
        is_equality,
    )
    return steep, QuadraticProblem(curvature, slope, rates, bounds, bends, is_equality)


def is_flagged(
    problem: QuadraticProblem, point: NDArray[np.float64], generator: np.random.Generator
) -> tuple[bool, bool]:
    """Tell whether a lower point is found near a converged point, and whether at every radius.

    Returns whether one is found within the first radius, and whether one is also found
    within the next two, each by more than its fall.
    """
    cost = problem.cost(point)
    size = 1.0 + float(np.max(np.abs(problem.gradient(point))))
    starts = (16, 24, 24)
    falls = []
    for radius, start_count, flagged in zip(CHECKED_RADII, starts, FLAGGED_FALLS, strict=True):
        falls.append(
            cost - lowest_with_slack(problem, point, radius, generator, start_count)
            > flagged * size
        )
        if not falls[0]:
            return False, False
    return True, all(falls[1:])


def compare_multipliers(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    found: NDArray[np.float64],
    tolerances: tuple[float, float, float],
) -> str:
    """Compare the multipliers of a result with those that balance the gradient there.

    ``tolerances`` are the largest residual of the balance for the comparison to be
    made, and the relative and absolute tolerances of the comparison, the latter as a
    fraction of 1 plus the largest multiplier.
    """
    expected, residual, is_independent = independent_multipliers(problem, point)
    largest_residual, relative, absolute = tolerances
    if not (is_independent and residual < largest_residual):
        return "multipliers not compared (dependent or residual)"
    allowed = absolute * (1.0 + np.max(np.abs(expected), initial=0.0))
    if np.allclose(found, expected, rtol=relative, atol=allowed):
        return "multipliers agree"
    return "MULTIPLIER MISMATCH"


def generic_results(generator: np.random.Generator, count: int) -> collections.Counter[str]:
    """Run the ``generic`` family and count the results of each kind."""
    counts: collections.Counter[str] = collections.Counter()
    for _ in range(count):
        problem = generic_problem(generator)
        size = problem.variable_count
        for start in (np.full(size, 0.5), generator.random(size)):
            result, point = optimize_quadratic(problem, start)
            if not result.converged:
                counts["not converged: " + result.message] += 1
                continue
            counts["converged"] += 1
            largest_bound = np.max(np.abs(problem.bounds), initial=0.0)
            if problem.violation(point) > 1.0e-7 * max(1.0, largest_bound):
                counts["CONVERGED INFEASIBLE"] += 1
            near, everywhere = is_flagged(problem, point, generator)
            if near:
                counts["FALSE CONVERGED" if everywhere else "converged, small basin"] += 1
            found = np.array(result.multipliers)
            counts[compare_multipliers(problem, point, found, (1.0e-6, 1.0e-5, 1.0e-7))] += 1
    return counts


def steep_results(generator: np.random.Generator, count: int) -> collections.Counter[str]:
    """Run the ``steep`` family and count the results of each kind."""
    counts: collections.Counter[str] = collections.Counter()
    for _ in range(count):
        steep, reduced = steep_problem(generator)
        size = reduced.variable_count
        best_steep = min(-steep.slope[size] / steep.curvature[size, size], 1.0)
        starts = (
            np.full(size + 1, 0.5),
            np.concatenate([generator.random(size), [generator.random()]]),
        )
        for start in starts:
            result, point = optimize_quadratic(steep, start)
            if not result.converged:
                counts["not converged: " + result.message] += 1
                continue
            counts["converged"] += 1
            if abs(point[size] - best_steep) > 1.0e-6:
                counts["STEEP VARIABLE WRONG"] += 1
            near, everywhere = is_flagged(reduced, point[:size], generator)
            if near and everywhere:
                counts["FALSE CONVERGED"] += 1
            found = np.array(result.multipliers)
            counts[compare_multipliers(reduced, point[:size], found, (1.0e-5, 1.0e-4, 1.0e-6))] += 1
    return counts


FAMILIES: dict[str, tuple[int, Callable[[np.random.Generator, int], collections.Counter[str]]]] = {
    "generic": (GENERIC_SEED, generic_results),
    "steep": (STEEP_SEED, steep_results),
}


def main() -> None:
    """Run the family, seed and number of problems that the command line names."""
    family, seed, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    first_seed, results = FAMILIES[family]
    counts = results(np.random.default_rng(first_seed + seed), count)
    sys.stdout.write(f"{family}, seed {seed}, {count} problems:\n")
    for kind, number in counts.most_common():
        sys.stdout.write(f"  {number:5d}  {kind}\n")


if __name__ == "__main__":
    main()
