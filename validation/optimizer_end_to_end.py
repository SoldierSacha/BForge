"""A battery of ``optimize`` on convex problems in physical units, for section 13.2.

Run it from the root of the repository, with the seed and the number of problems::

    uv run python -W ignore validation/optimizer_end_to_end.py 3 100

Each problem has two or three variables whose limits are 1e-3 to 1e4 wide and up to
3e4 from zero, a strictly convex quadratic cost whose curvature is 1e-4 to 1e7 in
variables scaled to their limits, and one to three linear constraints, each an
``at_least``, an ``at_most`` or at most one ``equal_to``. Its optimum is found apart
from ``bforge`` by solving the conditions for a minimum on every set of limits and
constraints that may hold with equality and keeping the lowest point that is feasible
and has no multiplier of the wrong sign. The result of ``optimize`` must be within 1e-6
of the distance between the limits of that optimum, and its multipliers within a
relative 1e-5 of those of the enumeration where finite differences of the enumerated
optimum confirm them to 1e-3.

This was a scratch script of pull request 12 of release 1, rewritten here with the
order of its random draws kept: a seed names the same problem as it did then. No draw
follows a call of ``optimize``, so the problems do not depend on the version of
``bforge`` that is run. The script prints a line for each result that fails, then the
number of results of each kind.
"""

import collections
import itertools
import sys
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from optimizer_problems import NamedModel

import bforge

NAMES = ["va", "vb", "vc"]
RELATIONS = ["at_least", "at_most", "equal_to"]
RELATION_SHARES = [0.4, 0.4, 0.2]
# A point is feasible, and a multiplier of an inequality not negative, to these
# fractions of the sizes of their terms.
FEASIBLE = 1.0e-9
NOT_NEGATIVE = 1.0e-9
# Two optima found by the enumeration differ if their costs do by this fraction.
DISTINCT_COST = 1.0e-12
# A set of gradients is independent if no singular value is below this fraction of
# the largest, with each variable scaled to its limits.
RANK_TOLERANCE = 1.0e-10


@dataclass(frozen=True)
class Statement:
    """A convex problem as ``optimize`` is given it, in variables with limits of their own."""

    curvature: NDArray[np.float64]
    """The second derivatives of the cost in the physical variables."""
    slope: NDArray[np.float64]
    """The gradient of the cost at zero, without the constant ``offset``."""
    offset: float
    """A constant added to the cost."""
    lower: NDArray[np.float64]
    """The lower limit of each variable."""
    upper: NDArray[np.float64]
    """The upper limit of each variable."""
    constraints: list[tuple[NDArray[np.float64], str, float]]
    """Each constraint as the gradient of a linear quantity, a relation and a bound."""


@dataclass(frozen=True)
class Row:
    """A limit or a constraint as ``a x >= b``, or ``a x = b``."""

    gradient: NDArray[np.float64]
    """The gradient ``a``."""
    bound: float
    """The bound ``b``."""
    is_equality: bool
    """Whether it is an equality."""
    name: tuple[str, int]
    """``("c", k)`` for constraint ``k``, ``("lo", i)`` or ``("hi", i)`` for a limit."""


def _rows(statement: Statement) -> list[Row]:
    """Write every constraint and limit of a problem as a row ``a x >= b`` or ``a x = b``."""
    rows = []
    for index, (gradient, relation, bound) in enumerate(statement.constraints):
        sign = -1.0 if relation == "at_most" else 1.0
        rows.append(Row(sign * gradient, sign * bound, relation == "equal_to", ("c", index)))
    for index in range(statement.lower.size):
        unit = np.zeros(statement.lower.size)
        unit[index] = 1.0
        rows.append(Row(unit, float(statement.lower[index]), False, ("lo", index)))
        rows.append(Row(-unit, -float(statement.upper[index]), False, ("hi", index)))
    return rows


def _solve_on(
    statement: Statement, rows: list[Row]
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Solve for the minimum with every row held with equality, or return None."""
    size = statement.slope.size
    span = statement.upper - statement.lower
    gradients = np.array([row.gradient for row in rows]).reshape(len(rows), size)
    if rows and np.linalg.matrix_rank(gradients * span, tol=RANK_TOLERANCE) < len(rows):
        return None
    system = np.block(
        [[statement.curvature, -gradients.T], [gradients, np.zeros((len(rows),) * 2)]]
    )
    right = np.concatenate([-statement.slope, [row.bound for row in rows]])
    try:
        solution = np.linalg.solve(system, right)
    except np.linalg.LinAlgError:
        return None
    return solution[:size], solution[size:]


def _is_acceptable(
    statement: Statement,
    rows: list[Row],
    held: list[Row],
    solution: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> bool:
    """Tell whether a point is feasible and no inequality it holds pulls the wrong way."""
    point, multipliers = solution
    span = statement.upper - statement.lower
    for row in rows:
        allowed = FEASIBLE * (abs(row.bound) + np.abs(row.gradient) @ span)
        excess = row.gradient @ point - row.bound
        if excess < -allowed or (row.is_equality and abs(excess) > allowed):
            return False
    largest = np.max(np.abs(multipliers), initial=0.0)
    return all(
        row.is_equality or multiplier >= -NOT_NEGATIVE * largest
        for row, multiplier in zip(held, multipliers, strict=True)
    )


def enumerated_optimum(
    statement: Statement,
) -> tuple[NDArray[np.float64], float, list[tuple[tuple[str, int], float]]] | None:
    """Find the minimum by trying every set of limits and inequalities held with equality.

    Returns the point, its cost without the offset and each row held with its multiplier,
    or None if no set gives a feasible point.
    """
    rows = _rows(statement)
    equalities = [row for row in rows if row.is_equality]
    inequalities = [row for row in rows if not row.is_equality]
    best = None
    for count in range(statement.slope.size - len(equalities) + 1):
        for chosen in itertools.combinations(inequalities, count):
            held = equalities + list(chosen)
            solution = _solve_on(statement, held)
            if solution is None or not _is_acceptable(statement, rows, held, solution):
                continue
            point = solution[0]
            cost = 0.5 * point @ statement.curvature @ point + statement.slope @ point
            if best is None or cost < best[1] - DISTINCT_COST * abs(cost):
                pairs = [
                    (row.name, float(value)) for row, value in zip(held, solution[1], strict=True)
                ]
                best = (point, float(cost), pairs)
    return best


def _bound(
    generator: np.random.Generator,
    relation: str,
    inside: float,
    at_centre: float,
    size: float,
) -> float:
    """Draw the bound of a constraint: through the inside point, likely to hold, or with room."""
    if relation == "equal_to":
        generator.uniform(0.1, 0.9)
        return inside
    share = generator.uniform(0.1, 0.9)
    if (at_centre > inside) == (relation == "at_most"):
        return inside + share * (at_centre - inside)
    room = abs(inside) * 0.2 + 1.0e-3 * size
    return inside - room if relation == "at_least" else inside + room


def draw_statement(generator: np.random.Generator) -> Statement:
    """Draw a problem, in the order of draws of the scratch script."""
    size = int(generator.integers(2, 4))
    span = generator.uniform(0.5, 3.0, size=size) * 10.0 ** generator.integers(-3, 5, size=size)
    lower = (
        generator.uniform(-3, 3, size=size) * span * generator.choice([0.0, 1.0, 10.0], size=size)
    )
    upper = lower + span
    factor = generator.normal(size=(size, size))
    curvature_size = 10.0 ** generator.integers(-4, 8)
    curvature = (factor @ factor.T + 0.2 * np.eye(size)) * curvature_size / np.outer(span, span)
    centre = lower + generator.uniform(-0.4, 1.4, size=size) * span
    slope = -curvature @ centre
    offset = float(generator.normal()) * curvature_size * generator.choice([0.0, 1.0])
    inside = lower + generator.uniform(0.2, 0.8, size=size) * span
    constraints: list[tuple[NDArray[np.float64], str, float]] = []
    for _ in range(int(generator.integers(1, 4))):
        gradient = generator.normal(size=size) / span * 10.0 ** generator.integers(-3, 4)
        relation = str(generator.choice(RELATIONS, p=RELATION_SHARES))
        if relation == "equal_to" and any(kept == "equal_to" for _, kept, _ in constraints):
            relation = "at_least"
        at_centre = gradient @ np.clip(centre, lower, upper)
        size_of = float(np.abs(gradient) @ span)
        bound = _bound(generator, relation, float(gradient @ inside), float(at_centre), size_of)
        # The scratch script drew one more number here and did nothing with it.
        generator.random()
        constraints.append((gradient, relation, float(bound)))
    return Statement(curvature, slope, offset, lower, upper, constraints)


def _linear(gradient: NDArray[np.float64]) -> Callable[[jax.Array], jax.Array]:
    """Return the linear quantity of a given gradient."""
    rate = jnp.asarray(gradient)
    return lambda point: rate @ point


def solve_with_bforge(statement: Statement) -> bforge.OptimizationResult:
    """Run ``optimize`` on a problem from the middle of its limits."""
    names = NAMES[: statement.slope.size]
    curvature, slope = jnp.asarray(statement.curvature), jnp.asarray(statement.slope)

    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * point @ curvature @ point + slope @ point + statement.offset

    models = {"cost": NamedModel(names, cost)}
    for index, (gradient, _, _) in enumerate(statement.constraints):
        models[f"q{index}"] = NamedModel(names, _linear(gradient))
    constraints = [
        getattr(bforge, relation)(f"q{index}", bound)
        for index, (_, relation, bound) in enumerate(statement.constraints)
    ]
    variables = {
        name: (float(low), float(high))
        for name, low, high in zip(names, statement.lower, statement.upper, strict=True)
    }
    return bforge.optimize(bforge.assemble(models), "cost", variables, constraints=constraints)


def expected_sensitivities(
    statement: Statement, held: list[tuple[tuple[str, int], float]]
) -> NDArray[np.float64]:
    """Return the multiplier ``optimize`` should report for each constraint."""
    expected = np.zeros(len(statement.constraints))
    for (kind, index), multiplier in held:
        if kind == "c":
            is_at_most = statement.constraints[index][1] == "at_most"
            expected[index] = -multiplier if is_at_most else multiplier
    return expected


def finite_differences(statement: Statement) -> NDArray[np.float64]:
    """Differentiate the enumerated optimal cost by the bound of each constraint, centrally."""
    span = statement.upper - statement.lower
    derivatives = np.zeros(len(statement.constraints))
    for index, (gradient, relation, bound) in enumerate(statement.constraints):
        step = 1.0e-6 * (abs(bound) + np.abs(gradient) @ span)
        costs = []
        for sign in (1.0, -1.0):
            shifted = list(statement.constraints)
            shifted[index] = (gradient, relation, bound + sign * step)
            found = enumerated_optimum(
                Statement(
                    statement.curvature,
                    statement.slope,
                    statement.offset,
                    statement.lower,
                    statement.upper,
                    shifted,
                )
            )
            costs.append(np.nan if found is None else found[1])
        derivatives[index] = (costs[0] - costs[1]) / (2.0 * step)
    return derivatives


def judged(statement: Statement, trial: int) -> list[tuple[str, int]]:
    """Run one problem and return the kinds of its result, each with a count."""
    exact = enumerated_optimum(statement)
    if exact is None:
        return [("enumeration found nothing", 1)]
    optimum, _, held = exact
    result = solve_with_bforge(statement)
    names = NAMES[: statement.slope.size]
    span = statement.upper - statement.lower
    point = np.array([float(result.values[name]) for name in names])
    if not result.converged:
        sys.stdout.write(f"trial {trial}: not converged ({result.message})\n")
        return [("NOT CONVERGED: " + result.message, 1)]
    if np.max(np.abs(point - optimum) / span) > 1.0e-6:
        sys.stdout.write(f"trial {trial}: point mismatch\n")
        return [("POINT MISMATCH", 1)]
    expected = expected_sensitivities(statement, held)
    reference = np.max(np.abs(expected), initial=0.0) + 1e-300
    differences = finite_differences(statement)
    is_confirmed = bool(np.all(np.isfinite(differences))) and np.allclose(
        differences, expected, rtol=1e-3, atol=1e-5 * reference
    )
    if not is_confirmed:
        return [("point ok", 1), ("multipliers skipped (the held set changes, or degenerate)", 1)]
    if np.allclose(np.array(result.multipliers), expected, rtol=1e-5, atol=1e-7 * reference):
        return [
            ("point ok", 1),
            ("multipliers ok", 1),
            ("nonzero multipliers checked", int(np.sum(expected != 0))),
        ]
    sys.stdout.write(f"trial {trial}: multipliers {result.multipliers} expected {expected}\n")
    return [("point ok", 1), ("MULTIPLIER MISMATCH", 1)]


def main() -> None:
    """Run the number of problems that the command line names, from its seed."""
    seed, count = int(sys.argv[1]), int(sys.argv[2])
    generator = np.random.default_rng(seed)
    counts: collections.Counter[str] = collections.Counter()
    for trial in range(count):
        for kind, number in judged(draw_statement(generator), trial):
            counts[kind] += number
    sys.stdout.write(f"seed {seed}, {count} problems:\n")
    for kind, number in counts.most_common():
        sys.stdout.write(f"  {number:5d}  {kind}\n")


if __name__ == "__main__":
    main()
