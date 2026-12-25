"""Independent judges of a point that the refinement of the optimizer ends on.

Section 13 of ``docs/validation.md`` says how they are used. Neither judge takes
anything from ``bforge`` but the problem it is given, a `QuadraticProblem` of
``optimizer_problems.py``.

The first, `lowest_with_slack`, is the judge of the earlier batteries: SciPy's SLSQP
from several starts in a box around the point, which counts a candidate as feasible if
it violates no constraint by more than 1e-9. That slack lowers the cost it finds by up
to 1e-9 times a multiplier, which is enough to flag a true minimum.

The second, `judge`, has no such slack. A candidate counts only if every inequality
margin is at least zero as computed and every equality margin is zero to within four
rounding errors of its terms. It can show that a point is not a minimum. It cannot
prove that one is, since it looks at the candidates that SLSQP and a random sample
give and at no others.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from optimizer_problems import QuadraticProblem
from scipy.optimize import minimize, nnls

EPSILON = float(np.finfo(np.float64).eps)
FEASIBILITY_SLACK = 1.0e-9
TOLERANCE_ON_A_STEP = 1.0e-7
JUDGED_RADII = (3.0e-7, 1.0e-6, 1.0e-5)


@dataclass(frozen=True)
class Verdict:
    """What the judge without slack says of a point."""

    moved: float
    """How far the point was moved to meet the constraints exactly, or ``nan`` if it cannot be."""
    polish: float
    """How much lower the lowest exactly feasible point within 1e-7 is."""
    falls: tuple[float, ...]
    """How much lower still the lowest exactly feasible point within each judged radius is."""
    noise: float
    """Eight rounding errors of the terms of the cost."""
    cost: float = float("nan")
    """The cost of the point that the falls are measured from."""
    measured_from: NDArray[np.float64] | None = field(default=None, compare=False)
    """That point, which is exactly feasible, if one was found."""
    found: tuple[NDArray[np.float64] | None, ...] = field(default=(), compare=False)
    """The lowest exactly feasible point found within each judged radius, or None."""

    @property
    def is_feasible(self) -> bool:
        """Tell whether an exactly feasible point was found within 1e-6."""
        return bool(np.isfinite(self.moved))

    @property
    def is_minimum(self) -> bool:
        """Tell whether nothing lower was found within the first judged radius."""
        return self.is_feasible and self.falls[0] <= 8.0 * self.noise


def _constraints(problem: QuadraticProblem) -> list[dict[str, object]]:
    """Return the constraints of a problem in the form SLSQP takes."""
    return [
        {
            "type": "eq" if problem.is_equality[row] else "ineq",
            "fun": lambda point, row=row: problem.margins(point)[row],
            "jac": lambda point, row=row: problem.jacobian(point)[row],
        }
        for row in range(problem.bounds.size)
    ]


def _descents(
    problem: QuadraticProblem,
    starts: list[NDArray[np.float64]],
    lowest: NDArray[np.float64],
    highest: NDArray[np.float64],
    tolerance: float,
) -> list[NDArray[np.float64]]:
    """Run SLSQP from every start within a box and return where each run ends."""
    ends = []
    for start in starts:
        try:
            with np.errstate(all="ignore"):
                found = minimize(
                    problem.cost,
                    start,
                    jac=problem.gradient,
                    bounds=list(zip(lowest, highest, strict=True)),
                    constraints=_constraints(problem),
                    method="SLSQP",
                    options={"ftol": tolerance, "maxiter": 300},
                )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        ends.append(np.clip(found.x, lowest, highest))
    return ends


def lowest_with_slack(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    radius: float,
    generator: np.random.Generator,
    start_count: int,
) -> float:
    """Return the lowest cost found within ``radius`` of a point, with a feasibility slack.

    The candidates are the ends of SLSQP from the point and from ``start_count - 1``
    random starts, 4000 random points and the corners of the box. One counts if it
    violates no constraint by more than `FEASIBILITY_SLACK`.
    """
    lowest = np.maximum(point - radius, 0.0)
    highest = np.minimum(point + radius, 1.0)
    size = problem.variable_count
    starts = [lowest + generator.random(size) * (highest - lowest) for _ in range(start_count)]
    starts[0] = np.clip(point, lowest, highest)
    candidates = _descents(problem, starts, lowest, highest, 1.0e-15)
    candidates += list(lowest + generator.random((4000, size)) * (highest - lowest))
    ends = np.meshgrid(*[[low, high] for low, high in zip(lowest, highest, strict=True)])
    candidates += list(np.array(ends).T.reshape(-1, size))
    costs = [
        problem.cost(candidate)
        for candidate in candidates
        if problem.violation(candidate) <= FEASIBILITY_SLACK
    ]
    return min(costs, default=float("inf"))


def independent_multipliers(
    problem: QuadraticProblem, point: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float, bool]:
    """Return the multipliers that best balance the gradient at a point.

    The constraints within 1e-6 of holding and the limits within 1e-6 take part, by
    least squares. With the multipliers come the largest component of the gradient
    that they leave and whether the gradients that take part are independent.
    """
    margins = problem.margins(point)
    is_active = problem.is_equality | (margins <= 1.0e-6)
    identity = np.eye(problem.variable_count)
    columns = [
        *problem.jacobian(point)[is_active],
        *identity[point <= 1.0e-6],
        *-identity[point >= 1.0 - 1.0e-6],
    ]
    multipliers = np.zeros(problem.bounds.size)
    gradient = problem.gradient(point)
    if not columns:
        return multipliers, float(np.max(np.abs(gradient), initial=0.0)), True
    matrix = np.array(columns).T
    solution = np.linalg.lstsq(matrix, gradient, rcond=None)[0]
    multipliers[is_active] = solution[: int(is_active.sum())]
    is_independent = int(np.linalg.matrix_rank(matrix, tol=1.0e-8)) == matrix.shape[1]
    return multipliers, float(np.max(np.abs(matrix @ solution - gradient))), is_independent


def margin_terms(problem: QuadraticProblem, point: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the sum of the magnitudes of the terms of each margin at a point."""
    size = np.abs(problem.displaced(point))
    bent = 0.5 * np.einsum("i,kij,j->k", size, np.abs(problem.bends), size)
    terms = np.abs(problem.rates) @ size + np.abs(problem.bounds) + bent
    return np.asarray(terms + problem.margin_floors)


def cost_noise(problem: QuadraticProblem, point: NDArray[np.float64]) -> float:
    """Return eight rounding errors of the sum of the magnitudes of the terms of the cost."""
    size = np.abs(problem.displaced(point))
    terms = np.abs(problem.slope) @ size + 0.5 * size @ np.abs(problem.curvature) @ size
    return float(8.0 * EPSILON * (terms + problem.cost_floor))


def is_exactly_feasible(problem: QuadraticProblem, point: NDArray[np.float64]) -> bool:
    """Tell whether a point is within the limits and meets every constraint as computed."""
    margins = problem.margins(point)
    allowed = 4.0 * EPSILON * margin_terms(problem, point)
    is_met = np.where(problem.is_equality, np.abs(margins) <= allowed, margins >= 0.0)
    return bool(np.all((point >= 0.0) & (point <= 1.0)) and np.all(is_met))


def shortest_step(
    rows: NDArray[np.float64], least: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Return the shortest step for which ``rows @ step >= least``, or None if there is none.

    Least distance programming by non-negative least squares: C. L. Lawson and R. J.
    Hanson, "Solving Least Squares Problems", SIAM (1995), chapter 23, section 4.
    """
    system = np.vstack([rows.T, least[None, :]])
    wanted = np.zeros(system.shape[0])
    wanted[-1] = 1.0
    try:
        weights, distance = nnls(system, wanted, maxiter=20 * system.shape[1])
    except RuntimeError:
        return None
    if distance <= 1.0e-10:
        return None
    residual = system @ weights - wanted
    return np.asarray(-residual[:-1] / residual[-1])


def onto_constraints(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    lowest: NDArray[np.float64],
    highest: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Bring a point onto the constraints exactly, within a box, or return None.

    Each of up to 60 steps is the shortest that puts every linearized inequality eight
    rounding errors inside its bound and every linearized equality on it. An inequality
    asks only for a rise, so two that nearly coincide do not ask for a long step.
    """
    point = np.clip(point, lowest, highest)
    identity = np.eye(problem.variable_count)
    for _ in range(60):
        if is_exactly_feasible(problem, point):
            return point
        margins = problem.margins(point)
        jacobian = problem.jacobian(point)
        inside = 8.0 * EPSILON * margin_terms(problem, point)
        target = np.where(problem.is_equality, 0.0, inside)
        rows = np.vstack([jacobian, -jacobian[problem.is_equality], identity, -identity])
        least = np.concatenate(
            [target - margins, margins[problem.is_equality], lowest - point, point - highest]
        )
        step = shortest_step(rows, least)
        if step is None:
            return None
        point = np.clip(point + step, lowest, highest)
    return point if is_exactly_feasible(problem, point) else None


def lowest_exactly_feasible(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    radius: float,
    generator: np.random.Generator,
    start_count: int,
    sample_count: int,
) -> tuple[float, NDArray[np.float64] | None]:
    """Return the lowest exactly feasible point found within ``radius`` of a point.

    The candidates are the ends of SLSQP from the point and from ``start_count - 1``
    random starts, and ``sample_count`` random points, each brought onto the constraints
    by `onto_constraints` and dropped if that fails.
    """
    lowest = np.maximum(point - radius, 0.0)
    highest = np.minimum(point + radius, 1.0)
    size = problem.variable_count
    candidates = [lowest + generator.random(size) * (highest - lowest) for _ in range(sample_count)]
    starts = [lowest + generator.random(size) * (highest - lowest) for _ in range(start_count)]
    starts[0] = np.clip(point, lowest, highest)
    candidates += _descents(problem, starts, lowest, highest, 1.0e-16)
    best_cost, best_point = float("inf"), None
    for candidate in candidates:
        exact = onto_constraints(problem, candidate, lowest, highest)
        if exact is not None and problem.cost(exact) < best_cost:
            best_cost, best_point = problem.cost(exact), exact
    return best_cost, best_point


def judge(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    generator: np.random.Generator,
    start_count: int = 16,
    sample_count: int = 800,
    radii: tuple[float, ...] = JUDGED_RADII,
    known: NDArray[np.float64] | None = None,
) -> Verdict:
    """Judge whether a point is within 1e-7 of a minimum over the exactly feasible points.

    The point is brought onto the constraints within 1e-6, then to the lowest exactly
    feasible point within 1e-7 of that, which allows for a constraint that holds it
    from within the tolerance on a step. The falls are measured from there, or from an
    exactly feasible point that is ``known`` within 1e-7 of the point, if that is lower.

    A point with a fall at the first radius is not thereby shown to be no minimum.
    """
    lowest, highest = np.maximum(point - 1.0e-6, 0.0), np.minimum(point + 1.0e-6, 1.0)
    reference = onto_constraints(problem, point, lowest, highest)
    if reference is None:
        reference = known
    if reference is None:
        return Verdict(float("nan"), float("nan"), (), float("nan"))
    cost, polished = lowest_exactly_feasible(
        problem, reference, TOLERANCE_ON_A_STEP, generator, start_count, sample_count
    )
    if polished is None or cost > problem.cost(reference):
        cost, polished = problem.cost(reference), reference
    if known is not None and problem.cost(known) < cost:
        cost, polished = problem.cost(known), known
    lowest = [
        lowest_exactly_feasible(problem, polished, radius, generator, start_count, sample_count)
        for radius in radii
    ]
    falls = tuple(cost - lowest_cost for lowest_cost, _ in lowest)
    return Verdict(
        moved=float(np.max(np.abs(reference - point))),
        polish=problem.cost(reference) - cost,
        falls=falls,
        noise=cost_noise(problem, polished),
        cost=cost,
        measured_from=polished,
        found=tuple(place for _, place in lowest),
    )
