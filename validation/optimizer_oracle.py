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
from itertools import product

import numpy as np
from numpy.typing import NDArray
from optimizer_problems import QuadraticProblem
from scipy.optimize import minimize, nnls

EPSILON = float(np.finfo(np.float64).eps)
FEASIBILITY_SLACK = 1.0e-9
TOLERANCE_ON_A_STEP = 1.0e-7
JUDGED_RADII = (3.0e-7, 1.0e-6, 1.0e-5)
# Where the steps of `onto_constraints` end beside a constraint, the floats this many spacings
# either way of each variable are tried, all of them together up to the second number of
# variables and one variable at a time beyond it.
NEIGHBOUR_SPACINGS = 2
NEIGHBOUR_VARIABLES = 5
# The line from an exactly feasible point to the point that a search wanted is halved this
# many times, which brings the two ends of what is left to neighbouring floats.
DRAWING_BACK_HALVINGS = 60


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


def _constraints(problem: "QuadraticProblem | _Scaled") -> list[dict[str, object]]:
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
    is_scaled: bool = False,
) -> list[NDArray[np.float64]]:
    """Run SLSQP from every start within a box and return where each run ends.

    SLSQP stops where the cost changes by less than ``tolerance``, as a number and not as a
    fraction, and counts a constraint as met where it is violated by less. With ``is_scaled``
    it is given the problem over the box (`scaled_within`): every variable from 0 to 1 across
    the box, and the cost and every margin over the most that each changes within it, so that
    the tolerance is a fraction of that. A problem whose cost changes by 1e-15 within a box
    of 1e-7 is then searched, where SLSQP given it as it is ends at its start.
    """
    scaled = scaled_within(problem, lowest, highest) if is_scaled else None
    given: QuadraticProblem | _Scaled = problem
    bounds = list(zip(lowest, highest, strict=True))
    if scaled is not None:
        given = scaled
        bounds = [(0.0, 1.0)] * problem.variable_count
    ends = []
    for start in starts:
        try:
            with np.errstate(all="ignore"):
                found = minimize(
                    given.cost,
                    start if scaled is None else scaled.shares(start),
                    jac=given.gradient,
                    bounds=bounds,
                    constraints=_constraints(given),
                    method="SLSQP",
                    options={"ftol": tolerance, "maxiter": 300},
                )
                end = found.x if scaled is None else scaled.placed(found.x)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        ends.append(np.clip(end, lowest, highest))
    return ends


def variations(
    problem: QuadraticProblem, lowest: NDArray[np.float64], highest: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64]]:
    """Bound how much the cost and each margin of a problem change within a box.

    Each bound is the gradient at the middle of the box times its width, in magnitudes, plus
    half of the second derivatives times the width twice. One that is zero is given as 1.
    """
    width = highest - lowest
    middle = 0.5 * (lowest + highest)
    of_the_cost = np.abs(problem.gradient(middle)) @ width
    of_the_cost += 0.5 * width @ np.abs(problem.curvature) @ width
    of_the_margins = np.abs(problem.jacobian(middle)) @ width
    of_the_margins += 0.5 * np.einsum("i,kij,j->k", width, np.abs(problem.bends), width)
    return (
        float(of_the_cost) if of_the_cost > 0.0 else 1.0,
        np.where(of_the_margins > 0.0, of_the_margins, 1.0),
    )


@dataclass(frozen=True)
class _Scaled:
    """A problem over a box, with its variables, its cost and its margins of the size of 1.

    A variable is given as its share of the way across the box, from 0 at the lowest corner
    to 1 at the highest, and the cost and each margin over how much they change within the
    box. The cost is counted from that at the middle of the box.
    """

    problem: QuadraticProblem
    lowest: NDArray[np.float64]
    width: NDArray[np.float64]
    cost_scale: float
    margin_scales: NDArray[np.float64]
    cost_at_the_middle: float

    @property
    def bounds(self) -> NDArray[np.float64]:
        """Return the bounds of the problem, for their number."""
        return self.problem.bounds

    @property
    def is_equality(self) -> NDArray[np.bool_]:
        """Return which constraints are equalities."""
        return self.problem.is_equality

    def shares(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a point of the problem as shares of the way across the box."""
        return np.asarray((point - self.lowest) / self.width)

    def placed(self, shares: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the point of the problem that shares of the way across the box give."""
        return np.asarray(self.lowest + shares * self.width)

    def cost(self, shares: NDArray[np.float64]) -> float:
        """Return the cost less that at the middle of the box, over its scale."""
        return (self.problem.cost(self.placed(shares)) - self.cost_at_the_middle) / self.cost_scale

    def gradient(self, shares: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the gradient of the scaled cost by the shares."""
        return np.asarray(self.problem.gradient(self.placed(shares)) * self.width / self.cost_scale)

    def margins(self, shares: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return every margin over its scale."""
        return np.asarray(self.problem.margins(self.placed(shares)) / self.margin_scales)

    def jacobian(self, shares: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the gradient of every scaled margin by the shares."""
        jacobian = self.problem.jacobian(self.placed(shares)) * self.width[None, :]
        return np.asarray(jacobian / self.margin_scales[:, None])


def scaled_within(
    problem: QuadraticProblem, lowest: NDArray[np.float64], highest: NDArray[np.float64]
) -> _Scaled:
    """Return a problem over a box, with its variables, cost and margins of the size of 1."""
    cost_scale, margin_scales = variations(problem, lowest, highest)
    middle = 0.5 * (lowest + highest)
    return _Scaled(
        problem, lowest, highest - lowest, cost_scale, margin_scales, problem.cost(middle)
    )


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
    rates, bounds, bends = problem.magnitudes
    bent = 0.5 * np.einsum("i,kij,j->k", size, bends, size)
    terms = rates @ size + bounds + bent
    return np.asarray(terms + problem.margin_floors)


def cost_noise(problem: QuadraticProblem, point: NDArray[np.float64]) -> float:
    """Return eight rounding errors of the sum of the magnitudes of the terms of the cost."""
    size = np.abs(problem.displaced(point))
    terms = np.abs(problem.slope) @ size + 0.5 * size @ np.abs(problem.curvature) @ size
    return float(8.0 * EPSILON * (terms + problem.cost_floor))


def is_exactly_feasible(problem: QuadraticProblem, point: NDArray[np.float64]) -> bool:
    """Tell whether a point is within the limits and meets every constraint as computed."""
    return _is_met(problem, point, problem.margins(point), margin_terms(problem, point))


def _is_met(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    margins: NDArray[np.float64],
    terms: NDArray[np.float64],
) -> bool:
    """Tell what `is_exactly_feasible` tells, from the margins at a point and their terms."""
    allowed = 4.0 * EPSILON * terms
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
    is_trying_neighbours: bool = False,
) -> NDArray[np.float64] | None:
    """Bring a point onto the constraints exactly, within a box, or return None.

    Each of up to 60 steps is the shortest that puts every linearized inequality eight
    rounding errors inside its bound and every linearized equality on it. An inequality
    asks only for a rise, so two that nearly coincide do not ask for a long step.

    A step that is shorter than the spacing of the variables changes nothing. With
    ``is_trying_neighbours`` the floats beside the point are then tried
    (`neighbouring_feasible`), which the judge asks for the point that it judges. For a
    candidate of a search it does not: one that cannot be brought on is dropped.
    """
    point = np.clip(point, lowest, highest)
    identity = np.eye(problem.variable_count)
    for _ in range(60):
        margins = problem.margins(point)
        terms = margin_terms(problem, point)
        if _is_met(problem, point, margins, terms):
            return point
        jacobian = problem.jacobian(point)
        inside = 8.0 * EPSILON * terms
        target = np.where(problem.is_equality, 0.0, inside)
        rows = np.vstack([jacobian, -jacobian[problem.is_equality], identity, -identity])
        least = np.concatenate(
            [target - margins, margins[problem.is_equality], lowest - point, point - highest]
        )
        step = shortest_step(rows, least)
        if step is None:
            return None
        moved = np.clip(point + step, lowest, highest)
        if np.array_equal(moved, point):
            # The step is shorter than the spacing of the variables, and changes nothing.
            if not is_trying_neighbours:
                return None
            return neighbouring_feasible(problem, point, lowest, highest)
        point = moved
    return point if is_exactly_feasible(problem, point) else None


def neighbouring_feasible(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    lowest: NDArray[np.float64],
    highest: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Return the lowest exactly feasible point among the floats beside a point, or None.

    The floats are those up to `NEIGHBOUR_SPACINGS` spacings either way of each variable,
    within a box: every combination of them for up to `NEIGHBOUR_VARIABLES` variables, and
    one variable at a time for more. A spacing is that of the floats above the variable, so
    that below a power of two, where they are twice as dense, every second float is tried.
    Where a point violates a constraint by less than a step of a spacing changes its margin,
    no step onto the constraint moves it, and an exactly feasible float may still lie beside
    it.
    """
    offsets = range(-NEIGHBOUR_SPACINGS, NEIGHBOUR_SPACINGS + 1)
    size = point.size
    if size <= NEIGHBOUR_VARIABLES:
        shifts = [np.array(shift, dtype=np.float64) for shift in product(offsets, repeat=size)]
    else:
        shifts = [offset * np.eye(size)[index] for index in range(size) for offset in offsets]
    spacing = np.spacing(np.maximum(np.abs(point), np.finfo(np.float64).tiny))
    best, best_cost = None, float("inf")
    for shift in shifts:
        place = np.clip(point + shift * spacing, lowest, highest)
        if is_exactly_feasible(problem, place) and problem.cost(place) < best_cost:
            best, best_cost = place, problem.cost(place)
    return best


def drawn_back(
    problem: QuadraticProblem, wanted: NDArray[np.float64], exact: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return an exactly feasible point on the line from a feasible point toward a wanted one.

    `onto_constraints` puts a point eight rounding errors inside every inequality, which costs
    that much times the multiplier of the constraint. The line from ``exact``, which is exactly
    feasible, to ``wanted``, which need not be, is halved `DRAWING_BACK_HALVINGS` times, keeping
    the half whose near end is exactly feasible. The point returned is ``exact`` or lies between
    the two, and is exactly feasible. It is the feasible point of the line that is nearest to
    ``wanted`` where the feasible part of the line is one stretch, and the end of one of its
    stretches where a constraint that bends cuts the line more than once.
    """
    if is_exactly_feasible(problem, wanted):
        return wanted
    feasible, beyond = 0.0, 1.0
    best = exact
    for _ in range(DRAWING_BACK_HALVINGS):
        share = 0.5 * (feasible + beyond)
        trial = exact + share * (wanted - exact)
        if is_exactly_feasible(problem, trial):
            feasible, best = share, trial
        else:
            beyond = share
    return best


def lowest_exactly_feasible(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    radius: float,
    generator: np.random.Generator,
    start_count: int,
    sample_count: int,
    is_precise: bool = False,
) -> tuple[float, NDArray[np.float64] | None]:
    """Return the lowest exactly feasible point found within ``radius`` of a point.

    The candidates are the ends of SLSQP from the point and from ``start_count - 1``
    random starts, and ``sample_count`` random points, each brought onto the constraints
    by `onto_constraints` and dropped if that fails.

    With ``is_precise`` SLSQP is run from every start once more, given the problem over the
    box of the radius (`_descents`), and the lowest of the candidates is drawn back toward
    where its search ended (`drawn_back`). The judge asks that of the search for the point
    that it measures from, within 1e-7: what that search misses of the lowest point there
    shows as a fall within every radius, where a wider search comes upon it.
    """
    lowest = np.maximum(point - radius, 0.0)
    highest = np.minimum(point + radius, 1.0)
    size = problem.variable_count
    candidates = [lowest + generator.random(size) * (highest - lowest) for _ in range(sample_count)]
    starts = [lowest + generator.random(size) * (highest - lowest) for _ in range(start_count)]
    starts[0] = np.clip(point, lowest, highest)
    candidates += _descents(problem, starts, lowest, highest, 1.0e-16)
    if is_precise:
        candidates += _descents(problem, starts, lowest, highest, 1.0e-16, is_scaled=True)
    best_cost, best_point, wanted = float("inf"), None, None
    for candidate in candidates:
        exact = onto_constraints(problem, candidate, lowest, highest)
        if exact is not None and problem.cost(exact) < best_cost:
            best_cost, best_point, wanted = problem.cost(exact), exact, candidate
    if best_point is None or wanted is None or not is_precise:
        return best_cost, best_point
    nearer = drawn_back(problem, np.clip(wanted, lowest, highest), best_point)
    if problem.cost(nearer) < best_cost:
        best_cost, best_point = problem.cost(nearer), nearer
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

    Where no step brings the point onto the constraints because the step is shorter than
    the spacing of its variables, the floats beside it are tried. The search within 1e-7 is
    the precise one of `lowest_exactly_feasible`. And where the search of a radius finds a
    point that is within 1e-7 of the point brought onto the constraints, and lower than
    what the search within 1e-7 found, that is the point which the falls are measured from
    (`lowest_within_tolerance`): it is no lower point beside the one judged. What the
    search of one radius finds counts within every radius that holds it (`within_each`).

    A point with a fall at the first radius is not thereby shown to be no minimum.
    """
    lowest, highest = np.maximum(point - 1.0e-6, 0.0), np.minimum(point + 1.0e-6, 1.0)
    reference = onto_constraints(problem, point, lowest, highest, is_trying_neighbours=True)
    if reference is None:
        reference = known
    if reference is None:
        return Verdict(float("nan"), float("nan"), (), float("nan"))
    cost, polished = lowest_exactly_feasible(
        problem, reference, TOLERANCE_ON_A_STEP, generator, start_count, sample_count, True
    )
    if polished is None or cost > problem.cost(reference):
        cost, polished = problem.cost(reference), reference
    if known is not None and problem.cost(known) < cost:
        cost, polished = problem.cost(known), known
    searched = [
        lowest_exactly_feasible(problem, polished, radius, generator, start_count, sample_count)
        for radius in radii
    ]
    within = within_each(searched, polished, radii)
    cost, polished = lowest_within_tolerance(within, reference, cost, polished)
    falls = tuple(cost - lowest_cost for lowest_cost, _ in within)
    return Verdict(
        moved=float(np.max(np.abs(reference - point))),
        polish=problem.cost(reference) - cost,
        falls=falls,
        noise=cost_noise(problem, polished),
        cost=cost,
        measured_from=polished,
        found=tuple(place for _, place in within),
    )


Found = tuple[float, NDArray[np.float64] | None]


def within_each(
    searched: list[Found], centre: NDArray[np.float64], radii: tuple[float, ...]
) -> list[Found]:
    """Return the lowest point that any search found within each radius, after its cost.

    ``searched`` has what the search of each radius found about ``centre``. A point that the
    search of one radius found lies within every radius that is not smaller than its
    distance from the centre, and counts there: what is lowest within a radius is no higher
    than what is lowest within a smaller one.
    """
    found = [(cost, place) for cost, place in searched if place is not None]
    lowest: list[Found] = []
    for radius, own in zip(radii, searched, strict=True):
        inside = [
            (cost, place)
            for cost, place in found
            if float(np.max(np.abs(place - centre))) <= radius
        ]
        lowest.append(min(inside, key=lambda pair: pair[0], default=own))
    return lowest


def lowest_within_tolerance(
    lowest: list[Found],
    reference: NDArray[np.float64],
    cost: float,
    polished: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    """Return the lowest point within 1e-7 of a reference that any search found, after its cost.

    ``cost`` and ``polished`` are those of the lowest point that the search within 1e-7 of the
    reference found. A wider search can end at a lower point that is within 1e-7 of the
    reference too. That is the point which the search within 1e-7 was for, and no lower point
    beside the result: the falls are measured from it.
    """
    for lowest_cost, place in lowest:
        if place is None:
            continue
        is_near = np.max(np.abs(place - reference)) <= TOLERANCE_ON_A_STEP
        if is_near and lowest_cost < cost:
            cost, polished = lowest_cost, place
    return cost, polished
