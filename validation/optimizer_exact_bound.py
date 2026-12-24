"""A proof in rational arithmetic that nothing feasible near a point is much lower than it.

The judge of ``optimizer_oracle.py`` searches for a lower point, and rounding errors of the
cost set how small a fall it can see. Where it cannot tell, `is_proven_within` may: it bounds
the cost of every feasible point within a radius from below, without rounding.

It is the identity of section 13.7 of ``docs/validation.md``. For a quadratic cost and quadratic
margins, any multipliers ``m`` and any feasible step ``d`` from ``x``,

``cost(x + d) - cost(x) = sum_i m_i (margin_i(x + d) - margin_i(x)) + r @ d + d @ L @ d / 2``,

with ``r`` and ``L`` the gradient at ``x`` and the second derivatives of the Lagrangian for those
multipliers. The margins at ``x + d`` are zero for what holds with equality, and not negative for
an inequality, whose multiplier has to be not negative either. What is left is a quadratic in
``d``, which `least_change` bounds over a box. The multipliers are found by a search in
floating-point numbers, which can only make the proof fail: what it finds is evaluated without
rounding. Where no multipliers do for the whole box, it is cut in two.
"""

import heapq
import itertools
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from optimizer_problems import QuadraticProblem
from scipy.optimize import minimize

Box = list[tuple[Fraction, Fraction]]

# How many boxes a proof may take before it is given up, and from how many places the search
# for the multipliers of the first box and of a later one begins.
MOST_BOXES = 60
FIRST_STARTS = 12
LATER_STARTS = 6


class Hold(NamedTuple):
    """Which constraints and which limits hold a point."""

    constraints: NDArray[np.bool_]
    limits: NDArray[np.bool_]


def exact(values: ArrayLike) -> NDArray[np.object_]:
    """Return the rational numbers that floating-point numbers are."""
    floats = np.asarray(values, dtype=np.float64)
    rationals = np.empty(floats.shape, dtype=np.object_)
    rationals.flat = [Fraction(float(value)) for value in floats.flat]
    return rationals


def exact_margins(problem: QuadraticProblem, point: NDArray[np.float64]) -> NDArray[np.object_]:
    """Return the margin of every constraint at a point, without rounding."""
    place, bends = exact(point), exact(problem.bends)
    if problem.centre is not None:
        place = place - exact(problem.centre)
    bent = np.array([place @ bend @ place / 2 for bend in bends], dtype=np.object_)
    return np.asarray(exact(problem.rates) @ place - exact(problem.bounds) + bent)


def least_change(second: NDArray[Any], slope: NDArray[Any], is_one_sided: list[bool]) -> Any:
    """Bound ``slope @ d + d @ second @ d / 2`` from below over a box of steps.

    The components of ``d`` are between -1 and 1, and those that are one-sided between 0 and 1.
    The variables that curve upward are taken off one by one, the one of the largest curvature
    first. Each is put where it makes the sum least, whatever the others are and however far
    that is, which changes the slope and the second derivatives of the others. At each stage
    every term of those that are left can be taken at its least instead, which is a bound as
    well, and the highest of these is returned: a variable whose curvature is a rounding error
    would be put much further away than 1. The bound has no rounding error where the numbers
    are rational.
    """
    second, slope = second.copy(), slope.copy()
    zero: Any = Fraction(0) if slope.dtype == np.object_ else 0.0
    taken_off = zero
    left = list(range(slope.size))
    bounds = []
    while True:
        bound = taken_off
        both_ways = [index for index in left if not is_one_sided[index]]
        for place, index in enumerate(both_ways):
            bound -= abs(slope[index]) + max(-second[index, index], zero) / 2
            bound -= sum(map(abs, second[index, both_ways[:place]]), zero)
        for index in left:
            if is_one_sided[index]:
                against = sum(map(abs, second[index, both_ways]), zero)
                for other in left:
                    if is_one_sided[other]:
                        against += max(-second[index, other], zero) / 2
                bound += min(slope[index] - against, zero)
        bounds.append(bound)
        upward = [index for index in left if second[index, index] > 0]
        if not upward:
            return max(bounds)
        taken = max(upward, key=lambda index: second[index, index])
        left.remove(taken)
        curvature, coupled = second[taken, taken], second[taken, left]
        taken_off -= slope[taken] ** 2 / (2 * curvature)
        slope[left] = slope[left] - coupled * (slope[taken] / curvature)
        second[np.ix_(left, left)] -= np.multiply.outer(coupled, coupled) / curvature


class _Steps:
    """The feasible steps from a point within a radius, and what they change the cost by.

    A step is a combination of some of the variables and of the products of the gradients of
    what clearly holds the point with it, which are small where those constraints curve.
    """

    def __init__(
        self,
        problem: QuadraticProblem,
        point: NDArray[np.float64],
        multipliers: NDArray[np.float64],
        hold: Hold,
        radius: float,
        is_kept: bool,
    ) -> None:
        """Take the problem in the variables of the steps, without rounding."""
        curvature, bends, place, self.multipliers = map(
            exact, (problem.curvature, problem.bends, point, multipliers)
        )
        reach = Fraction(radius)
        jacobian = exact(problem.rates) + bends @ place
        self.margins = exact_margins(problem, point)
        self.is_equality = problem.is_equality | (hold.constraints & is_kept)
        is_on_a_limit = (point == 0.0) | (point == 1.0)
        names = [index for index in range(point.size) if not (is_kept and hold.limits[index])]
        along = exact(np.eye(point.size))[:, names]
        across = exact(np.zeros((point.size, 0)))
        ranges: Box = []
        for row in np.flatnonzero(hold.constraints):
            rates = jacobian[row] @ along
            if not any(rates):
                continue
            largest = max(map(abs, rates))
            curved = [sum(map(abs, column), Fraction(0)) for column in (bends[row] @ along).T]
            # Solve for a variable that does not curve the constraint, if one is at hand.
            taken = min(
                (index for index in range(len(names)) if 4 * abs(rates[index]) >= largest),
                key=lambda index: (is_on_a_limit[names[index]], curved[index], -abs(rates[index])),
            )
            others = [index for index in range(len(names)) if index != taken]
            solved = along[:, taken] / rates[taken]
            across = np.hstack(
                [across - np.multiply.outer(solved, jacobian[row] @ across), solved[:, None]]
            )
            along = along[:, others] - np.multiply.outer(solved, rates[others])
            names = [names[index] for index in others]
            furthest = reach * sum(map(abs, jacobian[row]), Fraction(0))
            by_the_curve = reach**2 * sum(map(abs, bends[row].flat), Fraction(0)) / 2
            least = min(by_the_curve + abs(self.margins[row]), furthest)
            ranges.append((-least, least if self.is_equality[row] else furthest))
        self.box: Box = [
            (
                Fraction(0) if point[index] == 0.0 else -reach,
                Fraction(0) if point[index] == 1.0 else reach,
            )
            for index in names
        ] + ranges
        basis = np.hstack([along, across])
        self.slope = basis.T @ (curvature @ place + exact(problem.slope))
        self.rates = jacobian @ basis
        self.second = basis.T @ curvature @ basis
        self.bends = np.array([basis.T @ bend @ basis for bend in bends], dtype=np.object_)
        # In floating-point numbers from the products that are exact: their terms may cancel.
        self.near_slope = (self.slope - self.multipliers @ self.rates).astype(np.float64)
        self.near_second = (
            self.second - np.tensordot(self.multipliers, self.bends, axes=1)
        ).astype(np.float64)
        self.near_multipliers = self.multipliers.astype(np.float64)
        self.near_margins = self.margins.astype(np.float64)
        self.near_rates = self.rates.astype(np.float64)
        self.near_bends = self.bends.astype(np.float64)

    def _bound(
        self, slope: NDArray[Any], second: NDArray[Any], constant: Any, box: Box, kind: type
    ) -> Any:
        """Bound the change of the cost over a box of the variables of the steps."""
        is_one_sided = [not low < 0 < high for low, high in box]
        nearest = [Fraction(0) if low < 0 < high else min(low, high, key=abs) for low, high in box]
        widths = [
            max(-low, high) if low < 0 < high else low + high - 2 * near
            for (low, high), near in zip(box, nearest, strict=True)
        ]
        start, width = np.array(nearest, dtype=kind), np.array(widths, dtype=kind)
        turned = second @ start
        constant = constant + slope @ start + start @ turned / 2
        scaled = second * np.multiply.outer(width, width)
        return constant + least_change(scaled, (slope + turned) * width, is_one_sided)

    def allowed(self, shift: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a change of the multipliers that leaves none of an inequality negative."""
        return np.where(self.is_equality, shift, np.maximum(shift, -self.near_multipliers))

    def near_bound(self, shift: NDArray[np.float64], box: Box) -> float:
        """Bound the change with multipliers changed by a shift, but for rounding errors."""
        return float(
            self._bound(
                self.near_slope - shift @ self.near_rates,
                self.near_second - np.tensordot(shift, self.near_bends, axes=1),
                -float((self.near_multipliers + shift) @ self.near_margins),
                box,
                np.float64,
            )
        )

    def exact_bound(self, shift: NDArray[np.float64], box: Box) -> Fraction:
        """Bound the change with multipliers changed by a shift, without rounding."""
        changed = self.multipliers + exact(shift)
        changed = np.where(self.is_equality, changed, np.maximum(changed, Fraction(0)))
        bound: Fraction = self._bound(
            self.slope - changed @ self.rates,
            self.second - np.tensordot(changed, self.bends, axes=1),
            -(changed @ self.margins),
            box,
            np.object_,
        )
        return bound


def _best_shift(
    steps: _Steps,
    box: Box,
    shift: NDArray[np.float64],
    searched: NDArray[np.intp],
    goal: float,
    start_count: int,
    generator: np.random.Generator,
) -> tuple[float, NDArray[np.float64]]:
    """Search for the change of the multipliers that gives a box the highest bound.

    By the simplex method of Nelder and Mead over the logarithms of the changes of the
    multipliers ``searched``, from a given change and from random ones of either sign.
    """
    nothing = np.zeros(shift.size)
    best = max((steps.near_bound(tried, box), tuple(tried)) for tried in (nothing, shift))
    for start in range(start_count):
        if best[0] >= goal:
            break
        known = np.array(best[1])[searched]
        signs = np.sign(generator.normal(size=searched.size))
        begin = generator.uniform(-10.0, -5.0, searched.size)
        if start == 0 and np.any(known):
            signs = np.where(known < 0.0, -1.0, 1.0)
            begin = np.log10(np.maximum(np.abs(known), 1.0e-12))

        def changed(
            logarithms: NDArray[np.float64], signs: NDArray[np.float64] = signs
        ) -> NDArray[np.float64]:
            full = np.zeros(shift.size)
            full[searched] = signs * 10.0 ** np.clip(logarithms, -30.0, 0.3)
            return steps.allowed(full)

        found = minimize(
            lambda logarithms, changed=changed: (
                -1.0e14 * steps.near_bound(changed(logarithms), box)
            ),
            begin,
            method="Nelder-Mead",
            options={"maxiter": 150 * searched.size, "xatol": 1.0e-3, "fatol": 1.0e-4},
        )
        tried = changed(found.x)
        best = max(best, (steps.near_bound(tried, box), tuple(tried)))
    return best[0], np.array(best[1])


def _is_proven_from(
    steps: _Steps, searched: NDArray[np.intp], radius: float, limit: float, start: int
) -> bool:
    """Tell whether a proof is found from one start of the search for its multipliers.

    ``start`` seeds the random places from which that search begins for each box. A bound that
    is found is worked out in rational arithmetic, whatever the start.
    """
    generator = np.random.default_rng(start)
    goal = -0.9 * limit
    nothing = np.zeros(steps.multipliers.size)
    bound, shift = _best_shift(steps, steps.box, nothing, searched, goal, FIRST_STARTS, generator)
    order = itertools.count()
    boxes = [(bound, next(order), steps.box, shift)]
    for _ in range(MOST_BOXES):
        bound, _, box, shift = heapq.heappop(boxes)
        if bound >= goal and steps.exact_bound(shift, box) >= -Fraction(limit):
            if not boxes:
                return True
            continue
        cuts = []
        for index, (low, high) in enumerate(box):
            if float(high - low) < 1.0e-9 * radius:
                continue
            middle = Fraction(0) if low < 0 < high else (low + high) / 2
            halves = [
                [*box[:index], part, *box[index + 1 :]] for part in ((low, middle), (middle, high))
            ]
            tried = [
                _best_shift(steps, half, shift, searched, goal, 1, generator) for half in halves
            ]
            cuts.append((sum(min(value, 0.0) for value, _ in tried), index, halves))
        if not cuts:
            return False
        for half in max(cuts)[2]:
            value, found = _best_shift(steps, half, shift, searched, goal, LATER_STARTS, generator)
            heapq.heappush(boxes, (value, next(order), half, found))
    return False


def is_proven_within(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    multipliers: NDArray[np.float64],
    hold: Hold,
    radius: float,
    limit: float,
    is_kept: bool,
    other_starts: int = 0,
) -> bool:
    """Tell whether no feasible point near a point is proven to be lower by more than a limit.

    The feasible points are those within ``radius`` of ``point`` in every variable. With
    ``is_kept`` they are also on every constraint and limit of ``hold``. The multipliers are
    those of a proof of the point, from which the search begins. A problem that has such a
    point is never proven, and one that has none may not be: the proof is given up after
    `MOST_BOXES` boxes. Whether the search finds the multipliers depends on the random places
    that it begins from, and on how the machine rounds its sums. It is made with the seed 0 of
    those places and, where that finds none, with the seeds 1 to ``other_starts``.
    """
    if limit < 0.0:
        return False
    steps = _Steps(problem, point, multipliers, hold, radius, is_kept)
    is_curved = np.any(problem.bends != 0.0, axis=(1, 2))
    searched = np.flatnonzero(is_curved | ~steps.is_equality)
    if searched.size == 0:
        return steps.exact_bound(np.zeros(multipliers.size), steps.box) >= -Fraction(limit)
    return any(
        _is_proven_from(steps, searched, radius, limit, start) for start in range(1 + other_starts)
    )
