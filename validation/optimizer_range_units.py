r"""A battery of the ranges of the multipliers where the units are far apart, for section 13.6.

Run it from the root of the repository, with a seed and the number of draws of each row::

    uv run python -W ignore validation/optimizer_range_units.py 2026 300

`bforge._active_set._multiplier_ranges` finds, at a point where the gradients of the
constraints that hold depend on one another, how far each multiplier can go with the
gradient of the minimized quantity still balanced. Each problem drawn here is such a
point, written so that every number of it is exact in floating point: linear margins
that vanish there, multipliers, and the pulls of the minimized quantity on the limits
that hold variables. The minimized quantity is linear, with the gradient that those
multipliers and pulls balance, so that the tolerance within which a multiplier is known
is its rounding alone. A draw whose gradient is not exact is passed over.

There are two families:

``units``
    The gradients are small integers, with dependences, times a power of two for each
    constraint and one for each variable, drawn between ``-bits`` and ``bits`` for the
    numbers of `BITS`. A multiplier is a small integer in the unit of its constraint,
    and a pull in that of its variable.

``pulls``
    The gradients along the free variables are small integers with dependences. Along
    each variable that a limit holds they are a combination of those, which no shift
    of the multipliers changes, plus ``2**-power`` times small integers, for the
    numbers of `POWERS`: the change of the pull on that limit is then the difference
    of terms ``2**power`` times larger.

The judgement takes nothing from `bforge`. `exact_ranges` finds the ranges in exact
rational arithmetic: the multipliers that add up to nothing along the free variables,
the conditions that no inequality has a multiplier of the wrong sign and that no limit
is pulled the wrong way, and for each end the least bound over the sets of independent
conditions whose shares give it and are not negative. An end counts as right where it is
infinite with the exact one, or within `TOLERANCE` of the largest of the magnitudes of
the two exact ends and of the multiplier. It may also be ``nan``, which says that it
is not resolved, and which is counted apart. Anything else is a wrong number.

For each row the script prints how many problems have every end right, how many have
an end that is ``nan`` and none wrong, and how many have a wrong end, and it fails if
any has.
"""

import math
import sys
from fractions import Fraction
from itertools import combinations
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from optimizer_range_ends import exact_shares

from bforge._active_set import ScaledProblem, _expand, _multiplier_ranges

BITS = (0, 7, 13, 20, 27, 34, 40, 50)
POWERS = (0, 6, 12, 18, 24, 28, 31)
TOLERANCE = 1.0e-6


class Corner(NamedTuple):
    """A point at which linear margins vanish and multipliers balance a gradient."""

    rows: NDArray[np.float64]
    """The gradient of each margin, one row per constraint."""
    multipliers: NDArray[np.float64]
    """The multiplier of each constraint."""
    pulls: NDArray[np.float64]
    """For each variable, what is left of the gradient: zero for a free variable."""
    limit_sign: NDArray[np.int64]
    """For each variable, 1 on its lower limit, -1 on its upper limit, 0 if free."""
    is_equality: NDArray[np.bool_]
    """Which constraints are equalities."""


def draw_multipliers(
    generator: np.random.Generator, is_equality: NDArray[np.bool_]
) -> NDArray[np.int64]:
    """Draw a whole multiplier for each constraint.

    Parameters
    ----------
    generator : numpy.random.Generator
        The source of the draws.
    is_equality : NDArray[np.bool_]
        Which constraints are equalities.

    Returns
    -------
    NDArray[np.int64]
        For an inequality zero, a third of the time, or 1 to 4. For an equality -4
        to 4.
    """
    count = is_equality.size
    whole = np.where(generator.random(count) < 0.35, 0, generator.integers(1, 5, count))
    return np.asarray(np.where(is_equality, generator.integers(-4, 5, count), whole))


def draw_dependent_rows(
    generator: np.random.Generator, constraint_count: int, variable_count: int
) -> NDArray[np.int64]:
    """Draw gradients of small integers that depend on one another.

    Parameters
    ----------
    generator : numpy.random.Generator
        The source of the draws.
    constraint_count : int
        The number of gradients.
    variable_count : int
        The number of variables.

    Returns
    -------
    NDArray[np.int64]
        One row per gradient: combinations, with whole coefficients from -2 to 2, of
        1 to ``constraint_count`` rows of integers from -3 to 3. Half the time one
        row is drawn anew, independent of the others.
    """
    base_count = int(generator.integers(1, constraint_count + 1))
    base = generator.integers(-3, 4, (base_count, variable_count))
    rows = generator.integers(-2, 3, (constraint_count, base_count)) @ base
    if generator.random() < 0.5:
        rows[int(generator.integers(0, constraint_count))] = generator.integers(
            -3, 4, variable_count
        )
    return np.asarray(rows)


def draw_units(generator: np.random.Generator, bits: int) -> Corner | None:
    """Draw a corner whose constraints and variables are in units far apart.

    Parameters
    ----------
    generator : numpy.random.Generator
        The source of the draws.
    bits : int
        The unit of each constraint and of each variable is 2 to a whole power drawn
        between ``-bits`` and ``bits``.

    Returns
    -------
    Corner or None
        A corner of 2 to 6 constraints in 2 to 5 variables, half of them on a limit,
        with one constraint in five an equality. ``None`` where a gradient is zero.
    """
    variable_count = int(generator.integers(2, 6))
    constraint_count = int(generator.integers(2, 7))
    limit_sign = generator.choice([0, 0, 1, -1], variable_count)
    whole_rows = draw_dependent_rows(generator, constraint_count, variable_count)
    if np.any(np.all(whole_rows == 0, axis=1)):
        return None
    of_constraints = generator.integers(-bits, bits + 1, constraint_count)
    of_variables = generator.integers(-bits, bits + 1, variable_count)
    is_equality = generator.random(constraint_count) < 0.2
    multipliers = draw_multipliers(generator, is_equality) * 2.0**-of_constraints
    is_pulled = generator.random(variable_count) >= 0.3
    pulls = limit_sign * is_pulled * generator.integers(1, 5, variable_count)
    return Corner(
        whole_rows * 2.0 ** (of_constraints[:, None] + of_variables[None, :]),
        multipliers,
        pulls * 2.0**of_variables,
        limit_sign,
        is_equality,
    )


def draw_pulls(generator: np.random.Generator, power: int) -> Corner | None:
    """Draw a corner where the pulls on the limits change by sums that cancel.

    Parameters
    ----------
    generator : numpy.random.Generator
        The source of the draws.
    power : int
        The change of a pull is the difference of terms ``2**power`` times larger.

    Returns
    -------
    Corner or None
        A corner of 2 to 6 constraints in 1 to 4 free variables and 1 to 3 variables on
        a limit, with one constraint in five an equality. Half the time each variable
        is in a unit of 2 to a whole power between -6 and 6. ``None`` where a gradient
        is zero along the free variables.
    """
    free_count = int(generator.integers(1, 5))
    held_count = int(generator.integers(1, 4))
    constraint_count = int(generator.integers(2, 7))
    along_free = draw_dependent_rows(generator, constraint_count, free_count)
    if np.any(np.all(along_free == 0, axis=1)):
        return None
    weights = generator.integers(-2, 3, (free_count, held_count))
    beside = generator.integers(-3, 4, (constraint_count, held_count))
    along_held = along_free @ weights + 2.0**-power * beside
    count = free_count + held_count
    is_scaled = generator.random() < 0.5
    of_variables = generator.integers(-6, 7, count) if is_scaled else np.zeros(count, dtype=int)
    limit_sign = np.concatenate(
        [np.zeros(free_count, dtype=int), generator.choice([1, -1], held_count)]
    )
    is_equality = generator.random(constraint_count) < 0.2
    multipliers = draw_multipliers(generator, is_equality).astype(np.float64)
    is_pulled = generator.random(count) >= 0.3
    pulls = limit_sign * is_pulled * generator.integers(1, 5, count)
    return Corner(
        np.hstack([along_free, along_held]) * 2.0 ** of_variables[None, :],
        multipliers,
        pulls * 2.0**of_variables,
        limit_sign,
        is_equality,
    )


def exact(values: NDArray[np.float64]) -> list[Fraction]:
    """Give floats as the rationals that they are.

    Parameters
    ----------
    values : NDArray[np.float64]
        The floats, in one dimension.

    Returns
    -------
    list of Fraction
        One for each.
    """
    return [Fraction(float(value)) for value in values]


def balanced_gradient(corner: Corner) -> NDArray[np.float64] | None:
    """Find the gradient that the multipliers and the pulls of a corner balance.

    Parameters
    ----------
    corner : Corner
        The corner.

    Returns
    -------
    NDArray[np.float64] or None
        The gradients of the margins, each times its multiplier, plus the pulls.
        ``None`` where floating point does not give that sum to the letter.
    """
    gradient = corner.multipliers @ corner.rows + corner.pulls
    multipliers = exact(corner.multipliers)
    for found, column, pull in zip(gradient, corner.rows.T, corner.pulls, strict=True):
        terms = (share * rate for share, rate in zip(multipliers, exact(column), strict=True))
        if Fraction(float(found)) != sum(terms, Fraction(float(pull))):
            return None
    return np.asarray(gradient, dtype=np.float64)


def found_ranges(corner: Corner, gradient: NDArray[np.float64]) -> NDArray[np.float64]:
    """Find the ranges of the multipliers of a corner with `_multiplier_ranges`.

    Parameters
    ----------
    corner : Corner
        The corner.
    gradient : NDArray[np.float64]
        The gradient of the minimized quantity, which is linear.

    Returns
    -------
    NDArray[np.float64]
        The lower and the upper end for each constraint, one row each.
    """
    rows, slope = jnp.asarray(corner.rows), jnp.asarray(gradient)
    point = np.where(corner.limit_sign == 0, 0.5, np.where(corner.limit_sign > 0, 0.0, 1.0))
    centre = jnp.asarray(point)

    def margins(place: jax.Array) -> jax.Array:
        return rows @ (place - centre)

    def objective(place: jax.Array) -> jax.Array:
        return slope @ place

    problem = ScaledProblem(
        objective_and_gradient=jax.value_and_grad(objective),
        objective_hessian=jax.hessian(objective),
        margins=margins,
        margins_jacobian=jax.jacfwd(margins),
        margins_hessian=jax.jacfwd(jax.jacfwd(margins)),
        is_equality=corner.is_equality,
        offsets=np.zeros(point.size),
    )
    return _multiplier_ranges(_expand(problem, point, 1.0), corner.multipliers)


def exact_null_space(columns: list[list[Fraction]]) -> list[list[Fraction]]:
    """Find the multipliers that add up to nothing along some variables, in exact arithmetic.

    Parameters
    ----------
    columns : list of list of Fraction
        For each of those variables, the component of every gradient along it.

    Returns
    -------
    list of list of Fraction
        Independent sets of multipliers, one number per constraint each, for which
        the gradients, each times its multiplier, add up to zero along every one of
        the variables. Every other such set is a combination of them.
    """
    rows = [row[:] for row in columns]
    count = len(rows[0])
    pivots: list[int] = []
    for column in range(count):
        place = len(pivots)
        pivot = next((row for row in range(place, len(rows)) if rows[row][column] != 0), None)
        if pivot is None:
            continue
        rows[place], rows[pivot] = rows[pivot], rows[place]
        rows[place] = [entry / rows[place][column] for entry in rows[place]]
        for row, entries in enumerate(rows):
            if row != place and entries[column] != 0:
                factor = entries[column]
                rows[row] = [
                    entry - factor * above
                    for entry, above in zip(entries, rows[place], strict=True)
                ]
        pivots.append(column)
    basis = []
    for free in (column for column in range(count) if column not in pivots):
        vector = [Fraction(0)] * count
        vector[free] = Fraction(1)
        for place, column in enumerate(pivots):
            vector[column] = -rows[place][free]
        basis.append(vector)
    return basis


def exact_furthest(
    gains: list[Fraction], conditions: list[list[Fraction]], room: list[Fraction]
) -> Fraction | None:
    """Find the largest value of a linear function under linear conditions, in exact arithmetic.

    Parameters
    ----------
    gains : list of Fraction
        The rate at which each unknown raises the function.
    conditions : list of list of Fraction
        One row for each condition: the rate at which each unknown raises its quantity.
    room : list of Fraction
        The most by which each of those quantities may rise, none negative.

    Returns
    -------
    Fraction or None
        The least, over the sets of independent conditions whose shares give the
        function and are not negative, of the rooms times the shares. ``None`` where
        there is no such set: nothing then bounds the function.
    """
    if not any(gains):
        return Fraction(0)
    felt = [place for place, row in enumerate(conditions) if any(row)]
    least: Fraction | None = None
    for size in range(1, min(len(felt), len(gains)) + 1):
        for members in combinations(felt, size):
            shares = exact_shares([conditions[member] for member in members], gains)
            if shares is None or any(share < 0 for share in shares):
                continue
            bound = sum(
                (room[member] * share for member, share in zip(members, shares, strict=True)),
                Fraction(0),
            )
            if least is None or bound < least:
                least = bound
    return least


def exact_ranges(corner: Corner) -> list[tuple[float, float]]:
    """Find the ranges of the multipliers of a corner in exact arithmetic.

    Parameters
    ----------
    corner : Corner
        The corner.

    Returns
    -------
    list of tuple of float
        The lower and the upper end for each constraint: how far its multiplier can
        go among the multipliers that balance the gradient along the free variables,
        with no multiplier of an inequality negative and no limit pulled the wrong
        way. An end is infinite where nothing bounds it.
    """
    free = np.flatnonzero(corner.limit_sign == 0)
    held = np.flatnonzero(corner.limit_sign != 0)
    constraint_count = corner.rows.shape[0]
    multipliers = exact(corner.multipliers)
    # With no free variable every set of multipliers adds up to nothing along them.
    basis = (
        exact_null_space([exact(corner.rows[:, variable]) for variable in free])
        if free.size
        else [
            [Fraction(int(one == other)) for other in range(constraint_count)]
            for one in range(constraint_count)
        ]
    )
    shifts = [[vector[constraint] for vector in basis] for constraint in range(constraint_count)]
    conditions = [
        [-rate for rate in shifts[constraint]]
        for constraint in range(constraint_count)
        if not corner.is_equality[constraint]
    ]
    room = [
        multipliers[constraint]
        for constraint in range(constraint_count)
        if not corner.is_equality[constraint]
    ]
    for variable in held:
        sign = int(corner.limit_sign[variable])
        column = exact(corner.rows[:, variable])
        conditions.append(
            [
                sign * sum((rate * vector[place] for place, rate in enumerate(column)), Fraction(0))
                for vector in basis
            ]
        )
        room.append(sign * Fraction(float(corner.pulls[variable])))
    ends = []
    for constraint in range(constraint_count):
        fall = exact_furthest([-rate for rate in shifts[constraint]], conditions, room)
        rise = exact_furthest(shifts[constraint], conditions, room)
        ends.append(
            (
                -math.inf if fall is None else float(multipliers[constraint] - fall),
                math.inf if rise is None else float(multipliers[constraint] + rise),
            )
        )
    return ends


def judge(found: NDArray[np.float64], ends: list[tuple[float, float]], corner: Corner) -> str:
    """Say whether the ranges found for a corner are right, not resolved, or wrong.

    Parameters
    ----------
    found : NDArray[np.float64]
        The ends that `_multiplier_ranges` gives, one row per constraint.
    ends : list of tuple of float
        The exact ends.
    corner : Corner
        The corner.

    Returns
    -------
    str
        ``"wrong"`` where an end is a number that is neither infinite with the exact
        one nor within `TOLERANCE` of the largest of the magnitudes of the two exact
        ends and of the multiplier. Otherwise ``"nan"`` where an end is not a
        number, and ``"right"`` where every end is.
    """
    verdict = "right"
    for pair, exact_pair, multiplier in zip(found, ends, corner.multipliers, strict=True):
        finite = [abs(end) for end in exact_pair if math.isfinite(end)]
        scale = max([*finite, abs(float(multiplier))])
        for end, exact_end in zip(pair, exact_pair, strict=True):
            if math.isnan(end):
                verdict = "nan"
            elif math.isinf(end) or math.isinf(exact_end):
                if end != exact_end:
                    return "wrong"
            elif abs(end - exact_end) > TOLERANCE * scale:
                return "wrong"
    return verdict


def run(seed: int, draw_count: int) -> int:
    """Draw the corners of every row of both families, judge the ranges and print the counts.

    Parameters
    ----------
    seed : int
        The seed of the draws, the same for every row.
    draw_count : int
        The number of draws for each row. A draw with a gradient that is zero, or
        whose balanced gradient is not exact, is passed over.

    Returns
    -------
    int
        The number of corners with a wrong end, over all the rows.
    """
    wrong_count = 0
    families = (
        ("Units of the constraints and of the variables up to", "2**", BITS, draw_units),
        ("Terms of the change of a pull over the change", "2**", POWERS, draw_pulls),
    )
    for title, prefix, levels, draw in families:
        sys.stdout.write(
            f"| {title} | Corners | Every end right | An end not a number | A wrong end |\n"
            "|---|---|---|---|---|\n"
        )
        for level in levels:
            generator = np.random.default_rng(seed)
            counts = {"right": 0, "nan": 0, "wrong": 0}
            for _ in range(draw_count):
                corner = draw(generator, level)
                gradient = None if corner is None else balanced_gradient(corner)
                if corner is None or gradient is None:
                    continue
                counts[judge(found_ranges(corner, gradient), exact_ranges(corner), corner)] += 1
            wrong_count += counts["wrong"]
            sys.stdout.write(
                f"| {prefix}{level} | {sum(counts.values())} | {counts['right']} "
                f"| {counts['nan']} | {counts['wrong']} |\n"
            )
    return wrong_count


if __name__ == "__main__":
    sys.exit(1 if run(int(sys.argv[1]), int(sys.argv[2])) else 0)
