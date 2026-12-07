r"""A battery of the search for the ends of the ranges of the multipliers, for section 13.6.

Run it from the root of the repository, with a seed and the number of draws at each
span::

    uv run python -W ignore validation/optimizer_range_ends.py 11 2000

`bforge._active_set._furthest` finds the largest value of a linear function of some
unknowns under linear conditions, each a quantity that may rise by no more than its
room. The ends of ``OptimizationResult.multiplier_ranges`` are such values, of a
function that is made of the conditions themselves. So each program drawn here has 1 to
3 unknowns and 1 to 6 conditions, and its function is a sum of up to as many conditions
as unknowns, each times a share that is not negative, computed in floating point: it
carries the rounding of that sum, as a rate that comes from a factorization does. Three
quarters of the rates are not zero, and a third of the rooms are. The magnitudes of the
rates, of the rooms and of the shares are drawn evenly in the logarithm between
``10**-span`` and ``10**span``, for the spans of `SPANS`.

The judgement takes nothing from `bforge`: `exact_value` finds, in exact rational
arithmetic, the value of the program whose function is that sum without its rounding,
as the least sum of rooms times shares over the sets of independent conditions whose
shares give the function and are not negative. A value of the search counts as right
where it is infinite with the exact one, zero with it, or within `TOLERANCE` of it. It
may also be ``nan``, which says that the search does not resolve the value, and which
is counted apart. Anything else is a wrong number.

For each span the script prints how many values are right, how many are ``nan``, how
many of those have an exact value of zero, and how many are wrong, and it fails if any
is wrong. The search is called with a resolution of zero, at which it cannot tell a
value of zero from one that rounding hides.
"""

import math
import sys
from fractions import Fraction
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from bforge._active_set import _furthest

SPANS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
TOLERANCE = 1.0e-6


def draw_program(
    generator: np.random.Generator, span: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Draw the shares, the conditions and the rooms of a program, and its function.

    Parameters
    ----------
    generator : numpy.random.Generator
        The source of the draws.
    span : float
        The magnitudes are drawn between ``10**-span`` and ``10**span``.

    Returns
    -------
    shares : NDArray[np.float64]
        The share of each condition in the function, zero for those that are not in it.
    conditions : NDArray[np.float64]
        One row for each condition: the rate at which each unknown raises its quantity.
    room : NDArray[np.float64]
        The most by which each of those quantities may rise.
    direction : NDArray[np.float64]
        The rate at which each unknown raises the function: the sum of the conditions,
        each times its share, in floating point.
    """
    unknown_count = int(generator.integers(1, 4))
    condition_count = int(generator.integers(1, 7))
    shape = (condition_count, unknown_count)
    magnitudes = 10.0 ** generator.uniform(-span, span, shape)
    conditions = (
        magnitudes * generator.choice([-1.0, 1.0], shape) * (generator.random(shape) < 0.75)
    )
    room = np.where(
        generator.random(condition_count) < 0.35,
        0.0,
        10.0 ** generator.uniform(-span, span, condition_count),
    )
    member_count = min(condition_count, int(generator.integers(1, unknown_count + 1)))
    members = generator.choice(condition_count, size=member_count, replace=False)
    shares = np.zeros(condition_count)
    shares[members] = 10.0 ** generator.uniform(-span, span, member_count)
    return shares, conditions, room, shares @ conditions


def exact_shares(columns: list[list[Fraction]], gains: list[Fraction]) -> list[Fraction] | None:
    """Find the shares of some conditions that give a function, in exact arithmetic.

    Parameters
    ----------
    columns : list of list of Fraction
        For each condition, its rate for every unknown.
    gains : list of Fraction
        The rate at which each unknown raises the function.

    Returns
    -------
    list of Fraction or None
        The one set of shares for which the conditions, each times its share, add up to
        the function for every unknown. ``None`` where there is none, or more than one.
    """
    rows = [[column[unknown] for column in columns] + [gain] for unknown, gain in enumerate(gains)]
    for place in range(len(columns)):
        pivot = next((row for row in range(place, len(rows)) if rows[row][place] != 0), None)
        if pivot is None:
            return None
        rows[place], rows[pivot] = rows[pivot], rows[place]
        rows[place] = [entry / rows[place][place] for entry in rows[place]]
        for row, entries in enumerate(rows):
            if row != place and entries[place] != 0:
                factor = entries[place]
                rows[row] = [
                    entry - factor * above
                    for entry, above in zip(entries, rows[place], strict=True)
                ]
    if any(row[-1] != 0 for row in rows[len(columns) :]):
        return None
    return [rows[place][-1] for place in range(len(columns))]


def exact_value(
    gains: list[Fraction], conditions: NDArray[np.float64], room: NDArray[np.float64]
) -> Fraction | None:
    """Find the largest value of a linear function under linear conditions, in exact arithmetic.

    Parameters
    ----------
    gains : list of Fraction
        The rate at which each unknown raises the function.
    conditions : NDArray[np.float64]
        One row for each condition: the rate at which each unknown raises its quantity.
    room : NDArray[np.float64]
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
    rows = [[Fraction(float(rate)) for rate in row] for row in conditions]
    rooms = [Fraction(float(value)) for value in room]
    felt = [place for place, row in enumerate(rows) if any(row)]
    least: Fraction | None = None
    for size in range(1, min(len(felt), len(gains)) + 1):
        for members in combinations(felt, size):
            shares = exact_shares([rows[member] for member in members], gains)
            if shares is None or any(share < 0 for share in shares):
                continue
            bound = sum(
                (rooms[member] * share for member, share in zip(members, shares, strict=True)),
                Fraction(0),
            )
            if least is None or bound < least:
                least = bound
    return least


def judge(found: float, exact: Fraction | None) -> str:
    """Say whether a value of the search is right, not a number, or wrong.

    Parameters
    ----------
    found : float
        The value that the search gives.
    exact : Fraction or None
        The exact value, ``None`` where nothing bounds the function.

    Returns
    -------
    str
        ``"nan"`` for a value that is not a number, ``"right"`` for one that is
        infinite with the exact one, zero with it or within `TOLERANCE` of it, and
        ``"wrong"`` for any other.
    """
    if math.isnan(found):
        return "nan"
    if exact is None or exact == 0:
        return "right" if found == (math.inf if exact is None else 0.0) else "wrong"
    is_close = math.isfinite(found) and abs(found - float(exact)) <= TOLERANCE * float(exact)
    return "right" if is_close else "wrong"


def run(seed: int, draw_count: int) -> int:
    """Draw the programs of every span, judge the search on each and print the counts.

    Parameters
    ----------
    seed : int
        The seed of the draws, the same for every span.
    draw_count : int
        The number of draws at each span. A draw whose function comes out as zero is
        passed over.

    Returns
    -------
    int
        The number of wrong values, over all the spans.
    """
    wrong_count = 0
    sys.stdout.write(
        "| Span either way of 1 | Programs | Right | Not a number | of which exact zero | Wrong |\n"
        "|---|---|---|---|---|---|\n"
    )
    for span in SPANS:
        generator = np.random.default_rng(seed)
        counts = {"right": 0, "nan": 0, "wrong": 0}
        unresolved_zeros = 0
        for _ in range(draw_count):
            shares, conditions, room, direction = draw_program(generator, span)
            if not direction.any():
                continue
            meant = [
                sum(
                    (
                        Fraction(float(share)) * Fraction(float(rate))
                        for share, rate in zip(shares, column, strict=True)
                    ),
                    Fraction(0),
                )
                for column in conditions.T
            ]
            exact = exact_value(meant, conditions, room)
            verdict = judge(_furthest(direction, conditions, room), exact)
            counts[verdict] += 1
            unresolved_zeros += verdict == "nan" and exact == 0
        wrong_count += counts["wrong"]
        sys.stdout.write(
            f"| 1e{span:g} | {sum(counts.values())} | {counts['right']} | {counts['nan']} "
            f"| {unresolved_zeros} | {counts['wrong']} |\n"
        )
    return wrong_count


if __name__ == "__main__":
    sys.exit(1 if run(int(sys.argv[1]), int(sys.argv[2])) else 0)
