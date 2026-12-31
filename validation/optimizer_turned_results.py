"""The refinement against itself at a revision, with every result that turns judged.

It is the bar of section 13.7 of ``docs/validation.md`` for a change of when ``refine``
verifies a point. Run it from the root of the repository, with the revision to compare
with, a family of problems, the first seed and the one after the last::

    uv run python -W ignore validation/optimizer_turned_results.py 7527048 weak 0 12000

The families are those of ``optimizer_problems.py``: ``weak`` is `weakly_held_problem`,
``coupled`` is `coupled_problem`, ``sloped`` is `sloped_problem`, ``tangled`` is
`tangled_problem`, ``shared`` is `shared_gradient_problem`, and ``curved`` and ``mixed`` are
the two kinds of `degenerate_start_problem`. Each seed draws one problem
and six starts. Every start is refined with the module at the revision and with the module
that is checked out.

A result *turns* if it was not converged at the revision and is converged now. Every
other result must be the same in every number: the point, the multipliers and their
ranges, the number of steps and the message. A result that turns must be at the same
point after the same steps, and is judged in two ways.

By numbers. The refinement verifies such a result by a proof: a point ``x`` beside it and
multipliers. The script takes the two from it and works out the conditions of the proof
anew, from the problem alone (`failing_condition`):

- ``x`` is within 1e-7 of the result, and meets every constraint that has a multiplier;
- the multipliers balance the gradient of the cost there along every variable off its
  limits, none of an inequality is negative, and what they leave on a limit pulls the
  variable against it;
- the Lagrangian curves downward along no direction that is open once the limits and
  inequalities that hold the point weakly are left out. Which do is worked out here, at
  ``x`` and without the limits that pull with nothing there: `held_clearly`;
- in rational arithmetic, its slope and its curvature together let it fall by no more than
  64 rounding errors of the cost along those directions: `lowest_open_change`.

In the three families of the older batteries the multipliers are also those that balance
the gradient by least squares, as the battery of section 13.3 compares them. The others
have constraints whose gradient all but vanishes along the variables that are free, for
which a multiplier of any size balances nothing.

By the judge without slack, from 40 starts of SLSQP and 3000 points within each of
`RADII`. It looks at the problem, and at the same problem *kept* on every limit and
constraint that clearly holds the point. It measures from the lowest exactly feasible
point that it finds within 1e-7 of the result, once that is on the constraints.

A converged result says nothing of how near a lower point can be: the notes of
``bforge.optimize`` and section 13.7. The judge asks where a lower point is, within the first
radius as within every other:

- nothing is lower within any radius, in either problem;
- a lower point that only the whole problem has lies past a limit or a constraint that
  clearly holds the result. It is listed;
- where the kept problem has a lower point, a curved constraint is among those kept, and the
  point is no saddle: the Lagrangian curves upward along every direction that is open, or the
  fall is steeper than the square of the distance, so that one that grows as that square
  would have been seen within the radius before. No radius is before the first.

Where a lower point is within the first radius, 3e-7, the script looks for the largest of
`PROVEN_RADII` within which it is proven in rational arithmetic that no feasible point is
lower than the feasible point beside the result by as much as counts as a fall
(`proven_radius`). The result is listed apart with that radius, or with "none down to 1e-8":
no distance follows from the conditions of a proof, and none is asked.

A search that finds nothing as low as the point it starts from has failed, and says
nothing. Where one has failed, and where a lower point is found, the judge is asked again
with four times the starts and the points, and then with sixteen times, and the three
count together (`pooled`). Where a radius is left at which each of them failed on the whole
problem, and none found a lower point in that problem or in the kept one, the script tries to
prove in rational arithmetic that no feasible point of the problem is lower, at any distance
(`is_proven`). Where that fails, and where a
search has failed at some radius only, it tries to prove it within each such radius
(`settled_by_proof`). It does the same for a lower point along a curved constraint that the
search cannot tell from a saddle (`is_proven_no_saddle`). What a proof has settled is listed
apart, and a result that none settles fails. Those two proofs are looked for from one start of
the search for their multipliers and, where that finds none, from ten others (`OTHER_STARTS`).
A search of the kept problem that failed is asked about where either problem has a lower
point. A lower point that the search found is never explained away.

A result may violate a constraint by up to the tolerance of 1e-7. The judge then has no
exactly feasible point to measure from, or one whose cost is that of the violation and not
of the point. Where the search of a result that violates a constraint fails or has no
feasible point, or the judge finds a lower point and had no feasible point at hand beside the
result to measure from (`feasible_beside`), it is judged once more, on the problem with every
constraint that it violates moved to where it stands, so that it meets them all, and is
listed apart. A lower point that was found from a feasible point at hand stands as it is.

In the families that only this script has the multipliers are known from the numbers drawn.
Where a result is the nice point of its problem, and the gradients of what holds that point
are independent, the multipliers of the constraints that clearly hold it must be the drawn
ones, within 1e-4 of themselves and twice what a move of 1e-7 changes them by. A result that
turns within 1e-7 of a nice point that is a saddle by the numbers drawn is listed apart. It
may be right: a point that is a minimum by other multipliers, which balance the gradient as
well to within the tolerance, has no point far below it, and the saddle beside it is that
shallow.

The script prints how many results are of each kind, how many limits and inequalities
hold the results that turn weakly, and for every result that turns and is not clean what
the judge found. It exits with an error if the bar is not met.

The tests of this script begin from results that ``tests/data/refined_results.json`` keeps
as the refinement gave them on the machine of the bar: on another processor the refinement
of a seeded problem can end at another point. When ``refine`` changes what it returns, the
file is made again on that machine, and compared with the one before::

    uv run python -W ignore validation/optimizer_turned_results.py keep <the file>

A result that is named after the file, as ``"weak 16300/0"`` for start 0 of seed 16300, is
added to it.
"""

import collections
import json
import sys
from dataclasses import replace
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray
from optimizer_degenerate_starts import has_other_multipliers
from optimizer_differential import PROCESS_COUNT, STEP_LIMIT, drawn, load
from optimizer_exact_bound import Hold, exact, exact_margins, is_proven_within, least_change
from optimizer_oracle import (
    EPSILON,
    TOLERANCE_ON_A_STEP,
    Verdict,
    is_exactly_feasible,
    judge,
    margin_terms,
    onto_constraints,
)
from optimizer_problems import (
    DEGENERATE_OFFSETS,
    SHARED_GRADIENT_OFFSETS,
    QuadraticProblem,
    coupled_problem,
    degenerate_start_problem,
    sloped_problem,
    start_beside,
    tangled_problem,
    weakly_held_problem,
)
from scipy.linalg import null_space

from bforge import _active_set

RADII = (3.0e-7, 1.0e-6, 3.0e-6, 1.0e-5, 3.0e-5, 1.0e-4)
# Where the judge finds a lower point within its first radius, the radii within which a proof
# is tried that none is nearer. The first is twice the tolerance on a step.
PROVEN_RADII = (2.0e-7, 1.0e-7, 5.0e-8, 2.0e-8, 1.0e-8)
NO_RADIUS = "none down to 1e-8"
# Where a result fails unless a proof is found, the other seeds from which the search for the
# multipliers of that proof is made again.
OTHER_STARTS = 10
START_COUNT = 40
SAMPLE_COUNT = 3000
EFFORTS = (1, 4, 16)
KNOWN_FAMILIES = {
    "weak": weakly_held_problem,
    "coupled": coupled_problem,
    "sloped": sloped_problem,
    "tangled": tangled_problem,
}
FAMILIES = (*KNOWN_FAMILIES, "shared", "curved", "mixed")
# How far below zero a curvature may be by rounding, as a fraction of the terms it is the
# sum of, below what fraction of the largest a gradient counts as dependent on the others,
# and how far a multiplier may be from the one drawn, as a fraction of it.
CURVATURE_ROUNDING = 1.0e-12
DEPENDENCE = 1.0e-8
MULTIPLIER_TOLERANCE = 1.0e-4
# How far the refinement may be from the point of its proof when it stops looking for it.
SETTLED = 1.0e-9
# The kinds of a result that meet the bar, and those that do not, which begin with FAILS.
FAILS = "FAILS"
UNCHANGED = "the same in every number, converged or not"
CLEAN = "turned, no point lower by as much as counts was found within 1e-4"
PROVEN = (
    "turned, the search failed and exact arithmetic proves that no feasible point is lower by "
    "as much as counts"
)
PAST_A_HOLD = "turned, a lower point past a limit or a constraint that clearly holds it"
HIGHER_ORDER = "turned, a lower point along a curved constraint, and no saddle"
UNHELD = "FAILS: turned, a lower point with everything kept that clearly holds it"
SHALLOW = "FAILS: turned, a lower point that a shallow saddle may explain"
NOT_SEARCHED = "FAILS: turned, the judge found nothing as low as the point it started from"
NOT_FEASIBLE = "FAILS: turned, no feasible point with the constraints moved to the result"
OTHER_MULTIPLIERS = "FAILS: turned, other multipliers"
NOT_PROVEN = "FAILS: turned, a condition of the proof does not hold"
CHANGED = "FAILS: not turned, and not the same in every number"
MOVED = "FAILS: turned at another point or after other steps"
MOVED_TO_IT = ", with the constraints moved to it"
BY_PROOF = ", by exact arithmetic where the search could not tell"
WITHIN_FIRST = ", from within 3e-7 on"
BESIDE_A_SADDLE = ", beside a saddle of the numbers drawn"
NOT_TURNED = (UNCHANGED, CHANGED)


class Finding(NamedTuple):
    """What one start gave."""

    kind: str
    case: str
    detail: str
    weak_count: int


class Posed(NamedTuple):
    """A problem, its starts, each with the scale of the cost, and what was drawn."""

    problem: QuadraticProblem
    starts: list[tuple[NDArray[np.float64], float]]
    nice_point: NDArray[np.float64] | None
    multipliers: NDArray[np.float64]


class Proof(NamedTuple):
    """The point and the multipliers by which a result is verified, and what they say."""

    point: NDArray[np.float64]
    multipliers: NDArray[np.float64]
    holding: Hold
    """The constraints that have a multiplier, the equalities and the limits that pull."""
    clear: Hold
    """Those of them that clearly hold the point, by `held_clearly`."""
    least_curvature: float
    """The least curvature that those leave open, by `least_curvature`."""


def posed(family: str, seed: int) -> Posed:
    """Return the problem of a seed and its six starts."""
    if family == "shared":
        problem, drawn_starts = drawn(seed)
        starts = [(start, scale) for _, start, scale in drawn_starts]
        return Posed(problem, starts, None, np.zeros(0))
    generator = np.random.default_rng(seed)
    if family in KNOWN_FAMILIES:
        problem, nice_point, multipliers = KNOWN_FAMILIES[family](generator)
        starts = [start_beside(generator, nice_point, offset) for offset in SHARED_GRADIENT_OFFSETS]
        return Posed(problem, starts, nice_point, multipliers)
    problem, nice_point = degenerate_start_problem(generator, family)
    starts = [start_beside(generator, nice_point, offset) for offset in DEGENERATE_OFFSETS]
    return Posed(problem, starts, None, np.zeros(0))


def everything_holding(
    problem: QuadraticProblem, point: NDArray[np.float64], multipliers: NDArray[np.float64]
) -> Hold:
    """Return the equalities, the constraints with a multiplier and the limits of a point.

    A limit that pulls with nothing, to 64 rounding errors of the terms of the gradient along
    its variable, holds nothing. The multipliers balance the gradient without it.
    """
    size = np.abs(problem.displaced(point))
    terms = np.abs(problem.curvature) @ size + np.abs(problem.slope)
    terms += np.abs(multipliers) @ (np.abs(problem.rates) + np.abs(problem.bends) @ size)
    is_pulled = inward_pull(problem, point, multipliers) > 64.0 * EPSILON * terms
    return Hold(
        problem.is_equality | (multipliers != 0.0),
        ((point == 0.0) | (point == 1.0)) & is_pulled,
    )


def lagrangian(problem: QuadraticProblem, multipliers: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the second derivatives of the Lagrangian."""
    return np.asarray(problem.curvature - np.einsum("k,kij->ij", multipliers, problem.bends))


def changes_by_a_move(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    multipliers: NDArray[np.float64],
    holding: Hold,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return what a move of 1e-7 in every variable changes multipliers by, at the most.

    One number for each constraint, zero where it does not hold the point, and one for the
    pull on the limits of each variable. The multipliers ``m`` that balance the gradient
    ``g`` of the cost by those ``A`` of the constraints, along the variables off their
    limits, are ``m = B g`` with ``B`` the pseudo-inverse of ``A`` transposed, and change by
    ``B L dx`` with ``L`` the second derivatives of the Lagrangian. The pull on a limit,
    ``g - m A``, then changes by ``L dx - (B L dx) A``.
    """
    gradients = problem.jacobian(point)[holding.constraints]
    second = lagrangian(problem, multipliers)
    is_off = ~holding.limits
    rates = np.linalg.pinv(gradients[:, is_off]).T @ second[is_off]
    changes = np.zeros(multipliers.size)
    changes[holding.constraints] = TOLERANCE_ON_A_STEP * np.sum(np.abs(rates), axis=1)
    pull_changes = TOLERANCE_ON_A_STEP * np.sum(np.abs(second), axis=1)
    return changes, pull_changes + changes[holding.constraints] @ np.abs(gradients)


def inward_pull(
    problem: QuadraticProblem, point: NDArray[np.float64], multipliers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return what multipliers leave of the gradient, positive towards the nearer limit."""
    left = problem.gradient(point) - multipliers @ problem.jacobian(point)
    return np.where(point < 0.5, left, -left)


def held_clearly(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    multipliers: NDArray[np.float64],
    holding: Hold,
) -> Hold:
    """Return the constraints and the limits, of those that hold a point, that clearly do.

    An equality always does. An inequality or a limit does if its multiplier is more than
    twice what a move of 1e-7 changes it by.
    """
    changes, pull_changes = changes_by_a_move(problem, point, multipliers, holding)
    is_pulled = inward_pull(problem, point, multipliers) > 2.0 * pull_changes
    return Hold(
        problem.is_equality | (multipliers > 2.0 * changes),
        holding.limits & is_pulled,
    )


def failing_condition(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    proof: Proof,
) -> str | None:
    """Return the first condition of the proof of a result that does not hold, or None.

    The gradient and the margins may be off by what the refinement leaves of the way to
    ``x``, `SETTLED`, and by 64 rounding errors of their terms, for the gradient those of
    its largest component. What that way changes the multipliers by changes what they leave
    of the gradient along every variable that their constraints depend on
    (`changes_by_a_move`). The pull on a limit is asked for its sign at ``x`` itself, and
    rounding errors alone may turn that.
    """
    multipliers, size = proof.multipliers, np.abs(proof.point)
    if (distance := float(np.max(np.abs(proof.point - point)))) > 1.001 * TOLERANCE_ON_A_STEP:
        return f"the point of the proof is {distance:.1e} away"
    jacobian = np.abs(problem.jacobian(proof.point))
    off = np.abs(problem.margins(proof.point))[multipliers != 0.0]
    allowed = SETTLED * np.sum(jacobian, axis=1)
    allowed += 64.0 * EPSILON * margin_terms(problem, proof.point)
    if np.any(off > allowed[multipliers != 0.0]):
        return f"a constraint with a multiplier is off by {float(np.max(off)):.1e}"
    inward = inward_pull(problem, proof.point, multipliers)
    terms = np.abs(problem.curvature) @ size + np.abs(problem.slope)
    terms += np.abs(multipliers) @ (np.abs(problem.rates) + np.abs(problem.bends) @ size)
    rounding = 64.0 * EPSILON * float(np.max(terms))
    _, by_a_move = changes_by_a_move(problem, proof.point, multipliers, proof.holding)
    is_off = np.abs(inward) > SETTLED / TOLERANCE_ON_A_STEP * by_a_move + rounding
    is_on_a_limit = (proof.point == 0.0) | (proof.point == 1.0)
    if np.any(np.where(is_on_a_limit, inward < -rounding, is_off)):
        return f"the multipliers {multipliers} leave {inward} of the gradient"
    if np.any(multipliers[~problem.is_equality] < 0.0):
        return f"the multipliers are {multipliers}"
    if (least := proof.least_curvature) < -CURVATURE_ROUNDING:
        return f"the least curvature is {least:.1e} of its terms"
    of_the_cost = abs(problem.cost(proof.point)) + np.abs(problem.gradient(proof.point)) @ size
    of_the_cost += 0.5 * size @ np.abs(problem.curvature) @ size
    fall = -float(lowest_open_change(problem, proof))
    if fall > 64.0 * EPSILON * of_the_cost:
        return f"the Lagrangian falls by {fall:.1e} along what is open"
    return None


def least_curvature(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    multipliers: NDArray[np.float64],
    hold: Hold,
) -> tuple[float, bool]:
    """Return the least curvature of the Lagrangian that a hold leaves open, over its terms.

    It is the smallest eigenvalue of the second derivatives along the directions that the
    limits and constraints of the hold do not stop to first order, divided by the sum of
    the magnitudes of their terms, or infinity where no direction is left. With it comes
    whether the gradients of those constraints are independent.
    """
    is_free = ~hold.limits
    gradients = problem.jacobian(point)[np.ix_(hold.constraints, is_free)]
    tangent = null_space(gradients, rcond=DEPENDENCE)
    is_independent = gradients.shape[0] + tangent.shape[1] == gradients.shape[1]
    if tangent.shape[1] == 0:
        return float("inf"), is_independent
    second = lagrangian(problem, multipliers)[np.ix_(is_free, is_free)]
    bent = np.einsum("k,kij->ij", np.abs(multipliers), np.abs(problem.bends))
    terms = float(np.sum(np.abs(problem.curvature) + bent))
    least = float(np.linalg.eigvalsh(tangent.T @ second @ tangent)[0])
    return (least / terms if terms > 0.0 else 0.0), is_independent


def is_the_same(before: _active_set.Refinement, after: _active_set.Refinement) -> bool:
    """Tell whether two results are the same in every number, ``nan`` for ``nan``."""
    return (
        before.converged == after.converged
        and before.message == after.message
        and before.step_count == after.step_count
        and all(
            np.array_equal(np.asarray(first), np.asarray(second), equal_nan=True)
            for first, second in (
                (before.point, after.point),
                (before.multipliers, after.multipliers),
                (before.multiplier_ranges, after.multiplier_ranges),
            )
        )
    )


def moved_to(problem: QuadraticProblem, point: NDArray[np.float64]) -> QuadraticProblem:
    """Return the problem with every constraint that a point violates moved to the point.

    An inequality is moved by two rounding errors of its terms more. A violation that is a
    rounding error itself may be too small to change the bound, and the point would still
    violate it as computed. As an equality, `kept_on`, it is then met as well, to the four
    rounding errors that `is_exactly_feasible` allows one.
    """
    margins = problem.margins(point)
    further = 2.0 * EPSILON * margin_terms(problem, point)
    violated = np.where(margins < 0.0, margins - further, 0.0)
    return replace(
        problem, bounds=problem.bounds + np.where(problem.is_equality, margins, violated)
    )


def kept_on(problem: QuadraticProblem, point: NDArray[np.float64], hold: Hold) -> QuadraticProblem:
    """Return the problem with the constraints and limits of a hold as equalities."""
    size, count = problem.variable_count, int(hold.limits.sum())
    return replace(
        problem,
        rates=np.vstack([problem.rates, np.eye(size)[hold.limits]]),
        bounds=np.concatenate([problem.bounds, problem.displaced(point)[hold.limits]]),
        bends=np.concatenate([problem.bends, np.zeros((count, size, size))]),
        is_equality=np.concatenate(
            [problem.is_equality | hold.constraints, np.ones(count, dtype=bool)]
        ),
    )


def first_fall(verdict: Verdict) -> int | None:
    """Return which of `RADII` is the first with a lower point, or None.

    A fall counts as seen beyond eight times the noise of the judge, as in
    `Verdict.is_minimum`.
    """
    seen = 8.0 * verdict.noise
    return next((index for index, fall in enumerate(verdict.falls) if fall > seen), None)


def has_searched(verdict: Verdict) -> bool:
    """Tell whether the judge found, within every radius, a point as low as it started from."""
    return verdict.is_feasible and min(verdict.falls) >= -8.0 * verdict.noise


def is_steeper(verdict: Verdict, index: int) -> bool:
    """Tell whether a first fall is steeper than the square of the distance.

    A fall ``F`` within a radius ``R`` would be ``F (r / R)**2`` within the radius ``r``
    before it if it grew as that square. Where that would have been seen and was not, the
    fall is steeper: the cost rises first, or falls by a higher power of the distance. No
    radius is before the first, and a fall within that one is never told to be steeper.
    """
    if index == 0:
        return False
    expected = verdict.falls[index] * (RADII[index - 1] / RADII[index]) ** 2
    return bool(expected > 8.0 * verdict.noise)


def standing(whole: Verdict, kept: Verdict, is_curved: bool, has_upward_curvature: bool) -> str:
    """Return the kind of a result that turned, from its falls within `RADII`.

    ``whole`` is the verdict on the problem, ``kept`` that on the problem kept on
    everything that clearly holds the result, ``is_curved`` whether a constraint among
    that is curved, and ``has_upward_curvature`` whether the Lagrangian curves upward,
    beyond rounding, along every direction that this leaves open. The first radius is
    judged as every other.
    """
    if not whole.is_feasible:
        return NOT_FEASIBLE
    if not has_searched(whole):
        return NOT_SEARCHED
    further, along = first_fall(whole), first_fall(kept)
    if not has_searched(kept):
        # A search of the kept problem that failed matters where either problem has a lower
        # point: a radius at which it failed is then one that nothing is known of. So does a
        # kept problem with no exactly feasible point beside the result, which has no fall to
        # show. Where the whole problem has nothing lower, neither has the kept one: every
        # point that meets it meets the whole problem.
        return CLEAN if further is None and along is None else NOT_SEARCHED
    if along is None:
        return CLEAN if further is None else PAST_A_HOLD
    if not is_curved:
        return UNHELD
    return HIGHER_ORDER if has_upward_curvature or is_steeper(kept, along) else SHALLOW


def described(name: str, verdict: Verdict) -> str:
    """Return what the judge found in one of the two problems, as text."""
    if not verdict.is_feasible:
        return f"{name}: no exactly feasible point within 1e-6"
    falls = ", ".join(f"{fall:.1e}" for fall in verdict.falls)
    return f"{name}: falls {falls} with noise {verdict.noise:.0e}, moved {verdict.moved:.1e}"


def found_by_numbers(
    case: Posed, result: _active_set.Refinement, objective_scale: float, proof: Proof
) -> tuple[str, str] | None:
    """Return the kind of a result that fails by its numbers and why, or None."""
    problem, nice_point, multipliers = case.problem, case.nice_point, proof.multipliers
    if (condition := failing_condition(problem, result.point, proof)) is not None:
        return NOT_PROVEN, condition
    if nice_point is None:
        if has_other_multipliers(problem, replace(result, point=proof.point), objective_scale):
            return OTHER_MULTIPLIERS, f"{multipliers}"
    elif np.array_equal(result.point, nice_point) and has_other_than_drawn(case, multipliers):
        return OTHER_MULTIPLIERS, f"{multipliers} for {case.multipliers} drawn"
    return None


def has_other_than_drawn(case: Posed, multipliers: NDArray[np.float64]) -> bool:
    """Tell whether a constraint that clearly holds the nice point has another multiplier."""
    problem, nice_point = case.problem, case.nice_point
    assert nice_point is not None
    everything = everything_holding(problem, nice_point, case.multipliers)
    if not least_curvature(problem, nice_point, case.multipliers, everything)[1]:
        return False
    is_clear = held_clearly(problem, nice_point, case.multipliers, everything).constraints
    changes, _ = changes_by_a_move(problem, nice_point, case.multipliers, everything)
    allowed = MULTIPLIER_TOLERANCE * np.abs(case.multipliers) + 2.0 * changes
    return bool(np.any(is_clear & (np.abs(multipliers - case.multipliers) > allowed)))


def is_beside_a_saddle(case: Posed, point: NDArray[np.float64]) -> bool:
    """Tell whether a point is within 1e-7 of a nice point that is a saddle by the numbers drawn.

    With independent gradients a point is no minimum where the Lagrangian curves downward
    along a direction that everything which holds it leaves open: Theorem 12.5 of J.
    Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed. (2006).
    """
    problem, nice_point = case.problem, case.nice_point
    if nice_point is None or np.max(np.abs(point - nice_point)) > TOLERANCE_ON_A_STEP:
        return False
    everything = everything_holding(problem, nice_point, case.multipliers)
    least, is_independent = least_curvature(problem, nice_point, case.multipliers, everything)
    return is_independent and least < -CURVATURE_ROUNDING


def pooled(verdicts: list[Verdict]) -> Verdict:
    """Return what several verdicts on one point say together.

    Each starts from the same feasible point, gives how much lower the lowest that it finds
    within 1e-7 of that is, its polish, and how much lower still it finds one within each
    radius. Together they know the lowest of each, so that a fall within a radius is
    counted from the lowest point that any of them found within 1e-7, which is the point
    that the verdict is measured from. The point that is kept for a radius is that of the
    verdict which found the lowest within it.
    """
    first = verdicts[0]
    lowest_found = max(verdicts, key=lambda verdict: verdict.polish)
    polish = lowest_found.polish
    lowest = [
        max(verdict.polish + verdict.falls[index] for verdict in verdicts)
        for index in range(len(RADII))
    ]
    lowest_within = [
        max(verdicts, key=lambda verdict, index=index: verdict.polish + verdict.falls[index])
        for index in range(len(RADII))
    ]
    return replace(
        first,
        polish=polish,
        falls=tuple(fall - polish for fall in lowest),
        cost=first.cost - (polish - first.polish),
        measured_from=lowest_found.measured_from,
        found=tuple(
            verdict.found[index] if verdict.found else None
            for index, verdict in enumerate(lowest_within)
        ),
    )


def searched(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    proof: Proof,
    seed: int,
    efforts: tuple[int, ...] = EFFORTS,
) -> Verdict:
    """Return the verdict of the judge, searched again where it found a fall or failed.

    Each time takes four times the starts and the points of the one before, and counts
    with the others (`pooled`). A margin that is zero but for rounding may be open by as
    much, so that the noise of the cost has that of each margin added, times the most
    that its multiplier can be (`largest_multipliers`). The judge is given the feasible
    point that is at hand beside the result (`feasible_beside`), which it may not come to
    by itself.
    """
    known = feasible_beside(problem, point, proof)
    count = proof.multipliers.size
    from_margins = largest_multipliers(problem, proof) @ margin_terms(problem, point)[:count]
    verdicts: list[Verdict] = []
    for effort in efforts:
        generator = np.random.default_rng(seed + 1000003 * effort)
        starts, samples = effort * START_COUNT, effort * SAMPLE_COUNT
        verdict = judge(problem, point, generator, starts, samples, radii=RADII, known=known)
        if not verdict.is_feasible:
            return verdict
        noise = verdict.noise + 8.0 * EPSILON * float(from_margins)
        verdicts.append(replace(verdict, noise=noise))
        found = pooled(verdicts)
        if has_searched(found) and first_fall(found) is None:
            break
    return found


def largest_multipliers(problem: QuadraticProblem, proof: Proof) -> NDArray[np.float64]:
    """Return the multiplier that the rounding of each margin is counted at beside a proof.

    The judge takes a point for feasible where its margins as computed are not negative
    (`is_exactly_feasible`). The rounding of a margin then leaves room that the constraint
    does not have, and a cost with a slope against the constraint is lower in that room, by
    the room times the multiplier of the constraint at the minimum, which is within 1e-7 of
    the point of the proof and need not be that point. There every inequality that a move of
    1e-7 reaches may hold, whether the proof gives it a multiplier or not. Each of those,
    and every constraint that the proof holds the point by, counts at the size of the
    multiplier of the proof plus what such a move changes it by where all of them hold
    together (`changes_by_a_move`). A constraint that no such move reaches has zero. A
    problem that is kept on limits has more constraints than the proof has multipliers:
    those of the limits come last and have no number here.

    This is the form that the maintainer decided on, and it has no bound. Where two of the
    gradients all but coincide along the variables off their limits, or one all but
    vanishes, a move changes their multipliers by as much as one likes, and the noise is
    then large enough to hide a fall that is real: section 13.7 of ``docs/validation.md``
    has a case. And where several constraints share a gradient the change is shared between
    them, so that one of them alone could have more.
    """
    count = proof.multipliers.size
    own = replace(
        problem,
        rates=problem.rates[:count],
        bounds=problem.bounds[:count],
        bends=problem.bends[:count],
        is_equality=problem.is_equality[:count],
    )
    reach = TOLERANCE_ON_A_STEP * np.sum(np.abs(own.jacobian(proof.point)), axis=1)
    is_near = own.margins(proof.point) <= reach
    near = Hold(proof.holding.constraints | is_near, proof.holding.limits)
    changes, _ = changes_by_a_move(own, proof.point, proof.multipliers, near)
    return np.asarray(np.abs(proof.multipliers) + changes)


def lowest_open_change(problem: QuadraticProblem, proof: Proof) -> Fraction:
    """Bound what a step along what is open changes the Lagrangian of a proof by, from below.

    In rational arithmetic, for steps of at most 1 in every variable. The gradients of what
    clearly holds the point are solved for as many of the variables, so that the step is given
    by its components along the others, and what those take on is put in their place. What
    pulls a variable against the limit that it is on counts as no slope.
    """
    curvature, rates, bends, x, multipliers = map(
        exact, (problem.curvature, problem.rates, problem.bends, proof.point, proof.multipliers)
    )
    jacobian = rates + bends @ x
    slope = curvature @ x + exact(problem.slope) - multipliers @ jacobian
    second = curvature - np.sum(multipliers[:, None, None] * bends, axis=0)
    slope[(proof.point == 0.0) & (slope >= 0)] = Fraction(0)
    slope[(proof.point == 1.0) & (slope <= 0)] = Fraction(0)
    moves = exact(np.eye(x.size))[:, ~proof.clear.limits]
    for row in np.flatnonzero(proof.clear.constraints):
        along = jacobian[row] @ moves
        if not any(along):
            continue
        taken = max(range(along.size), key=lambda place: abs(along[place]))
        others = [place for place in range(along.size) if place != taken]
        shares = along[others] / along[taken]
        moves = moves[:, others] - np.multiply.outer(moves[:, taken], shares)
    lowest: Fraction = least_change(
        moves.T @ second @ moves, moves.T @ slope, [False] * moves.shape[1]
    )
    return lowest


def feasible_beside(
    problem: QuadraticProblem, point: NDArray[np.float64], proof: Proof
) -> NDArray[np.float64] | None:
    """Return the lowest feasible point that is at hand within 1e-7 of a result, or None.

    It is between the limits and meets every inequality without rounding, and an equality as
    far as floating-point numbers do, to four rounding errors of its terms. The result and
    the point of its proof are tried, and where `onto_constraints` brings the latter, also
    with the bounds of the inequalities raised by eight rounding errors.
    """
    lowest = np.maximum(point - TOLERANCE_ON_A_STEP, 0.0)
    highest = np.minimum(point + TOLERANCE_ON_A_STEP, 1.0)
    inside = np.where(problem.is_equality, 0.0, 8.0 * EPSILON * margin_terms(problem, proof.point))
    raised = replace(problem, bounds=problem.bounds + inside)
    tried = [point, np.clip(proof.point, lowest, highest)]
    tried += [onto_constraints(one, proof.point, lowest, highest) for one in (problem, raised)]
    feasible = [
        place
        for place in tried
        if place is not None
        and is_exactly_feasible(problem, place)
        and not np.any(exact_margins(problem, place)[~problem.is_equality] < 0)
    ]
    return min(feasible, key=problem.cost, default=None)


def is_proven(
    problem: QuadraticProblem, point: NDArray[np.float64], proof: Proof, noise: float
) -> bool:
    """Tell whether exact arithmetic proves that no feasible point is lower, at any distance.

    For the point ``x`` of the proof and its multipliers ``m``, and for any ``y`` with
    ``d = y - x``, the cost and the margins being quadratic,

        cost(y) - cost(x) = sum_i m_i (margin_i(y) - margin_i(x)) + r @ d + d @ L @ d / 2

    with ``L`` the second derivatives of the Lagrangian at ``x`` and ``r`` its gradient, in
    rational numbers without any error. Where ``y`` is feasible and between the limits:

    - the margin ``t`` of an inequality is not negative, and where it is linear and at most
      ``T`` between the limits, ``t`` is at least ``t**2 / T``, which curves upward;
    - the margin of an equality is zero, and so is any multiple of its square;
    - what ``r`` has along a variable on a limit, where it pulls against the limit, is times
      a ``d`` of one sign that is at most 1, and is at least that pull times ``d**2``.

    `least_change` bounds the rest. The result is proven if the point that `feasible_beside`
    finds within 1e-7 of it is above that bound by no more than what the judge counts as a
    fall, eight times the noise of the cost. A problem that has a lower point is never proven,
    where that point and the one beside the result meet the equalities as well as each other.
    One that has none may not be.
    """
    beside = feasible_beside(problem, point, proof)
    is_past_a_limit = np.any((proof.point < 0.0) | (proof.point > 1.0))
    has_wrong_sign = np.any(proof.multipliers[~problem.is_equality] < 0.0)
    if beside is None or is_past_a_limit or has_wrong_sign:
        return False
    curvature, rates, bends = map(exact, (problem.curvature, problem.rates, problem.bends))
    bounds, multipliers, x = map(exact, (problem.bounds, proof.multipliers, proof.point))
    margins = exact_margins(problem, proof.point)
    jacobian = rates + bends @ x
    slope = curvature @ x + exact(problem.slope) - multipliers @ jacobian
    second = curvature - np.sum(multipliers[:, None, None] * bends, axis=0)
    least = -(multipliers @ margins)
    for variable, limit in enumerate(proof.point):
        pull = slope[variable] if limit == 0.0 else -slope[variable]
        if limit in (0.0, 1.0) and pull > 0:
            second[variable, variable] += 2 * pull
            slope[variable] = Fraction(0)
    for row in np.flatnonzero(~np.any(problem.bends != 0.0, axis=(1, 2))):
        room = sum(max(rate, Fraction(0)) for rate in rates[row]) - bounds[row]
        if problem.is_equality[row]:
            weight = 1 + sum(map(abs, second.flat)) * 2**20
        elif room > 0:
            weight = multipliers[row] / room
        else:
            continue
        second += 2 * weight * np.multiply.outer(jacobian[row], jacobian[row])
        slope += 2 * weight * margins[row] * jacobian[row]
        least += weight * margins[row] ** 2
    least += least_change(second, slope, [False] * slope.size)
    moved = exact(beside) - x
    above = (curvature @ x + exact(problem.slope)) @ moved + moved @ curvature @ moved / 2
    return bool(above - least <= Fraction(8.0 * noise))


def distance_from_the_proof(radius: float, verdict: Verdict) -> float:
    """Return how far from the point of the proof a point within a radius of the judge may be.

    The judge measures from within 1e-7 of where it moved the result to, and the result is
    within 1e-7 of the point of its proof.
    """
    return radius + 2.0 * TOLERANCE_ON_A_STEP + verdict.moved


def settled_by_proof(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    proof: Proof,
    verdict: Verdict,
    is_kept: bool,
) -> Verdict:
    """Return a verdict with no fall within each radius where a proof shows what a search cannot.

    That is where the search failed, and where no feasible point is proven to be lower than a
    feasible one beside the result by as much as counts as a fall. With ``is_kept`` those are
    the points of the problem kept on everything that clearly holds the result.
    """
    beside = feasible_beside(problem, point, proof)
    if beside is None or has_searched(verdict):
        return verdict
    seen = 8.0 * verdict.noise
    limit = seen - max(problem.cost(beside) - problem.cost(proof.point), 0.0)
    falls = [
        0.0
        if fall < -seen
        and is_proven_within(
            problem,
            proof.point,
            proof.multipliers,
            proof.clear,
            distance_from_the_proof(radius, verdict),
            limit,
            is_kept,
            OTHER_STARTS,
        )
        else fall
        for radius, fall in zip(RADII, verdict.falls, strict=True)
    ]
    return replace(verdict, falls=tuple(falls))


def proven_radius(
    problem: QuadraticProblem, point: NDArray[np.float64], proof: Proof, noise: float
) -> float | None:
    """Return the largest of `PROVEN_RADII` within which nothing is proven to be lower, or None.

    That is: no feasible point within that radius of the feasible point beside the result is
    lower than it by as much as counts as a fall, without rounding. The bound is worked out
    from the point of the proof, which may be a little off that one.
    """
    beside = feasible_beside(problem, point, proof)
    if beside is None:
        return None
    above = max(problem.cost(beside) - problem.cost(proof.point), 0.0)
    offset = float(np.max(np.abs(beside - proof.point)))
    return next(
        (
            radius
            for radius in PROVEN_RADII
            if is_proven_within(
                problem,
                proof.point,
                proof.multipliers,
                proof.clear,
                radius + offset,
                8.0 * noise - above,
                is_kept=False,
            )
        ),
        None,
    )


def is_proven_no_saddle(problem: QuadraticProblem, proof: Proof, kept: Verdict) -> bool:
    """Tell whether the first fall along the kept constraints is proven to be of no saddle.

    Beside a saddle of second order the cost falls as the square of the distance. A fall ``F``
    within a radius ``R`` is then one of at least ``F (r / R)**2`` within the radius ``r``
    before it. It is no saddle if no feasible point of the kept problem is that much lower
    within ``r``, without rounding. ``F`` is measured from the point of the proof, and eight
    times the noise of the judge is taken off it.
    """
    index = first_fall(kept)
    if index is None or index == 0 or not np.isfinite(kept.cost):
        return False
    above = max(kept.cost - problem.cost(proof.point), 0.0)
    before, radius = RADII[index - 1], RADII[index]
    limit = (kept.falls[index] - above - 8.0 * kept.noise) * (before / radius) ** 2
    return is_proven_within(
        problem,
        proof.point,
        proof.multipliers,
        proof.clear,
        distance_from_the_proof(before, kept),
        limit,
        is_kept=True,
        other_starts=OTHER_STARTS,
    )


def found_by_judge(
    problem: QuadraticProblem, point: NDArray[np.float64], proof: Proof, seed: int
) -> tuple[str, str]:
    """Return the kind of a result from the falls around it, and the falls."""
    whole = searched(problem, point, proof, seed)
    kept = searched(kept_on(problem, point, proof.clear), point, proof, seed)
    is_curved = bool(np.any(problem.bends[proof.clear.constraints] != 0.0))
    kind = standing(whole, kept, is_curved, proof.least_curvature > CURVATURE_ROUNDING)
    found = f"{described('whole', whole)}; {described('kept', kept)}"
    found_lower = first_fall(whole) is not None or first_fall(kept) is not None
    if kind == NOT_SEARCHED and not found_lower and is_proven(problem, point, proof, whole.noise):
        return PROVEN, found
    is_settled = False
    if kind == NOT_SEARCHED:
        whole = settled_by_proof(problem, point, proof, whole, is_kept=False)
        kept = settled_by_proof(problem, point, proof, kept, is_kept=True)
        kind = standing(whole, kept, is_curved, proof.least_curvature > CURVATURE_ROUNDING)
        is_settled = kind != NOT_SEARCHED
    if kind == SHALLOW and is_proven_no_saddle(problem, proof, kept):
        kind, is_settled = HIGHER_ORDER, True
    label = kind + BY_PROOF if is_settled else kind
    if kind in (PAST_A_HOLD, HIGHER_ORDER) and 0 in (first_fall(whole), first_fall(kept)):
        radius = proven_radius(problem, point, proof, whole.noise)
        within = NO_RADIUS if radius is None else f"{radius:.0e}"
        return label + WITHIN_FIRST, f"{found}; proven radius: {within}"
    return label, found


def judged(
    case: Posed, result: _active_set.Refinement, objective_scale: float, proof: Proof, seed: int
) -> tuple[str, str]:
    """Return the kind of a result that turned and what was found of it."""
    failure = found_by_numbers(case, result, objective_scale, proof)
    if failure is not None:
        return failure
    beside = BESIDE_A_SADDLE if is_beside_a_saddle(case, result.point) else ""
    kind, why = found_by_judge(case.problem, result.point, proof, seed)
    violation = case.problem.violation(result.point)
    # With no feasible point at hand the judge measures from one that it had to look for, and
    # what it then finds lower may be the way back from there. A lower point that it finds
    # from a feasible point at hand is real, and is not judged a second time on the moved
    # problem, where the fall may be smaller: a result that fails by one fails.
    has_lower_point = kind.startswith((PAST_A_HOLD, HIGHER_ORDER, UNHELD, SHALLOW))
    is_adrift = has_lower_point and feasible_beside(case.problem, result.point, proof) is None
    has_no_verdict = kind.startswith((NOT_SEARCHED, NOT_FEASIBLE))
    if violation == 0.0 or not (has_no_verdict or is_adrift):
        return kind + beside, why
    after, found = found_by_judge(moved_to(case.problem, result.point), result.point, proof, seed)
    return (
        after + MOVED_TO_IT + beside,
        f"violates a constraint by {violation:.1e}; {found}; before, {why}",
    )


def refined_with_proof(
    problem: QuadraticProblem, start: NDArray[np.float64], objective_scale: float
) -> tuple[_active_set.Refinement, NDArray[np.float64] | None]:
    """Refine with the module that is checked out, and return the point of the proof with it.

    The point is that of `_multipliers_once_held` where it gives multipliers in the
    conclusion that ends the run, and None where it gives none there. The search for a lower
    point asks for the same point without proving anything by it, and a conclusion that the
    run goes on from proves nothing of its end: a point is noted only with multipliers, and
    is forgotten at each new conclusion.
    """
    points: list[NDArray[np.float64]] = []
    prove, conclude = _active_set._multipliers_once_held, _active_set._conclusion

    def proving(expansion: Any, limit_sign: Any, candidate: Any) -> Any:
        """Look for the multipliers as the module does, and note the point that they are at."""
        multipliers = prove(expansion, limit_sign, candidate)
        if multipliers is not None:
            held = _active_set._held_point(expansion, candidate)
            assert held is not None
            points.append(held[0].point)
        return multipliers

    def concluding(*arguments: Any) -> Any:
        """Conclude as the module does, with nothing noted of an earlier conclusion."""
        points.clear()
        return conclude(*arguments)

    with (
        patch.object(_active_set, "_multipliers_once_held", proving),
        patch.object(_active_set, "_conclusion", concluding),
    ):
        result = _active_set.refine(problem.scaled(), start.copy(), objective_scale, STEP_LIMIT)
    return result, points[-1] if points else None


def proof_of(
    problem: QuadraticProblem,
    multipliers: NDArray[np.float64],
    held_point: NDArray[np.float64],
) -> Proof:
    """Return a proof by its multipliers and its point, with what holds that and what is open."""
    holding = everything_holding(problem, held_point, multipliers)
    clear = held_clearly(problem, held_point, multipliers, holding)
    least, _ = least_curvature(problem, held_point, multipliers, clear)
    return Proof(held_point, multipliers, holding, clear, least)


def findings(arguments: tuple[str, str, int]) -> list[Finding]:
    """Return what each start of one seed gave."""
    revision, family, seed = arguments
    case = posed(family, seed)
    found = []
    for index, (start, objective_scale) in enumerate(case.starts):
        name = f"{family} {seed}/{index}"
        earlier = load(f"git:{revision}")
        before = earlier.refine(case.problem.scaled(), start.copy(), objective_scale, STEP_LIMIT)
        after, held_point = refined_with_proof(case.problem, start, objective_scale)
        if is_the_same(before, after):
            found.append(Finding(UNCHANGED, name, "", 0))
        elif before.converged or not after.converged:
            found.append(Finding(CHANGED, name, f"{before.message} -> {after.message}", 0))
        elif held_point is None:
            found.append(Finding(NOT_PROVEN, name, "verified without a point of a proof", 0))
        elif before.step_count != after.step_count or not np.array_equal(before.point, after.point):
            steps = f"{before.step_count} -> {after.step_count} steps"
            found.append(Finding(MOVED, name, steps, 0))
        else:
            multipliers = np.asarray(after.multipliers) * objective_scale
            proof = proof_of(case.problem, multipliers, held_point)
            kind, why = judged(case, after, objective_scale, proof, seed)
            held = [int(np.sum(part)) for part in (*proof.holding, *proof.clear)]
            found.append(Finding(kind, name, why, sum(held[:2]) - sum(held[2:])))
    return found


def named(name: str) -> tuple[str, int, int]:
    """Return the family, the seed and the start of a result from its name, ``weak 16300/0``."""
    family, numbers = name.split()
    seed, index = numbers.split("/")
    return family, int(seed), int(index)


def keep(path: Path, more: list[str]) -> None:
    """Refine the results that a file keeps by name, and those named besides, and write it.

    Each is kept with its point, its multipliers in the units of the problem and the point
    of its proof, in the order of the families, the seeds and the starts. A result that no
    proof verifies ends the run, and the file is left as it was.
    """
    kept = {}
    for name in sorted({*json.loads(path.read_text()), *more}, key=named):
        family, seed, index = named(name)
        case = posed(family, seed)
        start, objective_scale = case.starts[index]
        result, held_point = refined_with_proof(case.problem, start, objective_scale)
        if not result.converged or held_point is None:
            raise SystemExit(f"{name} is not verified by a proof: {result.message}")
        kept[name] = {
            "point": np.asarray(result.point).tolist(),
            "multipliers": (np.asarray(result.multipliers) * objective_scale).tolist(),
            "held_point": held_point.tolist(),
        }
    path.write_text(json.dumps(kept, indent=1))


def main() -> None:
    """Run a family of the command line and say whether the bar is met, or keep results."""
    if sys.argv[1] == "keep":
        keep(Path(sys.argv[2]), sys.argv[3:])
        return
    revision, family, first, last = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    if family not in FAMILIES:
        raise SystemExit(f"no family {family!r}: one of {', '.join(FAMILIES)}")
    load(f"git:{revision}")
    counts: collections.Counter[str] = collections.Counter()
    held_by: collections.Counter[int] = collections.Counter()
    with Pool(PROCESS_COUNT) as pool:
        jobs = [(revision, family, seed) for seed in range(first, last)]
        for found in pool.imap(findings, jobs, chunksize=8):
            for finding in found:
                counts[finding.kind] += 1
                if finding.kind not in NOT_TURNED:
                    held_by[finding.weak_count] += 1
                if finding.kind not in (UNCHANGED, CLEAN):
                    sys.stdout.write(f"{finding.case}: {finding.kind}: {finding.detail}\n")
    sys.stdout.write(f"{family}, seeds {first} to {last - 1}, against {revision}:\n")
    for kind, number in counts.most_common():
        sys.stdout.write(f"{number:7d}  {kind}\n")
    for number, results in sorted(held_by.items()):
        sys.stdout.write(f"{results:7d}  of those that turned, with {number} held weakly\n")
    failed = sum(number for kind, number in counts.items() if kind.startswith(FAILS))
    sys.stdout.write(f"{held_by.total()} results turned; {failed} results fail the bar\n")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
