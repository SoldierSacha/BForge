"""The refinement against itself at a revision, with every result that leaves its point judged.

It is the bar of validation-saddles-verified-as-minima in ``docs/validation.md`` for a
change of which points ``refine`` leaves. Run it from the root of the repository, with the
revision to compare with, a family of problems, the first seed and the one after the last::

    uv run python -W ignore validation/optimizer_left_results.py b879d2a tangled 0 1500

The families are those of ``optimizer_turned_results.py``, each seed with one problem and
six starts, and the four of issue 101, ``plain``, ``box``, ``saddle`` and ``two``
(`small_multiplier_problem`), each seed with one problem and its one start. A fifth,
``bent``, has versions of the second example of that issue (`bent_way_problem`), and gives
them to the refinement as problems whose variables run from 0 to 1 with no offset. Every
start is refined with the module at the revision and with the module that is checked out.

A result *leaves* if it was converged at the revision and is not the same in every number
now: the point, the multipliers and their ranges, the number of steps and the message, with
the message that the revision gives a verified result read as the one that the module gives
now. Every other result must be the same in every number. A result that leaves is judged
by the judge without slack of section 13.7, with its correction of 2026-12-24 (`searched`
of ``optimizer_turned_results.py``):

- the lowest exactly feasible point within 1e-7 of its new end is not above that within 1e-7
  of the old result by as much as counts as a fall: eight times the noise of the judge, which
  is that of the cost at either end and that of the margins there, times the most that the
  multipliers of the old result can be. Each is the lowest that the judge finds, and a point
  that it finds beside one end counts beside the other where it is within 1e-7 of that too
  (`fall_between`);
- where the judge finds no lower point within 1e-4 of the old result, the new end is lower
  than the old by as much as counts, and is listed apart, or it is converged and the judge
  finds no lower point within 1e-4 of it either, and is listed apart. Or the run ends there
  not converged because the moves are refused (`ends_refused`), which is kind C of line 3
  and issue 129: it is listed apart, to be worked by hand, and the whole bar allows
  `REFUSED_LIMIT` such results. Otherwise a right result is lost, and the result fails.

The old result is judged on the problem. Where it violates a constraint, within the
tolerance, and the judge fails or finds a lower point without a feasible point at hand
beside the result, it is judged on the problem with every constraint that it violates moved
to it, as in section 13.7, and both ends are then measured on that problem. Where the new
end violates a constraint by no more than rounding, and the judge finds no exactly feasible
point beside it, the constraints that it violates are moved to it for the comparison of the
two ends (`measured_on`). Rounding is there what the judge takes for it or what the
refinement itself allows a margin to be off, whichever is more (`is_off_by_rounding`,
`refined_allowances`). Where the new end
is lower than the old by as much as counts, the result passes whatever is beside the old one,
and the judge is asked once, which tells the two kinds apart. Otherwise it is asked up to
three times, as in section 13.7. A search that fails and finds no lower point is taken to
have found nothing beside an old result, and not to have shown that nothing is lower beside
a new one: each is the reading that a result can fail by.

What the judge finds within any of its radii beside one end of a result counts beside the
other end as well, where it is within 1e-4 of the point that the other is measured from and
exactly feasible on its problem (`with_the_points_of`): a lower point that lies beside both
ends says the same of both.

In the four families of issue 101 a start that is a saddle by the numbers drawn must not be
verified at the start. Where it is left it is counted, and nothing more is asked of it.

``bent`` is run for the record of how many of its saddles stay, and no line of the bar is
asked of it. A saddle of it that is verified at its start is counted. A result of it that the
lines above would fail is listed as such, and the run does not fail for it. The refinement
is told that the variables of that family run from 0 to 1, and takes the rounding of a margin
from terms of that size, where the judge takes it from the terms of the problem, which are a
thousand times smaller and more.

A start from which ``refine`` raises an error with both modules is listed and left out: that
is issue 109, an error of SciPy's ``least_squares`` where a start violates a constraint, which
``refine`` raised up to the change of validation-further-starts-and-undefined-constraints, so
that both modules are then from before it. One from which it raises with one module alone
fails, as a start of that issue does where the revision is from before that change and the
module that is checked out is not.

Reported besides, and no condition: every new end that is converged is judged with the
constraints moved to it, and so is every result that stays converged on the first
`STAYING_SEEDS` seeds of a run. The script counts those with a lower point within 1e-4 and
gives the largest fall of each count. It also gives the most that the new end of a result
that left is above the old one, by the feasible points beside them: where the noise of the
judge is large, that shows whether a rise was counted as none.

``examples`` in the place of a revision runs the examples of
validation-saddles-verified-as-minima, whose least values are known in closed form, with the
module that is checked out::

    uv run python -W ignore validation/optimizer_left_results.py examples

`judged_call` judges one call of ``refine`` on any problem by the same lines, each end on
the quadratic model of the problem there. ``optimizer_before_after.py`` asks it of every call
of the batteries that leaves.

The script exits with an error if the bar is not met by the results of its run. It prints
how many of them are of kind C, which the bar counts over all its cases.
"""

import collections
import sys
from dataclasses import replace
from multiprocessing import Pool
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from optimizer_before_after import EARLIER_VERIFIED
from optimizer_differential import PROCESS_COUNT, STEP_LIMIT, load
from optimizer_oracle import (
    EPSILON,
    TOLERANCE_ON_A_STEP,
    cost_noise,
    is_exactly_feasible,
    judge,
    margin_terms,
)
from optimizer_problems import (
    BENT_WAY_FAMILY,
    JUDGED_REACH,
    SMALL_MULTIPLIER_FAMILIES,
    QuadraticProblem,
    bent_way_problem,
    small_multiplier_problem,
)
from optimizer_turned_results import (
    EFFORTS,
    FAMILIES,
    SAMPLE_COUNT,
    START_COUNT,
    Proof,
    feasible_beside,
    first_fall,
    has_searched,
    largest_multipliers,
    moved_to,
    posed,
    proof_of,
    searched,
)

import bforge
from bforge import _active_set

# The staying results of this many seeds, from the first of a run, are judged and counted.
STAYING_SEEDS = 100
# What the judge finds beside a point.
LOWER = "a lower point within 1e-4"
NOTHING = "no lower point within 1e-4"
UNDECIDED = "a search that failed, and no lower point"
NO_POINT = "no exactly feasible point to measure from"
# The kinds of a result that meet the bar, and those that do not, which begin with FAILS.
FAILS = "FAILS"
UNCHANGED = "the same in every number, converged or not"
CHANGED = "FAILS: was not converged, and is not the same in every number"
RAISED = "raised an error with both modules, which is issue 109"
RAISED_ONCE = "FAILS: raised an error with one of the two modules"
SADDLE_KEPT = "FAILS: a saddle by the numbers drawn, verified at the start"
SADDLE_COUNTED = "a saddle by the numbers drawn, verified at the start, which is only counted"
SADDLE_LEFT = "left a start that is a saddle by the numbers drawn"
HAD_LOWER = "left a result that had a lower point within 1e-4"
FOR_LOWER = "left a result with no lower point within 1e-4, for a lower one"
FOR_AS_GOOD = "left a result with no lower point within 1e-4, for one that is as good"
HIGHER = "FAILS: left, and ends higher than the feasible point beside the old result"
LOST = "FAILS: left a result with no lower point within 1e-4, for one that is not as good"
REFUSED = (
    "left a result with no lower point within 1e-4, for a point that is not higher, where the "
    "moves are refused"
)
UNMEASURED = "FAILS: left, and the judge has no feasible point to measure from"
MOVED_TO_IT = ", with the constraints moved to the old result"
MOVED_TO_END = ", with the constraints moved to the new end"
MOVED_TO_BOTH = ", with the constraints moved to the old result and to the new end"
# Kind C of line 3 of the bar: this many results at the most in the whole bar, and one more fails.
REFUSED_LIMIT = 3


class Ground(NamedTuple):
    """What the judge finds beside a point."""

    kind: str
    """One of `LOWER`, `NOTHING`, `UNDECIDED` and `NO_POINT`."""
    cost: float
    """The cost of the exactly feasible point that the falls are measured from, or ``nan``."""
    fall: float
    """The largest fall within a radius, or zero."""
    counted_as_none: float
    """The largest fall that would have counted as none: eight times the noise of the judge."""
    measured_from: NDArray[np.float64] | None = None
    """The exactly feasible point that the falls are measured from, if the judge gave it."""
    found: tuple[NDArray[np.float64], ...] = ()
    """The lowest exactly feasible points that the judge found within its radii."""


class End(NamedTuple):
    """One end of a result that left, with the problem that it is measured on."""

    problem: QuadraticProblem
    point: NDArray[np.float64]
    level: float = 0.0
    """What is added to a cost of the problem for the cost that the two ends are compared by."""


class Finding(NamedTuple):
    """What one start gave."""

    kind: str
    case: str
    detail: str
    new_ground: Ground | None = None
    """What the judge finds beside the new end, if the result left and that end is converged."""
    stayed_ground: Ground | None = None
    """What it finds beside a result that stayed converged, if that was asked."""
    counted_as_none: float = 0.0
    """The largest fall that counted as none between the two ends of a result that left."""
    higher: float = 0.0
    """How far the new end is above the old one, by the feasible points beside them, or zero."""


class Posed(NamedTuple):
    """A problem, its starts, each with the scale of the cost, and whether the start is a saddle."""

    problem: QuadraticProblem
    starts: list[tuple[NDArray[np.float64], float]]
    is_saddle: bool
    is_only_counted: bool = False
    """Whether a saddle that is verified at the start is counted and no failure.

    The problem is then given to the refinement with no offset, whatever its centre: as one
    whose variables run from 0 to 1.
    """

    def scaled(self) -> _active_set.ScaledProblem:
        """Return the problem in the form that ``refine`` takes."""
        scaled = self.problem.scaled()
        if not self.is_only_counted:
            return scaled
        return replace(scaled, offsets=np.zeros(self.problem.variable_count))


def posed_for_leaving(family: str, seed: int) -> Posed:
    """Return the problem of a seed and its starts, of any family of this script."""
    if family in SMALL_MULTIPLIER_FAMILIES:
        problem, least, rounding = small_multiplier_problem(np.random.default_rng(seed), family)
        return Posed(problem, [(np.full(problem.variable_count, 0.5), 1.0)], least < -rounding)
    if family == BENT_WAY_FAMILY:
        problem, least, rounding = bent_way_problem(np.random.default_rng(seed))
        start = (np.full(problem.variable_count, 0.5), 1.0)
        return Posed(problem, [start], least < -rounding, is_only_counted=True)
    case = posed(family, seed)
    return Posed(case.problem, case.starts, False)


def is_the_same(before: _active_set.Refinement, after: _active_set.Refinement) -> bool:
    """Tell whether two results are the same in every number, ``nan`` for ``nan``.

    The message that a revision before issue 101 gives a verified result is read as the one
    that the module gives now.
    """
    earlier = before.message.replace(EARLIER_VERIFIED, _active_set.MESSAGE_VERIFIED)
    return (
        before.converged == after.converged
        and earlier == after.message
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


def ground_of(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    proof: Proof,
    seed: int,
    efforts: tuple[int, ...] = EFFORTS,
) -> Ground:
    """Return what the judge finds beside a point of a problem, from its searches together."""
    verdict = searched(problem, point, proof, seed, efforts)
    if not verdict.is_feasible:
        return Ground(NO_POINT, float("nan"), 0.0, 0.0)
    counted_as_none = 8.0 * verdict.noise
    found = tuple(place for place in verdict.found if place is not None)
    if first_fall(verdict) is not None:
        fall = max(verdict.falls)
        return Ground(LOWER, verdict.cost, fall, counted_as_none, verdict.measured_from, found)
    kind = NOTHING if has_searched(verdict) else UNDECIDED
    return Ground(kind, verdict.cost, 0.0, counted_as_none, verdict.measured_from, found)


def with_the_points_of(ground: Ground, problem: QuadraticProblem, other: Ground | None) -> Ground:
    """Count beside one end of a result the points that the judge found beside the other.

    ``ground`` is what the judge found beside the one end, on ``problem``, and ``other`` what
    it found beside the other end. A point that it found there within any of its radii is a
    point beside this end too where it is within 1e-4, in every variable, of the point that
    this end is measured from, and exactly feasible on its problem. Where such a point is
    lower than that one by more than counts as none here, this end has a lower point within
    1e-4, by the largest such fall or its own. Two ends in one neighbourhood then have the
    same said of them, whichever of the two searches came upon the point.
    """
    if other is None or ground.measured_from is None:
        return ground
    falls = [
        ground.cost - problem.cost(place)
        for place in other.found
        if float(np.max(np.abs(place - ground.measured_from))) <= JUDGED_REACH
        and is_exactly_feasible(problem, place)
    ]
    fall = max(falls, default=0.0)
    if fall <= max(ground.counted_as_none, ground.fall):
        return ground
    return ground._replace(kind=LOWER, fall=fall)


def old_ground(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    proof: Proof,
    seed: int,
    efforts: tuple[int, ...],
) -> tuple[Ground, QuadraticProblem]:
    """Return what the judge finds beside an old result, and the problem that it was judged on.

    That is the problem, or the problem with every constraint that the result violates moved
    to it: where the result violates one and the judge fails, or finds a lower point with no
    feasible point at hand beside the result to measure from.
    """
    ground = ground_of(problem, point, proof, seed, efforts)
    is_adrift = ground.kind == LOWER and feasible_beside(problem, point, proof) is None
    if problem.violation(point) == 0.0 or not (ground.kind in (UNDECIDED, NO_POINT) or is_adrift):
        return ground, problem
    moved = moved_to(problem, point)
    return ground_of(moved, point, proof, seed, efforts), moved


def counts_beside(
    problem: QuadraticProblem, point: NDArray[np.float64], other: NDArray[np.float64] | None
) -> bool:
    """Tell whether a point is an exactly feasible one within 1e-7 of another, in every variable."""
    if other is None:
        return False
    is_near = bool(np.max(np.abs(other - point)) <= TOLERANCE_ON_A_STEP)
    return is_near and is_exactly_feasible(problem, other)


def lowest_beside(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    seed: int,
    found: NDArray[np.float64] | None = None,
) -> tuple[float, NDArray[np.float64] | None]:
    """Return the lowest exactly feasible point found within 1e-7 of a point, after its cost.

    Once the point is on the constraints, as the judge measures from, or the feasible point
    at hand beside it if that is lower. A point that was ``found`` beside another point is
    at hand as well, where it is within 1e-7 of this one. The cost is ``nan``, and the point
    None, if there is no feasible point within 1e-6.
    """
    nothing = proof_of(problem, np.zeros(problem.bounds.size), point)
    at_hand = [feasible_beside(problem, point, nothing)]
    at_hand += [found] if counts_beside(problem, point, found) else []
    known = min((place for place in at_hand if place is not None), key=problem.cost, default=None)
    generator = np.random.default_rng(seed)
    verdict = judge(problem, point, generator, START_COUNT, SAMPLE_COUNT, (), known)
    return verdict.cost, verdict.measured_from


def fall_between(old: Ground, old_end: End, new_end: End, seed: int) -> float:
    """Return how much lower the feasible point beside a new end is than that beside the old.

    Each is the lowest exactly feasible point that the judge finds within 1e-7 of its end,
    which is what line 2 of the bar compares, and ``old`` is what it found beside the old
    result. Two searches of one neighbourhood end at two points, and the difference of their
    costs is no rise or fall of the result. So a point that is found beside one end counts
    beside the other as well, where it is within 1e-7 of that end and exactly feasible on its
    problem: the lowest point beside that end is at least as low. It is ``nan`` if the new
    end has no feasible point within 1e-6.
    """
    new_cost, found = lowest_beside(new_end.problem, new_end.point, seed, old.measured_from)
    old_cost = old.cost
    if counts_beside(old_end.problem, old_end.point, found):
        old_cost = min(old_cost, float(old_end.problem.cost(found)))
    return float((old_end.level + old_cost) - (new_end.level + new_cost))


def what_counts(
    largest: NDArray[np.float64], ends: list[tuple[QuadraticProblem, NDArray[np.float64]]]
) -> float:
    """Return the fall between two ends that counts as one: eight times the noise of the judge.

    Each end is given with the problem that it is measured on. The noise is that of the cost
    at either end, and eight rounding errors of the terms of each margin there times the most
    that its multiplier can be at the old result (`largest_multipliers`), which is given.
    """
    noises = [
        cost_noise(problem, end)
        + 8.0 * EPSILON * float(largest @ margin_terms(problem, end)[: largest.size])
        for problem, end in ends
    ]
    return 8.0 * max(noises)


def counted_between(
    problem: QuadraticProblem,
    proof: Proof,
    old_point: NDArray[np.float64],
    new_point: NDArray[np.float64],
) -> float:
    """Return the fall that counts as one between the two ends of a result, on one problem."""
    largest = largest_multipliers(problem, proof)
    return what_counts(largest, [(problem, old_point), (problem, new_point)])


def rise_of(fall: float) -> float:
    """Return how far a new end is above the old one, from the fall between them, or zero."""
    return -fall if fall < 0.0 else 0.0


def refined_allowances(
    scaled: Any, point: NDArray[np.float64], objective_scale: float
) -> NDArray[np.float64]:
    """Return what the refinement allows each margin of a problem to be off at a point.

    ``scaled`` is the problem as ``refine`` is given it. The allowance is `_MARGIN_NOISE` of
    the library, 64 rounding errors, times the sum of the magnitudes of the terms of the
    margin as the refinement counts them: with each variable at its size in the units of the
    problem, which the offsets of the problem give. For a problem that is given with no
    offset a variable in the middle of its range counts as 1/2, and for one that counts its
    variables from a centre it counts as its distance from there.
    """
    expansion = _active_set._expand(scaled, np.asarray(point, dtype=np.float64), objective_scale)
    return np.asarray(_active_set._MARGIN_NOISE * expansion.margin_terms, dtype=np.float64)


def is_off_by_rounding(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    allowed: NDArray[np.float64] | None = None,
) -> bool:
    """Tell whether a point violates a constraint, and none by more than rounding.

    That is one rounding error of each variable times the gradient of the margin, and eight
    of the terms of the margin, which is how far inside a bound the judge puts a point
    (`onto_constraints`). Where the terms are far smaller than the variables, a step of the
    judge onto a constraint that is violated by so little can be shorter than the spacing
    of the variables, and then changes nothing.

    ``allowed`` is what the refinement allows each margin to be off (`refined_allowances`),
    where the point is an end of it. A violation counts as rounding up to that too: the
    refinement takes such a point for one that meets the constraint, so that an end of it
    can be off by as much, and the judge then has no feasible point beside it.
    """
    margins = problem.margins(point)
    violations = np.where(problem.is_equality, np.abs(margins), np.maximum(-margins, 0.0))
    of_the_variables = EPSILON * (np.abs(problem.jacobian(point)) @ np.abs(point))
    rounding = of_the_variables + 8.0 * EPSILON * margin_terms(problem, point)
    if allowed is not None:
        rounding = np.maximum(rounding, allowed)
    return bool(np.any(violations > 0.0) and np.all(violations <= rounding))


def measured_on(
    problem: QuadraticProblem,
    ends: tuple[NDArray[np.float64], NDArray[np.float64]],
    proof: Proof,
    seed: int,
    efforts: tuple[int, ...],
    at_the_end: QuadraticProblem | None = None,
    allowed: NDArray[np.float64] | None = None,
) -> tuple[Ground, QuadraticProblem, QuadraticProblem, str]:
    """Return what is beside an old result, the problems for its two ends, and how they moved.

    The ends are the old result and the new end. The first problem is the one that the old
    result is judged on (`old_ground`), and the new end is measured on the same one.

    Where the new end violates a constraint of it by no more than rounding
    (`is_off_by_rounding`), and the judge finds no exactly feasible point beside that end,
    every constraint that the new end violates is moved to it, in the problem of either end,
    and the two ends are compared on that. What is beside the old result stays as it was
    judged, and its feasible point is looked for again on the moved problem. A new end that
    violates a constraint by more is not moved to: with no feasible point beside it, it is
    not to be measured, since the move would credit it with what the violation buys.
    ``allowed`` is what the refinement allows each margin to be off at the new end, which
    counts as rounding there too.

    ``at_the_end`` is the problem that the new end is measured on where that is another: the
    model at that end of a problem that is not quadratic, with the same constraints. Each
    of them is then moved as far in the one problem as in the other.
    """
    old_point, new_point = ends
    old, judged_on = old_ground(problem, old_point, proof, seed, efforts)
    moved = MOVED_TO_IT if judged_on is not problem else ""
    beside_new = judged_on
    if at_the_end is not None:
        to_the_old = judged_on.bounds - problem.bounds
        beside_new = replace(at_the_end, bounds=at_the_end.bounds + to_the_old)
    if not is_off_by_rounding(beside_new, new_point, allowed):
        return old, judged_on, beside_new, moved
    if not np.isnan(lowest_beside(beside_new, new_point, seed, old.measured_from)[0]):
        return old, judged_on, beside_new, moved
    to_the_new = moved_to(beside_new, new_point).bounds - beside_new.bounds
    judged_on = replace(judged_on, bounds=judged_on.bounds + to_the_new)
    beside_new = replace(beside_new, bounds=beside_new.bounds + to_the_new)
    beside_new = judged_on if at_the_end is None else beside_new
    cost, found = lowest_beside(judged_on, old_point, seed, old.measured_from)
    old = old._replace(cost=cost, measured_from=found)
    return old, judged_on, beside_new, MOVED_TO_BOTH if moved else MOVED_TO_END


def ends_refused(result: _active_set.Refinement) -> bool:
    """Tell whether a result is not converged because the moves were refused at its end.

    That is the end of ``refine`` with the message that no step which the derivatives point
    to lowers the minimized quantity.
    """
    return not result.converged and result.message == _active_set.MESSAGE_NO_DECREASE


def kind_of_leaving(
    old: Ground, fall: float, counts: float, new: Ground | None, is_refused: bool
) -> str:
    """Return the kind of a result that left, from what the judge found.

    ``old`` is what is beside the old result, ``fall`` how much lower the feasible point
    beside the new end is than that beside the old result, ``counts`` the fall that counts as
    one, and ``new`` what is beside the new end if that is converged. ``is_refused`` says
    whether the new end is one at which the moves were refused (`ends_refused`): a result
    with no lower point beside it that is left for such an end, which is not higher by as
    much as counts, is of kind C of line 3 of the bar.
    """
    if old.kind == NO_POINT or not np.isfinite(fall):
        return UNMEASURED
    if fall < -counts:
        return HIGHER
    if old.kind == LOWER:
        return HAD_LOWER
    if fall > counts:
        return FOR_LOWER
    if new is not None and new.kind == NOTHING:
        return FOR_AS_GOOD
    return REFUSED if new is None and is_refused else LOST


def judged_leaving(
    problem: QuadraticProblem,
    before: _active_set.Refinement,
    after: _active_set.Refinement,
    objective_scale: float,
    seed: int,
    scaled: Any = None,
) -> tuple[str, str, Ground | None, float, float]:
    """Return the kind of a result that left, what was found, and the ground of its new end.

    With them come the fall between its two ends that counted as none, and how far the new
    end is above the old one. The old result is first judged once. Where the new end is
    lower by as much as counts, that is all: the result passes whatever more searches would
    find. Otherwise the judge is asked as often as `searched` asks it. What it finds beside
    either end counts beside the other as well (`with_the_points_of`).

    ``scaled`` is the problem as the refinement was given it. With it, the new end counts as
    off by rounding up to what the refinement allows there (`refined_allowances`).
    """
    old_point, new_point = np.asarray(before.point), np.asarray(after.point)
    ends = (old_point, new_point)
    proof = proof_of(problem, np.asarray(before.multipliers) * objective_scale, old_point)
    allowed = None if scaled is None else refined_allowances(scaled, new_point, objective_scale)
    old, judged_on, _, moved = measured_on(problem, ends, proof, seed, EFFORTS[:1], None, allowed)
    fall = fall_between(old, End(judged_on, old_point), End(judged_on, new_point), seed)
    counts = counted_between(judged_on, proof, old_point, new_point)
    if not fall > counts:
        old, judged_on, _, moved = measured_on(problem, ends, proof, seed, EFFORTS, None, allowed)
        fall = fall_between(old, End(judged_on, old_point), End(judged_on, new_point), seed)
        counts = counted_between(judged_on, proof, old_point, new_point)
    new = new_ground(problem, after, objective_scale, seed) if after.converged else None
    old = with_the_points_of(old, judged_on, new)
    if new is not None:
        new = with_the_points_of(new, moved_to(problem, new_point), old)
    kind = kind_of_leaving(old, fall, counts, new, ends_refused(after))
    moved = "" if kind.startswith(FAILS) else moved
    beside = "not converged" if new is None else f"converged, with {new.kind}"
    detail = (
        f"the old result has {old.kind}, and the new end is lower by "
        f"{fall:.1e}, where {counts:.0e} counts; it is {beside}, "
        f"{float(np.max(np.abs(new_point - old_point))):.1e} away"
    )
    return kind + moved, detail, new, counts, rise_of(fall)


def new_ground(
    problem: QuadraticProblem, result: _active_set.Refinement, objective_scale: float, seed: int
) -> Ground:
    """Return what the judge finds beside a converged result, with the constraints moved to it."""
    point = np.asarray(result.point)
    proof = proof_of(problem, np.asarray(result.multipliers) * objective_scale, point)
    return ground_of(moved_to(problem, point), point, proof, seed)


def refined_twice(
    earlier: Any, scaled: Any, start: NDArray[np.float64], objective_scale: float
) -> tuple[list[_active_set.Refinement], list[str]]:
    """Refine a start with the module of the revision and with the one that is checked out.

    Returned are the results of those that returned one, the revision's first, and the
    errors of those that raised.
    """
    results, errors = [], []
    for module in (earlier, _active_set):
        try:
            results.append(module.refine(scaled, start.copy(), objective_scale, STEP_LIMIT))
        except ValueError as error:
            errors.append(str(error))
    return results, errors


def finding_of(
    case: Posed,
    name: str,
    start: tuple[NDArray[np.float64], float],
    before: _active_set.Refinement,
    after: _active_set.Refinement,
    seed: int,
    is_staying_judged: bool,
) -> Finding:
    """Return what became of the result of one start, which is given with the scale of its cost."""
    point, objective_scale = start
    is_at_start = bool(after.converged and np.array_equal(after.point, point))
    if case.is_saddle and is_at_start:
        kind = SADDLE_COUNTED if case.is_only_counted else SADDLE_KEPT
        return Finding(kind, name, after.message)
    if is_the_same(before, after):
        ground = None
        if is_staying_judged and after.converged:
            ground = new_ground(case.problem, after, objective_scale, seed)
        return Finding(UNCHANGED, name, "", stayed_ground=ground)
    if not before.converged:
        return Finding(CHANGED, name, f"{before.message} -> {after.message}")
    if case.is_saddle and np.array_equal(before.point, point):
        new = new_ground(case.problem, after, objective_scale, seed) if after.converged else None
        return Finding(SADDLE_LEFT, name, "", new)
    kind, detail, new, counts, higher = judged_leaving(
        case.problem, before, after, objective_scale, seed, case.scaled()
    )
    return Finding(kind, name, detail, new, counted_as_none=counts, higher=higher)


def findings(arguments: tuple[str, str, int, bool]) -> list[Finding]:
    """Return what each start of one seed gave."""
    revision, family, seed, is_staying_judged = arguments
    case = posed_for_leaving(family, seed)
    earlier = load(f"git:{revision}")
    found = []
    for index, start in enumerate(case.starts):
        name = f"{family} {seed}/{index}"
        results, errors = refined_twice(earlier, case.scaled(), *start)
        if errors:
            found.append(Finding(RAISED if len(errors) == 2 else RAISED_ONCE, name, errors[0]))
        else:
            found.append(finding_of(case, name, start, *results, seed, is_staying_judged))
    return found


def counted(grounds: list[Ground]) -> str:
    """Return how many of some points have a lower point within 1e-4, and the largest fall."""
    lower = [ground.fall for ground in grounds if ground.kind == LOWER]
    unsure = sum(ground.kind in (UNDECIDED, NO_POINT) for ground in grounds)
    largest = f", by {max(lower):.1e} at the most" if lower else ""
    as_none = max((ground.counted_as_none for ground in grounds), default=0.0)
    return (
        f"{len(lower)} of {len(grounds)} have a lower point within 1e-4{largest}; "
        f"{unsure} more have a search that failed or no feasible point; "
        f"the largest fall that counted as none is {as_none:.1e}"
    )


def listed(finding: Finding) -> str:
    """Return the line of a finding, or nothing where the finding is only counted.

    A result that is unchanged, that left a saddle or that had a lower point is only counted,
    unless its new end is converged and the judge does not show that nothing is lower there.
    """
    ground = finding.new_ground
    is_counted = finding.kind in (UNCHANGED, SADDLE_LEFT, HAD_LOWER)
    if is_counted and (ground is None or ground.kind == NOTHING):
        return ""
    beside = ""
    if ground is not None:
        beside = f" Beside the new end: {ground.kind}, by {ground.fall:.1e}."
    return f"{finding.case}: {finding.kind}: {finding.detail}{beside}\n"


def model_at(problem: Any, point: NDArray[np.float64], objective_scale: float) -> QuadraticProblem:
    """Return the quadratic model of a problem of ``refine`` at a point, in scaled variables.

    Its cost is that of the problem less its value at the point, in the units of the problem,
    and its margins are those of the problem to second order. The sums of the magnitudes of
    the terms of the cost and of each margin at the point, as ``refine`` takes them, are the
    floors of those of the model: the model is rounded as the problem is, and not as its own
    terms, which vanish at the point.
    """
    expansion = _active_set._expand(problem, np.asarray(point, dtype=np.float64), objective_scale)
    return QuadraticProblem(
        curvature=expansion.hessian * objective_scale,
        slope=expansion.gradient * objective_scale,
        rates=expansion.jacobian,
        bounds=-expansion.margins,
        bends=expansion.margins_hessian,
        is_equality=np.asarray(expansion.is_equality, dtype=bool),
        centre=expansion.point,
        cost_floor=(abs(expansion.value) + expansion.value_terms) * objective_scale,
        margin_floors=expansion.margin_terms,
    )


def judged_call(
    problem: Any,
    before: _active_set.Refinement,
    after: _active_set.Refinement,
    objective_scale: float,
    seed: int,
) -> tuple[str, str]:
    """Return the kind of a call of ``refine`` that left, on any problem, and what was found.

    The judge takes quadratic problems. The old result is judged on the quadratic model of
    the problem there. For a quadratic problem that model is the problem, the new end is
    measured on it too, and this is what `judged_leaving` does. For any other the lowest
    exactly feasible point within 1e-7 of the new end, which is what line 2 of the bar
    compares, is looked for on the model at that end, and the cost between the two ends,
    which may be far apart, is taken from the problem itself. A fall of third order within
    1e-4 is then not judged, and the detail says that the problem is not quadratic. The
    constraints are moved to an end that violates them as `measured_on` has it, in either
    case, with what the refinement allows for the rounding of a margin of the problem at the
    new end (`refined_allowances`), and the kind says so. For a quadratic problem what the
    judge finds beside either
    end counts beside the other as well (`with_the_points_of`). For any other the two ends
    are judged on two models, and a point of the one is none of the other.
    """
    old_point, new_point = np.asarray(before.point), np.asarray(after.point)
    model = model_at(problem, old_point, objective_scale)
    proof = proof_of(model, np.asarray(before.multipliers) * objective_scale, old_point)
    at_the_end = model_at(problem, new_point, objective_scale)
    is_quadratic = is_the_model(problem, model, new_point, objective_scale)
    allowed = refined_allowances(problem, new_point, objective_scale)
    other = None if is_quadratic else at_the_end
    old, judged_on, beside_new, moved = measured_on(
        model, (old_point, new_point), proof, seed, EFFORTS, other, allowed
    )
    old_end = End(judged_on, old_point, cost_of(problem, old_point) - judged_on.cost(old_point))
    new_end = old_end._replace(point=new_point)
    if not is_quadratic:
        level = cost_of(problem, new_point) - beside_new.cost(new_point)
        new_end = End(beside_new, new_point, level)
    fall = fall_between(old, old_end, new_end, seed)
    largest = largest_multipliers(judged_on, proof)
    counts = what_counts(largest, [(judged_on, old_point), (new_end.problem, new_point)])
    new = new_ground(at_the_end, after, objective_scale, seed) if after.converged else None
    if is_quadratic:
        old = with_the_points_of(old, judged_on, new)
        if new is not None:
            new = with_the_points_of(new, moved_to(at_the_end, new_point), old)
    kind = kind_of_leaving(old, fall, counts, new, ends_refused(after))
    kind += "" if kind.startswith(FAILS) else moved
    detail = (
        f"the old result has {old.kind}, and the new end is lower by {fall:.1e}, where "
        f"{counts:.0e} counts; the problem is {'quadratic' if is_quadratic else 'not quadratic'}"
    )
    return kind, detail


def cost_of(problem: Any, point: NDArray[np.float64]) -> float:
    """Return the minimized quantity of a problem of ``refine`` at a point, in its units."""
    return float(problem.objective_and_gradient(jnp.asarray(point))[0])


def is_the_model(
    problem: Any, model: QuadraticProblem, point: NDArray[np.float64], objective_scale: float
) -> bool:
    """Tell whether a problem has the second derivatives of its model at another point too."""
    other = model_at(problem, point, objective_scale)
    scale = float(np.max(np.abs(model.curvature), initial=0.0)) + float(
        np.max(np.abs(model.bends), initial=0.0)
    )
    difference = float(np.max(np.abs(other.curvature - model.curvature), initial=0.0)) + float(
        np.max(np.abs(other.bends - model.bends), initial=0.0)
    )
    return difference <= 1.0e-9 * scale


def main() -> None:
    """Run a family of the command line and say whether the bar is met, or run the examples."""
    if sys.argv[1] == "examples":
        examples()
        return
    revision, family, first, last = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    families = (*FAMILIES, *SMALL_MULTIPLIER_FAMILIES, BENT_WAY_FAMILY)
    if family not in families:
        raise SystemExit(f"no family {family!r}: one of {', '.join(families)}")
    load(f"git:{revision}")
    counts: collections.Counter[str] = collections.Counter()
    new_grounds: list[Ground] = []
    stayed_grounds: list[Ground] = []
    as_none, higher = 0.0, 0.0
    with Pool(PROCESS_COUNT) as pool:
        jobs = [
            (revision, family, seed, seed < first + STAYING_SEEDS) for seed in range(first, last)
        ]
        for found in pool.imap(findings, jobs):
            for finding in found:
                counts[finding.kind] += 1
                as_none = max(as_none, finding.counted_as_none)
                higher = max(higher, finding.higher)
                if finding.new_ground is not None:
                    new_grounds.append(finding.new_ground)
                if finding.stayed_ground is not None:
                    stayed_grounds.append(finding.stayed_ground)
                sys.stdout.write(listed(finding))
    sys.stdout.write(f"{family}, seeds {first} to {last - 1}, against {revision}:\n")
    for kind, number in counts.most_common():
        sys.stdout.write(f"{number:7d}  {kind}\n")
    stayed = (UNCHANGED, CHANGED, RAISED, RAISED_ONCE, SADDLE_COUNTED)
    left = sum(number for kind, number in counts.items() if kind not in stayed)
    failed = sum(number for kind, number in counts.items() if kind.startswith(FAILS))
    refused = sum(number for kind, number in counts.items() if kind.startswith(REFUSED))
    sys.stdout.write(f"new ends that are converged: {counted(new_grounds)}\n")
    sys.stdout.write(
        f"results that stay converged, on the first {min(STAYING_SEEDS, last - first)} seeds: "
        f"{counted(stayed_grounds)}\n"
    )
    sys.stdout.write(
        f"between the two ends of a result that left, {as_none:.1e} counted as none, and the most "
        f"that a new end is above the old one is {higher:.1e}\n"
    )
    sys.stdout.write(
        f"{refused} results are of kind C of line 3, of which the whole bar allows "
        f"{REFUSED_LIMIT}\n"
    )
    if family == BENT_WAY_FAMILY:
        sys.stdout.write(
            f"{left} results left or are saddles; {failed} results are not as lines 1 to 3 ask, "
            "which no line asks of this family\n"
        )
        return
    failed += max(refused - REFUSED_LIMIT, 0)
    sys.stdout.write(f"{left} results left or are saddles; {failed} results fail the bar\n")
    if failed:
        raise SystemExit(1)


class Example(NamedTuple):
    """A problem whose start passed the test for a minimum, and what is known of its least."""

    name: str
    functions: dict[str, Any]
    limits: dict[str, tuple[float, float]]
    bounded: tuple[str, ...]
    cost: float | None
    """The least cost, in closed form, or None where only a bound is known."""
    below: float
    """A cost that the result must be below: that of a feasible point that is known."""
    multipliers: tuple[tuple[float, ...], ...]
    """The sets of multipliers that the result may have, or none where they are not known."""
    start: float = 0.0
    """The value of every variable at the start."""


SMALL, LACKING, COUPLING = 4.2e-7, 1.0e-2, 1.0e-4
BEND = 0.95 * LACKING / SMALL
WIDE = (-0.5, 0.5)
UNIT = (0.0, 1.0)
EXAMPLES = [
    Example(
        "a curvature that a small coupling hides",
        {"cost": lambda a, b, q: -(b**2) / 2 + 1e-9 * a * b + q + a * q, "held": lambda q: q},
        {"a": WIDE, "b": WIDE, "q": WIDE},
        ("held",),
        -0.125 - 2.5e-10,
        -0.125,
        ((1.5,), (0.5,)),
    ),
    Example(
        "a bound with a small multiplier",
        {
            "cost": lambda u, v, w: (
                SMALL * v + (v + w) ** 2 / 2 - LACKING * u**2 / 2 + COUPLING * u * (v + w)
            ),
            "margin": lambda u, v: v - BEND * u**2 / 2,
        },
        {"u": WIDE, "v": WIDE, "w": WIDE},
        ("margin",),
        None,
        0.0,
        (),
    ),
    Example(
        "a slope along a level direction",
        {"cost": lambda z, q: 9e-8 * z + q + z * q, "held": lambda q: q},
        {"z": WIDE, "q": WIDE},
        ("held",),
        -4.5e-8,
        -4.4e-8,
        ((0.5,),),
    ),
    Example(
        "a bound that holds clearly only beside another",
        {
            "cost": lambda u, v, w: 5e-8 * w + v**2 / 2 + 0.5 * u * w,
            "first": lambda u, v, w: v - 0.5 * u * w / 5e-8,
            "second": lambda u, v, w: v + w - 1e7 * u**2,
        },
        {"u": WIDE, "v": WIDE, "w": WIDE},
        ("first", "second"),
        None,
        -1.0e-8,
        (),
    ),
    Example(
        "a slope past a limit that holds with the wrong sign",
        {"cost": lambda z, q: z - 9e-8 * q + z * q, "held": lambda z: z},
        {"z": WIDE, "q": (0.0, 0.5)},
        ("held",),
        -4.5e-8,
        -4.4e-8,
        ((1.5,),),
    ),
    Example(
        "a slope past an inequality that holds with the wrong sign",
        {"cost": lambda z, q: z - 9e-8 * q + z * q, "held": lambda z: z, "other": lambda q: q},
        {"z": WIDE, "q": WIDE},
        ("held", "other"),
        -4.5e-8,
        -4.4e-8,
        ((1.5, 0.0),),
    ),
    # The second with every variable from 0 to 1 and 1/2 at the saddle. The least is where v
    # meets its limit, with u**2 = 1 / BEND and w = -v - COUPLING u. For u above zero w is
    # stopped by its limit and v ends 6.4e-7 short of its own: that minimum is 1.4e-14 higher
    # and its multiplier 3.3e-8 of itself lower, which the tolerances of `examples` take.
    Example(
        "a bound with a small multiplier, with every variable from 0 to 1",
        {
            "cost": lambda u, v, w: (
                SMALL * (v - 0.5)
                + (v + w - 1.0) ** 2 / 2
                - LACKING * (u - 0.5) ** 2 / 2
                + COUPLING * (u - 0.5) * (v + w - 1.0)
            ),
            "margin": lambda u, v: (v - 0.5) - BEND * (u - 0.5) ** 2 / 2,
        },
        {"u": UNIT, "v": UNIT, "w": UNIT},
        ("margin",),
        SMALL / 2 - (LACKING + COUPLING**2) / (2 * BEND),
        -1.09e-8,
        (((LACKING + COUPLING**2) / BEND,),),
        0.5,
    ),
]


def examples() -> None:
    """Run the examples of the bar through ``optimize`` and compare each with what is known.

    They are the examples of validation-saddles-verified-as-minima in ``docs/validation.md``.
    """
    failed = 0
    for example in EXAMPLES:
        result = bforge.optimize(
            bforge.assemble(example.functions),
            "cost",
            example.limits,
            constraints=[bforge.at_least(name, 0.0) for name in example.bounded],
            start=dict.fromkeys(example.limits, example.start),
        )
        cost = float(result.values["cost"])
        is_met = cost < example.below
        if example.cost is not None:
            is_met = is_met and result.converged and abs(cost - example.cost) <= 1e-9 * 0.125
        if example.multipliers:
            is_met = is_met and any(
                np.allclose(result.multipliers, known, rtol=1e-6, atol=1e-9)
                for known in example.multipliers
            )
        failed += not is_met
        sys.stdout.write(
            f"{'met  ' if is_met else 'FAILS'} {example.name}: converged {result.converged}, cost "
            f"{cost:.9e}, multipliers {tuple(float(value) for value in result.multipliers)}\n"
        )
    sys.stdout.write(f"{failed} of {len(EXAMPLES)} examples fail the bar\n")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
