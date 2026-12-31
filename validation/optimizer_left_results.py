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
to it, as in section 13.7. The two ends are then compared on the problem as it is posed,
where the judge finds an exactly feasible point of it beside each, and on the moved problem
where it does not (`compared`): the moved problem credits the old result with what its
violation bought, and asks the new end to meet constraints that are not those of the
problem. Where the new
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
ends says the same of both. One that is within 1e-7 of the point that an end is measured
from is the point that the end is measured from, so that two ends of one neighbourhood are
measured from one point.

The noise of the judge has the rounding of each margin times the most that its multiplier
can be, which has no bound. A new end that is above the old one by more than the rounding
of the cost explains, and passes because that of the margins counts too, has a kind of its
own and is listed (`read_with`), and the falls beside an end that count as none for the same
reason are counted (`hidden_by_margins`).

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
that both modules are then from before it. One from which the module of the revision alone
raised had no result to compare with: it is listed with what it gives now, and no line of
the bar is asked of it. One from which the module that is checked out alone raises fails.

Reported besides, and no condition: every new end that is converged is judged with the
constraints moved to it, and so is every result that stays converged on the first
`STAYING_SEEDS` seeds of a run. The script counts those with a lower point within 1e-4 and
gives the largest fall of each count. It also gives the most that the new end of a result
that left is above the old one, by the feasible points beside them: where the noise of the
judge is large, that shows whether a rise was counted as none.

The result of the revision for every start, what the judge found beside a result that
stays, and how a result that left was judged are kept below ``output/optimizer_kept/``
(``optimizer_kept.py``). A second run against a revision with the same module reads them, and
asks the judge only of what has changed since: a start that is another, or whose problem,
scale or limit on the steps is, which is refined with the module of the revision again as
well, a result of the module that is checked out which is another than it was, a result
that left whose margins the refinement allows to be off by another amount at its new end,
or everything where a script of the judge has changed.
The output says how much was read, and what the time of the processor went to. A run of the
script against the revision that is checked out keeps the results of that state, with what
is beside those that the bar reports on, before a change is made.

``examples`` in the place of a revision runs the examples of
validation-saddles-verified-as-minima, whose least values are known in closed form, with the
module that is checked out, and says which of their two minima the second and the last end
at::

    uv run python -W ignore validation/optimizer_left_results.py examples

``refused`` adds up the results of kind C of line 3 over the outputs of the cases of a bar,
each kept in a file, the table of ``optimizer_before_after.py`` among them, and fails if they
are more than the bar allows::

    uv run python validation/optimizer_left_results.py refused box.log tangled.log table.log

`judged_call` judges one call of ``refine`` on any problem by the same lines, each end on
the quadratic model of the problem there. ``optimizer_before_after.py`` asks it of every call
of the batteries that leaves.

The script exits with an error if the bar is not met by the results of its run. It prints
how many of them are of kind C, which the bar counts over all its cases.
"""

import collections
import dataclasses
import json
import re
import sys
import time
from dataclasses import replace
from itertools import batched
from multiprocessing import Pool
from pathlib import Path
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from optimizer_before_after import EARLIER_VERIFIED
from optimizer_differential import PROCESS_COUNT, STEP_LIMIT, load
from optimizer_kept import SEEDS_IN_A_FILE, Store, fingerprint, folder_of, judge_state, shown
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
RAISED_BEFORE = "raised an error with the module of the revision alone, and has a result now"
RAISED_ONCE = "FAILS: raises an error with the module that is checked out alone"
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
AS_POSED = ", and the two ends compared on the problem as posed"
BY_THE_MARGINS = ", with a rise that counts as none by the rounding of the margins alone"
# Kind C of line 3 of the bar: this many results at the most in the whole bar, and one more fails.
REFUSED_LIMIT = 3
# What is kept of the judge for a start: what it found beside a result that stays, and how
# it judged a result that left.
JUDGED = ("stays", "left")
# The state of the scripts of the judge as this process read them. A judgement is kept with
# it, and read again only by a process that has the same.
JUDGE_STATE = judge_state()
# What a run gives the time of the processor for, in the words of its output.
TIMED = (
    "refining with the module of the revision",
    "refining with the module that is checked out",
    "sorting and judging the results that stay",
    "sorting and judging the others",
)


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
    counted_by_cost: float = 0.0
    """Eight times the noise of the cost alone, with nothing for the margins, or zero if unknown."""
    hidden: float = 0.0
    """The largest fall that counted as none and is more than `counted_by_cost`, or zero."""


class End(NamedTuple):
    """One end of a result that left, with the problem that it is measured on."""

    problem: QuadraticProblem
    point: NDArray[np.float64]
    level: float = 0.0
    """What is added to a cost of the problem for the cost that the two ends are compared by."""


class Result(NamedTuple):
    """A result of ``refine`` as it is kept between two runs: what the bar compares."""

    point: NDArray[np.float64]
    multipliers: NDArray[np.float64]
    multiplier_ranges: NDArray[np.float64]
    converged: bool
    step_count: int
    message: str


Refined = _active_set.Refinement | Result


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


def is_the_same(before: Refined, after: Refined) -> bool:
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
    origin = verdict.measured_from
    by_cost = 0.0 if origin is None else 8.0 * cost_noise(problem, origin)
    if first_fall(verdict) is not None:
        fall = max(verdict.falls)
        return Ground(LOWER, verdict.cost, fall, counted_as_none, origin, found, by_cost)
    kind = NOTHING if has_searched(verdict) else UNDECIDED
    hidden = hidden_by_margins(max(verdict.falls, default=0.0), by_cost, counted_as_none)
    return Ground(kind, verdict.cost, 0.0, counted_as_none, origin, found, by_cost, hidden)


def hidden_by_margins(fall: float, by_cost: float, counts: float) -> float:
    """Return a fall if it counts as none by the rounding of the margins alone, and zero if not.

    ``counts`` is the fall that counts as one: eight times the noise of the judge, which is that
    of the cost and that of each margin times the most that its multiplier can be. That most has
    no bound (`largest_multipliers`), so that a fall which is real can count as none (issue 137,
    part 3). ``by_cost`` is what would count with the noise of the cost alone. A fall between the
    two is one that the rounding of the cost does not explain: it is given, to be listed and
    read. Where ``by_cost`` is zero it is not known, and nothing is given.
    """
    return fall if 0.0 < by_cost < fall <= counts else 0.0


def with_the_points_of(ground: Ground, problem: QuadraticProblem, other: Ground | None) -> Ground:
    """Count beside one end of a result the points that the judge found beside the other.

    ``ground`` is what the judge found beside the one end, on ``problem``, and ``other`` what
    it found beside the other end. A point that it found there within any of its radii, or
    measured from there, is a point beside this end too where it is within 1e-4, in every
    variable, of the point that this end is measured from, and exactly feasible on its problem.

    Where such a point is within 1e-7 of the point that this end is measured from, and lower,
    it is the point that this end is measured from: the two ends of one neighbourhood are then
    measured from one point and not from two (issue 137, part 2). The distance is taken from
    the point measured from, and not from the end or from where the judge brought it onto its
    constraints. A fall that this end had is counted from the new point, and is none if it no
    longer counts.

    Where a point within 1e-4 is lower than the point measured from by more than counts as
    none here, this end has a lower point within 1e-4, by the largest such fall or its own. Two
    ends in one neighbourhood then have the same said of them, whichever of the two searches
    came upon the point. A fall that counts as none by the rounding of the margins alone is
    kept with the ground (`hidden_by_margins`).
    """
    origin = ground.measured_from
    if other is None or origin is None:
        return ground
    at_hand = [*other.found, *([] if other.measured_from is None else [other.measured_from])]
    beside = [
        place
        for place in at_hand
        if float(np.max(np.abs(place - origin))) <= JUDGED_REACH
        and is_exactly_feasible(problem, place)
    ]
    near = [
        place for place in beside if float(np.max(np.abs(place - origin))) <= TOLERANCE_ON_A_STEP
    ]
    lowest = min(near, key=problem.cost, default=origin)
    lowered = ground.cost - problem.cost(lowest)
    if lowered > 0.0:
        # Every fall that this end had was counted from the point that it was measured from,
        # and is that much less from the lower one: the fall that it has, and the one that
        # counted as none by the rounding of the margins alone.
        own = max(ground.fall - lowered, 0.0)
        is_still_lower = ground.kind == LOWER and own > ground.counted_as_none
        kind = NOTHING if ground.kind == LOWER and not is_still_lower else ground.kind
        uncounted = [ground.hidden - lowered, 0.0 if is_still_lower else own]
        ground = ground._replace(
            kind=kind,
            cost=problem.cost(lowest),
            fall=own if is_still_lower else 0.0,
            measured_from=lowest,
            hidden=max(
                hidden_by_margins(fall, ground.counted_by_cost, ground.counted_as_none)
                for fall in uncounted
            ),
        )
    fall = max((ground.cost - problem.cost(place) for place in beside), default=0.0)
    if fall <= max(ground.counted_as_none, ground.fall):
        hidden = hidden_by_margins(fall, ground.counted_by_cost, ground.counted_as_none)
        return ground._replace(hidden=max(hidden, ground.hidden)) if hidden else ground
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


def fall_as_posed(old_end: End, new_end: End, seed: int) -> float:
    """Return how much lower the feasible point beside a new end is than that beside the old result.

    Each end is given with the problem as it is posed, with no constraint moved. The old result
    is measured from the lowest exactly feasible point within 1e-7 of where the judge brings it
    onto the constraints, which is within 1e-6 of it, and the new end from the lowest within
    1e-7 of it. A point that is found beside one end counts beside the other too, where it is
    within 1e-7 of that end and exactly feasible, as in `fall_between`: two searches of one
    neighbourhood end at two points, and the difference of their costs is no fall. It is
    ``nan`` if the judge finds no exactly feasible point beside one of the two.
    """
    old_cost, found = lowest_beside(old_end.problem, old_end.point, seed)
    new_cost, new_found = lowest_beside(new_end.problem, new_end.point, seed, found)
    if counts_beside(old_end.problem, old_end.point, new_found):
        old_cost = min(old_cost, float(old_end.problem.cost(new_found)))
    return float((old_end.level + old_cost) - (new_end.level + new_cost))


def compared(
    posed: tuple[End, End],
    moved_ends: tuple[End, End],
    old: Ground,
    seed: int,
    moved: str,
) -> tuple[float, tuple[End, End], str]:
    """Return the fall between the two ends of a result, the ends that it is of, and how measured.

    ``posed`` has the two ends on the problem as it is posed, ``moved_ends`` on the problem that
    the old result was judged on, ``old`` is what the judge found beside the old result there,
    and ``moved`` says how the constraints were moved for that. The ends that are returned are
    those of the two pairs that the fall was measured on, and what is added to ``moved`` says
    so where they are the posed ones.

    Where they were moved to the old result alone, the two ends are compared on the problem as
    posed if the judge finds an exactly feasible point of it beside each. The moved problem is
    for what lies beside the old result. For the comparison it credits the old result with what
    its violation bought, and asks the new end to meet constraints that are not those of the
    problem: an end that meets the posed ones in a corner of the limits may not be able to
    without leaving the corner, and then counts as higher although no step raised the cost
    (issue 137, with ``shared`` 15554, start 3). On the problem as posed neither end is credited
    with a violation. Otherwise, and where an end has no exactly feasible point as posed, the
    two are compared on the problem that the old result was judged on.
    """
    if moved == MOVED_TO_IT:
        fall = fall_as_posed(*posed, seed)
        if np.isfinite(fall):
            return fall, posed, moved + AS_POSED
    return fall_between(old, *moved_ends, seed), moved_ends, moved


def rise_of(fall: float) -> float:
    """Return how far a new end is above the old one, from the fall between them, or zero."""
    return -fall if fall < 0.0 else 0.0


def read_with(kind: str, moved: str, fall: float, counts: float, ends: tuple[End, End]) -> str:
    """Return the kind of a result that left with how it was measured, as it is listed.

    To a kind that passes is added how the constraints were moved, and whether the new end is
    above the old one by more than the rounding of the cost at the two ends explains, and
    passes because the rounding of the margins counts too (`hidden_by_margins`). Such a result
    is then listed, and its kind is counted apart.
    """
    if kind.startswith(FAILS):
        return kind
    by_cost = what_counts(np.zeros(0), [(end.problem, end.point) for end in ends])
    return kind + moved + (BY_THE_MARGINS if hidden_by_margins(-fall, by_cost, counts) else "")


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


def ends_refused(result: Refined) -> bool:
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
    before: Refined,
    after: Refined,
    objective_scale: float,
    seed: int,
    scaled: Any = None,
) -> tuple[str, str, Ground | None, float, float]:
    """Return the kind of a result that left, what was found, and the ground of its new end.

    With them come the fall between its two ends that counted as none, and how far the new
    end is above the old one. The old result is first judged once. Where the new end is
    lower by as much as counts, that is all: the result passes whatever more searches would
    find. Otherwise the judge is asked as often as `searched` asks it. What it finds beside
    either end counts beside the other as well (`with_the_points_of`). Where the old result
    is judged with its constraints moved to it, its two ends are compared on the problem as
    posed if each has an exactly feasible point there (`compared`).

    ``scaled`` is the problem as the refinement was given it. With it, the new end counts as
    off by rounding up to what the refinement allows there (`refined_allowances`).
    """
    old_point, new_point = np.asarray(before.point), np.asarray(after.point)
    ends = (old_point, new_point)
    proof = proof_of(problem, np.asarray(before.multipliers) * objective_scale, old_point)
    allowed = None if scaled is None else refined_allowances(scaled, new_point, objective_scale)
    posed = (End(problem, old_point), End(problem, new_point))
    for efforts in (EFFORTS[:1], EFFORTS):
        old, judged_on, _, moved = measured_on(problem, ends, proof, seed, efforts, None, allowed)
        moved_ends = (End(judged_on, old_point), End(judged_on, new_point))
        fall, measured, moved = compared(posed, moved_ends, old, seed, moved)
        counts = counted_between(measured[0].problem, proof, old_point, new_point)
        if fall > counts:
            break
    new = new_ground(problem, after, objective_scale, seed) if after.converged else None
    old = with_the_points_of(old, judged_on, new)
    if new is not None:
        new = with_the_points_of(new, moved_to(problem, new_point), old)
    kind = read_with(
        kind_of_leaving(old, fall, counts, new, ends_refused(after)), moved, fall, counts, measured
    )
    beside = "not converged" if new is None else f"converged, with {new.kind}"
    detail = (
        f"the old result has {old.kind}, and the new end is lower by "
        f"{fall:.1e}, where {counts:.0e} counts; it is {beside}, "
        f"{float(np.max(np.abs(new_point - old_point))):.1e} away"
    )
    return kind, detail, new, counts, rise_of(fall)


def new_ground(
    problem: QuadraticProblem, result: Refined, objective_scale: float, seed: int
) -> Ground:
    """Return what the judge finds beside a converged result, with the constraints moved to it."""
    point = np.asarray(result.point)
    proof = proof_of(problem, np.asarray(result.multipliers) * objective_scale, point)
    return ground_of(moved_to(problem, point), point, proof, seed)


def refined(
    module: Any, scaled: Any, start: NDArray[np.float64], objective_scale: float
) -> _active_set.Refinement | str:
    """Refine a start with a module, and return its result or the error that it raised."""
    try:
        result: _active_set.Refinement = module.refine(
            scaled, start.copy(), objective_scale, STEP_LIMIT
        )
    except ValueError as error:
        return str(error)
    return result


def result_as_kept(result: Refined | str) -> dict[str, Any]:
    """Return a result of ``refine``, or the error that it raised, as a record keeps it."""
    if isinstance(result, str):
        return {"raised": result}
    return {
        "point": np.asarray(result.point, dtype=np.float64).tolist(),
        "multipliers": np.asarray(result.multipliers, dtype=np.float64).tolist(),
        "ranges": np.asarray(result.multiplier_ranges, dtype=np.float64).tolist(),
        "converged": bool(result.converged),
        "steps": int(result.step_count),
        "message": result.message,
    }


def result_from_kept(kept: dict[str, Any]) -> Result | str:
    """Return the result that a record keeps, or the error."""
    if "raised" in kept:
        return str(kept["raised"])
    count = len(kept["multipliers"])
    return Result(
        np.array(kept["point"], dtype=np.float64),
        np.array(kept["multipliers"], dtype=np.float64),
        np.array(kept["ranges"], dtype=np.float64).reshape(count, 2),
        kept["converged"],
        kept["steps"],
        kept["message"],
    )


def ground_as_kept(ground: Ground | None) -> dict[str, Any] | None:
    """Return what the judge found beside a point as a record keeps it."""
    if ground is None:
        return None
    origin = ground.measured_from
    return ground._asdict() | {
        "measured_from": None if origin is None else origin.tolist(),
        "found": [place.tolist() for place in ground.found],
    }


def ground_from_kept(kept: dict[str, Any] | None) -> Ground | None:
    """Return what a record keeps of what the judge found beside a point."""
    if kept is None:
        return None
    origin = kept["measured_from"]
    return Ground(
        **kept
        | {
            "measured_from": None if origin is None else np.array(origin, dtype=np.float64),
            "found": tuple(np.array(place, dtype=np.float64) for place in kept["found"]),
        }
    )


def posed_mark(case: Posed, index: int) -> str:
    """Return the fingerprint of a problem and of one of its starts.

    That is every array of the problem, the start with the scale of its cost, the limit on
    the steps, and whether the start is a saddle that is only counted. A record with another
    mark is of another problem, and is not read. The mark does not cover the code that makes
    a problem of ``refine`` from the arrays, nor what the module of a revision imports of the
    library: where those change, the folder of what is kept is to be deleted.
    """
    arrays = [getattr(case.problem, field.name) for field in dataclasses.fields(case.problem)]
    parts = [value if value is None else np.asarray(value) for value in arrays]
    start, objective_scale = case.starts[index]
    marks = [float(objective_scale), STEP_LIMIT, bool(case.is_saddle), bool(case.is_only_counted)]
    return fingerprint(*parts, np.asarray(start), marks)


def judged_once(
    records: tuple[dict[str, Any], dict[str, Any]],
    name: str,
    marks: dict[str, str],
    judging: Any,
) -> dict[str, Any]:
    """Return what an earlier run kept under a name if its marks are these, or make it.

    ``records`` has the record of an earlier run and the record that this run leaves.
    ``judging`` makes what is kept, a dictionary, and is called only where the earlier record
    has nothing under the name with these marks. What is returned is put into the record
    that this run leaves, with the marks: a later run with the same marks reads it and does
    not call the judge.
    """
    earlier, record = records
    kept: dict[str, Any] | None = earlier.get(name)
    is_read = kept is not None and all(kept.get(mark) == value for mark, value in marks.items())
    record[name] = kept if kept is not None and is_read else {**marks, **judging()}
    judged: dict[str, Any] = record[name]
    return judged


def finding_of(
    case: Posed,
    name: str,
    start: tuple[NDArray[np.float64], float],
    before: Refined,
    after: Refined,
    seed: int,
    is_staying_judged: bool,
    records: tuple[dict[str, Any], dict[str, Any]] | None = None,
) -> Finding:
    """Return what became of the result of one start, which is given with the scale of its cost.

    ``records`` has what an earlier run kept of the start and the record that this run
    leaves (``optimizer_kept.py``). What the judge found beside a result that stays is read
    from the first where it has it for this state of the judge. How a result that left was
    judged is read from it where it has that for this state of the judge, for this new
    result, and for what the refinement allows the margins to be off at the new end, which
    the judging takes from the module that is checked out (`refined_allowances`). What is
    read or made is written into the second, and nothing else of the judge is: a judgement
    that this run did not need is not kept.
    """
    point, objective_scale = start
    records = ({}, {}) if records is None else records
    is_at_start = bool(after.converged and np.array_equal(after.point, point))
    if case.is_saddle and is_at_start:
        kind = SADDLE_COUNTED if case.is_only_counted else SADDLE_KEPT
        return Finding(kind, name, after.message)
    if is_the_same(before, after):
        if not (is_staying_judged and after.converged):
            return Finding(UNCHANGED, name, "")
        stays = judged_once(
            records,
            JUDGED[0],
            {"judge": JUDGE_STATE},
            lambda: {
                "ground": ground_as_kept(new_ground(case.problem, after, objective_scale, seed))
            },
        )
        return Finding(UNCHANGED, name, "", stayed_ground=ground_from_kept(stays["ground"]))
    if not before.converged:
        return Finding(CHANGED, name, f"{before.message} -> {after.message}")
    allowed = refined_allowances(case.scaled(), np.asarray(after.point), objective_scale)
    marks = {
        "judge": JUDGE_STATE,
        "after": fingerprint(result_as_kept(after)),
        "allowed": fingerprint(allowed),
    }
    left = judged_once(
        records, JUDGED[1], marks, lambda: left_as_kept(case, start, before, after, seed)
    )
    return Finding(
        left["kind"],
        name,
        left["detail"],
        ground_from_kept(left["ground"]),
        counted_as_none=left["counts"],
        higher=left["higher"],
    )


def left_as_kept(
    case: Posed,
    start: tuple[NDArray[np.float64], float],
    before: Refined,
    after: Refined,
    seed: int,
) -> dict[str, Any]:
    """Judge a result that was converged and is no more the same, as a record keeps it."""
    point, objective_scale = start
    if case.is_saddle and np.array_equal(before.point, point):
        new = new_ground(case.problem, after, objective_scale, seed) if after.converged else None
        kind, detail, counts, higher = SADDLE_LEFT, "", 0.0, 0.0
    else:
        kind, detail, new, counts, higher = judged_leaving(
            case.problem, before, after, objective_scale, seed, case.scaled()
        )
    return {
        "kind": kind,
        "detail": detail,
        "ground": ground_as_kept(new),
        "counts": counts,
        "higher": higher,
    }


def sorted_seed(
    arguments: tuple[str, str, int, bool, list[dict[str, Any]]],
) -> tuple[list[Finding], list[dict[str, Any]], dict[str, float]]:
    """Return what each start of one seed gave, the record to keep of each, and the time taken.

    The time is that of the processor, in seconds, for each of four things: refining with the
    module of the revision, refining with the module that is checked out, sorting the results
    that stay, which is the time of the judge where they are judged, and sorting the others.

    The last argument has the records that are kept of the starts, in their order, or fewer.
    The result of the revision is read from the record of a start that has the mark of its
    problem (`posed_mark`), and the start is refined with the module of the revision where
    there is none. The record that is returned for a start holds that result and the
    judgements that this run read or made (`finding_of`), and no other.
    A start from which that module raised an error, and from which the module
    that is checked out returns a result, had no result to compare with: it is listed with
    what it gives now, and no line of the bar is asked of it.
    """
    revision, family, seed, is_staying_judged, kept = arguments
    case = posed_for_leaving(family, seed)
    found, records = [], []
    seconds = dict.fromkeys(TIMED, 0.0)
    refining_before, refining_after, sorting_stays, sorting_others = TIMED
    for index, start in enumerate(case.starts):
        name = f"{family} {seed}/{index}"
        mark = posed_mark(case, index)
        earlier = kept[index] if index < len(kept) and kept[index].get("posed") == mark else {}
        record = {"posed": mark}
        begun = time.process_time()
        if "before" in earlier:
            record["before"] = earlier["before"]
        else:
            at_the_revision = refined(load(f"git:{revision}"), case.scaled(), *start)
            record["before"] = result_as_kept(at_the_revision)
        before = result_from_kept(record["before"])
        refined_before = time.process_time()
        after = refined(_active_set, case.scaled(), *start)
        refined_after = time.process_time()
        if isinstance(before, str) and isinstance(after, str):
            found.append(Finding(RAISED, name, before))
        elif isinstance(after, str):
            found.append(Finding(RAISED_ONCE, name, after))
        elif isinstance(before, str):
            found.append(Finding(RAISED_BEFORE, name, f"{before} -> {after.message}"))
        else:
            records_of_start = (earlier, record)
            found.append(
                finding_of(
                    case, name, start, before, after, seed, is_staying_judged, records_of_start
                )
            )
        sorting = sorting_stays if found[-1].kind == UNCHANGED else sorting_others
        seconds[refining_before] += refined_before - begun
        seconds[refining_after] += refined_after - refined_before
        seconds[sorting] += time.process_time() - refined_after
        records.append(record)
    return found, records, seconds


def counted(grounds: list[Ground]) -> str:
    """Return how many of some points have a lower point within 1e-4, and the largest fall."""
    lower = [ground.fall for ground in grounds if ground.kind == LOWER]
    unsure = sum(ground.kind in (UNDECIDED, NO_POINT) for ground in grounds)
    largest = f", by {max(lower):.1e} at the most" if lower else ""
    as_none = max((ground.counted_as_none for ground in grounds), default=0.0)
    hidden = [ground.hidden for ground in grounds if ground.hidden > 0.0]
    most_hidden = f", by {max(hidden):.1e} at the most" if hidden else ""
    return (
        f"{len(lower)} of {len(grounds)} have a lower point within 1e-4{largest}; "
        f"{unsure} more have a search that failed or no feasible point; "
        f"the largest fall that would have counted as none is {as_none:.1e}; "
        f"{len(hidden)} have a fall that counted as none by the rounding of the margins "
        f"alone{most_hidden}"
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
    new end (`refined_allowances`), and the kind says so. Where they are moved to the old
    result alone, the two ends are compared on the models as posed if each has an exactly
    feasible point (`compared`). For a quadratic problem what the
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
    posed_new = model if is_quadratic else at_the_end
    posed = (
        End(model, old_point, cost_of(problem, old_point) - model.cost(old_point)),
        End(posed_new, new_point, cost_of(problem, new_point) - posed_new.cost(new_point)),
    )
    fall, measured, moved = compared(posed, (old_end, new_end), old, seed, moved)
    largest = largest_multipliers(judged_on, proof)
    counts = what_counts(largest, [(end.problem, end.point) for end in measured])
    new = new_ground(at_the_end, after, objective_scale, seed) if after.converged else None
    if is_quadratic:
        old = with_the_points_of(old, judged_on, new)
        if new is not None:
            new = with_the_points_of(new, moved_to(at_the_end, new_point), old)
    kind = read_with(
        kind_of_leaving(old, fall, counts, new, ends_refused(after)), moved, fall, counts, measured
    )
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
    """Tell whether a problem has the second derivatives of its model at other points too.

    The model is that of the problem at a point, its centre. The other points are the one
    given, which is the other end of a call, and the point that has every variable a judged
    reach, 1e-4, from the centre, on the side of the middle of its range (`a_reach_inward`).
    The problem is taken for
    quadratic where its second derivatives at each of them are those of the model to 1e-9 of
    their size. Two ends that are a rounding error apart would tell nothing of a problem with
    third derivatives, and the judge looks within 1e-4 of each: the second point is as far as
    it looks (issue 137, part 6).
    """
    inward = a_reach_inward(np.asarray(model.centre, dtype=np.float64))
    scale = float(np.max(np.abs(model.curvature), initial=0.0)) + float(
        np.max(np.abs(model.bends), initial=0.0)
    )
    for place in (point, inward):
        other = model_at(problem, place, objective_scale)
        difference = float(np.max(np.abs(other.curvature - model.curvature), initial=0.0)) + float(
            np.max(np.abs(other.bends - model.bends), initial=0.0)
        )
        if difference > 1.0e-9 * scale:
            return False
    return True


def kept_before(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> collections.Counter[str]:
    """Count what the records of one seed had before a run, of what the run needed.

    ``old`` has the records as they were read and ``new`` as the run leaves them, which hold
    the judgements that the run needed and no other (`sorted_seed`). Counted are the starts,
    those whose result of the revision was read, and the judgements of a result that stays
    and of one that left: how many the run needed, and how many of them were read and not
    made.
    """
    counts: collections.Counter[str] = collections.Counter()
    for index, record in enumerate(new):
        earlier = old[index] if index < len(old) else {}
        is_read = earlier.get("posed") == record["posed"]
        counts["starts"] += 1
        counts["results read"] += is_read and "before" in earlier
        for name in JUDGED:
            # As text, since a cost that is nan is not equal to itself.
            is_as_read = json.dumps(earlier.get(name)) == json.dumps(record.get(name))
            counts[f"{name} judged"] += name in record
            counts[f"{name} read"] += is_read and name in record and is_as_read
    return counts


def refused_in(paths: list[str]) -> None:
    """Add up the results of kind C of line 3 that the outputs of the cases of a bar give.

    Each path is the output of a run of this script for a family, or of the table of
    ``optimizer_before_after.py``, kept in a file. Each gives its number in a line of its
    own, and a file without such a line fails: the bar allows `REFUSED_LIMIT` in all.
    """
    line = re.compile(r"^(\d+) (?:results|calls that left) are of kind C of line 3", re.MULTILINE)
    total = 0
    for name in paths:
        numbers = line.findall(Path(name).read_text())
        if len(numbers) != 1:
            raise SystemExit(f"{name}: {len(numbers)} lines give a number of results of kind C")
        total += int(numbers[0])
    sys.stdout.write(
        f"{total} results are of kind C of line 3 in {len(paths)} outputs, of which the whole "
        f"bar allows {REFUSED_LIMIT}\n"
    )
    if total > REFUSED_LIMIT:
        raise SystemExit(1)


@dataclasses.dataclass
class Tally:
    """What the findings of a run add up to."""

    counts: collections.Counter[str] = dataclasses.field(default_factory=collections.Counter)
    """How many results are of each kind."""
    kept: collections.Counter[str] = dataclasses.field(default_factory=collections.Counter)
    """What was read of an earlier run, as `kept_before` counts it."""
    new_grounds: list[Ground] = dataclasses.field(default_factory=list)
    stayed_grounds: list[Ground] = dataclasses.field(default_factory=list)
    as_none: float = 0.0
    higher: float = 0.0
    seconds: collections.Counter[str] = dataclasses.field(default_factory=collections.Counter)
    """The time of the processor, in seconds, for each of `TIMED`, over the processes of the run."""

    def take(self, finding: Finding) -> None:
        """Count one finding."""
        self.counts[finding.kind] += 1
        self.as_none = max(self.as_none, finding.counted_as_none)
        self.higher = max(self.higher, finding.higher)
        if finding.new_ground is not None:
            self.new_grounds.append(finding.new_ground)
        if finding.stayed_ground is not None:
            self.stayed_grounds.append(finding.stayed_ground)

    def of_kinds(self, is_counted: Any) -> int:
        """Return how many results are of the kinds that a test takes."""
        return sum(number for kind, number in self.counts.items() if is_counted(kind))


def judged_family(revision: str, family: str, first: int, last: int) -> tuple[Tally, Path]:
    """Sort every start of the seeds of a family, list what is listed, and return the counts.

    With them comes the folder that the records of the starts are kept in. They are read and
    written a file at a time, so that a long run holds the records of a hundred seeds.
    """
    tally = Tally()
    store = Store(folder_of(revision, family))
    with Pool(PROCESS_COUNT) as pool:
        for block in batched(range(first, last), SEEDS_IN_A_FILE):
            read = [store.of(seed) for seed in block]
            jobs = [
                (revision, family, seed, seed < first + STAYING_SEEDS, records)
                for seed, records in zip(block, read, strict=True)
            ]
            sorted_seeds = pool.imap(sorted_seed, jobs)
            for seed, old, (found, records, seconds) in zip(block, read, sorted_seeds, strict=True):
                tally.kept.update(kept_before(old, records))
                tally.seconds.update(seconds)
                store.keep(seed, records)
                for finding in found:
                    tally.take(finding)
                    sys.stdout.write(listed(finding))
    store.write()
    return tally, store.folder


def a_reach_inward(point: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the point that has every variable a judged reach, 1e-4, from where it is.

    A variable at 1/2 or above is lowered and one below is raised, so that the point is within
    the limits wherever the given one is. A variable that is nearer to 1/2 than 1e-4 ends on
    the other side of it.
    """
    return np.asarray(point + np.where(point < 0.5, JUDGED_REACH, -JUDGED_REACH))


def main() -> None:
    """Run a family of the command line and say whether the bar is met, or run another mode."""
    if sys.argv[1] == "examples":
        examples()
        return
    if sys.argv[1] == "refused":
        refused_in(sys.argv[2:])
        return
    revision, family, first, last = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    families = (*FAMILIES, *SMALL_MULTIPLIER_FAMILIES, BENT_WAY_FAMILY)
    if family not in families:
        raise SystemExit(f"no family {family!r}: one of {', '.join(families)}")
    load(f"git:{revision}")
    tally, folder = judged_family(revision, family, first, last)
    kept = tally.kept
    sys.stdout.write(f"{family}, seeds {first} to {last - 1}, against {revision}:\n")
    sys.stdout.write(
        f"read from {shown(folder)}: the result of the revision for "
        f"{kept['results read']} of {kept['starts']} starts, {kept['stays read']} of "
        f"{kept['stays judged']} judgements of a result that stays and {kept['left read']} of "
        f"{kept['left judged']} of a result that changed\n"
    )
    spent = ", ".join(f"{tally.seconds[name]:.0f} {name}" for name in TIMED)
    sys.stdout.write(f"seconds of the processor, over the processes of the run: {spent}\n")
    for kind, number in tally.counts.most_common():
        sys.stdout.write(f"{number:7d}  {kind}\n")
    stayed = (UNCHANGED, CHANGED, RAISED, RAISED_BEFORE, RAISED_ONCE, SADDLE_COUNTED)
    left = tally.of_kinds(lambda kind: kind not in stayed)
    failed = tally.of_kinds(lambda kind: kind.startswith(FAILS))
    refused = tally.of_kinds(lambda kind: kind.startswith(REFUSED))
    sys.stdout.write(f"new ends that are converged: {counted(tally.new_grounds)}\n")
    sys.stdout.write(
        f"results that stay converged, on the first {min(STAYING_SEEDS, last - first)} seeds: "
        f"{counted(tally.stayed_grounds)}\n"
    )
    sys.stdout.write(
        f"between the two ends of a result that left, {tally.as_none:.1e} counted as none, and "
        f"the most that a new end is above the old one is {tally.higher:.1e}\n"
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
    places: tuple[tuple[str, tuple[float, ...]], ...] = ()
    """Each minimum that the result may be, by its name and its variables, where two are known."""


SMALL, LACKING, COUPLING = 4.2e-7, 1.0e-2, 1.0e-4
BEND = 0.95 * LACKING / SMALL
WIDE = (-0.5, 0.5)
UNIT = (0.0, 1.0)
# A result is at a minimum that is known by its variables where each is this near.
SAME_PLACE = 1.0e-5


def second_minimum() -> tuple[float, float]:
    """Return the second minimum of the last example: its ``u`` and its ``v``, from 1/2.

    With ``w`` on its lower limit and the bound holding, ``V = BEND U**2 / 2`` and the cost is
    a function of ``t = V - 1/2`` alone::

        SMALL V + t**2 / 2 - LACKING U**2 / 2 + COUPLING U t,    U = sqrt((1 + 2 t) / BEND)

    Its derivative by ``t`` is ``SMALL + t - LACKING / BEND + COUPLING (U + t / (BEND U))``,
    whose zero Newton's method gives from ``t = 0``, where the second derivative is 1 to 1e-6.
    """
    shift = 0.0
    for _ in range(20):
        across = float(np.sqrt((1.0 + 2.0 * shift) / BEND))
        slope = SMALL + shift - LACKING / BEND + COUPLING * (across + shift / (BEND * across))
        curve = 1.0 + COUPLING * (2.0 / (BEND * across) - shift / (BEND**2 * across**3))
        shift -= slope / curve
    return float(np.sqrt((1.0 + 2.0 * shift) / BEND)), 0.5 + shift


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
        SMALL / 2 - (LACKING + COUPLING**2) / (2 * BEND),
        -1.09e-8,
        (((LACKING + COUPLING**2) / BEND,),),
        0.0,
        (
            ("the least", (-(BEND**-0.5), 0.5, COUPLING * BEND**-0.5 - 0.5)),
            (
                "the second minimum, 1.4e-14 higher",
                (second_minimum()[0], second_minimum()[1], -0.5),
            ),
        ),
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
    # The second with every variable from 0 to 1 and 1/2 at the saddle. The least of both is
    # where v meets its limit, with u**2 = 1 / BEND and w = -v - COUPLING u. For u above zero
    # w is stopped by its limit and v ends 6.4e-7 short of its own: that minimum is 1.4e-14
    # higher and its multiplier 3.3e-8 of itself lower, which the tolerances of `examples`
    # take. The two are told apart by their variables, and `examples` says which one a
    # result is.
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
        (
            ("the least", (0.5 - BEND**-0.5, 1.0, COUPLING * BEND**-0.5)),
            (
                "the second minimum, 1.4e-14 higher",
                (0.5 + second_minimum()[0], 0.5 + second_minimum()[1], 0.0),
            ),
        ),
    ),
]


def place_of(example: Example, values: dict[str, Any]) -> str | None:
    """Return the name of the minimum that a result is at, or None if it is at none.

    A result of an example that names no minimum by its variables is at one that is not told
    apart, which has no name.
    """
    if not example.places:
        return ""
    found = np.array([float(values[name]) for name in example.limits])
    for name, place in example.places:
        if np.max(np.abs(found - np.array(place))) <= SAME_PLACE:
            return name
    return None


def examples() -> None:
    """Run the examples of the bar through ``optimize`` and compare each with what is known.

    They are the examples of validation-saddles-verified-as-minima in ``docs/validation.md``.
    The second is the example of issue 129, which converges since the change of
    validation-what-ends-a-run-of-the-refinement. It and the last, which is the second with
    every variable from 0 to 1, have two minima that the tolerances on the cost and on the
    multiplier do not tell apart. A result of either must be at one of the two by its
    variables, and the line says which.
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
        place = place_of(example, result.values)
        is_met = is_met and place is not None
        failed += not is_met
        at = f", at {place}" if place else ""
        sys.stdout.write(
            f"{'met  ' if is_met else 'FAILS'} {example.name}: converged {result.converged}, cost "
            f"{cost:.9e}, multipliers {tuple(float(value) for value in result.multipliers)}{at}\n"
        )
    sys.stdout.write(f"{failed} of {len(EXAMPLES)} examples fail the bar\n")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
