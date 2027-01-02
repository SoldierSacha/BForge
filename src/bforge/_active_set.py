"""Verification and refinement of a constrained optimum with exact second derivatives.

A feasible point is tested against the second-order conditions for a constrained local
minimum [1]_ and, where they fail, moved by an active-set Newton method [2]_: the
limits and constraints that hold with equality at the point form a working set, the
quadratic model of the Lagrangian is minimized on that set by the null-space method
[3]_, and members of the set are released where that lets the model fall. A move is
taken only if, after the constraints are restored, the minimized quantity itself is
lower, so that the point stays feasible and the quantity does not rise, each to
within its rounding error.

References
----------
.. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
   (2006), Theorems 12.5 and 12.6. DOI 10.1007/978-0-387-40065-5
.. [2] Ibid., Algorithm 16.3 (active-set method).
.. [3] Ibid., Section 16.2 (null-space method for an equality-constrained quadratic
   model).
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial
from itertools import combinations
from math import comb
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray
from scipy.linalg import qr, solve_triangular
from scipy.optimize import least_squares, nnls

_EPSILON = float(np.finfo(np.float64).eps)
_LARGEST = float(np.finfo(np.float64).max)
# A point counts as feasible if no scaled constraint is violated by more than this.
FEASIBILITY_TOLERANCE = 1.0e-7
# A move counts only if it changes a scaled variable by more than this, and an
# inequality that a move this long would reach counts as holding with equality.
POINT_TOLERANCE = 1.0e-7
# A scaled variable this close to a limit is put on it.
ACTIVE_TOLERANCE = 1.0e-9
# A point that violates the constraints is brought back to within this of them.
_RESTORED_TOLERANCE = 0.5 * FEASIBILITY_TOLERANCE
# Constraints whose gradients agree to this relative accuracy count as dependent.
_RANK_TOLERANCE = 1.0e-10
# A curvature, a slope, a change of the model or a change of value counts as zero
# below these multiples of the sum of the magnitudes of the terms it is computed
# from, which is a few rounding errors.
_CURVATURE_NOISE = 64.0 * _EPSILON
_SLOPE_NOISE = 16.0 * _EPSILON
_MODEL_NOISE = 16.0 * _EPSILON
_VALUE_NOISE = 8.0 * _EPSILON
_MARGIN_NOISE = 64.0 * _EPSILON
# The rates of a set of conditions count as depending on one another where their
# smallest singular value is below this multiple of the largest, however they are scaled.
_SINGULAR_NOISE = 64.0 * _EPSILON
# No rate of a program is taken as known better than within this fraction of itself. The
# shares of a set give a function to rounding where each of their sums misses its gain
# by no more than this multiple of the magnitudes of its terms and of the gain.
_SHARE_NOISE = 64.0 * _EPSILON
# A rate that rational arithmetic finds is the rounding of the numbers it comes from
# where it is no more than this fraction of its doubt: what one rounding of each of
# them does to it, where the doubt is what `_SHARE_NOISE` of each does.
_ROUNDING_SHARE = _EPSILON / _SHARE_NOISE
# An end of the range of a multiplier is given where it is found within this fraction
# of the distance to it, or within the resolution asked for. Otherwise it is not a number.
_END_ACCURACY = 1.0e-6
# The scales of a matrix are found in this many sweeps.
_SCALING_SWEEPS = 20
# An end of the range of a multiplier is found by trying sets of conditions (see
# `_furthest`). With more sets than this it is not looked for, and neither is it where
# a set that floating point does not solve has more choices of unknowns to solve it
# from, in rational arithmetic, than the second limit (see `_steadiest_part`). The
# shares of a set are corrected this many times by what they leave of the equations.
_CONDITION_SET_LIMIT = 100_000
_PART_LIMIT = 1_000
_SHARE_CORRECTIONS = 2
# A trial step is taken if the minimized quantity falls by this fraction of what the
# model predicts.
_DECREASE_FRACTION = 0.1
# A trial step is halved at most this many times. The constraints are restored in at
# most the second number of Newton steps after a trial step, and in at most the third
# from a point that violates them.
_HALVING_LIMIT = 40
_CORRECTION_LIMIT = 20
_RESTORATION_LIMIT = 60
# The number of steps of Newton's method that take a point within tolerance of the
# stationary point of a quadratic model onto it. They are enough where a move of the
# tolerance turns the gradient of a constraint by a fifth, and a point that they leave
# further than `ACTIVE_TOLERANCE` away is not verified.
_SETTLING_STEPS = 5
# The shortest step to a set of linear conditions is sought in at most this many
# iterations for each condition.
_CONDITION_SWEEPS = 10
# Linear conditions count as contradictory if the search leaves less than this.
_COMPATIBILITY_TOLERANCE = 1.0e-8
# The search for the point of least violation stops when a step, the violation or its
# gradient changes by less than this fraction.
_SEARCH_TOLERANCE = 8.0 * _EPSILON
# A margin that is not a number counts as a violation of this size while the
# constraints are being restored, which keeps the search away from where it is.
_UNDEFINED_MARGIN = 1.0e100
# Every combination of weakly held limits and constraints is tried up to this many.
_RELEASE_LIMIT = 10
# The largest program of balance that is solved in rational arithmetic: its unknowns, which
# are the multipliers of the working set and the moves of the free variables, and its
# conditions. The time of that solve grows quickly with both, and a size is the same on
# every machine where a time is not.
_PROGRAM_UNKNOWN_LIMIT = 16
_PROGRAM_CONDITION_LIMIT = 64
# A move of the search for a lower point beside a point that no move leaves is tried in this
# many parts, each twice the one before and the last the whole move.
_SEARCH_PARTS = 31
# A refinement takes this many steps that such a search gives, and no more: steps that
# each gain next to nothing would otherwise go on to the limit on the number of steps.
_SEARCH_STEP_LIMIT = 30
# A trial of such a search meets an inequality that the move does not keep to from inside,
# by this multiple of what the margin may be off.
_INSIDE_FACTOR = 2.0

MESSAGE_VERIFIED = "the test of the second-order conditions for a local minimum passed"
MESSAGE_NOT_FINITE = "a quantity or one of its derivatives is not finite"
MESSAGE_INFEASIBLE = "the constraints cannot all be met near the final point"
MESSAGE_UNVERIFIED = (
    "the limits and constraints at the final point are too many or too dependent to verify it"
)
MESSAGE_NO_DECREASE = "no step that the derivatives point to lowers the minimized quantity"
MESSAGE_LIMIT = "the iteration limit was reached"


@dataclass(frozen=True)
class ScaledProblem:
    """An optimization problem as functions of variables scaled to run from 0 to 1."""

    objective_and_gradient: Callable[[Array], tuple[Array, Array]]
    """The minimized quantity, in its own units, and its gradient."""
    objective_hessian: Callable[[Array], Array]
    """The second derivatives of the minimized quantity."""
    margins: Callable[[Array], Array]
    """The margin of every constraint over its scale, in the order given."""
    margins_jacobian: Callable[[Array], Array]
    """The derivatives of the margins, one row per constraint."""
    margins_hessian: Callable[[Array], Array]
    """The second derivatives of the margins, one matrix per constraint."""
    is_equality: NDArray[np.bool_]
    """Which constraints are equalities, in the order given."""
    offsets: NDArray[np.float64]
    """The lower limit of every variable over the distance between its limits."""


@dataclass(frozen=True)
class Refinement:
    """The outcome of `refine`."""

    point: NDArray[np.float64]
    """The scaled variables after the last step, dimensionless."""
    multipliers: NDArray[np.float64]
    """The multiplier of each constraint, for the scaled problem: zeros if not converged.

    They are those that the point was verified with, or, where the ranges are those of
    the program of balance, those of the point of that program that is nearest to them
    (see `_multiplier_ranges`).
    """
    multiplier_ranges: NDArray[np.float64]
    """The smallest and the largest multiplier of each constraint, one row for each.

    They are taken over the sets of multipliers that balance the gradient at the point
    (see `_multiplier_ranges`), for the scaled problem: zeros if not converged. Every end
    of a constraint that holds at the point is ``nan`` where the point passed the test
    and is not balanced (see `_asked_for_balance`).
    """
    converged: bool
    """Whether the point is feasible and passed the second-order test."""
    step_count: int
    """Number of steps taken."""
    message: str
    """Why the refinement stopped."""


# A move in scaled variables, with the fraction of it at which a constraint outside the
# working set stops it to first order.
_Way = tuple[NDArray[np.float64], float]


@dataclass(frozen=True)
class _Expansion:
    """The scaled problem and its first and second derivatives at one point."""

    point: NDArray[np.float64]
    """The scaled variables, dimensionless, with those on a limit exactly 0 or 1."""
    magnitude: NDArray[np.float64]
    """The size of each variable in units of the distance between its limits."""
    value: float
    """The minimized quantity over its scale."""
    value_terms: float
    """The sum of the magnitudes of the terms of that value, which sets its rounding error."""
    gradient: NDArray[np.float64]
    """The gradient of the scaled minimized quantity."""
    hessian: NDArray[np.float64]
    """The second derivatives of the scaled minimized quantity."""
    margins: NDArray[np.float64]
    """The scaled margin of every constraint."""
    jacobian: NDArray[np.float64]
    """The derivatives of the margins, one row per constraint."""
    margins_hessian: NDArray[np.float64]
    """The second derivatives of the margins, one matrix per constraint."""
    margin_terms: NDArray[np.float64]
    """The sum of the magnitudes of the terms of each margin, which sets its rounding error."""
    is_equality: NDArray[np.bool_]
    """Which constraints are equalities."""
    is_finite: bool
    """Whether the value, the margins and their derivatives are all finite.

    Where they are not, the two sums of magnitudes of terms are not computed: they
    are `nan`.
    """


@dataclass(frozen=True)
class _Solution:
    """The quadratic model of the Lagrangian, minimized on one working set."""

    moves: list[NDArray[np.float64]]
    """Moves that lower the model, in scaled variables, those without bound first."""
    level_directions: list[NDArray[np.float64]]
    """Directions of unit largest component along which the model does not change."""
    step: NDArray[np.float64]
    """The step to the stationary point of the model, however short."""
    is_stationary: bool
    """Whether that step is negligible and no direction has a slope without curvature."""
    is_ambiguous: bool
    """Whether other multipliers balance the gradient and give another curvature."""
    is_followed: NDArray[np.bool_]
    """Which constraints of the working set have independent gradients, which the moves keep to."""
    multipliers: NDArray[np.float64]
    """The multiplier of each constraint at the stationary point: zero outside the set."""
    pull: NDArray[np.float64]
    """The gradient of the Lagrangian there, which the limits of the fixed variables balance."""
    slope: NDArray[np.float64]
    """The gradient of the Lagrangian at the point itself."""
    hessian: NDArray[np.float64]
    """The second derivatives of the Lagrangian."""
    multiplier_map: NDArray[np.float64]
    """The matrix that gives the multipliers when applied to the gradient."""


@dataclass(frozen=True)
class _Record:
    """What releasing one group of members of the working set showed."""

    has_way_down: bool
    """Whether the model then falls along a move that keeps the released members feasible.

    Such a move is a way down or a rescued move (see `_ways_down`).
    """
    has_move: bool
    """Whether the model then has any move at all."""
    is_ambiguous: bool
    """Whether the multipliers of the remaining members are one choice among several."""
    has_unseen_way: bool = False
    """Whether the model then falls along a move by no more than the quantity is known to.

    Such a move is not the step to the stationary point of the model. It is tried as a
    landing is, and is no way down (see `_ways_down`).
    """


@dataclass(frozen=True)
class _Candidate:
    """A working set that is stationary with no wrong sign."""

    released: int
    """The group of members released to reach it."""
    weakly_held: int
    """The group of its members whose multipliers are not clearly positive."""
    multipliers: NDArray[np.float64]
    """The multiplier of each constraint."""
    is_free: NDArray[np.bool_]
    """Which variables it lets move. The others stay on their limits."""
    is_active: NDArray[np.bool_]
    """Which constraints are in it."""


@dataclass(frozen=True)
class _OpenLagrangian:
    """The derivatives of a Lagrangian and the directions that are open to it.

    Each with the most that it may be off, where the numbers it comes from are right to
    their rounding errors.
    """

    slope: NDArray[np.float64]
    """Its gradient, for the variables that may move."""
    slope_errors: NDArray[np.float64]
    """How far below that each component may be, or above it."""
    second: NDArray[np.float64]
    """Its second derivatives, for those variables."""
    second_errors: NDArray[np.float64]
    """The same for each of them."""
    gradients: NDArray[np.float64]
    """The gradients of the constraints that close a direction, one per row."""
    gradient_errors: NDArray[np.float64]
    """The same for each of their components."""
    tangent: NDArray[np.float64]
    """Orthonormal directions, one per column, that leave those constraints unchanged."""


@dataclass(frozen=True)
class _WorkingSet:
    """The limits and constraints that hold with equality at a point."""

    is_free: NDArray[np.bool_]
    """Which variables are not on a limit."""
    is_active: NDArray[np.bool_]
    """Which constraints are in the set."""
    limit_sign: NDArray[np.float64]
    """For each variable, +1 if it is on its lower limit and -1 otherwise."""
    base: _Solution
    """The model minimized on the whole set."""
    is_guide: bool
    """Whether the multipliers of the whole set tell which members hold the point."""
    member_limits: NDArray[np.intp]
    """The variables whose limits may be released."""
    member_constraints: NDArray[np.intp]
    """The inequalities that may be released."""


@dataclass(frozen=True)
class _Release:
    """What the model shows once a group of members of the working set is released."""

    solution: _Solution
    """The model minimized on the remaining members."""
    is_free: NDArray[np.bool_]
    """Which variables may then move."""
    is_active: NDArray[np.bool_]
    """Which constraints are still in the set."""
    ways: list[_Way]
    """The moves along which the model falls without leaving the feasible set."""
    landings: list[_Way]
    """The steps that are worth trying and are no ways down.

    They are the short steps that put the point on a limit or on a constraint that holds
    it, and the moves along which the model falls by no more than the minimized quantity
    is known to (see `_ways_down`).
    """
    settlings: list[_Way]
    """The steps that put on its limit a variable that stops a way down at once."""
    rescues: list[_Way]
    """The moves that only the sign of a rate zero within doubt stopped (see `_rescue`)."""
    candidates: list[_Candidate]
    """The remaining members, if they balance the gradient with no wrong sign."""
    record: _Record
    """What the release showed."""


@dataclass(frozen=True)
class _Assessment:
    """What the second-order test says about a point."""

    moved_to: NDArray[np.float64] | None
    """A feasible point where the minimized quantity is lower, or None."""
    multipliers: NDArray[np.float64]
    """The multiplier of each constraint for the scaled problem, if the point is verified."""
    message: str
    """Why the point is not left: `MESSAGE_VERIFIED` if it passed the test for a minimum.

    With a point to move to, `MESSAGE_LIMIT`, which is what the refinement reports if
    no step is left to take.
    """
    is_level: bool = False
    """Whether the move leaves the model unchanged."""
    working: _WorkingSet | None = None
    """The working set of the point, if the point is verified."""
    is_searched: bool = False
    """Whether the point to move to was found by the search of `_point_below`."""
    is_balanced: bool = True
    """Whether a verified point is balanced, as far as that is asked (see `_missing_move`)."""


@dataclass(frozen=True)
class _Leeway:
    """What a move may do to the constraints, and whether it may get nowhere."""

    lowest: NDArray[np.float64]
    """The lowest margin each constraint may be left with, dimensionless."""
    highest: NDArray[np.float64]
    """The highest margin each constraint may be left with, dimensionless, or infinity."""
    is_idle_allowed: bool
    """Whether a step that gets nowhere may be taken whatever it does.

    Such a step is shorter than `POINT_TOLERANCE`, or lowers the minimized quantity
    by no more than its rounding error.
    """


@dataclass(frozen=True)
class _Descent:
    """The moves from a point along which a Lagrangian falls, and what holds the point."""

    origin: NDArray[np.float64]
    """The point that the moves start from, in scaled variables, within the limits."""
    moves: list[NDArray[np.float64]]
    """The moves, in scaled variables, each cut where it meets a limit."""
    is_free: NDArray[np.bool_]
    """Which variables no limit clearly holds: they move while the constraints are restored."""
    is_kept: NDArray[np.bool_]
    """Which constraints a move keeps to: the equalities, and the inequalities that clearly hold."""
    multipliers: NDArray[np.float64]
    """The multiplier of each constraint at the origin, with zero where it has the wrong sign."""
    pulls: NDArray[np.float64]
    """For each variable, the pull of the Lagrangian on the limit that holds it there, or zero."""
    solution: _Solution
    """The model minimized, at the origin, on the working set that the Lagrangian is of."""
    short_step: NDArray[np.float64]
    """The step to where the model is least along the directions that curve upward.

    Zeros unless it moves no scaled variable by more than `POINT_TOLERANCE`: it is then no
    move, and its end is a point that a lower one has to beat.
    """
    upward: NDArray[np.float64]
    """The directions along which the Lagrangian curves upward, one per column."""
    curvatures: NDArray[np.float64]
    """The curvature of the Lagrangian along each of them."""


class _Principal(NamedTuple):
    """The moves along the principal directions of a Lagrangian, and what a search needs of them."""

    moves: list[NDArray[np.float64]]
    """The moves, in scaled variables, each cut where it meets a limit."""
    short_step: NDArray[np.float64]
    """The step along the directions that curve upward where it is too short to be a move."""
    upward: NDArray[np.float64]
    """The directions that curve upward, in scaled variables, one per column."""
    curvatures: NDArray[np.float64]
    """The curvature along each of them."""


class _SearchStart(NamedTuple):
    """What a search along the moves of a `_Descent` starts from."""

    to_beat: float
    """The value that a point has to be below (see `_lowest_point`), over the scale."""
    level: float | None
    """The Lagrangian at the start of the moves, or None if the start is not restored."""
    settled: float
    """How far restoring the constraints moves the start, at the most in one variable."""


class _Trial(NamedTuple):
    """A point tried along a move of a `_Descent`, with the constraints restored."""

    point: NDArray[np.float64]
    """The scaled variables there, dimensionless."""
    priced: float
    """The minimized quantity over its scale, plus what the rounding of the constraints can buy."""
    lagrangian: float
    """That quantity less the multipliers times the margins and the pulls times the distances."""
    noise: float
    """The change of that quantity that counts as none."""
    drift: float
    """What the rounding of the scaled variables changes the Lagrangian by, at the most."""
    taken_back: float
    """How far restoring the constraints moved the point, at the most in one scaled variable."""


class _Taken(NamedTuple):
    """The part of a move that was taken (see `_try_move`)."""

    point: NDArray[np.float64]
    """The point that it reaches, in scaled variables."""
    is_whole: bool
    """Whether it is the whole move, or as much of it as the linearized constraints allow."""
    value: float
    """The minimized quantity at that point, over its scale."""


_MoveTrial = Callable[
    [NDArray[np.float64], float, _Solution, NDArray[np.bool_], NDArray[np.bool_], bool],
    _Taken | None,
]
_LowerSearch = Callable[[_Descent], NDArray[np.float64] | None]


def refine(
    problem: ScaledProblem,
    point: NDArray[np.float64],
    objective_scale: float,
    step_limit: int,
) -> Refinement:
    """Move a point to a constrained local minimum and verify it with second derivatives.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables to start from, dimensionless, each between 0 and 1.
    objective_scale : float
        The scale of the minimized quantity, in its units.
    step_limit : int
        Largest number of steps. With none, the point is only tested. Of the steps that the
        search for a lower point beside one that no move leaves gives, no more than
        `_SEARCH_STEP_LIMIT` are taken, whatever this limit is.

    Returns
    -------
    Refinement
        The final point, whether it is feasible and passed the test of the second-order
        conditions for a local minimum, and the multipliers of the constraints there.

    Notes
    -----
    A point that violates a constraint by more than `FEASIBILITY_TOLERANCE` is first
    brought back to the constraints (see `_restoration`). Where that search reaches no
    feasible point the refinement ends with `MESSAGE_INFEASIBLE`: the search is local,
    and the message is no proof that there is no feasible point.

    At a feasible point the limits the variables are on, the equalities and the
    inequalities that a move of `POINT_TOLERANCE` would reach form the working set.
    The quadratic model of the Lagrangian is minimized on that set by the null-space
    method [3]_: a Newton step along the directions of positive curvature that leave
    the set unchanged, and a move to the limits along such a direction of negative
    curvature, or of no curvature and a slope. The limits and inequalities of the
    set whose multipliers are not clearly positive are then released, in every
    combination, and the model is minimized again: only a move that takes each
    released member into its feasible side counts [2]_. A released member whose
    gradient depends on those the model follows, as far as can be told within
    `POINT_TOLERANCE`, changes along every move at a rate that is zero within that
    doubt, and the sign of the rate says nothing. A move that only such a member
    stops is rescued if, followed to second order on the members the model follows,
    it keeps that member feasible for further than `POINT_TOLERANCE` (see `_rescue`).
    A rescued move counts as a way down, but is tried only once no other move is
    taken, so that it leads the point nowhere the others would not. Of the moves
    that take each released member into its feasible side, one that is not the step
    to the stationary point of the model, and along which the model falls over its
    whole length within the limits by no more than the minimized quantity is known
    to, 64 rounding errors of its value and of its terms, is tried and is no way
    down: a trial need not show a fall that small, and a refusal of the move says
    nothing against the point (see `_ways_down`).

    Constraints whose gradients depend on one another, as far as can be told within
    `POINT_TOLERANCE`, are not all followed (see `_factor_gradients`). And a working
    set describes the point only if its members are all met within that tolerance
    of it: where two constraints nearly touch, each is close to the point but the
    place where both hold is not, and the step there is a move to try, not a reason
    to take the point for a corner of the feasible set (see `_closing_step`).

    A move is taken only if the minimized quantity itself is lower at its end, once
    the constraints are restored there by Newton steps, and no constraint is violated
    by more than it has been at a feasible point before (see `_try_move` and
    `_kept_ranges`). The point therefore stays feasible and the minimized quantity
    does not rise, each to within its rounding error.

    The exceptions concern the limits. A variable within `ACTIVE_TOLERANCE` of a
    limit is put on it, at the start and after every step, which changes the
    quantity and the margins by up to that tolerance times their derivatives. And a
    variable within `POINT_TOLERANCE` of a limit counts as on it: putting it there
    may raise the quantity by an amount of second order in that tolerance.

    Only part of a move may be feasible, and that part may be shorter than
    `POINT_TOLERANCE`. And a step may be taken although it lowers the minimized
    quantity by no more than its rounding error. Steps of either kind are taken only
    a few times in a row, one for each variable, unless they put a variable on a
    limit and take none off its limit: beyond that the point is not getting
    anywhere. It is so beside constraints that touch, where each part is a fixed
    share of what is left of the way, and between two corners of the feasible set
    that are within tolerance of each other, or equally low to within rounding,
    which the point would otherwise go back and forth between. A step counts among
    them unless it is longer than `POINT_TOLERANCE` and ends lower, by more than the
    rounding error, than every feasible point before it. A move that can be taken
    whole goes before a part of another, unless the part moves a variable by more
    than `POINT_TOLERANCE` and ends lower than the whole move does (see `_assess`).

    If none of those moves is taken, two kinds of step that leave the minimized
    quantity where it is are tried: one that puts on its limit a variable that is
    within `POINT_TOLERANCE` of it and stops a way down (see `_settling_step`), and
    one along a direction of neither slope nor curvature, to where a limit or an
    inequality stops holding the point (see `_level_moves`).

    If no step is taken at all, the point passes the test of the second-order
    conditions [1]_, to within `POINT_TOLERANCE`, if some group of its limits and
    constraints balances the gradient with no wrong sign, and the model has no way
    down on that group, nor with its weakly held members released (see
    `_verifying_candidate`). The moves of the model can miss a way down: behind a
    coupling far smaller than the other second derivatives, and where a move within
    that tolerance could cancel a curvature or a slope. A point that passes is
    therefore asked for the proof of the next paragraph, by that group. Where the
    proof does not hold, a lower feasible point is looked for along the directions
    in which the Lagrangian of the proof falls beyond its errors (see `_point_below`,
    `_falling_moves` and `_lowest_point`), and the lowest that is found is the next
    step. The proof refuses many minima too, so that a point which passes is
    converged where no lower point is found. Once `_SEARCH_STEP_LIMIT` steps of that
    search have been taken, the refinement ends as at its limit on the number of
    steps where the search gives one more: a search can gain next to nothing at
    every step.

    A point that does not pass is converged if such a group is met with equality
    within that tolerance, at a point where the Lagrangian is stationary and none of its
    multipliers is negative, and if the Lagrangian cannot fall along any direction that
    is open once its weakly held members are released, whatever way down the model
    without them has (see `_multipliers_once_held`). Its multipliers are those of the
    stationary point of the model, which is closer than that tolerance. Where the
    point is not converged so either, the search for a lower point is made for every
    group that balances the gradient with no wrong sign, and the first lower point
    found is the next step: a move of the model that was refused can be all that
    keeps a point from passing, and a point is left only with a lower one in hand
    (see `_conclusion`).

    A point that is converged by either paragraph is then asked whether it is
    balanced: whether some point within `POINT_TOLERANCE` of it has multipliers of the
    right signs that balance the gradient there, to first order and in rational
    arithmetic (see `_missing_move`). A slope that the moves of the model did not show
    leaves a point that is not. Where a move would balance it, the direction of the
    shortest such move is tried as far as the limits of the variables allow, and then
    that move itself, and the refinement goes on from the first of the two along which
    the minimized quantity is lower (see `_asked_for_balance`). Where it is lower along
    neither, the point is converged as
    it would be without the question, and every end of the ranges of the multipliers of
    its working set is ``nan``: no multipliers are known to be those of a minimum within
    the tolerance, and those given are no derivatives of it. The question is asked only
    of a small problem (see `_is_asked`).

    A curvature, a slope or a change of value is taken as zero when it is smaller
    than the rounding error of the terms it is computed from.

    References
    ----------
    .. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006), Theorems 12.5 and 12.6. DOI 10.1007/978-0-387-40065-5
    .. [2] Ibid., Algorithm 16.3.
    .. [3] Ibid., Section 16.2.
    """
    point = _on_limits(point)
    step_count = 0
    level_count = 0
    idle_count = 0
    lowest_value = np.inf
    search_count = 0
    is_short = False
    kept = None
    while True:
        expansion = _expand(problem, point, objective_scale)
        if not expansion.is_finite:
            return _unconverged(expansion, step_count, MESSAGE_NOT_FINITE)
        if _largest_violation(expansion) > FEASIBILITY_TOLERANCE:
            assessment = _restoration(problem, expansion)
        else:
            kept = _kept_ranges(expansion, kept)
            # The step that led here got somewhere if it was long enough and the
            # quantity is lower, by more than its rounding error, than it has been.
            # The first feasible point has none before it.
            value_noise = _VALUE_NOISE * (abs(expansion.value) + abs(lowest_value))
            is_new_low = np.isinf(lowest_value) or expansion.value < lowest_value - value_noise
            idle_count = 0 if is_new_low and not is_short else idle_count + 1
            lowest_value = min(lowest_value, expansion.value)
            # A move along which nothing changes, and a step that gets nowhere, are
            # only worth a few tries in a row. The first is worth none if no step is
            # left to follow it with.
            is_exploring = step_count < step_limit and level_count < point.size
            leeway = _Leeway(*kept, idle_count < point.size)
            assessment = _assess(
                expansion,
                partial(_try_move, problem, expansion, objective_scale, leeway),
                partial(_lowest_point, problem, expansion, objective_scale, leeway, lowest_value),
                is_exploring,
            )
        if assessment.moved_to is None:
            is_verified = assessment.message == MESSAGE_VERIFIED
            reported = _reported(expansion, assessment)
            return Refinement(
                point=point,
                multipliers=reported.multipliers,
                multiplier_ranges=reported.ends,
                converged=is_verified,
                step_count=step_count,
                message=assessment.message,
            )
        is_one_search_too_many = assessment.is_searched and search_count >= _SEARCH_STEP_LIMIT
        if step_count >= step_limit or is_one_search_too_many:
            return _unconverged(expansion, step_count, MESSAGE_LIMIT)
        is_short = bool(np.max(np.abs(assessment.moved_to - point)) <= POINT_TOLERANCE)
        point = assessment.moved_to
        step_count += 1
        search_count += int(assessment.is_searched)
        level_count = level_count + 1 if assessment.is_level else 0


def _unconverged(expansion: _Expansion, step_count: int, message: str) -> Refinement:
    """Report a point that was not verified as a minimum.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    step_count : int
        Number of steps taken.
    message : str
        Why the refinement stopped.

    Returns
    -------
    Refinement
        The point as not converged, with a zero for every multiplier and for both
        ends of its range.
    """
    return Refinement(
        point=expansion.point,
        multipliers=np.zeros(expansion.margins.size),
        multiplier_ranges=np.zeros((expansion.margins.size, 2)),
        converged=False,
        step_count=step_count,
        message=message,
    )


def _kept_ranges(
    expansion: _Expansion, kept: tuple[NDArray[np.float64], NDArray[np.float64]] | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Narrow the ranges the margins are kept in to the margins at a new point.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    kept : tuple[NDArray[np.float64], NDArray[np.float64]] or None
        The lowest and the highest margin each constraint has been allowed so far,
        dimensionless, or None at the first feasible point.

    Returns
    -------
    lowest : NDArray[np.float64]
        For each constraint, zero or its margin at the point if that is negative,
        but no lower than before.
    highest : NDArray[np.float64]
        For each equality, zero or its margin at the point if that is positive, but
        no higher than before. Infinity for an inequality.

    Notes
    -----
    A move may leave a margin outside its range by the rounding error of the margin.
    Since the range does not follow it there, those errors do not add up from one
    move to the next, and a violation that a move reduces is not taken up again.
    """
    lowest = np.minimum(expansion.margins, 0.0)
    highest = np.where(expansion.is_equality, np.maximum(expansion.margins, 0.0), np.inf)
    if kept is None:
        return lowest, highest
    return np.maximum(kept[0], lowest), np.minimum(kept[1], highest)


def _on_limits(point: NDArray[np.float64]) -> NDArray[np.float64]:
    """Put every variable that is within rounding of a limit exactly on it.

    Parameters
    ----------
    point : NDArray[np.float64]
        The scaled variables, dimensionless.

    Returns
    -------
    NDArray[np.float64]
        The same variables, with 0 or 1 for each one within `ACTIVE_TOLERANCE` of it
        or beyond it.
    """
    lowered = np.where(point <= ACTIVE_TOLERANCE, 0.0, point)
    return np.asarray(np.where(lowered >= 1.0 - ACTIVE_TOLERANCE, 1.0, lowered), dtype=np.float64)


def _expand(
    problem: ScaledProblem, point: NDArray[np.float64], objective_scale: float
) -> _Expansion:
    """Evaluate a problem and its first and second derivatives at a point.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables, dimensionless.
    objective_scale : float
        The scale of the minimized quantity, in its units.

    Returns
    -------
    _Expansion
        The minimized quantity over its scale, the margins of the constraints, and
        their first and second derivatives with respect to the scaled variables.
    """
    jax_point = jnp.asarray(point)
    raw_value, raw_gradient = problem.objective_and_gradient(jax_point)
    value = float(raw_value) / objective_scale
    gradient = np.asarray(raw_gradient, dtype=np.float64) / objective_scale
    hessian = np.asarray(problem.objective_hessian(jax_point), dtype=np.float64) / objective_scale
    margins = np.asarray(problem.margins(jax_point), dtype=np.float64)
    jacobian = np.asarray(problem.margins_jacobian(jax_point), dtype=np.float64).reshape(
        margins.size, point.size
    )
    margins_hessian = np.asarray(problem.margins_hessian(jax_point), dtype=np.float64).reshape(
        margins.size, point.size, point.size
    )
    is_finite = np.isfinite(value) and all(
        bool(np.all(np.isfinite(values)))
        for values in (gradient, hessian, margins, jacobian, margins_hessian)
    )
    magnitude = np.abs(problem.offsets + point)
    # Where a quantity is not finite the point is given up, and the sizes of the terms
    # are not needed: multiplying values that are not finite would only make NumPy
    # warn on some platforms.
    value_terms = np.nan
    margin_terms = np.full(margins.size, np.nan)
    if is_finite:
        value_terms = float(
            np.abs(gradient) @ magnitude + 0.5 * magnitude @ np.abs(hessian) @ magnitude
        )
        margin_terms = (
            np.abs(margins)
            + np.abs(jacobian) @ magnitude
            + 0.5 * np.einsum("j,ijk,k->i", magnitude, np.abs(margins_hessian), magnitude)
        )
    return _Expansion(
        point=point,
        magnitude=magnitude,
        value=value,
        value_terms=value_terms,
        gradient=gradient,
        hessian=hessian,
        margins=margins,
        jacobian=jacobian,
        margins_hessian=margins_hessian,
        margin_terms=margin_terms,
        is_equality=problem.is_equality,
        is_finite=is_finite,
    )


def _largest_violation(expansion: _Expansion) -> float:
    """Compute the largest violation of a constraint at a point.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.

    Returns
    -------
    float
        The size of the largest margin of an equality or negative margin of an
        inequality, dimensionless, or zero if there is no constraint.
    """
    violations = np.where(
        expansion.is_equality, np.abs(expansion.margins), np.maximum(-expansion.margins, 0.0)
    )
    return float(np.max(violations, initial=0.0))


def _restoration(problem: ScaledProblem, expansion: _Expansion) -> _Assessment:
    """Bring a point that violates the constraints back to them.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    expansion : _Expansion
        The problem at the point.

    Returns
    -------
    _Assessment
        The point that `feasible_point` reaches from the point. If it reaches none,
        no point and `MESSAGE_INFEASIBLE`.
    """
    restored = feasible_point(problem, expansion.point)
    return _Assessment(restored, np.zeros(expansion.margins.size), MESSAGE_INFEASIBLE)


def feasible_point(
    problem: ScaledProblem, point: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Look for a point that meets the constraints, from a point within the limits.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables to start from, dimensionless, each between 0 and 1.

    Returns
    -------
    NDArray[np.float64] or None
        A point where every equality holds and no inequality is violated, each to
        within `_RESTORED_TOLERANCE`, reached by moving any variable within its
        limits. None if the search from that point reaches none: the search is
        local, and another start may reach one.

    Notes
    -----
    The sum of the squared violations is first minimized within the limits by the
    trust-region reflective method for bounded least squares [1]_, as implemented in
    SciPy, which does not need the constraints to be nearly linear. The point it
    finds is then brought onto the constraints by Newton steps.

    From some starts SciPy's search raises ``ValueError`` and gives no point: its
    version 1.18.1 does so, saying that ``x`` is not within the trust region, from a
    start on a limit that is 1.1e-7 beyond a constraint. The Newton steps then start
    from the point that was given
    (:ref:`the validation record <validation-further-starts-and-undefined-constraints>`).

    References
    ----------
    .. [1] M. A. Branch, T. F. Coleman and Y. Li, "A subspace, interior, and conjugate
       gradient method for large-scale bound-constrained minimization problems",
       SIAM Journal on Scientific Computing 21, 1 (1999). DOI 10.1137/S1064827595289108
    """
    count = problem.is_equality.size
    lowest = np.zeros(count)
    highest = np.where(problem.is_equality, 0.0, np.inf)

    def _violations(point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return how far the margin of each constraint is outside its range."""
        margins = np.asarray(problem.margins(jnp.asarray(point)), dtype=np.float64)
        violations = margins - np.clip(margins, lowest, highest)
        return np.asarray(
            np.nan_to_num(
                violations,
                nan=_UNDEFINED_MARGIN,
                posinf=_UNDEFINED_MARGIN,
                neginf=-_UNDEFINED_MARGIN,
            ),
            dtype=np.float64,
        )

    def _violation_rates(point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the derivatives of those violations, one row per constraint."""
        jax_point = jnp.asarray(point)
        margins = np.asarray(problem.margins(jax_point), dtype=np.float64)
        jacobian = np.asarray(problem.margins_jacobian(jax_point), dtype=np.float64).reshape(
            count, point.size
        )
        is_violated = (margins < lowest) | (margins > highest)
        return np.asarray(
            np.nan_to_num(
                np.where(is_violated[:, None], jacobian, 0.0), nan=0.0, posinf=0.0, neginf=0.0
            ),
            dtype=np.float64,
        )

    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            nearest = least_squares(
                _violations,
                point,
                jac=_violation_rates,
                bounds=(0.0, 1.0),
                xtol=_SEARCH_TOLERANCE,
                ftol=_SEARCH_TOLERANCE,
                gtol=_SEARCH_TOLERANCE,
            ).x
    except ValueError:
        nearest = point
    return _restore(
        problem,
        np.asarray(nearest, dtype=np.float64),
        np.ones(point.size, dtype=bool),
        lowest,
        highest,
        np.full(count, _RESTORED_TOLERANCE),
        _RESTORATION_LIMIT,
    )


def _restore(
    problem: ScaledProblem,
    point: NDArray[np.float64],
    is_movable: NDArray[np.bool_],
    lowest: NDArray[np.float64],
    highest: NDArray[np.float64],
    allowances: NDArray[np.float64],
    iteration_limit: int,
) -> NDArray[np.float64] | None:
    """Move a point by the shortest Newton steps to where the margins are in given ranges.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables to start from, dimensionless.
    is_movable : NDArray[np.bool_]
        Which variables may move.
    lowest : NDArray[np.float64]
        The lowest scaled margin each constraint may end with, dimensionless.
    highest : NDArray[np.float64]
        The highest scaled margin each constraint may end with, dimensionless, or
        infinity.
    allowances : NDArray[np.float64]
        How far outside that range the margin of each constraint may end.

    iteration_limit : int
        Largest number of Newton steps.

    Returns
    -------
    NDArray[np.float64] or None
        A point within the limits where the margin of every constraint is in its
        range, to within its allowance, with the variables near a limit put on it.
        Each Newton step is the shortest that puts every linearized margin in its
        range, or failing that every one that is outside it. None if such steps do
        not reach such a point, or meet a margin or a derivative that is not finite.

    Notes
    -----
    The steps stop as soon as the largest distance of a margin from its range is
    more than half of what it was two steps before. Close to a root of multiplicity
    ``m``, a Newton step multiplies the distance to it by ``(m - 1) / m``, and so the
    margin by ``((m - 1) / m)**m``, which is less than ``1 / e``: steps slower than
    that are not converging, or are still far from the root. Any factor between
    ``1 / e**2``, the most that two such steps leave of the margin, and 1 would stop
    the steps that lead nowhere. One half also gives up a start that is slow, as
    Newton's method for ``arctan(x) = 0`` is from ``x = 1.3``, where six steps would
    reach the root: the caller then tries a shorter move.
    """
    current = _on_limits(point)
    movable = np.flatnonzero(is_movable)
    earlier, latest = np.inf, np.inf
    for _ in range(iteration_limit):
        jax_point = jnp.asarray(current)
        margins = np.asarray(problem.margins(jax_point), dtype=np.float64)
        excesses = margins - np.clip(margins, lowest, highest)
        if bool(np.all(np.abs(excesses) <= allowances)):
            return current
        worst = float(np.max(np.abs(excesses)))
        if worst > 0.5 * earlier:
            return None
        earlier, latest = latest, worst
        jacobian = np.asarray(problem.margins_jacobian(jax_point), dtype=np.float64).reshape(
            margins.size, current.size
        )
        if not bool(np.all(np.isfinite(excesses)) and np.all(np.isfinite(jacobian))):
            return None
        step = None
        for is_considered in (np.ones(margins.size, dtype=bool), excesses != 0.0):
            if step is None:
                rows, least = _range_conditions(
                    jacobian[:, movable],
                    lowest - margins,
                    highest - margins,
                    current[movable],
                    is_considered,
                )
                step = _closest_step(rows, least, _CONDITION_SWEEPS * least.size)
        if step is None:
            return None
        moved = current.copy()
        moved[movable] += step
        current = _on_limits(np.clip(moved, 0.0, 1.0))
    return None


def _range_conditions(
    jacobian: NDArray[np.float64],
    least_rise: NDArray[np.float64],
    most_rise: NDArray[np.float64],
    point: NDArray[np.float64],
    is_considered: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Write the ranges of linearized margins and the limits as conditions on a step.

    Parameters
    ----------
    jacobian : NDArray[np.float64]
        The derivatives of the margins with respect to the variables that may move,
        one row per constraint.
    least_rise : NDArray[np.float64]
        The least amount by which each margin is to rise, dimensionless.
    most_rise : NDArray[np.float64]
        The most by which each margin may rise, dimensionless, or infinity.
    point : NDArray[np.float64]
        The scaled variables that may move, dimensionless.
    is_considered : NDArray[np.bool_]
        Which constraints to write conditions for.

    Returns
    -------
    rows : NDArray[np.float64]
        One row per condition: the rate at which each variable changes a quantity.
    least : NDArray[np.float64]
        The least change wanted of each of those quantities: for each constraint
        considered its least rise, for each of them whose rise is bounded the
        negative of its most rise, and for each variable the distances to its two
        limits.
    """
    has_floor = np.flatnonzero(is_considered)
    has_ceiling = np.flatnonzero(is_considered & np.isfinite(most_rise))
    identity = np.eye(point.size)
    rows = np.vstack([jacobian[has_floor], -jacobian[has_ceiling], identity, -identity])
    least = np.concatenate([least_rise[has_floor], -most_rise[has_ceiling], -point, point - 1.0])
    return rows, least


def _closest_step(
    rows: NDArray[np.float64], least: NDArray[np.float64], iteration_limit: int
) -> NDArray[np.float64] | None:
    """Find the shortest step that meets a set of linear conditions.

    Parameters
    ----------
    rows : NDArray[np.float64]
        One row per condition: the rate at which each variable changes a quantity.
    least : NDArray[np.float64]
        The least change wanted of each of those quantities.
    iteration_limit : int
        Largest number of iterations of the search.

    Returns
    -------
    NDArray[np.float64] or None
        The step of least length for which every quantity changes by at least the
        amount wanted. None if the conditions contradict one another, or if the
        search does not end within the limit.

    Notes
    -----
    This is least distance programming, solved as a non-negative least-squares
    problem [1]_: with the weights ``w >= 0`` that bring ``rows.T @ w`` closest to
    zero and ``least @ w`` closest to one, and the residual ``r`` of those two
    conditions, the step is ``-r[:-1] / r[-1]``. A vanishing residual means that the
    conditions contradict one another.

    References
    ----------
    .. [1] C. L. Lawson and R. J. Hanson, "Solving Least Squares Problems", SIAM
       (1995), chapter 23, section 4 (Problem LDP). DOI 10.1137/1.9781611971217
    """
    system = np.vstack([rows.T, least[None, :]])
    wanted = np.zeros(system.shape[0])
    wanted[-1] = 1.0
    try:
        weights, distance = nnls(system, wanted, maxiter=iteration_limit)
    except RuntimeError:
        return None
    if distance <= _COMPATIBILITY_TOLERANCE:
        return None
    residual = system @ weights - wanted
    return np.asarray(-residual[:-1] / residual[-1], dtype=np.float64)


def _try_move(
    problem: ScaledProblem,
    expansion: _Expansion,
    objective_scale: float,
    leeway: _Leeway,
    move: NDArray[np.float64],
    reach: float,
    solution: _Solution,
    is_free: NDArray[np.bool_],
    is_held: NDArray[np.bool_],
    is_whole_only: bool,
) -> _Taken | None:
    """Take as much of a move as lowers the minimized quantity with the constraints kept.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    expansion : _Expansion
        The problem at the point the move starts from.
    objective_scale : float
        The scale of the minimized quantity, in its units.
    leeway : _Leeway
        The range the margin of each constraint is kept in (see `_kept_ranges`), and
        whether a step that gets nowhere may be taken.
    move : NDArray[np.float64]
        The move, in scaled variables, which stays within the limits.
    reach : float
        The fraction of the move at which a constraint outside the working set stops
        it to first order, or 1.
    solution : _Solution
        The model the move comes from.
    is_free : NDArray[np.bool_]
        Which variables the working set of that model lets move.
    is_held : NDArray[np.bool_]
        Which constraints are in that working set.
    is_whole_only : bool
        Whether to try only the whole move and the part of it that the linearized
        constraints allow, and no shorter part.

    Returns
    -------
    _Taken or None
        The point reached by the whole move, or by the part of it that the
        linearized constraints allow, half of that, a quarter of it and so on, with
        whether it is one of the first two, and the minimized quantity there over its
        scale: a move counts as taken whole when it goes as far as the constraints let
        it. None if no part of the move is taken.
        Once the constraints are restored, a part is taken in three cases:

        - the minimized quantity is lower there by at least `_DECREASE_FRACTION` of
          what the model predicts, and either that prediction or the fall itself is
          larger than the rounding error of the quantity;
        - the model predicts a fall smaller than that rounding error, which cannot
          be seen, the part moves a variable by more than `POINT_TOLERANCE`, the
          quantity does not rise there, and it did not rise for a longer part that
          kept to the move;
        - the part is shorter than `POINT_TOLERANCE`, puts a variable on a limit,
          and the quantity rises by less than the second derivatives of the model
          change its slope over a step of that tolerance, times the length of the
          part: a variable that close to a limit counts as on it.

        In each case a step that gets nowhere, being shorter than `POINT_TOLERANCE`
        or lowering the quantity by no more than its rounding error, is taken only
        if it puts a variable on a limit and takes none off its limit, or if the
        leeway allows it.

    Notes
    -----
    The constraints are restored by moving the variables the working set lets move.
    A member of the working set whose gradient is independent of the others is
    brought to where its linearization puts it at the end of the move, or closer to
    zero: this follows a curved constraint that the move, which is straight, leaves
    at second order. No constraint is let out of the range it has been kept in: an
    equality stays between its margin and zero, and an inequality is kept from being
    violated by more than it has been. All are met to within the rounding error of
    the margin, so that a fall bought by a violation does not count. That error is the
    one of the terms of the margin (see `_margin_allowances`) and the one that the
    rounding of the scaled variables leaves of it (see `_variable_allowances`).
    """
    linear = float(solution.slope @ move)
    quadratic = float(move @ solution.hessian @ move)
    is_bound = expansion.is_equality | (is_held & solution.is_followed)
    rates = expansion.jacobian @ move
    is_inside = (expansion.point > 0.0) & (expansion.point < 1.0)
    lowest, highest = leeway.lowest, leeway.highest
    margins = np.clip(expansion.margins, lowest, highest)
    halvings = range(1, 1 if is_whole_only else _HALVING_LIMIT)
    fractions = dict.fromkeys([1.0, reach] + [reach * 0.5**halving for halving in halvings])
    is_contradicted = False
    for fraction in fractions:
        # The rounding errors of the margins and of the value are those of their terms
        # at the point and along the part of the move that is tried.
        size = fraction * np.abs(move)
        allowances = _variable_allowances(expansion) + _margin_allowances(expansion, size)
        value_terms = _value_terms(expansion, size)
        levels = np.clip(margins + fraction * rates, lowest, highest)
        # A variable that the move puts on a limit stays there while the constraints
        # are restored: the others make up for it, or the move is too long.
        reached = _on_limits(expansion.point + fraction * move)
        is_put_on_limit = is_inside & ((reached <= 0.0) | (reached >= 1.0))
        trial = _restore(
            problem,
            reached,
            is_free & ~is_put_on_limit,
            np.where(is_bound, np.minimum(levels, 0.0), lowest),
            np.where(is_bound, np.maximum(levels, 0.0), highest),
            allowances,
            _CORRECTION_LIMIT,
        )
        if trial is None:
            continue
        value = float(problem.objective_and_gradient(jnp.asarray(trial))[0]) / objective_scale
        noise = _VALUE_NOISE * (abs(value) + abs(expansion.value) + value_terms)
        change = value - expansion.value
        predicted = fraction * linear + 0.5 * fraction**2 * quadratic
        is_unseen = abs(predicted) <= noise
        shift = np.abs(trial - expansion.point)
        is_short = bool(np.max(shift) <= POINT_TOLERANCE)
        is_on_limit = (trial <= 0.0) | (trial >= 1.0)
        is_reaching = bool(np.any(is_inside & is_on_limit))
        is_leaving = bool(np.any(~is_inside & ~is_on_limit))
        is_fall = change <= _DECREASE_FRACTION * predicted and min(change, predicted) < -noise
        # A step that gets nowhere but only adds to the variables on their limits
        # cannot go on for ever. Any other is one of the few that the leeway allows in
        # a row.
        is_idle = is_short or change >= -noise
        is_allowed = not is_idle or (is_reaching and not is_leaving) or leeway.is_idle_allowed
        # A fall too small to be seen is taken on trust only if it gets somewhere.
        is_trusted = is_unseen and not is_short and not is_contradicted and change <= noise
        # A variable within tolerance of a limit counts as on it. Putting it there
        # changes the quantity by no more than its second derivatives make of a step
        # that short, which is within what the tolerance on the point means for it.
        within_tolerance = POINT_TOLERANCE * float(shift @ np.sum(np.abs(solution.hessian), axis=1))
        is_settled = is_short and is_reaching and change <= noise + within_tolerance
        if is_fall or is_trusted or is_settled:
            return _Taken(trial, fraction in (1.0, reach), value) if is_allowed else None
        if is_unseen:
            return None
        # A rise where the model predicts a fall contradicts the model, unless
        # restoring the constraints took the trial far from where the move led.
        is_faithful = bool(np.max(np.abs(trial - reached)) <= 0.5 * fraction * np.max(np.abs(move)))
        is_contradicted = is_contradicted or (is_faithful and change > noise)
    return None


def _variable_allowances(expansion: _Expansion) -> NDArray[np.float64]:
    """Bound what the rounding of the scaled variables changes each margin by.

    Parameters
    ----------
    expansion : _Expansion
        The problem at a point.

    Returns
    -------
    NDArray[np.float64]
        For each constraint, the sum over the scaled variables of one rounding error of the
        variable at the point times the magnitude of the gradient of the margin along it,
        dimensionless.

    Notes
    -----
    A scaled variable is stored to one rounding error of itself, whatever its value is in
    its unit. A variable that is zero in its unit and 1/2 as a scaled variable is stored to
    1.1e-16, and a margin with a gradient of 1 along it takes values that far apart: no
    float can be counted on to bring it nearer to zero than that, however small the terms
    of the margin are (issue 129 of the repository).
    """
    return np.asarray(
        _EPSILON * (np.abs(expansion.jacobian) @ np.abs(expansion.point)), dtype=np.float64
    )


def _margin_allowances(expansion: _Expansion, size: NDArray[np.float64]) -> NDArray[np.float64]:
    """Bound the rounding error of each margin at the end of a move.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point the move starts from.
    size : NDArray[np.float64]
        The magnitude of the move along each scaled variable, dimensionless.

    Returns
    -------
    NDArray[np.float64]
        For each constraint, `_MARGIN_NOISE` times the sum of the magnitudes of the terms of
        its margin at the point and along the move, dimensionless.
    """
    return np.asarray(
        _MARGIN_NOISE
        * (
            expansion.margin_terms
            + np.abs(expansion.jacobian) @ size
            + 0.5 * np.einsum("j,ijk,k->i", size, np.abs(expansion.margins_hessian), size)
        ),
        dtype=np.float64,
    )


def _value_terms(expansion: _Expansion, size: NDArray[np.float64]) -> float:
    """Sum the magnitudes of the terms of the minimized quantity at the end of a move.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point the move starts from.
    size : NDArray[np.float64]
        The magnitude of the move along each scaled variable, dimensionless.

    Returns
    -------
    float
        The sum of those magnitudes at the point and along the move, over the scale of the
        quantity: it sets the rounding error of the quantity there.
    """
    return expansion.value_terms + float(
        np.abs(expansion.gradient) @ size + 0.5 * size @ np.abs(expansion.hessian) @ size
    )


def _lowest_point(
    problem: ScaledProblem,
    expansion: _Expansion,
    objective_scale: float,
    leeway: _Leeway,
    lowest_value: float,
    descent: _Descent,
) -> NDArray[np.float64] | None:
    """Follow every move along which a Lagrangian falls and return the lowest point found.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    expansion : _Expansion
        The problem at the point that no other move leaves.
    objective_scale : float
        The scale of the minimized quantity, in its units.
    leeway : _Leeway
        Whether a step that gets nowhere may be taken.
    lowest_value : float
        The lowest value that the minimized quantity has had at a feasible point, that
        point included, over its scale.
    descent : _Descent
        The moves, the point that they start from and what holds it (see `_falling_moves`).

    Returns
    -------
    NDArray[np.float64] or None
        The lowest of the points that `_lower_point` finds along the moves, the first of
        them where two are equally low. None if it finds none.

    Notes
    -----
    A point counts as lower only below `lowest_value`, which the given point and every
    feasible point before it have had, and below the two other feasible points that are
    known beside the given one, each with the constraints restored: the start of the
    moves, and the end of the step to where the model is least along the directions that
    curve upward, where that step is too short to be a move (see `_principal_moves`).
    Without the last, a point that is short of that least by less than `POINT_TOLERANCE`
    would be left for one that is no lower than the least.

    The lowest point over all the moves is taken, and not the first: a search that takes
    the point along the first move which gives one can gain next to nothing at every step
    where a later move would end it
    (:ref:`the validation record <validation-saddles-verified-as-minima>` has a case).
    """
    if not descent.moves:
        return None
    nowhere = np.zeros(descent.origin.size)
    start = _trial(problem, expansion, objective_scale, descent, nowhere, 0.0, 0.0)
    settled = 0.0 if start is None else start.taken_back
    polished = None
    if descent.short_step.any():
        polished = _trial(
            problem, expansion, objective_scale, descent, descent.short_step, 1.0, settled
        )
    known = [lowest_value] + [trial.priced for trial in (start, polished) if trial is not None]
    search = _SearchStart(min(known), None if start is None else start.lagrangian, settled)
    best: _Trial | None = None
    for move in descent.moves:
        found = _lower_point(problem, expansion, objective_scale, leeway, search, descent, move)
        if found is not None and (best is None or found.priced < best.priced):
            best = found
    return None if best is None else best.point


def _lower_point(
    problem: ScaledProblem,
    expansion: _Expansion,
    objective_scale: float,
    leeway: _Leeway,
    search: _SearchStart,
    descent: _Descent,
    move: NDArray[np.float64],
) -> _Trial | None:
    """Follow a move along which a Lagrangian falls to the lowest feasible point that it finds.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    expansion : _Expansion
        The problem at the point that no other move leaves.
    objective_scale : float
        The scale of the minimized quantity, in its units.
    leeway : _Leeway
        Whether a step that gets nowhere may be taken.
    search : _SearchStart
        The value that a point has to be below, the Lagrangian at the start of the move
        and what restoring the start takes.
    descent : _Descent
        The point that the move starts from and what holds it (see `_falling_moves`).
    move : NDArray[np.float64]
        The move, in scaled variables, which stays within the limits.

    Returns
    -------
    _Trial or None
        The lowest of the points tried (see `_trial`) at which the minimized quantity,
        with what the rounding of the constraints can buy, is lower than the value to
        beat by more than `_CURVATURE_NOISE` of its terms. A point within
        `POINT_TOLERANCE` of the given one counts only if the leeway allows a step that
        gets nowhere. None if there is no such point.

    Notes
    -----
    `_SEARCH_PARTS` parts of the move are tried, the shortest first, each twice the one
    before and the last the whole move, which ends on a limit or where the model is least.
    A part is not charged with what restoring the start of the move takes (see `_trial`).
    The model that the move comes from holds near the point alone, so the search ends
    with the first part at which the constraints are not restored, and with the first at
    which the Lagrangian, which that model says falls, is higher than at the start of
    the move by more than rounding. What lies beyond may be another valley, and a point
    there is not taken for a way down from this one.

    The way down can bend: where a constraint that the move keeps to curves, restoring it
    takes the point off the directions along which the Lagrangian curves upward, and the
    quantity rises again before its fall along the move counts. At a part that is longer
    than `POINT_TOLERANCE` the point is therefore corrected (see `_corrected`).

    A trial within `POINT_TOLERANCE` of the given point that takes a variable off its limit
    is no point to move to, whatever the leeway allows, and does not end the search either:
    the variable counts as on its limit there, and the step that puts it back can raise the
    quantity again, which leaves the point where it was to within the tolerance and no
    lower.
    """
    level = search.level
    longest = float(np.max(np.abs(move)))
    best: _Trial | None = None
    for part in reversed(range(_SEARCH_PARTS)):
        fraction = 0.5**part
        trial = _trial(problem, expansion, objective_scale, descent, move, fraction, search.settled)
        if trial is None:
            break
        if fraction * longest > POINT_TOLERANCE:
            trial = _corrected(problem, expansion, objective_scale, descent, trial)
        level = trial.lagrangian if level is None else level
        if trial.lagrangian > level + trial.noise + trial.drift:
            break
        is_far = bool(np.max(np.abs(trial.point - expansion.point)) > POINT_TOLERANCE)
        if not is_far and _leaves_a_limit(expansion.point, trial.point):
            continue
        is_lower = trial.priced < search.to_beat - trial.noise
        is_lowest = best is None or trial.priced < best.priced
        if is_lower and is_lowest and (is_far or leeway.is_idle_allowed):
            best = trial
    return best


def _leaves_a_limit(point: NDArray[np.float64], other: NDArray[np.float64]) -> bool:
    """Tell whether a variable that is on a limit at one point is off it at another.

    Parameters
    ----------
    point : NDArray[np.float64]
        The scaled variables at the first point, dimensionless.
    other : NDArray[np.float64]
        The scaled variables at the other, dimensionless.

    Returns
    -------
    bool
        Whether a variable that is 0 or 1 at the first point has another value at the other.
    """
    is_on_limit = (point <= 0.0) | (point >= 1.0)
    return bool(np.any(is_on_limit & (other != point)))


def _trial(
    problem: ScaledProblem,
    expansion: _Expansion,
    objective_scale: float,
    descent: _Descent,
    move: NDArray[np.float64],
    fraction: float,
    settled: float,
) -> _Trial | None:
    """Restore the constraints at a part of a move and price what is found there.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    expansion : _Expansion
        The problem at the point that the search is made for.
    objective_scale : float
        The scale of the minimized quantity, in its units.
    descent : _Descent
        The point that the move starts from and what holds it.
    move : NDArray[np.float64]
        The move, in scaled variables.
    fraction : float
        The part of the move to try, from 0 for its start to 1.
    settled : float
        How far restoring the constraints moves the start of the move, at the most in one
        scaled variable.

    Returns
    -------
    _Trial or None
        The point where the constraints are restored (see `_restored`), the minimized
        quantity there and the Lagrangian of the descent there. None if they are not
        restored, or only by taking back more than half of the part and what restoring the
        start of the move takes.

    Notes
    -----
    Restoring the start of a move can move it too: where it is off a constraint that the
    move keeps to, by as much as lets a constraint count as held, and where an inequality
    whose margin is known only coarsely is met from inside. Restoring any part of the move
    then moves the point that far as well, which is none of the part taken back: charged to
    the parts, it would make the shortest of them no trials, and the search would end
    before it began.
    """
    reached = _on_limits(descent.origin + fraction * move)
    size = fraction * np.abs(move)
    trial = _restored(problem, expansion, objective_scale, descent, reached, size)
    if trial is None:
        return None
    allowed = 0.5 * fraction * float(np.max(np.abs(move))) + settled
    return None if fraction > 0.0 and trial.taken_back > allowed else trial


def _restored(
    problem: ScaledProblem,
    expansion: _Expansion,
    objective_scale: float,
    descent: _Descent,
    reached: NDArray[np.float64],
    size: NDArray[np.float64],
) -> _Trial | None:
    """Restore the constraints at a point beside the origin of a descent, and price it.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    expansion : _Expansion
        The problem at the point that the search is made for.
    objective_scale : float
        The scale of the minimized quantity, in its units.
    descent : _Descent
        The origin and what holds it.
    reached : NDArray[np.float64]
        The scaled variables to restore the constraints from, dimensionless.
    size : NDArray[np.float64]
        How far that is from the origin along each scaled variable, dimensionless.

    Returns
    -------
    _Trial or None
        The point where the constraints are restored, the minimized quantity there and the
        Lagrangian of the descent there. None if they are not restored.

    Notes
    -----
    A constraint that the descent keeps to is brought to zero. Any other inequality is met
    from inside, by `_INSIDE_FACTOR` times what its margin may be off, so that it is met
    whatever the rounding. A margin may be off by the rounding error of its terms and by
    that of the scaled variables (see `_variable_allowances`).

    The rounding of a constraint that is kept may leave it violated, and the minimized
    quantity lower by that times its multiplier, which is the multiplier at the origin
    and what the second derivatives change it by on the way. That is added to the
    quantity, so that a fall which is only bought does not count.
    """
    origin, solution, is_equality = descent.origin, descent.solution, expansion.is_equality
    of_the_variables = _variable_allowances(expansion)
    of_the_terms = _margin_allowances(expansion, size)
    allowances = of_the_variables + of_the_terms
    is_put_on_limit = (origin > 0.0) & (origin < 1.0) & ((reached <= 0.0) | (reached >= 1.0))
    lowest = np.where(descent.is_kept, 0.0, _INSIDE_FACTOR * allowances)
    point = _restore(
        problem,
        reached,
        descent.is_free & ~is_put_on_limit,
        lowest,
        np.where(descent.is_kept, 0.0, np.inf),
        allowances,
        _CORRECTION_LIMIT,
    )
    if point is None:
        return None
    jax_point = jnp.asarray(point)
    value = float(problem.objective_and_gradient(jax_point)[0]) / objective_scale
    margins = np.asarray(problem.margins(jax_point), dtype=np.float64)
    moved = np.abs(point - origin)
    violations = np.where(is_equality, np.abs(margins), np.maximum(-margins, 0.0))
    multipliers = (
        np.abs(descent.multipliers) + np.abs(solution.multiplier_map @ solution.hessian) @ moved
    )
    bought = float(multipliers @ (violations + of_the_terms))
    held = float(descent.multipliers @ margins + descent.pulls @ moved)
    terms = _value_terms(expansion, np.abs(point - expansion.point))
    slopes = np.abs(solution.slope) + np.abs(solution.hessian) @ moved
    return _Trial(
        point=point,
        priced=value + bought,
        lagrangian=value - held,
        noise=_CURVATURE_NOISE * (abs(value) + abs(expansion.value) + terms),
        drift=_EPSILON * float(slopes @ np.abs(point)),
        taken_back=float(np.max(np.abs(point - reached))),
    )


def _corrected(
    problem: ScaledProblem,
    expansion: _Expansion,
    objective_scale: float,
    descent: _Descent,
    trial: _Trial,
) -> _Trial:
    """Take one Newton step from a trial along the directions that curve upward.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    expansion : _Expansion
        The problem at the point that the search is made for.
    objective_scale : float
        The scale of the minimized quantity, in its units.
    descent : _Descent
        The origin of the move, what holds it, and the directions along which its
        Lagrangian curves upward with their curvatures.
    trial : _Trial
        A point along a move, with the constraints restored.

    Returns
    -------
    _Trial
        The point that the step leads to once the constraints are restored there, if the
        minimized quantity, with what the rounding of the constraints can buy, is lower
        there than at the trial. Otherwise the trial.

    Notes
    -----
    The step is that of Newton's method on the Lagrangian of the descent, along those
    directions alone: its gradient is taken at the trial, from the gradients of the
    quantity and of the constraints there and the multipliers at the origin, and its
    curvatures are those at the origin. It is cut where it meets a limit.
    """
    if descent.upward.shape[1] == 0:
        return trial
    jax_point = jnp.asarray(trial.point)
    raw_gradient = problem.objective_and_gradient(jax_point)[1]
    gradient = np.asarray(raw_gradient, dtype=np.float64) / objective_scale
    jacobian = np.asarray(problem.margins_jacobian(jax_point), dtype=np.float64).reshape(
        descent.multipliers.size, trial.point.size
    )
    slope = gradient - descent.multipliers @ jacobian
    step = -descent.upward @ ((descent.upward.T @ slope) / descent.curvatures)
    step = _within_limits(trial.point, step, 1.0)
    if not step.any():
        return trial
    reached = _on_limits(trial.point + step)
    corrected = _restored(
        problem, expansion, objective_scale, descent, reached, np.abs(reached - descent.origin)
    )
    return trial if corrected is None or not corrected.priced < trial.priced else corrected


def _assess(
    expansion: _Expansion, try_move: _MoveTrial, find_lower: _LowerSearch, is_exploring: bool
) -> _Assessment:
    """Test the second-order conditions for a local minimum at a feasible point.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    try_move : Callable
        Takes a move, the fraction of it that the linearized constraints allow, the
        model it comes from, the variables that model lets move, the constraints it
        holds and whether to try only the whole move. Returns the point the move
        leads to if the minimized quantity is lower there, with whether the move was
        taken whole and the quantity there, or None (see `_try_move`).
    find_lower : Callable
        Takes the moves along which a Lagrangian falls, with what holds the point.
        Returns the lowest feasible point that it finds along them where the minimized
        quantity is lower than at every feasible point known, or None (see
        `_lowest_point`).
    is_exploring : bool
        Whether to move along a direction in which the model does not change, to
        where a limit or an inequality that holds the point stops doing so.

    Returns
    -------
    _Assessment
        The point a move led to, with `MESSAGE_LIMIT`: only the limit on the number
        of steps keeps such a point from being left. If no move was taken, the
        multipliers of the constraints and `MESSAGE_VERIFIED` where the point
        passed the test for a minimum, `MESSAGE_NO_DECREASE` where the model has a way down
        that the minimized quantity does not confirm, or falls along a move by no more
        than that quantity is known to (see `_ways_down`), and `MESSAGE_UNVERIFIED`
        otherwise.

    Notes
    -----
    The members of the working set are released in groups, as `_working_set` and
    `_release_groups` say, and every way down that the model then has is tried. A
    move that can be taken whole is preferred to part of a move, whichever group it
    comes from: where constraints nearly touch, the model that follows the wrong one
    of them still gets a little way at each step. Once a move has been taken in part
    only, the moves after it are tried whole and no shorter, and if none of them
    can be, the first part found is the step. A move that is taken whole after a part
    is the step unless the part is a real step that ends lower: one that moves a
    variable by more than `POINT_TOLERANCE` to where the minimized quantity is below
    what it is at the end of the whole move. A whole move that gains less than a part
    at every step can otherwise use up the steps
    (:ref:`the validation record <validation-what-ends-a-run-of-the-refinement>` has
    a case). If none is taken, the rescued moves are
    tried (see `_rescue`), then the steps that put on its limit a variable that stops
    a move at once, then the moves along which the model does not change. If none of
    those is taken either, `_conclusion` says whether the point is verified, or
    left for a lower point beside it.
    """
    working = _working_set(expansion)
    nothing = np.zeros(expansion.margins.size)
    member_count = working.member_limits.size + working.member_constraints.size
    is_exhaustive = member_count <= _RELEASE_LIMIT

    records: dict[int, _Record] = {}
    candidates: list[_Candidate] = []
    settlings: list[_Way] = []
    rescued: list[tuple[_Way, _Release]] = []
    parts: list[_Taken] = []
    for group in _release_groups(member_count, is_exhaustive):
        release = _release(expansion, working, group)
        rescued += [(way, release) for way in release.rescues]
        for move, allowed in release.ways + release.landings:
            trial = try_move(
                move, allowed, release.solution, release.is_free, release.is_active, bool(parts)
            )
            if trial is not None and trial.is_whole:
                takes_part = (
                    bool(parts)
                    and parts[0].value < trial.value
                    and _length(parts[0].point - expansion.point) > POINT_TOLERANCE
                )
                step = parts[0] if takes_part else trial
                return _Assessment(step.point, nothing, MESSAGE_LIMIT)
            parts += [] if trial is None else [trial]
        settlings += release.settlings
        candidates += release.candidates
        records[group] = release.record
    if parts:
        return _Assessment(parts[0].point, nothing, MESSAGE_LIMIT)
    for (move, allowed), rescuing in rescued:
        trial = try_move(
            move, allowed, rescuing.solution, rescuing.is_free, rescuing.is_active, False
        )
        if trial is not None:
            return _Assessment(trial.point, nothing, MESSAGE_LIMIT)

    for move, allowed in settlings + (_level_moves(expansion, working) if is_exploring else []):
        trial = try_move(move, allowed, working.base, working.is_free, working.is_active, False)
        if trial is not None:
            return _Assessment(trial.point, nothing, MESSAGE_LIMIT, True)

    assessment = _conclusion(expansion, working, candidates, records, find_lower)
    return _asked_for_balance(expansion, working, try_move, assessment)


def _asked_for_balance(
    expansion: _Expansion, working: _WorkingSet, try_move: _MoveTrial, assessment: _Assessment
) -> _Assessment:
    """Try the moves towards where a verified point that is not balanced would be.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.
    try_move : Callable
        Takes a move of a model, the fraction of it that the linearized constraints
        allow, the model, the variables and constraints of its working set and whether to
        try the whole move only, and returns what `_try_move` does.
    assessment : _Assessment
        What `_conclusion` says of the point.

    Returns
    -------
    _Assessment
        The assessment given where the point is not verified, or is balanced as far as
        that is asked (see `_missing_move`). Otherwise the point that one of two moves
        leads to, with `MESSAGE_LIMIT`: the first of them that `try_move` takes, whole or
        in part, to where the minimized quantity is lower by more than `_VALUE_NOISE` of
        its magnitudes at the two points. The first move has the direction of the move
        that the point lacks and goes as far as the limits of the variables allow (see
        `_within_limits`), and the second is the move that it lacks. Where neither is
        taken so, or the point lacks no move that exists, the assessment given, marked as
        not balanced.

    Notes
    -----
    A point that passes the test and is not balanced has no multipliers that are those of
    a minimum within the tolerance of it. Where a longer move leads to a point that has, to
    first order, that move is one more for the refinement to try. That it is not balanced
    is no reason to refuse the point. A point is left only with a lower one in hand, and
    one that stays is reported as converged, with ranges of its multipliers that are
    ``nan`` (see `_reported`).

    The move that a point lacks is the shortest that would balance it, and can be a few
    tolerances long. A run that takes it from each point of a slope which the moves of the
    model do not show comes down that slope a little at a time, and can end by the limit on
    the steps of the search for a lower point before it arrives
    (:ref:`the validation record <validation-one-definition-of-balanced>` has two such
    runs). Its direction is therefore tried first over as much of the range of the
    variables as their limits leave, in the parts in which `try_move` tries any move.
    """
    if assessment.working is None:
        return assessment
    missing = _missing_move(expansion, working, assessment.multipliers)
    if missing is None:
        return assessment
    if missing.any():
        for move in (_within_limits(expansion.point, missing, None), missing):
            allowed = _constraint_fraction(expansion, move, ~working.is_active)
            trial = try_move(move, allowed, working.base, working.is_free, working.is_active, False)
            # A trial also takes a move whose fall is too small to be seen. A verified point is
            # left only for one that is lower by more than the rounding of the two values.
            if trial is not None and trial.value < expansion.value - _VALUE_NOISE * (
                abs(trial.value) + abs(expansion.value)
            ):
                nothing = np.zeros(expansion.margins.size)
                return _Assessment(trial.point, nothing, MESSAGE_LIMIT)
    return replace(assessment, is_balanced=False)


def _conclusion(
    expansion: _Expansion,
    working: _WorkingSet,
    candidates: list[_Candidate],
    records: dict[int, _Record],
    find_lower: _LowerSearch,
) -> _Assessment:
    """Say whether a feasible point that no move leaves is verified.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.
    candidates : list of _Candidate
        The working sets that are stationary with no wrong sign.
    records : dict[int, _Record]
        What releasing each group showed.
    find_lower : Callable
        Takes the moves along which a Lagrangian falls, with what holds the point.
        Returns the lowest feasible point that it finds along them where the minimized
        quantity is lower than at every feasible point known, or None (see
        `_lowest_point`).

    Returns
    -------
    _Assessment
        Where `_verifying_candidate` finds a working set with which the test of the
        second-order conditions passes, and `_point_below` a lower point beside the given
        one, that point with `MESSAGE_LIMIT`. Otherwise the multipliers of the constraints
        and `MESSAGE_VERIFIED` where the test passed or `_multipliers_of_a_minimum`
        proves the point. Where neither is so, the first lower point that `_point_below`
        finds for a candidate, in their order, with `MESSAGE_LIMIT`. Where it finds none,
        `MESSAGE_NO_DECREASE` where the model has a way down that the minimized quantity
        does not confirm, or falls along a move by no more than that quantity is known to
        (see `_ways_down`), and `MESSAGE_UNVERIFIED` otherwise.

    Notes
    -----
    A point that the test does not pass can be one that only a refused move keeps from
    passing: with a weakly held member released, the model has a way down along which it
    first rises, the minimized quantity refuses the move, and the refusal counts against
    the point. The search that is made beside a point that passes is therefore made
    beside such a point as well. It verifies nothing: a point is left with a lower one in
    hand, and is reported as it was where the search finds none
    (:ref:`the validation record <validation-what-ends-a-run-of-the-refinement>`).
    """
    nothing = np.zeros(expansion.margins.size)
    member_count = working.member_limits.size + working.member_constraints.size
    verifying = _verifying_candidate(candidates, records, member_count <= _RELEASE_LIMIT)
    if verifying is not None:
        lower = _point_below(expansion, working.limit_sign, verifying, find_lower)
        if lower is not None:
            return _Assessment(lower, nothing, MESSAGE_LIMIT, is_searched=True)
    multipliers = _multipliers_of_a_minimum(expansion, working.limit_sign, candidates, verifying)
    if multipliers is None:
        for candidate in candidates:
            lower = _point_below(expansion, working.limit_sign, candidate, find_lower)
            if lower is not None:
                return _Assessment(lower, nothing, MESSAGE_LIMIT, is_searched=True)
        was_refused = any(
            record.has_way_down or record.has_unseen_way for record in records.values()
        )
        return _Assessment(
            None, nothing, MESSAGE_NO_DECREASE if was_refused else MESSAGE_UNVERIFIED
        )
    multipliers = np.where(expansion.is_equality, multipliers, np.maximum(multipliers, 0.0))
    return _Assessment(None, multipliers, MESSAGE_VERIFIED, working=working)


def _working_set(expansion: _Expansion) -> _WorkingSet:
    """Find the limits and constraints that hold with equality at a point.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.

    Returns
    -------
    _WorkingSet
        The variables on a limit, the equalities, and the inequalities that a move
        within `POINT_TOLERANCE` would reach to first order, unless they are out of
        reach to second order (see `_is_out_of_reach`). With them, the members that
        may be released: the limits and the inequalities, not violated, whose
        multipliers are not clearly positive. Where the multipliers of the whole set
        are no guide, because the set is not stationary, has a wrong sign, is
        balanced by other multipliers that give another curvature, or does not hold
        within `POINT_TOLERANCE` of the point (see `_closing_step`), every limit
        and every such inequality may be released.
    """
    point = expansion.point
    is_free = (point > 0.0) & (point < 1.0)
    reach = np.sum(np.abs(expansion.jacobian), axis=1)
    is_active = expansion.is_equality | (
        (expansion.margins <= POINT_TOLERANCE * reach) & ~_is_out_of_reach(expansion, is_free)
    )
    limit_sign = np.where(point <= 0.0, 1.0, -1.0)
    base = _solve(expansion, is_free, is_active)
    is_guide = (
        base.is_stationary
        and not base.is_ambiguous
        and _length(_closing_step(expansion, base, is_free, is_active)) <= POINT_TOLERANCE
        and _has_valid_signs(expansion, limit_sign, base, ~is_free)
    )
    weak_limits, weak_constraints = _is_weakly_held(expansion, limit_sign, base)
    is_releasable = (
        is_active & ~expansion.is_equality & (expansion.margins >= -FEASIBILITY_TOLERANCE)
    )
    return _WorkingSet(
        is_free=is_free,
        is_active=is_active,
        limit_sign=limit_sign,
        base=base,
        is_guide=is_guide,
        member_limits=np.flatnonzero(~is_free & (weak_limits | (not is_guide))),
        member_constraints=np.flatnonzero(is_releasable & (weak_constraints | (not is_guide))),
    )


def _release(expansion: _Expansion, working: _WorkingSet, group: int) -> _Release:
    """Minimize the model with a group of members of the working set released.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.
    group : int
        The members to release, as a number whose binary digits say which they are:
        first the limits that may be released, then the inequalities.

    Returns
    -------
    _Release
        The model minimized on the remaining members, the moves it has, and those
        members as a candidate for verifying the point if they are stationary, are
        not balanced by other multipliers that give another curvature, have no wrong
        sign, and all hold within `POINT_TOLERANCE` of the point (see
        `_closing_step`). The step onto the members that pull the point is one of
        the moves, cut where it meets a limit, unless it is then shorter than
        `ACTIVE_TOLERANCE`.

    Notes
    -----
    Where the multipliers of the whole working set are a guide, the members released
    are those whose multipliers are weak. They give the model a slope that is within
    tolerance of zero, which says nothing of which way along a direction is down:
    the moves of the model are then considered both ways. Where those multipliers
    are no guide, every limit and inequality may be released, the slope they give
    the model counts, and each move is considered the way the model gives it.
    """
    limit_count = working.member_limits.size
    member_count = limit_count + working.member_constraints.size
    is_released = np.array(
        [(group >> member) & 1 == 1 for member in range(member_count)], dtype=bool
    )
    released_limits = np.zeros(working.is_free.size, dtype=bool)
    released_limits[working.member_limits[is_released[:limit_count]]] = True
    released_constraints = np.zeros(working.is_active.size, dtype=bool)
    released_constraints[working.member_constraints[is_released[limit_count:]]] = True
    is_free = working.is_free | released_limits
    is_active = working.is_active & ~released_constraints
    solution = working.base if group == 0 else _solve(expansion, is_free, is_active)

    ways, landings, settlings, rescues, unseen = _ways_down(
        expansion,
        solution,
        is_free,
        is_active,
        working.limit_sign * released_limits,
        released_constraints,
        working.is_guide and group != 0,
    )
    landings = [*landings, *unseen]
    # The step onto the members that pull the point, as far as the limits allow, is
    # worth taking unless the point is as good as on them already.
    closing = _closing_step(expansion, solution, is_free, is_active)
    within = closing * _limit_fraction(expansion.point, closing)
    if _length(within) > ACTIVE_TOLERANCE:
        landings = [*landings, (within, 1.0)]
    candidates = []
    if (
        solution.is_stationary
        and not solution.is_ambiguous
        and _length(closing) <= POINT_TOLERANCE
        and _has_valid_signs(expansion, working.limit_sign, solution, ~is_free)
    ):
        limits, constraints = _is_weakly_held(expansion, working.limit_sign, solution)
        is_weak = np.concatenate(
            [
                (limits & ~is_free)[working.member_limits],
                (constraints & is_active)[working.member_constraints],
            ]
        )
        weakly_held = sum(1 << int(member) for member in np.flatnonzero(is_weak))
        candidates.append(_Candidate(group, weakly_held, solution.multipliers, is_free, is_active))
    record = _Record(
        bool(ways or rescues), bool(solution.moves), solution.is_ambiguous, bool(unseen)
    )
    return _Release(
        solution, is_free, is_active, ways, landings, settlings, rescues, candidates, record
    )


def _level_moves(expansion: _Expansion, working: _WorkingSet) -> list[_Way]:
    """Find the moves that change nothing but bring a member of the working set to let go.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.

    Returns
    -------
    list of tuple[NDArray[np.float64], float]
        For each direction along which the model has neither slope nor curvature,
        taken both ways, the move to the nearest point where the multiplier of a
        limit or an inequality that clearly holds the point falls to zero, if that
        point comes before a limit or the linearization of a constraint outside the
        working set, or within `POINT_TOLERANCE` after it. The minimized quantity is
        the same there to second order, but that member no longer holds the point,
        which may then have a way down.
    """
    base = working.base
    weak_limits, weak_constraints = _is_weakly_held(expansion, working.limit_sign, base)
    is_holding = np.concatenate(
        [
            ~working.is_free & ~weak_limits,
            working.is_active & ~expansion.is_equality & ~weak_constraints,
        ]
    )
    holds = np.concatenate([working.limit_sign * base.pull, base.multipliers])
    moves = []
    for direction in [way * level for level in base.level_directions for way in (1.0, -1.0)]:
        turned = base.hessian @ direction
        rates = np.concatenate([working.limit_sign * turned, base.multiplier_map @ turned])
        is_letting_go = is_holding & (rates < 0.0)
        distance = float(np.min(holds[is_letting_go] / -rates[is_letting_go], initial=np.inf))
        room = min(
            _limit_fraction(expansion.point, direction),
            _constraint_fraction(expansion, direction, ~working.is_active),
        )
        if distance <= room + POINT_TOLERANCE:
            moves.append((min(distance, room) * direction, 1.0))
    return moves


def _is_out_of_reach(expansion: _Expansion, is_free: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Find the inequalities that no move of the free variables can violate.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    is_free : NDArray[np.bool_]
        Which variables are not on a limit.

    Returns
    -------
    NDArray[np.bool_]
        For each constraint, whether its margin is positive and, taken to second
        order in the free variables, stays positive or zero wherever they move. With
        a margin ``m``, a gradient ``a`` and second derivatives whose smallest
        eigenvalue ``c`` is positive, the margin is at least
        ``m - |a| t + c t**2 / 2`` at a distance ``t``, which never falls below zero
        if ``|a|**2 <= 2 m c``, with the margin taken at the top of its rounding
        error. Such a constraint is close to holding with equality without
        restricting the point, as ``(x - 1)**2 >= 0`` is near ``x = 1``.
    """
    free = np.flatnonzero(is_free)
    if free.size == 0:
        return np.zeros(expansion.margins.size, dtype=bool)
    curvatures = np.linalg.eigvalsh(expansion.margins_hessian[:, free][:, :, free])[:, 0]
    squared_slopes = np.sum(expansion.jacobian[:, free] ** 2, axis=1)
    # The margin is known to its rounding error, which is allowed for.
    margins = expansion.margins + _MARGIN_NOISE * expansion.margin_terms
    is_curved_away = (expansion.margins > 0.0) & (curvatures > 0.0)
    return np.asarray(
        is_curved_away & (squared_slopes <= 2.0 * margins * curvatures), dtype=np.bool_
    )


def _is_weakly_held(
    expansion: _Expansion, limit_sign: NDArray[np.float64], solution: _Solution
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Find the limits and inequalities whose multipliers are not clearly positive.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    limit_sign : NDArray[np.float64]
        For each variable, +1 if it is on its lower limit and -1 otherwise.
    solution : _Solution
        The model minimized on a working set.

    Returns
    -------
    limits : NDArray[np.bool_]
        For each variable, whether the pull of the Lagrangian on its limit is within
        its tolerance of zero, or negative.
    constraints : NDArray[np.bool_]
        For each constraint, whether it is an inequality whose multiplier is within
        its tolerance of zero, or negative.
    """
    limit_tolerance, constraint_tolerance = _multiplier_tolerances(expansion, solution)
    return (
        limit_sign * solution.pull <= limit_tolerance,
        ~expansion.is_equality & (solution.multipliers <= constraint_tolerance),
    )


def _has_valid_signs(
    expansion: _Expansion,
    limit_sign: NDArray[np.float64],
    solution: _Solution,
    is_fixed: NDArray[np.bool_],
) -> bool:
    """Tell whether no limit or inequality of a working set pulls the wrong way.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    limit_sign : NDArray[np.float64]
        For each variable, +1 if it is on its lower limit and -1 otherwise.
    solution : _Solution
        The model minimized on a working set.
    is_fixed : NDArray[np.bool_]
        Which variables that working set keeps on their limits.

    Returns
    -------
    bool
        Whether the pull on the limit of every fixed variable, and the multiplier of
        every inequality, is positive or within its tolerance of zero.
    """
    limit_tolerance, constraint_tolerance = _multiplier_tolerances(expansion, solution)
    limit_pulls = (limit_sign * solution.pull + limit_tolerance)[is_fixed]
    constraint_pulls = (solution.multipliers + constraint_tolerance)[~expansion.is_equality]
    return bool(np.all(limit_pulls >= 0.0)) and bool(np.all(constraint_pulls >= 0.0))


def _ways_down(
    expansion: _Expansion,
    solution: _Solution,
    is_free: NDArray[np.bool_],
    is_active: NDArray[np.bool_],
    released_limits: NDArray[np.float64],
    released_constraints: NDArray[np.bool_],
    is_either_way: bool,
) -> tuple[list[_Way], list[_Way], list[_Way], list[_Way], list[_Way]]:
    """Find the moves of a model that lower it without leaving the feasible set.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    solution : _Solution
        The model minimized on a working set.
    is_free : NDArray[np.bool_]
        Which variables that working set lets move.
    is_active : NDArray[np.bool_]
        Which constraints are in that working set.
    released_limits : NDArray[np.float64]
        For each variable, the direction it may move in if its limit was released to
        reach that working set, +1 or -1, and zero otherwise.
    released_constraints : NDArray[np.bool_]
        Which constraints were released to reach that working set.
    is_either_way : bool
        Whether to consider each move of the model in both directions.

    Returns
    -------
    ways : list of tuple[NDArray[np.float64], float]
        The moves, each cut where it meets a limit, that take every released member
        into its feasible side and along which the model falls by more than its
        rounding error before a constraint outside the working set stops them to
        first order. Each is given at its length within the limits, since a curved
        constraint may be further than its linearization says, with the fraction of
        it at which such a constraint stops it. A move that is a landing or an unseen
        move, below, is none of them.
    landings : list of tuple[NDArray[np.float64], float]
        Those of such moves that a limit stops within `POINT_TOLERANCE`: the limit
        counts as reached, so they are worth taking but are no ways down. Also the
        step to the stationary point of the model, cut where it meets a limit, if it
        is too short to be a move but a limit stops it: it lowers nothing to speak
        of, but puts the variable on that limit, which then belongs to the working
        set. That step is only given for the whole working set, with no member
        released.
    settlings : list of tuple[NDArray[np.float64], float]
        For each move along which the model would fall, but does not before a limit
        stops it within `POINT_TOLERANCE`, the step that puts on their limits the
        variables that stop it (see `_settling_step`). They count as on those limits
        already, and being there may show the way that they hid.
    rescues : list of tuple[NDArray[np.float64], float]
        The moves that take a released member out of its feasible side only through a
        rate that is zero within doubt, and that are ways down once that member is
        followed to second order (see `_rescue`), with the fraction of each at which a
        constraint stops it.
    unseen : list of tuple[NDArray[np.float64], float]
        Those of such moves, longer than `POINT_TOLERANCE` and other than the step to the
        stationary point of the model, along which the model falls by no more than the
        minimized quantity is known to (see `_is_within_rounding`). They are worth trying,
        as landings are, and are no ways down: a trial need not show such a fall, so
        that a refusal of the move says nothing against the point. The step to the
        stationary point stays a way down however little the model falls along it (see
        the notes).

    Notes
    -----
    A move along a direction of negative curvature, or of no curvature and a slope, runs
    to the limits, and the model can fall over the whole of it by less than the minimized
    quantity is known to: a trial may then refuse the move, and a point with no other
    way down would not be verified for that (issue 77 of the repository). The step to the
    stationary point of the model is another matter: where it is among the moves, that
    point is further than `POINT_TOLERANCE` from the given one.
    :ref:`The validation record <validation-what-ends-a-run-of-the-refinement>` has what
    setting that step aside as well was found to do.
    """
    ways: list[_Way] = []
    landings: list[_Way] = []
    settlings: list[_Way] = []
    rescues: list[_Way] = []
    unseen: list[_Way] = []
    dependent_limits, dependent_constraints = _dependent_members(
        expansion, solution, is_free, is_active, released_limits != 0.0, released_constraints
    )
    reversed_moves = [-move for move in solution.moves] if is_either_way else []
    for move in solution.moves + reversed_moves:
        within = move * _limit_fraction(expansion.point, move)
        keeps_limits = bool(np.all(released_limits * within >= 0.0))
        keeps_constraints = bool(np.all((expansion.jacobian @ within)[released_constraints] >= 0.0))
        allowed = _constraint_fraction(expansion, within, ~is_active)
        if not (keeps_limits and keeps_constraints):
            rescue = _rescue(
                expansion,
                solution,
                is_free,
                is_active,
                move,
                released_limits,
                released_constraints,
                dependent_limits,
                dependent_constraints,
            )
            if rescue is not None:
                rescues.append(rescue)
            continue
        if _lowers_model(solution, within * allowed, is_free):
            # A limit that stops a move within tolerance counts as reached: the part
            # of the move before it is worth taking, but is no way down if it is not.
            if _length(within) <= POINT_TOLERANCE:
                landings.append((within, allowed))
            elif move is not solution.step and _is_within_rounding(expansion, solution, within):
                unseen.append((within, allowed))
            else:
                ways.append((within, allowed))
        elif _lowers_model(solution, move, is_free):
            settling = _settling_step(expansion, solution, is_free, is_active, move)
            settlings += [(settling, 1.0)] if settling.any() else []
    landing_fraction = _limit_fraction(expansion.point, solution.step)
    is_whole_set = not (np.any(released_limits) or np.any(released_constraints))
    if is_whole_set and not solution.moves and landing_fraction < 1.0:
        landings.append((solution.step * landing_fraction, 1.0))
    return ways, landings, settlings, rescues, unseen


def _is_within_rounding(
    expansion: _Expansion, solution: _Solution, move: NDArray[np.float64]
) -> bool:
    """Tell whether a model falls along a move by no more than the quantity is known to.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    solution : _Solution
        The model.
    move : NDArray[np.float64]
        The move, in scaled variables, at its whole length within the limits.

    Returns
    -------
    bool
        Whether the change of the model at the end of the move is a fall of no more than
        `_CURVATURE_NOISE` times the sum of the magnitudes of the minimized quantity and of
        its terms at the point, over its scale. A model that rises there gives True.

    Notes
    -----
    The curvature along a move says nothing of how long the move is. Where a bound on a
    variable makes a move short, the model can fall by more than its own rounding error
    over the whole of it and still by less than the minimized quantity is known to: a
    trial may then refuse the move (issue 77 of the repository;
    :ref:`the validation record <validation-what-ends-a-run-of-the-refinement>`).
    """
    change = float(solution.slope @ move + 0.5 * move @ solution.hessian @ move)
    return -change <= _CURVATURE_NOISE * (abs(expansion.value) + expansion.value_terms)


def _rescue(
    expansion: _Expansion,
    solution: _Solution,
    is_free: NDArray[np.bool_],
    is_active: NDArray[np.bool_],
    move: NDArray[np.float64],
    released_limits: NDArray[np.float64],
    released_constraints: NDArray[np.bool_],
    dependent_limits: NDArray[np.bool_],
    dependent_constraints: NDArray[np.bool_],
) -> _Way | None:
    """Give a second chance to a move that a released member stops by a rate zero within doubt.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    solution : _Solution
        The model the move comes from.
    is_free : NDArray[np.bool_]
        Which variables its working set lets move.
    is_active : NDArray[np.bool_]
        Which constraints are in that working set.
    move : NDArray[np.float64]
        A move of the model, in scaled variables, that takes a released member out of
        its feasible side to first order.
    released_limits : NDArray[np.float64]
        For each variable, the direction it may move in if its limit was released, +1
        or -1, and zero otherwise.
    released_constraints : NDArray[np.bool_]
        Which constraints were released.
    dependent_limits, dependent_constraints : NDArray[np.bool_]
        Which released limits and constraints have gradients that depend on those the
        model follows, within doubt (see `_dependent_members`).

    Returns
    -------
    tuple[NDArray[np.float64], float] or None
        The move, cut where it meets a limit, with the fraction of it that the
        constraints outside the working set allow to first order and the dependent
        members allow to second order (see `_second_order_reach`). None unless a
        released member is dependent, the move keeps every other released member, the
        dependent members let it go further than `POINT_TOLERANCE`, and the model falls
        along that part by more than its rounding error.

    Notes
    -----
    Along every move of the model the rate of a dependent member is zero within the
    doubt that made its gradient count as dependent, and the sign of that rate says
    nothing. A component of the move that takes the variable of a dependent limit
    beyond it is such a rate: it is left out, which changes the move by less than
    that doubt. Whether the move keeps the member is then decided by its curvature
    along the move once the followed members are kept to second order.
    """
    if not (dependent_limits.any() or dependent_constraints.any()):
        return None
    directions = released_limits * dependent_limits
    kept = np.where(directions * move < 0.0, 0.0, move)
    within = kept * _limit_fraction(expansion.point, kept)
    keeps_limits = bool(np.all((released_limits * ~dependent_limits) * within >= 0.0))
    rates = (expansion.jacobian @ within)[released_constraints & ~dependent_constraints]
    if not (keeps_limits and bool(np.all(rates >= 0.0))):
        return None
    reach = _second_order_reach(
        expansion, solution, is_free, is_active, within, directions, dependent_constraints
    )
    allowed = min(_constraint_fraction(expansion, within, ~is_active), reach)
    is_long_enough = _length(within) * reach > POINT_TOLERANCE
    if is_long_enough and _lowers_model(solution, within * allowed, is_free):
        return within, allowed
    return None


def _dependent_members(
    expansion: _Expansion,
    solution: _Solution,
    is_free: NDArray[np.bool_],
    is_active: NDArray[np.bool_],
    released_limits: NDArray[np.bool_],
    released_constraints: NDArray[np.bool_],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Find the released members whose gradients depend on those a model follows.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    solution : _Solution
        The model minimized on the remaining members.
    is_free : NDArray[np.bool_]
        Which variables that model lets move.
    is_active : NDArray[np.bool_]
        Which constraints are in its working set.
    released_limits : NDArray[np.bool_]
        Which variables had their limit released.
    released_constraints : NDArray[np.bool_]
        Which constraints were released.

    Returns
    -------
    limits : NDArray[np.bool_]
        For each variable, whether its limit was released and its gradient, a unit
        vector, depends on the gradients of the followed members, for the free
        variables and within what a move of `POINT_TOLERANCE` can change them by (see
        `_distinct_count`).
    constraints : NDArray[np.bool_]
        The same for each released constraint.
    """
    free = np.flatnonzero(is_free)
    followed = np.flatnonzero(is_active & solution.is_followed)
    kept_gradients, kept_bends, kept_scales = _gradient_rows(expansion, followed, free)
    kept_gradients = kept_gradients / kept_scales[:, None]
    kept_bends = kept_bends / kept_scales[:, None]
    member_gradients, member_bends, member_scales = _gradient_rows(
        expansion, np.flatnonzero(released_constraints), free
    )
    unit_rows = np.eye(is_free.size)[np.ix_(np.flatnonzero(released_limits), free)]
    gradients = np.vstack([unit_rows, member_gradients / member_scales[:, None]])
    bends = np.vstack([np.zeros_like(unit_rows), member_bends / member_scales[:, None]])
    is_dependent = np.zeros(gradients.shape[0], dtype=bool)
    for index, (gradient, bend) in enumerate(zip(gradients, bends, strict=True)):
        orthogonal, triangle = qr(np.vstack([kept_gradients, gradient]).T)
        count = _distinct_count(orthogonal, triangle, np.vstack([kept_bends, bend]))
        is_dependent[index] = count <= followed.size
    limits = np.zeros(is_free.size, dtype=bool)
    limits[released_limits] = is_dependent[: unit_rows.shape[0]]
    constraints = np.zeros(is_active.size, dtype=bool)
    constraints[released_constraints] = is_dependent[unit_rows.shape[0] :]
    return limits, constraints


def _second_order_reach(
    expansion: _Expansion,
    solution: _Solution,
    is_free: NDArray[np.bool_],
    is_active: NDArray[np.bool_],
    move: NDArray[np.float64],
    limit_directions: NDArray[np.float64],
    constraints: NDArray[np.bool_],
) -> float:
    """Find how much of a move some members allow when it is followed to second order.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    solution : _Solution
        The model the move comes from.
    is_free : NDArray[np.bool_]
        Which variables its working set lets move.
    is_active : NDArray[np.bool_]
        Which constraints are in that working set.
    move : NDArray[np.float64]
        The move ``d``, in scaled variables, which keeps the followed members to first
        order.
    limit_directions : NDArray[np.float64]
        For each variable whose limit is one of the members, the direction it may move
        in, +1 or -1, and zero for every other variable.
    constraints : NDArray[np.bool_]
        Which constraints are members.

    Returns
    -------
    float
        The largest fraction of the move, between 0 and 1, over which the margin of
        every member stays at zero or above along the path ``u + t d + t**2 w / 2``.
        Here ``w`` is the shortest correction that keeps the followed members to second
        order [1]_, ``A w = -(d C_i d)`` for each of them with ``A`` their gradients for
        the free variables and ``C_i`` their second derivatives. Each member is taken to
        change at no rate along the move: its margin is ``m + s t**2 / 2``, with ``m``
        its margin at the point, zero for a limit, and ``s`` equal to ``d C d + a w``
        for a constraint of gradient ``a`` and to the direction times the component of
        ``w`` for a limit. A member with ``s < 0`` stops the path at
        ``t = sqrt(2 m / -s)``.

    References
    ----------
    .. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006), Section 15.6, eq. (15.36) (second-order correction).
       DOI 10.1007/978-0-387-40065-5
    """
    free = np.flatnonzero(is_free)
    followed = np.flatnonzero(is_active & solution.is_followed)
    bends = np.einsum("j,kjl,l->k", move, expansion.margins_hessian, move)
    correction = np.zeros(is_free.size)
    correction[free] = np.linalg.lstsq(
        expansion.jacobian[np.ix_(followed, free)], -bends[followed], rcond=None
    )[0]
    is_limit = limit_directions != 0.0
    curvatures = np.concatenate(
        [
            (limit_directions * correction)[is_limit],
            (bends + expansion.jacobian @ correction)[constraints],
        ]
    )
    rooms = np.concatenate(
        [np.zeros(int(np.count_nonzero(is_limit))), np.maximum(expansion.margins[constraints], 0.0)]
    )
    is_closing = curvatures < 0.0
    return float(np.min(np.sqrt(2.0 * rooms[is_closing] / -curvatures[is_closing]), initial=1.0))


def _length(step: NDArray[np.float64]) -> float:
    """Measure a step by its largest component.

    Parameters
    ----------
    step : NDArray[np.float64]
        A step in scaled variables.

    Returns
    -------
    float
        The magnitude of the largest component of the step, dimensionless.
    """
    return float(np.max(np.abs(step), initial=0.0))


def _settling_step(
    expansion: _Expansion,
    solution: _Solution,
    is_free: NDArray[np.bool_],
    is_active: NDArray[np.bool_],
    move: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Find the step that puts on their limits the variables that stop a move at once.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    solution : _Solution
        The model the move comes from.
    is_free : NDArray[np.bool_]
        Which variables the working set of that model lets move.
    is_active : NDArray[np.bool_]
        Which constraints are in that working set.
    move : NDArray[np.float64]
        A move, in scaled variables, that leaves the limits.

    Returns
    -------
    NDArray[np.float64]
        The shortest step that takes to its limit each variable that the move would
        take beyond it and that is within `POINT_TOLERANCE` of it, and keeps where
        they are, to first order, the members of the working set that the model
        follows. A zero step if no such variable stops the move.

    Notes
    -----
    Keeping the members that the model follows keeps the minimized quantity where it
    is, to first order, where the model is stationary: moving the variable alone
    would take the point off a constraint that holds it.
    """
    point = expansion.point
    room = np.where(move > 0.0, 1.0 - point, point)
    is_stopping = (np.abs(move) > room) & (room <= POINT_TOLERANCE)
    free = np.flatnonzero(is_free)
    followed = np.flatnonzero(is_active & solution.is_followed)
    landing = (np.sign(move) * room)[is_stopping]
    rows = np.vstack(
        [np.eye(point.size)[np.ix_(is_stopping, free)], expansion.jacobian[np.ix_(followed, free)]]
    )
    step = np.zeros(point.size)
    step[free] = np.linalg.lstsq(
        rows, np.concatenate([landing, np.zeros(followed.size)]), rcond=None
    )[0]
    step[is_stopping] = landing
    return step


def _closing_step(
    expansion: _Expansion,
    solution: _Solution,
    is_free: NDArray[np.bool_],
    is_active: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Find the step that puts a point on the members of a working set that pull it there.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    solution : _Solution
        The model minimized on the working set.
    is_free : NDArray[np.bool_]
        Which variables the working set lets move.
    is_active : NDArray[np.bool_]
        Which constraints are in the working set.

    Returns
    -------
    NDArray[np.float64]
        The shortest step, in scaled variables, that brings to zero the linearized
        margins of the members that pull the point onto them and keeps the other
        members where they are. Only the members whose gradients are independent
        count, and the limits of the free variables do not. A zero step if no member
        pulls the point.

    Notes
    -----
    A member pulls the point onto it if closing its margin lowers the minimized
    quantity: an inequality that is not yet met with equality and has a clearly
    positive multiplier, or an equality whose margin and multiplier are clearly of
    the same sign. A working set counts as holding with equality from within
    `POINT_TOLERANCE`, but its members need not all be met within that distance of
    one another: where two of them nearly touch, the point where both hold is much
    further than either is. The length of this step tells: a working set whose
    step is longer than `POINT_TOLERANCE` does not describe the point. The limits of
    the free variables are left out because a variable within that tolerance of a
    limit counts as on it.
    """
    _, tolerance = _multiplier_tolerances(expansion, solution)
    side = np.where(expansion.is_equality, np.sign(expansion.margins), 1.0)
    is_pulling = (side * expansion.margins > 0.0) & (side * solution.multipliers > tolerance)
    is_followed = is_active & solution.is_followed
    rise = np.where(is_pulling, -expansion.margins, 0.0)[is_followed]
    free = np.flatnonzero(is_free)
    step = np.zeros(is_free.size)
    if rise.any() and free.size:
        rows = expansion.jacobian[np.ix_(np.flatnonzero(is_followed), free)]
        step[free] = np.linalg.lstsq(rows, rise, rcond=None)[0]
    return step


def _release_groups(member_count: int, is_exhaustive: bool) -> Iterator[int]:
    """List the groups of working-set members to release together.

    Parameters
    ----------
    member_count : int
        Number of members that may be released.
    is_exhaustive : bool
        Whether to list every group, or only none, each member alone, and all.

    Yields
    ------
    int
        One group, as a number whose binary digits say which members it has: first
        the empty group, then the smallest groups first.
    """
    sizes = range(member_count + 1) if is_exhaustive else (0, 1, member_count)
    for size in sizes:
        for members in combinations(range(member_count), size):
            yield sum(1 << member for member in members)


def _subgroups(group: int) -> Iterator[int]:
    """List every group contained in a group of working-set members.

    Parameters
    ----------
    group : int
        A group, as a number whose binary digits say which members it has.

    Yields
    ------
    int
        Each group made of some of those members, from all of them down to none.
    """
    subgroup = group
    while subgroup > 0:
        yield subgroup
        subgroup = (subgroup - 1) & group
    yield 0


def _verifying_candidate(
    candidates: list[_Candidate], records: dict[int, _Record], is_exhaustive: bool
) -> _Candidate | None:
    """Find a working set with which the test of the second-order conditions passes.

    Parameters
    ----------
    candidates : list of _Candidate
        The working sets that are stationary with no wrong sign.
    records : dict[int, _Record]
        What releasing each group showed.
    is_exhaustive : bool
        Whether every group was released, or only none, each member alone, and all.

    Returns
    -------
    _Candidate or None
        The first candidate around which the model has no way down:
        neither with some of its released members held again, nor with some of its
        weakly held members released. Working sets whose multipliers are one choice
        among several are passed over, since each of them shares its directions with a
        smaller set: one whose released members have gradients that depend on those it
        follows, and whose moves along those directions are rescued where the sign of a
        rate says nothing (see `_rescue`). Where not every group was released, only the
        whole working set can qualify, and only if releasing every member leaves the
        model with no move at all. None if no candidate qualifies.
    """
    everything = max(records)
    for candidate in candidates:
        if is_exhaustive:
            around = (
                (candidate.released & ~held_again) | released_more
                for held_again in _subgroups(candidate.released)
                for released_more in _subgroups(candidate.weakly_held)
            )
            has_way_down = any(
                records[group].has_way_down and not records[group].is_ambiguous for group in around
            )
        else:
            has_way_down = (
                candidate.released != 0
                or records[everything].has_move
                or any(record.has_way_down for record in records.values())
            )
        if not has_way_down:
            return candidate
    return None


def _multipliers_of_a_minimum(
    expansion: _Expansion,
    limit_sign: NDArray[np.float64],
    candidates: list[_Candidate],
    verifying: _Candidate | None,
) -> NDArray[np.float64] | None:
    """Find multipliers with which a point that no move leaves passes the test for a minimum.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    limit_sign : NDArray[np.float64]
        For each variable, +1 if it is on its lower limit and -1 otherwise.
    candidates : list of _Candidate
        The working sets that are stationary with no wrong sign.
    verifying : _Candidate or None
        That of `_verifying_candidate`.

    Returns
    -------
    NDArray[np.float64] or None
        Those of the verifying candidate. Where there is none, those of the first candidate
        for which `_multipliers_once_held` has some, whatever the releases showed. None
        if it has for no candidate.
    """
    if verifying is not None:
        return verifying.multipliers
    for candidate in candidates:
        multipliers = _multipliers_once_held(expansion, limit_sign, candidate)
        if multipliers is not None:
            return multipliers
    return None


def _point_below(
    expansion: _Expansion,
    limit_sign: NDArray[np.float64],
    candidate: _Candidate,
    find_lower: _LowerSearch,
) -> NDArray[np.float64] | None:
    """Look for a lower point beside one at which a working set balances the gradient.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    limit_sign : NDArray[np.float64]
        For each variable, +1 if it is on its lower limit and -1 otherwise.
    candidate : _Candidate
        The working set: that with which the test of the second-order conditions passes,
        or any that is stationary with no wrong sign where the test does not pass.
    find_lower : Callable
        Takes the moves of `_falling_moves` with what holds the point, and returns the
        lowest feasible point that it finds along them, or None.

    Returns
    -------
    NDArray[np.float64] or None
        None where `_multipliers_once_held` proves the point by the candidate: no feasible
        point is then lower to second order. Otherwise what `find_lower` gives for the
        moves of `_falling_moves`: a lower point, or None.

    Notes
    -----
    The test passes at some saddles, as issue 101 of the repository lists: where a
    coupling far smaller than the other second derivatives hides a curvature below zero
    or a slope, where a move within `POINT_TOLERANCE` could cancel either through a
    multiplier, and where a bound holds the point clearly only as long as another is
    kept. The proof is stricter, and refuses many minima that the test verifies: it is
    no test to refuse a point by. A point is therefore left only with a lower one in
    hand, and is verified as before where the search finds none.
    """
    if _multipliers_once_held(expansion, limit_sign, candidate) is not None:
        return None
    return find_lower(_falling_moves(expansion, limit_sign, candidate))


def _falling_moves(
    expansion: _Expansion, limit_sign: NDArray[np.float64], candidate: _Candidate
) -> _Descent:
    """Find the moves along which the Lagrangian of a working set falls beyond its errors.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    limit_sign : NDArray[np.float64]
        For each variable, +1 if it is on its lower limit and -1 otherwise.
    candidate : _Candidate
        Limits and constraints that balance the gradient with no wrong sign.

    Returns
    -------
    _Descent
        The moves, from the point ``x`` of `_multipliers_once_held`, or from the given point
        where the steps to ``x`` do not end within `POINT_TOLERANCE` of it, with what holds
        that point. There may be none. With them come the step to where the model is
        least along the directions that curve upward, where it is too short to be a move,
        and those directions with their curvatures (see `_principal_moves`).

    Notes
    -----
    The Lagrangian is that of `_open_lagrangian`, with one difference, in its slope: a
    multiplier of an inequality or a pull on a limit that is negative counts as zero there,
    and what it then leaves of the gradient is a slope as any other. The second derivatives
    are those of `_open_lagrangian` as they are, with every multiplier of the working set.
    The moves are those that `_principal_moves` makes of it, and a trial along one is
    measured with the multipliers and pulls of the descent, which leave out the negative
    ones as well.
    """
    held = _held_point(expansion, candidate)
    if held is None:
        held = (expansion, _solve(expansion, candidate.is_free, candidate.is_active))
    model, solution = held
    free, closing, _ = _open_directions(model, limit_sign, candidate, solution)
    lagrangian = _open_lagrangian(model, limit_sign, candidate, solution, expansion)
    raw = solution.multiplier_map @ model.gradient
    is_wrong = ~expansion.is_equality & (raw < 0.0)
    pull = limit_sign * solution.slope
    is_pulled_inward = ~candidate.is_free & (pull < 0.0)
    # With the wrong signs counted as zero, the gradients of their constraints are left of
    # the slope, and so is what pulls a variable off its limit. `_open_lagrangian` counts
    # such a pull with the error of the slope, where it is none here.
    left = solution.slope + np.where(is_wrong, raw, 0.0) @ model.jacobian
    slope = np.where(candidate.is_free | is_pulled_inward, left, 0.0)[free]
    slope_errors = lagrangian.slope_errors + np.where(is_pulled_inward, pull, 0.0)[free]

    origin = np.clip(model.point, 0.0, 1.0)
    is_free = np.zeros(origin.size, dtype=bool)
    is_free[free] = True
    is_kept = expansion.is_equality.copy()
    is_kept[closing] = True
    principal = _principal_moves(
        origin, free, replace(lagrangian, slope=slope, slope_errors=slope_errors)
    )
    return _Descent(
        origin=origin,
        moves=principal.moves,
        is_free=is_free,
        is_kept=is_kept,
        multipliers=np.where(expansion.is_equality, raw, np.maximum(raw, 0.0)),
        pulls=np.where(candidate.is_free, 0.0, np.maximum(pull, 0.0)),
        solution=solution,
        short_step=principal.short_step,
        upward=principal.upward,
        curvatures=principal.curvatures,
    )


def _principal_moves(
    origin: NDArray[np.float64], free: NDArray[np.intp], lagrangian: _OpenLagrangian
) -> _Principal:
    """Make the moves along the principal directions in which a Lagrangian falls.

    Parameters
    ----------
    origin : NDArray[np.float64]
        The scaled variables that the moves start from, dimensionless, within the limits.
    free : NDArray[np.intp]
        The variables that the derivatives of the Lagrangian are for.
    lagrangian : _OpenLagrangian
        Its derivatives and the open directions.

    Returns
    -------
    _Principal
        The moves, in scaled variables, without those of which the limits leave nothing.
        With them the step to where the model is least along the directions that curve
        upward, where that step is no move, and those directions with their curvatures.

    Notes
    -----
    The moves are along the eigenvectors of the second derivatives among the directions
    that are open:

    - where the curvature is below zero by more than its error, a move each way;
    - where it is no more than eight times its error, and the slope is more than its
      error, a move downhill;
    - where it is more than that, and the slope is more than its error, the step downhill
      to where the model is least along the direction, if that step moves a scaled
      variable by more than `POINT_TOLERANCE`.

    The sum of the steps of the third kind, whether each is a move or not, is the step to
    where the model is least along all the directions that curve upward, since the
    eigenvectors do not couple. Where there are several and their sum moves a scaled
    variable by more than `POINT_TOLERANCE`, it is the first of the moves: taken one
    after another, each step can be taken back by the ordinary step that follows it, and
    the refinement then gains a little with every pair of steps
    (:ref:`the validation record <validation-saddles-verified-as-minima>` has a case).
    Where the sum moves no variable by that much it
    is no move: a step of the refinement counts from that tolerance on, and a point that
    is as near to the least of the model has nothing to gain there but polish, for which
    a right result is not left. Its end is then a point that a lower one has to beat
    (see `_lowest_point`). A slope has this threshold whatever it comes from: what a
    multiplier or a pull of the wrong sign leaves of the gradient is a slope as any other.

    How far a step of the third kind moves a variable is asked of the step as the model
    gives it, without the components that would take a variable on a limit past it and
    before a limit further along cuts its length. Such a component is no movement, since
    the variable stays where it is. A step that a limit cuts short is a move all the same:
    its end puts a variable on its limit, which can open a way down that the point did not
    have.

    A move of the first two kinds has a largest component of the whole range of a
    variable. Every move is cut where it meets a limit, and a variable on a limit moves
    inward or not at all. The errors are those of the terms of the derivatives, as in
    `_largest_fall`, without what the directions are off the constraints: a move is only
    tried, and whether a point along it is lower is for `_lower_point` to find.
    """
    slope, slope_errors = lagrangian.slope, lagrangian.slope_errors
    tangent = lagrangian.tangent
    _, vectors = np.linalg.eigh(tangent.T @ lagrangian.second @ tangent)
    directions = tangent @ vectors
    sizes = np.abs(directions)
    rounding = _rounding_of(2 * directions.shape[0])
    product_errors = lagrangian.second_errors + rounding * np.abs(lagrangian.second)
    curvatures = np.einsum("ji,jk,ki->i", directions, lagrangian.second, directions)
    curvature_errors = np.einsum("ji,jk,ki->i", sizes, product_errors, sizes)
    slopes = directions.T @ slope
    slope_doubts = sizes.T @ (slope_errors + rounding * np.abs(slope))
    is_downward = curvatures < -curvature_errors
    is_upward = curvatures > 8.0 * curvature_errors
    is_sloping = ~is_downward & (np.abs(slopes) > slope_doubts)
    is_to_the_least = is_upward & is_sloping
    to_the_least = np.abs(slopes) / np.where(is_upward, curvatures, 1.0)
    whole = np.zeros((origin.size, directions.shape[1]))
    whole[free] = directions
    steps = np.where(is_to_the_least, -np.sign(slopes) * to_the_least, 0.0)
    together = _within_limits(origin, whole @ steps, 1.0)

    is_together_long = _is_a_move(_inward(origin, whole @ steps))
    moves = [together] if np.count_nonzero(steps) > 1 and is_together_long else []
    for index in np.flatnonzero(is_downward | is_sloping):
        direction = whole[:, index]
        ways = (1.0, -1.0) if is_downward[index] else (-float(np.sign(slopes[index])),)
        length = float(to_the_least[index]) if is_upward[index] else None
        found = [_within_limits(origin, way * direction, length) for way in ways]
        is_long = not is_upward[index] or _is_a_move(_inward(origin, direction * steps[index]))
        moves += found if is_long else []
    return _Principal(
        moves=[move for move in moves if move.any()],
        short_step=np.zeros(origin.size) if is_together_long else together,
        upward=whole[:, is_upward],
        curvatures=curvatures[is_upward],
    )


def _is_a_move(step: NDArray[np.float64]) -> bool:
    """Tell whether a step moves a scaled variable by more than `POINT_TOLERANCE`.

    Parameters
    ----------
    step : NDArray[np.float64]
        The step, in scaled variables.

    Returns
    -------
    bool
        Whether its largest component is more than the tolerance from which a step of
        the refinement counts as one that gets somewhere.
    """
    return bool(np.max(np.abs(step), initial=0.0) > POINT_TOLERANCE)


def _within_limits(
    point: NDArray[np.float64], direction: NDArray[np.float64], length: float | None
) -> NDArray[np.float64]:
    """Make a move of a direction that takes no variable past a limit.

    Parameters
    ----------
    point : NDArray[np.float64]
        The scaled variables at the start of the move, dimensionless, each between 0 and 1.
    direction : NDArray[np.float64]
        The direction, in scaled variables.
    length : float or None
        How many times the direction the move is, or None for a move whose largest
        component is 1, the whole range of a variable.

    Returns
    -------
    NDArray[np.float64]
        The move, without the components that would take a variable on a limit past it,
        and cut where another variable meets a limit. Zeros if nothing is left of it.
    """
    inward = _inward(point, direction)
    longest = float(np.max(np.abs(inward), initial=0.0))
    if longest == 0.0:
        return inward
    move = inward / longest if length is None else inward * length
    return np.asarray(move * _limit_fraction(point, move), dtype=np.float64)


def _inward(point: NDArray[np.float64], direction: NDArray[np.float64]) -> NDArray[np.float64]:
    """Take from a direction what would take a variable on a limit past it.

    Parameters
    ----------
    point : NDArray[np.float64]
        The scaled variables, dimensionless, each between 0 and 1.
    direction : NDArray[np.float64]
        The direction, in scaled variables.

    Returns
    -------
    NDArray[np.float64]
        The direction, with zero for each variable that is on a limit and that the
        direction would take beyond it.
    """
    is_outward = ((point <= 0.0) & (direction < 0.0)) | ((point >= 1.0) & (direction > 0.0))
    return np.where(is_outward, 0.0, direction)


def _multipliers_once_held(
    expansion: _Expansion, limit_sign: NDArray[np.float64], candidate: _Candidate
) -> NDArray[np.float64] | None:
    """Find the multipliers of a minimum, whichever of the bounds that hold it weakly do.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    limit_sign : NDArray[np.float64]
        For each variable, +1 if it is on its lower limit and -1 otherwise.
    candidate : _Candidate
        Limits and constraints that balance the gradient with no wrong sign.

    Returns
    -------
    NDArray[np.float64] or None
        The multipliers at the point ``x`` beside the given one where the model of the
        problem is stationary on the candidate and meets every constraint that has a
        multiplier. None unless ``x`` is within `POINT_TOLERANCE`, no multiplier of an
        inequality and no pull on a limit is negative there, the Lagrangian is stationary
        along what the candidate leaves open (see `_has_slope`), and it cannot fall, by more
        than the rounding error of the value, along any direction that is open once every
        limit and inequality whose multiplier is not clearly positive is released (see
        `_may_fall`). What the margins are off zero at ``x``, times their multipliers, counts
        with that fall. Where rounding errors leave the answer open, it is None. A constraint
        whose gradient depends on the others, as far as can be told, closes no direction.

    Notes
    -----
    For a cost and margins that are quadratic, the cost at ``y`` less that at ``x`` is the
    sum of the multipliers times the margins at ``y``, plus the pulls times how far the
    variables are from their limits, plus ``(y - x) L (y - x) / 2`` with ``L`` the second
    derivatives of the Lagrangian. Where ``y`` is feasible the first two sums are not
    negative, and neither is the last, but for rounding, along the directions that what
    clearly holds the point leaves open: no feasible point along them is lower than ``x``, at
    any distance. For any other problem this holds to second order. Where the Lagrangian
    curves upward along all of them ``x`` is a minimum by the sufficient conditions of [1]_,
    since the directions that those ask about are among them whichever of the small
    multipliers is zero. A level direction passes if the errors of its curvature and slope
    leave no larger fall. They grow with the number of variables and of level directions that
    the second derivatives mix: section 13.7 of ``docs/validation.md`` has from how many on a
    minimum is not verified for them.

    Releasing a weakly held member takes its multiplier to be zero, and with it the
    curvature that a curved constraint gives the Lagrangian. The ways down that the model
    then has may be none of the problem. `_verifying_candidate` cannot tell, and does not
    verify a point beside such a way down although every move along it was refused.

    References
    ----------
    .. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006), Theorem 12.6. DOI 10.1007/978-0-387-40065-5
    """
    held = _held_point(expansion, candidate)
    if held is None:
        return None
    # Everything is asked at ``x`` itself, with the multipliers there: those of the solution
    # are for the point that its last step, however short, leads to.
    model, solution = held
    multipliers = solution.multiplier_map @ model.gradient
    has_negative_multiplier = np.any(multipliers[~model.is_equality] < 0.0)
    has_negative_pull = np.any(~candidate.is_free & (limit_sign * solution.slope < 0.0))
    if has_negative_multiplier or has_negative_pull:
        return None
    if _has_slope(model, candidate.is_free, solution):
        return None
    lagrangian = _open_lagrangian(model, limit_sign, candidate, solution, expansion)
    unmet = float(np.abs(multipliers) @ np.abs(model.margins))
    negligible = _CURVATURE_NOISE * (abs(model.value) + model.value_terms) - unmet
    return None if _may_fall(lagrangian, negligible) else multipliers


def _rounding_of(term_count: int) -> float:
    """Bound the rounding error of a sum of products, over the sum of their magnitudes.

    Parameters
    ----------
    term_count : int
        How many products are added.

    Returns
    -------
    float
        One rounding error, which is half of `_EPSILON`, for each product [1]_, and two more:
        for its factors, or for a division and a subtraction after the sum.

    References
    ----------
    .. [1] N. J. Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM
       (2002), section 3.1. DOI 10.1137/1.9780898718027
    """
    return 0.5 * (term_count + 2.0) * _EPSILON


def _open_lagrangian(
    expansion: _Expansion,
    limit_sign: NDArray[np.float64],
    candidate: _Candidate,
    solution: _Solution,
    origin: _Expansion,
) -> _OpenLagrangian:
    """Take the derivatives of the Lagrangian of a point along what clearly holds it leaves open.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    limit_sign : NDArray[np.float64]
        For each variable, +1 if it is on its lower limit and -1 otherwise.
    candidate : _Candidate
        The working set that holds the point, with no negative pull on a limit.
    solution : _Solution
        The model minimized on it.
    origin : _Expansion
        The problem at the point from which `_moved_model` took the model to this one in one
        move, or ``expansion`` itself where it was not moved.

    Returns
    -------
    _OpenLagrangian
        Its gradient and its second derivatives for the variables that may move once the
        limits that hold weakly are released, with their errors. The gradient along a
        variable on such a limit is zero: it pulls the variable against the limit, or not at
        all. Its error is what rounding can leave of it the other way. The errors of the
        first derivatives are those of their terms before the move: the derivatives at the
        origin, and the second derivatives times the magnitudes of the variables there and
        times the move. The move may cancel them, and leaves their rounding errors.
    """
    free, closing, tangent = _open_directions(expansion, limit_sign, candidate, solution)
    constraint_count = expansion.margins.size
    sizes = np.abs(solution.multiplier_map @ expansion.gradient)
    reach = origin.magnitude + np.abs(expansion.point - origin.point)
    gradient_terms = np.abs(origin.jacobian) + np.abs(expansion.margins_hessian) @ reach
    slope_terms = np.abs(origin.gradient) + np.abs(expansion.hessian) @ reach
    # A row of the variables, one term of each constraint, and the move to the point.
    of_one_gradient = _rounding_of(expansion.point.size + constraint_count + 1)
    slope_errors = of_one_gradient * (slope_terms + sizes @ gradient_terms)
    pull = np.where(candidate.is_free, 0.0, limit_sign * solution.slope)
    second_terms = np.abs(expansion.hessian) + np.einsum(
        "i,ijk->jk", sizes, np.abs(expansion.margins_hessian)
    )
    return _OpenLagrangian(
        slope=np.where(candidate.is_free, solution.slope, 0.0)[free],
        slope_errors=np.maximum(slope_errors - pull, 0.0)[free],
        second=solution.hessian[np.ix_(free, free)],
        second_errors=_rounding_of(constraint_count) * second_terms[np.ix_(free, free)],
        gradients=expansion.jacobian[np.ix_(closing, free)],
        gradient_errors=of_one_gradient * gradient_terms[np.ix_(closing, free)],
        tangent=tangent,
    )


def _held_point(
    expansion: _Expansion, candidate: _Candidate
) -> tuple[_Expansion, _Solution] | None:
    """Take the model of a problem to where a working set is stationary and met.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    candidate : _Candidate
        The working set.

    Returns
    -------
    tuple[_Expansion, _Solution] or None
        The model where the steps to the point at which it is stationary on the working set
        and meets every constraint that has a multiplier have come to an end, and its
        solution there. None if they do not, or not within `POINT_TOLERANCE` of the given
        point. Whether a slope is left there is for `_has_slope` to say.
    """
    free = np.flatnonzero(candidate.is_free)
    model = expansion
    for _ in range(_SETTLING_STEPS + 1):
        solution = _solve(model, candidate.is_free, candidate.is_active)
        step = solution.step.copy()
        met = np.flatnonzero(solution.is_followed)
        gradients = model.jacobian[np.ix_(met, free)]
        # Each gradient is taken in its own unit: beside a much larger one it would count
        # as zero, and its constraint would not be met.
        sizes = np.max(np.abs(gradients), axis=1, initial=0.0)
        step[free] += np.linalg.lstsq(
            gradients / sizes[:, None], -model.margins[met] / sizes, rcond=None
        )[0]
        held, model = model, _moved_model(model, step)
    is_there = _length(step) <= ACTIVE_TOLERANCE
    is_near = _length(held.point - expansion.point) <= POINT_TOLERANCE
    if not (is_there and is_near):
        return None
    # In one move from the point given, so that the rounding errors of several do not add up.
    model = _moved_model(expansion, held.point - expansion.point)
    return model, _solve(model, candidate.is_free, candidate.is_active)


def _open_directions(
    expansion: _Expansion,
    limit_sign: NDArray[np.float64],
    candidate: _Candidate,
    solution: _Solution,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """Find the directions that what clearly holds a point leaves open.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    limit_sign : NDArray[np.float64]
        For each variable, +1 if it is on its lower limit and -1 otherwise.
    candidate : _Candidate
        The working set that holds the point.
    solution : _Solution
        The model minimized on it.

    Returns
    -------
    free : NDArray[np.intp]
        The variables that no limit of the set holds with a clearly positive multiplier.
    closing : NDArray[np.intp]
        The equalities of the set and its inequalities with a clearly positive multiplier,
        without those whose gradient for those variables depends on the others.
    tangent : NDArray[np.float64]
        Orthonormal directions in those variables, one per column, that leave those
        constraints unchanged to first order. There are as many as there are variables
        less constraints, so that every such direction is a combination of them.
    """
    limits, constraints = _is_weakly_held(expansion, limit_sign, solution)
    free = np.flatnonzero(candidate.is_free | limits)
    kept = np.flatnonzero(candidate.is_active & ~constraints)
    return (free, *_unchanging_directions(expansion, kept, free))


def _unchanging_directions(
    expansion: _Expansion, kept: NDArray[np.intp], free: NDArray[np.intp]
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Find the directions that leave constraints unchanged to first order.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    kept : NDArray[np.intp]
        The constraints.
    free : NDArray[np.intp]
        The variables that may move.

    Returns
    -------
    independent : NDArray[np.intp]
        Those of the constraints whose gradients for those variables are independent.
    tangent : NDArray[np.float64]
        Orthonormal directions in those variables, one per column, that span all that
        leaves the constraints unchanged.
    """
    gradients, bends, scales = _gradient_rows(expansion, kept, free)
    orthogonal, _, order, rank = _factor_gradients(
        gradients / scales[:, None], bends / scales[:, None], expansion.is_equality[kept]
    )
    return kept[order[:rank]], orthogonal[:, rank:]


def _may_fall(lagrangian: _OpenLagrangian, negligible: float) -> bool:
    """Tell whether a Lagrangian may fall along a direction that is open.

    Parameters
    ----------
    lagrangian : _OpenLagrangian
        Its derivatives and the open directions.
    negligible : float
        The fall that counts as none, in units of the minimized quantity over its scale.

    Returns
    -------
    bool
        False only if no combination of the open directions can lower it by more than that
        within the range of the variables, whatever the rounding errors are. True where it
        falls, by its slope or by its curvature, and where those errors leave it open.

    Notes
    -----
    It is measured along the eigenvectors of its second derivatives among the open
    directions. They are orthonormal combinations of those and as many, so that every open
    direction ``d`` is a combination of them, in which each has the share ``w_i @ d``: at most
    the sum of the magnitudes of its components where those of ``d`` are at most 1. The point
    may be past a limit by `POINT_TOLERANCE`, and the components of ``d`` larger by that.
    """
    tangent = lagrangian.tangent
    _, vectors = np.linalg.eigh(tangent.T @ lagrangian.second @ tangent)
    directions = tangent @ vectors
    reach = (1.0 + POINT_TOLERANCE) * np.sum(np.abs(directions), axis=0)
    return _largest_fall(lagrangian, directions, reach, negligible) > negligible


def _largest_fall(
    lagrangian: _OpenLagrangian,
    directions: NDArray[np.float64],
    reach: NDArray[np.float64],
    negligible: float,
) -> float:
    """Bound how far a Lagrangian can fall along what is open.

    Parameters
    ----------
    lagrangian : _OpenLagrangian
        Its derivatives and the open directions.
    directions : NDArray[np.float64]
        Independent combinations of the open directions, one per column, as many as those.
        They are orthonormal, unless what they are off the constraints is rounding alone.
    reach : NDArray[np.float64]
        The largest share that each of them has in an open direction whose components are
        at most 1, which is how far a variable can move between its limits.
    negligible : float
        A direction along which the curvature changes the Lagrangian by less than this
        counts among the level ones.

    Returns
    -------
    float
        No step along an open direction with components of at most 1 lowers the Lagrangian
        by more than this. Infinity where the errors leave no bound.

    Notes
    -----
    Every open direction is ``sum_i c_i w_i`` over the directions ``w_i`` given, with the
    share ``c_i`` at most ``reach[i]``. With ``r`` the gradient of the Lagrangian and ``L`` its
    second derivatives, a step along it changes the Lagrangian by
    ``sum_i c_i (r @ w_i) + sum_ij c_i c_j (w_i @ L @ w_j) / 2``. All of those products are
    measured, those of two different directions too, each with the most that it can be off:
    the errors of the derivatives, the rounding errors of the products [1]_, and what comes of
    the directions being off the constraints.

    A direction ``w_i`` that has the products ``J w_i`` with the gradients of the constraints
    is off an open one by the shortest ``e_i`` with ``J (w_i + e_i) = 0``, whose length is at
    most that of ``J w_i`` over the least singular value of ``J``. The directions ``w_i + e_i``
    are the open ones in the place of the ``w_i``. As ``e_i`` is across them, the shares of
    an open ``d`` in them are ``(I - G)^-1 W' d``, with ``G_ij = e_i @ e_j`` and ``W' d`` its
    shares in the ``w_i``: larger by at most ``|e_i| |e| |d| / (1 - |e|**2)``, with ``|e|**2``
    the sum of the squares of those lengths and ``|d|`` at most the square root of the number
    of variables. Where the errors of ``J`` are as large as its least singular value, or
    ``|e|`` is 1 or more, there is no bound.

    The directions that curve upward beyond doubt are taken in the unit of their own
    curvature, which is then 1. Less the errors and the products with the others of them,
    ``left`` of it remains, and where that is above zero for each, they carry ``left_i
    c_i**2 / 2``. What opposes it, ``|c_i|`` times the slope ``s_i`` along it and its products
    ``e_il`` with the level directions, takes at most ``(s_i + sum_l e_il reach_l)**2 /
    (2 left_i)`` more than that, whatever ``c_i`` is. The level directions lose at most
    ``reach_l s_l``, and among themselves half of the sum of the products of their reach and
    the sizes of their curvatures below zero and of their errors. The bound is the sum of
    these.

    References
    ----------
    .. [1] N. J. Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM
       (2002), section 3.5. DOI 10.1137/1.9780898718027
    """
    slope, second, sizes = lagrangian.slope, lagrangian.second, np.abs(directions)
    rounding = _rounding_of(2 * directions.shape[0])
    scales = np.max(np.abs(lagrangian.gradients), axis=1, initial=0.0, keepdims=True)
    gradients = lagrangian.gradients / scales
    gradient_errors = lagrangian.gradient_errors / scales + rounding * np.abs(gradients)
    off = np.zeros(directions.shape[1])
    if gradients.size > 0:
        least = np.min(np.linalg.svd(gradients, compute_uv=False)) - np.linalg.norm(gradient_errors)
        if least <= 0.0:
            return float("inf")
        of_the_products = np.abs(gradients @ directions) + gradient_errors @ sizes
        off = np.linalg.norm(of_the_products, axis=0) / least
    spread = float(np.linalg.norm(off))
    if spread >= 1.0:
        return float("inf")
    longest = (1.0 + POINT_TOLERANCE) * np.sqrt(directions.shape[0])
    reach = reach + off * spread * longest / (1.0 - spread**2)

    second_sizes = np.abs(second) + lagrangian.second_errors
    product_errors = lagrangian.second_errors + rounding * np.abs(second)
    turned = np.sum(np.abs(second @ directions) + product_errors @ sizes, axis=0)
    errors = sizes.T @ product_errors @ sizes
    errors += np.outer(off, turned) + np.outer(turned, off)
    errors += np.outer(off, off) * np.sum(second_sizes)
    products = directions.T @ second @ directions
    own, own_errors = np.diag(products), np.diag(errors)
    slope_errors = lagrangian.slope_errors + rounding * np.abs(slope)
    slopes = np.abs(directions.T @ slope) + sizes.T @ slope_errors
    slopes += off * np.sum(np.abs(slope) + slope_errors)

    is_upward = (own > 8.0 * own_errors) & (own * reach**2 > negligible)
    units = np.where(is_upward, 1.0 / np.sqrt(np.where(is_upward, own, 1.0)), 1.0)
    losses = (np.abs(products) + errors) * np.outer(units, units)
    np.fill_diagonal(
        losses, np.where(is_upward, own_errors * units**2, np.maximum(own_errors - own, 0.0))
    )
    left = 1.0 - np.sum(losses[np.ix_(is_upward, is_upward)], axis=1)
    if np.any(left <= 0.0):
        return float("inf")
    of_level = reach[~is_upward]
    opposed = (slopes * units)[is_upward] + losses[np.ix_(is_upward, ~is_upward)] @ of_level
    among_level = of_level @ losses[np.ix_(~is_upward, ~is_upward)] @ of_level
    return float(
        slopes[~is_upward] @ of_level + 0.5 * among_level + 0.5 * np.sum(opposed**2 / left)
    )


def _moved_model(expansion: _Expansion, step: NDArray[np.float64]) -> _Expansion:
    """Expand the quadratic model of a problem at another point.

    Parameters
    ----------
    expansion : _Expansion
        The problem at a point.
    step : NDArray[np.float64]
        The step from there to the other point, in scaled variables.

    Returns
    -------
    _Expansion
        The value, the margins and their first derivatives as the second derivatives
        carry them to the other point. The second derivatives and the sums of the
        magnitudes of terms are those of the first point.
    """
    turned = expansion.hessian @ step
    bent = expansion.margins_hessian @ step
    return replace(
        expansion,
        point=expansion.point + step,
        value=expansion.value + float(expansion.gradient @ step + 0.5 * step @ turned),
        gradient=expansion.gradient + turned,
        margins=expansion.margins + expansion.jacobian @ step + 0.5 * bent @ step,
        jacobian=expansion.jacobian + bent,
    )


def _has_slope(expansion: _Expansion, is_free: NDArray[np.bool_], solution: _Solution) -> bool:
    """Tell whether a point is off the stationary point of the Lagrangian on a working set.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    is_free : NDArray[np.bool_]
        Which variables the working set lets move.
    solution : _Solution
        The model minimized on the working set.

    Returns
    -------
    bool
        Whether the gradient of the Lagrangian at the point has a component that is more
        than the rounding error of its terms along one of the principal directions of its
        curvature. Along one that curves upward the component may be larger, as long as a
        step of `ACTIVE_TOLERANCE` takes it off.

    Notes
    -----
    It is asked of the gradient itself, along orthonormal directions that span all that the
    working set leaves open, so that no component of it goes untested. `_tangent_moves`
    counts a slope as none where a move of the point within tolerance could cancel it, and
    makes a move of a larger one. What the rounding error allows may still be a fall that
    counts, beside a variable with a large curvature: that is for `_may_fall` to say.
    """
    free = np.flatnonzero(is_free)
    _, tangent = _unchanging_directions(expansion, np.flatnonzero(solution.is_followed), free)
    curvatures, vectors = np.linalg.eigh(tangent.T @ solution.hessian[np.ix_(free, free)] @ tangent)
    directions = tangent @ vectors
    # `_solve` leaves a slope below `_SLOPE_NOISE` along each of its own directions. Several
    # of those add up along another one, for which the wider of the two noises is taken.
    terms = (
        np.abs(solution.hessian) @ expansion.magnitude
        + np.abs(expansion.gradient)
        + np.abs(solution.multipliers) @ np.abs(expansion.jacobian)
    )
    noise = _CURVATURE_NOISE * (np.abs(directions).T @ terms[free])
    slopes = np.abs(directions.T @ solution.slope[free])
    return bool(np.any(slopes > noise + ACTIVE_TOLERANCE * np.maximum(curvatures, 0.0)))


class _Ranges(NamedTuple):
    """How far each multiplier of a point can go, and the multipliers that are reported."""

    multipliers: NDArray[np.float64]
    """One multiplier for each constraint, for the scaled problem."""
    ends: NDArray[np.float64]
    """The smallest and the largest multiplier of each constraint, one row for each."""


def _multiplier_ranges(
    expansion: _Expansion, multipliers: NDArray[np.float64], working: _WorkingSet | None = None
) -> _Ranges:
    """Find how far each multiplier of a verified point can go with the gradient still balanced.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    multipliers : NDArray[np.float64]
        The multipliers that the point was verified with, one for each constraint.
    working : _WorkingSet, optional
        The working set of the point, where it is at hand. It is found from
        ``expansion`` otherwise.

    Returns
    -------
    _Ranges
        For each constraint, in one row, the smallest and the largest value of its
        multiplier among the sets of multipliers that balance the gradient of the
        minimized quantity at the point. Both are the multiplier given where it is
        the only one. An end is infinite where nothing bounds the multiplier on that
        side, and ``nan`` where it is not resolved: where the search does not
        resolve it (see `_furthest`), and for every constraint of the working set
        where the gradients cannot be told apart or from combinations of one
        another, the multipliers given do not balance the gradient, or a set of
        conditions cannot be solved in its units, and the
        program of balance has no point or is not asked for the ends, and where
        gradients that count as independent depend on one another to the letter and
        that program has no point or is not asked for the ends (see the notes). With them,
        the multipliers to report: those given, or, where the ends are those of the
        program of balance and the multipliers given are not of a point of it, those
        of the point of it that is nearest to them (see `_nearest_multipliers`).

    Notes
    -----
    The limits the variables are on and the constraints of the working set balance the
    gradient: on the free variables it is the sum of the gradients of those
    constraints, each times its multiplier, and on a variable held by a limit what
    is left of it, the pull on that limit, must point into the limit [1]_. The
    multiplier of an inequality must not be negative. Where the gradients of the
    working set, taken for the free variables, are independent, one set of multipliers
    does that. Where one of them depends on the others, its multiplier may rise by
    any amount while those of the others fall by that amount times its coefficients,
    and the balance on the free variables is kept. The two signs bound those amounts,
    and each end of the range of a multiplier is the largest value of a linear function
    of them under linear conditions (see `_furthest`), sought within the tolerance of
    that multiplier. The lower end of an inequality is zero where the search gives it
    as zero within `_END_ACCURACY` of how far the multiplier falls.

    Which gradients depend on the others is told in two steps. The refinement follows
    the gradients that are independent as far as can be told within `POINT_TOLERANCE`
    (see `_factor_gradients`), with every variable as it is. Each gradient that it
    does not follow is then tested with every variable in its own unit (see
    `_dependence`), which finds its coefficients too. A gradient that is
    independent of the ones followed along variables that they hardly depend on is
    one that the first step takes for dependent and the second does not. It joins
    the ones followed. Where the second step cannot tell the gradients followed
    apart, or whether a gradient is a combination of the others, the ranges are
    those of the program of balance (see `_program_ranges`), which takes every
    derivative as it is and asks nothing of a factorization.

    The second step and the search for the ends solve sets of conditions, each in
    units of its own. Where the rates of a set are very far apart, one of them can be
    not finite in those units, and the set cannot be solved in them (see `_scaling`).
    Neither goes on without such a set, and the ranges are those of the program of
    balance as well
    (:ref:`the validation record <validation-one-definition-of-balanced>` has ends
    that were wrong numbers when the search went on without one).

    The ranges of the search are measured from the multipliers given, and they are
    found so only where those balance the gradient as far as the point is known (see
    `_balances`). Otherwise they are not multipliers of the point, as those that the
    refinement returns need not be where the variables are in units very far apart,
    and the ranges are those of the program of balance as well. Where a gradient
    joined the ones followed, the multipliers given were found without it, and they
    must balance the gradient for every free variable to rounding. Every end of a
    constraint of the working set is ``nan`` where that program has no point, or is
    not asked for the ends (see `_are_ends_asked`).

    Gradients that the first step takes for independent can be combinations of one
    another to the letter, where rounding leaves a pivot just above its tolerance.
    That is asked in rational arithmetic (see `_exact_rank`), where the program of
    balance is asked (see `_is_asked`). Each multiplier is then one among others, and
    the ranges are those of that program, ``nan`` where it has no point or is not asked
    for the ends (see `_are_ends_asked`): a range of the multiplier given alone would
    say that it is the only one. Where the program is not asked, the rank is not asked
    either, and each range is the multiplier given.

    Every rate of those programs goes to the search with how far it may be from the
    number given (see `_range_programs`). One that comes from a solve in floating
    point and is no larger than that counts as zero: a coefficient of one gradient
    along another that is the rounding of the solve, and a change of the pull on a
    limit whose terms cancel as far as they are known. Each condition is taken at
    its own scale (see `_furthest`), and one with such a rate would bound, at some
    very large value, a multiplier that nothing bounds. Where a gradient is a
    combination of the others to the letter, its rates are found in rational
    arithmetic, and one of them counts as zero only where a single rounding of the
    gradients could make it of nothing, or only if it is zero where the gradients
    give it along more variables than it takes.

    Ends that are closer together than twice the tolerance within which a multiplier
    is known are both given as the multiplier itself. For a member whose gradient the
    refinement follows, that is the tolerance of `_multiplier_tolerances`. A member
    it does not follow has none of its own. Where its gradient depends on the others,
    it is given the smallest change of its multiplier that moves a followed
    multiplier, or the pull on a limit, by the tolerance of that one (see
    `_carried_tolerances`). Where its gradient does not, its tolerance is zero.

    References
    ----------
    .. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006), Theorem 12.1. DOI 10.1007/978-0-387-40065-5
    """
    working = _working_set(expansion) if working is None else working
    ranges = np.stack([multipliers, multipliers], axis=1)
    free = np.flatnonzero(working.is_free)
    active = np.flatnonzero(working.is_active)
    gradients, bends, scales = _gradient_rows(expansion, active, free)
    _, _, order, rank = _factor_gradients(
        gradients / scales[:, None], bends / scales[:, None], expansion.is_equality[active]
    )
    if rank == active.size:
        # Gradients that rounding keeps apart can still be combinations of one another to
        # the letter, and each multiplier is then one among others.
        is_asked = _is_asked(expansion, working)
        if not is_asked or _exact_rank(_fractions(gradients)) == rank:
            return _Ranges(multipliers, ranges)
        return _program_ranges(expansion, working, multipliers)
    # Where the rates of a set of conditions are very far apart, so are the units that it is
    # solved in, and a rate can be not finite in them. The flags that NumPy raises on the way
    # to such a set are no warnings of the result: they are ignored from here on, where the
    # dependence of the gradients and the ends are found from sets of conditions. The set
    # itself cannot be solved (see `_scaling`): the ranges are then those of the program of
    # balance.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        try:
            dependence = _dependence((gradients, bends, scales), order[:rank], order[rank:])
            if dependence is None or not _balances(
                expansion, working, multipliers, dependence.is_as_followed
            ):
                return _program_ranges(expansion, working, multipliers)

            programs = _range_programs(expansion, working, multipliers, dependence, scales)
            doubts = programs.condition_doubts
            shared = _SharedWork()
            for shift, shift_doubts, constraint, tolerance in zip(
                programs.shifts, programs.shift_doubts, active, programs.tolerances, strict=True
            ):
                ends = programs.conditions, programs.room, tolerance, (shift_doubts, doubts), shared
                fall = _furthest(-shift, *ends)
                rise = _furthest(shift, *ends)
                # A fall or a rise that is not resolved is not a number, and no comparison
                # with it holds: the ends are then given apart, with the one not resolved.
                if not fall + rise <= 2.0 * tolerance:
                    lowest = multipliers[constraint] - fall
                    # The multiplier of an inequality falls by no more than itself: its own
                    # condition says so. A fall that is the multiplier within the accuracy of
                    # the search leaves a lower end of zero.
                    if not expansion.is_equality[constraint] and lowest <= _END_ACCURACY * fall:
                        lowest = 0.0
                    ranges[constraint] = lowest, multipliers[constraint] + rise
        except _RateNotFiniteError:
            return _program_ranges(expansion, working, multipliers)
    return _Ranges(multipliers, ranges)


def _balances(
    expansion: _Expansion,
    working: _WorkingSet,
    multipliers: NDArray[np.float64],
    is_as_followed: bool,
) -> bool:
    """Tell whether given multipliers balance the gradient at a point as far as it is known.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.
    multipliers : NDArray[np.float64]
        One multiplier for each constraint.
    is_as_followed : bool
        Whether the multipliers were found with every independent gradient of the
        working set (see `_dependence`).

    Returns
    -------
    bool
        Whether what the multipliers leave of the gradient of the minimized quantity,
        the pull, is nothing along every free variable and does not point away from
        the limit of a variable that is on one, within what is allowed below.

    Notes
    -----
    The pull along a variable is the component of the gradient less the sum of the
    components of the gradients of the constraints, each times its multiplier [1]_.
    At a point that is within `POINT_TOLERANCE` of the optimum it is allowed to be
    off by what a move of twice that tolerance changes it by with the multipliers as
    they are, which is no more than that move times the sum of the magnitudes of
    the second derivatives of the minimized quantity and of the constraints, each
    constraint times the magnitude of its multiplier, plus `_END_ACCURACY` of the
    magnitudes of the terms of the pull: the ends of the ranges are measured from
    the multipliers and are sought no closer than that.

    A move of the point changes the multipliers too, and on a variable that a limit
    holds they change the pull. Such a pull is allowed besides the tolerance that
    the model of the whole working set gives it (see `_multiplier_tolerances`).

    This asks more than the refinement does in three cases, in which the ranges of
    a point that it verifies are not found from the multipliers given, and are those
    of the program of balance (see `_program_ranges`; section 13.6 of
    ``docs/validation.md`` has counts). The refinement can verify a point with the
    model of what is left of
    the working set once a limit is released, and that model can give another limit
    a larger tolerance than the model of the whole set does. `refine` reports as
    zero the multiplier of an inequality that its model has below zero within its
    tolerance: the multipliers tested here are the ones reported, which then leave,
    along a free variable, what that multiplier balanced. And a multiplier that is
    zero can come out of the model as a rounding above zero, which is reported as
    it is: along a variable that nothing else acts on and that nothing curves, it
    is all of the pull, and a part in a million of the terms does not cover it.

    Where the multipliers were found without a gradient that is independent of the
    others, they are the ones of the point only if that gradient has no part in the
    balance, and the pull along a free variable is then allowed `_SLOPE_NOISE` of
    the magnitudes of its terms and no more.

    References
    ----------
    .. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006), Theorem 12.1. DOI 10.1007/978-0-387-40065-5
    """
    pull = expansion.gradient - multipliers @ expansion.jacobian
    terms = np.abs(expansion.gradient) + np.abs(multipliers) @ np.abs(expansion.jacobian)
    bends = np.sum(np.abs(expansion.hessian), axis=1) + np.abs(multipliers) @ np.sum(
        np.abs(expansion.margins_hessian), axis=2
    )
    astray = np.where(working.is_free, np.abs(pull), -working.limit_sign * pull)
    allowed = 2.0 * POINT_TOLERANCE * bends + _END_ACCURACY * terms
    limit_tolerances, _ = _multiplier_tolerances(expansion, working.base)
    allowed = np.where(working.is_free, allowed, allowed + limit_tolerances)
    if not is_as_followed:
        allowed = np.where(working.is_free, _SLOPE_NOISE * terms, allowed)
    return bool(np.all(astray <= allowed))


def _exact_rank(rows: NDArray[np.object_]) -> int:
    """Count the rows of rationals that are no combination of the others, without rounding.

    Parameters
    ----------
    rows : NDArray[np.object_]
        A `fractions.Fraction` for each entry, one row for each vector.

    Returns
    -------
    int
        The rank of the rows, by elimination in rational arithmetic.
    """
    left = [list(row) for row in rows.tolist()]
    rank = 0
    for column in range(rows.shape[1]):
        pivot = next((row for row in range(rank, len(left)) if left[row][column] != 0), None)
        if pivot is None:
            continue
        left[rank], left[pivot] = left[pivot], left[rank]
        for row in range(rank + 1, len(left)):
            factor = left[row][column] / left[rank][column]
            left[row] = [
                entry - factor * pivoted
                for entry, pivoted in zip(left[row], left[rank], strict=True)
            ]
        rank += 1
    return rank


def _program_ranges(
    expansion: _Expansion, working: _WorkingSet, multipliers: NDArray[np.float64]
) -> _Ranges:
    """Find the ranges of the multipliers of a point from its program of balance.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.
    multipliers : NDArray[np.float64]
        One multiplier for each constraint.

    Returns
    -------
    _Ranges
        For each constraint, in one row, the smallest and the largest value of its
        multiplier over the program of `_balance_program`, with every pull allowed the
        rounding of its own terms (see `_balanced_ranges`). The move of the program
        widens each range by what a move of `POINT_TOLERANCE` changes the multiplier by.
        Every end of a constraint of the working set is ``nan`` where the program has no
        point, and where the program is not asked for the ends (see `_are_ends_asked`).
        A constraint outside the working set has the multiplier given at both ends. With
        them, the multipliers to report: those of `_nearest_multipliers` where the ends
        are those of the program, and those given otherwise.
    """
    ranges = np.stack([multipliers, multipliers], axis=1)
    active = np.flatnonzero(working.is_active)
    balance = None
    if _are_ends_asked(expansion, working):
        balance = _balance_program(expansion, working, multipliers, False)
    found = None if balance is None else _balanced_ranges(balance, multipliers.size)
    if balance is None or found is None:
        ranges[active] = np.nan
        return _Ranges(multipliers, ranges)
    ranges[active] = found[active]
    return _Ranges(_nearest_multipliers(balance, multipliers), ranges)


class _Balance(NamedTuple):
    """The conditions under which multipliers balance the gradient beside a point."""

    rates: list[list[Fraction]]
    """One row for each condition: its rate for the multiplier of each constraint of the
    working set, then for the move of each free variable. The last two for each free variable
    are those that bound its move."""
    room: list[Fraction]
    """The most that the quantity of each condition may be."""
    active: NDArray[np.intp]
    """The constraints of the working set, whose multipliers are the first unknowns."""
    free: NDArray[np.intp]
    """The free variables, whose moves are the last unknowns."""


def _row_with(entries: dict[int, int], count: int) -> list[Fraction]:
    """Give a row of rationals that is zero but for a few entries.

    Parameters
    ----------
    entries : dict of int to int
        The value of each entry that is not zero, by its place in the row.
    count : int
        The number of entries of the row.

    Returns
    -------
    list of Fraction
        The row.
    """
    return [Fraction(entries.get(place, 0)) for place in range(count)]


def _balance_program(
    expansion: _Expansion,
    working: _WorkingSet,
    multipliers: NDArray[np.float64],
    is_value_counted: bool,
) -> _Balance:
    """Set up the program of the multipliers that balance the gradient beside a point.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.
    multipliers : NDArray[np.float64]
        One multiplier for each constraint, with which the second derivatives of the
        Lagrangian are taken.
    is_value_counted : bool
        Whether a pull may also be off by what the minimized quantity cannot show (see the
        notes).

    Returns
    -------
    _Balance
        The conditions on the multipliers ``m`` of the working set and on a move ``d`` of
        the free variables, in rationals with the derivatives as they are:

        - no variable moves by more than `POINT_TOLERANCE`, or past a limit;
        - no multiplier of an inequality is negative;
        - the pull ``g + L d - J^T m`` is nothing along a free variable, and points
          into the limit of a variable that is on one, each within what the notes allow.

        Here ``g`` and ``J`` are the gradients of the minimized quantity and of the
        constraints at the point, and ``L`` the second derivatives of the Lagrangian there
        with the multipliers given.

    Notes
    -----
    A point is balanced if some point within the tolerance of it has multipliers of the
    right signs that balance the gradient there, which is the first-order condition of a
    minimum ([1]_, Theorem 12.1) asked beside the point. The move is to a point that need
    not meet the constraints, and it leaves the variables on their limits there. To first
    order in the move the conditions are linear in the multipliers and the move together.
    They hold where a move of `POINT_TOLERANCE` does not change the second derivatives,
    and the second derivatives of the constraints count with the multipliers given and
    not with the unknown ones.

    A pull is allowed `_CURVATURE_NOISE` of the sum of the magnitudes of its terms, with
    the second derivatives times `POINT_TOLERANCE` among them. Where the value is counted
    it is allowed, if that is more, the same of the minimized quantity and of its terms:
    over the whole range of a variable, a slope below that changes the quantity by less
    than it is known to. No rate of the program comes from a factorization.

    References
    ----------
    .. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006), Theorem 12.1. DOI 10.1007/978-0-387-40065-5
    """
    active = np.flatnonzero(working.is_active)
    free = np.flatnonzero(working.is_free)
    lagrangian = expansion.hessian - np.einsum("i,ijk->jk", multipliers, expansion.margins_hessian)
    jacobian = expansion.jacobian[active]
    terms = (
        np.abs(expansion.gradient)
        + np.abs(multipliers[active]) @ np.abs(jacobian)
        + POINT_TOLERANCE * np.sum(np.abs(lagrangian[:, free]), axis=1)
    )
    allowed = _CURVATURE_NOISE * terms
    if is_value_counted:
        known = _CURVATURE_NOISE * (abs(expansion.value) + expansion.value_terms)
        allowed = np.maximum(allowed, known)
    # Along each variable: the pull as rates of the unknowns, and what the gradient has of it.
    pulls = _fractions(np.hstack([-jacobian.T, lagrangian[:, free]]))
    gradient, slack = _fractions(expansion.gradient), _fractions(allowed)
    count = active.size + free.size
    rates: list[list[Fraction]] = []
    room: list[Fraction] = []
    for variable in range(expansion.point.size):
        # A pull on a limit points into it: only one sign of it is bounded.
        signs = (1, -1) if working.is_free[variable] else (-int(working.limit_sign[variable]),)
        for sign in signs:
            rates.append((sign * pulls[variable]).tolist())
            room.append(slack[variable] - sign * gradient[variable])
    for inequality in np.flatnonzero(~expansion.is_equality[active]).tolist():
        rates.append(_row_with({inequality: -1}, count))
        room.append(Fraction(0))
    reach = np.minimum(
        POINT_TOLERANCE, np.stack([expansion.point[free], 1.0 - expansion.point[free]])
    )
    for place, (down, up) in enumerate(_fractions(reach).T.tolist(), start=active.size):
        rates += [_row_with({place: 1}, count), _row_with({place: -1}, count)]
        room += [up, down]
    return _Balance(rates, room, active, free)


def _is_asked(expansion: _Expansion, working: _WorkingSet) -> bool:
    """Tell whether the program of balance of a working set is asked in rational arithmetic.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.

    Returns
    -------
    bool
        Whether the program of `_balance_program` has no more than
        `_PROGRAM_UNKNOWN_LIMIT` unknowns and no more than `_PROGRAM_CONDITION_LIMIT`
        conditions, and the working set does not give another curvature for other
        multipliers (see `_has_other_curvature`).

    Notes
    -----
    The time of rational arithmetic grows quickly with the size of the program, and the
    limits are sizes so that a result is the same on every machine. The sizes are counted
    without the program being set up: one unknown for each constraint of the working set
    and for each free variable, and four conditions for each free variable, two for its
    pull and two for its move, one for each variable on a limit and one for each inequality
    of the working set. Where other multipliers give another curvature, the second
    derivatives of the program depend on its unknowns, and it is not the linear program
    that is solved.
    """
    free_count = int(np.count_nonzero(working.is_free))
    active_count = int(np.count_nonzero(working.is_active))
    inequality_count = int(np.count_nonzero(working.is_active & ~expansion.is_equality))
    condition_count = 4 * free_count + (working.is_free.size - free_count) + inequality_count
    return (
        active_count + free_count <= _PROGRAM_UNKNOWN_LIMIT
        and condition_count <= _PROGRAM_CONDITION_LIMIT
        and not working.base.is_ambiguous
    )


def _are_ends_asked(expansion: _Expansion, working: _WorkingSet) -> bool:
    """Tell whether the ends of the multipliers are asked of the program of balance.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.

    Returns
    -------
    bool
        Whether the program is asked (see `_is_asked`) and no constraint of the working
        set has a second derivative along a free variable.

    Notes
    -----
    The program takes the second derivatives of the Lagrangian with the multipliers given.
    Where a constraint of the working set curves along a free variable, another multiplier
    of it changes the pull by that curvature times the move, which is of first order in the
    move as the rest of the program is. The ends over the program then depend on which
    multipliers were given, and need not be those over the points within the tolerance:
    with a curvature of 1e4 they can be 1e4 times too narrow
    (:ref:`the validation record <validation-one-definition-of-balanced>` has the case).
    Whether a point is balanced is asked of such a program all the same (see
    `_missing_move`): a point is not refused for the answer.
    """
    free = np.flatnonzero(working.is_free)
    curved = expansion.margins_hessian[working.is_active][:, :, free]
    return _is_asked(expansion, working) and not np.any(curved)


def _is_met(balance: _Balance, multipliers: NDArray[np.float64], move: NDArray[np.float64]) -> bool:
    """Tell whether given multipliers and a given move meet a program of balance.

    Parameters
    ----------
    balance : _Balance
        The program (see `_balance_program`).
    multipliers : NDArray[np.float64]
        One multiplier for each constraint of the problem.
    move : NDArray[np.float64]
        A move of the point, in scaled variables.

    Returns
    -------
    bool
        Whether the multipliers of the working set, with the move of the free variables,
        meet every condition of the program, in rational arithmetic.
    """
    unknowns = _fractions(
        np.concatenate([multipliers[balance.active], move[balance.free]])
    ).tolist()
    return all(
        sum(rate * unknown for rate, unknown in zip(row, unknowns, strict=True)) <= bound
        for row, bound in zip(balance.rates, balance.room, strict=True)
    )


def _balancing_step(
    expansion: _Expansion, balance: _Balance, multipliers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Find the move with which given multipliers come nearest to balancing the gradient.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    balance : _Balance
        The program of balance of the point (see `_balance_program`).
    multipliers : NDArray[np.float64]
        One multiplier for each constraint.

    Returns
    -------
    NDArray[np.float64]
        The move of the free variables, in scaled variables and zero for the others, for
        which the pull ``g + L d - J^T m`` along the free variables is least in the sum of
        its squares, and of those the shortest. It is found in floating point, and is a
        move to try the conditions of the program with, which decide (see `_is_met`).
    """
    free, active = balance.free, balance.active
    step = np.zeros(expansion.point.size)
    if free.size:
        lagrangian = expansion.hessian - np.einsum(
            "i,ijk->jk", multipliers, expansion.margins_hessian
        )
        left = multipliers[active] @ expansion.jacobian[active][:, free] - expansion.gradient[free]
        step[free] = np.linalg.lstsq(lagrangian[np.ix_(free, free)], left, rcond=None)[0]
    return step


def _nearest_multipliers(
    balance: _Balance, multipliers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Give the multipliers of the point of a program of balance nearest to given ones.

    Parameters
    ----------
    balance : _Balance
        The program (see `_balance_program`), which has a point and at least one
        multiplier.
    multipliers : NDArray[np.float64]
        One multiplier for each constraint.

    Returns
    -------
    NDArray[np.float64]
        The multipliers of a point of the program for which the largest difference from
        the multipliers given, over the constraints of the working set, is the least that
        any point of the program has: the multipliers given, to the last digit, where they
        are those of a point of it. Where several points are that near, they are those of
        the one that the solve ends at, and a multiplier that need not differ from the
        one given can differ by up to that least. One beyond the floats is given as the
        largest float. A constraint outside the working set keeps its multiplier.

    Notes
    -----
    The largest difference is one more unknown of the program: no multiplier differs from
    the one given by more than it, and `_exact_largest` makes it least. Multipliers that
    are not of a point of the program do not balance the gradient within the tolerance of
    the point, and are no derivatives of the minimum: those nearest to them that do are
    reported in their place.
    """
    count = len(balance.rates[0])
    given = _fractions(multipliers[balance.active]).tolist()
    rates = [[*row, Fraction(0)] for row in balance.rates]
    room = list(balance.room)
    for place, multiplier in enumerate(given):
        for sign in (1, -1):
            rates.append(_row_with({place: sign, count: -1}, count + 1))
            room.append(sign * multiplier)
    nearest = _exact_largest(_row_with({count: -1}, count + 1), rates, room)
    found = multipliers.copy()
    # The program has a point, so that there is a nearest one.
    kept = given if nearest is None else nearest.point[: balance.active.size]
    found[balance.active] = _floats(np.array(kept, dtype=np.object_))
    return found


def _least_move(balance: _Balance, point: NDArray[np.float64]) -> NDArray[np.float64]:
    """Find the shortest move with which a program of balance has a point.

    Parameters
    ----------
    balance : _Balance
        The program (see `_balance_program`).
    point : NDArray[np.float64]
        The point of the program, in scaled variables.

    Returns
    -------
    NDArray[np.float64]
        The move of the point, zero for the variables that are not free, with which some
        multipliers meet the conditions of the program other than those that bound the
        move, and whose largest component is the least that any such move has. It stays
        within the limits. Zero for every variable where no move does that.

    Notes
    -----
    The reach of the move is one more unknown of the program: no component of the move is
    larger than it, and `_exact_largest` makes it least.
    """
    count = len(balance.rates[0])
    kept = len(balance.rates) - 2 * balance.free.size
    rates = [[*row, Fraction(0)] for row in balance.rates[:kept]]
    room = balance.room[:kept]
    to_limits = _fractions(np.stack([1.0 - point[balance.free], point[balance.free]], axis=1))
    for place, (up, down) in enumerate(to_limits.tolist(), start=balance.active.size):
        for sign, to_limit in ((1, up), (-1, down)):
            rates.append(_row_with({place: sign, count: -1}, count + 1))
            room.append(Fraction(0))
            rates.append(_row_with({place: sign}, count + 1))
            room.append(to_limit)
    least = _exact_largest(_row_with({count: -1}, count + 1), rates, room)
    move = np.zeros(point.size)
    if least is not None:
        move[balance.free] = [float(part) for part in least.point[balance.active.size : count]]
    return move


def _missing_move(
    expansion: _Expansion, working: _WorkingSet, multipliers: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Find the move that a verified point lacks to be balanced.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.
    multipliers : NDArray[np.float64]
        The multipliers that the point is verified with, one for each constraint.

    Returns
    -------
    NDArray[np.float64] or None
        None where the program is not asked (see `_is_asked`): nothing is then known of
        the balance of the point. None where the point is balanced: where the multipliers
        given, with the move that they ask for (see `_balancing_step`), meet the program of
        `_balance_program`, in which a pull may also be off by what the minimized quantity
        cannot show, or where that program has a point. The program has the second
        derivatives of the constraints with the multipliers given, also where a
        constraint of the working set curves (see `_are_ends_asked`). Otherwise the move
        of `_least_move`, which is longer than `POINT_TOLERANCE` along some variable, or
        zero where there is none.

    Notes
    -----
    The first check solves no program: it solves once by least squares in floating point
    for the move, and passes once over the conditions. The second is the solve of
    `_exact_largest`, whose time grows quickly with the size. Neither is made where the
    program is not asked, since nothing would follow from the first alone: a point is not
    refused for what it lacks.
    """
    if not _is_asked(expansion, working):
        return None
    balance = _balance_program(expansion, working, multipliers, True)
    if _is_met(balance, multipliers, _balancing_step(expansion, balance, multipliers)):
        return None
    nothing = [Fraction(0)] * len(balance.rates[0])
    if _exact_largest(nothing, balance.rates, balance.room) is not None:
        return None
    return _least_move(balance, expansion.point)


def _reported(expansion: _Expansion, assessment: _Assessment) -> _Ranges:
    """Give the multipliers of the point that the refinement ends at, with their ranges.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    assessment : _Assessment
        What the test says of the point, with its working set where it verified it.

    Returns
    -------
    _Ranges
        Where the point is not verified, the multipliers of the assessment, with zero for
        every end. Where it is verified and balanced, what `_multiplier_ranges` gives.
        Where it is verified and not balanced (see `_missing_move`), no multipliers are
        those of a minimum within the tolerance of the point: the multipliers are those
        of the assessment, every end of a constraint of its working set is ``nan``, and a
        constraint outside it has its multiplier at both ends.
    """
    multipliers = assessment.multipliers
    if assessment.message != MESSAGE_VERIFIED:
        return _Ranges(multipliers, np.zeros((expansion.margins.size, 2)))
    if assessment.is_balanced:
        return _multiplier_ranges(expansion, multipliers, assessment.working)
    working = _working_set(expansion) if assessment.working is None else assessment.working
    ranges = np.stack([multipliers, multipliers], axis=1)
    ranges[working.is_active] = np.nan
    return _Ranges(multipliers, ranges)


def _balanced_ranges(balance: _Balance, constraint_count: int) -> NDArray[np.float64] | None:
    """Find how far each multiplier goes over the points of a program of balance.

    Parameters
    ----------
    balance : _Balance
        The program (see `_balance_program`), with at least one unknown.
    constraint_count : int
        The number of constraints of the problem.

    Returns
    -------
    NDArray[np.float64] or None
        For each constraint, in one row, the smallest and the largest value of its
        multiplier over the program, each the float nearest to the rational that
        `_exact_largest` finds, the largest float for one beyond it, and infinite where
        nothing bounds the multiplier on that side. Both are zero for a constraint outside
        the working set. None where the program has no point.
    """
    count = len(balance.rates[0])
    if _exact_largest([Fraction(0)] * count, balance.rates, balance.room) is None:
        return None
    ranges = np.zeros((constraint_count, 2))
    for place, constraint in enumerate(balance.active):
        for side, sign in enumerate((-1, 1)):
            end = _exact_largest(_row_with({place: sign}, count), balance.rates, balance.room)
            # The program has a point, so that each end is a value or has none.
            value = None if end is None else end.value
            reached = np.inf if value is None else _floats(np.array([value], dtype=np.object_))[0]
            ranges[constraint, side] = sign * reached
    # An end of zero is given without a sign.
    return ranges + 0.0


class _Dependence(NamedTuple):
    """Which gradients of a working set are combinations of the others, and of which."""

    independent: NDArray[np.intp]
    """The gradients that are not, by their place in the working set."""
    dependent: NDArray[np.intp]
    """The gradients that are."""
    coefficients: NDArray[np.float64]
    """One column for each dependent gradient: what it is of each independent one,
    each gradient over its scale."""
    doubts: NDArray[np.float64]
    """How far each coefficient may be from the number given."""
    letters: NDArray[np.object_]
    """The coefficients as rationals, with the gradients as they are, in the columns of
    the gradients that are combinations of the others to the letter."""
    is_to_the_letter: NDArray[np.bool_]
    """Which dependent gradients are combinations of the others to the letter."""
    has_spare: NDArray[np.bool_]
    """Which dependent gradients were tested along more free variables that an
    independent gradient depends on than there were independent gradients: with as
    many, every gradient is a combination to the letter."""
    is_as_followed: bool
    """Whether the independent gradients are the ones that the refinement follows."""


def _dependence(
    rows: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    followed: NDArray[np.intp],
    unfollowed: NDArray[np.intp],
) -> _Dependence | None:
    """Tell, with every variable in its own unit, which gradients are combinations of the others.

    Parameters
    ----------
    rows : tuple of NDArray[np.float64]
        For each constraint of the working set, in one row, its gradient for the
        free variables. Then, for each of those components, how much it can change
        per unit move of the point. Then the scale of each gradient.
    followed : NDArray[np.intp]
        The gradients that the refinement follows, which count as independent of
        one another.
    unfollowed : NDArray[np.intp]
        The other gradients.

    Returns
    -------
    _Dependence or None
        The gradients that are combinations of the others, with their coefficients.
        None where floating point cannot solve for the coefficients of one of them,
        because the gradients it is to be a combination of cannot be told apart, and
        where it cannot be told whether one of them is a combination of the others.

    Raises
    ------
    _RateNotFiniteError
        Where a component of one of the gradients that another is to be a combination
        of is not finite in the units that the coefficients are solved in (see
        `_scaling`).

    Notes
    -----
    Each gradient that is not followed is taken in turn, with the coefficients that
    bring the independent gradients nearest to it and their doubts (see
    `_combination`), each gradient over its scale. It is a combination of them where
    it is one to the letter (see `_shares_to_the_letter`), or where for every free
    variable the sum misses its component by no more than what the components are
    known within, each times the magnitude of its coefficient:

    - `_SHARE_NOISE` of the component;
    - what the second derivatives can change the component by over a move of twice
      `POINT_TOLERANCE`, the distance within which two constraints that touch count
      as dependent (see `_distinct_count`).

    A coefficient that is no larger than its doubt is left out of that sum, as it is
    left out of the programs (see `_range_programs`): one that is zero comes out of
    the solve as its rounding, which times a component in a far larger unit is no
    rounding of the sum.

    The gradient is independent of the others where the sum with every coefficient
    misses a component by more than that plus, for each independent gradient, the
    magnitude of its component times the doubt of its coefficient: no coefficients
    within their doubts then give it. It joins the independent gradients, and the
    gradients after it are tested against it too. Between the two it cannot be told
    whether the gradient is a combination of the others, as with a gradient that
    is a little off the plane of two that are nearly parallel.

    Where a gradient is a combination to the letter, as one given twice is, or the
    sum of two others, its coefficients are the rational ones, which no rounding of
    a solve has moved. Their doubts are still those of the solve in floating point,
    what `_SHARE_NOISE` of every component does to them. With as many independent
    gradients as free variables that they depend on, every gradient is a combination
    of them to the letter, which says nothing of where it comes from: whether there
    were more such variables than that is kept beside the coefficients (see
    `_range_programs`). A variable that no independent gradient depends on says
    nothing of a combination of them.
    """
    gradients, bends, scales = rows
    scaled = gradients / scales[:, None]
    reaches = 2.0 * POINT_TOLERANCE * bends / scales[:, None]
    independent = followed.tolist()
    dependent: list[int] = []
    has_spare: list[bool] = []
    columns = []
    for member in unfollowed.tolist():
        combination = _combination(
            scaled[independent], reaches[independent], scaled[member], reaches[member]
        )
        if combination is None:
            return None
        found, found_doubts, is_combination = combination
        letter = (
            _shares_to_the_letter(gradients[independent], gradients[member])
            if independent
            else None
        )
        if letter is not None:
            found = _floats(letter) * scales[independent] / scales[member]
            is_combination = True
        if is_combination is None:
            return None
        if not is_combination:
            independent.append(member)
        else:
            dependent.append(member)
            felt_count = int(np.count_nonzero(np.any(gradients[independent] != 0.0, axis=0)))
            has_spare.append(len(independent) < felt_count)
            columns.append((found, found_doubts, letter))
    shape = len(independent), len(dependent)
    coefficients, doubts = np.zeros(shape), np.zeros(shape)
    letters = _fractions(np.zeros(shape))
    for column, (found, found_doubts, letter) in enumerate(columns):
        coefficients[: found.size, column] = found
        doubts[: found.size, column] = found_doubts
        if letter is not None:
            letters[: found.size, column] = letter
    return _Dependence(
        np.array(independent, dtype=np.intp),
        np.array(dependent, dtype=np.intp),
        coefficients,
        doubts,
        letters,
        np.array([letter is not None for _, _, letter in columns], dtype=np.bool_),
        np.array(has_spare, dtype=np.bool_),
        len(independent) == followed.size,
    )


def _combination(
    rows: NDArray[np.float64],
    row_reaches: NDArray[np.float64],
    gradient: NDArray[np.float64],
    reaches: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool | None] | None:
    """Find the coefficients with which some gradients come nearest to giving another.

    Parameters
    ----------
    rows : NDArray[np.float64]
        One row per gradient, for the free variables.
    row_reaches : NDArray[np.float64]
        For each component of ``rows``, how much the second derivatives can change it
        over the move within which two constraints that touch count as dependent.
    gradient : NDArray[np.float64]
        The gradient to give.
    reaches : NDArray[np.float64]
        The same for each component of ``gradient``.

    Returns
    -------
    tuple or None
        The coefficient of each row, its doubt, and whether the gradient is a
        combination of the rows (see `_dependence`): true where the coefficients that
        are larger than their doubts give it within what its components and theirs
        are known within, false where no coefficients within their doubts do, and
        None where that cannot be told. The coefficients are empty with no rows. The
        whole is None where floating point cannot solve for them, because it cannot
        tell the rows apart.

    Raises
    ------
    _RateNotFiniteError
        Where a component of ``rows`` is not finite in the units that the coefficients
        are solved in (see `_scaling`).

    Notes
    -----
    The coefficients are the shares with which the rows give the gradient for every
    free variable, found as the search finds the shares of a set of conditions (see
    `_solved_in_floats`): by least squares with each variable in the unit of what its
    sum may miss, which is `_SHARE_NOISE` of the magnitudes of its terms plus what
    the second derivatives can change them by. A variable along which every
    gradient is small then counts as much as the others, and one along which the
    gradients are not well known counts for less.

    The doubt of a coefficient is what a change of every component by `_SHARE_NOISE`
    of itself does to it to first order. It does not hold what the second
    derivatives could change: a constraint given twice has the coefficient 1
    wherever the point is.
    """
    coefficients, doubts = np.zeros(rows.shape[0]), np.zeros(rows.shape[0])
    if rows.shape[0] > 0:
        rates = rows.T[None]
        known = _SHARE_NOISE * np.abs(rates), _SHARE_NOISE * np.abs(gradient)
        allowed = known[0] + row_reaches.T[None], known[1] + reaches
        first = _first_scaling(rates)
        solved, is_solved = _solved_in_floats(first, rates, gradient, known, allowed)
        if not is_solved[0]:
            return None
        coefficients = solved.shares[0] / solved.condition_scales[0]
        doubts = solved.doubts[0] / solved.condition_scales[0]
    kept = np.where(np.abs(coefficients) > doubts, coefficients, 0.0)
    sizes = np.abs(kept)
    known_within = _SHARE_NOISE * (np.abs(gradient) + sizes @ np.abs(rows))
    bent = reaches + sizes @ row_reaches
    if np.all(np.abs(gradient - kept @ rows) <= known_within + bent):
        return coefficients, doubts, True
    left = np.abs(gradient - coefficients @ rows)
    if np.all(left <= known_within + bent + doubts @ np.abs(rows)):
        return coefficients, doubts, None
    return coefficients, doubts, False


def _shares_to_the_letter(
    rates: NDArray[np.float64], gains: NDArray[np.float64]
) -> NDArray[np.object_] | None:
    """Find the shares with which independent conditions give a function to the letter.

    Parameters
    ----------
    rates : NDArray[np.float64]
        One row for each condition: the rate at which each unknown raises its
        quantity. The rows are independent.
    gains : NDArray[np.float64]
        The rate at which each unknown raises the function.

    Returns
    -------
    NDArray[np.object_] or None
        The shares, as rationals, for which the rates of the conditions, each times
        its share, add up to the gains for every unknown, with the numbers taken as
        the exact rationals that they are. None where there are none.

    Notes
    -----
    The unknowns are eliminated one condition at a time, each from the first of the
    sums left in which its condition has a rate, and what is left of the gains of
    the other sums must then be nothing. Rates that depend on one another to the
    letter give no shares.
    """
    condition_count = rates.shape[0]
    work = _fractions(np.column_stack([rates.T, gains]))
    for column in range(condition_count):
        pivots = np.flatnonzero(work[column:, column] != 0)
        if pivots.size == 0:
            return None
        pivot = column + int(pivots[0])
        work[[column, pivot]] = work[[pivot, column]]
        work[column] = work[column] / work[column, column]
        is_other = np.arange(work.shape[0]) != column
        work[is_other] = work[is_other] - np.outer(work[is_other, column], work[column])
    if np.any(work[condition_count:, -1] != 0):
        return None
    shares: NDArray[np.object_] = work[:condition_count, -1]
    return shares


class _RangePrograms(NamedTuple):
    """The linear programs whose values are the ends of the ranges of the multipliers."""

    shifts: NDArray[np.float64]
    """For each constraint of the working set, how each unknown raises its multiplier."""
    shift_doubts: NDArray[np.float64]
    """How far each of those rates may be from the number given."""
    conditions: NDArray[np.float64]
    """One row for each condition: the rate at which each unknown raises a quantity."""
    condition_doubts: NDArray[np.float64]
    """How far each of those rates may be from the number given."""
    room: NDArray[np.float64]
    """The most by which each of those quantities may rise."""
    tolerances: NDArray[np.float64]
    """For each constraint of the working set, the tolerance its multiplier is known within."""


def _range_programs(
    expansion: _Expansion,
    working: _WorkingSet,
    multipliers: NDArray[np.float64],
    dependence: _Dependence,
    scales: NDArray[np.float64],
) -> _RangePrograms:
    """Write the linear programs whose values are the ends of the ranges of the multipliers.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    working : _WorkingSet
        The working set of the point.
    multipliers : NDArray[np.float64]
        The multipliers that the point was verified with, one for each constraint.
    dependence : _Dependence
        Which gradients of the working set are combinations of the others, each
        gradient over its scale.
    scales : NDArray[np.float64]
        The scale of the gradient of each constraint of the working set.

    Returns
    -------
    _RangePrograms
        The programs, with one unknown for each dependent gradient: the rise of its
        multiplier times the scale of its gradient.

    Notes
    -----
    The multiplier of an inequality may fall by no more than itself, and the pull on
    a limit, which falls as the multipliers rise, by no more than itself: those are
    the conditions, and how far each quantity is from its bound is its room.

    Each rate comes with a doubt, which the search takes into its own (see
    `_solved_in_floats`). The doubt of a change of a multiplier is that of the
    coefficient it is (see `_dependence`). The change of the pull on a limit is the
    sum of the changes of the multipliers, each times the component of its gradient
    along the variable. Its doubt is `_SHARE_NOISE` of the magnitudes of those
    terms, plus what the doubts of the changes of the multipliers do to it. Where
    the terms cancel, that is far more than `_SHARE_NOISE` of the sum.

    A rate that is no larger than its doubt is given as zero, with that doubt, where
    it comes from a solve in floating point: it is then the rounding of that solve.
    Where the gradient is a combination of the others to the letter, its
    coefficients and the changes of the pulls are found in rational arithmetic, and
    such a rate is zero only where it is no larger than `_ROUNDING_SHARE` of its
    doubt, which one rounding of each number it comes from could make of nothing.
    Between that and its doubt it goes to the search as it is: whether its condition
    bounds anything is then not known, and the search says so. A coefficient that
    the gradients give along more free variables that they depend on than there are
    independent gradients is zero only if it is zero: the other variables then show
    that the gradient is made of those gradients, and of how much of each.
    """
    fixed = np.flatnonzero(~working.is_free)
    active = np.flatnonzero(working.is_active)
    independent, dependent = dependence.independent, dependence.dependent
    # One column for each dependent gradient: what a unit rise of its multiplier, with
    # the balance on the free variables kept, does to every multiplier of the set.
    shifts = np.zeros((active.size, dependent.size))
    shift_doubts = np.zeros_like(shifts)
    shifts[independent] = -dependence.coefficients
    shifts[dependent] = np.eye(dependent.size)
    shift_doubts[independent] = dependence.doubts
    # A dependent gradient that has no part along another, as far as its coefficient
    # is known, does not move the multiplier of that one. A coefficient that the
    # gradients give to the letter is not the rounding of a solve: it is nothing
    # where it could be the rounding of the gradients themselves, and only where it is
    # zero if the gradients give it along more variables than it takes.
    nothing = np.where(dependence.is_to_the_letter[None, :], _ROUNDING_SHARE, 1.0)
    is_told = (dependence.is_to_the_letter & dependence.has_spare)[None, :]
    shifts[np.abs(shifts) <= np.where(is_told, 0.0, nothing) * shift_doubts] = 0.0
    shifts /= scales[:, None]
    shift_doubts /= scales[:, None]

    is_inequality = ~expansion.is_equality[active]
    pull = expansion.gradient - multipliers @ expansion.jacobian
    limit_sign = working.limit_sign[fixed]
    held_gradients = expansion.jacobian[np.ix_(active, fixed)]
    pull_rates = held_gradients.T @ shifts
    pull_terms = np.abs(held_gradients).T @ np.abs(shifts)
    pull_doubts = _SHARE_NOISE * pull_terms + np.abs(held_gradients).T @ shift_doubts
    exact_held = _fractions(held_gradients)
    for column in np.flatnonzero(dependence.is_to_the_letter):
        member = dependent[column]
        changes = exact_held[member] - dependence.letters[:, column] @ exact_held[independent]
        pull_rates[:, column] = _floats(changes) / scales[member]
    # A pull that the gradients change by amounts that cancel, as far as they are
    # known, does not change. Where the gradient is a combination to the letter, the
    # change is found to the letter too, and it is nothing only where it could be
    # the rounding of the gradients.
    pull_rates[np.abs(pull_rates) <= nothing * pull_doubts] = 0.0

    limit_tolerances, constraint_tolerances = _multiplier_tolerances(expansion, working.base)
    tolerances = constraint_tolerances[active]
    tolerances[dependent] = _carried_tolerances(
        np.concatenate([tolerances[independent], limit_tolerances[fixed]]),
        np.abs(np.vstack([shifts[independent], pull_rates])),
        1.0 / scales[dependent],
    )
    return _RangePrograms(
        shifts,
        shift_doubts,
        np.vstack([-shifts[is_inequality], limit_sign[:, None] * pull_rates]),
        np.vstack([shift_doubts[is_inequality], pull_doubts]),
        np.maximum(
            np.concatenate([multipliers[active][is_inequality], limit_sign * pull[fixed]]), 0.0
        ),
        tolerances,
    )


def _carried_tolerances(
    known_tolerances: NDArray[np.float64],
    known_rates: NDArray[np.float64],
    own_rates: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Give each multiplier that no gradient fixes the tolerance of what bounds it.

    Parameters
    ----------
    known_tolerances : NDArray[np.float64]
        The tolerance within which each known quantity is known: the multipliers of
        the members whose gradients the factorization follows, then the pulls on the
        limits of the fixed variables.
    known_rates : NDArray[np.float64]
        For each of those quantities, in one row, the size of its change for a unit of
        each unknown, none negative.
    own_rates : NDArray[np.float64]
        For each unknown, the change of the multiplier it stands for.

    Returns
    -------
    NDArray[np.float64]
        For each unknown, the smallest change of its multiplier that changes one of
        the known quantities by the tolerance of that quantity, and zero where it
        changes none of them.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        reaches = np.where(known_rates > 0.0, known_tolerances[:, None] / known_rates, np.inf)
    reach = np.min(reaches, axis=0, initial=np.inf)
    return np.asarray(np.where(np.isfinite(reach), reach * own_rates, 0.0), dtype=np.float64)


@dataclass
class _SharedWork:
    """What the searches for the ends of one problem share: all that the function has no part in.

    The searches have the same conditions, and try the same sets of them.
    """

    scalings: dict[int, "_Scaling"] = field(default_factory=dict)
    """For each size of set, the sets of that size in the units they are first solved in."""
    dependent: set[tuple[int, ...]] = field(default_factory=set)
    """The sets that floating point does not solve whose rates depend on one another to rounding."""
    parts: dict[tuple[int, ...], tuple[list[int], NDArray[np.object_]]] = field(
        default_factory=dict
    )
    """For each other set that it does not solve, the unknowns that it is solved from."""


def _furthest(
    direction: NDArray[np.float64],
    conditions: NDArray[np.float64],
    room: NDArray[np.float64],
    resolution: float = 0.0,
    doubts: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    shared: _SharedWork | None = None,
) -> float:
    """Find the largest value of a linear function under linear conditions.

    Parameters
    ----------
    direction : NDArray[np.float64]
        The rate at which each unknown raises the function.
    conditions : NDArray[np.float64]
        One row for each condition: the rate at which each unknown raises a quantity.
    room : NDArray[np.float64]
        The most by which each of those quantities may rise, none negative.
    resolution : float, default 0.0
        A difference of the value that does not matter, in the unit of the function.
    doubts : tuple of NDArray[np.float64], optional
        How far each rate of ``direction`` and each rate of ``conditions`` may be from
        the number given, in the shapes of those. No rate is taken as known better
        than within `_SHARE_NOISE` of itself, which is the doubt of every rate where
        none are given (see `_least_doubts`).
    shared : _SharedWork, optional
        What the searches with the same conditions found before this one. What this
        one finds is added to it. Without it the search starts anew.

    Returns
    -------
    float
        The largest value that ``direction`` gives over the unknowns that meet every
        condition, and infinity where the conditions do not bound it. It is ``nan``
        where the search does not resolve the value: where it does not find it within
        the larger of ``resolution`` and `_END_ACCURACY` of itself, or cannot tell
        whether anything bounds it, or has more than `_CONDITION_SET_LIMIT` sets of
        conditions to try, or a set among them that would take more than
        `_PART_LIMIT` choices of unknowns to solve in rational arithmetic. A value is
        never below zero.

    Raises
    ------
    _RateNotFiniteError
        Where a set of conditions has a rate that is not finite in the units that it is
        solved in (see `_scaling`).

    Notes
    -----
    Give each condition a share, none negative, such that the rates of the conditions,
    each times its share, add up to ``direction``. The function is then nowhere
    larger than the rooms, each times its share, add up to ([1]_, Proposition 3.1).
    Where no shares do that, the unknowns can move without end along a line that
    raises the function and no quantity (Lemma 9.1), from zero, where no condition is
    broken: the value is infinite. Otherwise take the program whose unknowns are the
    shares and that makes that sum least. Its least sum is reached with shares that
    are zero but on conditions whose rates are independent of one another, at most as
    many as there are unknowns (Lemma 4.4 with Definition 4.1), and its multipliers
    are unknowns that meet every condition and give the function that value
    (Proposition 7.1). So every set of conditions is tried, and the least sum over
    those that have such shares is the value.

    The sets are tried in floating point (see `_solved_sets`), where every rate is
    taken as known within its doubt, and that leaves each share of a set with a
    doubt. A set is then of one of three kinds:

    - its bound is certain where its shares give the function to rounding, whatever
      the doubts of the rates and of the gains, and each is at least as large as its
      doubt. A set of fewer conditions than unknowns bounds a function only if the
      function is made of its conditions, which rates in doubt do not show;
    - it may bound the function where its shares give it within `_RANK_TOLERANCE`
      or within the doubts of its rates and of the gains, or it has as many
      conditions as unknowns, and no share is below zero by more than its doubt. A
      certain set is one of these.
      The bound of such a set is no lower than its rooms times its shares less
      their doubts, where those are not negative;
    - any other set does not bound the function, and neither does one whose rates
      depend on one another to rounding. Such rates are taken to depend on one
      another exactly, as those of a constraint given twice do, and the sets within
      the set then say all that it could.

    The value is the least bound over the certain sets, and the search looks for
    two things that would make it another number. A set that may bound the function
    could bound it lower, by as much as the lowest of those lower ends is below the
    value. And where the set that gives the value has fewer conditions than
    unknowns and gives the function to rounding and not to the letter, other
    conditions could hold a part of the function that rounding hides, which would
    move its bound (see `_highest_with_more`). The value is resolved where the two
    together come to no more than the accuracy, the larger of ``resolution`` and
    `_END_ACCURACY` of the value. With no certain set the value is infinite where no
    set may bound the function, and not resolved where one may.

    These rules are not a proof that a value given as a number is right. Section
    13.6 of ``docs/validation.md`` has the programs on which they were tried, how
    often an end is not resolved, and the three things that the search does not
    see: rates that are not dependent but are within rounding of it, a part of the
    function that rounding has removed altogether, and a rate that is known less
    well than its doubt says, as the rounded difference of far larger terms is
    where it is given no doubt of its own.

    No tolerance of this search is absolute but ``resolution``. A solver of linear
    programs in floating point tells by absolute tolerances which conditions hold,
    and no scaling of a program fits them where one condition is far looser than the
    others (the same section).

    References
    ----------
    .. [1] A. Forsgren and M. H. Wright, "An elementary proof of linear programming
       optimality conditions without using Farkas' lemma", arXiv:1407.1240 (2014).
       DOI 10.48550/arXiv.1407.1240
    """
    if not np.any(direction != 0.0):
        return 0.0
    felt = np.flatnonzero(np.any(conditions != 0.0, axis=1))
    set_sizes = range(1, min(felt.size, direction.size) + 1)
    if sum(comb(felt.size, set_size) for set_size in set_sizes) > _CONDITION_SET_LIMIT:
        return np.nan
    doubts = _least_doubts(direction, conditions, doubts)
    shared = _SharedWork() if shared is None else shared
    least, lowest = np.inf, np.inf
    least_set = felt[:0]
    tried = []
    for set_size in set_sizes:
        chosen = np.array(list(combinations(felt, set_size)))
        solved = _solved_sets(conditions, chosen, direction, doubts, shared)
        if solved is None:
            return np.nan
        weights = room[chosen] / solved.condition_scales
        lows = np.sum(weights * np.maximum(solved.shares - solved.doubts, 0.0), axis=1)
        tops = np.sum(weights * (solved.shares + solved.doubts), axis=1)
        is_certain = solved.adds_up & np.all(solved.shares >= solved.doubts, axis=1)
        is_possible = solved.may_add_up & np.all(solved.shares >= -solved.doubts, axis=1)
        lowest = min(lowest, float(np.min(lows[is_possible], initial=np.inf)))
        bounds = np.where(is_certain, np.sum(weights * solved.shares, axis=1), np.inf)
        if np.min(bounds) < least:
            least, least_set = float(np.min(bounds)), chosen[int(np.argmin(bounds))]
        tried.append((chosen, tops))
    if least == np.inf:
        return np.nan if lowest < np.inf else np.inf
    accuracy = max(_END_ACCURACY * least, resolution)
    highest = _highest_with_more(direction, conditions, least_set, tried)
    if least - lowest + max(highest - least, 0.0) > accuracy:
        return np.nan
    return least


def _highest_with_more(
    direction: NDArray[np.float64],
    conditions: NDArray[np.float64],
    bounding: NDArray[np.intp],
    tried: list[tuple[NDArray[np.intp], NDArray[np.float64]]],
) -> float:
    """Find how high the bound of a set could be once other conditions hold a part of the function.

    Parameters
    ----------
    direction : NDArray[np.float64]
        The rate at which each unknown raises the function.
    conditions : NDArray[np.float64]
        One row for each condition: the rate at which each unknown raises a quantity.
    bounding : NDArray[np.intp]
        The conditions of a set whose shares give the function to rounding.
    tried : list of tuple
        For each size of set, the sets that were tried, one row of conditions each,
        and for each of them the upper end of its bound: its rooms times its shares
        plus their doubts, and zero where it was not solved (see `_solved_sets`).

    Returns
    -------
    float
        The largest of those upper ends over the sets that hold every condition of
        ``bounding`` and at least one more that could hold a part of the function.
        Zero where there is none.

    Notes
    -----
    A set of fewer conditions than unknowns gives a function only if the function is
    made of those conditions, and floating point tells that to rounding alone. A
    part of the function below rounding, made of other conditions, would make the
    set with those conditions the one that bounds it, with the shares of every one
    of its conditions moved. The upper end of the bound of that larger set says how
    far. Where the shares of the set give the function to the letter, which
    `_gives_exactly` tells in rational arithmetic and which a set of as many
    conditions as unknowns always does, the function is taken as it is given and
    nothing is added. A condition that is alone in the larger set to feel an unknown
    holds no part of the function: the set that gives the function does not feel
    that unknown, whose gain is then zero, so that the share of the condition is
    zero, and the larger set without it is another of those tried.
    """
    if _gives_exactly(conditions[bounding], direction):
        return 0.0
    highest = 0.0
    for chosen, tops in tried[bounding.size :]:
        is_member = np.any(chosen[:, :, None] == bounding[None, None, :], axis=2)
        feels = conditions[chosen] != 0.0
        is_alone = feels & (np.sum(feels, axis=1, keepdims=True) == 1)
        has_none = np.any(np.any(is_alone, axis=2) & ~is_member, axis=1)
        is_larger = (np.sum(is_member, axis=1) == bounding.size) & ~has_none
        highest = max(highest, float(np.max(tops[is_larger], initial=0.0)))
    return highest


def _gives_exactly(rates: NDArray[np.float64], gains: NDArray[np.float64]) -> bool:
    """Tell whether some shares of independent conditions give a function to the letter.

    Parameters
    ----------
    rates : NDArray[np.float64]
        One row for each condition: the rate at which each unknown raises its
        quantity. The rows are independent.
    gains : NDArray[np.float64]
        The rate at which each unknown raises the function.

    Returns
    -------
    bool
        Whether there are shares for which the rates of the conditions, each times
        its share, add up to the gains for every unknown, with the numbers taken as
        the exact rationals that they are (see `_shares_to_the_letter`).
    """
    return _shares_to_the_letter(rates, gains) is not None


@dataclass(frozen=True)
class _SolvedSets:
    """The shares of sets of conditions of one size, as floating point finds them.

    Attributes
    ----------
    shares : NDArray[np.float64]
        For each set and each of its conditions, the share of the condition, with the
        condition in the unit of ``condition_scales``, of shape ``(S, C)``. Zero for
        a set that is not solved.
    doubts : NDArray[np.float64]
        For each of those shares, how far the doubts of the rates and of the gains
        leave it from known.
    condition_scales : NDArray[np.float64]
        For each set and each of its conditions, the unit of the condition: its share
        in the unit of its rates is the share here divided by this.
    adds_up : NDArray[np.bool_]
        For each set, whether its shares give the gains to rounding.
    may_add_up : NDArray[np.bool_]
        For each set, whether its shares give the gains for rates that are within
        `_RANK_TOLERANCE` of the ones given, or within their doubts.
    """

    shares: NDArray[np.float64]
    doubts: NDArray[np.float64]
    condition_scales: NDArray[np.float64]
    adds_up: NDArray[np.bool_]
    may_add_up: NDArray[np.bool_]


def _least_doubts(
    direction: NDArray[np.float64],
    conditions: NDArray[np.float64],
    doubts: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Give each rate of a program the doubt that it is taken with.

    Parameters
    ----------
    direction : NDArray[np.float64]
        The rate at which each unknown raises the function.
    conditions : NDArray[np.float64]
        One row for each condition: the rate at which each unknown raises a quantity.
    doubts : tuple of NDArray[np.float64] or None
        How far each rate of ``direction`` and each rate of ``conditions`` may be from
        the number given, in the shapes of those, none negative. None where nothing
        more is known of them than their rounding.

    Returns
    -------
    direction_doubts : NDArray[np.float64]
        For each rate of ``direction``, the larger of its doubt and `_SHARE_NOISE` of
        its magnitude.
    condition_doubts : NDArray[np.float64]
        The same for each rate of ``conditions``.
    """
    least = _SHARE_NOISE * np.abs(direction), _SHARE_NOISE * np.abs(conditions)
    if doubts is None:
        return least
    return np.maximum(doubts[0], least[0]), np.maximum(doubts[1], least[1])


def _solved_sets(
    conditions: NDArray[np.float64],
    chosen: NDArray[np.intp],
    gains: NDArray[np.float64],
    doubts: tuple[NDArray[np.float64], NDArray[np.float64]],
    shared: _SharedWork,
) -> _SolvedSets | None:
    """Find the shares with which sets of conditions of one size give a linear function.

    Parameters
    ----------
    conditions : NDArray[np.float64]
        One row for each condition: the rate at which each unknown raises a quantity.
    chosen : NDArray[np.intp]
        For each set, the conditions in it, of shape ``(S, C)``.
    gains : NDArray[np.float64]
        The rate at which each unknown raises the function, of shape ``(U,)``.
    doubts : tuple of NDArray[np.float64]
        How far each gain and each rate of ``conditions`` may be from the number
        given, in the shapes of those (see `_least_doubts`).
    shared : _SharedWork
        What the searches of the same conditions found of their sets before. What
        this one finds of these sets is added.

    Returns
    -------
    _SolvedSets or None
        The shares of every set, their doubts, and whether they give the gains. None
        where a set would take more than `_PART_LIMIT` choices of unknowns to solve.

    Raises
    ------
    _RateNotFiniteError
        Where a set has a rate that is not finite in the units that it is solved in
        (see `_scaling`).

    Notes
    -----
    The sets are solved in floating point (see `_solved_in_floats`). A set that this
    does not solve is solved in rational arithmetic (see `_steadiest_part` and
    `_exact_shares`) unless its rates depend on one another to rounding, which a set
    does that holds a smaller one whose rates do. Such a set is left with shares of
    zero that give nothing.
    """
    rates = np.swapaxes(conditions[chosen], 1, 2)
    gain_doubts, condition_doubts = doubts
    rate_doubts = np.swapaxes(condition_doubts[chosen], 1, 2)
    set_size = chosen.shape[1]
    if set_size not in shared.scalings:
        shared.scalings[set_size] = _first_scaling(rates)
    first = shared.scalings[set_size]
    known = rate_doubts, gain_doubts
    solved, is_solved = _solved_in_floats(first, rates, gains, known, known)
    for place in np.flatnonzero(~is_solved):
        members = tuple(chosen[place].tolist())
        if not _is_settled(shared, members, rates[place]):
            return None
        if members in shared.parts:
            (
                solved.shares[place],
                solved.doubts[place],
                solved.adds_up[place],
                solved.may_add_up[place],
            ) = _exact_shares(
                rates[place], gains, rate_doubts[place], gain_doubts, shared.parts[members]
            )
            solved.condition_scales[place] = 1.0
    return solved


def _is_settled(shared: _SharedWork, members: tuple[int, ...], rates: NDArray[np.float64]) -> bool:
    """Find in rational arithmetic whether the rates of a set depend on one another.

    Parameters
    ----------
    shared : _SharedWork
        What rational arithmetic found of the sets tried before. What it finds of
        this set is added.
    members : tuple of int
        The conditions of the set.
    rates : NDArray[np.float64]
        For each unknown and each condition of the set, the rate at which the unknown
        raises the quantity of the condition, of shape ``(U, C)``.

    Returns
    -------
    bool
        Whether ``shared`` now says of the set that its rates depend on one another to
        rounding, or how to solve it. It does not where the set would have to be
        solved for the first time and has more than `_PART_LIMIT` choices of as many
        unknowns as conditions. A set that holds a smaller one whose rates depend on
        one another to rounding is not solved: its rates do too.
    """
    if members in shared.dependent or members in shared.parts:
        return True
    if any(smaller in shared.dependent for smaller in combinations(members, len(members) - 1)):
        shared.dependent.add(members)
        return True
    if comb(*rates.shape) > _PART_LIMIT:
        return False
    part = _steadiest_part(rates)
    if part is None:
        shared.dependent.add(members)
    else:
        shared.parts[members] = part
    return True


def _solved_in_floats(
    first: "_Scaling",
    rates: NDArray[np.float64],
    gains: NDArray[np.float64],
    doubts: tuple[NDArray[np.float64], NDArray[np.float64]],
    allowed: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> tuple[_SolvedSets, NDArray[np.bool_]]:
    """Find in floating point the shares with which sets of conditions give a function.

    Parameters
    ----------
    first : _Scaling
        The sets in the units they are first solved in (see `_first_scaling`).
    rates : NDArray[np.float64]
        For each set, each unknown and each condition of the set, the rate at which
        the unknown raises the quantity of the condition, of shape ``(S, U, C)``.
    gains : NDArray[np.float64]
        The rate at which each unknown raises the function, of shape ``(U,)``.
    doubts : tuple of NDArray[np.float64]
        How far each rate and each gain may be from the number given, of shapes
        ``(S, U, C)`` and ``(U,)``.
    allowed : tuple of NDArray[np.float64]
        How far each rate and each gain may be from what it is at a point nearby, in
        the same shapes and no less than ``doubts``. It sets the unit of each
        unknown. The search for an end has no such point: it gives the doubts.

    Returns
    -------
    solved : _SolvedSets
        The shares of every set, their doubts, and whether they give the gains.
    is_solved : NDArray[np.bool_]
        For each set, whether floating point solves it. The shares of a set that it
        does not solve are zero and give nothing.

    Raises
    ------
    _RateNotFiniteError
        Where a set has a rate that is not finite in the units of the second solve
        (see `_scaling`).

    Notes
    -----
    The shares of a set are the ones for which its rates times the shares add up to
    the gains for every unknown, by least squares (see `_least_squares`):

    - the set is first taken in the units of `_first_scaling`. A set whose smallest
      singular value is no more than `_SINGULAR_NOISE` of the largest there is not
      solved;
    - the set is then solved again with every unknown in the unit of what its sum
      is known within, as the first shares give it: what is allowed of each rate
      times the magnitude of its share, and what is allowed of the gain. With
      `_SHARE_NOISE` of each rate and gain allowed, that is the unit of the terms of
      the sum and of the gain. The shares of that second solve are the ones kept
      wherever it can be made. Least squares otherwise gives up a sum of small
      terms for sums of large ones, and a sum that is well known for one that is not.
      Where a rate of a set is not finite in the units of that second solve, the
      function raises, and the first shares are not kept;
    - the shares give the gains to rounding where, for every unknown, the sum misses
      the gain by no more than `_SHARE_NOISE` of the magnitudes of its terms and of
      the gain, whatever the doubts: a set of fewer conditions than unknowns bounds
      a function only if the function is made of its conditions, and a sum that
      misses its gain by less than rates and gains in doubt allow does not show
      that it is. Neither does a gain that is in doubt along an unknown that no
      condition of the set feels. The shares may give the gains where the miss is
      no more than the doubts of the terms and of the gain, the doubt of each rate
      times the magnitude of its share and the doubt of the gain, or no more than
      `_RANK_TOLERANCE` of those magnitudes, and in a set of as many conditions as
      unknowns, which gives any function: what its shares miss is the rounding of
      their solve, and their doubt says how little is known of them. Where the miss
      is a fraction ``f`` of those magnitudes, each rate of that unknown and its
      gain, raised or lowered by ``f`` of itself at the most, close it: the shares
      give the gains for rates and gains within ``f`` of the ones given. With as
      many conditions as unknowns this is the condition of Oettli and Prager, as
      [1]_ gives it in section 10.6;
    - the doubt of the shares is what a change of every rate and gain by its doubt
      does to them to first order. With ``P`` the matrix that gives the shares from
      the gains, the pseudo-inverse of the scaled rates ``R``, a change ``D`` of the
      rates and ``e`` of the gains moves the shares ``y`` by ``P (e - D y)``, which
      is no more, in magnitude, than ``|P|`` times the doubts of the terms of each
      sum and of its gain. The bars take the magnitude of each entry.

    The shares of a set that bounds the function can be found too poorly to count
    where its numbers are very far apart. The search then gives a value that is not
    a number (section 13.6 of ``docs/validation.md`` has counts).

    References
    ----------
    .. [1] S. M. Rump, "Verification methods: Rigorous results using floating-point
       arithmetic", Acta Numerica 19 (2010) 287-449. DOI 10.1017/S096249291000005X
    """
    solve = _least_squares(first, rates, gains)
    is_solved = first.ratio > _SINGULAR_NOISE

    # Over `_SHARE_NOISE`, so that with no more allowed than that of each rate and
    # gain the unit of an unknown is that of its terms, beside the 1 of an unknown
    # that has none.
    leeway = _floors(first, allowed, solve.shares) / _SHARE_NOISE
    weighed_unknowns = first.unknown_scales * np.where(leeway > 0.0, leeway, 1.0)
    largest = np.max(np.abs(rates) / weighed_unknowns[:, :, None], axis=1)
    second = _scaling(rates, weighed_unknowns, np.where(largest > 0.0, largest, 1.0))
    is_weighed = is_solved & (second.ratio > _SINGULAR_NOISE)
    solve = _either(is_weighed, solve, _least_squares(second, rates, gains))
    scaling = _either(is_weighed, first, second)

    floors = _floors(scaling, doubts, solve.shares)
    shares = np.where(is_solved[:, None], solve.shares, 0.0)
    share_doubts = np.where(
        is_solved[:, None], np.einsum("scu,su->sc", np.abs(scaling.inverse), floors), 0.0
    )
    adds_up = is_solved & np.all(solve.missed <= _SHARE_NOISE * solve.sizes, axis=1)
    is_square = rates.shape[1] == rates.shape[2]
    within = np.maximum(_RANK_TOLERANCE * solve.sizes, floors)
    may_add_up = is_solved & (np.all(solve.missed <= within, axis=1) | is_square)
    solved = _SolvedSets(shares, share_doubts, scaling.condition_scales, adds_up, may_add_up)
    return solved, is_solved


def _floors(
    scaling: "_Scaling",
    doubts: tuple[NDArray[np.float64], NDArray[np.float64]],
    shares: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Find how far the sum of each unknown may be from its gain, for doubtful rates and gains.

    Parameters
    ----------
    scaling : _Scaling
        The units of each set.
    doubts : tuple of NDArray[np.float64]
        How far each rate and each gain may be from the number given, of shapes
        ``(S, U, C)`` and ``(U,)``.
    shares : NDArray[np.float64]
        The shares of the conditions of each set, in those units, of shape ``(S, C)``.

    Returns
    -------
    NDArray[np.float64]
        For each set and each unknown, in those units: the doubt of each rate times
        the magnitude of its share, summed, plus the doubt of the gain.
    """
    unknown_scales, condition_scales = scaling.unknown_scales, scaling.condition_scales
    scaled_doubts = doubts[0] / (unknown_scales[:, :, None] * condition_scales[:, None, :])
    of_terms: NDArray[np.float64] = np.einsum("suc,sc->su", scaled_doubts, np.abs(shares))
    return of_terms + doubts[1] / unknown_scales


def _steadiest_part(
    rates: NDArray[np.float64],
) -> tuple[list[int], NDArray[np.object_]] | None:
    """Choose the unknowns from which a set that floating point cannot invert is solved.

    Parameters
    ----------
    rates : NDArray[np.float64]
        For each unknown and each condition of the set, the rate at which the unknown
        raises the quantity of the condition, of shape ``(U, C)``.

    Returns
    -------
    tuple or None
        As many unknowns as there are conditions, and the inverse of their rates in
        rational arithmetic, of shape ``(C, C)``. ``None`` where the rates of the set
        depend on one another to rounding.

    Notes
    -----
    Of the choices of those unknowns, the one taken has the least spectral radius of
    ``|B^-1| |B|``, with ``B`` the rates of the chosen unknowns and the bars the
    magnitude of each entry. That radius is the least condition number, in the
    infinity norm, to which a scaling of the unknowns and of the conditions brings
    those rates ([1]_, equation 2), and no change of every rate by less than the
    inverse of the radius of itself makes them dependent (equation 4). So where the
    radius is below ``1 / _SHARE_NOISE`` the rates are further from dependent than
    any rate is taken to be known, and the set is solved. Where no choice has such a
    radius the rates are taken to depend on one another to rounding, as
    `_solved_in_floats` took them. The choice says nothing of the function, so that
    it is made once for the searches that have the same conditions.

    References
    ----------
    .. [1] S. M. Rump, "Ill-conditioned matrices are componentwise near to
       singularity", SIAM Review 41 (1999) 102-112. DOI 10.1137/S0036144598323216
    """
    exact_rates = _fractions(rates)
    least_radius = 1.0 / _SHARE_NOISE
    taken = None
    for part, inverse in _invertible_parts(exact_rates):
        growth = _floats(np.abs(inverse) @ np.abs(exact_rates[part]))
        radius = float(np.max(np.abs(np.linalg.eigvals(growth))))
        if radius < least_radius:
            least_radius, taken = radius, (part, inverse)
    return taken


def _exact_shares(
    rates: NDArray[np.float64],
    gains: NDArray[np.float64],
    rate_doubts: NDArray[np.float64],
    gain_doubts: NDArray[np.float64],
    taken: tuple[list[int], NDArray[np.object_]],
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool, bool]:
    """Solve a set of conditions in rational arithmetic from chosen unknowns.

    Parameters
    ----------
    rates : NDArray[np.float64]
        For each unknown and each condition of the set, the rate at which the unknown
        raises the quantity of the condition, of shape ``(U, C)``.
    gains : NDArray[np.float64]
        The rate at which each unknown raises the function, of shape ``(U,)``.
    rate_doubts : NDArray[np.float64]
        How far each rate may be from the number given, of shape ``(U, C)``.
    gain_doubts : NDArray[np.float64]
        How far each gain may be from the number given, of shape ``(U,)``.
    taken : tuple
        The unknowns that the shares are taken from, and the inverse of their rates
        (see `_steadiest_part`).

    Returns
    -------
    tuple
        The shares of the conditions, in the unit of their rates, their doubts, and
        whether the shares give the gains to rounding and whether they may give
        them, as `_solved_in_floats` tells both. The sums of the unknowns that the shares
        are not taken from are tested as there, and the doubt of the shares is
        ``|B^-1|``, with ``B`` the rates of the chosen unknowns, times the doubts of
        the terms of the sums of those unknowns and of their gains.
    """
    part, inverse = taken
    exact_rates, exact_gains = _fractions(rates), _fractions(gains)
    shares = inverse @ exact_gains[part]
    sizes = _floats(np.abs(exact_rates) @ np.abs(shares) + np.abs(exact_gains))
    missed = _floats(np.abs(exact_rates @ shares - exact_gains))
    floors = _floats(_fractions(rate_doubts) @ np.abs(shares) + _fractions(gain_doubts))
    return (
        _floats(shares),
        _floats(np.abs(inverse)) @ floors[part],
        bool(np.all(missed <= _SHARE_NOISE * sizes)),
        bool(np.all(missed <= np.maximum(_RANK_TOLERANCE * sizes, floors))),
    )


def _invertible_parts(
    exact_rates: NDArray[np.object_],
) -> Iterator[tuple[list[int], NDArray[np.object_]]]:
    """Give each choice of as many unknowns as conditions whose rates can be inverted.

    Parameters
    ----------
    exact_rates : NDArray[np.object_]
        For each unknown and each condition, the rate at which the unknown raises the
        quantity of the condition, as a rational, of shape ``(U, C)``.

    Yields
    ------
    tuple
        The chosen unknowns, and the inverse of their rates, of shape ``(C, C)``.
    """
    unknown_count, condition_count = exact_rates.shape
    for part in map(list, combinations(range(unknown_count), condition_count)):
        inverse = _exact_inverse(exact_rates[part])
        if inverse is not None:
            yield part, inverse


def _exact_inverse(square: NDArray[np.object_]) -> NDArray[np.object_] | None:
    """Invert a square matrix of rationals.

    Parameters
    ----------
    square : NDArray[np.object_]
        The matrix, of shape ``(C, C)``.

    Returns
    -------
    NDArray[np.object_] or None
        The inverse, and ``None`` where the matrix has none.
    """
    size = square.shape[0]
    work = np.concatenate([square, _fractions(np.eye(size))], axis=1)
    for column in range(size):
        pivots = np.flatnonzero(work[column:, column] != 0)
        if pivots.size == 0:
            return None
        pivot = column + int(pivots[0])
        work[[column, pivot]] = work[[pivot, column]]
        work[column] = work[column] / work[column, column]
        is_other = np.arange(size) != column
        work[is_other] = work[is_other] - np.outer(work[is_other, column], work[column])
    return work[:, size:]


class _Optimum(NamedTuple):
    """The largest value of a linear function under linear conditions, in rational arithmetic."""

    value: Fraction | None
    """The largest value, or None where nothing bounds the function."""
    point: list[Fraction]
    """Unknowns that meet every condition: where the value is a number, ones that give it."""


def _pivot(tableau: list[list[Fraction]], basis: list[int], row: int, column: int) -> None:
    """Make one column of a tableau the unit column of one row, by row operations.

    Parameters
    ----------
    tableau : list of list of Fraction
        The rows of the tableau, which are changed in place.
    basis : list of int
        The column that each row but the last stands for, changed in place.
    row : int
        The row whose entry in ``column`` is made 1. That entry must not be zero.
    column : int
        The column that is made zero in every other row.
    """
    pivot = tableau[row][column]
    tableau[row] = [entry / pivot for entry in tableau[row]]
    for other, line in enumerate(tableau):
        factor = line[column]
        if other != row and factor != 0:
            tableau[other] = [
                entry - factor * pivoted for entry, pivoted in zip(line, tableau[row], strict=True)
            ]
    basis[row] = column


def _is_raised(tableau: list[list[Fraction]], basis: list[int], column_count: int) -> bool:
    """Raise the function of the last row of a tableau as far as its conditions allow.

    Parameters
    ----------
    tableau : list of list of Fraction
        One row for each condition, with what is left of its room in the last column, and
        a last row with the rate at which each column still raises the function. Changed in
        place.
    basis : list of int
        The column that each row but the last stands for, changed in place.
    column_count : int
        How many of the first columns may enter the basis.

    Returns
    -------
    bool
        False where a column raises the function and no condition stops it: nothing bounds
        the function. True once no column raises it.

    Notes
    -----
    The column that enters is the first that raises the function, and the row that leaves
    is the one that stops it first, the one of the lowest column among those that tie: with
    that rule the method cannot return to a basis that it has left [1]_.

    References
    ----------
    .. [1] R. G. Bland, "New finite pivoting rules for the simplex method", Mathematics of
       Operations Research 2 (1977) 103-107. DOI 10.1287/moor.2.2.103
    """
    while True:
        rates = tableau[-1]
        entering = next((column for column in range(column_count) if rates[column] > 0), None)
        if entering is None:
            return True
        stopping = [
            (line[-1] / line[entering], basis[row], row)
            for row, line in enumerate(tableau[:-1])
            if line[entering] > 0
        ]
        if not stopping:
            return False
        _pivot(tableau, basis, min(stopping)[2], entering)


def _starting_tableau(
    rates: list[list[Fraction]], room: list[Fraction]
) -> tuple[list[list[Fraction]], list[int], int]:
    """Set up the tableau of some conditions, with a basis that meets them.

    Parameters
    ----------
    rates : list of list of Fraction
        One row for each condition: the rate at which each unknown raises a quantity.
    room : list of Fraction
        The most that each of those quantities may be, of either sign.

    Returns
    -------
    tableau : list of list of Fraction
        One row for each condition. Its columns are the unknowns, each as the difference
        of two that are not negative, the slack of each condition, an artificial unknown
        for each condition whose room is below zero, and what is left of the room. A row
        of such a condition is taken with the other sign, so that no last entry is
        negative.
    basis : list of int
        The column that each row stands for: its artificial unknown where it has one, and
        its slack otherwise.
    real_count : int
        The number of columns before the artificial unknowns.
    """
    count, row_count = len(rates[0]), len(rates)
    reversed_rows = [row for row, bound in enumerate(room) if bound < 0]
    artificial_of = {row: place for place, row in enumerate(reversed_rows)}
    real_count = 2 * count + row_count
    width = real_count + len(reversed_rows) + 1
    zero, one = Fraction(0), Fraction(1)
    tableau, basis = [], []
    for row, (line, bound) in enumerate(zip(rates, room, strict=True)):
        sign = -one if row in artificial_of else one
        entries = [zero] * width
        for column, rate in enumerate(line):
            entries[column], entries[count + column] = sign * rate, -sign * rate
        entries[2 * count + row] = sign
        entries[-1] = sign * bound
        basis.append(2 * count + row)
        if row in artificial_of:
            entries[real_count + artificial_of[row]] = one
            basis[-1] = real_count + artificial_of[row]
        tableau.append(entries)
    return tableau, basis, real_count


def _has_point(tableau: list[list[Fraction]], basis: list[int], real_count: int) -> bool:
    """Take the artificial unknowns of a tableau to zero, where a point exists.

    Parameters
    ----------
    tableau : list of list of Fraction
        The tableau of `_starting_tableau`, changed in place.
    basis : list of int
        The column that each row stands for, changed in place.
    real_count : int
        The number of columns before the artificial unknowns.

    Returns
    -------
    bool
        Whether some unknowns meet every condition. The basis then stands for such
        unknowns, with no artificial unknown in it.

    Notes
    -----
    The first phase of the method lowers the sum of the artificial unknowns as far as it
    goes: a point exists where that is zero ([1]_, section 13.5). An artificial unknown
    that is still in the basis is zero then, and a real column takes its place. Its row
    has one: each row began with a slack of its own, so that no combination of the rows
    is zero in every real column.

    References
    ----------
    .. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006). DOI 10.1007/978-0-387-40065-5
    """
    falling = [Fraction(0)] * len(tableau[0])
    for row, line in enumerate(tableau):
        if basis[row] >= real_count:
            falling = [total + entry for total, entry in zip(falling, line, strict=True)]
    tableau.append(falling)
    _is_raised(tableau, basis, real_count)
    left = tableau.pop()[-1]
    for row, line in enumerate(tableau):
        if basis[row] >= real_count:
            entering = next(place for place, entry in enumerate(line[:real_count]) if entry)
            _pivot(tableau, basis, row, entering)
    return left == 0


def _exact_largest(
    gains: list[Fraction], rates: list[list[Fraction]], room: list[Fraction]
) -> _Optimum | None:
    """Find the largest value of a linear function under linear conditions, without rounding.

    Parameters
    ----------
    gains : list of Fraction
        The rate at which each unknown raises the function.
    rates : list of list of Fraction
        One row for each condition, and at least one: the rate at which each unknown
        raises a quantity.
    room : list of Fraction
        The most that each of those quantities may be, of either sign.

    Returns
    -------
    _Optimum or None
        The largest value of ``gains @ x`` over the ``x``, of either sign, with
        ``rates @ x <= room``, and such an ``x``. None where no ``x`` meets every
        condition.

    Notes
    -----
    The simplex method in two phases ([1]_, sections 13.3 and 13.5), on a tableau of
    rationals (see `_starting_tableau`). The first phase finds a point (see `_has_point`),
    and the second raises the function from there. The pivots are chosen by the rule of
    `_is_raised`, so that the method ends. The answer has no rounding error. The time
    grows quickly with the number of unknowns and of conditions, and so does the length
    of the rationals: it is for programs of a few tens of them.

    References
    ----------
    .. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006). DOI 10.1007/978-0-387-40065-5
    """
    count = len(gains)
    tableau, basis, real_count = _starting_tableau(rates, room)
    if not _has_point(tableau, basis, real_count):
        return None
    zero = Fraction(0)
    rising = [zero] * len(tableau[0])
    for column, gain in enumerate(gains):
        rising[column], rising[count + column] = gain, -gain
    for row, line in enumerate(tableau):
        factor = rising[basis[row]]
        if factor != 0:
            rising = [entry - factor * held for entry, held in zip(rising, line, strict=True)]
    tableau.append(rising)
    is_bounded = _is_raised(tableau, basis, real_count)
    values = [zero] * real_count
    for row, line in enumerate(tableau[:-1]):
        values[basis[row]] = line[-1]
    point = [values[column] - values[count + column] for column in range(count)]
    return _Optimum(-tableau[-1][-1] if is_bounded else None, point)


def _fractions(values: NDArray[np.float64]) -> NDArray[np.object_]:
    """Give floats as the rationals that they are.

    Parameters
    ----------
    values : NDArray[np.float64]
        The floats, of any shape.

    Returns
    -------
    NDArray[np.object_]
        A `fractions.Fraction` for each of them, in the same shape.
    """
    exact = np.empty(values.size, dtype=np.object_)
    exact[:] = [Fraction(value) for value in values.ravel().tolist()]
    return exact.reshape(values.shape)


def _floats(exact: NDArray[np.object_]) -> NDArray[np.float64]:
    """Give rationals as the floats nearest to them.

    Parameters
    ----------
    exact : NDArray[np.object_]
        A `fractions.Fraction` for each number, of any shape.

    Returns
    -------
    NDArray[np.float64]
        The nearest float to each, in the same shape, and the largest float, with
        the sign of the number, for one beyond it.
    """
    largest = Fraction(_LARGEST)
    nearest = [float(min(max(value, -largest), largest)) for value in exact.ravel().tolist()]
    return np.array(nearest, dtype=np.float64).reshape(exact.shape)


class _Scaling(NamedTuple):
    """Sets of conditions of one size in the units they are solved in (see `_scaling`)."""

    unknown_scales: NDArray[np.float64]
    """The unit of each unknown of each set, of shape ``(S, U)``."""
    condition_scales: NDArray[np.float64]
    """The unit of each condition of each set, of shape ``(S, C)``."""
    inverse: NDArray[np.float64]
    """The matrix that gives shares from gains in those units, of shape ``(S, C, U)``."""
    ratio: NDArray[np.float64]
    """The smallest singular value of the rates of each set in those units over the largest."""


class _Solve(NamedTuple):
    """The shares of sets of conditions in one scaling (see `_least_squares`)."""

    shares: NDArray[np.float64]
    sizes: NDArray[np.float64]
    missed: NDArray[np.float64]


class _RateNotFiniteError(ArithmeticError):
    """A set of conditions has a rate that is not finite in the units that it is solved in."""


def _first_scaling(rates: NDArray[np.float64]) -> _Scaling:
    """Put sets of conditions in the units that they are first solved in.

    Parameters
    ----------
    rates : NDArray[np.float64]
        For each set, each unknown and each condition of the set, the rate at which
        the unknown raises the quantity of the condition, of shape ``(S, U, C)``.

    Returns
    -------
    _Scaling
        Each set in the scaling of `_set_scales` or in that of `_logarithm_scales`,
        whichever leaves its singular values closer together. The first can leave a
        set of independent rates with singular values that are rounding apart where
        the units are far apart, and the second where the rates themselves are
        (section 13.6 of ``docs/validation.md`` has a program of each kind). The
        function that the sets are to give has no part in it.

    Raises
    ------
    _RateNotFiniteError
        Where a set has a rate that is not finite in the units of either scaling (see
        `_scaling`).
    """
    largest = _scaling(rates, *_set_scales(rates))
    logarithm = _scaling(rates, *_logarithm_scales(rates))
    return _either(logarithm.ratio > largest.ratio, largest, logarithm)


def _scaling(
    rates: NDArray[np.float64],
    unknown_scales: NDArray[np.float64],
    condition_scales: NDArray[np.float64],
) -> _Scaling:
    """Invert the rates of sets of conditions in given units.

    Parameters
    ----------
    rates : NDArray[np.float64]
        For each set, each unknown and each condition of the set, the rate at which
        the unknown raises the quantity of the condition, of shape ``(S, U, C)``.
    unknown_scales : NDArray[np.float64]
        The unit of each unknown of each set, of shape ``(S, U)``.
    condition_scales : NDArray[np.float64]
        The unit of each condition of each set, of shape ``(S, C)``.

    Returns
    -------
    _Scaling
        The units, the pseudo-inverse of the rates in them, and the smallest singular
        value of those rates over the largest. Where that ratio is no more than
        `_SINGULAR_NOISE` the pseudo-inverse means nothing.

    Raises
    ------
    _RateNotFiniteError
        Where a set has a rate that is not finite in those units, as where the product
        of the units of an unknown and of a condition underflows to zero. The
        decomposition cannot take such a set.
    """
    scaled = rates / (unknown_scales[:, :, None] * condition_scales[:, None, :])
    if not np.all(np.isfinite(scaled)):
        raise _RateNotFiniteError
    left, lengths, right = np.linalg.svd(scaled, full_matrices=False)
    ratio = lengths[:, -1] / lengths[:, 0]
    lengths = np.where((ratio > _SINGULAR_NOISE)[:, None], lengths, 1.0)
    inverse = np.einsum("sjc,sj,suj->scu", right, 1.0 / lengths, left)
    return _Scaling(unknown_scales, condition_scales, inverse, ratio)


def _least_squares(
    scaling: _Scaling, rates: NDArray[np.float64], gains: NDArray[np.float64]
) -> _Solve:
    """Find the shares of sets of conditions by least squares, in given units.

    Parameters
    ----------
    scaling : _Scaling
        The units of each set, with the pseudo-inverse of its rates in them.
    rates : NDArray[np.float64]
        For each set, each unknown and each condition of the set, the rate at which
        the unknown raises the quantity of the condition, of shape ``(S, U, C)``.
    gains : NDArray[np.float64]
        The rate at which each unknown raises the function, of shape ``(U,)``.

    Returns
    -------
    _Solve
        For each set, in those units: the shares for which the rates times the
        shares are nearest to the gains, corrected `_SHARE_CORRECTIONS` times by the
        shares of what they leave of the gains; and for each unknown, the magnitudes
        of the terms of its sum and of its gain, and what the sum misses of the gain.
        Where the pseudo-inverse means nothing, neither do these.
    """
    unknown_scales, condition_scales, inverse, _ = scaling
    scaled = rates / (unknown_scales[:, :, None] * condition_scales[:, None, :])
    targets = gains / unknown_scales
    shares = np.einsum("scu,su->sc", inverse, targets)
    for _ in range(_SHARE_CORRECTIONS):
        left_over = targets - np.einsum("suc,sc->su", scaled, shares)
        shares = shares + np.einsum("scu,su->sc", inverse, left_over)
    sizes = np.einsum("suc,sc->su", np.abs(scaled), np.abs(shares)) + np.abs(targets)
    missed = np.abs(np.einsum("suc,sc->su", scaled, shares) - targets)
    return _Solve(shares, sizes, missed)


def _either[Fields: (_Scaling, _Solve)](
    is_second: NDArray[np.bool_], first: Fields, second: Fields
) -> Fields:
    """Take, for each set, the one of two records that a mask names.

    Parameters
    ----------
    is_second : NDArray[np.bool_]
        For each set, whether to take the second record.
    first : _Scaling or _Solve
        The record taken where the mask is false.
    second : _Scaling or _Solve
        The record of the same kind taken where it is true.

    Returns
    -------
    _Scaling or _Solve
        The first record, with the second in its place for the sets of the mask.
    """
    return type(first)(
        *(
            np.where(is_second.reshape(-1, *[1] * (one.ndim - 1)), other, one)
            for one, other in zip(first, second, strict=True)
        )
    )


def _set_scales(
    rates: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Find the scales that give every unknown and condition of a set a unit largest rate.

    Parameters
    ----------
    rates : NDArray[np.float64]
        For each set, each unknown and each condition of the set, a rate, of shape
        ``(S, U, C)``.

    Returns
    -------
    unknown_scales : NDArray[np.float64]
        One positive scale for each set and unknown, of shape ``(S, U)``.
    condition_scales : NDArray[np.float64]
        One positive scale for each set and condition, of shape ``(S, C)``. The rates
        of a set, each divided by the scales of its unknown and of its condition,
        have a largest magnitude close to 1 for every unknown and every condition
        that has a rate at all. More than one set of scales does that: these are the
        ones that `_SCALING_SWEEPS` sweeps of the algorithm of Ruiz give from scales
        of one (see `_row_scales`).
    """
    sizes = np.abs(rates)
    unknown_scales = np.ones(rates.shape[:2])
    condition_scales = np.ones((rates.shape[0], rates.shape[2]))
    for _ in range(_SCALING_SWEEPS):
        scaled = sizes / (unknown_scales[:, :, None] * condition_scales[:, None, :])
        of_unknowns = np.max(scaled, axis=2)
        of_conditions = np.max(scaled, axis=1)
        unknown_scales = unknown_scales * np.sqrt(np.where(of_unknowns > 0.0, of_unknowns, 1.0))
        condition_scales = condition_scales * np.sqrt(
            np.where(of_conditions > 0.0, of_conditions, 1.0)
        )
    return unknown_scales, condition_scales


def _logarithm_scales(
    rates: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Find the scales that bring the rates of a set nearest to magnitudes of 1.

    Parameters
    ----------
    rates : NDArray[np.float64]
        For each set, each unknown and each condition of the set, a rate, of shape
        ``(S, U, C)``.

    Returns
    -------
    unknown_scales : NDArray[np.float64]
        One positive scale for each set and unknown, of shape ``(S, U)``.
    condition_scales : NDArray[np.float64]
        One positive scale for each set and condition, of shape ``(S, C)``. They
        make least the sum, over the rates of the set that are not zero, of the
        squared logarithm of the magnitude of the rate divided by the scales of its
        unknown and of its condition. Of the scales that do, they are the ones whose
        own logarithms have the least sum of squares. Putting the unknowns and the
        conditions in other units changes the scales by those units, and the scaled
        rates not at all.
    """
    set_count, unknown_count, condition_count = rates.shape
    is_rate = rates != 0.0
    logarithms = np.log(np.where(is_rate, np.abs(rates), 1.0))
    normal = np.zeros((set_count, unknown_count + condition_count, unknown_count + condition_count))
    unknowns = np.arange(unknown_count)
    conditions = unknown_count + np.arange(condition_count)
    normal[:, unknowns, unknowns] = np.sum(is_rate, axis=2)
    normal[:, conditions, conditions] = np.sum(is_rate, axis=1)
    normal[:, :unknown_count, unknown_count:] = is_rate
    normal[:, unknown_count:, :unknown_count] = np.swapaxes(is_rate, 1, 2)
    sums = np.concatenate([np.sum(logarithms, axis=2), np.sum(logarithms, axis=1)], axis=1)
    solved = np.einsum("sij,sj->si", np.linalg.pinv(normal, hermitian=True), sums)
    return np.exp(solved[:, :unknown_count]), np.exp(solved[:, unknown_count:])


def _lowers_model(
    solution: _Solution, move: NDArray[np.float64], is_free: NDArray[np.bool_]
) -> bool:
    """Tell whether a quadratic model falls along a move by more than its rounding error.

    Parameters
    ----------
    solution : _Solution
        The model.
    move : NDArray[np.float64]
        The move, in scaled variables.
    is_free : NDArray[np.bool_]
        Which variables the working set of the model lets move.

    Returns
    -------
    bool
        Whether the change of the model at the end of the move is negative and larger
        than the rounding error of its terms and of the direction of the move.
    """
    curved = solution.hessian @ move
    change = float(solution.slope @ move + 0.5 * move @ curved)
    size = np.abs(move)
    terms = float(np.abs(solution.slope) @ size + 0.5 * size @ np.abs(solution.hessian) @ size)
    direction_terms = float(np.max(size, initial=0.0)) * float(
        np.sum(np.abs(solution.slope[is_free])) + np.sum(np.abs(curved[is_free]))
    )
    return change < -_MODEL_NOISE * (terms + direction_terms)


def _multiplier_tolerances(
    expansion: _Expansion, solution: _Solution
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Find how small a multiplier must be to count as not clearly positive.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    solution : _Solution
        The model minimized on the working set of the point.

    Returns
    -------
    limits : NDArray[np.float64]
        For each variable, twice the change of the pull of the Lagrangian on its limit
        when the point moves by `POINT_TOLERANCE`, plus its rounding error.
    constraints : NDArray[np.float64]
        The same for the multiplier of each constraint.
    """
    constraint_change = POINT_TOLERANCE * np.sum(
        np.abs(solution.multiplier_map @ solution.hessian), axis=1
    )
    constraint_noise = _SLOPE_NOISE * (np.abs(solution.multiplier_map) @ np.abs(expansion.gradient))
    jacobian_size = np.abs(expansion.jacobian)
    limit_change = (
        POINT_TOLERANCE * np.sum(np.abs(solution.hessian), axis=1)
        + constraint_change @ jacobian_size
    )
    limit_noise = _SLOPE_NOISE * (
        np.abs(expansion.gradient) + np.abs(solution.multipliers) @ jacobian_size
    )
    return 2.0 * limit_change + limit_noise, 2.0 * constraint_change + constraint_noise


def _solve(
    expansion: _Expansion, is_free: NDArray[np.bool_], is_active: NDArray[np.bool_]
) -> _Solution:
    """Minimize the quadratic model of the Lagrangian on a working set.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    is_free : NDArray[np.bool_]
        Which variables may move. The others stay on their limits.
    is_active : NDArray[np.bool_]
        Which constraints are to hold with equality.

    Returns
    -------
    _Solution
        The step to the stationary point of the model, and the multipliers there:
        those that best balance the gradient over the working set, with zeros for
        constraints whose gradients depend on those of others. Also the moves that
        lower the model: the moves of unit largest component along directions of
        negative curvature, or of no curvature and a slope, then that step if it is
        longer than `POINT_TOLERANCE`.

    Notes
    -----
    The step keeps every member of the working set where it is, to first order: the
    point is feasible to within `FEASIBILITY_TOLERANCE`, and is not moved onto a
    constraint that it is within that tolerance of.

    A gradient counts as depending on the others where the second derivatives of the
    constraints could make it do so within a move of `POINT_TOLERANCE` (see
    `_distinct_count`): the constraint is then no guide to first order, and has no
    multiplier.
    """
    free = np.flatnonzero(is_free)
    active = np.flatnonzero(is_active)
    gradient = expansion.gradient[free]
    jacobian, bends, row_scales = _gradient_rows(expansion, active, free)
    curvatures = expansion.margins_hessian[np.ix_(active, free, free)] / row_scales[:, None, None]

    # Null-space method: the gradients of the independent active constraints span the
    # range directions, and the tangent directions leave those constraints unchanged.
    orthogonal, triangle, order, rank = _factor_gradients(
        jacobian / row_scales[:, None], bends / row_scales[:, None], expansion.is_equality[active]
    )
    range_directions = orthogonal[:, :rank]
    # A component of a tangent direction below the rounding error of the others is a
    # zero that the factorization did not keep.
    tangent = np.where(np.abs(orthogonal[:, rank:]) > _CURVATURE_NOISE, orthogonal[:, rank:], 0.0)
    independent = order[:rank]
    corner = triangle[:rank, :rank]

    to_multipliers = solve_triangular(corner, range_directions.T) / row_scales[independent, None]
    multiplier_map = np.zeros((is_active.size, is_free.size))
    multiplier_map[np.ix_(active[independent], free)] = to_multipliers
    multipliers = multiplier_map @ expansion.gradient
    hessian = expansion.hessian - np.einsum("i,ijk->jk", multipliers, expansion.margins_hessian)

    free_hessian = hessian[np.ix_(free, free)]
    slope_terms = (
        np.abs(free_hessian) @ expansion.magnitude[free]
        + np.abs(gradient)
        + np.abs(multipliers[active]) @ np.abs(jacobian)
    )
    # The multipliers are known to what a move of the point within tolerance changes
    # them by, and the second derivatives of the Lagrangian are known to that times
    # those of the constraints.
    multiplier_doubt = POINT_TOLERANCE * np.sum(np.abs(multiplier_map @ hessian), axis=1)
    hessian_doubt = np.einsum("i,ijk->jk", multiplier_doubt, np.abs(expansion.margins_hessian))
    newton, escapes, levels, is_stationary = _tangent_moves(
        free_hessian, hessian_doubt[np.ix_(free, free)], tangent, gradient, slope_terms
    )

    # The moves along which the model falls without bound come first: the Newton step
    # alone, which leaves them out, would be repeated without getting anywhere.
    moves: list[NDArray[np.float64]] = []
    level_directions: list[NDArray[np.float64]] = []
    for directions, found in ((moves, escapes), (level_directions, levels)):
        for direction in found:
            move = np.zeros(is_free.size)
            move[free] = direction
            directions.append(move)
    step = np.zeros(is_free.size)
    step[free] = newton
    if np.max(np.abs(step), initial=0.0) > POINT_TOLERANCE:
        moves.append(step)
    # At the stationary point of the model the gradient has changed by the curvature
    # along the step, and the multipliers with it.
    settled_gradient = expansion.gradient + hessian @ step
    settled_multipliers = multiplier_map @ settled_gradient
    return _Solution(
        moves=moves,
        level_directions=level_directions,
        step=step,
        is_stationary=is_stationary,
        is_followed=np.isin(np.arange(is_active.size), active[independent]),
        is_ambiguous=_has_other_curvature(
            curvatures[order],
            *_combinations(corner, triangle[:, rank:]),
            tangent,
        ),
        multipliers=settled_multipliers,
        pull=settled_gradient - settled_multipliers @ expansion.jacobian,
        slope=expansion.gradient - multipliers @ expansion.jacobian,
        hessian=hessian,
        multiplier_map=multiplier_map,
    )


def _gradient_rows(
    expansion: _Expansion, rows: NDArray[np.intp], free: NDArray[np.intp]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Take the gradients of some constraints for the free variables, with their scales.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    rows : NDArray[np.intp]
        The constraints.
    free : NDArray[np.intp]
        The free variables.

    Returns
    -------
    gradients : NDArray[np.float64]
        One row per constraint: its gradient for the free variables.
    bends : NDArray[np.float64]
        For each of those gradients and each free variable, how much the component of
        the gradient along that variable can change per unit move of the point: the
        sum of the magnitudes of the second derivatives of the constraint with respect
        to that variable and every variable, free or not.
    scales : NDArray[np.float64]
        The length of each gradient plus what a move of `POINT_TOLERANCE` can change it
        by, or 1 where both are zero. A factorization of the gradients over their scales
        takes the best known gradients first.
    """
    gradients = expansion.jacobian[np.ix_(rows, free)]
    bends = np.sum(np.abs(expansion.margins_hessian[np.ix_(rows, free)]), axis=2)
    sizes = np.linalg.norm(gradients, axis=1) + 2.0 * POINT_TOLERANCE * np.linalg.norm(
        bends, axis=1
    )
    return gradients, bends, np.where(sizes > 0.0, sizes, 1.0)


def _factor_gradients(
    gradients: NDArray[np.float64], bends: NDArray[np.float64], is_equality: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp], int]:
    """Factor the gradients of the active constraints, those of the equalities first.

    Parameters
    ----------
    gradients : NDArray[np.float64]
        One row per active constraint: its gradient for the free variables, over its
        scale.
    bends : NDArray[np.float64]
        For each of those gradients and each free variable, how much the component
        of the gradient along that variable can change per unit move of the point
        (see `_distinct_count`).
    is_equality : NDArray[np.bool_]
        Which of those constraints are equalities.

    Returns
    -------
    orthogonal : NDArray[np.float64]
        Orthonormal directions, one per column.
    triangle : NDArray[np.float64]
        The upper triangular factor: ``gradients[order].T`` is the product of
        `orthogonal` and `triangle`.
    order : NDArray[np.intp]
        The order in which the gradients are taken.
    rank : int
        How many of the leading gradients, in that order, are independent of one
        another beyond doubt.

    Notes
    -----
    Among gradients that depend on one another, those of the equalities are the ones
    to follow: an equality always holds, whereas an inequality whose gradient depends
    on it restricts nothing more to first order. The equalities are therefore taken
    first, in order of decreasing independence, as far as they are independent beyond
    doubt. The inequalities follow, in order of decreasing independence of them and
    of one another, and the remaining equalities come last.
    """
    equalities = np.flatnonzero(is_equality)
    inequalities = np.flatnonzero(~is_equality)
    basis, corner, pivoting = qr(gradients[equalities].T, pivoting=True)
    count = _distinct_count(basis, corner, bends[equalities][pivoting])
    kept = basis[:, :count]
    beside = gradients[inequalities] - gradients[inequalities] @ kept @ kept.T
    _, _, following = qr(beside.T, pivoting=True)
    order = np.concatenate(
        [equalities[pivoting[:count]], inequalities[following], equalities[pivoting[count:]]]
    )
    orthogonal, triangle = qr(gradients[order].T)
    return orthogonal, triangle, order, _distinct_count(orthogonal, triangle, bends[order])


def _distinct_count(
    orthogonal: NDArray[np.float64], triangle: NDArray[np.float64], bends: NDArray[np.float64]
) -> int:
    """Count the constraint gradients that are independent of one another beyond doubt.

    Parameters
    ----------
    orthogonal : NDArray[np.float64]
        The orthogonal factor of the gradients for the free variables, each gradient
        over its scale and taken in order of decreasing independence: column ``k`` is
        the direction of the part of gradient ``k`` that is perpendicular to the
        gradients before it.
    triangle : NDArray[np.float64]
        The triangular factor: column ``k`` gives gradient ``k`` along those
        directions, and its diagonal entry the length of that perpendicular part.
    bends : NDArray[np.float64]
        For each gradient, in the same order, and each free variable, how much the
        component of the gradient along that variable can change per unit move of
        the point: the sum of the magnitudes of the second derivatives of the
        constraint with respect to that variable and every variable, over the scale
        of the gradient.

    Returns
    -------
    int
        The number of leading gradients whose perpendicular part is longer than
        `_RANK_TOLERANCE` of the longest, and than twice what the second derivatives
        can change it by over a move of `POINT_TOLERANCE`. A gradient that fails
        this depends on the others as far as can be told: the point is within
        tolerance of where it would.

    Notes
    -----
    The perpendicular part of a gradient is that gradient less a combination of
    those before it. A change of the gradients cancels it only if the same
    combination of their changes is as long as the part, along its direction. That
    is at most the sum, over the variables, of the component of the direction along
    the variable times the combination of the magnitudes of what the gradients can
    change by along it.

    Where two constraints touch, at a distance ``t`` from the point of contact the
    margin of one along the other is of order ``c t**2 / 2`` and the angle between
    their gradients is ``c t``, with ``c`` their relative curvature. The step that
    would put the point on both, to first order, is ``t / 2``: it is longer than
    `POINT_TOLERANCE` beyond ``t`` equal to twice that tolerance, which is why the
    factor is two. Closer than that, the gradients count as dependent, and further
    away the point is not on both (see `_closing_step`).
    """
    pivots = np.abs(np.diag(triangle))
    is_long = pivots > _RANK_TOLERANCE * np.max(pivots, initial=0.0)
    long_count = int(np.argmin(np.append(is_long, False)))
    if long_count == 0:
        return 0
    corner = triangle[:long_count, :long_count]
    # Column k: how much of each gradient goes into the perpendicular part of gradient k.
    shares = np.abs(solve_triangular(corner, np.diag(np.diag(corner))))
    changes = bends[:long_count].T @ shares
    reach = np.sum(np.abs(orthogonal[:, :long_count]) * changes, axis=0)
    is_beyond_doubt = pivots[:long_count] > 2.0 * POINT_TOLERANCE * reach
    return int(np.argmin(np.append(is_beyond_doubt, False)))


def _combinations(
    corner: NDArray[np.float64], dependent: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve for the combinations that give the dependent gradients, with their rounding.

    Parameters
    ----------
    corner : NDArray[np.float64]
        The triangular factor of the independent gradients, square and upper triangular.
    dependent : NDArray[np.float64]
        The columns of the triangular factor for the dependent gradients, with every row:
        those of ``corner`` first.

    Returns
    -------
    coefficients : NDArray[np.float64]
        One column per dependent gradient: the combination of the independent gradients
        that gives it, which is the solution of ``corner @ coefficients = dependent`` on
        the rows of ``corner``.
    doubts : NDArray[np.float64]
        What each coefficient may be off by rounding, of the same shape: `_CURVATURE_NOISE`
        times the terms of its solve. Those are the magnitudes of the inverse of ``corner``
        applied to the magnitudes of ``corner`` times those of the coefficients, and to the
        length of the dependent column, to a rounding of which each of its entries is
        known.

    Notes
    -----
    A coefficient that is zero to the letter, as that of a constraint which is given
    again for another one, comes out of the solve as a rounding error. Times second
    derivatives of 1e3 it is more than the rounding of the sums of `_has_other_curvature`,
    which then takes copies of one constraint for another curvature (issue 76 of the
    repository).
    """
    rank = corner.shape[0]
    coefficients = solve_triangular(corner, dependent[:rank])
    inverse = np.abs(solve_triangular(corner, np.eye(rank)))
    lengths = np.sqrt(np.sum(dependent**2, axis=0))
    doubts = _CURVATURE_NOISE * (inverse @ (np.abs(corner) @ np.abs(coefficients) + lengths))
    return coefficients, doubts


def _has_other_curvature(
    curvatures: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    coefficient_doubts: NDArray[np.float64],
    tangent: NDArray[np.float64],
) -> bool:
    """Tell whether other multipliers of a working set would give another curvature.

    Parameters
    ----------
    curvatures : NDArray[np.float64]
        The second derivatives of the constraints of the working set for the free
        variables, each over the scale of its gradient, the independent ones first.
    coefficients : NDArray[np.float64]
        One column per dependent constraint: the combination of the independent
        gradients that gives its gradient.
    coefficient_doubts : NDArray[np.float64]
        What each of those coefficients may be off by rounding (see `_combinations`).
    tangent : NDArray[np.float64]
        Orthonormal directions, one per column, that leave the constraints unchanged
        to first order.

    Returns
    -------
    bool
        Whether the second derivatives of some dependent constraint differ, along the
        tangent directions, from the same combination of those of the independent ones
        by more than the rounding error of the sums and the doubts of the coefficients
        times the second derivatives that they multiply. The multipliers that balance the
        gradient are then not the only ones, and the others give the Lagrangian another
        curvature. The same constraint given twice does not.
    """
    rank = coefficients.shape[0]
    combined = np.einsum("jd,jkl->dkl", coefficients, curvatures[:rank])
    terms = np.abs(curvatures[rank:]) + np.einsum(
        "jd,jkl->dkl", np.abs(coefficients), np.abs(curvatures[:rank])
    )
    # A product of matrices on each side, for each dependent constraint: one sum over both
    # indices of the variables at once would take as many products as the square of their
    # count times that of the tangent directions.
    along = tangent.T @ (curvatures[rank:] - combined) @ tangent
    along_terms = np.abs(tangent).T @ terms @ np.abs(tangent)
    doubted = np.einsum("jd,jkl->dkl", coefficient_doubts, np.abs(curvatures[:rank]))
    along_doubts = np.abs(tangent).T @ doubted @ np.abs(tangent)
    return bool(np.any(np.abs(along) > _CURVATURE_NOISE * along_terms + along_doubts))


def _tangent_moves(
    hessian: NDArray[np.float64],
    hessian_doubt: NDArray[np.float64],
    tangent: NDArray[np.float64],
    slope: NDArray[np.float64],
    slope_terms: NDArray[np.float64],
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]], list[NDArray[np.float64]], bool]:
    """Minimize a quadratic along the directions that keep the active constraints.

    Parameters
    ----------
    hessian : NDArray[np.float64]
        The second derivatives of the Lagrangian for the free variables.
    hessian_doubt : NDArray[np.float64]
        How much each of those second derivatives can change when the point moves by
        `POINT_TOLERANCE`, through the multipliers of the constraints.
    tangent : NDArray[np.float64]
        Orthonormal directions, one per column, that leave the active constraints
        unchanged to first order.
    slope : NDArray[np.float64]
        The gradient of the model for the free variables.
    slope_terms : NDArray[np.float64]
        The sum of the magnitudes of the terms each component of that gradient is
        computed from, which sets its rounding error.

    Returns
    -------
    newton : NDArray[np.float64]
        The step, in the free variables, to the stationary point of the quadratic
        along the directions of positive curvature. A slope below its rounding error
        counts as zero.
    escapes : list of NDArray[np.float64]
        Moves of unit largest component along which the quadratic falls without
        bound: first the directions of negative curvature, the most negative first,
        then those of no curvature and a slope. Each points downhill. A negative
        curvature that a move of the point within `POINT_TOLERANCE` would cancel,
        through the multipliers, counts as none: where the minimized quantity is
        level along a curved constraint, the multiplier of the constraint is zero
        only to within tolerance, and its sign would decide. A direction of
        negative curvature is given both ways if it has no slope, or if the stationary
        point of the whole quadratic is within `POINT_TOLERANCE`, where the slope
        does not tell them apart.
    levels : list of NDArray[np.float64]
        The directions of unit largest component that have neither curvature nor
        slope, along which the quadratic does not change.
    is_stationary : bool
        Whether that stationary point is within `POINT_TOLERANCE` and no direction
        has a slope without curvature.

    Notes
    -----
    The directions are the eigenvectors of the quadratic along the tangent
    directions, once its rows and columns are scaled by `_row_scales`, taken back to
    the free variables. Among the directions of negative curvature, which fill a
    cone, those are the ones a move is made along.
    """
    if tangent.shape[1] == 0:
        return np.zeros(tangent.shape[0]), [], [], True
    # A second derivative along the tangent directions that is smaller than the
    # rounding error of its terms is zero.
    reduced_terms = np.abs(tangent).T @ np.abs(hessian) @ np.abs(tangent)
    reduced = tangent.T @ hessian @ tangent
    reduced = np.where(np.abs(reduced) > _CURVATURE_NOISE * reduced_terms, reduced, 0.0)
    scales = _row_scales(reduced)
    curvatures, vectors = np.linalg.eigh(reduced / np.outer(scales, scales))
    directions = tangent @ (vectors / scales[:, None])
    lengths = np.max(np.abs(directions), axis=0)

    # The rounding error of a curvature and of a slope comes from that of their terms
    # and from that of the direction, whose components are known to one rounding
    # error of the largest.
    curvature_noise = _CURVATURE_NOISE * (
        np.einsum(
            "ji,jk,ki->i",
            np.abs(vectors),
            reduced_terms / np.outer(scales, scales),
            np.abs(vectors),
        )
        + lengths * np.sum(np.abs(hessian) @ np.abs(directions), axis=0)
    )
    slopes = directions.T @ slope
    slope_noise = _SLOPE_NOISE * (
        np.abs(directions).T @ slope_terms + lengths * np.sum(np.abs(slope))
    )
    has_slope = np.abs(slopes) > slope_noise
    doubt_terms = np.abs(tangent).T @ hessian_doubt @ np.abs(tangent)
    curvature_doubt = np.einsum(
        "ji,jk,ki->i", np.abs(vectors), doubt_terms / np.outer(scales, scales), np.abs(vectors)
    )
    is_positive = curvatures > curvature_noise
    is_negative = curvatures < -(curvature_noise + curvature_doubt)
    is_curved = is_positive | is_negative
    # Along a direction without curvature, a slope that a move of the point within
    # tolerance would cancel, through the coupling to the other directions, is none.
    turning = lengths * np.sum(np.abs(hessian @ directions), axis=0)
    is_sloping = ~is_curved & (np.abs(slopes) > slope_noise + POINT_TOLERANCE * turning)

    to_stationary = np.where(
        is_curved & has_slope, -slopes / np.where(is_curved, curvatures, 1.0), 0.0
    )
    newton = directions @ np.where(is_positive, to_stationary, 0.0)
    is_reached = bool(np.max(np.abs(directions @ to_stationary)) <= POINT_TOLERANCE)
    escapes = []
    for index in np.flatnonzero(is_negative):
        unit = directions[:, index] / lengths[index]
        downhill = -np.sign(slopes[index]) * unit
        escapes += [unit, -unit] if is_reached or not has_slope[index] else [downhill]
    for index in np.flatnonzero(is_sloping):
        escapes.append(-np.sign(slopes[index]) * directions[:, index] / lengths[index])
    levels = [
        directions[:, index] / lengths[index] for index in np.flatnonzero(~is_curved & ~is_sloping)
    ]
    return newton, escapes, levels, is_reached and not bool(np.any(is_sloping))


def _row_scales(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Find the scales that give every row of a symmetric matrix a unit largest entry.

    Parameters
    ----------
    matrix : NDArray[np.float64]
        A symmetric matrix, in any units.

    Returns
    -------
    NDArray[np.float64]
        One positive scale per row, such that the matrix, with each entry divided by
        the scales of its row and of its column, has a largest magnitude of 1 in
        every row that is not zero. A direction then stands on the same footing
        whether its own curvature or its coupling to another is large, small or zero.
        Several sets of scales do that. These are the ones that `_SCALING_SWEEPS`
        sweeps of the algorithm of Ruiz [1]_ give from scales of one, each sweep
        multiplying the scale of a row by the square root of its largest magnitude.

    References
    ----------
    .. [1] D. Ruiz, "A scaling algorithm to equilibrate both rows and columns norms in
       matrices", Rutherford Appleton Laboratory, RAL-TR-2001-034 (2001).
    """
    size = np.abs(matrix)
    scales = np.ones(matrix.shape[0])
    for _ in range(_SCALING_SWEEPS):
        largest = np.max(size / np.outer(scales, scales), axis=1)
        scales = scales * np.sqrt(np.where(largest > 0.0, largest, 1.0))
    return scales


def _constraint_fraction(
    expansion: _Expansion, move: NDArray[np.float64], is_outside: NDArray[np.bool_]
) -> float:
    """Find how much of a move can be taken before a constraint stops it to first order.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    move : NDArray[np.float64]
        The move, in scaled variables.
    is_outside : NDArray[np.bool_]
        Which constraints are outside the working set.

    Returns
    -------
    float
        The largest fraction of the move, between 0 and 1, that keeps the margin of
        every constraint outside the working set from falling below zero, with the
        margins taken as linear in the move.
    """
    fall = -(expansion.jacobian @ move)
    room = np.maximum(expansion.margins, 0.0)
    is_limiting = is_outside & (fall > room)
    return float(np.min(room[is_limiting] / fall[is_limiting], initial=1.0))


def _limit_fraction(point: NDArray[np.float64], move: NDArray[np.float64]) -> float:
    """Find how much of a move can be taken before a limit stops it.

    Parameters
    ----------
    point : NDArray[np.float64]
        The scaled variables, dimensionless.
    move : NDArray[np.float64]
        The move, in scaled variables.

    Returns
    -------
    float
        The largest fraction of the move, between 0 and 1, that keeps every variable
        within its limits.
    """
    room = np.where(move > 0.0, 1.0 - point, point)
    needed = np.abs(move)
    is_limiting = needed > room
    return float(np.min(room[is_limiting] / needed[is_limiting], initial=1.0))
