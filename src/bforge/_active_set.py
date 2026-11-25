"""Verification and refinement of a constrained optimum with exact second derivatives.

A point is tested against the second-order conditions for a constrained local minimum
[1]_ and, where they fail, moved by an active-set Newton method [2]_: the limits and
constraints that hold with equality at the point form a working set, the quadratic
model of the Lagrangian is minimized on that set by the null-space method [3]_, and
members of the set are released where that lets the model fall.

References
----------
.. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
   (2006), Theorems 12.5 and 12.6. DOI 10.1007/978-0-387-40065-5
.. [2] Ibid., Algorithm 16.3 (active-set method) and Algorithm 18.3 (line search with
   the l1 merit function, penalty from equation 18.36).
.. [3] Ibid., Section 16.2 (null-space method for an equality-constrained quadratic
   model).
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import combinations

import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray
from scipy.linalg import qr, solve_triangular

_EPSILON = float(np.finfo(np.float64).eps)
# A point counts as feasible if no scaled constraint is violated by more than this.
FEASIBILITY_TOLERANCE = 1.0e-7
# A move counts only if it changes a scaled variable by more than this. A constraint
# that such a move reaches counts as holding with equality.
POINT_TOLERANCE = 1.0e-7
# A scaled variable this close to a limit is put on it, and an inequality that a move
# this long would reach counts as holding with equality.
ACTIVE_TOLERANCE = 1.0e-9
# Constraints whose gradients agree to this relative accuracy count as dependent.
_RANK_TOLERANCE = 1.0e-10
# A curvature or a slope counts as zero below these multiples of the sum of the
# magnitudes of the terms it is computed from, which is a few rounding errors.
_CURVATURE_NOISE = 64.0 * _EPSILON
_SLOPE_NOISE = 16.0 * _EPSILON
_VALUE_NOISE = 16.0 * _EPSILON
# A curvature below this fraction of the largest does not set the scale of a direction.
_SCALE_FLOOR = 1.0e-30
# A step is accepted if it lowers the merit function by this fraction of the linear
# prediction, and is halved at most this many times otherwise.
_DECREASE_FRACTION = 1.0e-4
_HALVING_LIMIT = 40
# Every combination of weakly active limits and constraints is tried up to this many.
_RELEASE_LIMIT = 10

MESSAGE_VERIFIED = "the second-order conditions for a local minimum hold"
MESSAGE_NOT_FINITE = "a quantity or one of its derivatives is not finite"
MESSAGE_INFEASIBLE = "the constraints cannot all be met near the final point"
MESSAGE_UNVERIFIED = (
    "the limits and constraints at the final point are too many or too dependent to verify it"
)
MESSAGE_NO_DECREASE = "no step along the slope lowers the minimized quantity"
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
    """The multiplier of each constraint, for the scaled problem: zeros if not converged."""
    converged: bool
    """Whether the point is feasible and passed the second-order test."""
    step_count: int
    """Number of steps taken."""
    message: str
    """Why the refinement stopped."""


@dataclass(frozen=True)
class _Expansion:
    """The scaled problem and its first and second derivatives at one point."""

    point: NDArray[np.float64]
    """The scaled variables, dimensionless, with those on a limit exactly 0 or 1."""
    magnitude: NDArray[np.float64]
    """The size of each variable in units of the distance between its limits."""
    value: float
    """The minimized quantity over its scale."""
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
    is_equality: NDArray[np.bool_]
    """Which constraints are equalities."""
    is_finite: bool
    """Whether every number above is finite."""


@dataclass(frozen=True)
class _Solution:
    """The quadratic model of the Lagrangian, minimized on one working set."""

    moves: list[NDArray[np.float64]]
    """Moves that lower the model, in scaled variables, the most reliable first."""
    step: NDArray[np.float64]
    """The step to the stationary point of the model, however short."""
    multipliers: NDArray[np.float64]
    """The multiplier of each constraint at that stationary point: zero outside the set."""
    pull: NDArray[np.float64]
    """The gradient of the Lagrangian there, which the limits of the fixed variables balance."""
    hessian: NDArray[np.float64]
    """The second derivatives of the Lagrangian."""
    multiplier_map: NDArray[np.float64]
    """The matrix that gives the multipliers when applied to the gradient."""


@dataclass(frozen=True)
class _Assessment:
    """What the second-order test says about a point."""

    move: NDArray[np.float64] | None
    """A move that lowers the model without leaving the feasible set, or None."""
    is_blocking: NDArray[np.bool_]
    """Which constraints the move may run into."""
    multipliers: NDArray[np.float64]
    """The multiplier of each constraint for the scaled problem."""
    is_verified: bool
    """Whether every way of leaving the point was examined."""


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
        Largest number of steps. With none, the point is only tested.

    Returns
    -------
    Refinement
        The final point, whether it is feasible and satisfies the second-order
        conditions for a local minimum, and the multipliers of the constraints there.

    Notes
    -----
    At each point the limits the variables are on, the equalities, and the
    inequalities that are violated or within `ACTIVE_TOLERANCE` of holding with
    equality form the working set. The quadratic model of the Lagrangian is minimized
    on that set by the null-space method [3]_: a step that brings the equalities and
    the violated inequalities back to zero in their linearization, a Newton step along
    the directions of positive curvature that leave the set unchanged, and a move to
    the edge of the feasible set along such a direction of negative curvature, or of
    no curvature and a slope. Where none of these changes a variable by more than
    `POINT_TOLERANCE`, the limits and inequalities of the set whose multipliers are
    not clearly positive are released, in every combination, and the model is
    minimized again: a move that takes each released member into its feasible side
    shows that the point is not a minimum [2]_. A point with no move left satisfies
    the second-order conditions [1]_ to within `POINT_TOLERANCE`, and is converged if
    it is also feasible. Its multipliers are those of the stationary point of the
    model, which is closer than that tolerance.

    A move is cut where it meets a limit or the linearization of a constraint outside
    the working set, and is taken only as far as it lowers the l1 merit function [2]_.
    A step to the stationary point that is cut, or that restores a violated
    constraint, is taken however short it is.

    A curvature or a slope is taken as zero when it is smaller than the rounding
    error of the terms it is computed from. Along a direction whose curvature is lost
    in this way, about 1e-14 of a larger curvature coupled to it, only the slope is
    tested.

    References
    ----------
    .. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006), Theorems 12.5 and 12.6. DOI 10.1007/978-0-387-40065-5
    .. [2] Ibid., Algorithms 16.3 and 18.3, and equation 18.36.
    .. [3] Ibid., Section 16.2.
    """
    point = _on_limits(point)
    penalty = 0.0
    step_count = 0
    while True:
        expansion = _expand(problem, point, objective_scale)
        if not expansion.is_finite:
            return _unconverged(expansion, step_count, MESSAGE_NOT_FINITE)
        assessment = _assess(expansion)
        if assessment.move is None:
            return _settle(expansion, assessment, step_count)
        if step_count >= step_limit:
            return _unconverged(expansion, step_count, MESSAGE_LIMIT)
        step = assessment.move * _feasible_fraction(
            expansion, assessment.move, assessment.is_blocking
        )
        penalty = _penalty(expansion, assessment.multipliers, step, penalty)
        accepted = _descend(problem, expansion, step, penalty, objective_scale)
        if accepted is None:
            is_infeasible = _largest_violation(expansion) > FEASIBILITY_TOLERANCE
            message = MESSAGE_INFEASIBLE if is_infeasible else MESSAGE_NO_DECREASE
            return _unconverged(expansion, step_count, message)
        point = _on_limits(accepted)
        step_count += 1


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
        The point as not converged, with a zero for every multiplier.
    """
    return Refinement(
        point=expansion.point,
        multipliers=np.zeros(expansion.margins.size),
        converged=False,
        step_count=step_count,
        message=message,
    )


def _settle(expansion: _Expansion, assessment: _Assessment, step_count: int) -> Refinement:
    """Report a point that no move improves.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    assessment : _Assessment
        The outcome of the second-order test there, with no move.
    step_count : int
        Number of steps taken.

    Returns
    -------
    Refinement
        The point as converged if it is feasible and every way of leaving it was
        examined, and as not converged otherwise.
    """
    if not assessment.is_verified:
        return _unconverged(expansion, step_count, MESSAGE_UNVERIFIED)
    if _largest_violation(expansion) > FEASIBILITY_TOLERANCE:
        return _unconverged(expansion, step_count, MESSAGE_INFEASIBLE)
    return Refinement(
        point=expansion.point,
        multipliers=assessment.multipliers,
        converged=True,
        step_count=step_count,
        message=MESSAGE_VERIFIED,
    )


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
    return _Expansion(
        point=point,
        magnitude=np.abs(problem.offsets + point),
        value=value,
        gradient=gradient,
        hessian=hessian,
        margins=margins,
        jacobian=jacobian,
        margins_hessian=margins_hessian,
        is_equality=problem.is_equality,
        is_finite=is_finite,
    )


def _violations(
    margins: NDArray[np.float64], is_equality: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Compute by how much each constraint is violated.

    Parameters
    ----------
    margins : NDArray[np.float64]
        The scaled margin of every constraint, dimensionless.
    is_equality : NDArray[np.bool_]
        Which constraints are equalities.

    Returns
    -------
    NDArray[np.float64]
        The size of the margin of each equality and of each negative margin of an
        inequality, dimensionless, and zero for an inequality that holds.
    """
    return np.asarray(
        np.where(is_equality, np.abs(margins), np.maximum(-margins, 0.0)), dtype=np.float64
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
        The largest scaled violation, dimensionless, or zero if there is no constraint.
    """
    violations = _violations(expansion.margins, expansion.is_equality)
    return float(np.max(violations, initial=0.0))


def _assess(expansion: _Expansion) -> _Assessment:
    """Test the second-order conditions for a local minimum at a point.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.

    Returns
    -------
    _Assessment
        A move that lowers the quadratic model of the Lagrangian, on the working set
        of the point or after releasing some of its members into the feasible side.
        If there is none, the multipliers of the constraints.
    """
    point = expansion.point
    is_free = (point > 0.0) & (point < 1.0)
    reach = np.sum(np.abs(expansion.jacobian), axis=1)
    is_active = expansion.is_equality | (expansion.margins <= ACTIVE_TOLERANCE * reach)
    is_blocking = ~expansion.is_equality & ~is_active

    base = _solve(expansion, is_free, is_active)
    if base.moves:
        return _Assessment(base.moves[0], is_blocking, base.multipliers, True)
    # A step to the stationary point that is too short to count is still taken where a
    # limit or a constraint outside the working set stops it, since that one belongs
    # to the set, and where the point is not feasible and the step makes it more so.
    is_stopped = _feasible_fraction(expansion, base.step, is_blocking) < 1.0
    is_infeasible = _largest_violation(expansion) > FEASIBILITY_TOLERANCE
    if is_stopped or (is_infeasible and _removed_violation(expansion, base.step) > 0.0):
        return _Assessment(base.step, is_blocking, base.multipliers, True)
    return _release(expansion, base, is_free, is_active)


def _release(
    expansion: _Expansion,
    base: _Solution,
    is_free: NDArray[np.bool_],
    is_active: NDArray[np.bool_],
) -> _Assessment:
    """Look for a way down from a point that is stationary on its working set.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    base : _Solution
        The model minimized on the working set of the point, with no move.
    is_free : NDArray[np.bool_]
        Which variables are not on a limit.
    is_active : NDArray[np.bool_]
        Which constraints are in the working set.

    Returns
    -------
    _Assessment
        A move that lowers the model after some limits and inequalities are released,
        and that takes each of those into its feasible side. If there is none, the
        multipliers of a working set in which no limit or inequality pulls the wrong
        way, or failing that those of the whole set with the wrong ones set to zero.

    Notes
    -----
    The members released are those whose multiplier is not clearly positive, or every
    limit and inequality of the set if one of them pulls the wrong way, since the
    multipliers then do not tell which members hold the point. Up to `_RELEASE_LIMIT`
    members are released in every combination. Beyond that only each one alone and
    all of them together are released, and the point counts as examined only if
    releasing all of them leaves the model with no move at all and a set of
    multipliers without a wrong sign was found.
    """
    is_inequality = ~expansion.is_equality
    limit_sign = np.where(expansion.point <= 0.0, 1.0, -1.0)
    limit_tolerance, constraint_tolerance = _multiplier_tolerances(expansion, base)

    def _has_valid_signs(solution: _Solution, fixed: NDArray[np.bool_]) -> bool:
        """Tell whether no limit or inequality of a working set pulls the wrong way."""
        limits_hold = bool(np.all((limit_sign * solution.pull)[fixed] >= -limit_tolerance[fixed]))
        return limits_hold and bool(
            np.all(solution.multipliers[is_inequality] >= -constraint_tolerance[is_inequality])
        )

    # Where the whole set has a wrong sign its multipliers do not tell which members
    # hold the point, so that every one of them may be released.
    is_base_valid = _has_valid_signs(base, ~is_free)
    limit_pull = limit_sign * base.pull
    weak_limits = np.flatnonzero(~is_free & ((limit_pull <= limit_tolerance) | (not is_base_valid)))
    weak_constraints = np.flatnonzero(
        is_active
        & is_inequality
        & (expansion.margins >= -FEASIBILITY_TOLERANCE)
        & ((base.multipliers <= constraint_tolerance) | (not is_base_valid))
    )
    pulls = np.concatenate([limit_pull[weak_limits], base.multipliers[weak_constraints]])
    members = [(True, int(index)) for index in weak_limits]
    members += [(False, int(index)) for index in weak_constraints]
    ordered = [members[position] for position in np.argsort(pulls, kind="stable")]

    reported = base.multipliers if is_base_valid else None
    is_exhaustive = len(ordered) <= _RELEASE_LIMIT
    has_unexamined_move = False
    for released in _combinations(ordered, is_exhaustive):
        released_limits = np.zeros(is_free.size, dtype=bool)
        released_limits[[index for is_limit, index in released if is_limit]] = True
        released_constraints = np.zeros(is_active.size, dtype=bool)
        released_constraints[[index for is_limit, index in released if not is_limit]] = True
        still_active = is_active & ~released_constraints
        solution = _solve(expansion, is_free | released_limits, still_active)
        for move in solution.moves:
            stays_within_limits = bool(np.all((limit_sign * move)[released_limits] >= 0.0))
            margin_rates = (expansion.jacobian @ move)[released_constraints]
            if stays_within_limits and bool(np.all(margin_rates >= 0.0)):
                return _Assessment(move, is_inequality & ~still_active, base.multipliers, True)
        has_unexamined_move = bool(solution.moves)
        is_explained = not solution.moves and _has_valid_signs(
            solution, ~(is_free | released_limits)
        )
        if reported is None and is_explained:
            reported = solution.multipliers

    is_verified = is_exhaustive or (not has_unexamined_move and reported is not None)
    multipliers = base.multipliers if reported is None else reported
    multipliers = np.where(is_inequality, np.maximum(multipliers, 0.0), multipliers)
    return _Assessment(None, is_inequality & ~is_active, multipliers, is_verified)


def _combinations(
    members: list[tuple[bool, int]], is_exhaustive: bool
) -> Iterator[tuple[tuple[bool, int], ...]]:
    """List the groups of working-set members to release together.

    Parameters
    ----------
    members : list of tuple[bool, int]
        The members that may be released: whether each is a limit, and its index.
    is_exhaustive : bool
        Whether to list every group, or only the single members and then all of them.

    Yields
    ------
    tuple of tuple[bool, int]
        One group, the smallest groups first.
    """
    sizes = range(1, len(members) + 1) if is_exhaustive else (1, len(members))
    for size in sizes:
        yield from combinations(members, size)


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
        lower the model: that step if it is longer than `POINT_TOLERANCE`, then the
        moves of unit largest component along directions of negative curvature, or of
        no curvature and a slope.

    Notes
    -----
    The step brings each equality of the working set back to zero in its
    linearization. An inequality of the set is brought back only if it is violated:
    otherwise the step keeps it where it is, and does not move the point onto it.
    """
    free = np.flatnonzero(is_free)
    active = np.flatnonzero(is_active)
    gradient = expansion.gradient[free]
    jacobian = expansion.jacobian[np.ix_(active, free)]
    row_sizes = np.linalg.norm(jacobian, axis=1)
    row_scales = np.where(row_sizes > 0.0, row_sizes, 1.0)

    # Null-space method: the gradients of the independent active constraints span the
    # range directions, and the tangent directions leave those constraints unchanged.
    orthogonal, triangle, order = qr((jacobian / row_scales[:, None]).T, pivoting=True)
    pivots = np.abs(np.diag(triangle))
    rank = int(np.sum(pivots > _RANK_TOLERANCE * np.max(pivots, initial=0.0)))
    range_directions, tangent = orthogonal[:, :rank], orthogonal[:, rank:]
    independent = order[:rank]
    corner = triangle[:rank, :rank]

    to_multipliers = solve_triangular(corner, range_directions.T) / row_scales[independent, None]
    multiplier_map = np.zeros((is_active.size, is_free.size))
    multiplier_map[np.ix_(active[independent], free)] = to_multipliers
    multipliers = multiplier_map @ expansion.gradient
    hessian = expansion.hessian - np.einsum("i,ijk->jk", multipliers, expansion.margins_hessian)

    # An equality is brought back to zero. An inequality of the working set is kept
    # where it is, unless it is violated: the point is not moved onto it.
    targets = np.where(expansion.is_equality, expansion.margins, np.minimum(expansion.margins, 0.0))
    free_hessian = hessian[np.ix_(free, free)]
    scaled_margins = (targets[active] / row_scales)[independent]
    to_constraints = -range_directions @ solve_triangular(corner, scaled_margins, trans="T")
    slope_terms = (
        np.abs(free_hessian) @ (expansion.magnitude[free] + np.abs(to_constraints))
        + np.abs(gradient)
        + np.abs(multipliers[active]) @ np.abs(jacobian)
    )
    newton, escapes = _tangent_moves(
        free_hessian, tangent, gradient + free_hessian @ to_constraints, slope_terms
    )

    moves = []
    step = np.zeros(is_free.size)
    step[free] = to_constraints + newton
    if np.max(np.abs(step), initial=0.0) > POINT_TOLERANCE:
        moves.append(step)
    for escape in escapes:
        move = np.zeros(is_free.size)
        move[free] = escape
        moves.append(move)
    # At the stationary point of the model the gradient has changed by the curvature
    # along the step, and the multipliers with it.
    settled_gradient = expansion.gradient + hessian @ step
    settled_multipliers = multiplier_map @ settled_gradient
    pull = settled_gradient - settled_multipliers @ expansion.jacobian
    return _Solution(moves, step, settled_multipliers, pull, hessian, multiplier_map)


def _tangent_moves(
    hessian: NDArray[np.float64],
    tangent: NDArray[np.float64],
    slope: NDArray[np.float64],
    slope_terms: NDArray[np.float64],
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Minimize a quadratic along the directions that keep the active constraints.

    Parameters
    ----------
    hessian : NDArray[np.float64]
        The second derivatives of the Lagrangian for the free variables.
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
        then those of no curvature and a slope. Each points downhill. A direction of
        negative curvature is given both ways if its stationary point is within
        `POINT_TOLERANCE`, where the slope does not tell them apart.
    """
    if tangent.shape[1] == 0:
        return np.zeros(tangent.shape[0]), []
    reduced = tangent.T @ hessian @ tangent
    reduced_size = np.abs(tangent).T @ np.abs(hessian) @ np.abs(tangent)
    # Each tangent direction is scaled by its own curvature before the curvatures are
    # found, so that a steep direction does not hide a weak one it is not coupled to.
    diagonal = np.abs(np.diag(reduced))
    floor = _SCALE_FLOOR * np.max(diagonal)
    scales = np.sqrt(np.where(diagonal > floor, diagonal, np.where(floor > 0.0, floor, 1.0)))
    curvatures, vectors = np.linalg.eigh(reduced / np.outer(scales, scales))
    directions = tangent @ (vectors / scales[:, None])
    curvature_noise = _CURVATURE_NOISE * np.einsum(
        "ji,jk,ki->i", np.abs(vectors), reduced_size / np.outer(scales, scales), np.abs(vectors)
    )
    slopes = directions.T @ slope
    has_slope = np.abs(slopes) > _SLOPE_NOISE * (np.abs(directions).T @ slope_terms)
    is_positive = curvatures > curvature_noise
    is_negative = curvatures < -curvature_noise

    safe_curvatures = np.where(is_positive | is_negative, curvatures, 1.0)
    to_stationary = -slopes / safe_curvatures
    newton = directions @ np.where(is_positive & has_slope, to_stationary, 0.0)

    lengths = np.max(np.abs(directions), axis=0)
    is_at_stationary = np.abs(to_stationary) * lengths <= POINT_TOLERANCE
    escapes = []
    for index in np.flatnonzero(is_negative):
        unit = directions[:, index] / lengths[index]
        downhill = -np.sign(slopes[index]) * unit
        escapes += [unit, -unit] if is_at_stationary[index] or not has_slope[index] else [downhill]
    for index in np.flatnonzero(~is_positive & ~is_negative & has_slope):
        escapes.append(-np.sign(slopes[index]) * directions[:, index] / lengths[index])
    return newton, escapes


def _feasible_fraction(
    expansion: _Expansion, move: NDArray[np.float64], is_blocking: NDArray[np.bool_]
) -> float:
    """Find how much of a move can be taken before a limit or a constraint stops it.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    move : NDArray[np.float64]
        The move, in scaled variables.
    is_blocking : NDArray[np.bool_]
        Which constraints may stop it.

    Returns
    -------
    float
        The largest fraction of the move, between 0 and 1, that keeps every variable
        within its limits and, to first order, every blocking constraint satisfied.
    """
    room = np.where(move > 0.0, 1.0 - expansion.point, expansion.point)
    margin_change = expansion.jacobian @ move
    is_approached = is_blocking & (margin_change < 0.0)
    needed = np.concatenate([np.abs(move), -margin_change[is_approached]])
    available = np.concatenate([room, np.maximum(expansion.margins[is_approached], 0.0)])
    is_limiting = needed > available
    return float(np.min(available[is_limiting] / needed[is_limiting], initial=1.0))


def _penalty(
    expansion: _Expansion,
    multipliers: NDArray[np.float64],
    step: NDArray[np.float64],
    previous: float,
) -> float:
    """Choose the weight of the constraint violations in the merit function.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    multipliers : NDArray[np.float64]
        The multiplier of each constraint for the scaled problem.
    step : NDArray[np.float64]
        The step to be judged, in scaled variables.
    previous : float
        The weight used for the previous step.

    Returns
    -------
    float
        The largest of the previous weight, twice the largest multiplier, and the
        weight for which the step lowers the linearized merit function by half the
        violation it removes (Nocedal and Wright, equation 18.36).
    """
    weight = max(previous, 2.0 * float(np.max(np.abs(multipliers), initial=0.0)))
    removed = _removed_violation(expansion, step)
    rise = float(expansion.gradient @ step)
    if removed > 0.0 and rise > 0.0:
        weight = max(weight, 2.0 * rise / removed)
    return weight


def _removed_violation(expansion: _Expansion, step: NDArray[np.float64]) -> float:
    """Compute how much constraint violation a step removes to first order.

    Parameters
    ----------
    expansion : _Expansion
        The problem at the point.
    step : NDArray[np.float64]
        The step, in scaled variables.

    Returns
    -------
    float
        The sum of the violations at the point minus the sum after the step, with the
        margins taken as linear in the step. Dimensionless.
    """
    before = _violations(expansion.margins, expansion.is_equality)
    after = _violations(expansion.margins + expansion.jacobian @ step, expansion.is_equality)
    return float(np.sum(before) - np.sum(after))


def _descend(
    problem: ScaledProblem,
    expansion: _Expansion,
    step: NDArray[np.float64],
    penalty: float,
    objective_scale: float,
) -> NDArray[np.float64] | None:
    """Take as much of a step as lowers the l1 merit function.

    Parameters
    ----------
    problem : ScaledProblem
        The problem.
    expansion : _Expansion
        The problem at the point the step starts from.
    step : NDArray[np.float64]
        The step, in scaled variables.
    penalty : float
        The weight of the constraint violations in the merit function.
    objective_scale : float
        The scale of the minimized quantity, in its units.

    Returns
    -------
    NDArray[np.float64] or None
        The point after the largest of the step, half of it, a quarter of it and so
        on for which the merit function, the scaled minimized quantity plus the
        weighted sum of the violations, falls by `_DECREASE_FRACTION` of its linear
        prediction, to within the rounding error of the quantity. None if no such
        fraction is found.
    """
    violation = float(np.sum(_violations(expansion.margins, expansion.is_equality)))
    predicted = min(
        float(expansion.gradient @ step) - penalty * _removed_violation(expansion, step), 0.0
    )
    for halving in range(_HALVING_LIMIT):
        fraction = 0.5**halving
        trial = expansion.point + fraction * step
        jax_trial = jnp.asarray(trial)
        value = float(problem.objective_and_gradient(jax_trial)[0]) / objective_scale
        margins = np.asarray(problem.margins(jax_trial), dtype=np.float64)
        change = (
            value
            - expansion.value
            + penalty * (float(np.sum(_violations(margins, expansion.is_equality))) - violation)
        )
        noise = _VALUE_NOISE * (abs(value) + abs(expansion.value))
        if change <= _DECREASE_FRACTION * fraction * predicted + noise:
            return trial
    return None
