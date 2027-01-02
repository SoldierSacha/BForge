"""Tests of the second-order verification and refinement of an optimum.

`optimize` exercises `refine` on whole problems. These tests give it scaled problems
written by hand, at starting points that the optimizer run before it reaches only by
chance: a hair away from a limit, from a constraint or from a saddle, and outside the
constraints. Each expected value is derived in the test.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from fractions import Fraction
from functools import partial
from itertools import combinations, count
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from scipy.optimize import linprog, minimize_scalar

import bforge._active_set as active_set
from bforge._active_set import (
    ACTIVE_TOLERANCE,
    FEASIBILITY_TOLERANCE,
    MESSAGE_INFEASIBLE,
    MESSAGE_LIMIT,
    MESSAGE_NO_DECREASE,
    MESSAGE_UNVERIFIED,
    MESSAGE_VERIFIED,
    POINT_TOLERANCE,
    ScaledProblem,
    _assess,
    _Assessment,
    _balance_program,
    _balanced_ranges,
    _Candidate,
    _closest_step,
    _closing_step,
    _combinations,
    _conclusion,
    _corrected,
    _dependence,
    _dependent_members,
    _Descent,
    _exact_largest,
    _exact_shares,
    _expand,
    _falling_moves,
    _floats,
    _furthest,
    _has_other_curvature,
    _has_slope,
    _has_valid_signs,
    _held_point,
    _inward,
    _is_within_rounding,
    _kept_ranges,
    _largest_fall,
    _leaves_a_limit,
    _Leeway,
    _lowest_point,
    _margin_allowances,
    _may_fall,
    _moved_model,
    _multiplier_ranges,
    _multiplier_tolerances,
    _multipliers_once_held,
    _open_directions,
    _open_lagrangian,
    _OpenLagrangian,
    _point_below,
    _principal_moves,
    _range_programs,
    _Record,
    _release,
    _rescue,
    _restore,
    _restored,
    _second_order_reach,
    _settling_step,
    _SharedWork,
    _shares_to_the_letter,
    _solve,
    _SolvedSets,
    _steadiest_part,
    _Taken,
    _Trial,
    _trial,
    _try_move,
    _unchanging_directions,
    _value_terms,
    _variable_allowances,
    _ways_down,
    _within_limits,
    _working_set,
    feasible_point,
    refine,
)

ScalarFunction = Callable[[jax.Array], jax.Array]
EPSILON = float(np.finfo(np.float64).eps)


def scaled_problem(
    variable_count: int,
    objective: ScalarFunction,
    margins: Sequence[ScalarFunction] = (),
    is_equality: Sequence[bool] = (),
) -> ScaledProblem:
    """Build a problem in variables that already run from 0 to 1."""

    def all_margins(point: jax.Array) -> jax.Array:
        values = [margin(point) for margin in margins]
        return jnp.stack(values) if values else jnp.zeros((0,))

    return ScaledProblem(
        objective_and_gradient=jax.value_and_grad(objective),
        objective_hessian=jax.hessian(objective),
        margins=all_margins,
        margins_jacobian=jax.jacfwd(all_margins),
        margins_hessian=jax.jacfwd(jax.jacfwd(all_margins)),
        is_equality=np.array(is_equality, dtype=bool),
        offsets=np.zeros(variable_count),
    )


def test_a_short_step_that_a_limit_stops_puts_the_variable_on_the_limit() -> None:
    # (u + 1e-8)**2 falls towards u = -1e-8, outside the limits 0 and 1, so its minimum
    # is the lower limit. From u = 5e-9 the Newton step is -1.5e-8, shorter than the
    # tolerance on a step, but it crosses the limit: the point is not converged until
    # the variable is on it.
    problem = scaled_problem(1, lambda point: (point[0] + 1.0e-8) ** 2)

    result = refine(problem, np.array([5.0e-9]), 1.0, 10)

    assert POINT_TOLERANCE > 1.5e-8
    assert result.converged
    assert result.point[0] == 0.0
    assert result.step_count == 1


def test_a_short_step_that_restores_a_steep_constraint_is_taken() -> None:
    # Minimize u subject to 100 (u - 1/2) >= 0, from u = 1/2 - 4e-8. The margin there
    # is -4e-6, a violation, although the step back to the constraint, 4e-8, is shorter
    # than the tolerance on a step. The optimum is u = 1/2, where the gradient 1 equals
    # the multiplier times the gradient 100 of the margin: a multiplier of 0.01.
    problem = scaled_problem(
        1, lambda point: point[0], [lambda point: 100.0 * (point[0] - 0.5)], [False]
    )

    result = refine(problem, np.array([0.5 - 4.0e-8]), 1.0, 10)

    assert POINT_TOLERANCE > 4.0e-8
    assert result.converged
    assert_allclose(result.point, [0.5], rtol=1e-12)
    assert_allclose(result.multipliers, [0.01], rtol=1e-9)


def test_a_step_may_raise_the_minimized_quantity_to_meet_a_constraint() -> None:
    # Minimize u0**2 + u1**2 subject to u0 + u1 >= 1.2, from (0.2, 0.2), which violates
    # the constraint by 0.8. By symmetry the optimum is (0.6, 0.6), where the cost,
    # 0.72, is higher than the 0.08 at the start. There the gradient (1.2, 1.2) equals
    # the multiplier times the gradient (1, 1) of the margin: a multiplier of 1.2.
    problem = scaled_problem(
        2,
        lambda point: point[0] ** 2 + point[1] ** 2,
        [lambda point: point[0] + point[1] - 1.2],
        [False],
    )

    result = refine(problem, np.array([0.2, 0.2]), 1.0, 10)

    assert result.converged
    assert result.message == MESSAGE_VERIFIED
    assert_allclose(result.point, [0.6, 0.6], rtol=1e-9)
    assert_allclose(result.multipliers, [1.2], rtol=1e-9)


def test_the_scale_of_the_minimized_quantity_scales_the_multipliers() -> None:
    # The same problem with the cost measured in units of 4: the point does not move
    # and the multiplier is 1.2 / 4.
    problem = scaled_problem(
        2,
        lambda point: point[0] ** 2 + point[1] ** 2,
        [lambda point: point[0] + point[1] - 1.2],
        [False],
    )

    result = refine(problem, np.array([0.2, 0.2]), 4.0, 10)

    assert result.converged
    assert_allclose(result.point, [0.6, 0.6], rtol=1e-9)
    assert_allclose(result.multipliers, [0.3], rtol=1e-9)


def test_with_no_step_allowed_a_point_is_only_tested() -> None:
    # (u - 0.3)**2 has its minimum at u = 0.3.
    problem = scaled_problem(1, lambda point: (point[0] - 0.3) ** 2)

    at_the_minimum = refine(problem, np.array([0.3]), 1.0, 0)
    away_from_it = refine(problem, np.array([0.7]), 1.0, 0)

    assert at_the_minimum.converged
    assert at_the_minimum.step_count == 0
    assert not away_from_it.converged
    assert away_from_it.message == MESSAGE_LIMIT
    assert_allclose(away_from_it.point, [0.7], rtol=1e-15)
    assert_allclose(away_from_it.multipliers, [], rtol=1e-15)


def test_a_variable_within_rounding_of_a_limit_is_put_on_it() -> None:
    # u0 + (u1 - 0.3)**2 is smallest at u0 = 0, the lower limit, and u1 = 0.3. A start
    # 1e-12 inside each limit of u0 is taken as on that limit: from the lower one
    # nothing moves, and from the upper one the slope leads to the lower one.
    problem = scaled_problem(2, lambda point: point[0] + (point[1] - 0.3) ** 2)

    from_lower = refine(problem, np.array([1.0e-12, 0.3]), 1.0, 10)
    from_upper = refine(problem, np.array([1.0 - 1.0e-12, 0.3]), 1.0, 10)

    assert from_lower.converged
    assert from_lower.step_count == 0
    assert from_lower.point[0] == 0.0
    assert from_upper.converged
    assert from_upper.point[0] == 0.0


def test_a_start_on_a_limit_that_violates_a_constraint_is_brought_back() -> None:
    # Minimize -u subject to 1/2 - u >= 0, from u = 1, the upper limit, where the
    # constraint is violated by 1/2. The optimum is u = 1/2, where the gradient -1
    # equals the multiplier times the gradient -1 of the margin: a multiplier of 1.
    problem = scaled_problem(1, lambda point: -point[0], [lambda point: 0.5 - point[0]], [False])

    result = refine(problem, np.array([1.0]), 1.0, 10)

    assert result.converged
    assert_allclose(result.point, [0.5], rtol=1e-12)
    assert_allclose(result.multipliers, [1.0], rtol=1e-9)


def test_constraints_that_no_point_satisfies_are_reported() -> None:
    # u >= 3/4 and u <= 1/4 cannot both hold. The point of least violation is not
    # feasible, and the start is returned as it is.
    problem = scaled_problem(
        1,
        lambda point: point[0],
        [lambda point: point[0] - 0.75, lambda point: 0.25 - point[0]],
        [False, False],
    )

    result = refine(problem, np.array([0.9]), 1.0, 10)

    assert not result.converged
    assert result.message == MESSAGE_INFEASIBLE
    assert_allclose(result.point, [0.9], rtol=1e-15)


def test_a_feasible_point_is_looked_for_from_a_point_within_the_limits() -> None:
    # u0 + u1 >= 3/2 from the middle of the limits, where it is 1/2 short: the nearest
    # point that meets it is (3/4, 3/4). With u0 + u1 <= 1/2 beside it there is none.
    def total(point: jax.Array) -> jax.Array:
        return point[0] + point[1]

    reachable = scaled_problem(2, total, [lambda point: total(point) - 1.5], [False])
    contradictory = scaled_problem(
        2, total, [lambda point: total(point) - 1.5, lambda point: 0.5 - total(point)], [False] * 2
    )
    middle = np.array([0.5, 0.5])

    reached = feasible_point(reachable, middle)

    assert reached is not None
    assert_allclose(reached, [0.75, 0.75], rtol=1e-7)
    assert feasible_point(contradictory, middle) is None


def test_a_start_from_which_the_search_of_scipy_raises_is_brought_back() -> None:
    # Issue 109: minimize -2 u0 - u1 - u1**2 subject to u0 + u1 <= c = 1.0000003, from
    # (1, 4.133e-7), which is on the upper limit of u0 and violates the constraint by
    # 1.1e-7. From there SciPy's least_squares, in its version 1.18.1, raises ValueError,
    # "`x` is not within the trust region", and the refinement raised it too. The error
    # depends on the rounding of the margin: it is c - (u0 + u1) here, as in the battery
    # that found it, and with c - u0 - u1, which is 4e-17 more at the start, SciPy raises
    # nothing.
    #
    # On the constraint the cost is -2 c + u1 - u1**2, which rises with u1 below 1/2, and
    # u0 = c - u1 is within its limit from u1 = c - 1 on. So the corner (1, c - 1) is a
    # minimum: the constraint has the gradient -(1, 1), and its multiplier balances the
    # derivative of the cost along u1, -1 - 2 (c - 1), which makes it 1 + 2 (c - 1).
    ceiling = 1.0000003
    problem = scaled_problem(
        2,
        lambda point: -2.0 * point[0] - point[1] - point[1] ** 2,
        [lambda point: ceiling - (point[0] + point[1])],
        [False],
    )

    result = refine(problem, np.array([1.0, 4.133105495225391e-07]), 1.0, 40)

    assert result.converged
    assert result.point[0] == 1.0
    assert_allclose(result.point[1], ceiling - 1.0, rtol=1e-6)
    assert_allclose(result.multipliers, [1.0 + 2.0 * (ceiling - 1.0)], rtol=1e-9)


def test_newton_steps_start_from_the_point_given_where_the_search_of_scipy_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Whatever SciPy's search does at the start of issue 109 in another version: with a
    # search that always raises, the point is brought back by Newton steps from where
    # it is. For u0 + u1 >= 3/2 from (0.9, 0.2) the constraint is 0.4 short, and the
    # shortest step that meets it would raise both variables by 0.2, which takes the
    # first beyond its limit. Within the limits the shortest raises the first by 0.1 and
    # the second by 0.3, and ends at (1, 1/2). From the origin it would end at
    # (3/4, 3/4).
    def raising(*_: Any, **__: Any) -> Any:
        raise ValueError("`x` is not within the trust region.")

    monkeypatch.setattr(active_set, "least_squares", raising)
    problem = scaled_problem(
        2,
        lambda point: point[0],
        [lambda point: point[0] + point[1] - 1.5],
        [False],
    )

    reached = feasible_point(problem, np.array([0.9, 0.2]))

    assert reached is not None
    assert_allclose(reached, [1.0, 0.5], rtol=1e-12)


def test_a_point_within_tolerance_of_a_constraint_that_holds_it_is_put_on_it() -> None:
    # Minimize u subject to 100 (u - 1/2) >= 0, from u = 1/2 + 4e-8. The start is
    # within the tolerance on a step of the constraint, which holds it with the
    # multiplier 1 / 100, since the gradient of the cost is 1 and that of the margin
    # is 100. The optimum is on the constraint itself, at u = 1/2.
    problem = scaled_problem(
        1, lambda point: point[0], [lambda point: 100.0 * (point[0] - 0.5)], [False]
    )

    result = refine(problem, np.array([0.5 + 4.0e-8]), 1.0, 10)

    assert POINT_TOLERANCE > 4.0e-8
    assert result.converged
    assert_allclose(result.point, [0.5], rtol=1e-14)
    assert_allclose(result.multipliers, [0.01], rtol=1e-9)


def test_a_point_within_rounding_of_a_constraint_that_holds_it_is_left_there() -> None:
    # The same problem from u = 1/2 + 5e-12. The step onto the constraint is shorter
    # than the 1e-9 within which a variable is put on a limit: the point counts as
    # on the constraint, and no step is taken for the 5e-12 that it would gain.
    problem = scaled_problem(
        1, lambda point: point[0], [lambda point: 100.0 * (point[0] - 0.5)], [False]
    )

    result = refine(problem, np.array([0.5 + 5.0e-12]), 1.0, 10)

    assert ACTIVE_TOLERANCE > 5.0e-12
    assert result.converged
    assert result.step_count == 0
    assert_allclose(result.point, [0.5 + 5.0e-12], rtol=1e-15)
    assert_allclose(result.multipliers, [0.01], rtol=1e-9)


def test_a_variable_within_tolerance_of_a_limit_that_stops_the_way_down_is_put_on_it() -> None:
    # -(u0 - u1 + 1/2)**2 + 3 u0 with both variables between 0 and 1, from
    # (5e-8, 1/2 + 5e-8). The gradient there is (3, 0): the cost falls as u0 does,
    # but u0 is only 5e-8 from its lower limit, less than the tolerance on a step.
    # Once u0 is on that limit the cost is -(1/2 - u1)**2, which falls away from
    # u1 = 1/2: from just above it, to u1 = 1, where the cost is -1/4. There the
    # gradient (4, -1) pushes both variables against their limits.
    problem = scaled_problem(2, lambda point: -((point[0] - point[1] + 0.5) ** 2) + 3.0 * point[0])

    result = refine(problem, np.array([5.0e-8, 0.5 + 5.0e-8]), 1.0, 10)

    assert POINT_TOLERANCE > 5.0e-8
    assert result.converged
    assert_allclose(result.point, [0.0, 1.0], rtol=0.0, atol=1e-12)


def test_a_saddle_on_a_limit_is_left_from_within_tolerance_of_it() -> None:
    # (u0 - 1/2)**2 - 4 (u0 - 1/2) u1 with both variables between 0 and 1. At
    # (1/2, 0) the gradient vanishes, but along u0 - 1/2 = 2 u1 the cost is
    # -4 u1**2: a saddle on the lower limit of u1. For u0 > 1/2 the cost falls as
    # u1 grows, so u1 = 1, and then (u0 - 1/2)**2 - 4 (u0 - 1/2) falls as u0 grows:
    # the minimum is (1, 1), where the cost is 1/4 - 2 = -7/4. A start 1e-10 from
    # the saddle has a slope, far below any tolerance, that points the other way.
    problem = scaled_problem(
        2, lambda point: (point[0] - 0.5) ** 2 - 4.0 * (point[0] - 0.5) * point[1]
    )

    for start in ([0.5, 0.0], [0.5 - 1.0e-10, 0.0], [0.5 + 1.0e-10, 0.0]):
        result = refine(problem, np.array(start), 1.0, 20)

        assert result.converged
        assert_allclose(result.point, [1.0, 1.0], rtol=0.0, atol=1e-12)


def test_a_saddle_on_a_limit_with_curvature_everywhere_is_left() -> None:
    # 50 (u0 - 1/2)**2 + 10 (u0 - 1/2) u1 - u1**2 / 2 with both variables between 0
    # and 1. Along u0 - 1/2 = -u1 / 10 the cost is -u1**2: (1/2, 0) is a saddle on
    # the lower limit of u1. With u1 = 1 the cost 50 a**2 + 10 a - 1/2 in
    # a = u0 - 1/2 is smallest at a = -1/10, where it is -1: the minimum is (0.4, 1).
    problem = scaled_problem(
        2,
        lambda point: (
            50.0 * (point[0] - 0.5) ** 2 + 10.0 * (point[0] - 0.5) * point[1] - 0.5 * point[1] ** 2
        ),
    )

    for start in ([0.5, 0.0], [0.5 + 5.0e-8, 0.0]):
        result = refine(problem, np.array(start), 1.0, 20)

        assert result.converged
        assert_allclose(result.point, [0.4, 1.0], rtol=1e-9)


@pytest.mark.parametrize("gap", [3.0e-9, 2.0e-8])
def test_a_way_down_that_leaves_a_limit_as_it_reaches_another_is_taken(gap: float) -> None:
    # -u0**2 - u0 u1 + u1**2 / 2 + u0 - u1 with both variables between 0 and 1. Its
    # gradient, (-2 u0 - u1 + 1, -u0 + u1 - 1), vanishes at the corner (0, 1), but
    # along the limit u1 = 1 the cost is -u0**2 - 1/2: the corner is a saddle. At
    # (1, 1) the gradient is (-2, -1), which pushes both variables onto their upper
    # limits: that is a minimum, where the cost is -3/2. It is the only one: the cost
    # has no minimum inside since its second derivatives have both signs, on
    # u0 = 1 it is u1**2 / 2 - 2 u1, which falls all the way to u1 = 1, on u1 = 0 it
    # is u0 - u0**2, smallest at the two ends, where the gradients (1, -1) and
    # (-1, -2) both raise u1, and on u0 = 0 it is u1**2 / 2 - u1, smallest at the
    # saddle. From a start on the limit u0 = 0 and within tolerance of the limit
    # u1 = 1, the cost falls by no more than gap**2 / 2 with u0 held, and the
    # direction of negative curvature takes u0 off its limit and is stopped at once
    # by the limit of u1: a step that must be taken although it is shorter than the
    # tolerance, since the curvature along u1 = 1 can only be followed from there.
    problem = scaled_problem(
        2,
        lambda point: (
            -(point[0] ** 2) - point[0] * point[1] + 0.5 * point[1] ** 2 + point[0] - point[1]
        ),
    )

    result = refine(problem, np.array([0.0, 1.0 - gap]), 1.0, 20)

    assert gap < POINT_TOLERANCE
    assert result.converged
    assert_allclose(result.point, [1.0, 1.0], rtol=0.0, atol=1e-12)


def test_moves_that_change_nothing_are_not_repeated() -> None:
    # -u0 u1 + 2 u0 u2 - u1**2 + 2 u1 u2 - u2**2 - u2 with every variable between 0
    # and 1, from (0.3, 0, 0), where the cost is 0 and stays 0 as u0 moves. At the
    # corner (1, 1, 0) the cost is -1 - 1 = -2 and the gradient (-1, -3, 3) pushes
    # each variable against its limit, so that corner is a minimum. So is (0, 0, 1),
    # with the same cost and the gradient (2, 2, -3).
    problem = scaled_problem(
        3,
        lambda point: (
            -point[0] * point[1]
            + 2.0 * point[0] * point[2]
            - point[1] ** 2
            + 2.0 * point[1] * point[2]
            - point[2] ** 2
            - point[2]
        ),
    )

    result = refine(problem, np.array([0.3, 0.0, 0.0]), 1.0, 50)

    assert result.converged
    assert result.step_count < 10
    assert sorted(result.point.tolist()) in ([0.0, 1.0, 1.0], [0.0, 0.0, 1.0])


def test_a_margin_that_is_not_defined_further_on_stops_the_moves_before_it() -> None:
    # Minimize u subject to sqrt(u - 0.3) + 1 >= 0, which holds wherever it is
    # defined: for u >= 0.3. The cost falls towards u = 0, but no step may end where
    # the margin is not a number. The point closes in on u = 0.3, where the
    # derivative of the margin is infinite, and is never reported as a minimum.
    problem = scaled_problem(
        1, lambda point: point[0], [lambda point: jnp.sqrt(point[0] - 0.3) + 1.0], [False]
    )

    result = refine(problem, np.array([0.5]), 1.0, 200)

    assert not result.converged
    assert 0.3 <= result.point[0] < 0.5


def test_the_shortest_step_to_linear_conditions() -> None:
    # The shortest step for which each of three variables rises by at least 1 is a
    # rise of 1 for each. A rise of at least 1 and a fall of at least 0 for the same
    # variable contradict each other. A search cut after one iteration finds nothing.
    rows = np.eye(3)
    least = np.ones(3)

    shortest = _closest_step(rows, least, 100)

    assert shortest is not None
    assert_allclose(shortest, [1.0, 1.0, 1.0], rtol=1e-12)
    assert _closest_step(np.array([[1.0], [-1.0]]), np.array([1.0, 0.0]), 100) is None
    assert _closest_step(rows, least, 1) is None


@pytest.mark.parametrize("distance", [0.0, 1.0e-10, 1.0e-7, 3.0e-7, 1.0e-5, -1.0e-7])
def test_an_inequality_that_an_equality_only_lets_touch_does_not_hold_the_point(
    distance: float,
) -> None:
    # With x = 2 u0 - 1 and y = 3 u1 - 1, minimize x subject to y = x**2 and y >= 0.
    # On the parabola y is never negative, so the inequality restricts nothing, and x
    # falls to its lower limit: the minimum is x = -1, y = 1, which is u = (0, 2/3).
    # There u0 is held by its limit and u1 is free, and the cost does not depend on
    # u1, so the multiplier of the equality is zero, like that of the inequality.
    # At x = 0 the parabola touches y = 0, where the two gradients are the same, and
    # just beside it they differ by 4 x: a start there is not a minimum either. Of
    # the two it is the equality that is followed, since it always holds: the way
    # along it reaches the minimum in one step, after one onto the inequality where
    # the start is within tolerance of it but not of where the two touch.
    problem = scaled_problem(
        2,
        lambda point: 2.0 * point[0] - 1.0,
        [
            lambda point: (3.0 * point[1] - 1.0) - (2.0 * point[0] - 1.0) ** 2,
            lambda point: 3.0 * point[1] - 1.0,
        ],
        [True, False],
    )
    start = np.array([0.5 + distance / 2.0, (1.0 + distance**2) / 3.0])

    result = refine(problem, start, 1.0, 50)

    assert result.converged
    assert result.step_count <= 2
    assert_allclose(result.point, [0.0, 2.0 / 3.0], rtol=0.0, atol=1e-9)
    assert_allclose(result.multipliers, [0.0, 0.0], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("offset", [0.9e-7, 1.125e-7, 2.0e-7, -1.5e-7])
def test_a_start_just_beyond_the_step_tolerance_of_a_minimum_converges(offset: float) -> None:
    # 3.5 + (u - 0.3)**2 is smallest at u = 0.3. From just beyond the tolerance on a
    # step, the fall to the minimum is offset**2, about 1e-14, which is only a few
    # rounding errors of 3.5: the step is still to be taken, or the start accepted.
    problem = scaled_problem(1, lambda point: 3.5 + (point[0] - 0.3) ** 2)

    result = refine(problem, np.array([0.3 + offset]), 1.0, 50)

    assert result.converged
    assert_allclose(result.point, [0.3], rtol=0.0, atol=POINT_TOLERANCE)


@pytest.mark.parametrize("distance", [0.0, 1.0e-6, 1.0e-5, 1.0e-4, 3.0e-4, -1.0e-5])
def test_two_inequalities_that_only_touch_do_not_hold_the_point(distance: float) -> None:
    # With x = 2 u0 - 1 and y = 3 u1 - 1, minimize x - y subject to y <= x**2 and
    # y >= 0. On y = x**2 the cost x - x**2 falls with x all the way to the lower
    # limit x = -1, where y = 1 and the cost is -2: that is u = (0, 2/3). There x is
    # held by its limit, and for y the gradient of the cost, -1, is balanced by that
    # of the margin x**2 - y, also -1: the multiplier of the first constraint is 1,
    # and the second, far from its bound, has none. At x = 0 the two constraints
    # touch. Just beside it both are within tolerance of holding with equality, but
    # at no point near the start do they both: it is no corner of the feasible set.
    problem = scaled_problem(
        2,
        lambda point: (2.0 * point[0] - 1.0) - (3.0 * point[1] - 1.0),
        [
            lambda point: (2.0 * point[0] - 1.0) ** 2 - (3.0 * point[1] - 1.0),
            lambda point: 3.0 * point[1] - 1.0,
        ],
        [False, False],
    )
    start = np.array([0.5 + distance / 2.0, (1.0 + distance**2) / 3.0])

    result = refine(problem, start, 1.0, 100)

    assert result.converged
    assert_allclose(result.point, [0.0, 2.0 / 3.0], rtol=0.0, atol=1e-9)
    assert_allclose(result.multipliers, [1.0, 0.0], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("distance", [1.0e-6, 1.0e-5, 1.0e-3, 1.0e-2])
def test_an_equality_that_only_touches_a_limit_does_not_hold_the_point(distance: float) -> None:
    # With x = 2 u0 - 1 and y = 2 u1, minimize x subject to y = x**2, where y cannot
    # be negative because of its lower limit. On the parabola x falls to its lower
    # limit -1, where y = 1: that is u = (0, 1/2), and the multiplier of the equality
    # is zero because the cost does not depend on y. The parabola touches the limit
    # of y at x = 0: a start beside it, on the limit or within rounding of it, is not
    # held there, although the limit and the equality leave it no way to first order.
    problem = scaled_problem(
        2,
        lambda point: 2.0 * point[0] - 1.0,
        [lambda point: 2.0 * point[1] - (2.0 * point[0] - 1.0) ** 2],
        [True],
    )
    start = np.array([0.5 + distance / 2.0, distance**2 / 2.0])

    result = refine(problem, start, 1.0, 100)

    assert result.converged
    assert_allclose(result.point, [0.0, 0.5], rtol=0.0, atol=1e-9)
    assert_allclose(result.multipliers, [0.0], rtol=0.0, atol=1e-9)


def test_an_equality_met_within_tolerance_beside_an_inequality_it_touches() -> None:
    # With x = 3 u0 - 3/2 and y = 3 u1 - 3/2, minimize y on the circle
    # x**2 + y**2 = b, with b = 1, subject to x <= 1. The lowest point of the circle
    # is (0, -1), which is u = (1/2, 1/6). The cost there is -sqrt(b), whose
    # derivative with respect to b is -1 / (2 sqrt(b)) = -1/2. The line x = 1 touches
    # the circle at (1, 0): on the way down from above it, the point (1, y) violates
    # the equality by y**2, within tolerance for a small y, yet is no corner to stop at.
    problem = scaled_problem(
        2,
        lambda point: 3.0 * point[1] - 1.5,
        [
            lambda point: (3.0 * point[0] - 1.5) ** 2 + (3.0 * point[1] - 1.5) ** 2 - 1.0,
            lambda point: 1.0 - (3.0 * point[0] - 1.5),
        ],
        [True, False],
    )
    start = np.array([(np.cos(0.01) + 1.5) / 3.0, (np.sin(0.01) + 1.5) / 3.0])

    result = refine(problem, start, 1.0, 100)

    assert result.converged
    assert_allclose(result.point, [0.5, 1.0 / 6.0], rtol=0.0, atol=1e-9)
    assert_allclose(result.multipliers, [-0.5, 0.0], rtol=0.0, atol=1e-9)


def test_a_saddle_beside_a_limit_that_a_variable_has_all_but_reached() -> None:
    # Minimize u H u / 2 + g u subject to 2 u0 - u1 + u2 = 2, with the H and g below.
    # At s = (1, 1/4, 1/4, 0) the gradient H s + g vanishes and the equality holds:
    # the point is stationary with every multiplier zero. But along (-1, -1, 1, 0),
    # which keeps the equality and takes u0 inside its limit, the cost changes by
    # -5 t**2 / 2: it is a saddle. The start is within 3e-8 of it, with u3 not quite
    # on its lower limit, and the direction of negative curvature that the cost has
    # there needs u3 to fall or u0 to rise: only with u3 on its limit, which costs
    # 1e-17, does the way out show.
    #
    # At (1/2, 0, 1, 0) the gradient is (0, 7/4, -1/2, 5/2): u1 and u3 are held by
    # their lower limits and u2 by its upper limit, and u0 is free with no slope, so
    # the multiplier of the equality is zero. The equality and those three limits
    # leave no direction to move in: it is a minimum, where u H u vanishes and the
    # cost is g u = -1/2. The start violates the equality by 2e-8, within tolerance,
    # and u0 ends as far from 1/2 as that allows.
    curvature = jnp.array(
        [
            [0.0, 0.0, 0.0, -1.0],
            [0.0, -1.0, 2.0, -2.0],
            [0.0, 2.0, 0.0, 2.0],
            [-1.0, -2.0, 2.0, 0.0],
        ]
    )
    slope = jnp.array([0.0, -0.25, -0.5, 1.0])

    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * point @ curvature @ point + slope @ point

    problem = scaled_problem(
        4, cost, [lambda point: 2.0 * point[0] - point[1] + point[2] - 2.0], [True]
    )

    result = refine(problem, np.array([1.0 - 4.0e-9, 0.25, 0.25 - 1.0e-8, 2.0e-8]), 1.0, 50)

    assert result.converged
    assert_allclose(result.point, [0.5, 0.0, 1.0, 0.0], rtol=0.0, atol=1e-7)
    assert_allclose(float(cost(jnp.asarray(result.point))), -0.5, rtol=1e-12)
    assert_allclose(result.multipliers, [0.0], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("gap", [3.0e-9, 5.0e-8])
@pytest.mark.parametrize("held_count", [0, 1])
def test_a_saddle_on_a_curved_constraint_beside_a_limit_all_but_reached(
    held_count: int, gap: float
) -> None:
    # Minimize u H u / 2 + g u subject to two curved inequalities, with the matrices
    # below. At s = (0, 1/2, 3/4) the first holds with equality and the gradient
    # (-3/4, 13/4, 9/4), and the gradient of the cost, (-3/2, 13/2, 9/2), is twice
    # that: the point is stationary with the multipliers (2, 0). The direction
    # d = (0, 9/13, -1) keeps u0 on its limit and the first constraint to first
    # order, and takes the second inside, at the rate 43/26. Along it the Lagrangian
    # has the curvature d H d - 2 d C d = -10/13 - 2 (4/13)**2 = -162/169: a saddle.
    # The start is beside it with u0 off its limit by a gap within tolerance, where
    # the direction of most negative curvature that keeps the first constraint,
    # taken the way that takes the second inside, lowers u0.
    #
    # The way out leads to (0, 1, z), on the limits of u0 and u1, where the first
    # constraint is z**2 / 2 + 2 z - 1/32 = 0, so that z = sqrt(65) / 4 - 2. The cost
    # there is z**2 + 4 z + 5 = 81/16. For u2 the gradient of the cost, 4 + 2 z, is
    # twice that of the constraint, 2 + z: the multiplier is 2 again. What is left of
    # the gradient is 2 - 4 z for u0 and -1 for u1, which hold them on their limits,
    # and the second constraint, 11/8 - 2 z there, is not met with equality.
    #
    # A further variable that costs 10 and adds itself to the first margin changes
    # none of this: raising it buys a margin worth 2 at a cost of 10, so it stays on
    # its lower limit. Putting u0 on its limit must not take it off.
    curvature = jnp.array([[2.0, 0.0, -2.0], [0.0, 0.0, 2.0], [-2.0, 2.0, 2.0]])
    slope = jnp.array([0.0, 5.0, 2.0])
    first_bend = jnp.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    second_bend = jnp.array([[-1.0, -1.0, 1.0], [-1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])

    def cost(point: jax.Array) -> jax.Array:
        first_three = point[:3]
        return (
            0.5 * first_three @ curvature @ first_three
            + slope @ first_three
            + 10.0 * jnp.sum(point[3:])
        )

    def first(point: jax.Array) -> jax.Array:
        first_three = point[:3]
        return (
            jnp.array([-2.0, 2.0, 1.0]) @ first_three
            + 0.5 * first_three @ first_bend @ first_three
            - 2.53125
            + jnp.sum(point[3:])
        )

    def second(point: jax.Array) -> jax.Array:
        first_three = point[:3]
        return (
            jnp.array([0.0, -1.0, -2.0]) @ first_three
            + 0.5 * first_three @ second_bend @ first_three
            + 1.875
        )

    problem = scaled_problem(3 + held_count, cost, [first, second], [False, False])
    held = [0.0] * held_count

    result = refine(problem, np.array([gap, 0.5 + 1.0e-8, 0.75, *held]), 1.0, 50)

    depth = np.sqrt(65.0) / 4.0 - 2.0
    assert result.converged
    assert_allclose(result.point, [0.0, 1.0, depth, *held], rtol=0.0, atol=1e-9)
    assert_allclose(float(cost(jnp.asarray(result.point))), 81.0 / 16.0, rtol=1e-12)
    assert_allclose(result.multipliers, [2.0, 0.0], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("offset", [-1.0e-8, -1.0e-10, 1.0e-10])
def test_a_valley_floor_along_a_curved_constraint_is_a_minimum(offset: float) -> None:
    # Minimize (a - c - 1/4)**2 / 2 on the surface b = 1/4 + (a + 2 c - 1)**2 / 2. The
    # cost is zero wherever a - c = 1/4: a whole curve of minima on the surface, along
    # which the cost has no curvature. The start is on the surface, with
    # a - c - 1/4 equal to the offset: it is a minimum to within that. The gradient
    # of the cost there is the offset times (1, 0, -1), and the multiplier that best
    # balances it against the gradient (-q, 1, -2 q) of the margin, with
    # q = a + 2 c - 1 = 0.6, is q times the offset over 1 + 5 q**2. It is zero to
    # within tolerance, but gives the Lagrangian a curvature of nine times itself
    # along the valley, which is negative on one side of the floor.
    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * (point[0] - point[2] - 0.25) ** 2

    problem = scaled_problem(
        3,
        cost,
        [lambda point: point[1] - 0.25 - 0.5 * (point[0] + 2.0 * point[2] - 1.0) ** 2],
        [True],
    )
    start = np.array([0.7, 0.25 + 0.5 * (0.6 - 2.0 * offset) ** 2, 0.45 - offset])

    result = refine(problem, start, 1.0, 50)

    assert result.converged
    assert_allclose(result.point, start, rtol=0.0, atol=POINT_TOLERANCE)
    assert_allclose(float(cost(jnp.asarray(result.point))), 0.0, rtol=0.0, atol=1e-15)
    assert_allclose(result.multipliers, [0.0], rtol=0.0, atol=1e-8)


def test_an_equality_that_a_limit_keeps_from_being_met_exactly() -> None:
    # Minimize -u subject to u = 1 + 2e-8, with u between 0 and 1. The equality
    # cannot be met within the limits, but is within the tolerance on a constraint
    # at u = 1, which is the largest u and so the minimum. There the limit holds the
    # point and the equality does not: its multiplier is zero. The start is on the
    # way: closing the equality lowers the cost, and the limit stops the step.
    problem = scaled_problem(
        1, lambda point: -point[0], [lambda point: point[0] - 1.0 - 2.0e-8], [True]
    )

    result = refine(problem, np.array([1.0 - 3.0e-8]), 1.0, 20)

    assert FEASIBILITY_TOLERANCE > 2.0e-8
    assert result.converged
    assert_allclose(result.point, [1.0], rtol=1e-15)
    assert_allclose(result.multipliers, [0.0], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_equalities_that_touch_at_the_only_point_that_meets_both_are_not_left(side: float) -> None:
    # With x = 2 u0 - 1 and y = 2 u1 - 1, the equalities x = y**2 and
    # x = y**2 - y**3 are both met only where y**3 = 0: at the origin, u = (1/2, 1/2),
    # which is therefore the minimum of any cost. Their gradients are the same there,
    # so the second-order conditions cannot be verified and the point is reported as
    # not converged. The cost -y falls along either curve, but following one leaves
    # the other: the point may only go as far as the rounding error of the margins
    # hides the difference, y**3, which is no further than 1e-4 for an error of 1e-12.
    # Written with the other sign, the same equalities are left on the other side.
    def first(point: jax.Array) -> jax.Array:
        return side * ((2.0 * point[0] - 1.0) - (2.0 * point[1] - 1.0) ** 2)

    def second(point: jax.Array) -> jax.Array:
        return first(point) + side * (2.0 * point[1] - 1.0) ** 3

    problem = scaled_problem(
        2, lambda point: -(2.0 * point[1] - 1.0), [first, second], [True, True]
    )

    result = refine(problem, np.array([0.5, 0.5]), 1.0, 200)

    assert not result.converged
    assert result.message == MESSAGE_NO_DECREASE
    assert_allclose(result.point, [0.5, 0.5], rtol=0.0, atol=1e-4)
    assert_allclose(
        np.asarray(problem.margins(jnp.asarray(result.point))), [0.0, 0.0], rtol=0.0, atol=1e-12
    )


def test_a_corner_of_a_ceiling_and_a_wall_beside_a_floor_the_ceiling_only_touches() -> None:
    # With x = 2 u0 - 1 and y = 3 u1 - 1, minimize x - y subject to y <= x**2, to
    # x >= 1e-5 and to y >= 0, from (1e-5, 1e-10): on the first two, and 1e-10 from
    # the third. The cost rises with x and falls with y, so the start, the corner of
    # the first two, is a minimum. It is a local one: along the first constraint the
    # cost is x - x**2, which is lower still at x = 1. At the start the gradient of
    # the cost, (1, -1), is that of the first margin, (2 x, -1), plus 1 - 2 x times
    # that of the second, (1, 0): the multipliers are 1, 1 - 2e-5 and, for the third,
    # zero.
    #
    # The first and third constraints also balance the gradient, with multipliers
    # near 1 / (2 x) = 5e4, and both are within tolerance of holding. But they are
    # met together only at x = 0, half of 1e-5 away to first order: that pair does
    # not describe the point.
    problem = scaled_problem(
        2,
        lambda point: (2.0 * point[0] - 1.0) - (3.0 * point[1] - 1.0),
        [
            lambda point: (2.0 * point[0] - 1.0) ** 2 - (3.0 * point[1] - 1.0),
            lambda point: (2.0 * point[0] - 1.0) - 1.0e-5,
            lambda point: 3.0 * point[1] - 1.0,
        ],
        [False, False, False],
    )
    start = np.array([(1.0 + 1.0e-5) / 2.0, (1.0 + 1.0e-10) / 3.0])

    result = refine(problem, start, 1.0, 50)

    assert result.converged
    assert_allclose(result.point, start, rtol=1e-12)
    assert_allclose(result.multipliers, [1.0, 1.0 - 2.0e-5, 0.0], rtol=0.0, atol=1e-9)


def test_constraints_that_cross_at_three_times_the_tolerance_make_a_corner() -> None:
    # Minimize u0 - u1 subject to u1 >= 1/2 and to
    # u1 - 1/2 <= t s + s**2 / 2, with s = u0 - 1/2 and t = 3e-7. The two boundaries
    # cross at s = 0, the start, and again at s = -2 t: between the two no point is
    # feasible. To the right of the start the cost is at least s (1 - t) - s**2 / 2,
    # which is positive: the start is the minimum of that part of the feasible set,
    # with a cost of zero, although the cost is lower on the other part, 6e-7 away.
    # At the start the gradients are (0, 1) and (t, -1), and the gradient of the
    # cost, (1, -1), is 1 / t - 1 times the first plus 1 / t times the second.
    #
    # The gradients differ by t along u0, along which the second derivative of the
    # second margin is 1: three times what a step of the tolerance, 1e-7, changes,
    # and so beyond the twice of it within which they would count as the same.
    tilt = 3.0e-7
    assert tilt == 3.0 * POINT_TOLERANCE
    problem = scaled_problem(
        2,
        lambda point: point[0] - point[1],
        [
            lambda point: point[1] - 0.5,
            lambda point: tilt * (point[0] - 0.5) + 0.5 * (point[0] - 0.5) ** 2 - (point[1] - 0.5),
        ],
        [False, False],
    )

    result = refine(problem, np.array([0.5, 0.5]), 1.0, 50)

    assert result.converged
    assert_allclose(result.point, [0.5, 0.5], rtol=1e-12)
    assert_allclose(result.multipliers, [1.0 / tilt - 1.0, 1.0 / tilt], rtol=1e-9)


def test_a_clear_saddle_along_a_curved_constraint_is_left() -> None:
    # Minimize (y - 1/2)**2 / 2 - k s**2 / 2 on the curve y = 1/2 + s**2 / 2, with
    # s = u0 - 1/2, y = u1 and k = 3e-6. On the curve the cost is s**4 / 8 - k s**2 / 2,
    # which has a maximum at s = 0, the start, and minima at s**2 = 2 k, where
    # y - 1/2 = k, the cost is -k**2 / 2 and the multiplier of the equality, the
    # derivative y - 1/2 of the cost with respect to y, is k. The curvature -k of
    # the Lagrangian along the curve at the start is thirty times what the tolerance
    # on the multiplier makes of it, 1e-7: it is a saddle beyond doubt.
    bend = 3.0e-6

    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * (point[1] - 0.5) ** 2 - 0.5 * bend * (point[0] - 0.5) ** 2

    problem = scaled_problem(
        2, cost, [lambda point: point[1] - 0.5 - 0.5 * (point[0] - 0.5) ** 2], [True]
    )

    result = refine(problem, np.array([0.5, 0.5]), 1.0, 100)

    assert result.converged
    assert_allclose(abs(result.point[0] - 0.5), np.sqrt(2.0 * bend), rtol=1e-4)
    assert_allclose(result.point[1] - 0.5, bend, rtol=1e-4)
    assert_allclose(float(cost(jnp.asarray(result.point))), -(bend**2) / 2.0, rtol=1e-6)
    assert_allclose(result.multipliers, [bend], rtol=1e-4)


def test_the_boundary_that_binds_is_followed_where_two_touch() -> None:
    # Minimize 5 (u0**2 + u1**2) / 2 + 2 u1 subject to two inequalities that hold
    # with equality and have the gradient (0, 1) at the start, (1, 1/4): with
    # a = u0 - 1 and b = u1 - 1/4,
    # b + a**2 + a b - b**2 >= 0 and b + a**2 + 2 b**2 >= 0. The cost falls to the
    # left along either boundary, b = -a**2 to second order. On the boundary of the
    # second, the first is a b - 3 b**2, which is positive to the left of the
    # start as far as a = -3/11, where the two cross again: beside the start the
    # second is the one that binds, and following the first leaves the feasible set
    # at third order. On the square the cost is smallest at the origin,
    # where it vanishes, both margins are positive (15/16 and 7/8) and u1 is held by
    # its limit: no constraint has a multiplier.
    centre = jnp.array([1.0, 0.25])
    first_bend = jnp.array([[2.0, 1.0], [1.0, -2.0]])
    second_bend = jnp.array([[2.0, 0.0], [0.0, 4.0]])

    def margin(bend: jax.Array) -> ScalarFunction:
        return lambda point: 0.5 * (point - centre) @ bend @ (point - centre) + point[1] - 0.25

    problem = scaled_problem(
        2,
        lambda point: 2.5 * (point[0] ** 2 + point[1] ** 2) + 2.0 * point[1],
        [margin(first_bend), margin(second_bend)],
        [False, False],
    )

    result = refine(problem, np.array([1.0, 0.25]), 1.0, 20)

    assert result.converged
    assert_allclose(result.point, [0.0, 0.0], rtol=0.0, atol=1e-12)
    assert_allclose(result.multipliers, [0.0, 0.0], rtol=0.0, atol=1e-12)


def test_newton_steps_that_do_not_converge_are_stopped_early() -> None:
    # Newton's method for x**3 - 2 x + 2 = 0 goes from 0 to 1 and back for ever: the
    # function is 2 with the slope -2 at 0, and 1 with the slope 1 at 1. With
    # x = 4 u - 1 those are u = 1/4 and 1/2. The third evaluation finds the margin
    # where it was two steps before, which is not half of it.
    evaluations = []
    problem = scaled_problem(
        1,
        lambda point: point[0],
        [lambda point: (4.0 * point[0] - 1.0) ** 3 - 2.0 * (4.0 * point[0] - 1.0) + 2.0],
        [True],
    )

    def counted(point: jax.Array) -> jax.Array:
        evaluations.append(float(point[0]))
        return problem.margins(point)

    restored = _restore(
        replace(problem, margins=counted),
        np.array([0.25]),
        np.array([True]),
        np.zeros(1),
        np.zeros(1),
        np.full(1, 1.0e-12),
        60,
    )

    assert restored is None
    assert_allclose(evaluations, [0.25, 0.5, 0.25], rtol=1e-12)


@pytest.mark.parametrize(("start", "is_given_up"), [(1.15, False), (1.30, True)])
def test_newton_steps_go_on_only_if_two_of_them_halve_the_margin(
    start: float, is_given_up: bool
) -> None:
    # Newton's method for arctan(x) = 0 goes from x to x - (1 + x**2) arctan(x). From
    # 1.15 it goes to -0.8359 and to 0.3468, where the arctangent is 0.334: 0.39 of the
    # 0.855 it started from, so the steps go on, and they reach the root. From 1.30 it
    # goes to -1.1616 and to 0.8589, where the arctangent is 0.710: 0.78 of the 0.915
    # it started from, which is more than half, so the steps stop there. Four more of
    # them would have reached the root as well: the rule gives up a start that is slow
    # as it does one that leads nowhere. With x = 4 u - 2 the root is u = 1/2, and
    # every iterate is within the limits.
    iterates = [start]
    for _ in range(2):
        iterates.append(iterates[-1] - (1.0 + iterates[-1] ** 2) * math.atan(iterates[-1]))
    evaluations = []
    problem = scaled_problem(
        1, lambda point: point[0], [lambda point: jnp.arctan(4.0 * point[0] - 2.0)], [True]
    )

    def counted(point: jax.Array) -> jax.Array:
        evaluations.append(float(point[0]))
        return problem.margins(point)

    restored = _restore(
        replace(problem, margins=counted),
        np.array([0.5 + start / 4.0]),
        np.array([True]),
        np.zeros(1),
        np.zeros(1),
        np.full(1, 1.0e-12),
        60,
    )

    assert (math.atan(abs(iterates[2])) > 0.5 * math.atan(iterates[0])) == is_given_up
    assert_allclose(evaluations[:3], [0.5 + iterate / 4.0 for iterate in iterates], rtol=1e-12)
    if is_given_up:
        assert restored is None
        assert len(evaluations) == 3
    else:
        assert restored is not None
        assert_allclose(restored, [0.5], rtol=0.0, atol=1e-12)


def test_a_way_that_a_limit_stops_at_once_is_no_way_down() -> None:
    # Minimize u H u / 2 + g u with the H and g below and no constraint. With
    # u0 = 1 - a, u1 = b and u2 = 1 the cost is a**2 + 2 a b, which is nowhere
    # negative within the limits and vanishes at the corner (1, 0, 1), where the
    # gradient (0, 0, -1) holds u2 on its upper limit: the corner is a minimum, and
    # the start, at a = 1e-8, is within tolerance of it, with a cost of 1e-16.
    # Along (1, (1 + sqrt(5)) / 2, 0) the cost has a negative curvature, but that
    # direction leaves the limit of u0 after 1e-8.
    curvature = jnp.array([[2.0, -2.0, -2.0], [-2.0, 0.0, 4.0], [-2.0, 4.0, 0.0]])
    slope = jnp.array([0.0, -2.0, 1.0])

    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * point @ curvature @ point + slope @ point

    result = refine(scaled_problem(3, cost), np.array([1.0 - 1.0e-8, 0.0, 1.0]), 1.0, 50)

    assert result.converged
    assert_allclose(result.point, [1.0, 0.0, 1.0], rtol=0.0, atol=POINT_TOLERANCE)
    assert_allclose(float(cost(jnp.asarray(result.point))), 0.0, rtol=0.0, atol=1e-15)


def test_a_move_that_a_limit_stops_within_tolerance_is_a_landing_and_no_way_down() -> None:
    # The same cost, a**2 + 2 a b with u0 = 1 - a, u1 = b and u2 = 1 held on its
    # limit. With the lower limit of u1 released, the curvature is negative along
    # da = -db / phi, with phi = (1 + sqrt(5)) / 2: the cost changes by
    # (1 / phi**2 - 2 / phi) db**2 = (4 - 3 phi) db**2, which is -0.854 db**2. That
    # way raises u0, which reaches its upper limit after a rise of a. From a = 5e-8
    # the move, (a, phi a, 0), is within the tolerance on a step: it is worth taking,
    # but the point counts as on the limit already, so it does not show that the
    # point can be left.
    #
    # The move ends at a = 0, where the cost is zero: it lowers the cost by a**2. In the
    # scaled variables the cost is a sum of terms of which the magnitudes come to 4 at
    # u = (1, 0, 1): 3 from the second derivatives and 1 from the gradient, (0, 0, -1). It
    # is known to 64 roundings of that, 5.7e-14. From a = 2e-7 the move is longer than the
    # tolerance and lowers the cost by 4e-14, less than the cost is known to: it is tried,
    # and is no way down. From a = 3e-7 it lowers the cost by 9e-14 and is a way down like
    # any other. It runs along the negative curvature, and is no step to the stationary
    # point of the model.
    curvature = jnp.array([[2.0, -2.0, -2.0], [-2.0, 0.0, 4.0], [-2.0, 4.0, 0.0]])
    slope = jnp.array([0.0, -2.0, 1.0])
    problem = scaled_problem(3, lambda point: 0.5 * point @ curvature @ point + slope @ point)
    is_free = np.array([True, True, False])
    is_active = np.zeros(0, dtype=bool)
    golden_ratio = 0.5 * (1.0 + np.sqrt(5.0))
    found = []
    gaps = (5.0e-8, 2.0e-7, 3.0e-7)
    for gap in gaps:
        expansion = _expand(problem, np.array([1.0 - gap, 0.0, 1.0]), 1.0)
        found.append(
            _ways_down(
                expansion,
                _solve(expansion, is_free, is_active),
                is_free,
                is_active,
                np.array([0.0, 1.0, 0.0]),
                is_active,
                True,
            )
        )

    assert 5.0e-8 * golden_ratio < POINT_TOLERANCE < 2.0e-7
    assert 2.0e-7**2 < 64.0 * EPSILON * 4.0 < 3.0e-7**2
    # Each has the ways, the landings, the settlings, the rescues and the unseen moves, and
    # the move is the first of its kind and in no other.
    kinds = (1, 4, 0)
    for lists, kind, gap in zip(found, kinds, gaps, strict=True):
        assert [bool(moves) for moves in lists] == [index == kind for index in range(5)]
        move, allowed = lists[kind][0]
        assert allowed == 1.0
        assert_allclose(move, [gap, golden_ratio * gap, 0.0], rtol=1e-7)


def test_the_first_part_of_a_move_found_is_taken_and_later_moves_are_only_tried_whole() -> None:
    # -(u0 - 1/2)**2 - 2 u1**2 at (0.3, 0), where u1 is on its lower limit with no
    # slope to hold it there. The cost falls as u0 falls, with u1 held and with u1
    # released, and it falls as u1 rises once released: three moves in all. Here
    # every move is answered with a part of it only, marked by the variables that
    # were free to move. The part that is taken is the first, found with every
    # limit kept: the model that follows the limits the point is on comes before
    # those that leave them. Once a part is known, a later move is worth taking
    # only whole, so no shorter part of it is asked for.
    problem = scaled_problem(2, lambda point: -((point[0] - 0.5) ** 2) - 2.0 * point[1] ** 2)
    expansion = _expand(problem, np.array([0.3, 0.0]), 1.0)
    asked: list[tuple[list[bool], bool]] = []

    def part_of_each_move(*request: Any) -> _Taken:
        # The request is the move, the fraction of it that is allowed, the model, the
        # variables free to move, the constraints held and whether to try it whole only.
        is_free, is_whole_only = request[3], request[5]
        asked.append((is_free.tolist(), is_whole_only))
        return _Taken(is_free.astype(np.float64), False, 0.0)

    assessment = _assess(expansion, part_of_each_move, lambda *_: None, True)

    assert asked == [([True, False], False), ([True, True], True), ([True, True], True)]
    assert assessment.moved_to is not None
    assert_allclose(assessment.moved_to, [1.0, 0.0], rtol=0.0, atol=0.0)
    assert assessment.message == MESSAGE_LIMIT


@pytest.mark.parametrize(
    ("part_length", "part_value", "takes_part"),
    [
        # The part ends lower than the whole move and moves a variable by twice the
        # tolerance on a step: it is the step.
        (2.0 * POINT_TOLERANCE, -2.0, True),
        # It ends as low as the whole move, and no lower.
        (2.0 * POINT_TOLERANCE, -1.0, False),
        # It ends higher.
        (2.0 * POINT_TOLERANCE, -0.5, False),
        # It ends lower and moves a variable by half the tolerance: that is no real step.
        (0.5 * POINT_TOLERANCE, -2.0, False),
    ],
)
def test_a_part_goes_before_a_whole_move_only_if_it_ends_lower_and_is_a_real_step(
    part_length: float, part_value: float, takes_part: bool
) -> None:
    # The cost of the test above at the same point, with its three moves. The first is
    # answered with a part of it, which lowers u0 by a given length and has a given value
    # of the cost, and the second with the whole of it, at the value -1. A whole move goes
    # before a part unless the part gains more and gets somewhere: a run that takes a whole
    # move which gains next to nothing, step after step, where a part gains more each
    # time, uses up its steps.
    problem = scaled_problem(2, lambda point: -((point[0] - 0.5) ** 2) - 2.0 * point[1] ** 2)
    start = np.array([0.3, 0.0])
    expansion = _expand(problem, start, 1.0)
    part = _Taken(start - np.array([part_length, 0.0]), False, part_value)
    whole = _Taken(np.array([0.0, 1.0]), True, -1.0)
    answers = iter([part, whole])

    assessment = _assess(expansion, lambda *_: next(answers), lambda *_: None, True)

    assert expansion.value > -0.5
    assert assessment.moved_to is not None
    wanted = part.point if takes_part else whole.point
    assert_allclose(assessment.moved_to, wanted, rtol=0.0, atol=0.0)
    assert assessment.message == MESSAGE_LIMIT


def test_a_move_that_is_taken_comes_with_the_quantity_at_its_end_over_its_scale() -> None:
    # 3 - 2 u from u = 1/4, with the scale 4 and the move 1/2. The model predicts a fall of
    # 1/4 of the scale, the cost falls by that, and the whole move is taken: to u = 3/4,
    # where the cost is 3/2, which is 3/8 of its scale.
    problem = scaled_problem(1, lambda point: 3.0 - 2.0 * point[0])
    expansion = _expand(problem, np.array([0.25]), 4.0)
    is_free = np.array([True])
    is_held = np.zeros(0, dtype=bool)

    trial = _try_move(
        problem,
        expansion,
        4.0,
        _Leeway(*_kept_ranges(expansion, None), False),
        np.array([0.5]),
        1.0,
        _solve(expansion, is_free, is_held),
        is_free,
        is_held,
        False,
    )

    assert trial is not None
    assert trial.is_whole
    assert_allclose(trial.point, [0.75], rtol=0.0, atol=0.0)
    assert_allclose(trial.value, 0.375, rtol=1e-15)


@pytest.mark.parametrize(
    ("roundings", "move", "is_within"),
    [
        # A fall of 60 roundings of the cost, and one of 68.
        (60.0, 0.5, True),
        (68.0, 0.5, False),
        # A rise of 68, along the same move the other way.
        (68.0, -0.5, True),
    ],
)
def test_a_fall_of_the_model_is_measured_by_64_roundings_of_the_quantity(
    roundings: float, move: float, is_within: bool
) -> None:
    # 2 - s u at u = 1/2, with s four rounding errors times a number r. The cost is 2 there
    # but for s / 2, and its terms, s u, add what the value lacks: it is known to 64
    # roundings of 2. Along the move to the upper limit the model falls by s / 2, which is r
    # roundings of 2, and it rises by as much along the move to the lower limit.
    slope = 4.0 * roundings * EPSILON
    problem = scaled_problem(1, lambda point: 2.0 - slope * point[0])
    expansion = _expand(problem, np.array([0.5]), 1.0)
    solution = _solve(expansion, np.array([True]), np.zeros(0, dtype=bool))

    assert_allclose(abs(expansion.value) + expansion.value_terms, 2.0, rtol=1e-12)
    assert _is_within_rounding(expansion, solution, np.array([move])) is is_within


def level_but_for_rounding(curvature: float) -> ScaledProblem:
    """A cost of one variable that a model takes to fall where the cost itself does not.

    With ``t`` the variable less 1/2 and ``c`` the curvature, the cost is
    ``1 - c t**2 / 2 + 8 c t**4``. At ``t = 0`` its model falls by ``c / 8`` along each
    move to a limit. The cost rises there by ``3 c / 8``, is the same at half the move as at
    the start, and is least at ``t**2 = 1 / 32``, where it is ``c / 128`` lower.
    """

    def cost(point: jax.Array) -> jax.Array:
        along = point[0] - 0.5
        return 1.0 - 0.5 * curvature * along**2 + 8.0 * curvature * along**4

    return scaled_problem(1, cost)


@pytest.mark.parametrize(("curvature", "is_seen"), [(1.1e-13, False), (1.2e-13, True)])
def test_a_move_along_which_the_model_falls_within_rounding_is_tried_and_is_no_way_down(
    curvature: float, is_seen: bool
) -> None:
    # The cost of `level_but_for_rounding` is 1 at the start and is known to 64 roundings of
    # that, 1.42e-14. The model has no step to a stationary point there: its two moves run
    # to the limits, and along each it falls by c / 8, by 1.375e-14 for c of 1.1e-13, which
    # is less than the cost is known to, and by 1.5e-14 for 1.2e-13, which is more. The
    # first two moves are tried all the same, and are no ways down.
    expansion = _expand(level_but_for_rounding(curvature), np.array([0.5]), 1.0)
    working = _working_set(expansion)

    *found, unseen = _ways_down(
        expansion,
        working.base,
        working.is_free,
        working.is_active,
        np.zeros(1),
        working.is_active,
        False,
    )
    release = _release(expansion, working, 0)

    assert (curvature / 8.0 > 64.0 * EPSILON) == is_seen
    assert not working.base.step.any()
    moves = [[0.5], [-0.5]]
    ways, landings, settlings, rescues = found
    assert [move.tolist() for move, _ in ways] == (moves if is_seen else [])
    assert [move.tolist() for move, _ in unseen] == ([] if is_seen else moves)
    assert landings == settlings == rescues == []
    assert [move.tolist() for move, _ in release.ways] == (moves if is_seen else [])
    assert [move.tolist() for move, _ in release.landings] == ([] if is_seen else moves)
    assert release.record == _Record(is_seen, True, False, not is_seen)


def test_the_step_to_the_least_of_a_model_is_a_way_down_however_little_the_model_falls() -> None:
    # 1 + (u - 1/2 - d)**2 / 2 at u = 1/2, with d = 1.5e-7. The model is the cost itself, and
    # its step to where it is least is d long, which is more than the tolerance on a step.
    # Along it the model falls by d**2 / 2, 1.1e-14, and the cost is known to 64 roundings
    # of 1 at the least, 1.4e-14: a move to the limits that gained so little would be tried
    # and be no way down. The step stays a way down. It says that the least of the model is
    # further from the point than the tolerance.
    distance = 1.5e-7
    problem = scaled_problem(1, lambda point: 1.0 + 0.5 * (point[0] - 0.5 - distance) ** 2)
    expansion = _expand(problem, np.array([0.5]), 1.0)
    working = _working_set(expansion)

    ways, landings, settlings, rescues, unseen = _ways_down(
        expansion,
        working.base,
        working.is_free,
        working.is_active,
        np.zeros(1),
        working.is_active,
        False,
    )

    assert distance > POINT_TOLERANCE
    assert 0.5 * distance**2 < 64.0 * EPSILON
    assert_allclose(working.base.step, [distance], rtol=1e-12)
    assert _is_within_rounding(expansion, working.base, working.base.step)
    assert landings == settlings == rescues == unseen == []
    [(move, allowed)] = ways
    assert allowed == 1.0
    assert_allclose(move, [distance], rtol=1e-12)
    assert _release(expansion, working, 0).record == _Record(True, True, False, False)


@pytest.mark.parametrize(("curvature", "is_verified"), [(1.1e-13, True), (1.2e-13, False)])
def test_a_refused_move_within_what_the_quantity_is_known_to_says_nothing_against_a_point(
    curvature: float, is_verified: bool
) -> None:
    # Issue 77, with the cost of `level_but_for_rounding` from the middle. Both moves are
    # refused: the cost rises at their ends and is no lower half-way. The least of the cost
    # is c / 128 below the start, which is 8.6e-16 for c of 1.1e-13: 4 roundings of the
    # cost, of which 64 count. Where the model promises less than those 64 over the whole
    # move, the refusal says nothing against the start, which is verified. Where it
    # promises more, the refusal counts as before.
    result = refine(level_but_for_rounding(curvature), np.array([0.5]), 1.0, 20)

    assert (curvature / 8.0 <= 64.0 * EPSILON) == is_verified
    assert curvature / 128.0 < 64.0 * EPSILON
    assert result.converged == is_verified
    assert result.message == (MESSAGE_VERIFIED if is_verified else MESSAGE_NO_DECREASE)
    assert result.step_count == 0
    assert result.point.tolist() == [0.5]


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (_Record(False, True, False, True), MESSAGE_NO_DECREASE),
        (_Record(True, True, False, False), MESSAGE_NO_DECREASE),
        (_Record(False, True, False, False), MESSAGE_UNVERIFIED),
    ],
)
def test_a_point_that_is_not_verified_says_whether_a_move_of_the_model_was_refused(
    record: _Record, message: str
) -> None:
    # A point with no working set that is stationary, at which every move was refused: the
    # message says that no step lowers the quantity where the model had a way down, and
    # also where it fell along a move by no more than the quantity is known to. Such a move
    # is no way down, and the message is what it was before it counted as none.
    expansion = _expand(level_but_for_rounding(1.2e-13), np.array([0.5]), 1.0)

    assessment = _conclusion(expansion, _working_set(expansion), [], {0: record}, lambda _: None)

    assert assessment.moved_to is None
    assert assessment.message == message


def test_the_rounding_of_the_scaled_variables_is_allowed_for_in_a_margin() -> None:
    # The margins 2 u - 3 v and v**2 of variables from -1/2 to 1/2, at u = 0 and v = -1/4,
    # where the scaled variables are 1/2 and 1/4. The gradients are (2, -3) and (0, -1/2),
    # and one rounding error of each scaled variable times their magnitudes comes to
    # 2/2 + 3/4 and 1/8 rounding errors. The size of u in its own unit, which is zero,
    # says nothing of it.
    problem = centred_problem(
        2, lambda u, _v: u, [lambda u, v: 2.0 * u - 3.0 * v, lambda _u, v: v**2]
    )
    expansion = _expand(problem, np.array([0.5, 0.25]), 1.0)

    assert expansion.magnitude.tolist() == [0.0, 0.25]
    assert_allclose(_variable_allowances(expansion), [1.75 * EPSILON, 0.125 * EPSILON], rtol=1e-15)


def test_a_move_that_a_constraint_stops_is_preferred_to_a_short_one_taken_whole() -> None:
    # Minimize -u0**2 - u1**2 / 2 + u2**2 / 2 - u0 u1 - 2 u0 u2 - u1 u2
    # + 1.25 u0 + u1 + 1.25 u2 with 2 u0 - 2 u1 + u2 + 1.875 - u0**2 - u1**2 - 2 u1 u2
    # at least zero. With u0 = u2 = 1 that margin is 3.875 - 4 u1 - u1**2, which
    # vanishes at u1 = sqrt(7.875) - 2 = y, and the cost is -u1 - u1**2 / 2, which
    # falls as u1 grows up to there. At that point the gradient of the cost is
    # (-2.75 - y, -1 - y, 0.25 - y) and that of the margin (0, -4 - 2 y, 1 - 2 y):
    # the multiplier of the constraint is (1 + y) / (4 + 2 y), about 0.32, and what
    # it leaves of the gradient, about (-3.56, 0, -0.36), holds u0 and u2 on their
    # upper limits. Three members hold three variables, each with a clear
    # multiplier: a minimum. The start is far from it, inside the constraint, and
    # the first way down is stopped by the constraint at 0.39 of its length. That
    # part must be taken as it is: beside it the model also has steps of 1e-3 and
    # less that can be taken whole, and which lead nowhere in 20 steps.
    def cost(point: jax.Array) -> jax.Array:
        return (
            -(point[0] ** 2)
            - 0.5 * point[1] ** 2
            + 0.5 * point[2] ** 2
            - point[0] * point[1]
            - 2.0 * point[0] * point[2]
            - point[1] * point[2]
            + 1.25 * point[0]
            + point[1]
            + 1.25 * point[2]
        )

    def margin(point: jax.Array) -> jax.Array:
        return (
            2.0 * point[0]
            - 2.0 * point[1]
            + point[2]
            + 1.875
            - point[0] ** 2
            - point[1] ** 2
            - 2.0 * point[1] * point[2]
        )

    problem = scaled_problem(3, cost, [margin], [False])

    result = refine(problem, np.array([0.2501, 0.7503, 1.0e-4]), 1.0, 20)

    stop = np.sqrt(7.875) - 2.0
    assert result.converged
    assert_allclose(result.point, [1.0, stop, 1.0], rtol=1e-9)
    assert_allclose(result.multipliers, [(1.0 + stop) / (4.0 + 2.0 * stop)], rtol=1e-9)


def test_a_point_that_is_the_whole_feasible_set_is_not_left_and_come_back_to() -> None:
    # Minimize -u0**2 / 2 - 2 u0 u1 + 3 u0 + 8 u1 with
    # u0 + 2 u1 - 3 - u0**2 / 2 + u1**2 / 2 at least zero. On the upper limit of u1
    # that margin is -(u0 - 1)**2 / 2, and it rises with u1 everywhere, at the rate
    # 2 + u1: it is negative at every point within the limits but (1, 1), which is
    # therefore the minimum. The cost has no slope along u0 there and a negative
    # curvature, so the model has a way down, which the constraint, curved, allows
    # as far as its rounding error, 5.7e-14, hides the violation: 3.4e-7. The part of
    # the move that fits is 2.4e-7 long, more than the tolerance on a step, for a
    # fall that is within the rounding error of the cost.
    # The step back is as long and raises the cost by as little. Neither gets
    # anywhere, so the point does not go on between the two.
    problem = scaled_problem(
        2,
        lambda point: (
            -0.5 * point[0] ** 2 - 2.0 * point[0] * point[1] + 3.0 * point[0] + 8.0 * point[1]
        ),
        [lambda point: point[0] + 2.0 * point[1] - 3.0 - 0.5 * point[0] ** 2 + 0.5 * point[1] ** 2],
        [False],
    )

    result = refine(problem, np.array([1.0, 1.0]), 1.0, 50)

    assert result.converged
    assert result.step_count <= 2
    assert_allclose(result.point, [1.0, 1.0], rtol=0.0, atol=0.0)


def test_steps_that_change_nothing_between_a_limit_and_just_off_it_come_to_an_end() -> None:
    # Minimize u H u / 2 + g u with the two margins A u - b + u C u / 2 below at
    # least zero. At the corner (1, 1, 0, 0) both margins vanish, with the gradients
    # (1, -1, -1, 0) and (1, 1, 1, 0), and the gradient of the cost is (1, -2, -1, 0).
    # A step d from the corner that the limits allow has d0 <= 0, d1 <= 0, d2 >= 0
    # and d3 >= 0. To first order the margins ask for d0 - d1 - d2 >= 0 and
    # d0 + d1 + d2 >= 0, whose sum is 2 d0 >= 0: so d0 = 0 and d2 = -d1, and the cost
    # changes by -2 d1 - d2 = -d1, which is not negative. That leaves u3 alone, along
    # which the cost and the first margin do not change at all, and the second
    # margin is -u3**2 / 2: the corner is a minimum. With the limits released, the
    # two margins balance the gradient of the cost with the multipliers 3/2 and
    # -1/2, which give the Lagrangian the curvature -1/2 along u3. The fall that the
    # model then predicts, u3**2 / 4, is within the rounding error of the cost,
    # 7.1e-15, up to u3 = 1.7e-7, and the second margin within its own, 5.7e-14, up
    # to 3.4e-7. A step of 1.2e-7, more than the tolerance on a step, is therefore
    # taken on trust: the point may go there and back, at no cost, but not for ever.
    curvature = jnp.array(
        [
            [0.0, -1.0, -1.0, 2.0],
            [-1.0, 0.0, -2.0, 2.0],
            [-1.0, -2.0, 0.0, -2.0],
            [2.0, 2.0, -2.0, 0.0],
        ]
    )
    slope = jnp.array([2.0, -1.0, 2.0, -4.0])
    rates = jnp.array([[-1.0, -1.0, 0.0, 2.0], [1.0, 1.0, 1.0, 0.0]])
    bounds = jnp.array([-1.0, 2.0])
    bends = jnp.array(
        [
            [
                [1.0, 1.0, -1.0, -1.0],
                [1.0, -1.0, 0.0, -1.0],
                [-1.0, 0.0, 1.0, -1.0],
                [-1.0, -1.0, -1.0, 0.0],
            ],
            [
                [-1.0, 1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0, -1.0],
                [-1.0, 1.0, 1.0, 0.0],
                [1.0, -1.0, 0.0, -1.0],
            ],
        ]
    )

    def margin(index: int) -> ScalarFunction:
        return lambda point: (
            rates[index] @ point - bounds[index] + 0.5 * point @ bends[index] @ point
        )

    problem = scaled_problem(
        4,
        lambda point: 0.5 * point @ curvature @ point + slope @ point,
        [margin(0), margin(1)],
        [False, False],
    )

    result = refine(problem, np.array([1.0, 1.0, 0.0, 0.0]), 1.0, 50)

    assert result.converged
    assert_allclose(result.point, [1.0, 1.0, 0.0, 0.0], rtol=0.0, atol=POINT_TOLERANCE)


def test_a_constraint_met_beyond_the_tolerance_does_not_make_the_others_a_guide() -> None:
    # Minimize u H u / 2 + g u with the H and g below, subject to three margins
    # that are at least zero: 2 u0 - u1 + 1, 2 u0 + u1 + 2 u2 - 1.9999997 and
    # -u0 + 2 u1 + 2 u2 - 3.5 + u0**2 - u0 u1 + u0 u2 + u1 u2. At (0, 1, 1/2) the
    # first and the third vanish and the second is 3e-7, three times the tolerance
    # on a step. The gradient of the cost there is (3.5, -3, 3), and those of the
    # first and third margins are (2, -1, 0) and (-1.5, 2.5, 3): with the
    # multipliers 2.5 and 1 they leave (0, -3, 0), which holds u1 on its upper
    # limit. Two constraints and a limit with clear multipliers hold three
    # variables: a minimum, with no multiplier for the second constraint, which
    # does not hold the point although a step within tolerance reaches it to
    # first order. The limit of u0, which the point is on as well, could take s
    # of the first component and leave the first constraint 2.5 - s / 2, for any
    # s up to 5: the multipliers asserted are those with nothing on that limit.
    # The second start violates the third constraint by 3e-7, three times its
    # tolerance, and is first brought back to the constraints.
    curvature = jnp.array([[4.0, 3.0, -1.0], [3.0, -4.0, 4.0], [-1.0, 4.0, 0.0]])
    slope = jnp.array([1.0, -1.0, -1.0])
    bend = jnp.array([[2.0, -1.0, 1.0], [-1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    problem = scaled_problem(
        3,
        lambda point: 0.5 * point @ curvature @ point + slope @ point,
        [
            lambda point: 2.0 * point[0] - point[1] + 1.0,
            lambda point: 2.0 * point[0] + point[1] + 2.0 * point[2] - 1.9999997,
            lambda point: (
                -point[0] + 2.0 * point[1] + 2.0 * point[2] - 3.5 + 0.5 * point @ bend @ point
            ),
        ],
        [False, False, False],
    )

    for start in ([0.0, 1.0, 0.5], [5.0e-8, 1.0 - 9.0e-8, 0.5]):
        result = refine(problem, np.array(start), 1.0, 50)

        assert result.converged
        assert_allclose(result.point, [0.0, 1.0, 0.5], rtol=0.0, atol=1e-9)
        assert_allclose(result.multipliers, [2.5, 0.0, 1.0], rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("gap", [1.0e-8, 5.0e-8])
def test_a_way_that_takes_a_released_constraint_beyond_its_bound_is_no_way_down(
    gap: float,
) -> None:
    # Minimize -2 u0**2 + u0 u1 - u0 - 2 u1 subject to gap - 2 u0 >= 0. At (0, 1)
    # the gradient, (-4 u0 + u1 - 1, u0 - 2), is (0, -2): it holds u1 on its upper
    # limit and leaves u0 with no slope, on its lower limit and within tolerance of
    # the constraint, which allows it no more than gap / 2. Along u0 the curvature
    # is -4, so the model falls as u0 rises once its limit and the constraint are
    # released, but that way takes the constraint beyond its bound: it is no way
    # down, and the point, within tolerance of the true minimum at u0 = gap / 2, is
    # a minimum. Neither the limit nor the constraint pulls: both multipliers are 0.
    problem = scaled_problem(
        2,
        lambda point: -2.0 * point[0] ** 2 + point[0] * point[1] - point[0] - 2.0 * point[1],
        [lambda point: gap - 2.0 * point[0]],
        [False],
    )

    result = refine(problem, np.array([0.0, 1.0]), 1.0, 50)

    assert gap < POINT_TOLERANCE
    assert result.converged
    assert result.step_count == 0
    assert_allclose(result.multipliers, [0.0], rtol=0.0, atol=1e-12)


def test_a_fall_too_small_to_be_seen_is_taken_on_trust_only_beyond_the_tolerance() -> None:
    # The cost u1 does not depend on u0: along u0 the model predicts no change, and
    # there is none. Such a move is taken on trust if it gets somewhere, 2e-7 away,
    # and not if it stays within the tolerance on a step, 5e-8 away, where the point
    # is as good as the one it starts from. Even 2e-7 away the cost is no lower:
    # the move is one of the few that are allowed in a row, and is not taken once
    # they are used up.
    problem = scaled_problem(2, lambda point: point[1])
    expansion = _expand(problem, np.array([0.5, 0.5]), 1.0)
    is_free = np.array([True, False])
    is_held = np.zeros(0, dtype=bool)
    trials = [
        _try_move(
            problem,
            expansion,
            1.0,
            _Leeway(*_kept_ranges(expansion, None), is_idle_allowed),
            np.array([length, 0.0]),
            1.0,
            _solve(expansion, is_free, is_held),
            is_free,
            is_held,
            False,
        )
        for length, is_idle_allowed in ((2.0e-7, True), (5.0e-8, True), (2.0e-7, False))
    ]

    assert 5.0e-8 < POINT_TOLERANCE < 2.0e-7
    assert trials[0] is not None
    assert_allclose(trials[0][0], [0.5 + 2.0e-7, 0.5], rtol=1e-15)
    assert trials[1] is None
    assert trials[2] is None


def test_the_step_that_settles_a_variable_moves_only_what_the_working_set_lets_move() -> None:
    # Three variables on the plane u0 + u1 + u2 = 3/2, at (5e-8, 1/2 - 5e-8, 1), with
    # u2 held on its upper limit. A move that lowers u0 leaves its lower limit after
    # 5e-8. Putting u0 on that limit and keeping the plane gives 5e-8 to the other
    # variables together: all of it to u1, the only one that is free to move.
    problem = scaled_problem(
        3, lambda point: point[0], [lambda point: point[0] + point[1] + point[2] - 1.5], [True]
    )
    expansion = _expand(problem, np.array([5.0e-8, 0.5 - 5.0e-8, 1.0]), 1.0)
    is_free = np.array([True, True, False])
    is_active = np.array([True])

    settling = _settling_step(
        expansion,
        _solve(expansion, is_free, is_active),
        is_free,
        is_active,
        np.array([-1.0, 0.0, 0.0]),
    )

    assert_allclose(settling, [-5.0e-8, 5.0e-8, 0.0], rtol=1e-12)


def test_only_a_member_that_clearly_pulls_the_point_is_closed() -> None:
    # The same inequality, u - 1/2 >= 0, given twice, from u = 1/2 + 4e-8. Only one of
    # the two gradients is independent, and that constraint takes the multiplier.
    # With the cost u the multiplier is 1: closing the margin lowers the cost, and
    # the step that does it is -4e-8. With the cost (u - 1/2)**2 / 2 the multiplier
    # is the slope 4e-8, less than twice what a step of the tolerance, 1e-7, changes
    # it by: the constraint does not clearly pull the point, and there is no step.
    margins = [lambda point: point[0] - 0.5, lambda point: point[0] - 0.5]
    is_free = np.array([True])
    is_active = np.array([True, True])
    closings = []
    for cost in (lambda point: point[0], lambda point: 0.5 * (point[0] - 0.5) ** 2):
        problem = scaled_problem(1, cost, margins, [False, False])
        expansion = _expand(problem, np.array([0.5 + 4.0e-8]), 1.0)
        closings.append(
            _closing_step(expansion, _solve(expansion, is_free, is_active), is_free, is_active)
        )

    assert_allclose(closings[0], [-4.0e-8], rtol=1e-6)
    assert_allclose(closings[1], [0.0], rtol=0.0, atol=1e-30)


def test_a_variable_is_put_on_its_limit_only_at_a_cost_of_second_order() -> None:
    # One variable, 9e-8 from its upper limit, and the step that puts it there, which
    # is shorter than the tolerance on a step, 1e-7. With the cost (u - start)**2 / 2
    # the step raises the cost by (9e-8)**2 / 2, less than the 1e-7 times 9e-8 that
    # the second derivative, 1, allows: it is taken. With a slope of 3e-7 added to
    # that cost, the step raises it by 3e-7 times 9e-8 more, three times what is
    # allowed: it is not.
    start = np.array([1.0 - 9.0e-8])
    move = np.array([9.0e-8])
    is_free = np.array([True])
    is_held = np.zeros(0, dtype=bool)
    trials = []
    for incline in (0.0, 3.0e-7):

        def cost(point: jax.Array, incline: float = incline) -> jax.Array:
            return incline * point[0] + 0.5 * (point[0] - (1.0 - 9.0e-8)) ** 2

        problem = scaled_problem(1, cost)
        expansion = _expand(problem, start, 1.0)
        trials.append(
            _try_move(
                problem,
                expansion,
                1.0,
                _Leeway(*_kept_ranges(expansion, None), True),
                move,
                1.0,
                _solve(expansion, is_free, is_held),
                is_free,
                is_held,
                False,
            )
        )

    assert POINT_TOLERANCE > 9.0e-8
    assert trials[0] is not None
    assert_allclose(trials[0][0], [1.0], rtol=1e-15)
    assert trials[1] is None


def test_a_saddle_beside_two_constraints_with_the_same_gradient_is_left() -> None:
    # Minimize u H u / 2 + g u with the two margins A u - b + u C u / 2 below at least
    # zero. At s = (3/4, 0, 0, 1/2) the second margin vanishes and the first is 3e-8,
    # both with the gradient (-1/4, 1/4, -7/4, -5/2). The gradient of the cost there,
    # (-1/4, 5/4, -7/4, -5/2), is that gradient plus (0, 1, 0, 0): s is stationary,
    # with multipliers that add up to 1 and u1 held by its lower limit, and the cost
    # is -29/32. It is no minimum: in the plane that keeps that gradient, with u1
    # held, the Lagrangian has a negative curvature along a direction that raises u2
    # from its limit, of -0.76 with all of the multiplier on the second margin, -0.98
    # with half on each and -1.77 with all of it on the first.
    #
    # With u0 = 1 and u1 = 0 the margins are 1.09375003 - 2 u2 - 2 u3 - u3**2 / 2 and
    # 1.03125 - 2 u2 - 2 u3 + u2**2 / 2 + u2 u3 - u3**2 / 2. Both vanish where the
    # first does and their difference, 0.06250003 - u2**2 / 2 - u2 u3, does: Newton's
    # method on those two gives u2 = 0.14149 and u3 = 0.37098, where the cost is
    # -0.93873. The multipliers that balance the gradient of the cost along u2 and u3
    # are 0.3952 and 0.9980, and what they leave of it is -0.2403 along u0 and 1.4688
    # along u1, which hold u0 on its upper limit and u1 on its lower. Four members
    # with independent gradients and clear multipliers hold four variables: a minimum.
    curvature = jnp.array(
        [
            [-1.0, 0.0, -2.0, -1.0],
            [0.0, 0.0, 1.0, 0.0],
            [-2.0, 1.0, -2.0, -2.0],
            [-1.0, 0.0, -2.0, 1.0],
        ]
    )
    slope = jnp.array([1.0, 1.25, 0.75, -2.25])
    rates = jnp.array([[-1.0, 0.0, -1.0, -2.0], [0.5, 0.5, -3.0, -2.0]])
    bounds = jnp.array([-1.59375003, -1.03125])
    bends = jnp.array(
        [
            [
                [1.0, 1.0, -1.0, 0.0],
                [1.0, 0.0, -1.0, -1.0],
                [-1.0, -1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, -1.0],
            ],
            [
                [-1.0, -1.0, 1.0, 0.0],
                [-1.0, 0.0, -1.0, 1.0],
                [1.0, -1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0, -1.0],
            ],
        ]
    )

    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * point @ curvature @ point + slope @ point

    def margin(index: int) -> ScalarFunction:
        return lambda point: (
            rates[index] @ point - bounds[index] + 0.5 * point @ bends[index] @ point
        )

    problem = scaled_problem(4, cost, [margin(0), margin(1)], [False, False])
    third, fourth = 0.14, 0.37
    for _ in range(20):
        values = np.array(
            [
                1.09375003 - 2.0 * third - 2.0 * fourth - 0.5 * fourth**2,
                0.06250003 - 0.5 * third**2 - third * fourth,
            ]
        )
        slopes = np.array([[-2.0, -2.0 - fourth], [-third - fourth, -third]])
        third, fourth = np.array([third, fourth]) - np.linalg.solve(slopes, values)
    corner = np.array([1.0, 0.0, third, fourth])
    cost_gradient = np.asarray(curvature) @ corner + np.asarray(slope)
    margin_gradients = np.asarray(rates) + np.asarray(bends) @ corner
    expected_multipliers = np.linalg.solve(margin_gradients[:, 2:].T, cost_gradient[2:])
    held = cost_gradient - expected_multipliers @ margin_gradients

    result = refine(problem, np.array([0.75, 0.0, 0.0, 0.5]), 1.0, 50)

    assert_allclose(expected_multipliers, [0.3952, 0.9980], rtol=1e-3)
    assert_allclose(held[:2], [-0.2403, 1.4688], rtol=1e-3)
    assert_allclose(float(cost(jnp.asarray(corner))), -0.93873, rtol=1e-5)
    assert result.converged
    assert_allclose(result.point, corner, rtol=0.0, atol=1e-9)
    assert_allclose(result.multipliers, expected_multipliers, rtol=1e-6)


def test_a_start_within_tolerance_of_a_feasible_set_shorter_than_the_tolerance() -> None:
    # Minimize u0 u1 - u0 / 2 - 9 u1 / 4 on the line u0 + 3 u1 = 3/4, written as
    # 3/16 - u0 / 4 - 3 u1 / 4 = 0, with u0 - u0**2 / 2 - u1**2 / 2 at least
    # 0.468749999 and u0**2 / 2 - u0 u1 - u0 at least -0.468751. With u1 = t on the
    # line, the first of those two margins is 1e-9 - 3 t / 4 - 5 t**2, which allows t
    # up to 1.3e-9, the second is 1e-6 + 15 t**2 / 2, which allows any, and the cost
    # is -3/8 - 3 t**2. The feasible set is that stretch of the line, 1.3e-9 long from
    # (3/4, 0), and its far end is the minimum. The start is off the line by a margin
    # of 3.75e-8, within the tolerance on a constraint, and within the tolerance on a
    # step of every feasible point: it is a minimum as far as the tolerances tell.
    # The step that would put u1 on its limit, 5e-8 away, and keep the margin of the
    # line takes u0 three times as far from the feasible set, and is not taken.
    problem = scaled_problem(
        2,
        lambda point: point[0] * point[1] - 0.5 * point[0] - 2.25 * point[1],
        [
            lambda point: 0.5 * point[0] ** 2 - point[0] * point[1] - point[0] + 0.468751,
            lambda point: point[0] - 0.5 * point[0] ** 2 - 0.5 * point[1] ** 2 - 0.468749999,
            lambda point: 0.1875 - 0.25 * point[0] - 0.75 * point[1],
        ],
        [False, False, True],
    )

    result = refine(problem, np.array([0.75, 5.0e-8]), 1.0, 50)

    assert POINT_TOLERANCE > 5.0e-8
    assert FEASIBILITY_TOLERANCE > 3.75e-8
    assert result.converged
    assert_allclose(result.point, [0.75, 0.0], rtol=0.0, atol=POINT_TOLERANCE)


def test_a_minimum_on_an_equality_beside_two_inequalities_that_do_not_hold_it() -> None:
    # Minimize u0 u1 + u1**2 / 2 - 2 u1 u2 + 5 u0 / 2 - 13 u1 / 2 - 3 u2 subject to
    # u0 - 2 u1 - 2 u2 + 1 - u0**2 / 2 - u0 u2 + u1 u2 - u2**2 / 2 = 0, to
    # u0 - 2 u1 - 2 u2 + 1.0000003 >= 0 and to 1.000000001 - 2 u1 >= 0. At
    # (0, 1/2, 0) the equality holds, the two inequalities have margins of 3e-7 and
    # 1e-9, and u0 and u2 are on their lower limits. The gradient of the cost there,
    # (3, -6, -4), is 3 times that of the equality, (1, -2, -3/2), plus (0, 0, 1/2):
    # the multiplier of the equality is 3, the limit of u2 holds it with 1/2, and
    # neither the limit of u0 nor an inequality is needed. The one direction left is
    # (2, 1, 0), which keeps the equality to first order and takes u0 inside. Along
    # it the Lagrangian, with the second derivatives H of the cost and C of the
    # equality, has the curvature d (H - 3 C) d = 12 + 4 + 1 = 17: a minimum.
    #
    # The first inequality has the gradient of the equality without its curvature,
    # and the second is 1e-9 from its bound: a step of the tolerance reaches both, and
    # neither holds the point. The start is 1.3e-7 away, where the equality is off by
    # 1.1e-7, more than its tolerance.
    problem = scaled_problem(
        3,
        lambda point: (
            point[0] * point[1]
            + 0.5 * point[1] ** 2
            - 2.0 * point[1] * point[2]
            + 2.5 * point[0]
            - 6.5 * point[1]
            - 3.0 * point[2]
        ),
        [
            lambda point: (
                point[0]
                - 2.0 * point[1]
                - 2.0 * point[2]
                + 1.0
                - 0.5 * point[0] ** 2
                - point[0] * point[2]
                + point[1] * point[2]
                - 0.5 * point[2] ** 2
            ),
            lambda point: point[0] - 2.0 * point[1] - 2.0 * point[2] + 1.0000003,
            lambda point: 1.000000001 - 2.0 * point[1],
        ],
        [True, False, False],
    )

    result = refine(problem, np.array([1.3e-7, 0.5, 1.0e-8]), 1.0, 50)

    assert FEASIBILITY_TOLERANCE < 1.1e-7
    assert result.converged
    assert_allclose(result.point, [0.0, 0.5, 0.0], rtol=0.0, atol=1e-9)
    assert_allclose(result.multipliers, [3.0, 0.0, 0.0], rtol=1e-9, atol=1e-9)


def test_a_squared_equality_is_left_no_further_than_its_rounding_error_hides() -> None:
    # Minimize u H u / 2 + g u subject to the two equalities A u - b + u C u / 2 = 0
    # below. The first margin is -(u1 + u3 - u0 - 1)**2 / 2 - 2 u2 - u2**2 / 2: within
    # the limits it is never positive, and it vanishes only where u2 = 0 and
    # u1 + u3 - u0 = 1. There the second is -2 u0 - (3 u0**2 - 2 u0 u1 + u1**2) / 2,
    # which vanishes only where u0 = u1 = 0. The start, (0, 0, 0, 1), is the only
    # feasible point and so the minimum, with a cost of 1.
    #
    # It cannot be verified. The gradient of the cost there, (-3, 1, 0, 1), is that of
    # the second margin, and the first, whose gradient is (0, 0, -2, 0), may have any
    # multiplier that is not negative. Whatever it is, the Lagrangian has the
    # curvature -2 along (0, 1, 0, -1), which the limits and both gradients allow.
    #
    # And it may be left. The gradient of the first margin vanishes with the margin
    # along u1 and u3, so a point with u1 + u3 - 1 = e is infeasible by e**2 / 2 only.
    # The rounding error allowed to a margin is 64 rounding errors of the sum of the
    # magnitudes of its terms, which is 1/2 for the first margin near the start and
    # 1 + 2 u1 for the second: 7.1e-15 hides e up to 1.2e-7. The second margin
    # vanishes along that band where e = u1**2 / 2, to second order, so the point
    # can go no further than u1 = 4.9e-4, where the cost is 1 - u1**2 = 1 - 2.4e-7.
    # A margin may be off, besides, by one rounding error of each variable times the
    # magnitude of its gradient along it (issue 129). The gradient of the first margin is
    # (e, -e, -2 - u2, -e), which makes that e (u1 + u3) and next to nothing. That of the
    # second is (-2 - u1 - u3, u1 + u3, 0, 1 + u1) where u0 = u2 = 0, which makes it
    # (u1 + u3) u1 + (1 + u1) u3, below 1.001: one rounding of its terms more, 65 in all.
    # The refinement is run until it stops, with its functions compiled since that
    # takes several hundred steps, and no number of steps makes the result converged.
    curvature = jnp.array(
        [
            [0.0, 0.0, -2.0, -2.0],
            [0.0, -1.0, 1.0, 1.0],
            [-2.0, 1.0, -2.0, -1.0],
            [-2.0, 1.0, -1.0, 0.0],
        ]
    )
    slope = jnp.array([-1.0, 0.0, 1.0, 1.0])
    rates = jnp.array([[-1.0, 1.0, -2.0, 1.0], [-2.0, 0.0, 0.0, 1.0]])
    bounds = jnp.array([0.5, 1.0])
    bends = jnp.array(
        [
            [
                [-1.0, 1.0, 0.0, 1.0],
                [1.0, -1.0, 0.0, -1.0],
                [0.0, 0.0, -1.0, 0.0],
                [1.0, -1.0, 0.0, -1.0],
            ],
            [
                [-1.0, -1.0, 1.0, -1.0],
                [-1.0, 1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 0.0],
                [-1.0, 1.0, 0.0, 0.0],
            ],
        ]
    )

    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * point @ curvature @ point + slope @ point

    def margin(index: int) -> ScalarFunction:
        return lambda point: (
            rates[index] @ point - bounds[index] + 0.5 * point @ bends[index] @ point
        )

    problem = scaled_problem(4, cost, [margin(0), margin(1)], [True, True])
    compiled = replace(
        problem,
        objective_and_gradient=jax.jit(problem.objective_and_gradient),
        objective_hessian=jax.jit(problem.objective_hessian),
        margins=jax.jit(problem.margins),
        margins_jacobian=jax.jit(problem.margins_jacobian),
        margins_hessian=jax.jit(problem.margins_hessian),
    )
    start = np.array([0.0, 0.0, 0.0, 1.0])

    result = refine(compiled, start, 1.0, 1000)

    final_cost = float(cost(jnp.asarray(result.point)))
    final_margins = np.asarray(problem.margins(jnp.asarray(result.point)))
    allowed = np.finfo(np.float64).eps * np.array([64.0 * 0.5001, 65.0 * 1.001])
    assert not result.converged
    assert result.message != MESSAGE_LIMIT
    assert_allclose(result.point, start, rtol=0.0, atol=4.9e-4)
    assert np.all(np.abs(final_margins) <= allowed)
    assert 1.0 - 2.4e-7 <= final_cost <= 1.0


def shared_gradient_saddle(room: float, bend: float = 0.0) -> ScaledProblem:
    """Build the saddle of issue 51 in closed form, with an inequality of a given room.

    With p = u0 - 1/2 and r = u1 - 1/2, the cost is -p**2 + 2 r**2, the equality is
    p**2 - r**2 - 2 u2 = 0 and the inequality is room - 2 u2 + bend p**2 >= 0. At
    (1/2, 1/2, 0) both constraints have the gradient (0, 0, -2) and u2 is on its lower
    limit.
    """

    def cost(point: jax.Array) -> jax.Array:
        return -((point[0] - 0.5) ** 2) + 2.0 * (point[1] - 0.5) ** 2

    def equality(point: jax.Array) -> jax.Array:
        return (point[0] - 0.5) ** 2 - (point[1] - 0.5) ** 2 - 2.0 * point[2]

    def inequality(point: jax.Array) -> jax.Array:
        return room - 2.0 * point[2] + bend * (point[0] - 0.5) ** 2

    return scaled_problem(3, cost, [equality, inequality], [True, False])


@pytest.mark.parametrize("room", [1.0e-9, 1.5e-9])
def test_a_saddle_within_the_room_of_an_inequality_with_the_gradient_of_an_equality(
    room: float,
) -> None:
    # The problem of `shared_gradient_saddle`. The equality puts u2 at (p**2 - r**2) / 2,
    # which its limit keeps at zero or more and the inequality at room / 2 or less. With
    # u2 on its limit only p = r and p = -r are feasible, along which the cost is r**2:
    # there the start is a minimum. But with u2 above its limit and r = 0, the points
    # (1/2 + p, 1/2, p**2 / 2) are feasible up to p = sqrt(room), and their cost, -p**2,
    # is lower: the start is a saddle. A room of 1e-9 or 1.5e-9 leaves u2 at most 5e-10
    # or 7.5e-10, less than ACTIVE_TOLERANCE, so every point the refinement stands on
    # has u2 on its limit and the way down cannot be followed. With 1.5e-9 a step along
    # p is taken first, and the refinement stops all the same. The point must not be
    # reported as converged. The feasible point at p = 2e-5 is built here: u2 = 2e-10
    # meets the equality exactly and the inequality with room - 4e-10 to spare, at a cost
    # of -4e-10.
    problem = shared_gradient_saddle(room)
    lower = jnp.array([0.5 + 2.0e-5, 0.5, 2.0e-10])

    result = refine(problem, np.array([0.5, 0.5, 0.0]), 1.0, 300)

    assert room / 2.0 < ACTIVE_TOLERANCE
    assert_allclose(
        np.asarray(problem.margins(lower)), [0.0, room - 4.0e-10], rtol=1e-6, atol=1e-18
    )
    assert float(problem.objective_and_gradient(lower)[0]) < float(
        problem.objective_and_gradient(jnp.asarray(result.point))[0]
    )
    assert not result.converged
    assert result.message == MESSAGE_NO_DECREASE


@pytest.mark.parametrize("room", [4.0e-9, 1.0e-7])
def test_a_saddle_whose_inequality_leaves_room_beyond_the_active_tolerance_is_left(
    room: float,
) -> None:
    # The same problem with a room that lets u2 rise to room / 2, beyond
    # ACTIVE_TOLERANCE. The cost on the feasible set is -p**2 + 2 r**2 with
    # p**2 = r**2 + 2 u2 <= r**2 + room, so it is at least r**2 - room and lowest at
    # r = 0, p = sqrt(room) either way, with u2 = room / 2 and a cost of -room.
    problem = shared_gradient_saddle(room)

    result = refine(problem, np.array([0.5, 0.5, 0.0]), 1.0, 300)

    assert room / 2.0 > ACTIVE_TOLERANCE
    assert result.converged
    assert_allclose(abs(result.point[0] - 0.5), math.sqrt(room), rtol=1e-6)
    assert_allclose(result.point[1:], [0.5, room / 2.0], rtol=1e-6)
    final_cost = problem.objective_and_gradient(jnp.asarray(result.point))[0]
    assert_allclose(float(final_cost), -room, rtol=1e-6)


def test_the_reach_of_a_move_followed_to_second_order() -> None:
    # The problem of `shared_gradient_saddle` at its start, with the equality followed
    # and the inequality and the limit of u2 released. Both have the gradient of the
    # equality, so the move d = (1, 0, 0) changes neither to first order. Followed to
    # second order on the equality, the path is u + t d + t**2 w / 2 with
    # -2 w2 = -d C d = -2, the least such w being (0, 0, 1): u2 = t**2 / 2, which
    # leaves its limit. The inequality then falls as room - t**2 and is met at
    # t = sqrt(room). With a room of 1e-9 that is 3.16e-5 of the move. Bent by
    # p**2 / 2 of its own, the inequality falls as room - t**2 / 2 and is met at
    # t = sqrt(2 room).
    room = 1.0e-9
    start = np.array([0.5, 0.5, 0.0])
    is_free = np.ones(3, dtype=bool)
    is_active = np.array([True, False])
    reaches = []
    for bend in (0.0, 0.5):
        expansion = _expand(shared_gradient_saddle(room, bend), start, 1.0)
        reaches.append(
            _second_order_reach(
                expansion,
                _solve(expansion, is_free, is_active),
                is_free,
                is_active,
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
                np.array([False, True]),
            )
        )
    expansion = _expand(shared_gradient_saddle(room), start, 1.0)
    solution = _solve(expansion, is_free, is_active)
    unbounded = _second_order_reach(
        expansion,
        solution,
        is_free,
        is_active,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([False, False]),
    )

    assert_allclose(reaches, [math.sqrt(room), math.sqrt(2.0 * room)], rtol=1e-9)
    assert unbounded == 1.0


def test_a_rescued_move_leaves_out_its_step_beyond_a_dependent_limit() -> None:
    # The problem of `shared_gradient_saddle` with a room of 1e-9, at p = 3e-8 beside
    # the saddle: the equality has the gradient (6e-8, 0, -2), which the limit of u2
    # matches within what a move of the tolerance on a step can change it by, 2e-7 times
    # its second derivatives. The move (-1, 0, -3e-8) keeps the equality to first order
    # and would take u2 below its limit by its last component, which says nothing: left
    # out, the move along p is cut by the lower limit of u0 at 1/2 + 3e-8. To second
    # order the inequality is met at sqrt(room) = 3.16e-5 along p, and the model,
    # -p**2 + 2 r**2 with the equality's multiplier zero, falls there from the cost at
    # p = 3e-8 by 1e-9 - 6e-8 * 3.16e-5.
    room = 1.0e-9
    offset = 3.0e-8
    expansion = _expand(shared_gradient_saddle(room), np.array([0.5 + offset, 0.5, 0.0]), 1.0)
    is_free = np.ones(3, dtype=bool)
    is_active = np.array([True, False])
    released_limits = np.array([0.0, 0.0, 1.0])
    released_constraints = np.array([False, True])
    solution = _solve(expansion, is_free, is_active)
    dependent_limits, dependent_constraints = _dependent_members(
        expansion, solution, is_free, is_active, released_limits != 0.0, released_constraints
    )

    rescue = _rescue(
        expansion,
        solution,
        is_free,
        is_active,
        np.array([-1.0, 0.0, -offset]),
        released_limits,
        released_constraints,
        dependent_limits,
        dependent_constraints,
    )

    assert dependent_limits.tolist() == [False, False, True]
    assert dependent_constraints.tolist() == [False, True]
    assert rescue is not None
    move, allowed = rescue
    assert_allclose(move, [-(0.5 + offset), 0.0, 0.0], rtol=1e-12)
    assert_allclose(allowed * (0.5 + offset), math.sqrt(room), rtol=1e-3)


def test_a_point_that_an_inequality_with_the_gradient_of_an_equality_isolates_is_kept() -> None:
    # Minimize 5 u0 / 4 + 2 u1 - 2 u0 u1 subject to the equality
    # 29/32 - 2 u1 + (u1**2 - u0**2) / 2 = 0 and the inequalities u0 - 2 u1 >= -3/4 and
    # u0 / 4 + 3 u1 / 2 >= 13/16, from fuzz seed 301, start 1. With e0 = u0 - 1/4 and
    # e1 = u1 - 1/2 the equality is exactly -e0 / 4 - 3 e1 / 2 + (e1**2 - e0**2) / 2 = 0
    # and the second inequality is e0 / 4 + 3 e1 / 2 >= 0: on the equality it is
    # (e1**2 - e0**2) / 2, and near (1/4, 1/2), where the equality runs along
    # e1 = -e0 / 6, that is negative. (1/4, 1/2), where all three hold with equality, is
    # the only feasible point nearby, and so a minimum.
    #
    # The gradients of the equality and of the second inequality there are opposite,
    # (-1/4, -3/2) and (1/4, 3/2), so with the inequality released its rate along
    # d = (1, -1/6), the move of the model along the equality, is zero within doubt. To
    # second order the equality takes -(1/4) w0 - (3/2) w1 = -d C d = 35/36, and the
    # inequality, which has no second derivatives, then changes at the rate
    # (1/4, 3/2) w = -35/36. With no room at the point it stops the move at once: that
    # move is no way down.
    #
    # Along the equality the second inequality is violated by (35/72) e0**2 to second
    # order, which the 64 rounding errors of its terms, u0 / 4 + 3 u1 / 2 = 13/16,
    # allowed to its margin hide up to e0 = 1.5e-7: the point may end that far away.
    def cost(point: jax.Array) -> jax.Array:
        return 1.25 * point[0] + 2.0 * point[1] - 2.0 * point[0] * point[1]

    def equality(point: jax.Array) -> jax.Array:
        return 29.0 / 32.0 - 2.0 * point[1] + 0.5 * (point[1] ** 2 - point[0] ** 2)

    def first(point: jax.Array) -> jax.Array:
        return point[0] - 2.0 * point[1] + 0.75

    def second(point: jax.Array) -> jax.Array:
        return 0.25 * point[0] + 1.5 * point[1] - 13.0 / 16.0

    problem = scaled_problem(2, cost, [equality, first, second], [True, False, False])
    corner = np.array([0.25, 0.5])
    expansion = _expand(problem, corner, 1.0)
    is_free = np.ones(2, dtype=bool)
    is_active = np.array([True, False, False])

    reach = _second_order_reach(
        expansion,
        _solve(expansion, is_free, is_active),
        is_free,
        is_active,
        np.array([1.0, -1.0 / 6.0]),
        np.zeros(2),
        np.array([False, False, True]),
    )
    result = refine(problem, np.array([0.250000000005803, 0.5]), 1.0, 50)

    assert_allclose(np.asarray(expansion.margins), [0.0, 0.0, 0.0], rtol=0.0, atol=1e-15)
    hidden = math.sqrt(64.0 * np.finfo(np.float64).eps * 13.0 / 16.0 / (35.0 / 72.0))
    assert reach == 0.0
    assert result.converged
    assert 1.5e-7 < hidden < 1.6e-7
    assert_allclose(result.point, corner, rtol=0.0, atol=hidden)


def test_a_rescued_move_is_tried_only_once_no_other_move_is_taken() -> None:
    # Fuzz seed 2235, start 5. Minimize u H u / 2 + g u with the two inequalities
    # A u - b + u C u / 2 >= 0 below, from a point beside (1/2, 3/4, 0) where the second
    # inequality and the first, violated by 5e-8, have nearly the same gradient. A move
    # whose step on the second is zero within doubt is rescued there. Tried before the
    # others, it leads the point to stop beside the start, near where the cost is
    # -43/16. The other moves lead further: to the face u1 = 1 along the second
    # inequality, on which
    # -u0 + 3 u2 - u0 u2 - 0.0937499 = 0 gives u0 = (3 u2 - 0.0937499) / (1 + u2) and the
    # cost is u0 (u2 - 1) + 2 u2 + u2**2 / 2 - 11/4. Its lowest point on 0 <= u2 <= 1 is
    # found here, at u2 = 0.1013 and u0 = 0.1909, with a cost of -2.7138 and the first
    # inequality 0.079 from its bound.
    curvature = jnp.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    slope = jnp.array([-2.0, -2.75, 1.0])
    rates = jnp.array([[-2.5, -3.5, 1.5], [-2.0, -2.0, 2.0]])
    bounds = jnp.array([-3.09375, -2.4062501])
    bends = jnp.array(
        [
            [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]],
            [[0.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 0.0]],
        ]
    )

    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * point @ curvature @ point + slope @ point

    def margin(index: int) -> ScalarFunction:
        return lambda point: (
            rates[index] @ point - bounds[index] + 0.5 * point @ bends[index] @ point
        )

    def first_variable(third: float) -> float:
        return (3.0 * third - 0.0937499) / (1.0 + third)

    def on_the_face(third: float) -> float:
        return first_variable(third) * (third - 1.0) + 2.0 * third + 0.5 * third**2 - 2.75

    lowest = minimize_scalar(
        on_the_face, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-12}
    )
    face_minimum = np.array([first_variable(lowest.x), 1.0, lowest.x])
    problem = scaled_problem(3, cost, [margin(0), margin(1)], [False, False])
    face_margins = np.asarray(problem.margins(jnp.asarray(face_minimum)))

    result = refine(problem, np.array([0.5000000405749341, 0.75, 0.0]), 1.0, 300)

    assert_allclose(face_margins[1], 0.0, atol=1e-12)
    assert face_margins[0] > 0.07
    assert result.converged
    assert_allclose(result.point, face_minimum, rtol=0.0, atol=1e-6)
    assert_allclose(float(cost(jnp.asarray(result.point))), lowest.fun, rtol=1e-9)


def test_a_rescued_move_that_lowers_the_quantity_is_taken() -> None:
    # Minimize 2 u1 subject to the inequalities u1 - 1/2 - 4 x**2 >= 0 and
    # u1 - 1/2 + 3 x**2 / 2 >= 0, with x = u0 - t, t = 1 - x0 and x0 = 5 * 2**-25, the
    # `offset` below. The two touch at (t, 1/2) with the common gradient (0, 1). Near
    # it the feasible set is u1 >= 1/2 + 4 x**2, on which the cost, 1 + 8 x**2, is
    # lowest at (t, 1/2). Any multipliers (l0, l1) that add up to 2 balance the
    # gradient there. The Lagrangian curves along x by 8 l0 - 3 l1, which is positive
    # only for l0 > 6/11: those multipliers show that the point is a minimum.
    #
    # The start, (1, 1/2 + 4 x0**2), has u0 on its upper limit, the first inequality
    # met exactly and the second met with 11 x0**2 / 2 to spare. Every number in it is
    # exact in binary. A start closer to the minimum than POINT_TOLERANCE would be
    # taken for it without a step. The gradients of the two inequalities
    # there, (-8 x0, 1) and (3 x0, 1), count as dependent because x0 is less than
    # twice POINT_TOLERANCE (see `_distinct_count`).
    #
    # Released from its limit, u0 can follow either inequality.
    # - Along the second at its margin, u1 - 1/2 = 11 x0**2 / 2 - 3 x**2 / 2. Inside
    #   |x| < x0 the cost is higher than at the start by 3 (x0**2 - x**2), and beyond
    #   it the first inequality is violated by 11 (x**2 - x0**2) / 2: that way down
    #   leads nowhere.
    # - Along the first, the move towards (t, 1/2) is d = (-x0, -8 x0**2) to first
    #   order. It changes the second inequality at the rate 3 x0 (-x0) - 8 x0**2 =
    #   -11 x0**2 < 0, so the sign test turns it down. Followed to second order on the
    #   first inequality, with a correction w of second component 8 x0**2, the second
    #   curves along the path by d C d + a w = 3 x0**2 + 8 x0**2 = 11 x0**2 > 0, so
    #   the move is rescued.
    #
    # The only step to the minimum is therefore a rescued move, and it reaches the
    # minimum in one step.
    offset = 5.0 * 2.0**-25
    tangency = 1.0 - offset

    def cost(point: jax.Array) -> jax.Array:
        return 2.0 * point[1]

    def first(point: jax.Array) -> jax.Array:
        return point[1] - 0.5 - 4.0 * (point[0] - tangency) ** 2

    def second(point: jax.Array) -> jax.Array:
        return point[1] - 0.5 + 1.5 * (point[0] - tangency) ** 2

    problem = scaled_problem(2, cost, [first, second], [False, False])
    start = np.array([1.0, 0.5 + 4.0 * offset**2])

    result = refine(problem, start, 1.0, 300)

    assert POINT_TOLERANCE < offset < 2.0 * POINT_TOLERANCE
    assert_allclose(
        np.asarray(problem.margins(jnp.asarray(start))),
        [0.0, 5.5 * offset**2],
        rtol=1e-15,
        atol=1e-30,
    )
    assert result.converged
    assert result.step_count == 1
    assert_allclose(result.point, [tangency, 0.5], rtol=0.0, atol=1e-12)
    assert_allclose(float(np.sum(result.multipliers)), 2.0, rtol=1e-12)
    assert 8.0 * result.multipliers[0] - 3.0 * result.multipliers[1] > 0.0


@pytest.mark.parametrize("split", [(0.0, 2.0), (2.0, 0.0), (0.5, 1.5)])
def test_the_ranges_of_two_inequalities_with_one_gradient_beside_two_limits(
    split: tuple[float, float],
) -> None:
    # Seed 6358 of the differential fuzz, as issue 55 states it. Minimize
    # u H u / 2 + g u with the two margins A u - b + u C u / 2 below at least zero. At
    # s = (3/4, 0, 1/2, 1) both margins are 1e-9 and both have the gradient
    # a = (3/4, 1, 3/2, 5/2): for the first, A + C s with
    # C s = (-1/4, -5/4, 3/4, 0), and for the second with C s = (3/4, 1, 1/2, 3/2).
    # The gradient of the cost, H s + g = (3/2, 3, 3, 4), is 2 a + (0, 1, 0, -1): the
    # lower limit of u1 and the upper limit of u3 each hold it with 1, whatever the
    # two multipliers are, since both margins have the same gradient along u1 and u3
    # too. So the multipliers are any two that add up to 2 with neither negative:
    # each goes from 0 to 2, whichever of them the point was verified with.
    curvature = jnp.array(
        [
            [0.0, 1.0, -2.0, 1.0],
            [1.0, 0.0, -1.0, -1.0],
            [-2.0, -1.0, -2.0, 0.0],
            [1.0, -1.0, 0.0, -1.0],
        ]
    )
    slope = jnp.array([1.5, 3.75, 5.5, 4.25])
    rates = jnp.array([[1.0, 2.25, 0.75, 2.5], [0.0, 0.0, 1.0, 1.0]])
    bounds = jnp.array([3.718749999, 2.656249999])
    bends = jnp.array(
        [
            [
                [-1.0, -1.0, 1.0, 0.0],
                [-1.0, -1.0, 1.0, -1.0],
                [1.0, 1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
            ],
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 1.0],
                [0.0, 0.0, -1.0, 1.0],
                [0.0, 1.0, 1.0, 1.0],
            ],
        ]
    )

    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * point @ curvature @ point + slope @ point

    def margin(index: int) -> ScalarFunction:
        return lambda point: (
            rates[index] @ point - bounds[index] + 0.5 * point @ bends[index] @ point
        )

    problem = scaled_problem(4, cost, [margin(0), margin(1)], [False, False])
    expansion = _expand(problem, np.array([0.75, 0.0, 0.5, 1.0]), 1.0)

    ranges = _multiplier_ranges(expansion, np.array(split)).ends

    assert_allclose(expansion.margins, [1.0e-9, 1.0e-9], rtol=1e-5)
    assert_allclose(expansion.jacobian, [[0.75, 1.0, 1.5, 2.5]] * 2, rtol=1e-15)
    assert_allclose(expansion.gradient, [1.5, 3.0, 3.0, 4.0], rtol=1e-15)
    assert_allclose(ranges, [[0.0, 2.0], [0.0, 2.0]], rtol=0.0, atol=1e-9)


def three_margins_in_a_plane(tilt: float) -> ScaledProblem:
    """A corner of three inequalities in two variables, the third nearly along the first.

    The cost is u0 + u1 + |u - (1/2, 1/2)|**2 / 2 and the margins are u0 - 1/2,
    u1 - 1/2 and (u0 - 1/2) + tilt (u1 - 1/2). At (1/2, 1/2) all three vanish, with
    the gradients (1, 0), (0, 1) and (1, tilt), and the gradient of the cost is (1, 1).
    """
    centre = jnp.array([0.5, 0.5])
    return scaled_problem(
        2,
        lambda point: jnp.sum(point) + 0.5 * jnp.sum((point - centre) ** 2),
        [
            lambda point: point[0] - 0.5,
            lambda point: point[1] - 0.5,
            lambda point: (point[0] - 0.5) + tilt * (point[1] - 0.5),
        ],
        [False, False, False],
    )


@pytest.mark.parametrize(("factor", "is_one_number"), [(1.5, True), (2.5, False)])
def test_ends_closer_than_twice_the_tolerance_of_a_multiplier_are_the_multiplier(
    factor: float, is_one_number: bool
) -> None:
    # With the multipliers (1, 1, 0) the gradient of the cost is balanced. Any t from 0
    # to 1 may go to the third margin, which takes t from the first and tilt * t from
    # the second: the first and the third go from 0 to 1, and the second from
    # 1 - tilt to 1. With tilt at 1.5 times the tolerance within which the second
    # multiplier is known, its two ends are given as the multiplier itself, and with
    # tilt at 2.5 times that tolerance they are not.
    base = np.array([1.0, 1.0, 0.0])
    centre = np.array([0.5, 0.5])
    rough = _expand(three_margins_in_a_plane(1.0e-9), centre, 1.0)
    tilt = factor * float(_multiplier_tolerances(rough, _working_set(rough).base)[1][1])
    expansion = _expand(three_margins_in_a_plane(tilt), centre, 1.0)
    tolerance = float(_multiplier_tolerances(expansion, _working_set(expansion).base)[1][1])

    ranges = _multiplier_ranges(expansion, base).ends

    assert_allclose(tilt, factor * tolerance, rtol=1e-3)
    assert_allclose(ranges[0], [0.0, 1.0], rtol=0.0, atol=1e-12)
    assert_allclose(ranges[2], [0.0, 1.0], rtol=0.0, atol=1e-12)
    if is_one_number:
        assert ranges[1].tolist() == [1.0, 1.0]
    else:
        assert_allclose(ranges[1], [1.0 - tilt, 1.0], rtol=1e-12)


def test_the_room_of_a_limit_that_pulls_the_wrong_way_within_tolerance_is_zero() -> None:
    # The cost 0.299 u + 5e4 u**2 with the margin u given twice, at u = 0, where the
    # variable is on its lower limit. Given the multipliers (0.3, 0), the limit is left
    # with a pull of 0.299 - 0.3 = -1e-3, the wrong way by less than the tolerance of
    # a pull under that curvature. It is taken as zero: the two multipliers may share
    # the 0.3 in any way and may not add up to more, so that each goes from 0 to 0.3.
    # With a room of -1e-3 they would have to add up to 0.299.
    problem = scaled_problem(
        1,
        lambda point: 0.299 * point[0] + 5.0e4 * point[0] ** 2,
        [lambda point: point[0], lambda point: point[0]],
        [False, False],
    )
    expansion = _expand(problem, np.array([0.0]), 1.0)

    ranges = _multiplier_ranges(expansion, np.array([0.3, 0.0])).ends

    assert_allclose(ranges, [[0.0, 0.3], [0.0, 0.3]], rtol=0.0, atol=1e-12)


def one_margin_at_two_lengths(pull: float) -> ScaledProblem:
    """A margin and four times that margin, under a cost that pulls weakly across them.

    The cost is pull (u0 + u1) + |u - (1/2, 1/2)|**2 / 2 and the margins are
    u0 + u1 - 1 and 4 (u0 + u1 - 1). At (1/2, 1/2) both vanish, with the gradients
    (1, 1) and (4, 4), and the gradient of the cost is pull (1, 1).
    """
    centre = jnp.array([0.5, 0.5])
    return scaled_problem(
        2,
        lambda point: pull * jnp.sum(point) + 0.5 * jnp.sum((point - centre) ** 2),
        [lambda point: jnp.sum(point) - 1.0, lambda point: 4.0 * (jnp.sum(point) - 1.0)],
        [False, False],
    )


@pytest.mark.parametrize(("factor", "is_one_number"), [(1.5, True), (2.5, False)])
def test_ends_closer_than_twice_the_tolerance_are_the_multiplier_for_a_dependent_gradient(
    factor: float, is_one_number: bool
) -> None:
    # With the multipliers (m, n) the gradient of the cost is balanced where
    # m + 4 n = pull with neither negative: m goes from 0 to pull and n from 0 to
    # pull / 4. One of the two gradients depends on the other and has no tolerance of
    # its own. Its multiplier is known as well as the other, which it moves: where
    # the first is known within a tolerance, the second is within a quarter of it. With
    # pull at 1.5 times the tolerance of the first, the ends of both are given as the
    # multipliers themselves, and with pull at 2.5 times that tolerance they are not.
    centre = np.array([0.5, 0.5])

    def tolerance_of_first(pull: float) -> float:
        expansion = _expand(one_margin_at_two_lengths(pull), centre, 1.0)
        known = _multiplier_tolerances(expansion, _working_set(expansion).base)[1]
        return float(max(known[0], 4.0 * known[1]))

    pull = factor * tolerance_of_first(1.0e-9)
    expansion = _expand(one_margin_at_two_lengths(pull), centre, 1.0)

    ranges = _multiplier_ranges(expansion, np.array([pull, 0.0])).ends

    assert_allclose(pull, factor * tolerance_of_first(pull), rtol=1e-3)
    if is_one_number:
        assert ranges.tolist() == [[pull, pull], [0.0, 0.0]]
    else:
        assert_allclose(ranges, [[0.0, pull], [0.0, 0.25 * pull]], rtol=0.0, atol=1e-9 * pull)


@pytest.mark.parametrize(("factor", "is_one_number"), [(1.5, True), (2.5, False)])
def test_ends_closer_than_twice_the_tolerance_of_the_pull_on_a_limit_are_the_multiplier(
    factor: float, is_one_number: bool
) -> None:
    # The cost pull u + u**2 / 2 has its minimum over u >= 0 at u = 0, where the lower
    # limit holds the slope, pull. The margin u vanishes there. With no free variable
    # no gradient fixes its multiplier, which may take any part of the pull: it goes
    # from 0 to pull. The upper end is where the pull on the limit reaches zero, and is
    # known as well as that pull. With pull at 1.5 times the tolerance of the pull on
    # the limit both ends are given as the multiplier, and with 2.5 times they are not.
    def cost_with(pull: float) -> ScaledProblem:
        return scaled_problem(
            1,
            lambda point: pull * point[0] + 0.5 * point[0] ** 2,
            [lambda point: point[0]],
            [False],
        )

    def tolerance_of_limit(pull: float) -> float:
        expansion = _expand(cost_with(pull), np.array([0.0]), 1.0)
        return float(_multiplier_tolerances(expansion, _working_set(expansion).base)[0][0])

    pull = factor * tolerance_of_limit(1.0e-9)
    expansion = _expand(cost_with(pull), np.array([0.0]), 1.0)

    ranges = _multiplier_ranges(expansion, np.zeros(1)).ends

    assert_allclose(pull, factor * tolerance_of_limit(pull), rtol=1e-3)
    if is_one_number:
        assert ranges.tolist() == [[0.0, 0.0]]
    else:
        assert_allclose(ranges, [[0.0, pull]], rtol=0.0, atol=1e-9 * pull)


def test_a_limit_that_pulls_the_wrong_way_within_tolerance_leaves_no_room() -> None:
    # The cost -1e-3 u + 5e4 u**2 has its minimum at u = 1e-8, within the tolerance on
    # a step of the lower limit, so that u = 0 counts as the minimum although the slope
    # there, -1e-3, pulls the variable off its limit. The margin u, given twice,
    # vanishes there. With no free variable neither margin is tied to the other. A
    # multiplier of either may not fall below zero, and their sum may not rise above
    # what the limit holds, which is taken as zero and not as -1e-3: both stay at zero.
    problem = scaled_problem(
        1,
        lambda point: -1.0e-3 * point[0] + 5.0e4 * point[0] ** 2,
        [lambda point: point[0], lambda point: point[0]],
        [False, False],
    )
    expansion = _expand(problem, np.array([0.0]), 1.0)
    working = _working_set(expansion)

    ranges = _multiplier_ranges(expansion, np.zeros(2)).ends

    assert _has_valid_signs(expansion, working.limit_sign, working.base, ~working.is_free)
    assert float(working.limit_sign[0] * working.base.pull[0]) == -1.0e-3
    assert ranges.tolist() == [[0.0, 0.0], [0.0, 0.0]]


@pytest.mark.parametrize("rate", [1.0, 5.0e-10, 1.0e-20, 1.0e20])
def test_the_furthest_value_under_conditions_of_very_different_sizes(rate: float) -> None:
    # Maximize t0 where rate (t0 + t1) <= 0, -t0 <= 1/2 and -t1 <= 1/2. The first
    # condition keeps t0 below -t1, which the third keeps below 1/2, whatever the rate.
    furthest = _furthest(
        np.array([1.0, 0.0]),
        np.array([[rate, rate], [-1.0, 0.0], [0.0, -1.0]]),
        np.array([0.0, 0.5, 0.5]),
    )

    assert_allclose(furthest, 0.5, rtol=1e-12)


@pytest.mark.parametrize(
    ("rates", "room"),
    [
        ([[1.0, 1.0], [1.0, 1.0]], [0.5e-8, 1.0e-8]),
        ([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]], [0.5e-8, 1.0, 1.0e-8, 0.75e-8]),
    ],
)
def test_the_furthest_value_where_every_room_is_far_smaller_than_one(
    rates: list[list[float]], room: list[float]
) -> None:
    # Maximize t0 + t1 where t0 + t1 is at most 0.5e-8 and at most 1e-8: the first
    # condition is the value itself, 0.5e-8. The second program has a third such
    # condition, of room 0.75e-8, and a condition 0 t0 + 0 t1 <= 1, which holds
    # whatever the unknowns are. A solver that accepts a condition broken by 1e-7
    # returns 1e-8 for both.
    furthest = _furthest(np.array([1.0, 1.0]), np.array(rates), np.array(room))

    assert_allclose(furthest, 0.5e-8, rtol=1e-12)


@pytest.mark.parametrize("loose_rate", [6.0e-8, 4.0e-8, 1.0e-8])
@pytest.mark.parametrize("is_tightest_first", [False, True])
def test_the_furthest_value_beside_a_condition_far_looser_than_the_others(
    loose_rate: float, is_tightest_first: bool
) -> None:
    # Maximize t where t <= 3, t <= 1, loose_rate t <= 1 and -t <= 0: the second
    # condition gives 1. The third allows t up to 1 / loose_rate, 1.7e7 or more: beside
    # it, a solver with an absolute tolerance cannot tell 1 from 3.
    rates = [[1.0], [1.0], [loose_rate], [-1.0]]
    room = [1.0, 3.0, 1.0, 0.0] if is_tightest_first else [3.0, 1.0, 1.0, 0.0]

    furthest = _furthest(np.array([1.0]), np.array(rates), np.array(room))

    assert_allclose(furthest, 1.0, rtol=1e-12)


@pytest.mark.parametrize("small_rate", [1.0e-8, 5.0e-10, 1.0e-12])
def test_the_furthest_value_along_an_unknown_that_a_condition_barely_feels(
    small_rate: float,
) -> None:
    # Maximize t1 where small_rate t1 <= t0, t0 <= 1 and t1 <= 1e15: t1 is at most
    # 1 / small_rate, which is 1e8, 2e9 or 1e12.
    furthest = _furthest(
        np.array([0.0, 1.0]),
        np.array([[-1.0, small_rate], [1.0, 0.0], [0.0, 1.0]]),
        np.array([0.0, 1.0, 1.0e15]),
    )

    assert_allclose(furthest, 1.0 / small_rate, rtol=1e-12)


@pytest.mark.parametrize("has_other_conditions", [True, False])
def test_the_furthest_value_where_the_function_is_a_condition_to_rounding(
    has_other_conditions: bool,
) -> None:
    # Maximize 0.3 (t0 - t1) where 0.2 (t0 - t1) <= 0.1, alone or with t0 >= 0,
    # t1 - t0 <= 0.04 / 0.3 and t1 >= 0: the first condition gives t0 - t1 <= 1/2, and
    # the value 0.15, at t0 = 1/2 and t1 = 0. The first rate of the function is one
    # rounding above 0.3, as the rates of a multiplier are when they come from a
    # factorization: the function is still 3/2 of that condition, as far as rates can
    # be told apart.
    rates = [[0.2, -0.2]] + [[-0.1, 0.0], [-0.3, 0.3], [0.0, -0.4]] * has_other_conditions
    room = [0.1] + [0.0, 0.04, 0.0] * has_other_conditions

    furthest = _furthest(np.array([0.3 * (1.0 + 2.0**-52), -0.3]), np.array(rates), np.array(room))

    assert_allclose(furthest, 0.15, rtol=1e-12)


@pytest.mark.parametrize("offset", [1.0e-6, 2.0**-28, 2.0**-31])
def test_the_furthest_value_of_a_function_that_is_no_condition_by_more_than_the_tolerance(
    offset: float,
) -> None:
    # Maximize t0 + (1 + offset) t1 where t0 + t1 <= 1. Along (-1, 1) the condition
    # does not change and the function rises by the offset: a part in a million,
    # 3.7e-9 or 4.7e-10. The least-squares share of the condition, 1 + offset / 2,
    # misses each of the two gains by half the offset, which is a quarter of the offset
    # beside the terms of each sum and its gain: 1.2e-10 at the least, more than the
    # 1e-10 within which a set may still give a function. Nothing bounds this one.
    furthest = _furthest(np.array([1.0, 1.0 + offset]), np.array([[1.0, 1.0]]), np.array([1.0]))

    assert furthest == np.inf


@pytest.mark.parametrize("power", [32, 35, 43])
def test_the_furthest_value_of_a_function_that_may_be_a_condition_is_not_resolved(
    power: int,
) -> None:
    # The same with an offset of 2**-32, 2**-35 or 2**-43. A quarter of it is 5.8e-11
    # at the most, within the 1e-10, and 2.8e-14 at the least, twice the 64 roundings
    # that count as rounding. The function may be the condition, with the value 1, or
    # not, with no bound: the search does not say which.
    furthest = _furthest(
        np.array([1.0, 1.0 + 2.0**-power]), np.array([[1.0, 1.0]]), np.array([1.0])
    )

    assert math.isnan(furthest)


@pytest.mark.parametrize("offset", [3.0 * 2.0**-46, 2.0**-52])
def test_the_furthest_value_of_a_function_that_is_a_condition_to_rounding(offset: float) -> None:
    # The same with an offset of 3 * 2**-46 or of one rounding. A quarter of it is
    # 1.07e-14 at the most, three quarters of the 64 roundings: the function is the
    # condition, and the value is its room, 1.
    furthest = _furthest(np.array([1.0, 1.0 + offset]), np.array([[1.0, 1.0]]), np.array([1.0]))

    assert_allclose(furthest, 1.0, rtol=1e-12)


@pytest.mark.parametrize(
    ("power", "is_resolved"), [(16, True), (23, True), (26, False), (32, False)]
)
def test_a_small_part_of_a_function_is_seen_or_the_value_is_not_resolved(
    power: int, is_resolved: bool
) -> None:
    # Maximize t0 + (1 + d) t1 where t0 + t1 <= 1 and d t1 <= 3, with d = 2**-power.
    # The function is the first condition plus the second, so that it is at most
    # 1 + 3 = 4, which it reaches at t1 = 3 / d and t0 = 1 - 3 / d. The share of the
    # second condition is what the gain of t1 holds beyond that of t0, a part d of it.
    # Rounding of 64 parts in 2**52 of the terms of the two sums and of their gains,
    # which come to 2 for each, leaves that share known within 4 * 64 * 2**-52 / d of
    # itself, and the value within three quarters of that: 3.6e-7 of it with
    # d = 2**-23, and 2.9e-6 with d = 2**-26, which is more than the 1e-6 within which
    # a value is given. With d = 2**-32 the first condition alone may give the
    # function besides, with a bound of 1.
    furthest = _furthest(
        np.array([1.0, 1.0 + 2.0**-power]),
        np.array([[1.0, 1.0], [0.0, 2.0**-power]]),
        np.array([1.0, 3.0]),
    )

    if is_resolved:
        assert_allclose(furthest, 4.0, rtol=1e-8)
    else:
        assert math.isnan(furthest)


@pytest.mark.parametrize("power", [16, 20, 23])
def test_the_furthest_value_at_a_corner_of_two_conditions_that_are_nearly_opposite(
    power: int,
) -> None:
    # Maximize t1 where t0 + t1 <= 1 and -t0 - (1 - d) t1 <= 0, with d = 2**-16,
    # 2**-20 or 2**-23. The two conditions, each times 1 / d, add up to t1 <= 1 / d,
    # which is reached at t0 = 1 - 1 / d: the value is 1 / d. It is known as well as
    # the rates are told apart at that angle, a few times 1e-16 / d.
    furthest = _furthest(
        np.array([0.0, 1.0]),
        np.array([[1.0, 1.0], [-1.0, -(1.0 - 2.0**-power)]]),
        np.array([1.0, 0.0]),
    )

    assert_allclose(furthest, 2.0**power, rtol=1e-14 * 2.0**power)


@pytest.mark.parametrize("power", [26, 31, 35, 43])
def test_the_furthest_value_at_a_corner_of_two_conditions_too_nearly_opposite_is_not_resolved(
    power: int,
) -> None:
    # The same with d = 2**-26 or less. The shares of the two conditions, 1 / d each,
    # leave each of the two sums with terms of 2 / d, and rounding of 64 parts in 2**52
    # of those terms moves the share that gives the value by 4 * 64 * 2**-52 / d of
    # itself. That is 3.8e-6 of the value with d = 2**-26, more than the 1e-6 within
    # which a value is given.
    furthest = _furthest(
        np.array([0.0, 1.0]),
        np.array([[1.0, 1.0], [-1.0, -(1.0 - 2.0**-power)]]),
        np.array([1.0, 0.0]),
    )

    assert math.isnan(furthest)


def test_the_furthest_value_at_a_corner_of_two_conditions_opposite_to_rounding() -> None:
    # The same with d = 2**-46: the smallest singular value of the two conditions is
    # d / 4 of the largest, 3.6e-15, a quarter of the 64 roundings below which rates
    # count as dependent. The two are opposite, and nothing bounds t1.
    furthest = _furthest(
        np.array([0.0, 1.0]),
        np.array([[1.0, 1.0], [-1.0, -(1.0 - 2.0**-46)]]),
        np.array([1.0, 0.0]),
    )

    assert furthest == np.inf


def test_the_furthest_value_beside_nearly_opposite_conditions_and_an_unknown_they_do_not_feel() -> (
    None
):
    # Maximize t1 + t2 where t0 + t1 <= 1, -t0 - (1 - 2**-35) t1 <= 0 and t2 <= 1. To
    # the letter the first two bound t1 by 2**35, and the value is 2**35 + 1. Their
    # shares are known within 4 * 64 * 2**-52 * 2**35 of themselves, two parts in a
    # thousand: the value is not resolved, with the third condition as without it.
    furthest = _furthest(
        np.array([0.0, 1.0, 1.0]),
        np.array([[1.0, 1.0, 0.0], [-1.0, -(1.0 - 2.0**-35), 0.0], [0.0, 0.0, 1.0]]),
        np.array([1.0, 0.0, 1.0]),
    )

    assert math.isnan(furthest)


def test_the_furthest_value_beside_nearly_opposite_conditions_that_have_no_room() -> None:
    # Maximize t2 - t0 where 2 t2 <= t0, t0 + 3 t1 <= 0 and -t0 - 3 (1 - 2**-35) t1 <= 0.
    # The last two hold t0 at zero or above, so that the first holds t2 at t0 / 2 or
    # below and the function at -t0 / 2 or below: the value is zero. The function is
    # the three conditions times shares that are not negative, about 1, 2**34 and
    # 2**34. Rounding leaves them known within parts in a thousand, so that their
    # signs are certain, and no room is theirs to multiply: the bound is zero whatever
    # they are.
    furthest = _furthest(
        np.array([-1.0, 0.0, 1.0]),
        np.array([[-1.0, 0.0, 2.0], [1.0, 3.0, 0.0], [-1.0, -3.0 * (1.0 - 2.0**-35), 0.0]]),
        np.array([0.0, 0.0, 0.0]),
    )

    assert furthest == 0.0


@pytest.mark.parametrize(
    ("resolution", "is_resolved"), [(0.0, False), (6.0e-15, False), (1.2e-14, True)]
)
def test_a_value_of_zero_is_resolved_within_what_another_condition_could_add(
    resolution: float, is_resolved: bool
) -> None:
    # Maximize 0.3 (t0 - t1) where 0.2 (t0 - t1) <= 0 and t0 + t1 <= 1. The function
    # is 3/2 of the first condition, whose room is zero: the value is zero. Its first
    # rate is one rounding above 0.3, so it is the condition to rounding and not to
    # the letter, and the second condition could hold a part of it that rounding
    # hides. With both conditions, the share of the second is half the sum of the two
    # gains, each known within 64 roundings of the 0.6 that the terms of its sum and
    # the gain come to: within 64 * 2**-52 * 0.6 = 8.5e-15, which its room of 1 makes
    # 8.5e-15 of the function. The value is zero within a resolution above that.
    furthest = _furthest(
        np.array([0.3 * (1.0 + 2.0**-52), -0.3]),
        np.array([[0.2, -0.2], [1.0, 1.0]]),
        np.array([0.0, 1.0]),
        resolution,
    )

    assert (furthest == 0.0) is is_resolved
    assert math.isnan(furthest) is not is_resolved


@pytest.mark.parametrize(
    ("gains", "rates"),
    [
        ([0.75, -0.75], [[0.5, -0.5], [1.0, 1.0]]),
        ([0.0, 0.3 * 0.2, 0.3 * -0.7], [[0.0, 0.2, -0.7], [1.0, 1.0, 1.0]]),
    ],
)
def test_a_value_of_zero_is_resolved_where_no_other_condition_can_add_to_it(
    gains: list[float], rates: list[list[float]]
) -> None:
    # Two programs like that of the test above, with a resolution of zero, where the
    # second condition can hold no part of the function. In the first the function is
    # 3/2 of the first condition to the letter. In the second it is 0.3 of the first
    # condition, 0.2 t1 - 0.7 t2 <= 0, to rounding, and the second condition feels t0,
    # which the function and the first condition do not: any share of it would show
    # there.
    furthest = _furthest(np.array(gains), np.array(rates), np.array([0.0, 1.0]))

    assert furthest == 0.0


@pytest.mark.parametrize(
    ("other_room", "is_resolved"), [(1.0, True), (8.0e6, True), (4.0e7, False)]
)
def test_a_value_is_resolved_within_a_part_in_a_million_of_itself(
    other_room: float, is_resolved: bool
) -> None:
    # The program of the two tests above with a room of 0.1 for the first condition:
    # the value is 0.15. What the second condition could add is 8.5e-15 times its
    # room: 6.8e-8 with a room of 8e6, and 3.4e-7 with one of 4e7, which is more than
    # the 1.5e-7 that is a part in a million of the value.
    furthest = _furthest(
        np.array([0.3 * (1.0 + 2.0**-52), -0.3]),
        np.array([[0.2, -0.2], [1.0, 1.0]]),
        np.array([0.1, other_room]),
    )

    if is_resolved:
        assert_allclose(furthest, 0.15, rtol=1e-12)
    else:
        assert math.isnan(furthest)


@pytest.mark.parametrize(("other_room", "is_resolved"), [(8.0e6, True), (4.0e7, False)])
def test_a_condition_that_could_add_to_a_value_beside_an_unknown_that_its_set_alone_feels(
    other_room: float, is_resolved: bool
) -> None:
    # The program of the test above with a third unknown that the first condition
    # alone feels: maximize 0.3 (t0 - t1) + 1.5 t2 where 0.2 (t0 - t1) + t2 <= 0.1
    # and t0 + t1 <= the other room. The value is 0.15 and the second condition could
    # add 8.5e-15 times its room as before: the unknown that the set giving the value
    # feels alone does not keep the second condition from holding a part of the
    # function.
    furthest = _furthest(
        np.array([0.3 * (1.0 + 2.0**-52), -0.3, 1.5]),
        np.array([[0.2, -0.2, 1.0], [1.0, 1.0, 0.0]]),
        np.array([0.1, other_room]),
    )

    if is_resolved:
        assert_allclose(furthest, 0.15, rtol=1e-12)
    else:
        assert math.isnan(furthest)


@pytest.mark.parametrize(("other_room", "is_resolved"), [(1.0e6, True), (1.0e9, False)])
def test_a_larger_set_that_does_not_hold_the_one_giving_the_value_adds_nothing(
    other_room: float, is_resolved: bool
) -> None:
    # Maximize t0 + (1 + 2**-52) t1 where t0 + t1 <= 1, t0 + t1 / 2 <= r and
    # t0 / 2 + t1 <= r. The function is the first condition to one rounding, and the
    # value is its room, 1. The two others give the function too, with shares of 2/3
    # and a bound of 4 r / 3: far above, and of no account, for their set does not
    # hold the first condition. Either of them with the first could hold a part of
    # the function that rounding hides. With the second, its share is twice the gain
    # of t0 less that of t1, each known within 64 roundings of the 2 that the terms
    # of its sum and the gain come to: within 8 * 64 roundings, 1.1e-13, times r.
    # That is 1.1e-7 with r of 1e6, less than a part in a million of the value, and
    # 1.1e-4 with r of 1e9.
    furthest = _furthest(
        np.array([1.0, 1.0 + 2.0**-52]),
        np.array([[1.0, 1.0], [1.0, 0.5], [0.5, 1.0]]),
        np.array([1.0, other_room, other_room]),
    )

    if is_resolved:
        assert_allclose(furthest, 1.0, rtol=1e-12)
    else:
        assert math.isnan(furthest)


@pytest.mark.parametrize(("other_room", "is_resolved"), [(1.0e6, True), (1.0e9, False)])
def test_a_larger_set_that_holds_one_of_two_conditions_giving_the_value_adds_nothing(
    other_room: float, is_resolved: bool
) -> None:
    # Maximize t0 + t1 + (1 + 2**-52) t2 where t0 <= 1, t1 + t2 <= 1, t1 + t2 / 2 <= r
    # and t1 / 2 + t2 <= r. The function is the first condition plus the second to
    # one rounding, and the value is their rooms, 2. The first with the two others
    # gives the function too, with shares of 1, 2/3 and 2/3 and a bound of
    # 1 + 4 r / 3: that set holds one of the two conditions that give the value and
    # not the other, and is of no account. Either of the two others with the first
    # two could hold a part of the function that rounding hides. With the third
    # condition, its share is twice the gain of t1 less that of t2, each known within
    # 64 roundings of the 2 that the terms of its sum and the gain come to: within
    # 8 * 64 roundings, 1.1e-13, times r. That is 1.1e-7 with r of 1e6, less than a
    # part in a million of the value, and 1.1e-4 with r of 1e9.
    furthest = _furthest(
        np.array([1.0, 1.0, 1.0 + 2.0**-52]),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.5], [0.0, 0.5, 1.0]]),
        np.array([1.0, 1.0, other_room, other_room]),
    )

    if is_resolved:
        assert_allclose(furthest, 2.0, rtol=1e-12)
    else:
        assert math.isnan(furthest)


def test_a_sum_of_small_terms_counts_beside_sums_of_large_ones() -> None:
    # Maximize the function that is 100 of the first condition plus 0.008 of the
    # second, where -0.035 t1 + 0.0028 t2 <= 0 and 0.012 t0 - 0.0097 t2 <= 4. The value
    # is 100 * 0 + 0.008 * 4 = 0.032. The gain of t0 is 9.6e-5, from the second
    # condition alone, beside gains of -3.5 and 0.28: least squares over the three
    # sums, each in the unit of its largest rate, leaves the share of the second
    # condition known too poorly for the value. With each sum in the unit of its own
    # terms it does not.
    first = np.array([0.0, -0.035, 0.0028])
    second = np.array([0.012, 0.0, -0.0097])

    furthest = _furthest(
        100.0 * first + 0.008 * second, np.array([first, second]), np.array([0.0, 4.0])
    )

    assert_allclose(furthest, 0.032, rtol=1e-9)


def test_the_shares_of_a_set_are_corrected_by_what_they_leave_of_the_gains() -> None:
    # Maximize the function that is 0.009 of the first condition, 4 of the second and
    # 30 of the third, where 0.0025 t1 - 920 t2 <= 1, 870 t0 + 0.9 t1 <= 2 and
    # 21 t2 <= 3. The value is 0.009 + 8 + 90 = 98.009. The shares that the pseudo-
    # inverse gives at once leave more than rounding of the gains: corrected by the
    # shares of what they leave, they do not.
    rates = np.array([[0.0, 0.0025, -920.0], [870.0, 0.9, 0.0], [0.0, 0.0, 21.0]])

    furthest = _furthest(np.array([0.009, 4.0, 30.0]) @ rates, rates, np.array([1.0, 2.0, 3.0]))

    assert_allclose(furthest, 98.009, rtol=1e-9)


@pytest.mark.parametrize(("multiple", "is_resolved"), [(3.0, False), (6.0, True)])
def test_a_share_within_its_doubt_of_zero_does_not_make_a_bound_certain(
    multiple: float, is_resolved: bool
) -> None:
    # Maximize (1 + s) t0 + 10 t1 where t0 + 10 t1 <= 1, t0 <= 0 and -t0 <= 1e9, with s
    # of 3 or 6 times 64 roundings. To the letter the function is the first condition
    # plus s of the second, which has no room: the value is 1. The share s is what the
    # gain of t0 holds beyond a tenth of that of t1, and rounding of 64 parts in 2**52
    # of the terms of the two sums and of their gains, 2 and 20, leaves it known within
    # 4 * 64 roundings. With s of 3 times 64 roundings its sign is not known: were it
    # the other, the function would be the first condition plus as much of the third,
    # whose room would add a million times the 3e-14 that s is.
    offset = multiple * 64.0 * 2.0**-52

    furthest = _furthest(
        np.array([1.0 + offset, 10.0]),
        np.array([[1.0, 10.0], [1.0, 0.0], [-1.0, 0.0]]),
        np.array([1.0, 0.0, 1.0e9]),
    )

    if is_resolved:
        assert_allclose(furthest, 1.0, rtol=1e-12)
    else:
        assert math.isnan(furthest)


@pytest.mark.parametrize(("power", "is_resolved"), [(20, True), (35, False)])
def test_a_set_of_one_size_that_may_bound_lower_than_a_certain_set_of_another(
    power: int, is_resolved: bool
) -> None:
    # Maximize t0 + (1 + d) t1 where t0 + t1 <= 1 and t1 <= 1e6, with d = 2**-20 or
    # 2**-35. The function is the first condition plus d of the second: the value is
    # 1 + 1e6 d, which is 1.95 or 1.000029. With d = 2**-35 the first condition alone
    # may give the function too, within the 1e-10 and not to rounding, and would
    # bound it by 1: 2.9e-5 lower, more than the part in a million within which a
    # value is given.
    furthest = _furthest(
        np.array([1.0, 1.0 + 2.0**-power]),
        np.array([[1.0, 1.0], [0.0, 1.0]]),
        np.array([1.0, 1.0e6]),
    )

    if is_resolved:
        assert_allclose(furthest, 1.0 + 1.0e6 * 2.0**-power, rtol=1e-9)
    else:
        assert math.isnan(furthest)


@pytest.mark.parametrize(("power", "is_resolved"), [(4, True), (40, False)])
def test_a_part_of_a_function_that_a_condition_with_no_room_holds_is_seen_or_not_resolved(
    power: int, is_resolved: bool
) -> None:
    # Maximize the function that is 0.3 of the first condition, s = 2**-16 of the
    # second and 3 s of the third, where t0 + 1.1 t1 <= 0, -d t0 + t2 <= 0 and
    # -t2 <= 1, with d = 2**-4 or 2**-40. Three independent conditions of three
    # unknowns give the function in one way: the value is the room of the third times
    # its share, 3 s. The second condition takes s d from the gain of t0, which is
    # 0.3. With d = 2**-40 that is 2**-56, a quarter of the rounding of 0.3: as floats
    # the function is also 0.3 of the first condition and 2 s of the third, which has
    # a value of 2 s. The second condition has no room of its own, and what it holds
    # moves the share of the third, which has: the value is not resolved.
    small = 2.0**-16
    rates = np.array([[1.0, 1.1, 0.0], [-(2.0**-power), 0.0, 1.0], [0.0, 0.0, -1.0]])

    furthest = _furthest(
        np.array([0.3, small, 3.0 * small]) @ rates, rates, np.array([0.0, 0.0, 1.0])
    )

    if is_resolved:
        assert_allclose(furthest, 3.0 * small, rtol=1e-9)
    else:
        assert math.isnan(furthest)


@pytest.mark.parametrize("power", [30, 35])
def test_a_part_of_a_function_that_two_nearly_opposite_conditions_hold_is_not_resolved(
    power: int,
) -> None:
    # Maximize the function that is 0.3 of the first condition and s = 2**-26 of each
    # of the two others, where t0 + 1.3 t2 <= 1, t1 + t2 <= 1e6 and
    # -t1 - (1 - d) t2 <= 1e6, with d = 2**-30 or 2**-35. The value is
    # 0.3 + 2e6 s = 0.3298. The two others are opposite but for d: together they
    # raise the gain of t2 by s d, 2**-56 or less beside 0.39, below its rounding, and
    # no other gain. As floats the function is also 0.3 of the first condition, with
    # a value of 0.3. Neither of the two can hold a part of the function alone, for
    # the gain of t1 is zero. Together they can: the value is not resolved.
    rates = np.array([[1.0, 0.0, 1.3], [0.0, 1.0, 1.0], [0.0, -1.0, -(1.0 - 2.0**-power)]])

    furthest = _furthest(
        np.array([0.3, 2.0**-26, 2.0**-26]) @ rates, rates, np.array([1.0, 1.0e6, 1.0e6])
    )

    assert math.isnan(furthest)


def test_a_part_of_a_function_of_the_battery_that_a_condition_with_no_room_holds() -> None:
    # A program of the battery of ``validation/optimizer_range_ends.py``, seed 1084 at
    # a span of 1e8, rounded to one digit. Maximize the function that is 0.002 of the
    # second condition, 1e-6 of the third and 600 of the fourth. Only the second has
    # room, 3e5: the value is 600. The third takes 9e-12 from the gain of t0, which is
    # 2.4e6: below its rounding. Without it the gain of t2, 1.19e-4, is 0.06 times the
    # share of the second condition, which is then 0.0019833, with a value of 595.
    rates = np.array(
        [[8.0, 0.0, 5.0e-7], [0.0, 0.0, 0.06], [-9.0e-6, 0.0, -1.0], [4000.0, 0.0002, 0.0]]
    )

    furthest = _furthest(
        np.array([0.0, 0.002, 1.0e-6, 600.0]) @ rates, rates, np.array([0.0, 3.0e5, 0.0, 0.0])
    )

    assert math.isnan(furthest)


def test_a_part_of_a_function_of_the_battery_that_two_conditions_can_hold() -> None:
    # A program of the same battery, seed 1032 at a span of 1e8, rounded to one digit.
    # Maximize the function that is 0.004 of the first condition, 4e5 of the second
    # and 40 of the third, where -9e6 t0 + 0.02 t1 - 3e5 t2 <= 0.001,
    # -3e-7 t0 - 4e7 t2 <= 0 and -0.3 t2 <= 7e4. The three give the function in one
    # way: the value is 0.004 * 0.001 + 40 * 7e4 = 2,800,000.000004. The 12 that the
    # third condition takes from the gain of t2 can as well be 3e-7 more of the
    # second, which would move the gain of t0, -36,000.12, by 9e-14, far below its
    # rounding: as floats the function is also 0.004 of the first condition and
    # 400,000.0000003 of the second, with a value of 0.004 * 0.001 = 4e-6. The rates of
    # the three are too far apart for either scaling of `_first_scaling`.
    rates = np.array([[-9.0e6, 0.02, -3.0e5], [-3.0e-7, 0.0, -4.0e7], [0.0, 0.0, -0.3]])

    furthest = _furthest(
        np.array([0.004, 4.0e5, 40.0]) @ rates, rates, np.array([0.001, 0.0, 7.0e4])
    )

    assert math.isnan(furthest)


def test_a_set_with_no_room_whose_rates_no_scaling_takes_is_solved_in_rational_arithmetic() -> None:
    # A program of the same battery, seed 1006 at a span of 1e8, rounded to one digit.
    # Maximize the function that is 3e4 of the first condition, 1e-5 of the third and
    # 7e-8 of the fourth, where -3e-7 t0 - 4e6 t2 <= 0, 1e-8 t0 + 8e4 t2 <= 0,
    # 4e7 t0 - 6e-4 t1 - 20 t2 <= 0 and -4000 t0 + 0.002 t1 - 0.001 t2 <= 2e-6. The
    # fourth is the only one with room, and those three bound the function by
    # 7e-8 * 2e-6 = 1.4e-13. The first three give the function too. The gain of t1,
    # -5.86e-9, is -6e-4 times the share of the third: 9.767e-6. The gains of t0 and of
    # t2 less what that share takes, 9.32405 and -1.2e11, are those of the first two
    # with shares of 4.669e7 and 2.333e9. None is negative and none of the three has
    # room: the value is zero. Their rates are up to 15 orders apart, in a pattern
    # that neither scaling of `_first_scaling` takes.
    rates = np.array(
        [
            [-3.0e-7, 0.0, -4.0e6],
            [1.0e-8, 0.0, 8.0e4],
            [4.0e7, -6.0e-4, -20.0],
            [-4000.0, 0.002, -0.001],
        ]
    )

    furthest = _furthest(
        np.array([3.0e4, 0.0, 1.0e-5, 7.0e-8]) @ rates, rates, np.array([0.0, 0.0, 0.0, 2.0e-6])
    )

    assert furthest == 0.0


def test_the_shares_of_a_set_solved_in_rational_arithmetic_are_in_the_unit_of_its_rates() -> None:
    # The program of the test above with rooms of 1e-9, 1e-10, 1 and 1e12. The fourth
    # condition now bounds the function by 7e-8 * 1e12 = 7e4 at the least. The first
    # three give it with shares that follow from the three gains, 399.99072, -5.86e-9
    # and about -1.2e11. The gain of t1 is -6e-4 times the third share: 9.76666667e-6.
    # The other two gains less what that share takes are -3e-7 a + 1e-8 b = 9.32405333
    # and -4e6 a + 8e4 b = -1.2e11, so that b = 9.32405333e8 + 30 a and
    # -1.6e6 a = -7.47124267e13: a = 4.66952667e7 and b = 2.33326333e9. The value is
    # 4.66952667e7 * 1e-9 + 2.33326333e9 * 1e-10 + 9.76666667e-6 = 0.280031366.
    rates = np.array(
        [
            [-3.0e-7, 0.0, -4.0e6],
            [1.0e-8, 0.0, 8.0e4],
            [4.0e7, -6.0e-4, -20.0],
            [-4000.0, 0.002, -0.001],
        ]
    )

    furthest = _furthest(
        np.array([3.0e4, 0.0, 1.0e-5, 7.0e-8]) @ rates,
        rates,
        np.array([1.0e-9, 1.0e-10, 1.0, 1.0e12]),
    )

    assert_allclose(furthest, 0.280031366, rtol=1e-8)


@pytest.mark.parametrize(("share", "is_resolved"), [(-0.75e-8, False), (-1.5e-8, True)])
def test_a_set_with_a_share_below_zero_within_its_doubt_may_bound_the_function(
    monkeypatch: pytest.MonkeyPatch, share: float, is_resolved: bool
) -> None:
    # The decision of the search on shares that are given to it, for one unknown and
    # two conditions with a room of 1 each. The first gives the function to rounding
    # with a share of 2 that is known: its bound of 2 is certain. The second gives it
    # within the tolerance with a share that is below zero and has a doubt of 1e-8. At
    # -0.75e-8 the share may be zero or more: the set may bound the function, by as
    # little as zero, and the value is not resolved. At -1.5e-8 it is below zero
    # whatever the rounding, and the value is 2.
    solved = _SolvedSets(
        shares=np.array([[2.0], [share]]),
        doubts=np.array([[0.0], [1.0e-8]]),
        condition_scales=np.ones((2, 1)),
        adds_up=np.array([True, False]),
        may_add_up=np.array([True, True]),
    )
    monkeypatch.setattr(active_set, "_solved_sets", lambda *_: solved)

    furthest = active_set._furthest(np.array([1.0]), np.array([[1.0], [1.0]]), np.array([1.0, 1.0]))

    if is_resolved:
        assert_allclose(furthest, 2.0, rtol=1e-15)
    else:
        assert math.isnan(furthest)


@pytest.mark.parametrize(("doubt", "is_resolved"), [(0.75e-6, True), (1.5e-6, False)])
def test_the_bound_of_a_set_that_may_bound_the_function_is_lower_by_its_doubt(
    monkeypatch: pytest.MonkeyPatch, doubt: float, is_resolved: bool
) -> None:
    # The decision of the search on shares that are given to it, as in the test above.
    # The first condition bounds the function by 1 for certain. The second may bound
    # it with a share of 1 that has a doubt: by 1 less that doubt. The value is 1
    # where that is within a part in a million of it, and not resolved where it is
    # 1.5 parts lower.
    solved = _SolvedSets(
        shares=np.array([[1.0], [1.0]]),
        doubts=np.array([[0.0], [doubt]]),
        condition_scales=np.ones((2, 1)),
        adds_up=np.array([True, False]),
        may_add_up=np.array([True, True]),
    )
    monkeypatch.setattr(active_set, "_solved_sets", lambda *_: solved)

    furthest = active_set._furthest(np.array([1.0]), np.array([[1.0], [1.0]]), np.array([1.0, 1.0]))

    if is_resolved:
        assert_allclose(furthest, 1.0, rtol=1e-15)
    else:
        assert math.isnan(furthest)


@pytest.mark.parametrize(("doubt", "is_resolved"), [(0.4e-6, True), (0.75e-6, False)])
def test_what_could_lower_a_value_and_what_could_raise_it_count_together(
    monkeypatch: pytest.MonkeyPatch, doubt: float, is_resolved: bool
) -> None:
    # The decision of the search on shares that are given to it, for two unknowns and
    # the conditions t0 + t1 <= 1 and t0 + t1 / 2 <= 1, with a function that is the
    # first to one rounding. The first alone bounds the function by 1 for certain. The
    # second alone may bound it, by 1 less a doubt. The two together, which hold the
    # first, have shares of 1 and 0 with that doubt on the second: an upper end of 1
    # plus the doubt. With a doubt of 0.4e-6 the value could be 0.4e-6 lower or
    # 0.4e-6 higher, 0.8 parts in a million in all, and is given. With 0.75e-6 either
    # is within a part in a million of the value and the two together are not.
    solved = {
        1: _SolvedSets(
            shares=np.array([[1.0], [1.0]]),
            doubts=np.array([[0.0], [doubt]]),
            condition_scales=np.ones((2, 1)),
            adds_up=np.array([True, False]),
            may_add_up=np.array([True, True]),
        ),
        2: _SolvedSets(
            shares=np.array([[1.0, 0.0]]),
            doubts=np.array([[0.0, doubt]]),
            condition_scales=np.ones((1, 2)),
            adds_up=np.array([False]),
            may_add_up=np.array([False]),
        ),
    }
    monkeypatch.setattr(active_set, "_solved_sets", lambda _, chosen, *__: solved[chosen.shape[1]])

    furthest = active_set._furthest(
        np.array([1.0, 1.0 + 2.0**-52]), np.array([[1.0, 1.0], [1.0, 0.5]]), np.array([1.0, 1.0])
    )

    if is_resolved:
        assert_allclose(furthest, 1.0, rtol=1e-15)
    else:
        assert math.isnan(furthest)


@pytest.mark.parametrize(
    ("last_gain", "adds_up", "may_add_up"),
    [(2.0, True, True), (2.0 + 1.0e-12, False, True), (2.0 + 1.0e-6, False, False)],
)
def test_the_shares_and_doubts_of_a_set_solved_in_rational_arithmetic(
    last_gain: float, adds_up: bool, may_add_up: bool
) -> None:
    # Two conditions and four unknowns, whose sums are s0 + s1 = 3,
    # s0 + (1 + 2**-20) s1 = 3 + 2**-20, s1 = 1 and s0 = the last gain. The rates of
    # the first two unknowns are 2**-20 from dependent, and those of the first and the
    # third are not: the shares are taken from these two, which gives 2 and 1. The
    # inverse of their rates is ((1, -1), (0, 1)). The terms of the first sum and its
    # gain come to 2 + 1 + 3 = 6 and those of the third to 1 + 1 = 2, so that the
    # doubts are 64 roundings of 6 + 2 = 8 and of 2. The second sum is its gain to the
    # letter: 2 + (1 + 2**-20) = 3 + 2**-20. The last sum is the first share, 2, and
    # its term and its gain come to 4: a gain of 2 is given to the letter, one that
    # is 1e-12 off is given within the 1e-10 and not within 64 roundings, and one that
    # is 1e-6 off is not given.
    tilt = 2.0**-20
    rates = np.array([[1.0, 1.0], [1.0, 1.0 + tilt], [0.0, 1.0], [1.0, 0.0]])
    gains = np.array([3.0, 3.0 + tilt, 1.0, last_gain])

    taken = _steadiest_part(rates)
    assert taken is not None
    solved = _exact_shares(
        rates, gains, 64.0 * 2.0**-52 * np.abs(rates), 64.0 * 2.0**-52 * np.abs(gains), taken
    )

    assert_allclose(solved[0], [2.0, 1.0], rtol=1e-15)
    assert_allclose(solved[1], [8.0 * 64.0 * 2.0**-52, 2.0 * 64.0 * 2.0**-52], rtol=1e-12)
    assert solved[2:] == (adds_up, may_add_up)


@pytest.mark.parametrize(
    ("roundings", "is_solved"), [(128.0, False), (200.0, False), (1024.0, True)]
)
def test_a_set_is_solved_in_rational_arithmetic_where_its_rates_are_beyond_rounding_of_dependent(
    roundings: float, is_solved: bool
) -> None:
    # Two conditions and two unknowns with rates of 1 but for one, 1 + d. The inverse
    # of the rates is ((1 + d, -1), (-1, 1)) / d, and its magnitudes times those of
    # the rates are ((2 + d, 2 + 2 d), (2, 2 + d)) / d, with a spectral radius of
    # 4 / d to first order, which is below the inverse of 64 roundings where d is
    # above 256 roundings: not with d of 128 or of 200. With gains of 1 the shares
    # are 1 and
    # 0. The terms of each sum and its gain come to 2, and 64 roundings of that times
    # the two magnitudes of a row of the inverse, 2 / d, are 256 roundings over d:
    # the doubts are 0.25 with d of 1,024 roundings.
    tilt = roundings * 2.0**-52
    rates = np.array([[1.0, 1.0], [1.0, 1.0 + tilt]])
    gains = np.array([1.0, 1.0])

    taken = _steadiest_part(rates)

    if is_solved:
        assert taken is not None
        solved = _exact_shares(
            rates, gains, 64.0 * 2.0**-52 * np.abs(rates), 64.0 * 2.0**-52 * np.abs(gains), taken
        )
        assert_allclose(solved[0], [1.0, 0.0], rtol=1e-15, atol=1e-300)
        assert_allclose(solved[1], [0.25, 0.25], rtol=1e-12)
        assert solved[2:] == (True, True)
    else:
        assert taken is None


def test_a_rational_beyond_the_largest_float_is_given_as_the_largest_float() -> None:
    # The largest float is (2 - 2**-52) * 2**1023, and a third is not a float.
    exact = np.array([Fraction(10) ** 400, -(Fraction(10) ** 400), Fraction(1, 3)], dtype=object)

    floats = _floats(exact)

    largest = (2.0 - 2.0**-52) * 2.0**1023
    assert_allclose(floats, [largest, -largest, 1.0 / 3.0], rtol=1e-15)


@pytest.mark.parametrize("is_in_other_units", [False, True])
def test_the_furthest_value_is_the_same_in_other_units(is_in_other_units: bool) -> None:
    # Maximize 2 t2 where t0 + 3 t2 <= 3, -2 t0 - 2 t1 + t2 <= 3, -2 t0 + 2 t1 <= 0 and
    # -2 t1 <= 2. The function is the first three conditions times 8/13, 2/13 and
    # 2/13, so that it is at most 3 * 8/13 + 3 * 2/13 + 0 = 30/13, which it reaches at
    # t = (-6/13, -6/13, 15/13). Measuring each condition and each unknown in a unit
    # of its own, a power of two so that no rate is rounded, changes nothing.
    rates = np.array([[1.0, 0.0, 3.0], [-2.0, -2.0, 1.0], [-2.0, 2.0, 0.0], [0.0, -2.0, 0.0]])
    of_conditions = 2.0 ** np.array([24.0, -21.0, -14.0, -3.0]) if is_in_other_units else np.ones(4)
    of_unknowns = 2.0 ** np.array([-23.0, 21.0, -12.0]) if is_in_other_units else np.ones(3)

    furthest = _furthest(
        np.array([0.0, 0.0, 2.0]) * of_unknowns,
        rates * of_conditions[:, None] * of_unknowns[None, :],
        np.array([3.0, 3.0, 0.0, 2.0]) * of_conditions,
    )

    assert_allclose(furthest, 30.0 / 13.0, rtol=1e-12)


def test_the_furthest_value_is_the_same_in_units_far_apart() -> None:
    # Maximize 2 t0 + 2 t1 + t2 where -2 t0 - 3 t2 <= 2, -t0 + 2 t2 <= 3, t1 + 3 t2 <= 2,
    # 3 t0 + 3 t1 + t2 <= 2 and t0 + t2 <= 1. The function is the last three conditions
    # times 1/11, 7/11 and 1/11, so that it is at most (2 + 14 + 1) / 11 = 17/11, which
    # it reaches at t = (4/11, 1/11, 7/11), where the first two conditions hold as
    # -29/11 <= 2 and 10/11 <= 3. The conditions and the unknowns are in units of their
    # own, powers of two up to 2**49 apart, which round no rate.
    rates = np.array(
        [
            [-2.0, 0.0, -3.0],
            [-1.0, 0.0, 2.0],
            [0.0, 1.0, 3.0],
            [3.0, 3.0, 1.0],
            [1.0, 0.0, 1.0],
        ]
    )
    of_conditions = 2.0 ** np.array([21.0, -25.0, -26.0, 23.0, 18.0])
    of_unknowns = 2.0 ** np.array([-25.0, 23.0, -12.0])

    furthest = _furthest(
        np.array([2.0, 2.0, 1.0]) * of_unknowns,
        rates * of_conditions[:, None] * of_unknowns[None, :],
        np.array([2.0, 3.0, 2.0, 2.0, 1.0]) * of_conditions,
    )

    assert_allclose(furthest, 17.0 / 11.0, rtol=1e-12)


def test_the_furthest_value_in_units_that_the_scaling_by_the_largest_rates_does_not_take(
    sets_solved_exactly: list[tuple[int, ...]],
) -> None:
    # Maximize t2 - 3 t1 where -t1 - 2 t2 <= 3, 3 t0 - 3 t1 + t2 <= 5 and
    # -2 t0 + 3 t1 + 3 t2 <= 0. The function is the three conditions times 36/5, 14/5
    # and 21/5: for t0 that is 3 * 14/5 - 2 * 21/5 = 0, for t1
    # -36/5 - 3 * 14/5 + 3 * 21/5 = -3, and for t2 -2 * 36/5 + 14/5 + 3 * 21/5 = 1. So
    # it is at most 3 * 36/5 + 5 * 14/5 + 0 = 178/5, at the corner of the three. The
    # conditions are in units up to 2**86 apart and the unknowns in units up to 2**65
    # apart, which round no rate. Scaled until the largest rate of each unknown and of
    # each condition is 1, the three have singular values that are rounding apart.
    # Scaled by their logarithms they do not, and no set is put to rational
    # arithmetic.
    rates = np.array([[0.0, -1.0, -2.0], [3.0, -3.0, 1.0], [-2.0, 3.0, 3.0]])
    of_conditions = 2.0 ** np.array([44.0, -33.0, -42.0])
    of_unknowns = 2.0 ** np.array([22.0, -28.0, -43.0])

    furthest = active_set._furthest(
        np.array([0.0, -3.0, 1.0]) * of_unknowns,
        rates * of_conditions[:, None] * of_unknowns[None, :],
        np.array([3.0, 5.0, 0.0]) * of_conditions,
    )

    assert_allclose(furthest, 178.0 / 5.0, rtol=1e-12)
    assert sets_solved_exactly == []


def test_the_furthest_value_with_rates_that_the_scaling_of_the_logarithms_does_not_take(
    sets_solved_exactly: list[tuple[int, ...]],
) -> None:
    # A program of the battery of ``validation/optimizer_range_ends.py`` (seed 23, at a
    # span of 1e8), with its numbers rounded to one digit. The function is 0.05 of the
    # first condition, 4e-4 of the third and 5e5 of the fourth, which bounds it by
    # 0.05 * 3e5 + 4e-4 * 1e-8 + 5e5 * 8e4, about 4e10. It is also 0.05 of the first,
    # 1.4e9 of the second, which has no room, and 1e7 of the third: for t0 both give
    # -3.5e-7, for t1 the first and the third give 1.5e6 - 0.3 as the first, the
    # third and the fourth do, and for t2 the share of the second makes up the rest.
    # That bounds the function by 0.05 * 3e5 + 1e7 * 1e-8 = 15000.1, which is the
    # value. Scaled by the logarithms of their rates alone, the first three conditions
    # are left with singular values that are rounding apart. Scaled until the largest
    # rate of each unknown and of each condition is 1, they are not, and the one set
    # put to rational arithmetic is that of the last three conditions, which do not
    # feel t0.
    rates = np.array(
        [
            [-7.0e-6, 3.0e7, -4.0],
            [0.0, 0.0, 0.02],
            [0.0, -3.0e-8, -2.0],
            [0.0, -6.0e-7, 16.0],
        ]
    )

    furthest = active_set._furthest(
        np.array([0.05, 0.0, 4.0e-4, 5.0e5]) @ rates, rates, np.array([3.0e5, 0.0, 1.0e-8, 8.0e4])
    )

    assert_allclose(furthest, 15000.1, rtol=1e-9)
    assert sets_solved_exactly == [(3, 3)]


def _exact_furthest(
    gains: list[Fraction], conditions: np.ndarray, room: np.ndarray
) -> Fraction | None:
    """Solve a program of `_furthest` in exact rational arithmetic, ``None`` for no bound.

    The value is the least sum of rooms times shares over the sets of independent
    conditions whose shares give the function and are not negative.
    """
    rows = [[Fraction(rate) for rate in row] for row in conditions.tolist()]
    rooms = [Fraction(value) for value in room.tolist()]
    felt = [place for place, row in enumerate(rows) if any(row)]
    least: Fraction | None = None
    for size in range(1, min(len(felt), len(gains)) + 1):
        for members in combinations(felt, size):
            sums = [
                [rows[member][unknown] for member in members] + [gain]
                for unknown, gain in enumerate(gains)
            ]
            is_independent = True
            for place in range(size):
                pivot = next(
                    (row for row in range(place, len(sums)) if sums[row][place] != 0), None
                )
                if pivot is None:
                    is_independent = False
                    break
                sums[place], sums[pivot] = sums[pivot], sums[place]
                sums[place] = [entry / sums[place][place] for entry in sums[place]]
                for row, entries in enumerate(sums):
                    if row != place and entries[place] != 0:
                        sums[row] = [
                            entry - entries[place] * above
                            for entry, above in zip(entries, sums[place], strict=True)
                        ]
            if not is_independent or any(row[-1] != 0 for row in sums[size:]):
                continue
            shares = [sums[place][-1] for place in range(size)]
            if any(share < 0 for share in shares):
                continue
            bound = sum(
                (rooms[member] * share for member, share in zip(members, shares, strict=True)),
                Fraction(0),
            )
            least = bound if least is None or bound < least else least
    return least


@pytest.mark.parametrize(
    ("span", "is_always_resolved"), [(0.0, True), (2.0, False), (5.0, False), (8.0, False)]
)
def test_the_furthest_value_of_a_function_made_of_the_conditions_is_right_or_not_resolved(
    span: float, is_always_resolved: bool
) -> None:
    # Random programs of 1 to 3 unknowns and 1 to 6 conditions, with rates, rooms and
    # shares of magnitudes between 10**-span and 10**span. The function is a sum of up
    # to as many conditions as unknowns, each times a share that is not negative, in
    # floating point, as the functions of the ranges of the multipliers are. The exact
    # value is that of the sum without its rounding, in rational arithmetic. On
    # these draws a value of the search is the exact one within a part in a million,
    # or it is not a number. They are 150 at each of four spans, which shows that the
    # search and the judgement work together and no more:
    # ``validation/optimizer_range_ends.py`` makes the same draws by the thousand, and
    # section 13.6 of ``docs/validation.md`` has what millions of them found. With no
    # span every rate, room and share is 0, 1 or -1, the sums carry no rounding, and
    # every value is resolved. Wherever they carry some, a value of zero beside a
    # condition that has room is not, at a resolution of zero. A draw whose function
    # comes out as zero is passed over.
    generator = np.random.default_rng(20261206)
    program_count = 0
    resolved_count = 0
    for _ in range(150):
        unknown_count = int(generator.integers(1, 4))
        condition_count = int(generator.integers(1, 7))
        shape = (condition_count, unknown_count)
        conditions = (
            10.0 ** generator.uniform(-span, span, shape)
            * generator.choice([-1.0, 1.0], shape)
            * (generator.random(shape) < 0.75)
        )
        room = np.where(
            generator.random(condition_count) < 0.35,
            0.0,
            10.0 ** generator.uniform(-span, span, condition_count),
        )
        member_count = min(condition_count, int(generator.integers(1, unknown_count + 1)))
        shares = np.zeros(condition_count)
        members = generator.choice(condition_count, size=member_count, replace=False)
        shares[members] = 10.0 ** generator.uniform(-span, span, member_count)
        meant = [
            sum(
                (
                    Fraction(share) * Fraction(rate)
                    for share, rate in zip(shares.tolist(), column, strict=True)
                ),
                Fraction(0),
            )
            for column in conditions.T.tolist()
        ]
        if not any(meant):
            continue
        program_count += 1
        exact = _exact_furthest(meant, conditions, room)

        furthest = _furthest(shares @ conditions, conditions, room)

        if math.isnan(furthest):
            continue
        resolved_count += 1
        if exact is None or exact == 0:
            assert furthest == (math.inf if exact is None else 0.0)
        else:
            assert_allclose(furthest, float(exact), rtol=1e-6)
    assert program_count >= 130
    if is_always_resolved:
        assert resolved_count == program_count
    else:
        assert resolved_count >= 3 * program_count // 4


def test_the_furthest_value_beside_two_conditions_that_are_opposite_to_rounding() -> None:
    # Maximize t0 - t1 where t0 + t1 <= 0 and -t0 - t1 <= 0: the two conditions hold
    # t0 + t1 at zero and leave t0 - t1 free. The second rate of the second condition
    # is one rounding beyond -1. Taken to the letter the two conditions would then meet
    # at a corner and bound the function by zero. As far as rates can be told apart
    # they are opposite, and nothing bounds it.
    furthest = _furthest(
        np.array([1.0, -1.0]),
        np.array([[1.0, 1.0], [-1.0, -(1.0 + 2.0**-52)]]),
        np.array([0.0, 0.0]),
    )

    assert furthest == np.inf


@pytest.fixture
def sets_solved_exactly(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    """Record the shape of the rates of each set that the search puts to rational arithmetic."""
    steadiest_part = active_set._steadiest_part
    asked: list[tuple[int, ...]] = []

    def recording(rates: Any) -> Any:
        asked.append(rates.shape)
        return steadiest_part(rates)

    monkeypatch.setattr(active_set, "_steadiest_part", recording)
    return asked


def test_a_set_that_holds_one_whose_rates_depend_to_rounding_is_not_solved_again(
    sets_solved_exactly: list[tuple[int, ...]],
) -> None:
    # Maximize t2 where t0 + t1 <= 0, -t0 - (1 + 2**-52) t1 <= 0, t2 <= 1 and
    # t0 + t2 <= 5. The function is the third condition, and the value is its room,
    # 1: the first two are opposite to one rounding and leave t0 free, so that the
    # fourth bounds nothing. Floating point solves neither the set of the first two
    # nor the two sets of three that hold it. Rational arithmetic is asked about the
    # set of the two alone: a set that holds it depends as it does.
    furthest = active_set._furthest(
        np.array([0.0, 0.0, 1.0]),
        np.array(
            [
                [1.0, 1.0, 0.0],
                [-1.0, -(1.0 + 2.0**-52), 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
            ]
        ),
        np.array([0.0, 0.0, 1.0, 5.0]),
    )

    assert furthest == 1.0
    assert sets_solved_exactly == [(3, 2)]


def test_the_furthest_value_is_the_same_in_other_units_of_the_unknowns_alone() -> None:
    # Maximize -2 t1 where 2 t0 - t1 <= 1 and -t0 - t1 <= 3. The function is the first
    # condition times 2/3 plus the second times 4/3, so that it is at most
    # 1 * 2/3 + 3 * 4/3 = 14/3. The unknowns are in units 2**25 and 2**-23 of those of
    # that statement, which changes no rate by rounding and not the value.
    units = 2.0 ** np.array([25.0, -23.0])

    furthest = _furthest(
        np.array([0.0, -2.0]) * units,
        np.array([[2.0, -1.0], [-1.0, -1.0]]) * units[None, :],
        np.array([1.0, 3.0]),
    )

    assert_allclose(furthest, 14.0 / 3.0, rtol=1e-12)


def test_the_furthest_value_beside_three_conditions_that_feel_two_unknowns_as_one() -> None:
    # Maximize 2 t0 - 2 t2 where 2 (t1 - t2) <= 1, t0 + t1 - t2 <= 2 and t2 - t1 <= 0.
    # The conditions feel t1 and t2 through their difference alone: lowering both by
    # the same amount keeps every condition and raises the function without end. The
    # rates of the three conditions depend on one another, and in the units of the
    # unknowns taken here, 2**20, 2**4 and 2**-6, their smallest singular value is
    # rounding and not zero: the three together have no shares.
    units = 2.0 ** np.array([20.0, 4.0, -6.0])

    furthest = _furthest(
        np.array([2.0, 0.0, -2.0]) * units,
        np.array([[0.0, 2.0, -2.0], [1.0, 1.0, -1.0], [0.0, -1.0, 1.0]]) * units[None, :],
        np.array([1.0, 2.0, 0.0]),
    )

    assert furthest == np.inf


def test_the_furthest_value_beside_three_conditions_that_nearly_depend_is_not_resolved() -> None:
    # The program of the test above in the units of its statement, with the rate of t2
    # in the third condition 2**-35 short of 1: maximize 2 t0 - 2 t2 where
    # 2 (t1 - t2) <= 1, t0 + t1 - t2 <= 2 and (1 - 2**-35) t2 - t1 <= 0. To the letter
    # the three bound the function, with shares of about 2**35 on the first and the
    # third, which rounding leaves known too poorly for the value.
    furthest = _furthest(
        np.array([2.0, 0.0, -2.0]),
        np.array([[0.0, 2.0, -2.0], [1.0, 1.0, -1.0], [0.0, -1.0, 1.0 - 2.0**-35]]),
        np.array([1.0, 2.0, 0.0]),
    )

    assert math.isnan(furthest)


@pytest.mark.parametrize(
    ("roundings", "is_resolved"),
    [
        (128.0, True),
        (200.0, True),
        (265.0, False),
        (400.0, False),
        (1024.0, False),
        (2.0**30, True),
    ],
)
def test_three_conditions_that_add_up_to_zero_but_for_one_rate(
    roundings: float, is_resolved: bool
) -> None:
    # Maximize t0 + 2 (1 + d) t1 + 4 t2 where that is at most 1, -t0 <= 1 and
    # -2 t1 - 4 t2 <= 1, with d a number of roundings of 2**-52. The function is the
    # first condition, and (1, 0, 0) meets the three and gives it its room: the value
    # is 1. The three conditions add up to zero but for d. To the letter the three
    # give the function with shares of 1, 0 and 0. With e1 and e2 added to the gains
    # of t1 and t2 the first share is 1 + (e1 - e2 / 2) / (2 d), and 64 roundings of
    # the 4 and the 8 that the terms and the gains of the two come to move it by
    # 64 * (4 + 8 / 2) / 2 = 256 roundings over d. With d of 128 and of 200
    # roundings the three depend on one another to rounding and are left out: the
    # scalings leave their singular values less than 64 roundings apart, and the
    # spectral radius of `_steadiest_part`, 256 / d of the inverse of 64 roundings,
    # is not below that inverse. With 265 the scalings still leave the singular values
    # 0.96 of 64
    # roundings apart, and the radius is below the inverse: the three are solved in
    # rational arithmetic, and their bound could be 256 / 265 below 1. With 400 and
    # 1,024 the scalings solve them, and their bound could be 0.64 and 0.25 below 1:
    # not resolved. With 2**30 it could be 2.4e-7 below, less than a part in a
    # million.
    tilt = roundings * 2.0**-52
    rates = np.array([[1.0, 2.0 * (1.0 + tilt), 4.0], [-1.0, 0.0, 0.0], [0.0, -2.0, -4.0]])

    furthest = _furthest(rates[0], rates, np.array([1.0, 1.0, 1.0]))

    if is_resolved:
        assert_allclose(furthest, 1.0, rtol=1e-12)
    else:
        assert math.isnan(furthest)


def test_the_furthest_value_with_a_share_28_orders_smaller_than_another() -> None:
    # Maximize 2e-9 t0 - 2e12 t1 where -0.005 t1 <= 1 and 5e4 t0 - 2000 t1 <= 0. The
    # function is the second condition times 2e-9 / 5e4 = 4e-14 plus the first times
    # (2e12 - 2000 * 4e-14) / 0.005, which is 4e14 less 1.6e-8: neither share is
    # negative, and the value is the first share times its room of 1.
    furthest = _furthest(
        np.array([2.0e-9, -2.0e12]),
        np.array([[0.0, -0.005], [5.0e4, -2000.0]]),
        np.array([1.0, 0.0]),
    )

    assert_allclose(furthest, 4.0e14, rtol=1e-12)


def test_the_furthest_value_with_a_share_far_smaller_than_another() -> None:
    # Maximize -0.0015 t0 - 2400 t1 where -1200 t0 + 70 t1 <= 1 and -0.15 t1 <= 0. The
    # function is the first condition times 1.25e-6 plus the second times
    # (2400 + 70 * 1.25e-6) / 0.15, about 16,000: neither share is negative, so the
    # value is 1.25e-6 * 1 + 16,000 * 0. The first share is 8e-11 of the second.
    furthest = _furthest(
        np.array([-0.0015, -2400.0]),
        np.array([[-1200.0, 70.0], [0.0, -0.15]]),
        np.array([1.0, 0.0]),
    )

    assert_allclose(furthest, 1.25e-6, rtol=1e-12)


@pytest.mark.parametrize("rates", [[[-1.0], [0.0]], [[0.0]], np.zeros((0, 1))])
def test_the_furthest_value_is_infinite_where_no_condition_bounds_it(rates: Any) -> None:
    # Maximize t0 where -t0 <= 1 and 0 t0 <= 2, where 0 t0 <= 2 alone, and under no
    # condition at all: nothing holds t0 from above.
    conditions = np.asarray(rates, dtype=np.float64)

    furthest = _furthest(np.array([1.0]), conditions, np.arange(1.0, conditions.shape[0] + 1.0))

    assert furthest == np.inf


def test_the_furthest_value_of_three_unknowns_that_nothing_bounds() -> None:
    # Maximize t1 where t1 >= 0, t0 >= 0, t0 <= t1 + t2, t0 - t1 + t2 <= 1 and
    # t1 + t2 - t0 <= 1. With t0 = 0 and t2 = -t1 every condition holds whatever
    # t1 >= 0 is, the fourth as -2 t1 <= 1: nothing bounds t1.
    conditions = np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ]
    )

    furthest = _furthest(np.array([0.0, 1.0, 0.0]), conditions, np.array([0.0, 0.0, 0.0, 1.0, 1.0]))

    assert furthest == np.inf


def test_the_furthest_value_of_three_unknowns_at_a_corner_of_three_conditions() -> None:
    # Maximize t0 + 2 t1 + 3 t2 where t0 + t1 <= 2, t1 + t2 <= 3, t0 + t2 <= 4 and
    # t0 + t1 + t2 <= 10. The first three meet at (3/2, 1/2, 5/2), where the sum is
    # 9/2 and the value 3/2 + 1 + 15/2 = 10. The value is the first condition times 0,
    # the second times 2 and the third times 1: 0 * 2 + 2 * 3 + 1 * 4 = 10, with no
    # share negative, so nothing gives more.
    furthest = _furthest(
        np.array([1.0, 2.0, 3.0]),
        np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]),
        np.array([2.0, 3.0, 4.0, 10.0]),
    )

    assert_allclose(furthest, 10.0, rtol=1e-12)


@pytest.mark.parametrize("rates", [[[1.0, 0.0]], np.zeros((0, 2))])
def test_the_furthest_value_of_a_function_that_no_unknown_raises_is_zero(rates: Any) -> None:
    # The function is zero whatever the unknowns are, under a condition or under none.
    conditions = np.asarray(rates, dtype=np.float64)

    furthest = _furthest(np.zeros(2), conditions, np.ones(conditions.shape[0]))

    assert furthest == 0.0


def test_a_furthest_value_of_zero_is_not_negative_zero() -> None:
    # Maximize -t where -t <= 0: zero.
    furthest = _furthest(np.array([-1.0]), np.array([[-1.0]]), np.array([0.0]))

    assert furthest == 0.0
    assert math.copysign(1.0, furthest) == 1.0


@pytest.mark.parametrize(("limit", "is_found"), [(2, False), (3, True)])
def test_the_furthest_value_is_not_found_beyond_the_limit_on_the_sets_of_conditions(
    monkeypatch: pytest.MonkeyPatch, limit: int, is_found: bool
) -> None:
    # Maximize t where t <= 3, t <= 1 and t <= 2, beside two conditions 0 t <= 1 that
    # hold whatever t is. There are three sets of one condition to try: the value, 1,
    # is found with a limit of three sets and is not a number with a limit of two.
    monkeypatch.setattr(active_set, "_CONDITION_SET_LIMIT", limit)

    furthest = _furthest(
        np.array([1.0]),
        np.array([[1.0], [0.0], [1.0], [0.0], [1.0]]),
        np.array([3.0, 1.0, 1.0, 1.0, 2.0]),
    )

    assert (furthest == 1.0) is is_found
    assert math.isnan(furthest) is not is_found


@pytest.mark.parametrize(("limit", "is_found"), [(5, False), (6, True)])
def test_the_limit_on_the_sets_of_conditions_counts_the_sets_of_every_size(
    monkeypatch: pytest.MonkeyPatch, limit: int, is_found: bool
) -> None:
    # Maximize t0 + t1 where t0 <= 1, t1 <= 1 and t0 + t1 <= 3: the value is 2. There
    # are three sets of one condition and three of two, six in all.
    monkeypatch.setattr(active_set, "_CONDITION_SET_LIMIT", limit)

    furthest = _furthest(
        np.array([1.0, 1.0]),
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        np.array([1.0, 1.0, 3.0]),
    )

    assert (furthest == 2.0) is is_found
    assert math.isnan(furthest) is not is_found


def one_margin_given_twice() -> ScaledProblem:
    """The margin u0 + u1 - 1 twice, under a cost whose gradient at (1/2, 1/2) is (1, 1)."""
    centre = jnp.array([0.5, 0.5])
    return scaled_problem(
        2,
        lambda point: jnp.sum(point) + 0.5 * jnp.sum((point - centre) ** 2),
        [lambda point: jnp.sum(point) - 1.0, lambda point: jnp.sum(point) - 1.0],
        [False, False],
    )


@pytest.mark.parametrize("hair", [4.0e-16, -4.0e-16, -4.0e-7])
def test_an_end_of_an_inequality_that_is_zero_within_the_accuracy_of_the_search_is_zero(
    monkeypatch: pytest.MonkeyPatch, hair: float
) -> None:
    # The two multipliers add up to 1 with neither negative: each goes from 0 to 1.
    # Given (1, 0), the first can fall by 1. Where the search finds a hair more or a
    # hair less, by rounding or by less than the part in a million within which it
    # gives a value, the lower end is still zero.
    furthest = active_set._furthest
    monkeypatch.setattr(
        active_set, "_furthest", lambda *arguments: furthest(*arguments) * (1.0 + hair)
    )
    expansion = _expand(one_margin_given_twice(), np.array([0.5, 0.5]), 1.0)

    ranges = _multiplier_ranges(expansion, np.array([1.0, 0.0])).ends

    assert ranges[:, 0].tolist() == [0.0, 0.0]
    assert_allclose(ranges[:, 1], [1.0, 1.0], rtol=1e-6)


def test_an_end_of_an_inequality_above_zero_by_more_than_the_accuracy_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The same where the search finds the fall of the first multiplier 4 parts in a
    # million short of 1: the lower end is that much above zero, which is more than
    # the part in a million within which the search gives a value.
    furthest = active_set._furthest
    monkeypatch.setattr(
        active_set, "_furthest", lambda *arguments: furthest(*arguments) * (1.0 - 4.0e-6)
    )
    expansion = _expand(one_margin_given_twice(), np.array([0.5, 0.5]), 1.0)

    ranges = _multiplier_ranges(expansion, np.array([1.0, 0.0])).ends

    assert_allclose(ranges[0, 0], 4.0e-6, rtol=1e-6)


@pytest.mark.parametrize(("failing", "expected"), [(0, [math.nan, 1.0]), (1, [0.0, math.nan])])
def test_an_end_whose_program_fails_is_not_a_number(
    monkeypatch: pytest.MonkeyPatch, failing: int, expected: list[float]
) -> None:
    # The same two multipliers, each from 0 to 1. For each the fall is found first and
    # then the rise. Where one of the two is not a number, that end is not known, and
    # the other end is still given.
    furthest = active_set._furthest
    calls: list[int] = []

    def failing_furthest(*arguments: Any) -> float:
        calls.append(len(calls))
        return math.nan if calls[-1] % 2 == failing else furthest(*arguments)

    monkeypatch.setattr(active_set, "_furthest", failing_furthest)
    expansion = _expand(one_margin_given_twice(), np.array([0.5, 0.5]), 1.0)

    ranges = _multiplier_ranges(expansion, np.array([0.5, 0.5])).ends

    assert len(calls) == 4
    assert_allclose(ranges, [expected, expected], rtol=1e-12, atol=1e-12, equal_nan=True)


def test_a_coefficient_of_rounding_size_moves_no_multiplier() -> None:
    # The cost 1.2 u0 + 0.8 u1 + 0.8 u2 + |u - (0.6, 0.2, 0.2)|**2 / 2 with the equality
    # u0 + u1 + u2 = 1, the margin u0 - 0.6, and the equality again with u2 counted
    # 1 + 2**-51 times. At (0.6, 0.2, 0.2) all three vanish, and the gradient of the
    # cost, (1.2, 0.8, 0.8), is 0.8 (1, 1, 1) + 0.4 (1, 0, 0). The two equalities
    # share the 0.8 with no sign to keep, so that each may be any number, and the
    # multiplier of the margin is 0.4 whatever they do. The second equality is the
    # first to rounding and not to the letter, and the solve for its coefficients
    # gives it a part along (1, 0, 0) of the size of that rounding, less than the 64
    # roundings that the coefficient is known within: the condition that the
    # multiplier of the margin stays positive is no condition on the equalities.
    target = jnp.array([0.6, 0.2, 0.2])
    tilted = jnp.array([1.0, 1.0, 1.0 + 2.0**-51])
    problem = scaled_problem(
        3,
        lambda point: (
            1.2 * point[0] + 0.8 * point[1] + 0.8 * point[2] + 0.5 * jnp.sum((point - target) ** 2)
        ),
        [
            lambda point: jnp.sum(point - target),
            lambda point: point[0] - 0.6,
            lambda point: tilted @ (point - target),
        ],
        [True, False, True],
    )
    expansion = _expand(problem, np.array([0.6, 0.2, 0.2]), 1.0)
    rows = expansion.jacobian, np.zeros((3, 3)), np.ones(3)
    dependence = _dependence(rows, np.array([0, 1]), np.array([2]))
    assert dependence is not None

    ranges = _multiplier_ranges(expansion, np.array([0.8, 0.4, 0.0])).ends

    assert not dependence.is_to_the_letter[0]
    assert 0.0 < abs(dependence.coefficients[1, 0]) < dependence.doubts[1, 0]
    assert ranges[[0, 2]].tolist() == [[-np.inf, np.inf], [-np.inf, np.inf]]
    assert ranges[1].tolist() == [0.4, 0.4]


def test_a_pull_that_two_gradients_change_by_amounts_that_cancel_does_not_change() -> None:
    # The cost u0 / 2 + u1 / 2 + u2 + ((u0 - 1/4)**2 + (u1 - 1/4)**2) / 2 with the
    # equality u0 + u1 + u2 = 1/2 and three times that equality with u1 counted
    # 1 + 2**-51 times. At (1/4, 1/4, 0) both hold, u2 is on its lower limit, and the
    # gradient of the cost, (1/2, 1/2, 1), is balanced along u0 and u1 where the
    # multiplier of the first plus three times that of the second is 1/2. The pull on
    # the limit of u2 is then 1 - 1/2 whatever the two are: each may be any number.
    # The second gradient is three times the first to rounding and not to the letter,
    # so that its coefficient comes from a solve in floating point, and the pull
    # changes by that rounding of the two terms that cancel for a unit of the second
    # multiplier. Those terms are known within 64 roundings, and that is no condition
    # on the multiplier.
    centre = jnp.array([0.25, 0.25, 0.0])
    tilted = jnp.array([3.0, 3.0 * (1.0 + 2.0**-51), 3.0])
    problem = scaled_problem(
        3,
        lambda point: (
            0.5 * point[0]
            + 0.5 * point[1]
            + point[2]
            + 0.5 * ((point[0] - 0.25) ** 2 + (point[1] - 0.25) ** 2)
        ),
        [lambda point: jnp.sum(point - centre), lambda point: tilted @ (point - centre)],
        [True, True],
    )
    expansion = _expand(problem, np.array([0.25, 0.25, 0.0]), 1.0)
    multipliers = np.array([0.5, 0.0])
    working = _working_set(expansion)
    scales = np.linalg.norm(expansion.jacobian[:, :2], axis=1)
    rows = expansion.jacobian[:, :2], np.zeros((2, 2)), scales
    dependence = _dependence(rows, np.array([0]), np.array([1]))
    assert dependence is not None
    pull_changes = expansion.jacobian[:, 2] @ np.array([-3.0, 1.0])

    programs = _range_programs(expansion, working, multipliers, dependence, scales)
    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert not dependence.is_to_the_letter[0]
    assert pull_changes == 0.0
    assert programs.conditions.tolist() == [[0.0]]
    assert programs.condition_doubts[0, 0] > 0.0
    assert ranges.tolist() == [[-np.inf, np.inf], [-np.inf, np.inf]]


def test_the_ranges_beside_a_condition_far_looser_than_the_others() -> None:
    # The cost u0 + 3 u1 + u2 + |u - p|**2 / 2 at p = (1/2, 1/2, 1/2), where its
    # gradient is (1, 3, 1), with the margins u1 - 1/2, u0 - 1/2, u2 - 1/2 and
    # u0 + u1 + 1e-8 u2 - (1 + 0.5e-8), which all vanish there. With m the multiplier
    # of the last, those of the first three are 3 - m, 1 - m and 1 - 1e-8 m, and none
    # may be negative: m goes from 0 to 1, the first from 2 to 3, the second from 0 to
    # 1, and the third stays within 1e-8 of 1, which is one number within its
    # tolerance. The third allows m up to 1e8, far beyond what the second does.
    centre = jnp.array([0.5, 0.5, 0.5])
    weights = jnp.array([1.0, 3.0, 1.0])
    problem = scaled_problem(
        3,
        lambda point: weights @ point + 0.5 * jnp.sum((point - centre) ** 2),
        [
            lambda point: point[1] - 0.5,
            lambda point: point[0] - 0.5,
            lambda point: point[2] - 0.5,
            lambda point: point[0] + point[1] + 1.0e-8 * point[2] - (1.0 + 0.5e-8),
        ],
        [False, False, False, False],
    )
    expansion = _expand(problem, np.array([0.5, 0.5, 0.5]), 1.0)

    ranges = _multiplier_ranges(expansion, np.array([3.0, 1.0, 1.0, 0.0])).ends

    assert_allclose(ranges[[0, 1, 3]], [[2.0, 3.0], [0.0, 1.0], [0.0, 1.0]], rtol=0.0, atol=1e-12)
    assert ranges[2].tolist() == [1.0, 1.0]


def test_each_end_is_sought_within_the_tolerance_of_its_multiplier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The margin u0 + u1 - 1 given twice: the refinement follows one of the two
    # gradients and gives its multiplier a tolerance. The other multiplier takes from
    # the first what it gains, so that it is known within the same tolerance. The fall
    # and the rise of each are sought with that tolerance as the difference that does
    # not matter.
    furthest = active_set._furthest
    resolutions: list[float] = []

    def recording(
        direction: np.ndarray,
        conditions: np.ndarray,
        room: np.ndarray,
        resolution: float,
        *shared: Any,
    ) -> float:
        resolutions.append(resolution)
        return furthest(direction, conditions, room, resolution, *shared)

    monkeypatch.setattr(active_set, "_furthest", recording)
    expansion = _expand(one_margin_given_twice(), np.array([0.5, 0.5]), 1.0)
    tolerances = _multiplier_tolerances(expansion, _working_set(expansion).base)[1]

    _multiplier_ranges(expansion, np.array([1.0, 0.0]))

    assert float(np.max(tolerances)) > 0.0
    assert_allclose(resolutions, np.full(4, np.max(tolerances)), rtol=1e-12)


def corner_of_linear_margins(
    rows: Any,
    multipliers: Any,
    pull: Sequence[float] | None = None,
    curvature: Sequence[float] | None = None,
) -> Any:
    """Expand a point where linear margins vanish and given multipliers balance the cost.

    The margins are ``rows @ (u - p)``. The cost is ``slope @ u`` plus half the sum of
    ``curvature * (u - p)**2``, with a curvature of 1 where none is given, and its
    gradient at ``p``, the slope, is the rows, each times its multiplier, plus
    ``pull``. A variable with a positive pull is on its lower limit, one with a
    negative pull is on its upper limit, and the others are at 1/2.
    """
    rates = np.asarray(rows, dtype=np.float64)
    held = np.zeros(rates.shape[1]) if pull is None else np.asarray(pull, dtype=np.float64)
    point = np.where(held == 0.0, 0.5, np.where(held > 0.0, 0.0, 1.0))
    slope = jnp.asarray(np.asarray(multipliers, dtype=np.float64) @ rates + held)
    bend = jnp.ones(rates.shape[1]) if curvature is None else jnp.asarray(curvature)
    centre = jnp.asarray(point)

    def margin(row: jax.Array) -> ScalarFunction:
        return lambda place: row @ (place - centre)

    problem = scaled_problem(
        rates.shape[1],
        lambda place: slope @ place + 0.5 * jnp.sum(bend * (place - centre) ** 2),
        [margin(jnp.asarray(row)) for row in rates],
        [False] * rates.shape[0],
    )
    return _expand(problem, point, 1.0)


def test_the_ranges_of_gradients_that_differ_along_a_variable_they_hardly_depend_on() -> None:
    # Three margins with the gradients (9, 0), (-9, -3) and (-12, -2), the first variable
    # in a unit 2**40 times smaller than the second: (9 * 2**20, 0),
    # (-9 * 2**20, -3 * 2**-20) and (-12 * 2**20, -2 * 2**-20). Over their lengths they
    # are (1, 0), (-1, -3e-13) and (-1, -2e-13), alike but for parts that the
    # refinement takes for rounding: it follows one of them. With each variable in its
    # own unit two are independent, and multipliers m add up to nothing where
    # 9 m0 - 9 m1 - 12 m2 = 0 and -3 m1 - 2 m2 = 0, which is m = t (2, -2, 3). From
    # (1, 0, 2) the multipliers are then (1 + 2 t, -2 t, 2 + 3 t), none negative for t
    # from -1/2 to 0: the first goes from 0 to 1, the second from 0 to 1 and the third
    # from 1/2 to 2. A third variable is on its lower limit, which the cost pulls it
    # onto by 5. Along it the gradients are 1, 1 and 0, so that the pull changes by
    # 2 - 2 = 0 with t: it is no condition, and no part of the balance that the
    # multipliers given are tested for.
    scales = np.array([2.0**20, 2.0**-20, 1.0])
    rows = np.array([[9.0, 0.0, 1.0], [-9.0, -3.0, 1.0], [-12.0, -2.0, 0.0]]) * scales
    multipliers = np.array([1.0, 0.0, 2.0])
    expansion = corner_of_linear_margins(rows, multipliers, pull=[0.0, 0.0, 5.0])

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert int(np.sum(_working_set(expansion).base.is_followed)) == 1
    assert_allclose(ranges, [[0.0, 1.0], [0.0, 1.0], [0.5, 2.0]], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("is_to_the_letter", [True, False])
def test_a_small_coefficient_that_is_known_moves_a_multiplier(is_to_the_letter: bool) -> None:
    # Three margins with the gradients (0, s), (1, 0) and (1, s), with s of 2**-40: the
    # third is the sum of the other two. Over their lengths they are (0, 1), (1, 0) and
    # (1, s), so that the coefficient of the third along the first is s, which is
    # 1e-12 and no rounding: the first multiplier falls by as much as the third rises.
    # From (1, 2, 3) the multipliers are (1 + t, 2 + t, 3 - t), none negative for t
    # from -1 to 3: the first goes from 0 to 4, the second from 1 to 5 and the third
    # from 0 to 4. The cost has no curvature along the second variable, which leaves
    # the first multiplier, the gradient of the cost along that variable over s, a
    # tolerance of rounding.
    #
    # With a third variable along which the gradients are 0, 1 and 1, the last of them
    # one rounding high, the third gradient is the sum of the others to rounding and
    # not to the letter, and its coefficients are those of a solve in floating point.
    # The coefficient s is 4e8 times what that solve knows it within, and is kept.
    small = 2.0**-40
    multipliers = np.array([1.0, 2.0, 3.0])
    rows = np.array([[0.0, small], [1.0, 0.0], [1.0, small]])
    if not is_to_the_letter:
        rows = np.column_stack([rows, [0.0, 1.0, 1.0 + 2.0**-52]])
    expansion = corner_of_linear_margins(
        rows, multipliers, curvature=[1.0, 0.0, 0.0][: rows.shape[1]]
    )
    gradients = expansion.jacobian, np.zeros_like(rows), np.ones(3)
    dependence = _dependence(gradients, np.arange(2), np.array([2]))
    assert dependence is not None

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert dependence.is_to_the_letter.tolist() == [is_to_the_letter]
    assert_allclose(ranges, [[0.0, 4.0], [1.0, 5.0], [0.0, 4.0]], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize(("roundings", "is_resolved"), [(0.0, True), (12.0, True), (20.0, False)])
def test_ranges_beside_a_gradient_that_was_not_followed_need_multipliers_that_balance(
    roundings: float, is_resolved: bool
) -> None:
    # Two margins with the gradients (1, s) and (1, 3 s), with s of 2**-40, which the
    # refinement takes for one gradient. They are independent, so that the multipliers
    # 3 and 2 are the only ones that balance the gradient (5, 9 s) of the cost. Along
    # the second variable the terms of the balance are 9 s, 3 s and 6 s, 18 s in all.
    # A gradient of the cost that is off by 12 roundings of that is balanced within the
    # 16 roundings of the terms that count, and one that is off by 20 is not: the
    # multipliers given are then not the ones, and the ranges are those of the program of
    # balance. The cost curves by 1 along the first variable, so that a move d of it within
    # 1e-7 changes the sum of the multipliers to 5 + d, and the second variable gives the
    # first plus three times the second as 9 but for 1e-13: the first is 3 + 3 d / 2 and
    # the second 2 - d / 2.
    small = 2.0**-40
    multipliers = np.array([3.0, 2.0])
    off = roundings * 2.0**-52 * 18.0 * small
    expansion = corner_of_linear_margins(
        [[1.0, small], [1.0, 3.0 * small]], multipliers, curvature=[1.0, 0.0]
    )
    expansion = replace(expansion, gradient=expansion.gradient + np.array([0.0, off]))

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert int(np.sum(_working_set(expansion).base.is_followed)) == 1
    if is_resolved:
        assert ranges.tolist() == [[3.0, 3.0], [2.0, 2.0]]
    else:
        reach = np.array([-1.0e-7, 1.0e-7])
        assert_allclose(ranges, [3.0 + 1.5 * reach, 2.0 + 0.5 * reach], rtol=1e-11)


def test_multipliers_found_without_an_independent_gradient_get_the_programs_ranges() -> None:
    # The cost 5 u0 + 9 s u1 + |u - (1/2, 1/2)|**2 / 2 with margins whose gradients are
    # (1, s) and (1, 3 s), with s of 2**-40, which vanish at (1/2, 1/2). The gradient of
    # the cost there, (5, 9 s), is 3 times the first plus 2 times the second, and no
    # other multipliers balance it. The refinement takes the two for one gradient and
    # follows the first alone, with the multipliers 5 and 0, which miss the gradient of
    # the cost by 4 s along the second variable. The ranges are then those of the program
    # of balance. The cost curves by 1 along each variable. A move of the second variable
    # within 1e-7 changes the gradient along it by up to 1e-7, which is 1e5 times s: the
    # balance along that variable, m1 + 3 m2 = 9 + d1 / s, then bounds nothing of two
    # multipliers that are not negative and come to 5. Within the tolerance on the point the
    # two share that sum, 5 but for the 1e-7 that a move of the first variable changes it
    # by, as a margin given twice does. A third margin, which does not vanish at the point,
    # is no part of this: its ends stay its multiplier.
    small = 2.0**-40
    centre = jnp.array([0.5, 0.5])
    slope = jnp.array([5.0, 9.0 * small])
    problem = scaled_problem(
        2,
        lambda point: slope @ point + 0.5 * jnp.sum((point - centre) ** 2),
        [
            lambda point: jnp.array([1.0, small]) @ (point - centre),
            lambda point: jnp.array([1.0, 3.0 * small]) @ (point - centre),
            lambda point: point[0] - 0.25,
        ],
        [False, False, False],
    )

    result = refine(problem, np.array([0.5, 0.5]), 1.0, 100)

    assert result.converged
    assert_allclose(result.multipliers, [5.0, 0.0, 0.0], rtol=0.0, atol=1e-12)
    assert_allclose(result.multiplier_ranges[:2, 0], [0.0, 0.0], rtol=0.0, atol=0.0)
    assert_allclose(result.multiplier_ranges[:2, 1], [5.0 + 1.0e-7, 5.0 + 1.0e-7], rtol=1e-12)
    assert result.multiplier_ranges[2].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("offset", [0.0, 3.0e-8, 1.0e-7])
def test_the_ranges_of_two_margins_that_touch_within_the_tolerance_on_the_point(
    offset: float,
) -> None:
    # The cost 2 u1 + (u0 - 1/2 - d)**2 / 2 above the parabolas
    # u1 = 1/2 + 4 (u0 - 1/2)**2 and u1 = 1/2 - 3 (u0 - 1/2)**2 / 2, which touch at
    # (1/2, 1/2). At u0 = 1/2 + x the gradients of the two margins are (-8 x, 1) and
    # (3 x, 1): they differ by 11 x along u0, where their second derivatives, 8 and 3,
    # can change them by 11 times a move of the point. Closer to the point of contact
    # than twice the tolerance on the point they count as one gradient, and the two
    # multipliers are any two that add up to the 2 of the cost along u1, with neither
    # negative: each goes from 0 to 2.
    problem = scaled_problem(
        2,
        lambda point: 2.0 * point[1] + 0.5 * (point[0] - 0.5 - offset) ** 2,
        [
            lambda point: point[1] - 0.5 - 4.0 * (point[0] - 0.5) ** 2,
            lambda point: point[1] - 0.5 + 1.5 * (point[0] - 0.5) ** 2,
        ],
        [False, False],
    )

    result = refine(problem, np.array([0.5 + offset, 0.5 + 4.0 * offset**2]), 1.0, 300)

    assert result.converged
    assert abs(result.point[0] - 0.5) < 2.0 * POINT_TOLERANCE
    assert_allclose(result.multiplier_ranges, [[0.0, 2.0], [0.0, 2.0]], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize(
    ("roundings", "is_combination"),
    [(160.0, True), (192.0, None), (320.0, None), (384.0, False)],
)
def test_a_gradient_is_a_combination_within_what_its_components_are_known_within(
    roundings: float, is_combination: bool | None
) -> None:
    # The gradient (1, 2, 3, 4) and the same with its last component raised by d
    # roundings of itself. With each variable in the unit of its own terms, the
    # coefficient that brings the first nearest to the second is 1 + d / 4 roundings,
    # which leaves 3 d / 4 roundings of the last component. A component and its term
    # are each known within 64 roundings, 128 in all: the second gradient is the
    # first where 3 d / 4 is no more than 128, with d of 160 and not of 192. The doubt
    # of the coefficient is what those 128 do to it, 128 roundings, which times the
    # component is 128 more: the second gradient is not the first where 3 d / 4 is
    # more than 256, with d of 384 and not of 320. Between the two it cannot be told.
    tilt = roundings * 2.0**-52
    gradients = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0 * (1.0 + tilt)]])

    rows = gradients, np.zeros((2, 4)), np.ones(2)
    dependence = _dependence(rows, np.array([0]), np.array([1]))

    if is_combination is None:
        assert dependence is None
        return
    assert dependence is not None
    if is_combination:
        assert dependence.dependent.tolist() == [1]
        assert_allclose(dependence.coefficients, [[1.0]], rtol=1e-12)
        assert_allclose(dependence.doubts, [[128.0 * 2.0**-52]], rtol=1e-9)
        assert dependence.is_as_followed
    else:
        assert dependence.independent.tolist() == [0, 1]
        assert dependence.dependent.size == 0
        assert not dependence.is_as_followed


@pytest.mark.parametrize(
    ("roundings", "is_combination"), [(240.0, True), (320.0, None), (420.0, False)]
)
def test_what_the_second_derivatives_change_counts_in_both_tests_of_a_combination(
    roundings: float, is_combination: bool | None
) -> None:
    # The gradients of the test above, where the second derivatives can besides change
    # the last component of the second by 100 roundings of it over a move of twice the
    # tolerance on the point. That component may then be off by 128 + 100 = 228
    # roundings where the others may be off by 128, and it counts for less in the solve:
    # with each variable in that unit the coefficient is 1 plus d times
    # (1 / 228**2) / (3 / 128**2 + 1 / 228**2) = 0.095 roundings, which leaves 0.905 d
    # of the last component. The second gradient is the first where that is no more
    # than 228, with d of 240. The doubt of the coefficient is still 128 roundings,
    # what the rounding alone does to it, and it is not the first where 0.905 d is
    # more than 228 + 128 = 356, with d of 420. With d of 320 it cannot be told, where
    # without the 100 in the second test the 290 that are left would be more than the
    # 256 that the rounding and that doubt allow.
    tilt = roundings * 2.0**-52
    gradients = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0 * (1.0 + tilt)]])
    bends = np.zeros((2, 4))
    bends[1, 3] = 100.0 * 2.0**-52 * 4.0 / (2.0 * POINT_TOLERANCE)

    dependence = _dependence((gradients, bends, np.ones(2)), np.array([0]), np.array([1]))

    if is_combination is None:
        assert dependence is None
        return
    assert dependence is not None
    assert dependence.dependent.tolist() == ([1] if is_combination else [])
    if is_combination:
        assert_allclose(dependence.doubts, [[128.0 * 2.0**-52]], rtol=1e-9)


@pytest.mark.parametrize(("multiple", "is_combination"), [(1.5, True), (0.75, None)])
def test_a_coefficient_within_its_doubt_is_left_out_of_the_test_of_a_combination(
    multiple: float, is_combination: bool | None
) -> None:
    # The gradients a = (1, 1, 1) and b = (1, 1 + h, 1), with h of 2**-10, and
    # a + s b. The sums along the second variable and along another, whose terms come
    # to 2 each, are known within 64 roundings, which leaves the coefficient along b
    # known within 4 * 64 roundings over h: 2**-34. With s of 1.5 times that the
    # coefficient is known, and the two give the third. With s of 0.75 times it the
    # coefficient is within its doubt and is left out, as the programs would leave it
    # out: the first alone misses the third by s, far more than a rounding, and with
    # a coefficient that is not known it cannot be told whether the third is made of
    # the two.
    tilt, doubt = 2.0**-10, 2.0**-34
    first = np.array([1.0, 1.0, 1.0])
    second = np.array([1.0, 1.0 + tilt, 1.0])
    third = first + multiple * doubt * second

    combination = active_set._combination(
        np.array([first, second]), np.zeros((2, 3)), third, np.zeros(3)
    )

    assert combination is not None
    assert_allclose(combination[0], [1.0, multiple * doubt], rtol=0.0, atol=1e-12)
    assert_allclose(combination[1][1], doubt, rtol=1e-6)
    assert combination[2] is is_combination


@pytest.mark.parametrize(("first_bend", "second_bend"), [(1.0, 3.0), (4.0, 0.0), (0.0, 4.0)])
@pytest.mark.parametrize(("moves", "is_combination"), [(7.0, True), (10.0, False)])
def test_a_gradient_is_a_combination_within_what_the_second_derivatives_change(
    moves: float, is_combination: bool, first_bend: float, second_bend: float
) -> None:
    # The gradients (1, 1) and (1 + r, 1). Along the first variable the second
    # derivatives can change the first by b1 and the second by b2 per unit move of the
    # point, 4 between them, and along the second variable by nothing. The second
    # variable is then the one that is known, whichever of the two gradients the
    # second derivatives can change, and it gives a coefficient of 1, which leaves r
    # of the first component. Over a move of twice the tolerance on the point the two
    # components can change by 2 * (b1 + b2) = 8 times that tolerance: the second
    # gradient is the first with r of 7 times the tolerance and not of 10. The doubt
    # of the coefficient is the rounding of the second variable alone, 64 roundings of
    # its component and of its term. The two gradients are given at scales of 2 and
    # of 4, with their second derivatives: each is taken over its scale.
    scales = np.array([2.0, 4.0])
    gradients = scales[:, None] * np.array([[1.0, 1.0], [1.0 + moves * POINT_TOLERANCE, 1.0]])
    bends = scales[:, None] * np.array([[first_bend, 0.0], [second_bend, 0.0]])

    dependence = _dependence((gradients, bends, scales), np.array([0]), np.array([1]))

    assert dependence is not None
    assert dependence.dependent.tolist() == ([1] if is_combination else [])
    if is_combination:
        assert_allclose(dependence.coefficients, [[1.0]], rtol=1e-12)
        assert_allclose(dependence.doubts, [[128.0 * 2.0**-52]], rtol=1e-6)


def test_a_gradient_is_tested_against_one_that_was_found_independent_before_it() -> None:
    # The gradients (1, s), (1, 3 s) and (2, 4 s), with s of 2**-40, of which the
    # first is followed. The second is not the first along the second variable. The
    # third is the first plus the second, which it is tested against too.
    small = 2.0**-40
    gradients = np.array([[1.0, small], [1.0, 3.0 * small], [2.0, 4.0 * small]])

    rows = gradients, np.zeros((3, 2)), np.ones(3)
    dependence = _dependence(rows, np.array([0]), np.array([1, 2]))

    assert dependence is not None
    assert dependence.independent.tolist() == [0, 1]
    assert dependence.dependent.tolist() == [2]
    assert_allclose(dependence.coefficients, [[1.0], [1.0]], rtol=1e-12)
    assert not dependence.is_as_followed


@pytest.mark.parametrize(("size", "is_combination"), [(1.0e-7, True), (3.0e-7, False)])
def test_a_gradient_beside_no_other_is_a_combination_where_it_could_vanish(
    size: float, is_combination: bool
) -> None:
    # One gradient, (g, 0), that the refinement does not follow, and whose first
    # component the second derivatives can change by 1 per unit move of the point:
    # by 2e-7 over a move of twice the tolerance on the point. It is the combination
    # of no gradient, which is nothing, with g of 1e-7 and not of 3e-7.
    rows = np.array([[size, 0.0]]), np.array([[1.0, 1.0]]), np.ones(1)
    dependence = _dependence(rows, np.array([], dtype=np.intp), np.array([0]))

    assert dependence is not None
    assert dependence.dependent.tolist() == ([0] if is_combination else [])
    assert dependence.coefficients.shape == (0 if is_combination else 1, int(is_combination))


def test_gradients_that_cannot_be_told_apart_give_no_combination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The gradients (1, 1) and (1, 1 + 8 roundings), taken as followed: in no unit are
    # their singular values more than 64 roundings apart, and the coefficients of a
    # third gradient along them cannot be solved for. `_multiplier_ranges` then asks the
    # program of balance of the constraints that hold at the point, and leaves the one that
    # does not hold there its multiplier. The margin of the problem below is given twice:
    # the two multipliers share their sum, which is 1 but for what a move of 1e-7 along
    # both variables changes the gradient by, and neither is below zero.
    gradients = np.array([[1.0, 1.0], [1.0, 1.0 + 8.0 * 2.0**-52], [2.0, 2.0]])

    rows = gradients, np.zeros((3, 2)), np.ones(3)
    assert _dependence(rows, np.array([0, 1]), np.array([2])) is None

    monkeypatch.setattr(active_set, "_dependence", lambda *_: None)
    centre = jnp.array([0.5, 0.5])
    problem = scaled_problem(
        2,
        lambda point: jnp.sum(point) + 0.5 * jnp.sum((point - centre) ** 2),
        [
            lambda point: jnp.sum(point) - 1.0,
            lambda point: jnp.sum(point) - 1.0,
            lambda point: point[0] - 0.25,
        ],
        [False, False, False],
    )
    expansion = _expand(problem, np.array([0.5, 0.5]), 1.0)

    ranges = _multiplier_ranges(expansion, np.array([1.0, 0.0, 0.0])).ends

    assert_allclose(ranges[:2, 0], [0.0, 0.0], rtol=0.0, atol=0.0)
    assert_allclose(ranges[:2, 1], [1.0 + 1.0e-7, 1.0 + 1.0e-7], rtol=1e-12)
    assert ranges[2].tolist() == [0.0, 0.0]


@pytest.mark.parametrize(("stretch", "is_other"), [(4.0e-13, False), (7.0e-13, True)])
def test_another_curvature_is_one_beyond_the_rounding_of_its_terms(
    stretch: float, is_other: bool
) -> None:
    # One constraint followed, with the second derivatives C = [[1, 0.9], [0.9, 1]], and
    # two whose gradients are its own: the first with C to the letter, which differs by
    # nothing, the second with (1 + s) C. Along the tangent direction (1, -1) / sqrt(2)
    # the second differs from C by s (1 - 0.9 - 0.9 + 1) / 2, which is s / 10. Its terms,
    # with the magnitudes of the direction, come to (2 + s) (1 + 0.9 + 0.9 + 1) / 2, about
    # 3.8, and are known within 64 roundings of themselves. s / 10 is 47 roundings of 3.8
    # for s of 4e-13, within that, and 83 for s of 7e-13, beyond it. Without the
    # magnitudes the terms would cancel to 0.2, and s / 10 would be 900 roundings of that
    # for s of 4e-13.
    curvature = np.array([[1.0, 0.9], [0.9, 1.0]])
    curvatures = np.stack([curvature, curvature, (1.0 + stretch) * curvature])
    tangent = np.array([[1.0], [-1.0]]) / math.sqrt(2.0)
    coefficients = np.array([[1.0, 1.0]])

    is_found = _has_other_curvature(curvatures, coefficients, np.zeros((1, 2)), tangent)

    assert is_found is is_other


@pytest.mark.parametrize(("change", "is_other"), [(1.5e-14, False), (4.0e-14, True)])
def test_another_curvature_between_two_tangent_directions_is_one_too(
    change: float, is_other: bool
) -> None:
    # One constraint followed, with the second derivatives C = [[1, 0.9, 0], [0.9, 1, 0],
    # [0, 0, 1]], and one whose gradient is its own, with c added to the two entries that
    # couple the first two variables. Along the tangent directions of those variables the
    # difference is c [[0, 1], [1, 0]]: nothing along either. The terms of the coupling come to
    # 0.9 + (0.9 + c), about 1.8, and are known within 64 roundings of themselves. c is
    # 37.5 roundings of 1.8 for c of 1.5e-14, within that, and 100 for c of 4e-14, beyond
    # it.
    curvature = np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]])
    coupling = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    curvatures = np.stack([curvature, curvature + change * coupling])

    is_found = _has_other_curvature(
        curvatures, np.array([[1.0]]), np.zeros((1, 1)), np.eye(3)[:, :2]
    )

    assert is_found is is_other


@pytest.mark.parametrize(
    ("doubt", "is_other"),
    [
        # Taken to the letter, the coefficient gives the copy another curvature.
        (0.0, True),
        # Known to 2e-17, it gives none: 1e3 times that is more than the difference.
        (2.0e-17, False),
        # Known to 0.9e-17, the difference is beyond its doubt and the rounding of the sums.
        (0.9e-17, True),
    ],
)
def test_a_coefficient_that_is_rounding_makes_no_other_curvature_of_a_copy(
    doubt: float, is_other: bool
) -> None:
    # Two constraints followed, with the second derivatives 1/10 and 1e3 along the one
    # tangent direction, and the first given again. Its gradient is the first to the
    # letter: the coefficients are 1 and 0. The 0 comes here as 1.39e-17, which is what a
    # triangular solve left of it in the case of issue 76. Times the 1e3 of the second
    # constraint it makes a difference of 1.39e-14 along the direction, where the sums,
    # 1/10 + 1/10 + 1.39e-14, are known to 64 roundings of themselves, 2.84e-15. With the
    # doubt d of that coefficient, the difference has to pass 2.84e-15 + 1e3 d.
    first = np.array([[0.1, 0.0], [0.0, 0.0]])
    second = np.array([[1.0e3, 0.0], [0.0, 0.0]])
    curvatures = np.stack([first, second, first])
    coefficients = np.array([[1.0], [1.39e-17]])
    doubts = np.array([[0.0], [doubt]])
    tangent = np.array([[1.0], [0.0]])

    assert 64.0 * EPSILON * 0.2 < 1.39e-14
    assert (64.0 * EPSILON * 0.2 + 1.0e3 * doubt < 1.39e-14) == is_other
    assert _has_other_curvature(curvatures, coefficients, doubts, tangent) is is_other


def test_the_combinations_come_with_the_rounding_of_their_solve() -> None:
    # The triangle T = [[2, 1], [0, 4]] and two dependent columns, (2, 0, 0) and (3, 8, 6),
    # of which the third entries lie outside it. The coefficients solve T x = b on the
    # first two rows: (1, 0) and (1/2, 2). The inverse of T has the magnitudes
    # [[1/2, 1/8], [0, 1/4]], and the terms of the solve are |T| |x| plus the length of the
    # column: (2, 0) + 2 and (3, 8) + sqrt(109). Each coefficient is known to 64 roundings
    # of the first applied to the second.
    corner = np.array([[2.0, 1.0], [0.0, 4.0]])
    dependent = np.array([[2.0, 3.0], [0.0, 8.0], [0.0, 6.0]])
    length = math.sqrt(109.0)

    coefficients, doubts = _combinations(corner, dependent)

    assert_allclose(coefficients, [[1.0, 0.5], [0.0, 2.0]], rtol=1e-15, atol=1e-300)
    terms = np.array(
        [
            [0.5 * 4.0 + 0.125 * 2.0, 0.5 * (3.0 + length) + 0.125 * (8.0 + length)],
            [0.25 * 2.0, 0.25 * (8.0 + length)],
        ]
    )
    assert_allclose(doubts, 64.0 * EPSILON * terms, rtol=1e-14)


def test_the_rounding_of_a_solve_is_that_of_the_magnitudes_of_its_terms() -> None:
    # The triangle T = [[2, -1], [0, 4]], whose inverse is [[1/2, 1/8], [0, 1/4]], and the
    # dependent columns (3, 8, 6) and (3, -8, 0). The coefficients are (5/2, 2) and
    # (1/2, -2). The terms of the solve are the magnitudes of T times those of the
    # coefficients, (2 5/2 + 2, 8) = (7, 8) and (2/2 + 2, 8) = (3, 8), where the products
    # with their signs come to (3, 8) and to (-1, -8) or (3, -8): a term that cancels in the
    # solve is rounded all the same. With them comes the length of each column, sqrt(109) and
    # sqrt(73).
    corner = np.array([[2.0, -1.0], [0.0, 4.0]])
    dependent = np.array([[3.0, 3.0], [8.0, -8.0], [6.0, 0.0]])
    lengths = (math.sqrt(109.0), math.sqrt(73.0))

    coefficients, doubts = _combinations(corner, dependent)

    assert_allclose(coefficients, [[2.5, 0.5], [2.0, -2.0]], rtol=1e-15)
    terms = np.array(
        [
            [
                0.5 * (7.0 + lengths[0]) + 0.125 * (8.0 + lengths[0]),
                0.5 * (3.0 + lengths[1]) + 0.125 * (8.0 + lengths[1]),
            ],
            [0.25 * (8.0 + lengths[0]), 0.25 * (8.0 + lengths[1])],
        ]
    )
    assert_allclose(doubts, 64.0 * EPSILON * terms, rtol=1e-14)


def copies_of_curved_constraints(seed: int, change: float) -> tuple[ScaledProblem, np.ndarray]:
    """Draw two or three curved constraints, each given three times, at a point that all hold.

    The second derivatives are up to 1e3 and the gradients from 1e-2 to 1e2, with four to
    eight variables, so that a direction is left that keeps every constraint. With a
    ``change``, one entry of the second derivatives of the second copy of the first
    constraint, and the entry across the diagonal from it, are that fraction of the largest
    entry larger: the copy is then no copy.
    """
    draws = np.random.default_rng(seed)
    variable_count = int(draws.integers(4, 9))
    constraint_count = int(draws.integers(2, 4))
    point = draws.uniform(0.2, 0.8, variable_count)
    rates = draws.normal(size=(constraint_count, variable_count))
    rates = np.repeat(rates * 10.0 ** draws.uniform(-2, 2, (constraint_count, 1)), 3, axis=0)
    bends = draws.normal(size=(constraint_count, variable_count, variable_count))
    bends = bends * 10.0 ** draws.uniform(-2, 3, (constraint_count, 1, 1))
    bends = np.repeat(0.5 * (bends + bends.transpose(0, 2, 1)), 3, axis=0)
    row, column = (int(index) for index in draws.integers(variable_count, size=2))
    bends[1, row, column] += change * np.max(np.abs(bends[1]))
    bends[1, column, row] = bends[1, row, column]
    slope = jnp.asarray(draws.uniform(0.5, 2.0, constraint_count) @ rates[::3])
    gradients, curvatures = jnp.asarray(rates), jnp.asarray(bends)

    def cost(scaled: jax.Array) -> tuple[jax.Array, jax.Array]:
        return slope @ (scaled - point), slope

    def margins(scaled: jax.Array) -> jax.Array:
        moved = scaled - point
        return gradients @ moved + 0.5 * jnp.einsum("i,kij,j->k", moved, curvatures, moved)

    def jacobian(scaled: jax.Array) -> jax.Array:
        return gradients + jnp.einsum("kij,j->ki", curvatures, scaled - point)

    problem = ScaledProblem(
        objective_and_gradient=cost,
        objective_hessian=lambda _: jnp.zeros((variable_count, variable_count)),
        margins=margins,
        margins_jacobian=jacobian,
        margins_hessian=lambda _: curvatures,
        is_equality=np.zeros(3 * constraint_count, dtype=bool),
        offsets=np.zeros(variable_count),
    )
    return problem, point


@pytest.mark.parametrize("seed", range(12))
def test_copies_of_a_curved_constraint_are_no_other_curvature_and_a_changed_copy_is(
    seed: int,
) -> None:
    # Issue 76: with each constraint given three times, the gradients of the copies are
    # those of the constraints to the letter, and so are their second derivatives. The
    # triangular solve gives coefficients of 1e-17 where 0 is exact, and second
    # derivatives of 1e3 make of them more than the rounding of the sums. With one entry of
    # one copy larger by 1e-6 of the largest, the copy has a curvature of its own.
    found = []
    for change in (0.0, 1.0e-6):
        problem, point = copies_of_curved_constraints(seed, change)
        expansion = _expand(problem, point, 1.0)
        everything = np.ones(expansion.margins.size, dtype=bool)
        found.append(_solve(expansion, np.ones(point.size, dtype=bool), everything).is_ambiguous)

    assert found == [False, True]


@pytest.mark.parametrize(
    ("rate_doubt", "gain_doubt", "is_resolved"),
    [
        (0.0, 0.0, True),
        (4.0e-7, 4.0e-7, True),
        (4.0e-7, 8.0e-7, False),
        (8.0e-7, 4.0e-7, False),
        (9.0e-7, 0.0, True),
        (1.1e-6, 0.0, False),
        (0.0, 9.0e-7, True),
        (0.0, 1.1e-6, False),
    ],
)
def test_the_furthest_value_with_a_rate_and_a_gain_that_are_in_doubt(
    rate_doubt: float, gain_doubt: float, is_resolved: bool
) -> None:
    # Maximize t where 2 t <= 3: the value is 3 / 2, with a share of 1 / 2. A rate
    # that may be off by a fraction a of itself and a gain by a fraction b leave the
    # share within a + b of itself, and so the value. It is resolved where that is no
    # more than a part in a million.
    furthest = _furthest(
        np.array([1.0]),
        np.array([[2.0]]),
        np.array([3.0]),
        0.0,
        (np.array([gain_doubt]), np.array([[2.0 * rate_doubt]])),
    )

    if is_resolved:
        assert_allclose(furthest, 1.5, rtol=1e-15)
    else:
        assert np.isnan(furthest)


def test_no_rate_is_taken_as_known_better_than_its_rounding() -> None:
    # The program of `test_three_conditions_that_add_up_to_zero_but_for_one_rate`, with
    # the rate off by 2e8 roundings, where rates and gains that are known within 64
    # roundings of themselves leave the value open by 256 / 2e8, which is 1.28 parts in
    # a million. Half of that is of the rates and half of the gains, and with either
    # known to the letter the value would be resolved. Doubts of zero are not taken as
    # given: the value is as open with them as with none.
    tilt = 2.0e8 * 2.0**-52
    rates = np.array([[1.0, 2.0 * (1.0 + tilt), 4.0], [-1.0, 0.0, 0.0], [0.0, -2.0, -4.0]])
    program = rates[0], rates, np.array([1.0, 1.0, 1.0])

    assert np.isnan(_furthest(*program))
    assert np.isnan(_furthest(*program, 0.0, (np.zeros(3), np.zeros((3, 3)))))


@pytest.mark.parametrize(
    ("last_gain", "gives"),
    [
        (0.0, (True, True)),
        (200.0 * 2.0**-52, (True, True)),
        (300.0 * 2.0**-52, (False, True)),
        (1.0e-6, (False, True)),
        (3.0e-6, (False, False)),
    ],
)
@pytest.mark.parametrize("has_unfelt", [False, True])
def test_the_doubts_of_the_shares_of_a_set_solved_in_rational_arithmetic(
    last_gain: float, gives: tuple[bool, bool], has_unfelt: bool
) -> None:
    # The set of `test_the_shares_and_doubts_of_a_set_solved_in_rational_arithmetic`,
    # with shares of 2 and 1 taken from the first and the third unknown, whose rates
    # have the inverse ((1, -1), (0, 1)). With every rate of the first condition known
    # within 1e-9 of itself, the others within 1e-12, and the gains within 1e-6, the
    # first sum may be off by 1e-9 * 2 + 1e-12 * 1 + 1e-6 * 3 and the third by
    # 1e-12 * 1 + 1e-6 * 1: the doubt of the first share is the two together, and that
    # of the second share is the second of them. The last sum is the first share, 2,
    # which may be off by 2e-9 and its gain by 2e-6: the shares may give a gain that
    # is 1e-6 above 2, and not one that is 3e-6 above it. They are certain to give
    # only a gain that is 2 to rounding: two conditions make a function of four
    # unknowns only if the other sums come out as their gains, which a sum that is off
    # by less than its doubt does not show. The term and the gain come to 4, of which
    # 64 roundings are 256 roundings of 1: a gain that is 200 of them above 2 is given,
    # and one that is 300 above it is not.
    #
    # With a fifth unknown that neither condition feels, and whose gain is 1e-9 known
    # within 1e-6, the shares may still give the gains that they gave, since that gain
    # could be nothing, and they are not certain to: the function could rise with
    # that unknown.
    tilt = 2.0**-20
    rates = np.array([[1.0, 1.0], [1.0, 1.0 + tilt], [0.0, 1.0], [1.0, 0.0]])
    gains = np.array([3.0, 3.0 + tilt, 1.0, 2.0 + last_gain])
    rate_doubts = np.abs(rates) * np.array([1.0e-9, 1.0e-12])
    gain_doubts = 1.0e-6 * np.abs(gains)
    if has_unfelt:
        rates, rate_doubts = np.vstack([rates, np.zeros(2)]), np.vstack([rate_doubts, np.zeros(2)])
        gains, gain_doubts = np.append(gains, 1.0e-9), np.append(gain_doubts, 1.0e-6)
    taken = _steadiest_part(rates[:4])
    assert taken is not None

    solved = _exact_shares(rates, gains, rate_doubts, gain_doubts, taken)

    first = 2.0e-9 + 1.0e-12 + 3.0e-6
    third = 1.0e-12 + 1.0e-6
    assert_allclose(solved[0], [2.0, 1.0], rtol=1e-15)
    assert_allclose(solved[1], [first + third, third], rtol=1e-9)
    assert solved[2:] == (gives[0] and not has_unfelt, gives[1])


@pytest.mark.parametrize(
    ("unknown_count", "has_third", "is_resolved"),
    [(45, False, True), (46, False, False), (20, True, True)],
)
def test_a_set_with_too_many_choices_of_unknowns_to_solve_it_from_is_not_tried(
    unknown_count: int, has_third: bool, is_resolved: bool
) -> None:
    # Maximize the sum of the unknowns where that sum is at most 3, and where it is at
    # most 5 with the last unknown counted 1 + 200 roundings times. The first
    # condition is the function: the value is 3. The two conditions together are not
    # solved in floating point, which leaves their singular values less than 64
    # roundings apart, and rational arithmetic finds them dependent to rounding, as
    # it does those of `test_three_conditions_that_add_up_to_zero_but_for_one_rate`
    # at 200 roundings. It tries every pair of unknowns for that: 990 pairs of 45,
    # and 1,035 of 46, which is more than the 1,000 that it may. With a third condition, that the
    # first unknown is at most 7, the three together are not solved in floating point
    # either, and they have 1,140 choices of three unknowns of 20. They hold the
    # first two, whose rates depend to rounding, so that theirs do too and none of
    # those choices is tried.
    conditions = np.ones((2 + has_third, unknown_count))
    conditions[1, -1] += 200.0 * 2.0**-52
    if has_third:
        conditions[2, 1:] = 0.0

    furthest = _furthest(conditions[0], conditions, np.array([3.0, 5.0, 7.0])[: 2 + has_third])

    assert (math.comb(45, 2), math.comb(46, 2), math.comb(20, 3)) == (990, 1035, 1140)
    if is_resolved:
        assert_allclose(furthest, 3.0, rtol=1e-12)
    else:
        assert math.isnan(furthest)


def test_a_function_of_the_last_of_many_unknowns_is_told_from_its_conditions_at_once() -> None:
    # Maximize the sum of the last eight of 100 unknowns where each of the eight is at
    # most 1: the value is 8. The eight conditions give the function to the letter,
    # which is told by eliminating the unknowns one condition at a time. Looking for
    # eight unknowns whose rates can be inverted among the choices of eight of 100,
    # in their order, would try 186 thousand million of them first.
    conditions = np.zeros((8, 100))
    conditions[np.arange(8), 92 + np.arange(8)] = 1.0

    furthest = _furthest(np.sum(conditions, axis=0), conditions, np.ones(8))

    assert math.comb(100, 8) == 186_087_894_300
    assert_allclose(furthest, 8.0, rtol=1e-15)


def test_the_searches_for_the_ends_of_one_problem_share_what_the_function_has_no_part_in(
    monkeypatch: pytest.MonkeyPatch,
    sets_solved_exactly: list[tuple[int, ...]],
) -> None:
    # The two conditions of the test above in three unknowns, with a third condition:
    # sets of one, of two and of three conditions are tried, and the first two
    # conditions are put to rational arithmetic. A second search with the same
    # conditions and another function finds the units of each size of set and that
    # verdict where the first left them.
    first_scaling = active_set._first_scaling
    scaled: list[tuple[int, ...]] = []

    def recording(rates: Any) -> Any:
        scaled.append(rates.shape)
        return first_scaling(rates)

    monkeypatch.setattr(active_set, "_first_scaling", recording)
    conditions = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0 + 200.0 * 2.0**-52], [0.0, 1.0, 0.0]])
    room = np.array([3.0, 5.0, 1.0])
    shared = _SharedWork()

    first = _furthest(conditions[0], conditions, room, 0.0, None, shared)
    counts = len(scaled), len(sets_solved_exactly)
    second = _furthest(conditions[2], conditions, room, 0.0, None, shared)

    assert_allclose([first, second], [3.0, 1.0], rtol=1e-12)
    assert scaled == [(3, 3, 1), (3, 3, 2), (1, 3, 3)]
    assert sets_solved_exactly == [(3, 2)]
    assert counts == (3, 1)


def test_the_ranges_take_the_working_set_that_the_refinement_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The margin u0 + u1 - 1 given twice, at the point that the refinement verifies
    # at once. It finds the working set of the point once, and the ranges of the
    # multipliers, each from 0 to 1, are found from that one.
    working_set = active_set._working_set
    found: list[Any] = []

    def recording(expansion: Any) -> Any:
        found.append(working_set(expansion))
        return found[-1]

    monkeypatch.setattr(active_set, "_working_set", recording)

    result = refine(one_margin_given_twice(), np.array([0.5, 0.5]), 1.0, 100)

    assert result.converged
    assert result.step_count == 0
    assert len(found) == 1
    assert_allclose(result.multiplier_ranges, [[0.0, 1.0], [0.0, 1.0]], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("is_to_the_letter", [True, False])
@pytest.mark.parametrize(("power", "resolved"), [(10, "all"), (36, "one side"), (50, "none")])
def test_a_pull_that_changes_by_the_difference_of_far_larger_terms(
    power: int, resolved: str, is_to_the_letter: bool
) -> None:
    # Two margins with the gradients (3, 1) and (1, h), where h is a float 2**-p above
    # 1/3, and u1 on its lower limit, which the cost pulls it onto by 2**-p. Along u0
    # the second gradient is a third of the first: a rise t of the second multiplier
    # lowers the first by t / 3, and the pull by t (h - 1/3), the difference of two
    # terms near 1/3. From the multipliers 2 and 1 the first stays positive for t up
    # to 6, the second for t down to -1, and the pull for t up to 2**-p / (h - 1/3),
    # which is near 1: the second multiplier goes from 0 to that plus 1, and the first
    # from 2 less a third of it to 7/3. The two terms are each known within 64
    # roundings, which leaves their difference known within 2e-11 of itself with p of
    # 10, and within 1e-3 of itself with p of 36: the two ends that the pull sets are
    # then not resolved. With p of 50 the difference is less than what it is known
    # within, so that the pull could rise with t as well as fall, and set the other
    # two ends: none is resolved.
    #
    # With a third variable along which the gradients are 3 and 1 + 2**-52, the second
    # is a third of the first to rounding and not to the letter, and the change of the
    # pull comes from a solve in floating point. With p of 50 it is then the rounding
    # of that solve and no condition: the first multiplier goes down to 0 and the
    # second up to 7.
    above = 1.0 / 3.0 + 2.0**-power
    multipliers = np.array([2.0, 1.0])
    rows = np.array([[3.0, 1.0], [1.0, above]])
    pull = [0.0, 2.0**-power]
    if not is_to_the_letter:
        rows = np.column_stack([[3.0, 1.0 + 2.0**-52], rows])
        pull = [0.0, *pull]
    expansion = corner_of_linear_margins(rows, multipliers, pull=pull)
    rise = float(Fraction(2.0**-power) / (Fraction(above) - Fraction(1, 3)))

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert 0.9 < rise < 1.1
    if resolved == "none" and is_to_the_letter:
        assert np.all(np.isnan(ranges))
    else:
        assert_allclose(ranges[0, 1], 7.0 / 3.0, rtol=1e-12)
        assert ranges[1, 0] == 0.0
    if resolved == "none" and not is_to_the_letter:
        assert_allclose([ranges[1, 1], ranges[0, 0]], [7.0, 0.0], rtol=0.0, atol=1e-12)
    if resolved == "all":
        assert_allclose([ranges[1, 1], ranges[0, 0]], [1.0 + rise, 2.0 - rise / 3.0], rtol=1e-9)
    if resolved == "one side":
        assert math.isnan(ranges[0, 0])
        assert math.isnan(ranges[1, 1])


@pytest.mark.parametrize("are_equalities", [True, False])
@pytest.mark.parametrize(("power", "is_resolved"), [(20, True), (30, False)])
def test_the_ranges_beside_followed_gradients_that_are_nearly_parallel(
    are_equalities: bool, power: int, is_resolved: bool
) -> None:
    # Three constraints with the gradients a = (1, 1), b = (1, 1 + h) and 2 (a + b), with
    # h of 2**-p. The refinement follows the first two. A fall t of the third
    # multiplier raises each of the others by 2 t, and the third, an inequality with
    # the multiplier 5, may fall by 5 and rise without end.
    #
    # - As equalities with the multipliers 1 and 2, the first two go up to 11 and 12
    #   and down without end.
    # - As inequalities with the multipliers 3 and 4, they go up to 13 and 14, and the
    #   third may rise until the first is zero, by 3/2: it goes from 0 to 13/2, and the
    #   others down to 0 and 1.
    #
    # The coefficients 2 come from gradients that are h apart, each known within 64
    # roundings. Along the second variable the terms of the sum come to 8, and what
    # 64 roundings of them leave of a coefficient is 64 * 8 / h roundings of it: 1.2e-7
    # of itself with h of 2**-20, and 1.2e-4 with h of 2**-30, where the ends that they
    # set are not resolved to a part in a million.
    # The cost has no curvature along the two variables, which leaves the multipliers
    # tolerances of rounding.
    tilt = 2.0**-power
    multipliers = np.array([1.0, 2.0, 5.0] if are_equalities else [3.0, 4.0, 5.0])
    rates = np.array([[1.0, 1.0, 0.0], [1.0, 1.0 + tilt, 0.0], [4.0, 4.0 + 2.0 * tilt, 0.0]])
    slope = jnp.asarray(multipliers @ rates)
    centre = jnp.array([0.5, 0.5, 0.5])

    def margin(row: jax.Array) -> ScalarFunction:
        return lambda point: row @ (point - centre)

    problem = scaled_problem(
        3,
        lambda point: slope @ point + 0.5 * (point[2] - 0.5) ** 2,
        [margin(jnp.asarray(row)) for row in rates],
        [are_equalities, are_equalities, False],
    )
    expansion = _expand(problem, np.array([0.5, 0.5, 0.5]), 1.0)

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert _working_set(expansion).base.is_followed.tolist() == [True, True, False]
    assert ranges[2, 0] == 0.0
    if are_equalities:
        assert ranges[:, 0].tolist() == [-np.inf, -np.inf, 0.0]
        assert ranges[2, 1] == np.inf
    if is_resolved and are_equalities:
        assert_allclose(ranges[:2, 1], [11.0, 12.0], rtol=1e-11)
    elif is_resolved:
        assert_allclose(ranges, [[0.0, 13.0], [1.0, 14.0], [0.0, 6.5]], rtol=0.0, atol=1e-10)
    elif are_equalities:
        assert np.all(np.isnan(ranges[:2, 1]))
    else:
        assert np.all(np.isnan(ranges[:2])) and math.isnan(ranges[2, 1])


def test_the_doubts_of_the_rates_of_the_range_programs() -> None:
    # Two margins with the gradients (3, 4, 2) and (6, 8, 7), and the third variable on
    # its lower limit. Along the free variables the second, of length 10, is twice the
    # first, of length 5. With t the rise of the second multiplier times 10, the
    # second rises by t / 10 and the first falls by t / 5, and the pull on the limit
    # falls by 7 t / 10 - 2 t / 5 = 0.3 t, a sum whose terms come to 1.1.
    #
    # The coefficient of one gradient along the other, each over its length, is 1. In
    # each of the two variables the component and the term are known within 64
    # roundings, 128 in all, which is the doubt of the coefficient: that of the fall
    # of the first multiplier is 128 / 5 roundings. The doubt of the change of the pull
    # is 64 roundings of 1.1 plus 2 times those 128 / 5.
    multipliers = np.array([2.0, 1.0])
    expansion = corner_of_linear_margins(
        [[3.0, 4.0, 2.0], [6.0, 8.0, 7.0]], multipliers, pull=[0.0, 0.0, 1.0]
    )
    working = _working_set(expansion)
    scales = np.array([5.0, 10.0])
    rows = expansion.jacobian[:, :2], np.zeros((2, 2)), scales
    dependence = _dependence(rows, np.array([0]), np.array([1]))
    assert dependence is not None

    programs = _range_programs(expansion, working, multipliers, dependence, scales)

    rounding = 2.0**-52
    assert_allclose(programs.shifts, [[-0.2], [0.1]], rtol=1e-12)
    assert_allclose(programs.shift_doubts, [[25.6 * rounding], [0.0]], rtol=1e-9, atol=1e-30)
    assert_allclose(programs.conditions, [[0.2], [-0.1], [0.3]], rtol=1e-12)
    assert_allclose(
        programs.condition_doubts,
        [[25.6 * rounding], [0.0], [(64.0 * 1.1 + 2.0 * 25.6) * rounding]],
        rtol=1e-9,
        atol=1e-30,
    )
    assert_allclose(programs.room, [2.0, 1.0, 1.0], rtol=1e-12)


def test_the_ends_of_one_problem_are_sought_with_shared_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The margin u0 + u1 - 1 given twice: one gradient is solved for along the other,
    # in two variables, and each of the four ends is the value of a program of two
    # conditions in one unknown, whose sets of one condition are put in their units
    # once for the four.
    first_scaling = active_set._first_scaling
    scaled: list[tuple[int, ...]] = []

    def recording(rates: Any) -> Any:
        scaled.append(rates.shape)
        return first_scaling(rates)

    monkeypatch.setattr(active_set, "_first_scaling", recording)
    expansion = _expand(one_margin_given_twice(), np.array([0.5, 0.5]), 1.0)

    ranges = _multiplier_ranges(expansion, np.array([1.0, 0.0])).ends

    assert_allclose(ranges, [[0.0, 1.0], [0.0, 1.0]], rtol=0.0, atol=1e-12)
    assert scaled == [(1, 2, 1), (2, 1, 1)]


def test_the_shares_that_give_a_function_to_the_letter() -> None:
    # The conditions (1, 0, 1) and (0, 1, 1) give (2**20, 2**-20, 2**20 + 2**-20) with
    # the shares 2**20 and 2**-20, to the letter. With the last gain off by one
    # rounding no shares give it. And two conditions with the same rates have no
    # unknowns to be solved from. The conditions (0, 1, 1) and (0, 1, 2), which do not
    # feel the first unknown, give (0, 3, 4) with the shares 2 and 1, solved from the
    # other two.
    rates = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    gains = np.array([2.0**20, 2.0**-20, 2.0**20 + 2.0**-20])
    unfelt = np.array([[0.0, 1.0, 1.0], [0.0, 1.0, 2.0]])

    shares = _shares_to_the_letter(rates, gains)
    beside = _shares_to_the_letter(unfelt, np.array([0.0, 3.0, 4.0]))

    assert shares is not None
    assert shares.tolist() == [Fraction(2**20), Fraction(1, 2**20)]
    assert beside is not None
    assert beside.tolist() == [Fraction(2), Fraction(1)]
    assert _shares_to_the_letter(rates, gains * np.array([1.0, 1.0, 1.0 + 2.0**-52])) is None
    assert _shares_to_the_letter(np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]), gains) is None


def test_a_gradient_that_is_a_combination_to_the_letter_has_its_rational_coefficients() -> None:
    # The gradients a = (1, 1) and b = (1, 1 + 2**-10), a third that is a + 2**-40 b to
    # the letter, and a fourth that is a + b to rounding, with its last component one
    # rounding high, all in three variables of which the last has the components of
    # the first. The coefficients of the third are 1 and 2**-40. The solve in floating
    # point knows the one along b only through gradients that are 2**-10 apart, each
    # known within 64 roundings, which leaves it a doubt larger than itself: it is
    # kept, as no rounding of a solve. The fourth has no rational coefficients, and
    # those of the solve.
    tilt, small = 2.0**-10, 2.0**-40
    first, second = np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0 + tilt, 1.0])
    third = np.array([1.0 + small, 1.0 + small * (1.0 + tilt), 1.0 + small])
    fourth = np.array([2.0, 2.0 + tilt, 2.0 * (1.0 + 2.0**-52)])
    rows = np.array([first, second, third, fourth]), np.zeros((4, 3)), np.ones(4)

    dependence = _dependence(rows, np.array([0, 1]), np.array([2, 3]))

    assert dependence is not None
    assert dependence.dependent.tolist() == [2, 3]
    assert dependence.is_to_the_letter.tolist() == [True, False]
    assert dependence.letters.tolist() == [[Fraction(1), 0], [Fraction(1, 2**40), 0]]
    assert dependence.coefficients[:, 0].tolist() == [1.0, small]
    assert dependence.doubts[1, 0] > small
    assert_allclose(dependence.coefficients[:, 1], [1.0, 1.0], rtol=1e-9)


@pytest.mark.parametrize("case", ["known", "within its doubt", "below a rounding"])
def test_a_small_coefficient_that_the_gradients_give_to_the_letter_is_no_rounding(
    case: str,
) -> None:
    # Three margins with the multipliers 1, 0 and 1, the third gradient being the
    # first plus s times the second to the letter. A rise t of the third multiplier
    # lowers the first by t and the second by s t. The second is zero and may not
    # fall: the third cannot rise, and it may fall by 1, which raises the first to 2
    # and the second to s. The ranges are 1 to 2, 0 to s and 0 to 1.
    #
    # - With the gradients (1, 0), (0, 1) and (1, s), s of 2**-50, the coefficient s is
    #   the second component of the third gradient over that of the second: it is
    #   known as they are, and the ranges are those.
    # - With (1, 1), (1, 1 + 2**-10) and their combination, s of 2**-36, the
    #   coefficient is known through gradients that are 2**-10 apart, within 4 times
    #   itself. Whether the second multiplier holds the others is then not known, nor
    #   which way it moves with them, and no end is a number.
    # - With (1, 1, 1), (1, 1 + 2**-6, 1) and their combination, s of 2**-46, the
    #   coefficient is 256 times smaller than what it is known within, less than one
    #   rounding of the gradients does to it. Along three variables two gradients give
    #   the third only if it is made of them, so that the coefficient is no such
    #   rounding, and no end is a number here either.
    #
    # Each coefficient is below what would count as the rounding of a solve, were the
    # third gradient not the others to the letter: the third multiplier would then
    # rise to 2.
    small, tilt, count = {
        "known": (2.0**-50, None, 2),
        "within its doubt": (2.0**-36, 2.0**-10, 2),
        "below a rounding": (2.0**-46, 2.0**-6, 3),
    }[case]
    first, second = np.ones(count), np.ones(count)
    if tilt is None:
        first, second = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    else:
        second[1] += tilt
    multipliers = np.array([1.0, 0.0, 1.0])
    expansion = corner_of_linear_margins(
        [first, second, first + small * second], multipliers, curvature=[0.0] * count
    )

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert int(np.sum(_working_set(expansion).base.is_followed)) == 2
    if case == "known":
        assert_allclose(ranges, [[1.0, 2.0], [0.0, small], [0.0, 1.0]], rtol=0.0, atol=1e-18)
    else:
        assert np.all(np.isnan(ranges))


@pytest.mark.parametrize("unfelt_count", [0, 1])
def test_a_coefficient_that_one_rounding_of_the_gradients_makes_moves_no_multiplier(
    unfelt_count: int,
) -> None:
    # Three margins with the gradients (1, 1), (1, -1) and (3, 3 + 2**-50), and the
    # multipliers 3, 1 and 0. But for the last place of its second component the
    # third gradient is three times the first: a rise t of its multiplier lowers the
    # first by 3 t and leaves the second where it is. The first goes from 0 to 3, the
    # second is 1, and the third goes from 0 to 1.
    #
    # In two variables the third gradient is a combination of the other two to the
    # letter whatever it is, with a coefficient of -2**-51 along the second. That is
    # less than what one rounding of the gradients does to it, and counts as nothing.
    # A third variable that no margin depends on changes none of this: along it the
    # gradients say nothing of one another.
    multipliers = np.array([3.0, 1.0, 0.0])
    rows = np.array([[1.0, 1.0], [1.0, -1.0], [3.0, 3.0 + 2.0**-50]])
    rows = np.hstack([rows, np.zeros((3, unfelt_count))])
    expansion = corner_of_linear_margins(rows, multipliers)
    gradients = expansion.jacobian, np.zeros_like(rows), np.ones(3)
    dependence = _dependence(gradients, np.arange(2), np.array([2]))
    assert dependence is not None

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert dependence.is_to_the_letter.tolist() == [True]
    assert dependence.has_spare.tolist() == [False]
    assert dependence.letters[1, 0] == Fraction(-1, 2**51)
    assert abs(dependence.coefficients[1, 0]) < dependence.doubts[1, 0] / 64.0
    assert_allclose(ranges, [[0.0, 3.0], [1.0, 1.0], [0.0, 1.0]], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize(("doubt", "furthest"), [(0.0, np.inf), (1.0e-9, np.nan)])
def test_a_gain_that_is_in_doubt_does_not_make_a_set_of_fewer_conditions_certain(
    doubt: float, furthest: float
) -> None:
    # Maximize 1e-12 t0 - t1 where -t1 <= 0. The condition bounds the second term at
    # zero and nothing bounds the first: the function has no end. With the first gain
    # known only within 1e-9, it could be zero, and the value could then be zero: the
    # condition may bound the function, and is not certain to, since a function of
    # two unknowns is made of one condition only if its other gain is nothing.
    found = _furthest(
        np.array([1.0e-12, -1.0]),
        np.array([[0.0, -1.0]]),
        np.array([0.0]),
        0.0,
        (np.array([doubt, 0.0]), np.zeros((1, 2))),
    )

    assert found == furthest or (math.isnan(found) and math.isnan(furthest))


def test_a_set_solved_in_rational_arithmetic_takes_the_doubts_of_its_own_rates() -> None:
    # The three conditions of `test_three_conditions_that_add_up_to_zero_but_for_one_rate`
    # at 265 roundings, which floating point does not solve and rational arithmetic
    # does, after a fourth condition with rates of 1e-30 that it does solve. Of the
    # four sets of three conditions the last is the one put to rational arithmetic,
    # and the doubts of its shares are those that its own rates, each known within 64
    # roundings, leave: not those of the rates of the first set, which holds the
    # fourth condition.
    tilt = 265.0 * 2.0**-52
    rates = np.array([[1.0, 2.0 * (1.0 + tilt), 4.0], [-1.0, 0.0, 0.0], [0.0, -2.0, -4.0]])
    conditions = np.vstack([np.full((1, 3), 1.0e-30), rates])
    chosen = np.array(list(combinations(range(4), 3)))
    noise = 64.0 * 2.0**-52
    doubts = noise * np.abs(rates[0]), noise * np.abs(conditions)

    solved = active_set._solved_sets(conditions, chosen, rates[0], doubts, _SharedWork())
    taken = _steadiest_part(rates.T)
    assert taken is not None
    alone = _exact_shares(rates.T, rates[0], noise * np.abs(rates.T), doubts[0], taken)

    assert solved is not None
    assert chosen[3].tolist() == [1, 2, 3]
    assert_allclose(solved.shares[3], [1.0, 0.0, 0.0], rtol=0.0, atol=1e-300)
    assert_allclose(solved.doubts[3], alone[1], rtol=1e-12)
    assert np.all(solved.doubts[3] > 0.1)


def test_a_pull_that_does_not_change_to_the_letter_is_no_condition() -> None:
    # Three margins with the gradients (12, -2/16), (-4, 1/16) and (12, -3/16), the
    # multipliers 2, 4 and 1, and the second variable on its lower limit, which nothing
    # pulls it onto: the pull may not fall. Changes m of the multipliers keep the
    # balance along the first variable where 12 m0 - 4 m1 + 12 m2 = 0, so that
    # m1 = 3 m0 + 3 m2, and the pull then falls by (-2 m0 + m1 - 3 m2) / 16, which is
    # m0 / 16: the first multiplier cannot rise, and the third changes the pull by
    # nothing. The first goes from 0 to 2, and the other two from 0 without end.
    #
    # The second gradient is minus a third of the first along the first variable, a
    # coefficient that no float is, and in floating point the change of the pull with
    # the third multiplier comes out as a rounding of its terms. With a cost that has
    # no curvature the ends are asked for within a tolerance of rounding, at which
    # that is a condition whose sign is not known. Found in rational arithmetic the
    # change is zero.
    rates = jnp.array([[12.0, -0.125], [-4.0, 0.0625], [12.0, -0.1875]])
    multipliers = np.array([2.0, 4.0, 1.0])
    slope = jnp.asarray(multipliers) @ rates
    centre = jnp.array([0.5, 0.0])
    problem = scaled_problem(
        2,
        lambda point: slope @ point,
        [
            lambda point: rates[0] @ (point - centre),
            lambda point: rates[1] @ (point - centre),
            lambda point: rates[2] @ (point - centre),
        ],
        [False, False, False],
    )
    expansion = _expand(problem, np.array([0.5, 0.0]), 1.0)

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert_allclose(ranges[0], [0.0, 2.0], rtol=0.0, atol=1e-12)
    assert ranges[1:].tolist() == [[0.0, np.inf], [0.0, np.inf]]


def test_a_gradient_that_is_another_to_the_letter_is_one_whatever_the_solve_finds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The gradient (3, 4, 5) twice. Were the solve in floating point to come back with
    # no coefficient and to say that the second is not the first, it is the first to
    # the letter, with the coefficient 1.
    monkeypatch.setattr(active_set, "_combination", lambda *_: (np.zeros(1), np.zeros(1), False))
    rows = np.array([[3.0, 4.0, 5.0], [3.0, 4.0, 5.0]]), np.zeros((2, 3)), np.ones(2)

    dependence = _dependence(rows, np.array([0]), np.array([1]))

    assert dependence is not None
    assert dependence.dependent.tolist() == [1]
    assert dependence.coefficients.tolist() == [[1.0]]
    assert dependence.is_to_the_letter.tolist() == [True]


@pytest.mark.parametrize(("doubt", "is_known"), [(4.0e-9, False), (0.0, True)])
def test_a_set_of_fewer_conditions_does_not_bound_a_function_that_it_gives_within_doubt(
    doubt: float, is_known: bool
) -> None:
    # Maximize t0 + t1 where t0 + (1 + 2e-9) t1 <= 3. With the rates as they are the
    # function is not the condition, and nothing bounds it. With the second rate known
    # only within 4e-9 of itself, the function could be the condition, which would
    # bound it at 3, and could as well not be: one condition makes a function of two
    # unknowns only if their gains are as its rates, which rates in doubt do not
    # show. The value is then not known, where a search that took the condition for
    # the function would give 3.
    found = _furthest(
        np.array([1.0, 1.0]),
        np.array([[1.0, 1.0 + 2.0e-9]]),
        np.array([3.0]),
        0.0,
        (np.zeros(2), np.array([[0.0, doubt]])),
    )

    if is_known:
        assert found == np.inf
    else:
        assert math.isnan(found)


def linear_corner(rows: Any, multipliers: Any, is_equality: Sequence[bool], point: Any) -> Any:
    """Expand a point where linear margins vanish and given multipliers balance a linear cost."""
    rates = jnp.asarray(np.asarray(rows, dtype=np.float64))
    slope = jnp.asarray(np.asarray(multipliers, dtype=np.float64)) @ rates
    centre = jnp.asarray(np.asarray(point, dtype=np.float64))

    def margin(row: jax.Array) -> ScalarFunction:
        return lambda place: row @ (place - centre)

    problem = scaled_problem(
        rates.shape[1], lambda place: slope @ place, [margin(row) for row in rates], is_equality
    )
    return _expand(problem, np.asarray(point, dtype=np.float64), 1.0)


def test_a_multiplier_that_nothing_bounds_gets_no_end_from_rates_that_are_in_doubt() -> None:
    # Four margins in three variables. E = (1, 1, 1) is an equality, and Y, an
    # inequality with the multiplier 0, is E + 2**-30 (1, 0, -1). The equalities D1 and
    # D2 are E + 2**-6 Y and E + (2**-6 + 2**-16) Y to the letter. A rise t1 of the
    # multiplier of D1 and t2 of that of D2 lower that of E by t1 + t2 and that of Y by
    # 2**-6 t1 + (2**-6 + 2**-16) t2, which may not be more than nothing: that is the
    # one condition. With t1 = -(1 + 2**-10) t2 it holds whatever t2 is, and the
    # multiplier of E changes by 2**-10 t2. It has no end either way, nor have those of
    # D1 and D2, and that of Y has no upper end.
    #
    # The coefficients come from gradients that are 2**-30 apart, and those along Y are
    # known within 0.2% of themselves. The fall of the multiplier of E is 64 times
    # the quantity of the condition but for 0.1% of one rate: as far as the rates are
    # known it could be made of the condition, which would bound it at nothing, and
    # that is not known. A search that took the condition for the function gave a
    # lower end of 3, the multiplier itself.
    first = np.array([1.0, 1.0, 1.0])
    second = first + 2.0**-30 * np.array([1.0, 0.0, -1.0])
    rows = [first, second, first + 2.0**-6 * second, first + (2.0**-6 + 2.0**-16) * second]
    multipliers = np.array([3.0, 0.0, 2.0, 1.0])
    expansion = linear_corner(rows, multipliers, [True, False, True, True], [0.5, 0.5, 0.5])

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert _working_set(expansion).base.is_followed.tolist() == [True, True, False, False]
    assert math.isnan(ranges[0, 0])
    assert ranges[0, 1] == np.inf
    assert ranges[1:].tolist() == [[0.0, np.inf], [-np.inf, np.inf], [-np.inf, np.inf]]


def test_a_gradient_that_cannot_be_told_from_a_combination_has_the_ranges_of_its_rounding() -> None:
    # Three equalities with the gradients a = (1, 1, 1), b = (1, 1 + 2**-30, 1) and
    # a + b + (0, 0, 2**-36). The three are independent, and the multipliers 1, 2 and 3
    # are the only ones. The refinement follows the first two. The third is off
    # their sum by 2**-36 along the last variable, 2**15 roundings of its component
    # there, where the terms of the sum are known within 64 each: with the
    # coefficients that the solve finds it is not their combination. But those
    # coefficients come from gradients that differ by 2**-30 along one variable. The
    # sums along that variable and along another, whose terms come to twice the
    # component of the third gradient, are each known within 64 roundings, which
    # leaves each coefficient, of a half over the lengths, known within 4 * 64
    # roundings over 2**-30: 6e-5, which could close a gap of 2**-36. The third could
    # be a combination of gradients that are within their roundings of the first two.
    # It cannot be told, where taking the third for their sum left its multiplier
    # without an end, and the ranges are those of the program of balance, which takes
    # every gradient as it is and allows each pull 64 roundings of its terms. Those come
    # to 18 along each variable, but for 1e-8 of it: r = 64 * 2**-52 * 18. With the pulls
    # p0, p1 and p2, each within r, the third multiplier is off by (p2 - p0) * 2**36, the
    # second by (p1 - p0) * 2**30 less that, and the first by p0 less the second and twice
    # the third: at the most
    # 2 r * 2**36 = 9 / 256 for the third and the second, and r * (1 + 2**31) more for
    # the first.
    first = np.array([1.0, 1.0, 1.0])
    second = np.array([1.0, 1.0 + 2.0**-30, 1.0])
    third = first + second + np.array([0.0, 0.0, 2.0**-36])
    multipliers = np.array([1.0, 2.0, 3.0])
    expansion = linear_corner([first, second, third], multipliers, [True] * 3, [0.5] * 3)
    scaled = expansion.jacobian / np.linalg.norm(expansion.jacobian, axis=1)[:, None]
    combination = active_set._combination(scaled[:2], np.zeros((2, 3)), scaled[2], np.zeros(3))
    assert combination is not None

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert _working_set(expansion).base.is_followed.tolist() == [True, True, False]
    assert combination[2] is None
    assert_allclose(combination[1], 4.0 * 64.0 * 2.0**-52 / 2.0**-30, rtol=1e-3)
    allowed = 64.0 * 2.0**-52 * 18.0
    widths = np.array([9.0 / 256.0 + allowed * (1.0 + 2.0**31), 9.0 / 256.0, 9.0 / 256.0])
    assert_allclose(ranges[:, 1] - multipliers, widths, rtol=1e-7)
    assert_allclose(multipliers - ranges[:, 0], widths, rtol=1e-7)


@pytest.mark.parametrize(
    ("curvature", "off", "is_balanced"),
    [(0.0, 5.0e-6, True), (0.0, 7.0e-6, False), (20.0, 9.0e-6, True), (20.0, 1.1e-5, False)],
)
def test_ranges_need_multipliers_that_balance_the_gradient_as_far_as_the_point_is_known(
    curvature: float, off: float, is_balanced: bool
) -> None:
    # The margin u0 + u1 - 1 given twice, with the multipliers 1 and 2, which share
    # their sum: each goes from 0 to 3. Along each variable the gradient of the cost
    # is 3 and the terms of the balance come to 6, so that a part in a million of
    # them is 6e-6. With a cost that has no curvature that is all the multipliers may
    # leave of the gradient: 5e-6 along the first variable, and not 7e-6. With a
    # curvature of 20 a move of twice the tolerance on the point, 2e-7, changes the
    # gradient by 4e-6 more: they may leave 9e-6, and not 1.1e-5. Multipliers that
    # leave more are not those of the point, and nothing is known of the ranges.
    multipliers = np.array([1.0, 2.0])
    expansion = corner_of_linear_margins(
        [[1.0, 1.0], [1.0, 1.0]], multipliers, curvature=[curvature] * 2
    )
    expansion = replace(expansion, gradient=expansion.gradient + np.array([off, 0.0]))

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert POINT_TOLERANCE == 1.0e-7
    if is_balanced:
        assert_allclose(ranges, [[0.0, 3.0], [0.0, 3.0]], rtol=0.0, atol=1e-12)
    else:
        assert np.all(np.isnan(ranges))


@pytest.mark.parametrize(("pull", "is_held"), [(1.0, True), (-5.0e-6, True), (-7.0e-6, False)])
def test_ranges_need_multipliers_that_pull_no_variable_away_from_its_limit(
    pull: float, is_held: bool
) -> None:
    # The margin u0 + u1 + u2 - 1 given twice, with the multipliers 1 and 2, and the
    # third variable on its lower limit, onto which the cost pulls it by 1: each
    # multiplier goes from 0 to 3. With a gradient of the cost that leaves a pull
    # near nothing instead, the terms of the pull come to 3 + 3 = 6, of which a part
    # in a million is 6e-6. A pull of -5e-6, away from the limit, is within that of
    # none. With a pull of -7e-6 the multipliers are not those of a point that the
    # limit holds, and nothing is known of the ranges.
    multipliers = np.array([1.0, 2.0])
    held = corner_of_linear_margins(
        [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        multipliers,
        pull=[0.0, 0.0, 1.0],
        curvature=[0.0] * 3,
    )
    expansion = replace(held, gradient=held.gradient + np.array([0.0, 0.0, pull - 1.0]))

    ranges = _multiplier_ranges(expansion, multipliers, _working_set(held)).ends

    assert _working_set(held).is_free.tolist() == [True, True, False]
    if is_held:
        assert_allclose(ranges, [[0.0, 3.0], [0.0, 3.0]], rtol=0.0, atol=1e-12)
    else:
        assert np.all(np.isnan(ranges))


@pytest.mark.parametrize(("off", "is_balanced"), [(3.3e-5, True), (3.9e-5, False)])
def test_the_second_derivatives_of_a_constraint_count_with_its_multiplier_in_the_balance(
    off: float, is_balanced: bool
) -> None:
    # The margin (u0 - 1/2) - 25 (u0 - 1/2)**2 + (u1 - 1/2) given twice, with the
    # multipliers 1 and 2 and a linear cost: each goes from 0 to 3. Along the first
    # variable the terms of the balance come to 6, of which a part in a million is
    # 6e-6, and the second derivative of each margin is 50: with multipliers that add
    # up to 3 in magnitude, a move of twice the tolerance on the point, 2e-7, changes
    # the pull by 3 * 50 * 2e-7 = 3e-5. The multipliers may leave 3.3e-5 of the gradient
    # there, and not 3.9e-5.
    centre = jnp.array([0.5, 0.5])

    def margin(point: jax.Array) -> jax.Array:
        step = point - centre
        return step[0] - 25.0 * step[0] ** 2 + step[1]

    problem = scaled_problem(
        2, lambda point: 3.0 * (point[0] + point[1]), [margin, margin], [False, False]
    )
    expansion = _expand(problem, np.array([0.5, 0.5]), 1.0)
    expansion = replace(expansion, gradient=expansion.gradient + np.array([off, 0.0]))
    multipliers = np.array([1.0, 2.0])

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert expansion.margins_hessian[:, 0, 0].tolist() == [-50.0, -50.0]
    if is_balanced:
        assert_allclose(ranges, [[0.0, 3.0], [0.0, 3.0]], rtol=0.0, atol=1e-9)
    else:
        assert np.all(np.isnan(ranges))


@pytest.mark.parametrize(("pull", "is_held"), [(-1.0e-3, True), (-1.9e-3, True), (-2.1e-3, False)])
def test_a_limit_that_the_refinement_takes_as_held_is_held_for_the_ranges(
    pull: float, is_held: bool
) -> None:
    # The cost K (u0 - a)**2 / 2 + s u1 with K of 1e4, the margin u0 + u1 - 1/2 given
    # twice, and the point (1/2, 0), with a = 1/2 - 1 / K. The gradient of the cost
    # there is (1, s): the multipliers add up to 1, each from 0 to 1, and the pull on
    # the limit of the second variable is s - 1. A move of the point by the tolerance,
    # 1e-7, changes the first component of the gradient by K times that, 1e-3, and the
    # multipliers and the pull with it: the refinement takes the limit as held where it
    # is pulled the wrong way by no more than twice that, and so do the ranges, which
    # allow 2e-6 more for the terms. With s - 1 of -1e-3 the minimum is 1e-7 from the
    # point, and through `refine` the ranges are those.
    stiffness = 1.0e4
    target = 0.5 - 1.0 / stiffness

    def problem_with(slope: float) -> ScaledProblem:
        return scaled_problem(
            2,
            lambda point: 0.5 * stiffness * (point[0] - target) ** 2 + slope * point[1],
            [lambda point: point[0] + point[1] - 0.5] * 2,
            [False, False],
        )

    held = _expand(problem_with(1.0 - 1.0e-3), np.array([0.5, 0.0]), 1.0)
    expansion = replace(held, gradient=np.array([held.gradient[0], 1.0 + pull]))
    multipliers = np.array([1.0, 0.0])

    ranges = _multiplier_ranges(expansion, multipliers, _working_set(held)).ends
    refined = refine(problem_with(1.0 - 1.0e-3), np.array([0.5, 0.0]), 1.0, 50)

    assert _working_set(held).is_free.tolist() == [True, False]
    assert_allclose(held.gradient, [1.0, 1.0 - 1.0e-3], rtol=1e-12)
    assert refined.converged
    assert_allclose(refined.multiplier_ranges, [[0.0, 1.0], [0.0, 1.0]], rtol=0.0, atol=1e-9)
    if is_held:
        assert_allclose(ranges, [[0.0, 1.0], [0.0, 1.0]], rtol=0.0, atol=1e-9)
    else:
        assert np.all(np.isnan(ranges))


def test_multipliers_found_without_a_gradient_need_not_balance_a_limit_to_rounding() -> None:
    # The two margins of
    # `test_ranges_beside_a_gradient_that_was_not_followed_need_multipliers_that_balance`
    # with a third variable on its lower limit, along which each gradient is 1 and
    # the cost pulls by 1. The multipliers 3 and 2 balance the two free variables to
    # the letter. A gradient of the cost that leaves a pull of -5e-6 on the limit,
    # where the terms come to 10 and a part in a million of them is 1e-5, is within
    # that of one that leaves none: what must hold to rounding is the balance along
    # the free variables, which says whether the gradient that was not followed has
    # a part in it.
    small = 2.0**-40
    multipliers = np.array([3.0, 2.0])
    held = corner_of_linear_margins(
        [[1.0, small, 1.0], [1.0, 3.0 * small, 1.0]],
        multipliers,
        pull=[0.0, 0.0, 1.0],
        curvature=[1.0, 0.0, 0.0],
    )
    expansion = replace(held, gradient=held.gradient + np.array([0.0, 0.0, -1.0 - 5.0e-6]))

    ranges = _multiplier_ranges(expansion, multipliers, _working_set(held)).ends

    assert int(np.sum(_working_set(held).base.is_followed)) == 1
    assert ranges.tolist() == [[3.0, 3.0], [2.0, 2.0]]


@pytest.mark.parametrize("first_multiplier", [-245760.0, -327680.0])
def test_multipliers_that_are_not_those_of_the_point_have_the_ranges_of_the_program(
    first_multiplier: float,
) -> None:
    # Two equalities with the gradients (2**-51, 2**15) and (3 * 2**-23, 2**43) and an
    # inequality with (-2**-10, -2**56), in two variables whose units are 2**66 apart,
    # the second on its upper limit. The gradient of the cost is
    # (-5 * 2**-35, -15 * 2**29). With the first multiplier alone the balance along
    # the first variable asks for -5 * 2**-35 / 2**-51 = -327,680, which leaves a pull
    # of -15 * 2**29 + 327,680 * 2**15 = 5 * 2**29 on the second variable, away from
    # its upper limit, which then does not hold it. With -245,760, which the
    # refinement returned for this point when it was found, that pull is nothing and
    # the first variable keeps 5 * 2**-37 of a gradient whose terms come to
    # 35 * 2**-37, a seventh. Neither is a set of multipliers of the point, and the
    # ranges are those of the program of balance, whichever of the two is given. This is
    # the first case of issue 66, and `BALANCED_CASES` has how its ends follow: the first
    # multiplier is at least -204800, the second at most -5 * 2**-15, and the third is not
    # below zero. The multipliers reported are those of the program that are nearest to
    # the ones given. Both are below -204800, which the first multiplier has only with the
    # second at -5 * 2**-15 and the third at 0: those three are the nearest to either.
    rows = [[2.0**-51, 2.0**15], [3.0 * 2.0**-23, 2.0**43], [-(2.0**-10), -(2.0**56)]]
    multipliers = np.array([first_multiplier, 0.0, 0.0])
    expansion = linear_corner(rows, multipliers, [True, True, False], [0.5, 1.0])
    expansion = replace(expansion, gradient=np.array([-5.0 * 2.0**-35, -15.0 * 2.0**29]))
    pull = expansion.gradient - multipliers @ expansion.jacobian

    reported, ranges = _multiplier_ranges(expansion, multipliers)

    assert _working_set(expansion).is_free.tolist() == [True, False]
    if first_multiplier == -327680.0:
        assert pull.tolist() == [0.0, 5.0 * 2.0**29]
    else:
        assert pull.tolist() == [-5.0 * 2.0**-37, 0.0]
    assert_allclose(ranges[:, 0], [-204800.0, -np.inf, 0.0], rtol=1e-12)
    assert_allclose(ranges[:, 1], [np.inf, -5.0 * 2.0**-15, np.inf], rtol=1e-12)
    assert_allclose(reported, [-204800.0, -5.0 * 2.0**-15, 0.0], rtol=1e-12, atol=1e-12)
    # The lower end of the third is zero, as a float without a sign.
    assert str(ranges[2, 0]) == "0.0"


@pytest.mark.parametrize(
    ("last_places", "expected"),
    [
        (3, [[0.0, 3.0], [0.0, 3.0]]),
        (5, None),
        (192, None),
        (384, [[1.0, 3.0], [0.0, 2.0]]),
    ],
)
def test_a_pull_that_changes_by_a_rounding_of_its_terms_to_the_letter(
    last_places: int, expected: list[list[float]] | None
) -> None:
    # Two margins with the gradients (1, 1, 2) and (1, 1, 2 + k last places), and the
    # multipliers 1 and 2. The third variable is on its lower limit, and the cost does
    # not pull it: along the first two variables the second gradient is the first to
    # the letter, so that a rise t of its multiplier lowers the first by t, and the
    # pull on the limit falls by k last places times t, where it may not fall at all.
    # In exact arithmetic the second multiplier cannot rise for any k: the ranges are
    # 1 to 3 and 0 to 2.
    #
    # The terms of that change come to 4, and are known within 64 roundings of
    # themselves, 256 roundings of 1. The coefficient 1 is known within 128 roundings,
    # which times the component 2 of the first gradient is 256 more: the doubt of the
    # change is 512 roundings, and k last places of 2 are 2 k of them. With k of 384
    # the change is known and the ranges are those. With k of 192 and of 5 it is
    # within its doubt, and whether the limit holds the multipliers is not known. With
    # k of 3 it is no more than a 64th of the doubt, 8 roundings, which one rounding of
    # each term could make of nothing: it counts as nothing, and the two multipliers
    # share their sum, each from 0 to 3. Section 13.6 of `docs/validation.md` says
    # what that rule costs and what it saves.
    rows = [[1.0, 1.0, 2.0], [1.0, 1.0, 2.0 + last_places * 2.0**-51]]
    multipliers = np.array([1.0, 2.0])
    expansion = linear_corner(rows, multipliers, [False, False], [0.5, 0.5, 0.0])

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert _working_set(expansion).is_free.tolist() == [True, True, False]
    if expected is None:
        assert np.all(np.isnan(ranges))
    else:
        assert_allclose(ranges, expected, rtol=0.0, atol=1e-14)


def weakly_held_minimum(multiplier: float, bend: float) -> tuple[ScaledProblem, np.ndarray]:
    """A point that a curved inequality holds with a small multiplier, and its problem.

    With ``u`` and ``v`` the variables less 1/2, minimize ``m v + v**2 / 2 + u v / 10``
    subject to ``v >= k u**2 / 2``, with ``m`` the multiplier and ``k`` the bend, from
    ``u = v = 0``. There the gradient of the cost, ``(0, m)``, is ``m`` times that of the
    margin.
    """

    def cost(point: jax.Array) -> jax.Array:
        u, v = point - 0.5
        return multiplier * v + 0.5 * v**2 + 0.1 * u * v

    def margin(point: jax.Array) -> jax.Array:
        return point[1] - 0.5 - 0.5 * bend * (point[0] - 0.5) ** 2

    return scaled_problem(2, cost, [margin], [False]), np.array([0.5, 0.5])


@pytest.mark.parametrize("multiplier", [1.0e-7, 2.5e-8, 1.0e-9])
def test_a_minimum_that_a_bound_holds_weakly_is_verified(multiplier: float) -> None:
    # For a given u the cost rises with v wherever m + v + u / 10 > 0. At the smallest v
    # allowed, k u**2 / 2, that is at least m - 1 / (200 k), which is positive for
    # k m > 1/200, so the least cost for a given u is that on the constraint,
    # u**2 (k m / 2 + k u / 20 + k**2 u**2 / 8). The bracket has no root where
    # k m > 1/100: the start is then the only minimum, and no point is as low.
    #
    # The multiplier m is not clearly positive: a move of 1e-7 changes it by up to
    # 1.1e-7, the sum of the second derivatives of v with v and with u, and twice that is
    # asked. Released, the model has the second derivatives 0, 1/10 and 1, with the
    # determinant -1/100: it has a way down, which is tried and refused. With m kept, the
    # Lagrangian has k m in the place of the 0, and the determinant k m - 1/100.
    bend = 2.0e-2 / multiplier
    problem, start = weakly_held_minimum(multiplier, bend)

    result = refine(problem, start, 1.0, 10)

    assert multiplier < 2.2 * POINT_TOLERANCE
    assert result.converged
    assert result.message == MESSAGE_VERIFIED
    assert result.step_count == 0
    assert_allclose(result.point, start, rtol=0.0, atol=0.0)
    assert_allclose(result.multipliers, [multiplier], rtol=1e-9)
    assert_allclose(result.multiplier_ranges, [[multiplier, multiplier]], rtol=1e-9)


@pytest.mark.parametrize("has_clear_holds", [False, True])
@pytest.mark.parametrize(("share", "is_verified"), [(0.9, False), (3.0, True)])
def test_a_saddle_on_a_weakly_held_bound_is_not_verified(
    share: float, is_verified: bool, has_clear_holds: bool
) -> None:
    # With u, v and w the variables less 1/2, minimize
    # m v + (v + w)**2 / 2 - c u**2 / 2 + h u (v + w) subject to v >= k u**2 / 2, from
    # u = v = w = 0, where the gradient of the cost is m times that of the margin. For a
    # given u and v the cost is least at v + w = -h u, where it is
    # m v - (c + h**2) u**2 / 2, and v is then least on the constraint: the cost is
    # (m k - c - h**2) u**2 / 2. With c = 1e-6, h**2 = 1e-8 and m k = c times the share,
    # the start is a saddle for the share 0.9 and the minimum for 3.
    #
    # The multiplier m = 1e-7 is not clearly positive, and the model with the constraint
    # released is the same for both shares, with a way down. It is tried and refused in
    # both: a straight move meets the constraint, and the way back to it raises v and
    # leaves w. What tells the two apart is the curvature of the Lagrangian with m kept.
    # Below zero, it is so by less than a move of 1e-7 could change it by through m, and
    # the model with the constraint held counts it as none.
    #
    # Two more variables change nothing of this: one that its upper limit holds, with a
    # pull of 1, and one that four copies of an equality hold, i q = i / 2 for i from 1 to
    # 4, with multipliers for which the sum of i m_i is -1.
    multiplier, level, coupling = 1.0e-7, 1.0e-6, 1.0e-4
    bend = share * level / multiplier

    def cost(point: jax.Array) -> jax.Array:
        u, v, w = point[:3] - 0.5
        along = 0.5 * (v + w) ** 2 - 0.5 * level * u**2 + coupling * u * (v + w)
        return multiplier * v + along - jnp.sum(point[3:] - jnp.array([1.0, 0.5])[: point.size - 3])

    def copy_of_the_equality(factor: float) -> ScalarFunction:
        return lambda point: factor * (point[4] - 0.5)

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 - 0.5 * bend * (point[0] - 0.5) ** 2
    ]
    start = np.array([0.5, 0.5, 0.5])
    copies = np.arange(1.0, 5.0) if has_clear_holds else np.zeros(0)
    if has_clear_holds:
        margins += [copy_of_the_equality(factor) for factor in copies]
        start = np.array([0.5, 0.5, 0.5, 1.0, 0.5])
    is_equality = [False] + [True] * copies.size
    problem = scaled_problem(start.size, cost, margins, is_equality)

    result = refine(problem, start, 1.0, 10)

    assert (multiplier * bend > level + coupling**2) == is_verified
    u, v = 0.1, 0.5 * bend * 0.1**2
    beside = start.copy()
    beside[:3] += [u, v, -v - coupling * u]
    assert (float(cost(jnp.asarray(beside)) - cost(jnp.asarray(start))) > 0.0) == is_verified
    assert result.converged == is_verified
    assert result.message == (MESSAGE_VERIFIED if is_verified else MESSAGE_NO_DECREASE)
    if is_verified:
        assert_allclose(result.multipliers[0], multiplier, rtol=1e-9)
        assert_allclose(copies @ result.multipliers[1:] + has_clear_holds, 0.0, atol=1e-12)


@pytest.mark.parametrize("has_limit", [False, True])
def test_a_point_with_lower_ground_past_a_weakly_held_bound_is_left_for_it(
    has_limit: bool,
) -> None:
    # With a, b and v the variables less 1/2, minimize
    # m v + v**2 / 2 - a v + b v / 100 + 1e-6 (a**2 + b**2) / 2 over
    # v >= k (a - b)**2 / 2, with m = 1e-7 and k = 1e6, from a = b = v = 0. On the
    # constraint the start is a strict minimum: with v = 0 to first order the cost has
    # the curvatures 1e-6 and 1e-6 + 2 k m along a = b and across it. But along a = b = t
    # the constraint asks only for v >= 0, and the cost is least at v = 0.99 t - m, where
    # it is -(0.99 t - m)**2 / 2 + 1e-6 t**2: lower than at the start from a little past
    # t = m / 0.99, or 1.01e-7, on. At t = 3e-7 it is lower by 1.9e-14, ten times the
    # rounding error of the cost. The moves that are tried go along directions in which b
    # leads, which meet the constraint, and none of them is taken: the test does not pass,
    # for a way that was refused. The search is made beside such a point as well. It finds
    # the lower ground, and the refinement follows it down to the minimum.
    #
    # That is where a meets its upper limit, a = 1/2, with the constraint met. With
    # d = a - b, v above its floor by k d**2 / 2 and l the multiplier of the constraint:
    # m + v - a + b / 100 = l along v, and v / 100 + 1e-6 b = l k d along b. The three are
    # solved below by putting each into the next, from d = 1e-3.
    #
    # Where the limit v >= 0 holds the point as weakly as the constraint did, and the
    # constraint starts 1e-6 below it, the same point is lower, and the minimum is where v
    # is that much less.
    multiplier, bend = 1.0e-7, 1.0e6
    depth = 1.0e-6 if has_limit else 0.0
    base = 0.0 if has_limit else 0.5

    def cost(point: jax.Array) -> jax.Array:
        a, b, v = point[0] - 0.5, point[1] - 0.5, point[2] - base
        flat = 0.5e-6 * (a**2 + b**2)
        return multiplier * v + 0.5 * v**2 - a * v + 0.01 * b * v + flat

    def margin(point: jax.Array) -> jax.Array:
        return point[2] - base + depth - 0.5 * bend * (point[0] - point[1]) ** 2

    problem = scaled_problem(3, cost, [margin], [False])
    start = np.array([0.5, 0.5, base])
    beside = start + np.array([3.0e-7, 3.0e-7, 0.99 * 3.0e-7 - multiplier])

    result = refine(problem, start, 1.0, 10)

    assert float(margin(jnp.asarray(beside))) > 0.0
    fall = float(cost(jnp.asarray(start)) - cost(jnp.asarray(beside)))
    assert_allclose(fall, 0.5 * (0.99 * 3.0e-7 - 1.0e-7) ** 2 - 9.0e-20, rtol=1e-2)
    gap, level, held_by = 1.0e-3, 0.5, 0.0
    for _ in range(60):
        level = 0.5 - 0.01 * (0.5 - gap) - multiplier + held_by
        gap = math.sqrt(2.0 * (level + depth) / bend)
        held_by = (0.01 * level + 1.0e-6 * (0.5 - gap)) / (bend * gap)
    assert result.converged
    # A converged result is within the tolerance on a step of the minimum, and over that
    # distance the multiplier changes by 1e-7 / d of itself, which is 1e-4.
    assert_allclose(result.point, [1.0, 1.0 - gap, base + level], rtol=0.0, atol=POINT_TOLERANCE)
    assert_allclose(result.multipliers, [held_by], rtol=1e-3)
    assert float(cost(jnp.asarray(result.point))) < -0.12


def test_a_bound_that_holds_clearly_only_beside_another_is_released_with_it() -> None:
    # With u, v and w the variables less 1/2, minimize
    # (m - e) v + m w + v**2 / 2 + h u w over v >= h u w / e and v + w >= k u**2 / 2, with
    # m = e = 5e-8, h = 1/4 and k m = 0.6, from u = v = w = 0. The multipliers are -e and
    # m. With both, the second derivative of the Lagrangian with u and w is
    # h - e h / e = 0: no move changes m, which counts as clearly positive, and only the
    # first constraint is one that may be released. Without it m may change by h times
    # half a move of u, and more by a move of v. Along w at u = -3e-7 and v = 0, which
    # the first constraint allows, the cost is (m - 3e-7 h) w = -2.5e-8 w: at w = 1/10 it
    # is lower by 2.5e-9.
    #
    # Kept on the second constraint the Lagrangian curves upward: along u and along
    # w = -v it has the second derivatives k times the multiplier, which is m or a little
    # more, and 1, with -1/4 between them, so that their determinant is 0.5375 or more.
    multiplier, coupling = 5.0e-8, 0.25

    def cost(point: jax.Array) -> jax.Array:
        u, v, w = point - 0.5
        return multiplier * w + 0.5 * v**2 + coupling * u * w

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 - coupling / multiplier * (point[0] - 0.5) * (point[2] - 0.5),
        lambda point: point[1] + point[2] - 1.0 - 0.5 * (0.6 / multiplier) * (point[0] - 0.5) ** 2,
    ]
    start = np.full(3, 0.5)
    expansion = _expand(scaled_problem(3, cost, margins, [False, False]), start, 1.0)
    working = _working_set(expansion)

    (candidate,) = _release(expansion, working, 1).candidates

    beside = jnp.asarray(start + np.array([-3.0e-7, 0.0, 0.1]))
    assert all(float(margin(beside)) >= 0.0 for margin in margins)
    assert_allclose(float(cost(beside) - cost(jnp.asarray(start))), -2.5e-9, rtol=1e-6)
    assert working.member_constraints.tolist() == [0]
    assert candidate.weakly_held == 0
    assert candidate.is_active.tolist() == [False, True]
    assert candidate.multipliers[0] == 0.0
    assert multiplier <= candidate.multipliers[1] <= 1.5 * multiplier
    solution = _solve(expansion, candidate.is_free, candidate.is_active)
    _, _, tangent = _open_directions(expansion, working.limit_sign, candidate, solution)
    assert tangent.shape == (3, 3)
    assert _multipliers_once_held(expansion, working.limit_sign, candidate) is None


@pytest.mark.parametrize(("rate", "room"), [(1.0e-3, 1.0e-7), (1.0e-6, 1.0e-10)])
def test_a_weak_bound_that_is_not_met_within_tolerance_holds_nothing(
    rate: float, room: float
) -> None:
    # With t and v the first two variables less 1/2 and w the third, on its lower limit,
    # minimize s v + h v**2 / 2 + t v / 1000 + w + v w over w + d v + e >= K t**2 / 2, from
    # t = v = w = 0, with s = 1.5e-7, h = 1e-4 and K = 1e5. The constraint counts as met,
    # since w could close its room e by a move of no more than 1e-7. But the limit clearly
    # holds w, and along v the room is e / d = 1e-4. With the multiplier s / d the
    # gradient balances and the Lagrangian curves upward, its second derivatives being
    # K s / d or 15 and more, 1e-4 and 1e-3 between them. Yet along v < 0 the cost falls
    # from the start on, to -1.31e-11 at v = -9e-5.
    slope, level, bend = 1.5e-7, 1.0e-4, 1.0e5

    def cost(point: jax.Array) -> jax.Array:
        t, v, w = point[0] - 0.5, point[1] - 0.5, point[2]
        return slope * v + 0.5 * level * v**2 + 1.0e-3 * t * v + w + v * w

    def margin(point: jax.Array) -> jax.Array:
        return point[2] + rate * (point[1] - 0.5) + room - 0.5 * bend * (point[0] - 0.5) ** 2

    start = np.array([0.5, 0.5, 0.0])
    beside = jnp.asarray(start + np.array([0.0, -9.0e-5, 0.0]))

    result = refine(scaled_problem(3, cost, [margin], [False]), start, 1.0, 1)

    assert float(margin(beside)) > 0.0
    assert_allclose(float(cost(beside) - cost(jnp.asarray(start))), -1.3095e-11, rtol=1e-6)
    assert not result.converged


def test_a_point_that_is_proven_is_within_tolerance_of_the_one_given() -> None:
    # To the variables of `weakly_held_minimum`, with k m = 1/50 for which the start is
    # the minimum, come z, the third less 1/2, and q, on its lower limit, with the cost
    # s z + h z**2 / 2 + q + z q, s = 1.5e-7 and h = 1e-4, and the constraint
    # q + z / 1000 + 1e-7 >= 0. The minimum along z is where that constraint is met, at
    # z = -1e-4, with the multiplier 1000 (s - 1e-4 h) = 1.4e-4 and the pull 1 - 2.4e-4 on
    # the limit of q. The start is 1e-4 from it, and 1.45e-11 higher.
    multiplier, slope, level = 1.0e-7, 1.5e-7, 1.0e-4

    def cost(point: jax.Array) -> jax.Array:
        u, v, z, q = point - jnp.array([0.5, 0.5, 0.5, 0.0])
        held = multiplier * v + 0.5 * v**2 + 0.1 * u * v
        return held + slope * z + 0.5 * level * z**2 + q + z * q

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 - 0.5 * (2.0e-2 / multiplier) * (point[0] - 0.5) ** 2,
        lambda point: point[3] + 1.0e-3 * (point[2] - 0.5) + 1.0e-7,
    ]
    problem = scaled_problem(4, cost, margins, [False, False])
    start = np.array([0.5, 0.5, 0.5, 0.0])
    minimum = np.array([0.5, 0.5, 0.5 - 1.0e-4, 0.0])

    result = refine(problem, start, 1.0, 1)
    at_the_minimum = refine(problem, minimum, 1.0, 1)

    fall = float(cost(jnp.asarray(start)) - cost(jnp.asarray(minimum)))
    assert_allclose(fall, 1.45e-11, rtol=1e-4)
    assert not result.converged
    assert at_the_minimum.converged
    assert_allclose(at_the_minimum.multipliers, [multiplier, 1.4e-4], rtol=1e-6)


@pytest.mark.parametrize("offset", [(8.0e-8, -3.0e-8), (5.0e-8, 2.0e-8), (3.0e-8, 1.0e-8)])
def test_the_multipliers_of_a_proof_are_those_of_the_minimum_beside_the_point(
    offset: tuple[float, float],
) -> None:
    # The problem of `weakly_held_minimum` with m = 1e-7 and k m = 1/5, whose only minimum
    # is at u = v = 0, from beside it. There the constraint is off by up to 4e-8 and the
    # multiplier that balances the gradient is up to a third from m, the constraint being
    # bent by k u = 0.16 at u = 8e-8.
    multiplier = 1.0e-7
    problem, minimum = weakly_held_minimum(multiplier, 2.0e6)
    expansion = _expand(problem, minimum + np.array(offset), 1.0)
    working = _working_set(expansion)
    (candidate,) = _release(expansion, working, 0).candidates

    held = _held_point(expansion, candidate)
    multipliers = _multipliers_once_held(expansion, working.limit_sign, candidate)

    assert abs(candidate.multipliers[0] - multiplier) > 0.05 * multiplier
    assert held is not None
    assert_allclose(held[0].point, minimum, rtol=0.0, atol=1e-11)
    assert multipliers is not None
    assert_allclose(multipliers, [multiplier], rtol=1e-6)


def test_the_model_of_a_proof_is_taken_to_its_point_in_one_move() -> None:
    # It takes several steps to settle. Adding them up one by one would round its gradients
    # as often, where the count of their errors has one move in it.
    problem, minimum = weakly_held_minimum(1.0e-7, 2.0e6)
    expansion = _expand(problem, minimum + np.array([8.0e-8, -3.0e-8]), 1.0)
    (candidate,) = _release(expansion, _working_set(expansion), 0).candidates

    held = _held_point(expansion, candidate)

    assert held is not None
    move = held[0].point - expansion.point
    np.testing.assert_array_equal(held[0].gradient, expansion.gradient + expansion.hessian @ move)
    np.testing.assert_array_equal(
        held[0].jacobian, expansion.jacobian + expansion.margins_hessian @ move
    )


@pytest.mark.parametrize("pull", [0.0, -1.0e-17, -1.0e-12])
def test_a_limit_that_pulls_the_wrong_way_at_the_point_of_a_proof_proves_nothing(
    pull: float,
) -> None:
    # `weakly_held_minimum` beside p >= 0 on its limit, with the cost 1 + pull p. The sign
    # decides, however small the fall along p is. `_release` offers no such working set, but
    # the way to the point of the proof can turn the sign of a pull.
    multiplier = 1.0e-7

    def cost(point: jax.Array) -> jax.Array:
        u, v = point[:2] - 0.5
        return 1.0 + pull * point[2] + multiplier * v + 0.5 * v**2 + 0.1 * u * v

    def margin(point: jax.Array) -> jax.Array:
        return point[1] - 0.5 - 0.5 * 2.0e5 * (point[0] - 0.5) ** 2

    expansion = _expand(scaled_problem(3, cost, [margin], [False]), np.array([0.5, 0.5, 0.0]), 1.0)
    is_free = np.array([True, True, False])
    candidate = _Candidate(0, 1, np.array([multiplier]), is_free, np.array([True]))

    multipliers = _multipliers_once_held(expansion, np.where(is_free, -1.0, 1.0), candidate)

    assert (multipliers is None) == (pull < 0.0)


@pytest.mark.parametrize("size", [1.0, 1.0e2, 1.0e4, 1.0e6, 1.0e8])
def test_the_rounding_of_a_margin_hides_no_fall_of_the_cost(size: float) -> None:
    # `weakly_held_minimum` beside two more parts. t >= size (3 - 1.3 p1 - 1.7 p2), with p1
    # and p2 on their upper limits, holds the cost t with the multiplier 1 and has a margin
    # with terms of 6 times the size. And b has the curvature -c beside e a b + a q, with q
    # >= 0 that holds the cost q and e = 1e-8 sqrt(c), so that the refinement alone does not
    # see c. Moving b by 1/2 lowers the cost by c / 8 = 2.5e-12 and changes no margin. 64
    # rounding errors of the cost are 2e-14, and from a size of 1e4 on the rounding of the
    # margin of t can be more than 2.5e-12.
    multiplier, curvature = 1.0e-7, 2.0e-11
    coupling = 1.0e-8 * np.sqrt(curvature)

    def cost(point: jax.Array) -> jax.Array:
        u, v, a, b, q, t = point[:6] - 0.5
        weak = multiplier * v + 0.5 * v**2 + 0.1 * u * v
        return jnp.asarray(weak - 0.5 * curvature * b**2 + coupling * a * b + a * q + q + t)

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 - 0.5 * 2.0e5 * (point[0] - 0.5) ** 2,
        lambda point: point[4] - 0.5,
        lambda point: point[5] - 0.5 + size * (1.3 * point[6] + 1.7 * point[7] - 3.0),
    ]
    problem = scaled_problem(8, cost, margins, [False] * 3)
    start = np.array([0.5] * 6 + [1.0] * 2)
    lower = start.copy()
    lower[3] = 0.0

    result = refine(problem, start, 1.0, 10)

    margins_at_both = [problem.margins(jnp.asarray(point)) for point in (lower, start)]
    np.testing.assert_array_equal(margins_at_both[0], margins_at_both[1])
    assert float(cost(jnp.asarray(lower))) < float(cost(jnp.asarray(start))) - 2.4e-12
    assert not (result.converged and abs(float(result.point[3]) - 0.5) < 0.1)


def test_a_curvature_that_the_room_of_a_weak_bound_lends_is_not_counted() -> None:
    # With u and v the variables less 1/2, minimize m v + v**2 / 2 - c u**2 / 2 over
    # v >= k u**2 / 2, with m = 1e-7, c = 1e-3 and k m = 0.95 c, from u = 0 and v = 2e-8.
    # The gradient of the cost there, m + 2e-8 along v, asks for a multiplier that is a
    # fifth larger than m, with which the Lagrangian curves upward along u, as
    # 1.2 * 0.95 - 1 is above zero. On the constraint it does not: u = v = 0 is a saddle.
    multiplier, level, room = 1.0e-7, 1.0e-3, 2.0e-8
    bend = 0.95 * level / multiplier

    def cost(point: jax.Array) -> jax.Array:
        u, v = point - 0.5
        return multiplier * v + 0.5 * v**2 - 0.5 * level * u**2

    def margin(point: jax.Array) -> jax.Array:
        return point[1] - 0.5 - 0.5 * bend * (point[0] - 0.5) ** 2

    problem = scaled_problem(2, cost, [margin], [False])
    expansion = _expand(problem, np.array([0.5, 0.5 + room]), 1.0)
    working = _working_set(expansion)
    (candidate,) = _release(expansion, working, 0).candidates

    held = _held_point(expansion, candidate)

    assert_allclose(candidate.multipliers, [multiplier + room], rtol=1e-6)
    assert held is not None
    assert_allclose(held[1].multipliers, [multiplier], rtol=1e-6)
    assert _multipliers_once_held(expansion, working.limit_sign, candidate) is None


def test_a_point_that_the_model_does_not_settle_on_proves_nothing() -> None:
    # With u and v the variables less 1/2, minimize m v + v**2 / 2 + u v over
    # v >= k u**2 / 2, with m = 1e-7 and k m = 1/2, from beside u = v = 0. A move of 1e-7
    # turns the gradient of the constraint by 1/2 there, so that Newton's method wanders
    # first: its sixth step is still 8e-9 long.
    multiplier, bend = 1.0e-7, 5.0e6

    def cost(point: jax.Array) -> jax.Array:
        u, v = point - 0.5
        return multiplier * v + 0.5 * v**2 + u * v

    def margin(point: jax.Array) -> jax.Array:
        return point[1] - 0.5 - 0.5 * bend * (point[0] - 0.5) ** 2

    problem = scaled_problem(2, cost, [margin], [False])
    expansion = _expand(problem, np.array([0.5 + 2.5e-8, 0.5 + 4.0e-8]), 1.0)
    (candidate,) = _release(expansion, _working_set(expansion), 0).candidates

    assert _held_point(expansion, candidate) is None


@pytest.mark.parametrize(
    ("slope", "past_the_bound"),
    [
        # A move of q by 1e-7 would cancel the slope, which the refinement takes for none.
        (9.0e-8, 0.0),
        # It would where the start is, 5e-8 past the constraint and within tolerance of it:
        # the slope there is 9e-8. On the constraint it is 1.4e-7, which counts as a slope.
        (1.4e-7, 5.0e-8),
        # The same, closer and closer to a move of 1e-7.
        (1.05e-7, 1.0e-8),
        (1.01e-7, 2.0e-9),
        (1.0001e-7, 1.0e-10),
    ],
)
def test_a_slope_along_a_level_direction_is_followed_beside_a_weak_bound(
    slope: float, past_the_bound: float
) -> None:
    # To the variables of `weakly_held_minimum`, with k m = 1/50 for which the start is
    # the minimum, come z and q, the last two less 1/2, with the constraint q >= 0, which
    # clearly holds q, and the cost s z + q + z q. On the constraint it falls along z at the
    # rate s as far as the limit of z, by s / 2. From a start past the constraint, where
    # the cost is lower by as much as q is below zero, that is still a fall.
    #
    # The test does not pass at the start, for a way of the model with the weak bound
    # released that is refused. The search is made beside such a point as well, and
    # follows the slope to the limit of z. That is the minimum: the slope s holds z on its
    # limit, and q >= 0 holds q with the multiplier 1 + z, which is 1/2 there.
    multiplier = 1.0e-7

    def cost(point: jax.Array) -> jax.Array:
        u, v, z, q = point - 0.5
        return multiplier * v + 0.5 * v**2 + 0.1 * u * v + slope * z + q + z * q

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 - 0.5 * (2.0e-2 / multiplier) * (point[0] - 0.5) ** 2,
        lambda point: point[3] - 0.5,
    ]
    start = np.array([0.5, 0.5, 0.5, 0.5 - past_the_bound])

    result = refine(scaled_problem(4, cost, margins, [False, False]), start, 1.0, 10)

    fall = float(cost(jnp.asarray(start)) - cost(jnp.array([0.5, 0.5, 0.0, 0.5])))
    assert_allclose(fall, 0.5 * slope - past_the_bound, rtol=1e-6)
    assert result.converged
    assert result.point[2] == 0.0
    assert_allclose(result.point, [0.5, 0.5, 0.0, 0.5], rtol=0.0, atol=POINT_TOLERANCE)
    assert_allclose(result.multipliers, [multiplier, 0.5], rtol=1e-6)


@pytest.mark.parametrize(
    ("curvature", "slope", "coupling", "level_curvature", "stiffness", "is_minimum"),
    [
        (1.0, 0.0, 1e-9, 0.0, 0.0, True),
        # Saddles, and a point beside a minimum. The coupling to a, which is level, hides the
        # curvature and the slope along b from a test that scales every direction: it makes a
        # unit of a 1e9 of b, and the rounding error of what couples a to q is then larger.
        (-1.0, 0.0, 1e-9, 0.0, 0.0, False),
        (1.0, 5e-8, 1e-9, 0.0, 0.0, False),
        # Saddles that a much stiffer variable hides as well from a test that does not scale.
        (-1e-6, 0.0, 1e-12, 0.0, 1e8, False),
        (-1e-4, 0.0, 1e-11, 0.0, 1e10, False),
        (-1e-3, 0.0, 1e-10, 0.0, 1e12, False),
        (-1.0, 0.0, 1e-9, 0.0, 1e16, False),
        (1.0, 0.0, 1e-9, 0.0, 1e16, True),
        # The fall across the limits, at most half of the curvature, is above the rounding
        # error of the cost, 1e-14, and below it.
        (-1e-12, 0.0, 0.0, 1.0, 0.0, False),
        (-1e-15, 0.0, 0.0, 1.0, 0.0, True),
    ],
)
def test_a_proof_sees_every_curvature_and_slope_beside_a_weak_bound(
    curvature: float,
    slope: float,
    coupling: float,
    level_curvature: float,
    stiffness: float,
    is_minimum: bool,
) -> None:
    # To the variables of `weakly_held_minimum`, with k m = 1/50 for which u = v = 0 is the
    # minimum, come a, b and q less 1/2 and w, which is on its limit 0. The constraint
    # q >= 0 clearly holds q, and the cost is q + a q + s b + c b**2 / 2 + e a b +
    # d a**2 / 2 + W w**2 / 2. Along b it has the slope s and the curvature c. The curvature
    # of the whole along a and b is below zero for c > 0 as well, by e**2 = 1e-18, which is
    # below the rounding error of c.
    multiplier = 1.0e-7

    def cost(point: jax.Array) -> jax.Array:
        u, v, a, b, q = point[:5] - 0.5
        of_the_others = slope * b + 0.5 * curvature * b**2 + coupling * a * b
        of_the_others += 0.5 * level_curvature * a**2 + q + a * q
        of_the_others += 0.5 * stiffness * point[5] ** 2
        return multiplier * v + 0.5 * v**2 + 0.1 * u * v + of_the_others

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 - 0.5 * (2.0e-2 / multiplier) * (point[0] - 0.5) ** 2,
        lambda point: point[4] - 0.5,
    ]
    problem = scaled_problem(6, cost, margins, [False, False])
    expansion = _expand(problem, np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.0]), 1.0)
    working = _working_set(expansion)
    candidate = _Candidate(0, 1, working.base.multipliers, working.is_free, working.is_active)

    multipliers = _multipliers_once_held(expansion, working.limit_sign, candidate)

    if is_minimum:
        assert multipliers is not None
        assert_allclose(multipliers, [multiplier, 1.0], rtol=1e-6)
    else:
        assert multipliers is None


@pytest.mark.parametrize(
    ("cost", "margins", "lower"),
    [
        # A curvature of -1 along b that the coupling of 1e-9 hides from `_tangent_moves`.
        (
            lambda a, b, q: -0.5 * b**2 + 1e-9 * a * b + q + a * q,
            [lambda _a, _b, q: q],
            (0.0, -0.5, 0.0),
        ),
        # The same with nothing that holds the point, and the coupling at a rounding error.
        (lambda a, b, q: -0.5 * b**2 + 1e-18 * a * b + 0.5 * q**2, [], (0.0, -0.5, 0.0)),
        # The bound lends 0.95 of the curvature that the cost lacks along u.
        (
            lambda u, v, w: 4.2e-7 * v + 0.5 * (v + w) ** 2 - 5e-3 * u**2 + 1e-4 * u * (v + w),
            [lambda u, v, _: v - 0.5 * (9.5e-3 / 4.2e-7) * u**2],
            (5e-3, 0.2827380953, -0.2827385953),
        ),
        # A slope of 9e-8 that a move of q by 1e-7 would cancel.
        (lambda z, q, _: 9e-8 * z + q + z * q, [lambda _z, q, _: q], (-0.5, 0.0, 0.0)),
        # Two bounds of which each holds the point clearly beside the other.
        (
            lambda u, v, w: 5e-8 * w + 0.5 * v**2 + 0.5 * u * w,
            [lambda u, v, w: v - 1e7 * u * w, lambda u, v, w: v + w - 1e7 * u**2],
            (-3e-7, 0.0, 0.1),
        ),
    ],
    ids=["hidden", "hidden-free", "lent", "slope", "joint"],
)
def test_the_rule_refuses_the_saddles_of_issue_101(
    cost: Callable[..., jax.Array],
    margins: list[Callable[..., jax.Array]],
    lower: tuple[float, float, float],
) -> None:
    # The points of https://github.com/SoldierSacha/BForge/issues/101, each at zero of the
    # three variables less 1/2, and a feasible point of each with a lower cost. The refinement
    # verifies some of them without asking this rule, which is what the issue is about.

    def of_the_point(function: Callable[..., jax.Array]) -> ScalarFunction:
        return lambda point: function(*(point - 0.5))

    problem = scaled_problem(
        3, of_the_point(cost), [of_the_point(margin) for margin in margins], [False] * len(margins)
    )
    start, further = np.full(3, 0.5), 0.5 + np.array(lower)
    expansion = _expand(problem, start, 1.0)
    working = _working_set(expansion)
    everything = np.ones(len(margins), dtype=bool)
    candidate = _Candidate(0, 0, working.base.multipliers, np.ones(3, dtype=bool), everything)

    assert float(cost(*(further - 0.5))) < -1.0e-9
    assert all(float(margin(*(further - 0.5))) >= -1.0e-12 for margin in margins)
    assert _multipliers_once_held(expansion, working.limit_sign, candidate) is None


@pytest.mark.parametrize(("found_for", "asked"), [(None, [0, 1]), (0, [0]), (1, [0, 1])])
def test_a_point_that_a_refused_way_keeps_from_passing_is_searched_for_each_candidate(
    monkeypatch: pytest.MonkeyPatch, found_for: int | None, asked: list[int]
) -> None:
    # -b**2 / 2 + 1e-18 a b + q**2 / 2 at the middle, which is a saddle of issue 101 that
    # the proof does not hold for (`test_the_rule_refuses_the_saddles_of_issue_101`). Here
    # the records say that the model had a way down, which was refused: the test does not
    # pass, for that alone. The search is asked for each working set that balances the
    # gradient, in their order, and the first lower point that it gives is where the
    # refinement goes. Where it gives none, the point is reported as it was before the
    # search was made there. The two working sets are the same but for the group that
    # each is said to have released, and the moves of each are replaced by that group, so
    # that the search shows which it was asked for.
    problem = centred_problem(3, lambda a, b, q: -0.5 * b**2 + 1.0e-18 * a * b + 0.5 * q**2)
    expansion = _expand(problem, np.full(3, 0.5), 1.0)
    working = _working_set(expansion)
    everything, nothing_held = np.ones(3, dtype=bool), np.zeros(0, dtype=bool)
    candidates = [
        _Candidate(group, 0, working.base.multipliers, everything, nothing_held) for group in (0, 1)
    ]
    refused = _Record(True, True, False)
    lower = np.array([0.5, 0.0, 0.5])
    searched: list[int] = []

    def find_lower(group: Any) -> np.ndarray | None:
        searched.append(group)
        return lower if group == found_for else None

    monkeypatch.setattr(active_set, "_falling_moves", lambda *given: given[2].released)

    assessment = _conclusion(expansion, working, candidates, {0: refused, 1: refused}, find_lower)

    assert _multipliers_once_held(expansion, working.limit_sign, candidates[0]) is None
    assert searched == asked
    if found_for is None:
        assert assessment.moved_to is None
        assert assessment.message == MESSAGE_NO_DECREASE
        assert not assessment.is_searched
    else:
        assert assessment.moved_to is lower
        assert assessment.message == MESSAGE_LIMIT
        assert assessment.is_searched


def test_a_fall_along_a_constraint_that_is_hardly_tilted_is_seen() -> None:
    # To the variables of `weakly_held_minimum` come z and q less 1/2, with the equality
    # q + d z = 0 and the cost q + d z + T z q, for d = 1.4e-14 and T = 1e4. On the equality
    # the cost is -T d z**2, which is 3.5e-11 lower at the limit of z. A direction along z
    # whose component along q is taken for a rounding error has no curvature.
    multiplier, tilt, coupling = 1.0e-7, 1.4e-14, 1.0e4

    def cost(point: jax.Array) -> jax.Array:
        u, v, z, q = point - 0.5
        return multiplier * v + 0.5 * v**2 + 0.1 * u * v + q + tilt * z + coupling * z * q

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 - 0.5 * (2.0e-2 / multiplier) * (point[0] - 0.5) ** 2,
        lambda point: point[3] - 0.5 + tilt * (point[2] - 0.5),
    ]

    result = refine(scaled_problem(4, cost, margins, [False, True]), np.full(4, 0.5), 1.0, 10)

    assert not (result.converged and abs(float(result.point[2]) - 0.5) < 0.1)


@pytest.mark.parametrize("size", [1.0, 1.0e-20, 1.0e20])
def test_a_bound_is_met_at_the_point_of_a_proof_whatever_its_unit(size: float) -> None:
    # With u, v and q the variables less 1/2, minimize m v + v**2 / 2 + u v / 10 + q over
    # v >= k u**2 / 2, with k m = 1/50, and q >= 0, which is written as size * q >= 0. From
    # u = v = 0 and q = 5e-8 the minimum is at zero, with the multiplier 1 / size of q.
    multiplier = 1.0e-7

    def cost(point: jax.Array) -> jax.Array:
        u, v, q = point - 0.5
        return multiplier * v + 0.5 * v**2 + 0.1 * u * v + q

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 - 0.5 * (2.0e-2 / multiplier) * (point[0] - 0.5) ** 2,
        lambda point: size * (point[2] - 0.5),
    ]
    problem = scaled_problem(3, cost, margins, [False, False])
    expansion = _expand(problem, np.array([0.5, 0.5, 0.5 + 5.0e-8]), 1.0)
    (candidate,) = _release(expansion, _working_set(expansion), 0).candidates

    held = _held_point(expansion, candidate)

    assert held is not None
    assert_allclose(held[0].point, np.full(3, 0.5), rtol=0.0, atol=1e-15)
    assert_allclose(held[1].multipliers, [multiplier, 1.0 / size], rtol=1e-6)


@pytest.mark.parametrize(
    ("curvature", "slope", "has_slope"),
    [(1.0, 5e-10, False), (1.0, 5e-9, True), (0.0, 5e-10, True), (0.0, 0.0, False)],
)
def test_a_slope_counts_unless_a_step_of_1e_9_takes_it_off(
    curvature: float, slope: float, has_slope: bool
) -> None:
    # With z and q the variables less 1/2, minimize c z**2 / 2 + s z + 2 z q + q over
    # q >= 0, at zero. Along the constraint the minimum is the step s / c away, and none
    # where the cost is level. Across it the cost has a curvature below zero, as the
    # determinant of its second derivatives is -4, which must not count.
    def cost(point: jax.Array) -> jax.Array:
        z, q = point - 0.5
        return 0.5 * curvature * z**2 + slope * z + 2.0 * z * q + q

    problem = scaled_problem(2, cost, [lambda point: point[1] - 0.5], [False])
    expansion = _expand(problem, np.full(2, 0.5), 1.0)
    is_free = np.ones(2, dtype=bool)

    solution = _solve(expansion, is_free, np.ones(1, dtype=bool))

    assert_allclose(solution.slope, [slope, 0.0], rtol=0.0, atol=1e-24)
    assert _has_slope(expansion, is_free, solution) == has_slope


@pytest.mark.parametrize("seed", [0, 3, 10])
def test_a_minimum_of_many_variables_is_verified_beside_a_weak_bound(seed: int) -> None:
    # `weakly_held_minimum` with k m = 1/50, for which u = v = 0 is the minimum, beside 78
    # variables with curvatures from 1e-9 to 40, all turned into one another, from 3e-8 away.
    # What rounding leaves of the slope adds up over the variables: on one machine it is 5
    # to 18 roundings of its terms, where `_solve` stops at 16. The multiplier is
    # m + v + u / 10, and the point of the proof is within `ACTIVE_TOLERANCE` of the minimum.
    generator = np.random.default_rng(seed)
    size, multiplier = 80, 1.0e-7
    turn, _ = np.linalg.qr(generator.normal(size=(size, size)))
    curvature = np.diag(np.concatenate([[0.0, 1.0], 10.0 ** generator.uniform(-9.0, 1.6, 78)]))
    curvature[0, 1] = curvature[1, 0] = 0.1
    turned, along_u, along_v = map(jnp.asarray, (turn @ curvature @ turn.T, turn[:, 0], turn[:, 1]))

    def cost(point: jax.Array) -> jax.Array:
        moved = point - 0.5
        return multiplier * jnp.dot(along_v, moved) + 0.5 * moved @ turned @ moved

    def margin(point: jax.Array) -> jax.Array:
        u, v = jnp.dot(along_u, point - 0.5), jnp.dot(along_v, point - 0.5)
        return v - 0.5 * (2.0e-2 / multiplier) * u**2

    start = 0.5 + 3.0e-8 * generator.uniform(-1.0, 1.0, size)

    result = refine(scaled_problem(size, cost, [margin], [False]), start, 1.0, 10)

    assert result.converged
    assert_allclose(result.multipliers, [multiplier], rtol=1.1 * ACTIVE_TOLERANCE / multiplier)
    assert_allclose(result.point, np.full(size, 0.5), rtol=0.0, atol=POINT_TOLERANCE)


@pytest.mark.parametrize("seed", range(6))
def test_directions_that_leave_constraints_unchanged_span_all_that_do(seed: int) -> None:
    # Two linear constraints on six variables, of which the first is not free, and whose
    # gradients are 1e6 apart in size: 5 - 2 = 3 independent directions change neither.
    generator = np.random.default_rng(seed)
    rates = generator.normal(size=(2, 6)) * np.array([[1.0], [1.0e6]])
    margins: list[ScalarFunction] = [
        lambda point: jnp.dot(rates[0], point - 0.5),
        lambda point: jnp.dot(rates[1], point - 0.5),
    ]
    problem = scaled_problem(6, lambda point: point[0], margins, [True, False])
    expansion = _expand(problem, np.array([0.0, 0.5, 0.5, 0.5, 0.5, 0.5]), 1.0)

    independent, tangent = _unchanging_directions(expansion, np.arange(2), np.arange(1, 6))

    assert sorted(independent) == [0, 1]
    assert tangent.shape == (5, 3)
    assert_allclose(tangent.T @ tangent, np.eye(3), rtol=0.0, atol=1e-15)
    gradients = rates[:, 1:] / np.linalg.norm(rates[:, 1:], axis=1, keepdims=True)
    assert_allclose(gradients @ tangent, np.zeros((2, 3)), rtol=0.0, atol=1e-15)


def open_lagrangian(
    second: NDArray[np.float64],
    gradients: NDArray[np.float64] | None = None,
    slope: NDArray[np.float64] | None = None,
) -> _OpenLagrangian:
    """Return a Lagrangian whose numbers are right to the last digit, with what is open."""
    size = second.shape[0]
    closing = np.zeros((0, size)) if gradients is None else gradients
    tangent = np.linalg.svd(closing)[2][closing.shape[0] :].T if closing.size else np.eye(size)
    gradient = np.zeros(size) if slope is None else slope
    last_digit = np.finfo(np.float64).eps
    return _OpenLagrangian(
        slope=gradient,
        slope_errors=last_digit * np.abs(gradient),
        second=second,
        second_errors=last_digit * np.abs(second),
        gradients=closing,
        gradient_errors=last_digit * np.abs(closing),
        tangent=tangent,
    )


@pytest.mark.parametrize("seed", range(60))
def test_no_combination_of_the_directions_falls_further_than_the_bound(seed: int) -> None:
    # The directions are any independent combinations of the open ones, and not those that
    # are chosen for a Lagrangian, so that the products of two of them count. The second
    # derivatives have curvatures of 1e-6 to 1, one of them below zero by up to 1e-8 and one
    # zero in half of the cases, and the slope is up to 1e-9. The fall of steps along 4,000
    # open directions, of any length within the box, along the least curvature and against
    # the slope among them, must not be above the bound.
    generator = np.random.default_rng(seed)
    size = 6
    turn = np.linalg.qr(generator.normal(size=(size, size)))[0]
    sizes = 10.0 ** generator.uniform(-6.0, 0.0, size)
    sizes[0] = -(10.0 ** generator.uniform(-12.0, -8.0))
    sizes[1] *= generator.integers(0, 2)
    second = turn @ np.diag(sizes) @ turn.T
    slope = 10.0 ** generator.uniform(-14.0, -9.0) * generator.normal(size=size)
    lagrangian = open_lagrangian(second, generator.normal(size=(1, size)), slope)
    tangent = lagrangian.tangent
    near = np.linalg.eigh(tangent.T @ second @ tangent)[1]
    directions = tangent @ (near + 1.0e-4 * generator.normal(size=near.shape))
    directions = directions / np.max(np.abs(directions), axis=0)
    reach = np.sum(np.abs(np.linalg.pinv(directions)), axis=1)

    bound = _largest_fall(lagrangian, directions, reach, 1.0e-14)

    steps = tangent @ generator.normal(size=(size - 1, 4000))
    steps = np.concatenate([steps, tangent @ near, -tangent @ near], axis=1)
    steps = np.concatenate([steps, (-tangent @ (tangent.T @ slope))[:, None]], axis=1)
    steps = steps / np.max(np.abs(steps), axis=0)
    lengths = np.array([1.0, 0.1, 1.0e-2, 1.0e-4])[:, None]
    falls = -(lengths * (slope @ steps) + 0.5 * lengths**2 * np.sum(steps * (second @ steps), 0))
    assert bound >= np.max(falls)


def test_directions_whose_products_outweigh_their_curvature_bound_nothing() -> None:
    # a**2 / 2 + b**2 / 2 - 3 a b / 2 curves upward along a and along b, and downward along
    # a = b, by 1 / 2. The products of the two directions with themselves do not show it.
    lagrangian = open_lagrangian(np.array([[1.0, -1.5], [-1.5, 1.0]]))

    assert _largest_fall(lagrangian, np.eye(2), np.ones(2), 1.0e-14) == np.inf
    assert _may_fall(lagrangian, 1.0e-14)


@pytest.mark.parametrize("small", [-1.0e-7, 1.0e-7])
def test_a_curvature_that_rounding_hides_is_not_taken_for_none(small: float) -> None:
    # A curvature of 1e10 along (1, 1, 1), and 1e-7 of either sign along (1, -1, 0), in the
    # units of the variables. The entries are known to 1e-6, so that the sign of the small
    # one is lost, and with it whether the point is a minimum: neither is verified. Were the
    # small one known, the fall across the limits would be up to 1e-7.
    stiff, other = np.ones(3) / np.sqrt(3.0), np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    second = 1.0e10 * np.outer(stiff, stiff) + small * np.outer(other, other)

    assert _may_fall(open_lagrangian(second), 1.0e-14)


def test_a_curvature_that_the_error_of_a_direction_hides_is_not_taken_for_none() -> None:
    # z is level and coupled by 1e6 to 3/5 q + 4/5 r, which a constraint holds. The direction
    # along z leaves the constraint unchanged to a rounding error, 1e-16, and what lies within
    # it has a curvature of up to 1e-10, though the direction itself has none.
    held = np.array([0.0, 0.6, 0.8])
    level = np.array([1.0, 0.0, 0.0])
    second = 1.0e6 * (np.outer(level, held) + np.outer(held, level))
    tangent = np.array([[1.0, 0.0], [0.0, 0.8], [0.0, -0.6]])
    lagrangian = replace(open_lagrangian(second, held[None]), tangent=tangent)

    assert _may_fall(lagrangian, 1.0e-14)
    assert not _may_fall(lagrangian, 1.0e-7)


@pytest.mark.parametrize(
    ("slope", "error", "may_fall"),
    [(1.0e-12, 0.0, True), (1.0e-15, 0.0, False), (0.0, 1.0e-10, True)],
)
def test_a_slope_along_a_level_direction_counts_by_how_far_it_can_lead(
    slope: float, error: float, may_fall: bool
) -> None:
    # Along a, which is level, the fall across the limits is the slope, of which 1e-14 counts.
    # One that is zero but may be off by 1e-10 counts as that.
    lagrangian = replace(
        open_lagrangian(np.diag([0.0, 1.0])),
        slope=np.array([slope, 0.0]),
        slope_errors=np.array([error, 0.0]),
    )

    assert _may_fall(lagrangian, 1.0e-14) == may_fall


def test_the_errors_of_the_derivatives_count_terms_before_they_cancel() -> None:
    # At u = v = 1/2 and w = 1, v >= 1/2 + k (u - 1/2)**2 / 2 has the gradient (0, 1). Its
    # component along u is -k u + k / 2, of which the second derivative -k and the size 1/2
    # of u give k / 2. The cost m v + (v - 1/2)**2 / 2 + p (1 - w) has the gradient (0, m),
    # and its second derivative along v gives 1/2 more. Along u the Lagrangian has m k, and
    # along v 1. The limit 1 holds w with the pull p, which is positive beyond any error. A
    # sum over 3 variables, 1 constraint and the move to the point may be off by (5 + 2)
    # roundings of its terms, 1e-16 each, and one over the constraint alone by (1 + 2).
    multiplier, bend = 1.0e-7, 1.0e12

    def cost(point: jax.Array) -> jax.Array:
        return multiplier * point[1] + 0.5 * (point[1] - 0.5) ** 2 + 1.0e-9 * (1.0 - point[2])

    def margin(point: jax.Array) -> jax.Array:
        return point[1] - 0.5 - 0.5 * bend * (point[0] - 0.5) ** 2

    start = np.array([0.5, 0.5, 1.0])
    expansion = _expand(scaled_problem(3, cost, [margin], [False]), start, 1.0)
    working = _working_set(expansion)
    solution = _solve(expansion, working.is_free, np.ones(1, dtype=bool))
    candidate = _Candidate(0, 1, solution.multipliers, working.is_free, working.is_active)

    lagrangian = _open_lagrangian(expansion, working.limit_sign, candidate, solution, expansion)

    rounding = np.finfo(np.float64).eps
    expected = 3.5 * rounding * np.array([0.5 * multiplier * bend, 0.5 + 2.0 * multiplier])
    # Only u and v may move: w is held clearly, and is not among them.
    assert lagrangian.slope_errors.shape == (2,)
    assert_allclose(lagrangian.slope_errors, expected, rtol=1e-13)
    second_errors = 1.5 * rounding * np.diag([multiplier * bend, 1.0])
    assert_allclose(lagrangian.second_errors, second_errors, rtol=1e-13)


def test_the_errors_of_a_slope_count_the_terms_that_the_move_to_the_point_cancels() -> None:
    # With u, v, a and q the variables less 1/2, from which the problem counts them, the cost
    # is K + m v + v**2 / 2 + u v / 10 + (q - c) + a (q - c) + r a over v >= k u**2 / 2, which
    # holds the middle weakly, and q >= c, which holds it with the multiplier 1, for
    # c = -2**-31. At the middle the gradient along a is -c + r, in which r = 4e-26 is lost:
    # a rounding error of 2**-31 is 1e-25. The point of the proof has q = c. The move to it
    # takes -c off the gradient along a again, which is then zero, and every variable still
    # has the magnitude zero there. That zero is the sum of two terms of 2**-31 and may be off
    # by the rounding of a sum over 4 variables, 2 constraints and the move, (7 + 2) / 2
    # rounding errors of 2**-30. In rational numbers the Lagrangian has the slope r along a
    # and falls by r / 2 = 2e-26 as far as the limit of a, which is 14 times the 64 rounding
    # errors of the value K = 1e-13 that count as none.
    constant, multiplier, bend, slope, bound = 1.0e-13, 1.0e-7, 2.0e5, 4.0e-26, -(2.0**-31)

    def cost(point: jax.Array) -> jax.Array:
        u, v, a, q = point - 0.5
        held = multiplier * v + 0.5 * v**2 + 0.1 * u * v
        return constant + held + (q - bound) + a * (q - bound) + slope * a

    def margins(point: jax.Array) -> jax.Array:
        u, v, _, q = point - 0.5
        return jnp.stack([v - 0.5 * bend * u**2, q - bound])

    problem = ScaledProblem(
        objective_and_gradient=jax.value_and_grad(cost),
        objective_hessian=jax.hessian(cost),
        margins=margins,
        margins_jacobian=jax.jacfwd(margins),
        margins_hessian=jax.jacfwd(jax.jacfwd(margins)),
        is_equality=np.array([False, False]),
        offsets=np.full(4, -0.5),
    )
    start = np.full(4, 0.5)
    expansion = _expand(problem, start, 1.0)
    working = _working_set(expansion)
    (candidate,) = _release(expansion, working, 0).candidates
    held_point = _held_point(expansion, candidate)
    assert held_point is not None
    model, solution = held_point

    lagrangian = _open_lagrangian(model, working.limit_sign, candidate, solution, expansion)

    assert_allclose(model.point - start, [0.0, 0.0, 0.0, bound], rtol=1e-12)
    assert_allclose(model.gradient[2], 0.0, rtol=0.0, atol=0.0)
    counted = 4.5 * np.finfo(np.float64).eps * 2.0**-30
    assert_allclose(lagrangian.slope_errors[2], counted, rtol=1e-12)
    assert counted > slope
    assert _multipliers_once_held(expansion, working.limit_sign, candidate) is None
    assert not refine(problem, start, 1.0, 50).converged


def test_the_errors_of_a_gradient_count_the_terms_that_a_move_cancels() -> None:
    # With u and v the variables less 1/2, from which the problem counts them, the cost
    # v + u**2 / 2 over v + a u - k u**2 / 2 >= 0, for a = 2**-10 and k = 2**10. At the middle
    # the constraint has the gradient (a, 1) and the cost (0, 1). A move of a / k = 2**-20
    # along u takes the first to (0, 1) and the second to (2**-20, 1): the gradient of the
    # constraint along u is then a zero made of two terms of 2**-10, and that of the cost one
    # term of 2**-20, the second derivative 1 times the move. The magnitudes of the variables
    # are zero at the middle. A sum over 2 variables, 1 constraint and the move may be off by
    # (4 + 2) / 2 rounding errors of its terms, and the slope of the Lagrangian has those of
    # the cost and, with the multiplier 1, those of the constraint.
    rate, bend = 2.0**-10, 2.0**10

    def cost(point: jax.Array) -> jax.Array:
        u, v = point - 0.5
        return v + 0.5 * u**2

    def margins(point: jax.Array) -> jax.Array:
        u, v = point - 0.5
        return jnp.stack([v + rate * u - 0.5 * bend * u**2])

    problem = ScaledProblem(
        objective_and_gradient=jax.value_and_grad(cost),
        objective_hessian=jax.hessian(cost),
        margins=margins,
        margins_jacobian=jax.jacfwd(margins),
        margins_hessian=jax.jacfwd(jax.jacfwd(margins)),
        is_equality=np.array([False]),
        offsets=np.full(2, -0.5),
    )
    expansion = _expand(problem, np.full(2, 0.5), 1.0)
    working = _working_set(expansion)
    model = _moved_model(expansion, np.array([rate / bend, 0.0]))
    solution = _solve(model, working.is_free, np.ones(1, dtype=bool))
    candidate = _Candidate(0, 1, solution.multipliers, working.is_free, working.is_active)

    lagrangian = _open_lagrangian(model, working.limit_sign, candidate, solution, expansion)

    rounding = np.finfo(np.float64).eps
    assert_allclose(model.jacobian, [[0.0, 1.0]], rtol=0.0, atol=0.0)
    gradient_errors = 3.0 * rounding * np.array([[2.0 * rate, 1.0]])
    assert_allclose(lagrangian.gradient_errors, gradient_errors, rtol=1e-13)
    slope_errors = 3.0 * rounding * np.array([2.0**-20 + 2.0 * rate, 2.0])
    assert_allclose(lagrangian.slope_errors, slope_errors, rtol=1e-13)


def test_the_pull_on_a_limit_counts_for_what_rounding_can_leave_of_it() -> None:
    # p >= 0 on its limit, with the pull b + c - d that is zero, of terms that add up to 4e6:
    # it may be below zero by some rounding errors of those, and the cost fall by as much.
    # Where the pull is 1e-6 it is positive beyond them.
    def lagrangian_of(pull: float) -> _OpenLagrangian:
        def cost(point: jax.Array) -> jax.Array:
            p, q, u = point
            return p * (2.0e6 * q - 2.0e6 + pull) - q + 0.5 * (u - 0.5) ** 2

        start = np.array([0.0, 1.0, 0.5])
        expansion = _expand(scaled_problem(3, cost, [], []), start, 1.0)
        working = _working_set(expansion)
        nothing = np.zeros(0, dtype=bool)
        solution = _solve(expansion, working.is_free, nothing)
        candidate = _Candidate(0, 1, np.zeros(0), working.is_free, nothing)
        return _open_lagrangian(expansion, working.limit_sign, candidate, solution, expansion)

    weak, clear = lagrangian_of(0.0), lagrangian_of(1.0e-6)

    assert_allclose(weak.slope[0], 0.0, rtol=0.0, atol=0.0)
    assert_allclose(weak.slope_errors[0], 3.0 * np.finfo(np.float64).eps * 2.0e6, rtol=1e-9)
    assert_allclose(clear.slope_errors, 0.0, rtol=0.0, atol=2e-15)
    assert _may_fall(weak, 1.0e-13)
    assert not _may_fall(clear, 1.0e-13)


@pytest.mark.parametrize("tilt", [1.0e-3, 0.1, 0.5])
def test_the_share_of_a_direction_that_is_off_the_constraints_is_larger(tilt: float) -> None:
    # The constraint holds (z + q) / sqrt(2), so that (z, q) = (1, -1) is open and has the
    # length sqrt(2). Let the direction given be at the angle `tilt` from it. What is open of
    # it has the length cos(tilt), of which that step is sqrt(2) / cos(tilt) times as much.
    # By the notes of `_largest_fall` a share is at most the sum of the magnitudes of its
    # components, plus sqrt(2) sin(tilt)**2 / (1 - sin(tilt)**2), and it is off what is open by
    # sin(tilt). The slope s z falls by s, and what is measured by that share of its parts.
    along, across = np.array([1.0, -1.0]) / np.sqrt(2.0), np.array([1.0, 1.0]) / np.sqrt(2.0)
    direction = np.cos(tilt) * along + np.sin(tilt) * across
    slope = np.array([1.0e-3, 0.0])
    lagrangian = open_lagrangian(np.zeros((2, 2)), across[None, :], slope)
    reach = float(np.sum(np.abs(direction)))

    fall = _largest_fall(lagrangian, direction[:, None], np.array([reach]), 1.0e-15)

    share = reach + np.sqrt(2.0) * np.tan(tilt) ** 2
    assert share >= np.sqrt(2.0) / np.cos(tilt)
    assert fall >= 1.0e-3
    assert_allclose(fall, share * 1.0e-3 * (direction[0] + np.sin(tilt)), rtol=1e-6)


def test_products_that_cancel_count_with_their_rounding_off_the_constraints() -> None:
    # K q (y - z) with q and y - z held, so that w = (y, z) = (1, 1) / sqrt(2) is open and the
    # products of its two components with K cancel. One of them is off by up to R = 4 last
    # digits, by which w itself may be off the constraints: by sqrt(2) R, as the gradient of
    # y - z has two components. What that leaves is twice sqrt(2) R times the rounding
    # sqrt(2) R K of the products, and 2 R**2 times the sum 4 K of the second derivatives:
    # 12 R**2 K in all. Half of it counts times the square of the share, which is 2. Where a
    # product with K is fused with the sum, it leaves its own rounding error in the place of the
    # zero. One rounding error of K / sqrt(2) would add R**2 K / 4, a part in 48. The product
    # is off by less, as rational arithmetic gives it, and adds that share of the part in 48:
    # 0.12% here. Without the fusion it adds nothing. No more than that is allowed.
    stiffness, rounding = 1.0e20, 4.0 * np.finfo(np.float64).eps
    second = np.zeros((3, 3))
    second[2, :2] = second[:2, 2] = [stiffness, -stiffness]
    closing = np.array([[0.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
    direction = np.array([[1.0], [1.0], [0.0]]) / np.sqrt(2.0)
    exact = replace(
        open_lagrangian(second, closing),
        second_errors=np.zeros((3, 3)),
        gradient_errors=np.zeros((2, 3)),
    )

    fall = _largest_fall(exact, direction, np.array([np.sqrt(2.0)]), 1.0e-15)

    component = float(direction[0, 0])
    off = abs(Fraction(stiffness) * Fraction(component) - Fraction(stiffness * component))
    share = float(off) / (0.5 * np.finfo(np.float64).eps * stiffness * component)
    assert_allclose(share, 452.5 / 7850.5, rtol=1e-4)
    assert fall >= 12.0 * rounding**2 * stiffness * (1.0 - 1.0e-9)
    assert fall <= 12.0 * rounding**2 * stiffness * (1.0 + share / 48.0) * (1.0 + 1.0e-9)


def test_a_direction_across_what_is_open_bounds_nothing() -> None:
    # The constraint holds (z + q) / sqrt(2), and the direction given is that one: it says
    # nothing of z - q, which is open.
    across = np.array([[1.0, 1.0]]) / np.sqrt(2.0)
    lagrangian = open_lagrangian(np.eye(2), across)

    assert _largest_fall(lagrangian, across.T, np.ones(1), 1.0) == np.inf


def test_gradients_that_nearly_depend_on_one_another_bound_nothing() -> None:
    # The second gradient differs from the first by 1e-16 of q, so that whether the two hold p
    # and q or only one combination of them is lost in rounding. With 1e-6 in its place they
    # do, and z is the one direction that is open.
    def may_fall(difference: float) -> bool:
        closing = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, difference]])
        lagrangian = open_lagrangian(np.diag([1.0, 1.0, -1.0]), closing)
        return _may_fall(replace(lagrangian, tangent=np.eye(3)[:, :1]), 1.0e-8)

    assert may_fall(1.0e-16)
    assert not may_fall(1.0e-6)


def test_a_constraint_that_is_not_met_at_the_point_of_a_proof_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `weakly_held_minimum` with k m = 1/50 beside q >= 0, which holds q with the multiplier 1.
    # Were q at 1e-10 at the point of the proof, the cost on the bound would be lower by that.
    multiplier = 1.0e-7

    def cost(point: jax.Array) -> jax.Array:
        u, v, q = point - 0.5
        return multiplier * v + 0.5 * v**2 + 0.1 * u * v + q

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 - 0.5 * (2.0e-2 / multiplier) * (point[0] - 0.5) ** 2,
        lambda point: point[2] - 0.5,
    ]
    problem = scaled_problem(3, cost, margins, [False, False])
    expansion = _expand(problem, np.full(3, 0.5), 1.0)
    working = _working_set(expansion)
    (candidate,) = _release(expansion, working, 0).candidates
    held = _held_point(expansion, candidate)
    assert held is not None
    assert _multipliers_once_held(expansion, working.limit_sign, candidate) is not None

    off = replace(held[0], margins=held[0].margins + np.array([0.0, 1.0e-10]))
    monkeypatch.setattr("bforge._active_set._held_point", lambda *_: (off, held[1]))

    assert _multipliers_once_held(expansion, working.limit_sign, candidate) is None


@pytest.mark.parametrize("unit", [1.0, 1.0e-20])
@pytest.mark.parametrize(("curvature", "slope"), [(-2.0e-9, 0.0), (0.0, 1.0e-9)])
def test_what_a_direction_is_off_the_constraints_counts_as_an_error(
    curvature: float, slope: float, unit: float
) -> None:
    # Two constraints hold q and p, the first of them written in some unit, and the open
    # direction is z. The direction given is (1, 1e-9, 0), which is off it by 1e-9 of q. Along
    # that one the curvature 2 z q - 2e-9 z**2, or the slope q - 1e-9 z, is zero, and along z
    # it is below zero: the fall is up to 1e-9.
    second = np.zeros((3, 3))
    if curvature:
        second[0, 0], second[0, 1], second[1, 0] = curvature, 1.0, 1.0
    gradient = np.array([-slope, 1.0, 0.0]) if slope else np.zeros(3)
    closing = np.array([[0.0, unit, 0.0], [0.0, 0.0, 1.0]])
    tangent = np.array([[1.0], [1.0e-9], [0.0]])
    lagrangian = replace(open_lagrangian(second, closing, gradient), tangent=tangent)

    assert _may_fall(lagrangian, 0.9e-9)
    assert not _may_fall(lagrangian, 1.0e-8)


def test_the_fall_is_that_of_the_whole_range_of_the_variables() -> None:
    # -(a + b / 2 + c / 2)**2 / 3 falls by 4/3 at a = b = c = 1. The least eigenvector is
    # (1, 1/2, 1/2), along which it falls by 3/4 as far as that has components of at most 1.
    least = np.array([1.0, 0.5, 0.5])
    lagrangian = open_lagrangian(-2.0 / 3.0 * np.outer(least, least))

    assert _may_fall(lagrangian, 1.3)
    assert not _may_fall(lagrangian, 1.4)


@pytest.mark.parametrize(("scale", "is_verified"), [(1.0e-3, True), (1.0, True), (1.0e4, False)])
def test_what_counts_as_no_fall_follows_the_size_of_the_cost(
    scale: float, is_verified: bool
) -> None:
    # To the variables of `weakly_held_minimum`, with k m = 1/50 for which u = v = 0 is the
    # minimum, comes b less 1/2, with the cost -1e-16 b**2 / 2, which falls by 5e-17 over a
    # move of 1. The terms of the cost add up to 0.15 over the scale, so that 64 rounding
    # errors of it are 2e-15 for a scale of 1 and 2e-19 for one of 1e4.
    multiplier = 1.0e-7 / scale

    def cost(point: jax.Array) -> jax.Array:
        u, v, b = point - 0.5
        of_the_bound = multiplier * v + (0.5 * v**2 + 0.1 * u * v) / scale
        return of_the_bound - 0.5e-16 * b**2

    def margin(point: jax.Array) -> jax.Array:
        return point[1] - 0.5 - 0.5 * (2.0e5) * (point[0] - 0.5) ** 2

    expansion = _expand(scaled_problem(3, cost, [margin], [False]), np.full(3, 0.5), 1.0)
    working = _working_set(expansion)
    candidate = _Candidate(0, 1, working.base.multipliers, working.is_free, working.is_active)

    multipliers = _multipliers_once_held(expansion, working.limit_sign, candidate)

    assert (multipliers is not None) == is_verified


def test_a_curvature_that_is_left_of_much_larger_ones_is_not_decided() -> None:
    # Minimize m v + v**2 / 2 + m w + w**2 / 2 over v >= k u**2 / 2 and w >= -k u**2 / 2, all
    # less 1/2, with m = 1e-7 and k = 1e12. Along u the multipliers give the Lagrangian the
    # curvatures 1e5 and -1e5, whose rounding error is 1e-11: the cost is known to 1e-14.
    # Counted from its middle u is zero, so that the gradients of the two have no such terms.
    multiplier, bend = 1.0e-7, 1.0e12

    def cost(point: jax.Array) -> jax.Array:
        _, v, w = point - 0.5
        return multiplier * (v + w) + 0.5 * (v**2 + w**2)

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 - 0.5 * bend * (point[0] - 0.5) ** 2,
        lambda point: point[2] - 0.5 + 0.5 * bend * (point[0] - 0.5) ** 2,
    ]
    problem = scaled_problem(3, cost, margins, [False, False])
    problem = replace(problem, offsets=np.array([-0.5, 0.0, 0.0]))
    expansion = _expand(problem, np.full(3, 0.5), 1.0)
    working = _working_set(expansion)
    candidate = _Candidate(0, 3, np.full(2, multiplier), working.is_free, np.ones(2, dtype=bool))

    assert _multipliers_once_held(expansion, working.limit_sign, candidate) is None


def test_a_level_direction_is_no_way_down() -> None:
    # (a + b)**2 / 2 is level along a = -b, and its rounding errors are below 1e-14.
    assert not _may_fall(open_lagrangian(np.ones((2, 2))), 1.0e-13)


def test_a_direction_with_next_to_no_curvature_counts_as_level() -> None:
    # A curvature of 1e-32 is above the rounding error of its one term, and its product with
    # the other direction, 1e-17, is far larger than it. Neither can lower the Lagrangian by
    # more than 1e-34.
    second = np.array([[1.0e-32, 1.0e-17], [1.0e-17, 1.0]])
    directions = np.eye(2)

    fall = _largest_fall(open_lagrangian(second), directions, np.ones(2), 1.0e-14)

    assert 0.0 < fall < 1.0e-30


def test_the_model_of_a_quadratic_problem_is_the_problem_at_any_point() -> None:
    generator = np.random.default_rng(84)
    curvature, bend = (drawn + drawn.T for drawn in generator.normal(size=(2, 3, 3)))
    slope, rates = generator.normal(size=(2, 3))
    problem = scaled_problem(
        3,
        lambda point: slope @ point + 0.5 * point @ curvature @ point,
        [lambda point: rates @ point + 0.5 * point @ bend @ point],
        [False],
    )
    point, other = generator.uniform(size=(2, 3))
    expected = _expand(problem, other, 2.0)

    found = _moved_model(_expand(problem, point, 2.0), other - point)

    for name in ("point", "value", "gradient", "hessian", "margins", "jacobian"):
        assert_allclose(getattr(found, name), getattr(expected, name), rtol=1e-12)


def test_a_saddle_that_a_second_constraint_hides_is_not_verified() -> None:
    # The cost above without its small positive curvatures, with -1e-3 in their place
    # and m = 5e-8, over the same constraint and a**2 + b**2 <= (3e-7)**2. Along
    # a = b = t with v = 0 the cost is -1e-3 t**2: a saddle, although the second
    # constraint, which is not met with equality, leaves only 2.1e-7 of that way.
    multiplier, bend, radius = 5.0e-8, 1.0e6, 3.0e-7

    def cost(point: jax.Array) -> jax.Array:
        a, b, v = point - 0.5
        return multiplier * v + 0.5 * v**2 - a * v + 0.01 * b * v - 0.5e-3 * (a**2 + b**2)

    margins: list[ScalarFunction] = [
        lambda point: point[2] - 0.5 - 0.5 * bend * (point[0] - point[1]) ** 2,
        lambda point: 0.5 * radius**2 - 0.5 * (point[0] - 0.5) ** 2 - 0.5 * (point[1] - 0.5) ** 2,
    ]
    problem = scaled_problem(3, cost, margins, [False, False])

    result = refine(problem, np.array([0.5, 0.5, 0.5]), 1.0, 10)

    assert not result.converged


@pytest.mark.parametrize("bend", [0.0, 3.0e5])
def test_a_limit_that_holds_weakly_is_released_with_the_bound(bend: float) -> None:
    # With u and v the first two variables less 1/2 and w the third, on its lower limit,
    # minimize m v + v**2 / 2 + u v / 10 + m w + w**2 / 2 + s u w with s = 1/10, over
    # v >= k u**2 / 2. Both the constraint and the limit hold the start with m = 1e-7,
    # which is not clearly positive. With k m > 1/50 the Lagrangian with both multipliers
    # curves upward in all three variables, since its second derivatives are k m, 1 and
    # 1 with 1/10 between the first and each of the others: the determinant is
    # k m - 2/100. The start is then the minimum. Without the bend it is none: along
    # u = -t, v = w = t / 10 the cost is m t / 5 - t**2 / 100, and the refinement leaves.
    multiplier = 1.0e-7

    def cost(point: jax.Array) -> jax.Array:
        u, v, w = point[0] - 0.5, point[1] - 0.5, point[2]
        return multiplier * (v + w) + 0.5 * (v**2 + w**2) + 0.1 * u * (v + w)

    def margin(point: jax.Array) -> jax.Array:
        return point[1] - 0.5 - 0.5 * bend * (point[0] - 0.5) ** 2

    problem = scaled_problem(3, cost, [margin], [False])
    start = np.array([0.5, 0.5, 0.0])

    result = refine(problem, start, 1.0, 20)

    if bend * multiplier > 0.02:
        assert result.converged
        assert_allclose(result.point, start, rtol=0.0, atol=0.0)
        assert_allclose(result.multipliers, [multiplier], rtol=1e-9)
    else:
        assert float(cost(jnp.asarray(result.point))) < -1.0e-4


@pytest.mark.parametrize("has_limit", [True, False])
@pytest.mark.parametrize(("pull", "bend"), [(1.0e-7, 9.0e3), (-1.0e-7, 3.0e4)])
def test_two_weak_bounds_share_what_holds_the_point(
    pull: float, bend: float, has_limit: bool
) -> None:
    # With u and v the first two variables less 1/2 and w the third on its lower limit,
    # or less 1/2 with the constraint w >= 0, minimize
    # m (v + w) + p w + (v**2 + w**2) / 2 - c u**2 / 2 over v + w >= k u**2 / 2, with
    # c = 1e-3 and m = 1e-7, from u = v = w = 0. The bound on w pulls with p = 1e-7 or
    # -1e-7, which a move of 1e-7 could cancel. Without it the stationary point is at
    # v = -w = p / 2, with the multiplier m + p / 2 of the other constraint.
    #
    # That multiplier, n, is the one for which the start is a minimum. The cost less n
    # times the margin, v + w - k u**2 / 2, is
    # (v - p / 2)**2 / 2 + (w + p / 2)**2 / 2 + (k n - c) u**2 / 2 - p**2 / 4. For both
    # cases k n > c, so that no feasible point, at any distance, has a cost lower than
    # that of the start by more than p**2 / 4, or 2.5e-15. With the multiplier m, for
    # p = 1e-7, k m < c and the same cannot be said, and for p = -1e-7 the multiplier of
    # the bound on w is below zero.
    multiplier, level = 1.0e-7, 1.0e-3
    base = 0.0 if has_limit else 0.5

    def cost(point: jax.Array) -> jax.Array:
        u, v, w = point[0] - 0.5, point[1] - 0.5, point[2] - base
        return multiplier * (v + w) + pull * w + 0.5 * (v**2 + w**2) - 0.5 * level * u**2

    margins: list[ScalarFunction] = [
        lambda point: point[1] - 0.5 + point[2] - base - 0.5 * bend * (point[0] - 0.5) ** 2
    ]
    if not has_limit:
        margins.append(lambda point: point[2] - base)
    problem = scaled_problem(3, cost, margins, [False] * len(margins))
    start = np.array([0.5, 0.5, base])

    result = refine(problem, start, 1.0, 20)

    expected = multiplier + 0.5 * pull
    assert bend * expected > level
    assert result.converged
    assert_allclose(result.point, start, rtol=0.0, atol=0.0)
    assert_allclose(result.multipliers[0], expected, rtol=1e-6)
    assert_allclose(result.multipliers[1:], 0.0, rtol=0.0, atol=1e-15)


def test_a_point_that_a_bound_holds_weakly_is_still_left_for_a_lower_one() -> None:
    # The problem above with k = 1e4 and m = 1e-7, where k m is below 1/100: the cost on
    # the constraint, u**2 (k m / 2 + k u / 20 + k**2 u**2 / 8), falls below zero again
    # beside the start. It is stationary where k m + 3 k u / 20 + k**2 u**2 / 2 = 0,
    # whose root further from the start is the lower minimum. There the multiplier is
    # the slope of the cost along v, m + v + u / 10.
    multiplier, bend = 1.0e-7, 1.0e4
    problem, start = weakly_held_minimum(multiplier, bend)
    u = -(0.15 + math.sqrt(0.15**2 - 2.0 * bend * multiplier)) / bend
    v = 0.5 * bend * u**2

    result = refine(problem, start, 1.0, 50)

    assert multiplier * v + 0.5 * v**2 + 0.1 * u * v < 0.0
    assert result.converged
    assert result.step_count > 0
    assert_allclose(result.point, [0.5 + u, 0.5 + v], rtol=0.0, atol=POINT_TOLERANCE)
    assert_allclose(result.multipliers, [multiplier + v + 0.1 * u], rtol=1e-4)


def centred_problem(
    variable_count: int,
    cost: Callable[..., jax.Array],
    margins: Sequence[Callable[..., jax.Array]] = (),
) -> ScaledProblem:
    """Build a problem of inequalities in variables that run from -1/2 to 1/2.

    The functions take those variables one by one. The scaled variables are theirs plus 1/2,
    and the offsets say so, which makes the size of a variable at the middle zero: a cost
    that is zero there is known to far less than a rounding error of 1/2.
    """

    def of_the_point(function: Callable[..., jax.Array]) -> ScalarFunction:
        return lambda point: function(*(point - 0.5))

    problem = scaled_problem(
        variable_count,
        of_the_point(cost),
        [of_the_point(margin) for margin in margins],
        [False] * len(margins),
    )
    return replace(problem, offsets=np.full(variable_count, -0.5))


def hidden_saddle() -> ScaledProblem:
    """Return the first example of issue 101, whose middle passes the test for a minimum."""
    return centred_problem(
        3, lambda a, b, q: -(b**2) / 2 + 1.0e-9 * a * b + q + a * q, [lambda _a, _b, q: q]
    )


def whole_set(problem: ScaledProblem, point: Any) -> tuple[Any, Any, _Candidate]:
    """Return the expansion at a point, its working set and that set as a candidate."""
    expansion = _expand(problem, np.asarray(point, dtype=np.float64), 1.0)
    working = _working_set(expansion)
    candidate = _Candidate(0, 0, working.base.multipliers, working.is_free, working.is_active)
    return expansion, working, candidate


def descent_of(problem: ScaledProblem, point: Any) -> tuple[Any, _Descent]:
    """Return the expansion at a point and a descent from it that keeps to nothing."""
    expansion = _expand(problem, np.asarray(point, dtype=np.float64), 1.0)
    is_free = np.ones(expansion.point.size, dtype=bool)
    nothing = np.zeros(expansion.margins.size, dtype=bool)
    descent = _Descent(
        origin=expansion.point,
        moves=[],
        is_free=is_free,
        is_kept=nothing,
        multipliers=np.zeros(expansion.margins.size),
        pulls=np.zeros(expansion.point.size),
        solution=_solve(expansion, is_free, nothing),
        short_step=np.zeros(expansion.point.size),
        upward=np.zeros((expansion.point.size, 0)),
        curvatures=np.zeros(0),
    )
    return expansion, descent


def keeping_to_the_constraint(expansion: Any, descent: _Descent) -> _Descent:
    """Return a descent that keeps to the one constraint there is, with the multiplier 1."""
    is_active = np.ones(1, dtype=bool)
    return replace(
        descent,
        is_kept=is_active,
        multipliers=np.array([1.0]),
        solution=_solve(expansion, descent.is_free, is_active),
    )


def height_over_a_parabola() -> ScaledProblem:
    """Return the cost v = p1 - 1/2 over v + (p0 - 1/2)**2 >= 0."""
    return scaled_problem(
        2,
        lambda point: point[1] - 0.5,
        [lambda point: point[1] - 0.5 + (point[0] - 0.5) ** 2],
        [False],
    )


def model_moves(problem: ScaledProblem, expansion: Any) -> Callable[..., Any]:
    """Return what tries the moves of the model at a point, where a step may get nowhere."""
    leeway = _Leeway(*_kept_ranges(expansion, None), True)
    return partial(_try_move, problem, expansion, 1.0, leeway)


def any_step() -> _Leeway:
    """Return a leeway that keeps no margin and allows a step that gets nowhere."""
    return _Leeway(np.zeros(0), np.zeros(0), True)


@pytest.mark.parametrize("start", [0.0, -0.25])
def test_a_saddle_that_a_very_small_coupling_hides_is_left(start: float) -> None:
    # The first example of issue 101: -b**2 / 2 + 1e-9 a b + q + a q over q >= 0, with a, b
    # and q from -1/2 to 1/2. At the middle q >= 0 holds q with the multiplier 1, and the
    # curvature -1 along b is behind the coupling of 1e-9 to a, which `_tangent_moves` takes
    # for a level direction. The proof of `_multipliers_once_held` is not misled, and the
    # search along b finds the lower ground. With q = 0 the cost is least where b is on a
    # limit and a on the opposite one: -1/8 - 1e-9 / 4, with the multiplier 1 + a. From
    # b = -1/4 the cost falls towards b = -1/2, so that a ends at 1/2. From the middle either
    # end is as good, and which one is found is left open.
    result = refine(hidden_saddle(), 0.5 + np.array([0.0, start, 0.0]), 1.0, 50)

    a, b, q = result.point - 0.5
    assert result.converged
    assert result.message == MESSAGE_VERIFIED
    assert (a, abs(b), q) == (-np.sign(b) * 0.5, 0.5, 0.0)
    assert start == 0.0 or b == -0.5
    assert_allclose(result.multipliers, [1.0 + a], rtol=1e-12)


def test_a_slope_that_a_coupling_to_a_held_variable_could_cancel_is_followed() -> None:
    # The third example of issue 101: 9e-8 z + q + z q over q >= 0. At the middle the slope
    # along z is 9e-8, and a move of q by 1e-7, which the constraint does not allow, would
    # cancel it through the coupling: `_tangent_moves` counts it as none. The cost falls all
    # the way to z = -1/2, where it is -4.5e-8 and the multiplier of the constraint, 1 + z,
    # is 1/2.
    problem = centred_problem(2, lambda z, q: 9.0e-8 * z + q + z * q, [lambda _z, q: q])

    result = refine(problem, np.array([0.5, 0.5]), 1.0, 50)

    assert result.converged
    assert_allclose(result.point, [0.0, 0.5], rtol=0.0, atol=0.0)
    assert_allclose(result.multipliers, [0.5], rtol=1e-12)


def test_the_saddle_under_a_bound_with_a_small_multiplier_is_left_for_a_minimum() -> None:
    # The second example of issue 101, and the example of issue 129:
    # M v + (v + w)**2 / 2 - C u**2 / 2 + H u (v + w) over v >= K u**2 / 2, with
    # M K = 0.95 C. On the bound, with w = -v - H u, the cost is
    # (M K - C - H**2) u**2 / 2 = -2.5e-4 u**2: the middle is a saddle, which the bound hides
    # by lending the curvature 0.95 C that a move within the tolerance could cancel. The
    # refinement leaves it for a lower point that meets the bound, and follows the bound
    # to where v meets its limit, 1/2, with u**2 = 1 / K. There the multiplier of the
    # bound is (C + H**2) / K, and the cost M / 2 - (C + H**2) / (2 K), which is -1.105e-8.
    #
    # The variables are zero in their own unit at the saddle, and a margin with a gradient
    # of 1 along one of them takes values 1.1e-16 apart there. A move is restored only
    # where a margin may be off by that, which the sizes of its terms do not give.
    #
    # For u below zero w = -v - H u is within its limit, and for u above zero its limit
    # stops it, 6.6e-7 short: v then ends short of its own, at a minimum that is 1.4e-14
    # higher. Which of the two a run ends at is where rounding takes it, and the
    # tolerances take both.
    small, lacking, coupling = 4.2e-7, 1.0e-2, 1.0e-4
    bend = 0.95 * lacking / small

    def cost(u: jax.Array, v: jax.Array, w: jax.Array) -> jax.Array:
        return small * v + (v + w) ** 2 / 2 - lacking * u**2 / 2 + coupling * u * (v + w)

    problem = centred_problem(3, cost, [lambda u, v, _w: v - bend * u**2 / 2])

    result = refine(problem, np.full(3, 0.5), 1.0, 50)

    u, v, w = result.point - 0.5
    least = small / 2 - (lacking + coupling**2) / (2 * bend)
    assert_allclose(least, -1.10528526e-8, rtol=1e-8)
    assert result.converged
    assert_allclose(float(cost(u, v, w)), least, rtol=1e-5)
    assert_allclose(abs(u), bend**-0.5, rtol=1e-4)
    assert_allclose(v, 0.5, rtol=0.0, atol=1e-6)
    assert_allclose(result.multipliers, [(lacking + coupling**2) / bend], rtol=1e-6)
    assert v - bend * u**2 / 2 >= -FEASIBILITY_TOLERANCE


def test_a_slope_along_a_direction_that_curves_upward_is_followed_to_the_least_of_the_model() -> (
    None
):
    # With t = b + 1e-9 a, minimize t**2 / 2 - t / 10 + q + a q over q >= 0, from the middle.
    # The gradient is -1/10 along b, and the cost is least at t = 1/10, where it is -1/200.
    # `_tangent_moves` scales a by its coupling to q, which is 1, and b by its curvature:
    # the step to the least of the model is then all but along a, a limit stops it, and what
    # is left of it is shorter than the tolerance. The point passes the test with that slope
    # left. The proof refuses it, and the search follows the slope along the direction of
    # the curvature, (1e-9, 1), by the step of the model along it: 1/10, to the minimum.
    def cost(a: jax.Array, b: jax.Array, q: jax.Array) -> jax.Array:
        along = b + 1.0e-9 * a
        return along**2 / 2 - 0.1 * along + q + a * q

    problem = centred_problem(3, cost, [lambda _a, _b, q: q])

    result = refine(problem, np.full(3, 0.5), 1.0, 50)

    a, b, q = result.point - 0.5
    assert result.converged
    assert q == 0.0
    assert_allclose(b + 1.0e-9 * a, 0.1, rtol=1e-8)
    assert_allclose(float(cost(a, b, q)), -5.0e-3, rtol=1e-12)
    assert_allclose(result.multipliers, [1.0 + a], rtol=1e-12)


def test_a_saddle_of_the_first_family_of_issue_101_is_left() -> None:
    # Minimize m v + c u v + v**2 / 2 + E u**2 / 2 over v >= K u**2 / 2 from u = v = 0, as
    # the families of issue 101 do, with m = 1e-7, c = 1/2, K = 1e5 and E = -2e-2. The
    # multiplier of the bound at the start is m, and E + m K = -1e-2 is below zero: on the
    # bound the cost is (E + m K) u**2 / 2 + c K u**3 / 2 + K**2 u**4 / 8, which falls on
    # either side of u = 0. The result is lower than the start and meets the bound.
    def cost(u: jax.Array, v: jax.Array) -> jax.Array:
        return 1.0e-7 * v + 0.5 * u * v + v**2 / 2 - 1.0e-2 * u**2

    problem = centred_problem(2, cost, [lambda u, v: v - 5.0e4 * u**2])

    result = refine(problem, np.full(2, 0.5), 1.0, 300)

    u, v = result.point - 0.5
    assert float(cost(u, v)) < 0.0
    assert v - 5.0e4 * u**2 >= -FEASIBILITY_TOLERANCE


def test_a_move_is_cut_at_the_limits_and_leaves_a_variable_on_a_limit_where_it_is() -> None:
    # From (0, 1/2, 1/4, 1) along (-1, 1/2, -1, 1/4): the first variable is on its lower limit
    # and the last on its upper one, and neither may go past. What is left, (0, 1/2, -1, 0),
    # has a largest component of 1, the whole range of a variable, and the third variable is
    # on its limit after a quarter of it. With a length of 1/10 in the place of that unit the
    # move is a tenth of what is left, which reaches no limit.
    point = np.array([0.0, 0.5, 0.25, 1.0])
    direction = np.array([-1.0, 0.5, -1.0, 0.25])

    whole = _within_limits(point, direction, None)
    short = _within_limits(point, direction, 0.1)
    nothing = _within_limits(point, np.array([-1.0, 0.0, 0.0, 2.0]), None)

    assert_allclose(whole, [0.0, 0.125, -0.25, 0.0], rtol=1e-15, atol=0.0)
    assert_allclose(short, [0.0, 0.05, -0.1, 0.0], rtol=1e-15, atol=0.0)
    assert not nothing.any()


def test_the_rounding_of_a_margin_and_of_the_value_grows_along_a_move() -> None:
    # The margin 3 p0 - 2 p1**2 + 1 at (1/2, 1/4) is 2.375, with the gradient (3, -1) and
    # the second derivative -4 along p1. Its terms are 2.375 + (3 / 2 + 1 / 4) + 1 / 8 =
    # 4.25, and along a move of the size (1/10, 1/5) they are 3 / 10 + 1 / 5 + 4 / 50 = 0.58
    # more. The cost 2 p0 p1 + p1 has the gradient (1/2, 2) there and the second derivative 2
    # between the two: its terms are 1 / 4 + 1 / 2 + 1 / 4 = 1, and 1 / 20 + 2 / 5 + 1 / 25
    # = 0.49 more along the move. The margin may be off by 64 rounding errors of its terms.
    problem = scaled_problem(
        2,
        lambda point: 2.0 * point[0] * point[1] + point[1],
        [lambda point: 3.0 * point[0] - 2.0 * point[1] ** 2 + 1.0],
        [False],
    )
    expansion = _expand(problem, np.array([0.5, 0.25]), 1.0)
    size = np.array([0.1, 0.2])

    assert_allclose(_margin_allowances(expansion, size), [64.0 * EPSILON * 4.83], rtol=1e-14)
    assert_allclose(_value_terms(expansion, size), 1.49, rtol=1e-14)
    assert_allclose(_value_terms(expansion, np.zeros(2)), 1.0, rtol=1e-14)


def test_the_moves_of_a_lagrangian_that_curves_downward_go_both_ways() -> None:
    # -b**2 / 2 + 1e-9 a b + q + a q over q >= 0 at the middle, where q >= 0 holds q with
    # the multiplier 1. Along a and b the Lagrangian has the second derivatives [[0, 1e-9],
    # [1e-9, -1]]: -1 along (-1e-9, 1), all but exactly, and 1e-18 across it, which is no
    # curvature beside its error. There is no slope. The one direction that falls is the
    # first, either way, as far as the limits of b: 1/2.
    expansion, working, candidate = whole_set(hidden_saddle(), np.full(3, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert_allclose(descent.origin, [0.5, 0.5, 0.5], rtol=0.0, atol=0.0)
    assert len(descent.moves) == 2
    for move, way in zip(descent.moves, (1.0, -1.0), strict=True):
        along = move * np.sign(descent.moves[0][1]) * way
        assert_allclose(along, [-5.0e-10, 0.5, 0.0], rtol=1e-9, atol=1e-24)
    assert descent.is_free.tolist() == [True, True, True]
    assert descent.is_kept.tolist() == [True]
    assert_allclose(descent.multipliers, [1.0], rtol=1e-15)
    assert not descent.pulls.any()


def test_a_slope_along_a_level_direction_gives_one_move_downhill_to_the_limit() -> None:
    # 9e-8 z + q + z q over q >= 0 at the middle: along z, which the constraint leaves open,
    # the Lagrangian has no curvature and the slope 9e-8. The move is downhill, to z = -1/2.
    problem = centred_problem(2, lambda z, q: 9.0e-8 * z + q + z * q, [lambda _z, q: q])
    expansion, working, candidate = whole_set(problem, np.full(2, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert len(descent.moves) == 1
    assert_allclose(descent.moves[0], [-0.5, 0.0], rtol=0.0, atol=0.0)


def test_a_slope_along_an_upward_direction_gives_the_step_to_the_least_of_the_model() -> None:
    # (b - 1/100)**2 / 2 + 4 a**2 at a = b = 0, where nothing holds the point. The slope is
    # -1/100 along b, where the curvature is 1, and none along a. The stationary point of the
    # model is 1/100 away, further than the tolerance, so that the moves start from the
    # point itself: one, along b, of the length 1/100 at which the model is least.
    problem = centred_problem(2, lambda a, b: (b - 0.01) ** 2 / 2 + 4.0 * a**2)
    expansion, working, candidate = whole_set(problem, np.full(2, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert_allclose(descent.origin, [0.5, 0.5], rtol=0.0, atol=0.0)
    assert len(descent.moves) == 1
    assert_allclose(descent.moves[0], [0.0, 0.01], rtol=1e-12, atol=1e-18)
    # No limit holds a variable here: the slope along b is no pull on one.
    assert not descent.pulls.any()


def test_slopes_along_several_upward_directions_give_the_step_to_the_least_together_first() -> None:
    # (b - 1/100)**2 / 2 + 2 (c - 3/100)**2 at b = c = 0, where nothing holds the point. The
    # curvatures are 1 along b and 4 along c, and the slopes -1/100 and -12/100: the model is
    # least 1/100 along b and 3/100 along c. The first move goes to where it is least along
    # both, and the two that follow along one each.
    problem = centred_problem(2, lambda b, c: (b - 0.01) ** 2 / 2 + 2.0 * (c - 0.03) ** 2)
    expansion, working, candidate = whole_set(problem, np.full(2, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert len(descent.moves) == 3
    assert_allclose(descent.moves[0], [0.01, 0.03], rtol=1e-12, atol=1e-18)
    assert_allclose(descent.moves[1], [0.01, 0.0], rtol=1e-12, atol=1e-18)
    assert_allclose(descent.moves[2], [0.0, 0.03], rtol=1e-12, atol=1e-18)

    # With the least along b at 0.6, past the limit at 1/2, every move with b in it is cut
    # where b meets the limit: after 5/6 of the way, which is 1/40 along c.
    wide = centred_problem(2, lambda b, c: (b - 0.6) ** 2 / 2 + 2.0 * (c - 0.03) ** 2)
    expansion, working, candidate = whole_set(wide, np.full(2, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert len(descent.moves) == 3
    assert_allclose(descent.moves[0], [0.5, 0.025], rtol=1e-12, atol=1e-18)
    assert_allclose(descent.moves[1], [0.5, 0.0], rtol=1e-12, atol=1e-18)
    assert_allclose(descent.moves[2], [0.0, 0.03], rtol=1e-12, atol=1e-18)

    # With the least along b at -1/100 the slope along b is upward, and each step with b in it
    # goes the other way: every step is downhill, whatever the signs of the slopes.
    back = centred_problem(2, lambda b, c: (b + 0.01) ** 2 / 2 + 2.0 * (c - 0.03) ** 2)
    expansion, working, candidate = whole_set(back, np.full(2, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert len(descent.moves) == 3
    assert_allclose(descent.moves[0], [-0.01, 0.03], rtol=1e-12, atol=1e-18)
    assert_allclose(descent.moves[1], [-0.01, 0.0], rtol=1e-12, atol=1e-18)
    assert_allclose(descent.moves[2], [0.0, 0.03], rtol=1e-12, atol=1e-18)


def test_the_step_to_the_least_together_comes_before_every_other_move() -> None:
    # -a**2 / 2 + 9e-8 z + (b - 1/100)**2 / 2 + 2 (c - 3/100)**2 at the middle. The step to
    # the least along b and c together comes first, with nothing of a or z in it. The
    # curvature -1 along a gives a move each way to its limits, and the slope along z, which
    # is level, a move downhill to its limit: those follow, by their curvatures, and then the
    # two steps along b and along c alone.
    problem = centred_problem(
        4,
        lambda a, z, b, c: -(a**2) / 2 + 9.0e-8 * z + (b - 0.01) ** 2 / 2 + 2.0 * (c - 0.03) ** 2,
    )
    expansion, working, candidate = whole_set(problem, np.full(4, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert len(descent.moves) == 6
    assert_allclose(descent.moves[0], [0.0, 0.0, 0.01, 0.03], rtol=1e-12, atol=1e-18)
    assert sorted(move[0] for move in descent.moves[1:3]) == [-0.5, 0.5]
    assert_allclose(descent.moves[3], [0.0, -0.5, 0.0, 0.0], rtol=0.0, atol=0.0)
    assert_allclose(descent.moves[4], [0.0, 0.0, 0.01, 0.0], rtol=1e-12, atol=1e-18)
    assert_allclose(descent.moves[5], [0.0, 0.0, 0.0, 0.03], rtol=1e-12, atol=1e-18)
    assert_allclose(descent.short_step, np.zeros(4), rtol=0.0, atol=0.0)
    # The directions that curve upward are b and c, with the curvatures 1 and 4.
    assert_allclose(np.abs(descent.upward), np.eye(4)[:, 2:], rtol=0.0, atol=1e-12)
    assert_allclose(descent.curvatures, [1.0, 4.0], rtol=1e-12)


BACK_AND_FORTH_CURVATURE = {
    (0, 0): 1.642391049991678e-20,
    (1, 1): 1.0,
    (3, 3): 0.3704293234190555,
    (4, 4): 148.1184758829748,
    (0, 1): 1.2815580556462036e-10,
    (0, 2): 0.18238322877752494,
    (2, 3): 1.6933992118915056e-05,
    (0, 4): 2.4138942223575948e-08,
}
BACK_AND_FORTH_SLOPE = np.array(
    [
        -0.03830049451904845,
        -0.4782264435244293,
        0.04032059688486839,
        -0.10001947346148997,
        -100.72056361925124,
    ]
)


def test_steps_to_the_least_along_two_directions_are_not_taken_back_one_by_one() -> None:
    # A problem that the review of the change found by search (seed 51001020 of its script):
    # x H x / 2 + g x over x2 >= 0.21 in five scaled variables, with the numbers above. Along
    # x1 and x4 the cost curves upward, by 1 and by 148, and x0 is coupled to both by 1e-10
    # and 2e-8, far less. The ordinary step from the start ends 2.4e-4 short along x1 and
    # 3.1e-4 off along x4, at a point that passes the test. Taken one at a time, the step to
    # the least along x1 was taken back by the ordinary step that followed it, all but one
    # part in 240, and the refinement had not ended after 300 steps. Together they end it.
    #
    # With x2 on its bound the cost is a sum of squares of x1, x3 and x4 but for what x0
    # adds, and x0 changes the least by less than 1e-15 over its whole range: each of the
    # three is least where its own slope vanishes, with x0 where it starts.
    curvature = np.zeros((5, 5))
    for (row, column), second in BACK_AND_FORTH_CURVATURE.items():
        curvature[row, column] = curvature[column, row] = second
    matrix, slope = jnp.asarray(curvature), jnp.asarray(BACK_AND_FORTH_SLOPE)
    problem = scaled_problem(
        5,
        lambda point: point @ matrix @ point / 2 + slope @ point,
        [lambda point: point[2] - 0.21],
        [False],
    )
    start = np.array([0.78, 0.42, 0.21, 0.27, 0.68])
    least = start.copy()
    for index in (1, 3, 4):
        others = curvature[index] @ np.where(np.arange(5) == index, 0.0, start)
        least[index] = -(BACK_AND_FORTH_SLOPE[index] + others) / curvature[index, index]

    result = refine(problem, start, 1.0, 300)

    def cost(point: Any) -> float:
        return float(problem.objective_and_gradient(jnp.asarray(point))[0])

    assert result.converged
    assert result.step_count < 30
    assert_allclose(cost(result.point), cost(least), rtol=0.0, atol=1e-11)
    assert_allclose(result.point[[1, 3, 4]], least[[1, 3, 4]], rtol=0.0, atol=1e-6)


def test_a_step_to_the_least_is_a_move_only_beyond_the_tolerance_on_a_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (b - offset)**2 / 2 at b = 0: the model is least `offset` along b, where the curvature
    # is 1. A step of 0.9e-7 moves no scaled variable by more than the 1e-7 from which a step
    # of the refinement counts. It is no move, and is kept as the short step, whose end a
    # lower point has to beat. A step of 1.1e-7 is a move, and there is then no short step.
    # At the minimum there is neither. The moves are made from the point itself here: from
    # the point of the proof, which is where the model is least, there is nothing left of
    # the first step.
    assert 0.9e-7 < POINT_TOLERANCE < 1.1e-7
    for offset, is_a_move in ((0.9e-7, False), (1.1e-7, True), (0.0, False)):
        problem = centred_problem(1, lambda b, offset=offset: (b - offset) ** 2 / 2)
        expansion, working, candidate = whole_set(problem, np.array([0.5]))

        from_the_proof = _falling_moves(expansion, working.limit_sign, candidate)
        with monkeypatch.context() as patched:
            patched.setattr(active_set, "_held_point", lambda *_: None)
            from_the_point = _falling_moves(expansion, working.limit_sign, candidate)

        steps = [offset] if is_a_move else []
        short = 0.0 if is_a_move else offset
        assert_allclose([move[0] for move in from_the_point.moves], steps, rtol=1e-9)
        assert_allclose(from_the_point.short_step, [short], rtol=1e-9, atol=1e-30)
        assert_allclose(from_the_point.origin, [0.5], rtol=0.0, atol=0.0)
        if not is_a_move:
            assert from_the_proof.moves == []
            assert_allclose(from_the_proof.origin, [0.5 + offset], rtol=1e-15)
            assert_allclose(from_the_proof.short_step, [0.0], rtol=0.0, atol=1e-15)


def test_steps_that_are_short_alone_are_a_move_where_they_are_long_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With s = (b + c) / sqrt(2) and d = (b - c) / sqrt(2), the cost (s - h)**2 / 2 +
    # 2 (d - h)**2 has its least h along s and h along d. For h = 0.8e-7 sqrt(2) each of
    # those steps moves b and c by 0.8e-7, which is no move. Together they move b by 1.6e-7
    # and c not at all: that is a move, the only one, and there is no short step. For
    # h = 0.4e-7 sqrt(2) the step together moves b by 0.8e-7, and is the short step.
    monkeypatch.setattr(active_set, "_held_point", lambda *_: None)
    root = float(np.sqrt(2.0))
    for share, is_a_move in ((0.8e-7, True), (0.4e-7, False)):
        least = share * root

        def cost(b: jax.Array, c: jax.Array, least: float = least) -> jax.Array:
            return ((b + c) / root - least) ** 2 / 2 + 2.0 * ((b - c) / root - least) ** 2

        expansion, working, candidate = whole_set(centred_problem(2, cost), np.full(2, 0.5))

        descent = _falling_moves(expansion, working.limit_sign, candidate)

        together = np.array([2.0 * share, 0.0])
        assert len(descent.moves) == int(is_a_move)
        if is_a_move:
            assert_allclose(descent.moves[0], together, rtol=1e-7, atol=1e-15)
            assert_allclose(descent.short_step, np.zeros(2), rtol=0.0, atol=0.0)
        else:
            assert_allclose(descent.short_step, together, rtol=1e-7, atol=1e-15)


@pytest.mark.parametrize("is_limit", [True, False])
def test_a_pull_or_a_multiplier_of_the_wrong_sign_counts_as_no_hold(is_limit: bool) -> None:
    # z - 9e-8 q + z q over z >= 0, with z from -1/2 to 1/2 and q from 0, at z = q = 0. The
    # cost falls along q by 9e-8, which is within what a move of z by 1e-7 would cancel: the
    # bound on q, its lower limit or the inequality q >= 0, counts as holding q with a pull
    # that is negative within the tolerance. With that pull counted as zero the slope along
    # q is -9e-8, along a level direction, and the move is to the upper limit of q: the
    # whole range of the scaled variable where q begins on its limit, and half of it where q
    # runs from -1/2.
    lowest = 0.0 if is_limit else -0.5
    start = np.array([0.5, 0.0 if is_limit else 0.5])

    def of_the_point(function: Callable[..., jax.Array]) -> ScalarFunction:
        return lambda point: function(point[0] - 0.5, lowest + (0.5 - lowest) * point[1])

    margins = [lambda z, _q: z] + ([] if is_limit else [lambda _z, q: q])
    problem = scaled_problem(
        2,
        of_the_point(lambda z, q: z - 9.0e-8 * q + z * q),
        [of_the_point(margin) for margin in margins],
        [False] * len(margins),
    )
    problem = replace(problem, offsets=np.array([-0.5, lowest / (0.5 - lowest)]))
    expansion, working, candidate = whole_set(problem, start)

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert len(descent.moves) == 1
    assert_allclose(descent.moves[0], [0.0, 1.0 - start[1]], rtol=0.0, atol=0.0)
    assert_allclose(descent.multipliers, [1.0, 0.0][: len(margins)], rtol=1e-15, atol=0.0)
    assert not descent.pulls.any()
    assert descent.is_kept.tolist() == [True, False][: len(margins)]
    # A variable that its limit does not clearly hold may move while a trial is restored.
    assert descent.is_free.tolist() == [True, True]


def allowance_of(expansion: Any, size: Any) -> np.ndarray:
    """Return what a margin may be off at a trial, by its terms and by the variables."""
    of_the_variables = EPSILON * (np.abs(expansion.jacobian) @ np.abs(expansion.point))
    return np.asarray(of_the_variables + _margin_allowances(expansion, np.asarray(size)))


def test_a_trial_meets_an_inequality_that_the_move_does_not_keep_to_from_inside() -> None:
    # Minimize -p over 0.8 - p >= 0 from p = 1/2, along a move to p = 0.9. Its end violates
    # the constraint by 0.1, and one Newton step puts the margin where it is asked for: at
    # twice what it may be off, so that it is not negative whatever its rounding. A quarter of
    # the move is taken back, which is less than half. A move that ended on the limit would
    # leave the variable there, and nothing to restore the constraint with.
    problem = scaled_problem(1, lambda point: -point[0], [lambda point: 0.8 - point[0]], [False])
    expansion, descent = descent_of(problem, [0.5])
    move = np.array([0.4])

    trial = _trial(problem, expansion, 1.0, descent, move, 1.0, 0.0)

    (allowance,) = allowance_of(expansion, move)
    assert trial is not None
    margin = 0.8 - trial.point[0]
    assert 1.5 * allowance <= margin <= 2.5 * allowance
    assert_allclose(trial.lagrangian, -0.8, rtol=1e-12)
    assert_allclose(trial.priced, -0.8, rtol=1e-12)
    # The terms of the cost are 1/2 at the start and 0.3 more at the trial, and a change
    # counts as none within 64 rounding errors of the two values, 0.8 and 1/2, and of those
    # terms. Rounding the variable, which is 0.8 there, changes the cost by one rounding
    # error of 0.8 times the slope 1.
    assert_allclose(trial.noise, 64.0 * EPSILON * (0.8 + 0.5 + 0.8), rtol=1e-12)
    assert_allclose(trial.drift, EPSILON * 0.8, rtol=1e-12)


def test_a_trial_that_the_constraints_take_back_is_none_but_at_the_start_of_the_move() -> None:
    # The same cost over 1/2 - p >= 0, from p = 1/2: the constraint stops the move at once.
    # Every part of it is taken back whole, and is no trial. At the start itself, where
    # nothing is taken of the move, the point is only put inside the constraint.
    problem = scaled_problem(1, lambda point: -point[0], [lambda point: 0.5 - point[0]], [False])
    expansion, descent = descent_of(problem, [0.5])
    move = np.array([0.5])

    start = _trial(problem, expansion, 1.0, descent, move, 0.0, 0.0)
    parts = [
        _trial(problem, expansion, 1.0, descent, move, 0.5**power, 0.0) for power in (0, 10, 30)
    ]

    assert parts == [None, None, None]
    assert start is not None
    assert 0.0 < 0.5 - start.point[0] < 1.0e-13

    # A move to 0.9 that a bound at 0.66 takes back by six tenths is no trial, and one that
    # a bound at 0.74 takes back by four tenths is.
    def below(bound: float) -> ScalarFunction:
        return lambda point: bound - point[0]

    for bound, is_tried in ((0.66, False), (0.74, True)):
        stopped = scaled_problem(1, lambda point: -point[0], [below(bound)], [False])
        expansion, descent = descent_of(stopped, [0.5])
        trial = _trial(stopped, expansion, 1.0, descent, np.array([0.4]), 1.0, 0.0)
        assert (trial is not None) == is_tried


def test_a_part_is_not_charged_with_what_restoring_the_start_of_the_move_takes() -> None:
    # Minimize p1 over p1 >= 1/2, which a move along p0 keeps to, from a start that is 1e-9
    # inside the bound: as far as a constraint may be off and still count as held. Restoring
    # the start puts it on the bound, 1e-9 away. So does restoring the part 2**-30 of a move
    # of 1/2, which is 4.7e-10 long: that is twice the part, and none of it is taken back
    # along the move. Told what the start took, the part is a trial, and it is none if it is
    # told nothing, or half of it: 5e-10 and half of the part come to 7.3e-10.
    problem = scaled_problem(2, lambda point: point[1], [lambda point: point[1] - 0.5], [False])
    expansion, descent = descent_of(problem, [0.5, 0.5])
    inside = np.array([0.5, 0.5 + 1.0e-9])
    kept = replace(keeping_to_the_constraint(expansion, descent), origin=inside)
    move, part = np.array([0.5, 0.0]), 0.5**30

    start = _trial(problem, expansion, 1.0, kept, move, 0.0, 0.0)
    assert start is not None
    told = _trial(problem, expansion, 1.0, kept, move, part, start.taken_back)

    assert_allclose(start.point, [0.5, 0.5], rtol=0.0, atol=1e-14)
    assert_allclose(start.taken_back, 1.0e-9, rtol=1e-4)
    assert told is not None
    assert_allclose(told.point, [0.5 + 0.5 * part, 0.5], rtol=0.0, atol=1e-14)
    assert_allclose(told.taken_back, 1.0e-9, rtol=1e-4)
    assert _trial(problem, expansion, 1.0, kept, move, part, 0.0) is None
    assert _trial(problem, expansion, 1.0, kept, move, part, 0.5e-9) is None
    # A part that is taken back whole is still none: with the bound p0 <= 1/2 kept to as
    # well, the whole move comes back to its start, 1/2 away, and what the start took is 1e-9.
    stopped = scaled_problem(
        2,
        lambda point: point[1],
        [lambda point: point[1] - 0.5, lambda point: 0.5 - point[0]],
        [False, False],
    )
    expansion, descent = descent_of(stopped, [0.5, 0.5])
    both = replace(descent, origin=inside, is_kept=np.array([True, True]))
    assert _trial(stopped, expansion, 1.0, both, move, 1.0, 1.0e-9) is None


def test_a_saddle_is_left_from_a_start_that_is_inside_the_bound_which_holds_it() -> None:
    # The first example of issue 101 with one more variable, found by the review of the
    # change: -b**2 / 2 + 1e-9 a b + q + a q + w**2 / 2 + 1e-7 b w over q >= 0, from b = 1e-9
    # and q = 1e-9. The bound counts as held there, and restoring any trial puts q on it,
    # 1e-9 away, which is more than the shortest parts of a move are long: charged to them,
    # it ended every search before it began, and the result was converged at a cost of 1e-9
    # beside the saddle. With q = 0 and w = -1e-7 b the cost is -(1 + 1e-14) b**2 / 2 +
    # 1e-9 a b, which is least in two corners, b = 1/2 with a = -1/2 and the reverse:
    # -1/8 - 2.5e-10, to the 1e-15 that the term of w adds.
    problem = centred_problem(
        4,
        lambda a, b, q, w: -(b**2) / 2 + 1.0e-9 * a * b + q + a * q + w**2 / 2 + 1.0e-7 * b * w,
        [lambda _a, _b, q, _w: q],
    )
    start = 0.5 + np.array([0.0, 1.0e-9, 1.0e-9, 0.0])

    result = refine(problem, start, 1.0, 100)

    cost = float(problem.objective_and_gradient(jnp.asarray(result.point))[0])
    assert result.converged
    assert_allclose(cost, -0.125 - 2.5e-10, rtol=0.0, atol=1e-13)


def test_a_slope_is_followed_beside_an_inequality_whose_margin_is_known_coarsely() -> None:
    # The third example of issue 101, 9e-8 z + q + z q over q >= 0, with one more inequality
    # that holds nothing and is not in the cost: r + 1e6 w**2 / 2 >= 0, found by the review
    # of the change. In variables that are 1/2 at the start, the terms of that margin are
    # of 1.25e5, its second derivative of 1e6 times 1/2 squared and halved, and it is known
    # to 64 rounding errors of them, 1.8e-9. A trial meets it from inside by twice that,
    # which moves the start of every move 3.6e-9: more than the shortest part of a move of
    # 1/2 is long, 4.7e-10. Charged to the parts, it ended every search before it began,
    # and the start was converged. The least is that of the example, -4.5e-8 at z = -1/2,
    # with the multipliers 1/2 and 0.
    problem = scaled_problem(
        4,
        lambda point: 9.0e-8 * (point[0] - 0.5) + (point[1] - 0.5) * (point[0] + 0.5),
        [
            lambda point: point[1] - 0.5,
            lambda point: point[2] - 0.5 + 1.0e6 * (point[3] - 0.5) ** 2 / 2,
        ],
        [False, False],
    )

    result = refine(problem, np.full(4, 0.5), 1.0, 100)

    cost = float(problem.objective_and_gradient(jnp.asarray(result.point))[0])
    assert result.converged
    assert_allclose(cost, -4.5e-8, rtol=1e-9)
    assert_allclose(result.multipliers, [0.5, 0.0], rtol=1e-9, atol=1e-12)


def test_a_trial_whose_constraints_cannot_be_restored_is_none() -> None:
    # As the first of these, with no variable free to move while the constraints are
    # restored: the end of the move violates the constraint, and stays there. Half of the
    # move ends at 0.7, which meets it. And the whole way to the limit, with the variable
    # free, puts the variable on the limit, where it stays as well.
    problem = scaled_problem(1, lambda point: -point[0], [lambda point: 0.8 - point[0]], [False])
    expansion, descent = descent_of(problem, [0.5])
    held = replace(descent, is_free=np.array([False]))
    move = np.array([0.4])

    assert _trial(problem, expansion, 1.0, held, move, 1.0, 0.0) is None
    assert _trial(problem, expansion, 1.0, held, move, 0.5, 0.0) is not None
    assert _trial(problem, expansion, 1.0, descent, np.array([0.5]), 1.0, 0.0) is None


def test_what_the_rounding_of_a_kept_constraint_buys_is_added_to_the_value() -> None:
    # Minimize v = p1 - 1/2 over v + (p0 - 1/2)**2 >= 0, which holds the point (1/2, 1/2)
    # with the multiplier 1 and which a move along p0 keeps to. A trial is restored to within
    # what the margin may be off, 64 rounding errors of its terms and one of the variables:
    # here the start of the move is 2e-15 below the constraint, within that, and is left
    # there. Its cost is 2e-15 lower than any point on the constraint has, which is the
    # violation times the multiplier, and the price adds that and what the rounding of the
    # margin itself could hide: the price is not below zero. The Lagrangian, which takes the
    # multiplier times the margin off the value, is zero.
    problem = height_over_a_parabola()
    expansion, descent = descent_of(problem, [0.5, 0.5])
    below = np.array([0.5, 0.5 - 2.0e-15])
    kept = replace(keeping_to_the_constraint(expansion, descent), origin=below)

    trial = _trial(problem, expansion, 1.0, kept, np.array([0.5, 0.0]), 0.0, 0.0)

    (allowance,) = allowance_of(expansion, np.zeros(2))
    (of_the_terms,) = _margin_allowances(expansion, np.zeros(2))
    assert allowance > 2.0e-15
    assert trial is not None
    assert_allclose(trial.point, below, rtol=0.0, atol=0.0)
    assert_allclose(trial.lagrangian, 0.0, rtol=0.0, atol=1.0e-30)
    # The value is -2e-15, and the price adds the multiplier 1 times the violation, 2e-15,
    # and times the 64 rounding errors of the terms of the margin, which are 1/2 for its
    # gradient along p1 and 1/4 for its second derivative along p0.
    assert_allclose(of_the_terms, 64.0 * EPSILON * 0.75, rtol=1e-12)
    assert_allclose(trial.priced, of_the_terms, rtol=1e-6)


def test_an_equality_that_is_off_zero_from_above_counts_as_violated_in_the_price() -> None:
    # The cost v = p1 - 1/2 over the equality v + (p0 - 1/2)**2 = 0, with the multiplier 1,
    # from a start nine rounding errors of 1 above it, 2e-15: within what the margin may be
    # off, so that it is left there. For an inequality that would be no violation. An
    # equality is off by it, and the price adds the multiplier times that to the value, which
    # is as much again, with the 64 rounding errors of the terms of the margin, 3/4.
    problem = replace(height_over_a_parabola(), is_equality=np.array([True]))
    expansion, descent = descent_of(problem, [0.5, 0.5])
    above = np.array([0.5, 0.5 + 9.0 * EPSILON])
    kept = replace(keeping_to_the_constraint(expansion, descent), origin=above)

    trial = _trial(problem, expansion, 1.0, kept, np.array([0.5, 0.0]), 0.0, 0.0)

    (of_the_terms,) = _margin_allowances(expansion, np.zeros(2))
    assert trial is not None
    assert_allclose(trial.point, above, rtol=0.0, atol=0.0)
    assert_allclose(of_the_terms, 64.0 * EPSILON * 0.75, rtol=1e-12)
    assert_allclose(trial.priced, of_the_terms + 18.0 * EPSILON, rtol=1e-12)


def test_the_drift_of_a_trial_counts_the_slope_as_the_curvature_changes_it_along_the_move() -> None:
    # 4 (p - 1/4)**2 from p = 1/2, where the slope is 2 and the curvature 8, along a move to
    # p = 3/4. The slope is at most 2 + 8 / 4 = 4 on the way, and rounding the variable,
    # which is 3/4 at the end, changes the cost by one rounding error of 3/4 times that.
    problem = scaled_problem(1, lambda point: 4.0 * (point[0] - 0.25) ** 2)
    expansion, descent = descent_of(problem, [0.5])

    trial = _trial(problem, expansion, 1.0, descent, np.array([0.25]), 1.0, 0.0)

    assert trial is not None
    assert_allclose(trial.point, [0.75], rtol=0.0, atol=0.0)
    assert_allclose(trial.drift, EPSILON * 4.0 * 0.75, rtol=1e-12)


PARTS = [0.0] + [0.5**power for power in range(30, -1, -1)]


def lower_point_of(
    monkeypatch: pytest.MonkeyPatch, given: dict[float | None, Any], **options: Any
) -> Any:
    """Search a move whose trials are made by hand, and return what is found and what was asked.

    A part of the move that is not in ``given`` has the trial under None, which is no trial
    if that is missing too. The point is at 1/2, with a lowest value so far of 10 and a
    leeway that allows a step which gets nowhere, unless the options say otherwise. What each
    trial is told that restoring the start of the move took is added to the list under
    ``settled``, if there is one.
    """
    asked: list[float] = []

    def trial(*request: Any) -> Any:
        asked.append(request[5])
        options.get("settled", []).append(request[6])
        return given.get(request[5], given.get(None))

    monkeypatch.setattr(active_set, "_trial", trial)
    problem = scaled_problem(1, lambda point: point[0])
    expansion, descent = descent_of(problem, [0.5])
    leeway = _Leeway(np.zeros(0), np.zeros(0), options.get("is_idle_allowed", True))
    lowest_value = options.get("lowest_value", 10.0)
    along = replace(descent, moves=[np.array([0.5])])
    found = _lowest_point(problem, expansion, 1.0, leeway, lowest_value, along)
    return found, asked


def tried(place: float, priced: float, lagrangian: float = 0.0, taken_back: float = 0.0) -> _Trial:
    """Return a trial at a place, with a noise of 1/4 and a drift of 1/4."""
    return _Trial(np.array([place]), priced, lagrangian, 0.25, 0.25, taken_back)


def test_a_move_is_searched_from_its_shortest_part_to_the_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every part has a trial here, none of them lower than the start of the move by more than
    # the noise of 1/4: the start, then 31 parts from 2**-30 of the move to the whole, each
    # twice the one before, and no point.
    found, asked = lower_point_of(monkeypatch, {None: tried(0.6, 9.8), 0.0: tried(0.5, 10.0)})

    assert found is None
    assert asked == PARTS
    assert len(asked) == 32


def test_the_lowest_trial_below_every_point_before_is_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Three trials at 1/8, 1/4 and 1/2 of the move with prices of -1, -3 and -2, where the
    # start of the move has 0. The lowest is the one at 1/4. It counts if it is below the
    # lowest value that a feasible point has had, and below the start of the move, by more
    # than its noise of 1/4: below -2.5 it is, below -2.9 not, and neither is another. A
    # trial that is 0.2 lower than the start of the move, within that noise, is no lower one.
    given = {None: tried(0.6, 5.0), 0.0: tried(0.5, 0.0)}
    given |= {0.125: tried(0.6, -1.0), 0.25: tried(0.7, -3.0), 0.5: tried(0.8, -2.0)}

    lowest, _ = lower_point_of(monkeypatch, given)
    below_the_start, _ = lower_point_of(monkeypatch, given | {0.0: tried(0.5, -2.5)})
    not_below_the_start, _ = lower_point_of(monkeypatch, given | {0.0: tried(0.5, -2.9)})
    below_the_points_before, _ = lower_point_of(monkeypatch, given, lowest_value=-2.5)
    not_below_them, _ = lower_point_of(monkeypatch, given, lowest_value=-2.9)
    within_the_noise, _ = lower_point_of(
        monkeypatch, {None: tried(0.6, -0.2), 0.0: tried(0.5, 0.0)}
    )

    assert_allclose(lowest, [0.7], rtol=0.0, atol=0.0)
    assert_allclose(below_the_start, [0.7], rtol=0.0, atol=0.0)
    assert not_below_the_start is None
    assert_allclose(below_the_points_before, [0.7], rtol=0.0, atol=0.0)
    assert not_below_them is None
    assert within_the_noise is None


def test_every_part_is_told_what_restoring_the_start_of_the_move_took(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The start of the move is asked first, and told nothing. Restoring it took 1/16 here,
    # which every part is told. With no trial at the start nothing is known, and they are
    # told nothing.
    settled: list[float] = []
    given = {None: tried(0.6, 9.8), 0.0: tried(0.5, 10.0, taken_back=0.0625)}

    lower_point_of(monkeypatch, given, settled=settled)

    assert settled == [0.0] + 31 * [0.0625]
    settled.clear()
    lower_point_of(monkeypatch, {None: tried(0.6, 9.8), 0.0: None}, settled=settled)
    assert settled == 32 * [0.0]


def test_the_search_ends_where_the_constraints_are_not_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A trial at 1/8 of the move is lower, by 1, there is none at 1/4, and one at 1/2 is lower
    # by 5. What lies past a part that the constraints refuse may be another valley: the
    # search ends there, with the point at 1/8.
    given: dict[float | None, Any] = {None: tried(0.6, 10.0), 0.0: tried(0.5, 10.0)}
    given |= {0.125: tried(0.6, 9.0), 0.25: None, 0.5: tried(0.8, 5.0)}

    found, asked = lower_point_of(monkeypatch, given)

    assert_allclose(found, [0.6], rtol=0.0, atol=0.0)
    assert asked[-1] == 0.25


def test_the_search_ends_where_the_lagrangian_is_above_its_level_at_the_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The Lagrangian is 0 at the start of the move. At 1/8 it is 0.4 higher, which is within
    # the noise and the drift of that trial, 1/4 each. At 1/4 it is 0.6 higher, which is not:
    # the model that the move comes from says that it falls, and holds no more. The lower
    # points at 1/4 and at 1/2 are not taken. With no trial at the start, the level is that of
    # the first trial there is, at 2**-30, which is 0.2 here: 0.6 is then within reach.
    given = {None: tried(0.6, 10.0, 0.2), 0.0: tried(0.5, 10.0, 0.0)}
    given |= {0.125: tried(0.6, 9.0, 0.4), 0.25: tried(0.7, 5.0, 0.6), 0.5: tried(0.8, 6.0, 0.1)}

    found, asked = lower_point_of(monkeypatch, given)
    without_a_start, all_asked = lower_point_of(monkeypatch, given | {0.0: None})

    assert_allclose(found, [0.6], rtol=0.0, atol=0.0)
    assert asked[-1] == 0.25
    assert_allclose(without_a_start, [0.7], rtol=0.0, atol=0.0)
    assert all_asked == PARTS


def test_a_trial_within_the_tolerance_of_the_point_is_a_step_that_gets_nowhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The one lower trial is 5e-8 from the point, which is at 1/2: closer than the tolerance
    # on a step. It is taken while such a step is allowed, and not once it is not.
    assert POINT_TOLERANCE > 5.0e-8
    given = {None: tried(0.6, 10.0), 0.0: tried(0.5, 10.0), 0.25: tried(0.5 + 5.0e-8, 5.0)}

    allowed, _ = lower_point_of(monkeypatch, given)
    refused, _ = lower_point_of(monkeypatch, given, is_idle_allowed=False)

    assert_allclose(allowed, [0.5 + 5.0e-8], rtol=0.0, atol=0.0)
    assert refused is None


def test_a_search_does_not_cross_a_rise_to_a_lower_valley() -> None:
    # With t the variable less 1/2, the cost -t / 1000 + t**2 - 4 t**4 falls from t = 0 to
    # about t = 5e-4, where it is -2.5e-7, rises to 0.047 at t = 1/4, and is -5e-4 at the
    # limit t = 1/2, far lower. The move is the whole way to that limit, as that of a level
    # direction with a slope is. The search takes the lowest part before the rise, and not
    # the limit: 2**-10 of the move, at t = 4.9e-4.
    def cost(along: Any) -> Any:
        return -along / 1000.0 + along**2 - 4.0 * along**4

    problem = centred_problem(1, cost)
    expansion, descent = descent_of(problem, [0.5])

    along = replace(descent, moves=[np.array([0.5])])
    found = _lowest_point(problem, expansion, 1.0, any_step(), 0.0, along)

    assert found is not None
    assert float(cost(0.5)) < float(cost(found[0] - 0.5)) < -2.0e-7
    assert_allclose(found, [0.5 + 2.0**-11], rtol=0.0, atol=0.0)


def test_a_search_does_not_jump_a_stretch_that_violates_a_constraint() -> None:
    # Minimize -p over (p - 0.55) (p - 0.95) >= 0 from p = 1/2, along the whole way to the
    # upper limit: the cost falls all the way, and between 0.55 and 0.95 the constraint is
    # violated. The part that ends at 0.5625 is brought back to the near end of that stretch,
    # which is less than half of it. The next, to 0.625, is brought back by more than half,
    # and the search ends, although the limit meets the constraint and is the lowest point.
    problem = scaled_problem(
        1, lambda point: -point[0], [lambda point: (point[0] - 0.55) * (point[0] - 0.95)], [False]
    )
    expansion, descent = descent_of(problem, [0.5])

    along = replace(descent, moves=[np.array([0.5])])
    found = _lowest_point(problem, expansion, 1.0, any_step(), -0.5, along)

    assert found is not None
    assert 0.549 < found[0] < 0.55


def test_a_lower_point_is_looked_for_only_where_the_proof_does_not_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # At the saddle of issue 101 the proof refuses the working set that passes the test, and
    # the two moves along which its Lagrangian falls are given to the search, whose point
    # is the one to move to. At a minimum that the proof holds for, b**2 / 2 + q over q >= 0
    # at the middle, nothing is searched.
    expansion, working, candidate = whole_set(hidden_saddle(), np.full(3, 0.5))
    asked: list[np.ndarray] = []
    lower = np.array([0.5, 0.25, 0.5])

    def none(descent: _Descent) -> None:
        asked.extend(descent.moves)

    def found(_descent: _Descent) -> np.ndarray:
        return lower

    def never(*_: Any) -> None:
        raise AssertionError("searched although the proof holds")

    assert _multipliers_once_held(expansion, working.limit_sign, candidate) is None
    assert _point_below(expansion, working.limit_sign, candidate, none) is None
    assert [abs(move[1]) for move in asked] == [0.5, 0.5]
    assert asked[0][1] == -asked[1][1]
    assert _point_below(expansion, working.limit_sign, candidate, found) is lower
    minimum = centred_problem(2, lambda b, q: b**2 / 2 + q, [lambda _b, q: q])
    proven = whole_set(minimum, np.full(2, 0.5))
    assert _multipliers_once_held(proven[0], proven[1].limit_sign, proven[2]) is not None
    assert _point_below(proven[0], proven[1].limit_sign, proven[2], never) is None
    # Nor is anything searched at the saddle, had the proof held there: the errors of the
    # proof are wider than those by which the moves are chosen, so that a point which it
    # holds for may have moves, and is to stay as it was all the same.
    monkeypatch.setattr(active_set, "_multipliers_once_held", lambda *_: np.ones(1))
    assert _point_below(expansion, working.limit_sign, candidate, never) is None


def test_a_point_that_passes_the_test_is_left_only_with_a_lower_one_in_hand() -> None:
    # The saddle of issue 101 once more. No move of the model leaves it, and the test of the
    # second-order conditions passes with the multiplier 1 of q >= 0. Where the search finds
    # a lower point, that point is the step, and is marked as one that the search gave: the
    # refinement counts those. Where it finds none, the point is verified as it was before
    # the search was there, with the same multiplier.
    problem = hidden_saddle()
    expansion = _expand(problem, np.full(3, 0.5), 1.0)
    try_move = model_moves(problem, expansion)
    lower = np.array([0.5, 0.25, 0.5])

    left = _assess(expansion, try_move, lambda *_: lower, True)
    stayed = _assess(expansion, try_move, lambda *_: None, True)

    assert left.moved_to is lower
    assert left.message == MESSAGE_LIMIT
    assert left.is_searched
    assert not left.multipliers.any()
    assert stayed.moved_to is None
    assert not stayed.is_searched
    assert stayed.message == MESSAGE_VERIFIED
    assert_allclose(stayed.multipliers, [1.0], rtol=1e-15)


def test_a_point_that_only_the_proof_verifies_is_not_searched() -> None:
    # The minimum of `weakly_held_minimum` with m = 1e-7 and k m = 1/50, which the test of
    # the second-order conditions refuses: with the bound released the model has a way down
    # that the cost does not confirm. `_multipliers_once_held` proves it, as before, and
    # no working set passed the test for which a lower point could be looked for.
    problem, start = weakly_held_minimum(1.0e-7, 2.0e5)
    expansion = _expand(problem, start, 1.0)
    try_move = model_moves(problem, expansion)

    def never(*_: Any) -> None:
        raise AssertionError("searched although no working set passed the test")

    assessment = _assess(expansion, try_move, never, True)

    assert assessment.message == MESSAGE_VERIFIED
    assert_allclose(assessment.multipliers, [1.0e-7], rtol=1e-9)


def test_a_trial_brings_a_constraint_that_the_move_keeps_to_back_to_zero() -> None:
    # Minimize v = p1 - 1/2 over v + (p0 - 1/2)**2 >= 0, which holds the point (1/2, 1/2)
    # with the multiplier 1, along a move of 1/4 in p0. The move is straight and the
    # constraint curves: at the end of the move its margin is 1/16. The constraint is one
    # that the move keeps to, and is brought back to zero, to within what the margin may be
    # off, and not left inside as another inequality would be. On it the cost is
    # -(p0 - 1/2)**2, which the Lagrangian, the cost less the multiplier times the margin,
    # is to that rounding.
    problem = height_over_a_parabola()
    expansion, descent = descent_of(problem, [0.5, 0.5])
    kept = keeping_to_the_constraint(expansion, descent)
    move = np.array([0.25, 0.0])

    trial = _trial(problem, expansion, 1.0, kept, move, 1.0, 0.0)
    inside = _trial(problem, expansion, 1.0, descent, move, 1.0, 0.0)

    (allowance,) = allowance_of(expansion, move)
    assert trial is not None
    assert inside is not None
    along, across = trial.point - 0.5
    assert abs(across + along**2) <= allowance
    assert inside.point[1] - 0.5 + (inside.point[0] - 0.5) ** 2 >= 1.5 * allowance
    assert 0.2 < along <= 0.25
    assert_allclose(trial.lagrangian, -(along**2), rtol=1e-9)


def test_the_multiplier_of_a_kept_constraint_counts_as_it_changes_along_the_move() -> None:
    # Minimize v (1 + 3 u) over v >= 0, with u and v the variables less 1/2. The multiplier
    # of the constraint is 1 + 3 u: 1 at the middle, and 7/4 after a move of 1/4 along u,
    # which stays on the constraint. The value is zero all along, and the price adds what
    # the rounding of the margin could buy at the multiplier of the end: 7/4 times 64
    # rounding errors of the terms of the margin, which are 1/2.
    problem = scaled_problem(
        2,
        lambda point: (point[1] - 0.5) * (1.0 + 3.0 * (point[0] - 0.5)),
        [lambda point: point[1] - 0.5],
        [False],
    )
    expansion, descent = descent_of(problem, [0.5, 0.5])
    kept = keeping_to_the_constraint(expansion, descent)

    trial = _trial(problem, expansion, 1.0, kept, np.array([0.25, 0.0]), 1.0, 0.0)

    assert trial is not None
    assert_allclose(trial.point, [0.75, 0.5], rtol=0.0, atol=0.0)
    assert_allclose(trial.priced, 1.75 * 64.0 * EPSILON * 0.5, rtol=1e-12)
    assert trial.lagrangian == 0.0


def test_the_pull_on_a_limit_is_taken_off_the_lagrangian_of_a_trial() -> None:
    # Minimize p from its lower limit, which holds it with the pull 1, along a move to the
    # upper limit. Half of the way the cost is 1/2, and the Lagrangian, which takes the pull
    # times the distance from the limit off it, is zero: it says that the cost rises by what
    # the limit holds, and no more.
    problem = scaled_problem(1, lambda point: point[0])
    expansion, descent = descent_of(problem, [0.0])
    held = replace(descent, pulls=np.array([1.0]))

    trial = _trial(problem, expansion, 1.0, held, np.array([1.0]), 0.5, 0.0)

    assert trial is not None
    assert_allclose(trial.point, [0.5], rtol=0.0, atol=0.0)
    assert_allclose(trial.priced, 0.5, rtol=1e-15)
    assert trial.lagrangian == 0.0


def test_a_curvature_below_zero_within_its_error_gives_no_move() -> None:
    # Minimize m q + a**2 / 2 over q + a**2 / 2 >= 0, with m one rounding error above 1. The
    # multiplier of the constraint is m, and the Lagrangian has the curvature 1 - m along a,
    # which is -2.2e-16: what is left of two terms of 1, and within their rounding errors.
    # It is no curvature that the cost is known to have, and with no slope there is no move.
    multiplier = 1.0 + EPSILON
    problem = centred_problem(
        2, lambda a, q: multiplier * q + a**2 / 2, [lambda a, q: q + a**2 / 2]
    )
    expansion, working, candidate = whole_set(problem, np.full(2, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert_allclose(descent.multipliers, [multiplier], rtol=0.0, atol=0.0)
    assert descent.moves == []


@pytest.mark.parametrize(
    ("steps_below_one", "errors"), [(36, 6.0), (45, 7.5), (51, 8.5), (60, 10.0)]
)
def test_a_slope_along_a_curvature_within_eight_of_its_errors_is_followed_to_the_limit(
    steps_below_one: int, errors: float
) -> None:
    # Minimize m q + 1e6 a**2 / 2 - 1e-9 a over q + 1e6 a**2 / 2 >= 0, with m a number of
    # steps of half a rounding error below 1. Along a the Lagrangian has the curvature
    # 1e6 (1 - m), and its error is that of its two terms of 1e6: 1.5 rounding errors of
    # each, so that 36 steps leave six times the error, 45 leave 7.5 times, 51 leave 8.5
    # times and 60 leave ten times. Up to eight times, that is not known to be a curvature
    # upward, and the slope of -1e-9 is followed to the limit of a. Beyond eight, the move
    # is the step to where the model is least: 1e-9 over the curvature, which is 0.18 for
    # the 5.7e-9 of 51 steps and 0.15 for the 6.7e-9 of 60.
    multiplier = 1.0 - steps_below_one * 0.5 * EPSILON
    move = 0.5 if errors <= 8.0 else 1.0e-9 / (1.0e6 * steps_below_one * 0.5 * EPSILON)
    problem = centred_problem(
        2,
        lambda a, q: multiplier * q + 0.5e6 * a**2 - 1.0e-9 * a,
        [lambda a, q: q + 0.5e6 * a**2],
    )
    expansion, working, candidate = whole_set(problem, np.full(2, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert_allclose(1.0e6 * (1.0 - multiplier) / (2.0e6 * 1.5 * EPSILON), errors, rtol=1e-12)
    assert len(descent.moves) == 1
    # The curvature is what is left of two numbers of 1e6, to their rounding of 1.2e-10.
    assert_allclose(descent.moves[0], [move, 0.0], rtol=0.0 if move == 0.5 else 0.03, atol=0.0)


def test_the_rounding_of_the_products_counts_in_the_error_of_a_curvature() -> None:
    # 5e5 (a - b)**2 + s (a + b)**2 / 2 - 1e-9 (a + b), with s = 3.55e-9 and nothing that
    # holds the point. Along (1, 1) the curvature is 2 s = 7.1e-9: what is left of four
    # products of the second derivatives, of 1e6 each, with the components of the direction,
    # 1/2 each. The second derivatives carry one rounding error of themselves, and the sum
    # of those four products three more: together 4 rounding errors of 2e6, or 1.8e-9. The
    # curvature is four times that, which is not known to be one upward, and the slope is
    # followed to the limits. With the error of the second derivatives alone it would be 16
    # times its error, and the move would be the step to the least of the model, 0.14 along
    # each variable.
    stiffness = 3.55e-9
    problem = centred_problem(
        2,
        lambda a, b: 5.0e5 * (a - b) ** 2 + stiffness * (a + b) ** 2 / 2 - 1.0e-9 * (a + b),
    )
    expansion, working, candidate = whole_set(problem, np.full(2, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert_allclose(2.0 * stiffness / (4.0 * EPSILON * 2.0e6), 4.0, rtol=1e-2)
    assert len(descent.moves) == 1
    assert_allclose(descent.moves[0], [0.5, 0.5], rtol=1e-12, atol=0.0)


def test_an_equality_is_kept_to_with_its_multiplier_whatever_its_sign() -> None:
    # 9e-8 z - q - z q over q = 0 at the middle: the equality holds q with the multiplier
    # -1, which is no wrong sign for an equality and counts as it is. The slope 9e-8 along z,
    # which is level, gives the one move, and a trial along it keeps to the equality.
    problem = centred_problem(2, lambda z, q: 9.0e-8 * z - q - z * q, [lambda _z, q: q])
    problem = replace(problem, is_equality=np.array([True]))
    expansion, working, candidate = whole_set(problem, np.full(2, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert_allclose(descent.multipliers, [-1.0], rtol=1e-15)
    assert descent.is_kept.tolist() == [True]
    assert len(descent.moves) == 1
    assert_allclose(descent.moves[0], [-0.5, 0.0], rtol=0.0, atol=0.0)

    # The same equality written twice, q = 0 and 2 q = 0: one of the two gradients depends
    # on the other and closes no direction, and a trial keeps to both all the same.
    twice = centred_problem(
        2, lambda z, q: 9.0e-8 * z - q - z * q, [lambda _z, q: q, lambda _z, q: 2.0 * q]
    )
    twice = replace(twice, is_equality=np.array([True, True]))
    expansion, working, candidate = whole_set(twice, np.full(2, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert descent.is_kept.tolist() == [True, True]
    assert_allclose(descent.multipliers @ [1.0, 2.0], -1.0, rtol=1e-12)


def test_the_moves_start_within_the_limits_where_the_point_of_the_proof_is_past_one() -> None:
    # (p + 5e-8)**2 / 2 - q**2 / 2 at p = 2e-8, q = 1/2: the model is stationary at
    # p = -5e-8, which is past the lower limit and within the tolerance of the point. The
    # moves along q, which the curvature -1 gives, start on the limit.
    problem = scaled_problem(
        2, lambda point: (point[0] + 5.0e-8) ** 2 / 2 - (point[1] - 0.5) ** 2 / 2
    )
    expansion, working, candidate = whole_set(problem, np.array([2.0e-8, 0.5]))
    held = _held_point(expansion, candidate)

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert held is not None
    assert_allclose(held[0].point, [-5.0e-8, 0.5], rtol=1e-9)
    assert_allclose(descent.origin, [0.0, 0.5], rtol=0.0, atol=0.0)
    assert sorted(move[1] for move in descent.moves) == [-0.5, 0.5]


def fake_trials(
    monkeypatch: pytest.MonkeyPatch, trials: Callable[[np.ndarray, float], Any]
) -> list[tuple[float, float, float]]:
    """Have the trials of a search made by a function of the move and the part of it.

    Returned is the list that each request is added to: the first component of the move,
    the part, and what the trial is told that restoring the start took.
    """
    asked: list[tuple[float, float, float]] = []

    def trial(*request: Any) -> Any:
        asked.append((float(request[4][0]), float(request[5]), float(request[6])))
        return trials(request[4], request[5])

    monkeypatch.setattr(active_set, "_trial", trial)
    return asked


def test_a_point_has_to_be_below_the_end_of_the_short_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The start of the moves has a price of 0. The step to the least of the model is 5e-8
    # here, too short to be a move, and its end has a price of -2. A trial at -1.5 along the
    # one move is below the start, and not below that end: the point would be left only to
    # be polished, and is not. A trial at -3 is below both by more than its noise of 1/4,
    # and is the point. Where the constraints are not restored at the end of the short
    # step nothing is known of it, and the trial at -1.5 counts. It also counts where there
    # is no short step, which is then not tried. The end of the short step is tried as a
    # whole, and is told what restoring the start took, 1/16 here, as every part is.
    problem = scaled_problem(1, lambda point: point[0])
    expansion, descent = descent_of(problem, [0.5])
    short = np.array([5.0e-8])
    with_a_short_step = replace(descent, moves=[np.array([0.5])], short_step=short)

    def searched(price: float, polished: Any, along: _Descent) -> tuple[Any, Any]:
        def trials(move: np.ndarray, part: float) -> Any:
            if part == 0.0:
                return tried(0.5, 0.0, taken_back=0.0625)
            if move is short:
                return polished
            return tried(0.75, price) if part == 0.5 else tried(0.6, 5.0)

        asked = fake_trials(monkeypatch, trials)
        return _lowest_point(problem, expansion, 1.0, any_step(), 10.0, along), asked

    polished = tried(0.5 + 5.0e-8, -2.0)
    not_below, asked = searched(-1.5, polished, with_a_short_step)
    below, _ = searched(-3.0, polished, with_a_short_step)
    unknown, _ = searched(-1.5, None, with_a_short_step)
    without, asked_without = searched(
        -1.5, polished, replace(with_a_short_step, short_step=0 * short)
    )

    assert not_below is None
    assert asked[:2] == [(0.0, 0.0, 0.0), (5.0e-8, 1.0, 0.0625)]
    assert_allclose(below, [0.75], rtol=0.0, atol=0.0)
    assert_allclose(unknown, [0.75], rtol=0.0, atol=0.0)
    assert_allclose(without, [0.75], rtol=0.0, atol=0.0)
    assert 5.0e-8 not in [along for along, _, _ in asked_without]


def test_the_lowest_point_over_all_the_moves_is_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    # Three moves, each with one lower trial, at half of it: prices of -1, -3 and -3, where
    # the start has 0. The second is taken: it is the lowest, and the first of the two that
    # are equally low. Every move is searched, and the start of the moves is tried once.
    problem = scaled_problem(1, lambda point: point[0])
    expansion, descent = descent_of(problem, [0.5])
    moves = [np.array([0.1]), np.array([0.2]), np.array([0.3])]
    prices = {0.1: -1.0, 0.2: -3.0, 0.3: -3.0}

    def trials(move: np.ndarray, part: float) -> Any:
        if part == 0.0:
            return tried(0.5, 0.0)
        return tried(0.5 + move[0], prices[float(move[0])]) if part == 0.5 else tried(0.5, 5.0)

    asked = fake_trials(monkeypatch, trials)

    found = _lowest_point(problem, expansion, 1.0, any_step(), 10.0, replace(descent, moves=moves))
    nothing = _lowest_point(problem, expansion, 1.0, any_step(), 10.0, descent)

    assert found is not None
    assert_allclose(found, [0.7], rtol=0.0, atol=0.0)
    assert [part for _, part, _ in asked].count(0.0) == 1
    assert {along for along, part, _ in asked if part == 1.0} == {0.1, 0.2, 0.3}
    assert nothing is None
    assert len(asked) == 1 + 3 * 31


def test_a_trial_is_corrected_only_at_a_part_longer_than_the_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A move of 1/2 has 23 parts that are longer than 1e-7, from 2**-22 of it, which is
    # 1.2e-7, to the whole. The trial of each is given to the correction, and what that
    # returns is the trial that counts: here a point at 0.9 with a price of -7, at the last.
    corrected: list[float] = []

    def correction(*request: Any) -> _Trial:
        corrected.append(float(request[4].point[0]))
        return tried(0.9, -7.0) if len(corrected) == 23 else request[4]

    monkeypatch.setattr(active_set, "_corrected", correction)
    problem = scaled_problem(1, lambda point: point[0])
    expansion, descent = descent_of(problem, [0.5])
    fake_trials(monkeypatch, lambda move, part: tried(0.5 + part * move[0], 5.0 - part))

    found = _lowest_point(
        problem, expansion, 1.0, any_step(), 10.0, replace(descent, moves=[np.array([0.5])])
    )

    assert 0.5 * 0.5**23 < POINT_TOLERANCE < 0.5 * 0.5**22
    assert_allclose(corrected, [0.5 + 0.5 * 0.5**power for power in range(22, -1, -1)], rtol=1e-15)
    assert found is not None
    assert_allclose(found, [0.9], rtol=0.0, atol=0.0)
    # It is the length of the part that says so, and not where restoring the constraints
    # left the trial: with every trial far from the point, or every trial at it, the same 23
    # parts are corrected.
    for place in (0.9, 0.5):
        corrected.clear()

        def at_one_place(_move: np.ndarray, part: float, place: float = place) -> _Trial:
            return tried(place, 5.0 - part)

        fake_trials(monkeypatch, at_one_place)
        _lowest_point(
            problem, expansion, 1.0, any_step(), 10.0, replace(descent, moves=[np.array([0.5])])
        )
        assert len(corrected) == 23


def upward_along_the_second(problem: ScaledProblem, curvature: float, **changed: Any) -> Any:
    """Return the expansion at the middle and a descent that curves upward along p1 alone."""
    expansion, descent = descent_of(problem, [0.5, 0.5])
    along = replace(
        descent, upward=np.array([[0.0], [1.0]]), curvatures=np.array([curvature]), **changed
    )
    return expansion, along


def test_a_trial_is_corrected_by_a_newton_step_along_the_directions_that_curve_upward() -> None:
    # (p1 - 0.7)**2 / 2 + p0, with the second variable as the one direction that curves
    # upward. At the trial (0.6, 0.5) the slope along it is -0.2, and with the curvature 1
    # the step is 0.2, to p1 = 0.7, where the cost is 0.6 and was 0.62. Nothing moves along
    # p0. The curvature is that of the descent, whatever the cost has there: with 2 the step
    # is 0.1, to p1 = 0.6.
    problem = scaled_problem(2, lambda point: (point[1] - 0.7) ** 2 / 2 + point[0])
    for curvature, reached in ((1.0, 0.7), (2.0, 0.6)):
        expansion, descent = upward_along_the_second(problem, curvature)
        trial = _trial(problem, expansion, 1.0, descent, np.array([0.1, 0.0]), 1.0, 0.0)
        assert trial is not None

        corrected = _corrected(problem, expansion, 1.0, descent, trial)

        assert_allclose(trial.point, [0.6, 0.5], rtol=1e-15)
        assert_allclose(corrected.point, [0.6, reached], rtol=1e-12)
        assert_allclose(corrected.priced, 0.6 + (reached - 0.7) ** 2 / 2, rtol=1e-12)
        assert corrected.priced < trial.priced


def test_a_correction_takes_its_gradients_at_the_trial_and_its_multipliers_at_the_origin() -> None:
    # The same cost without p0, over p0 p1 >= 0, which holds nothing here and has the
    # multiplier 1/10 in the descent. The gradient of the margin along p1 is p0: 0.6 at the
    # trial, and 0.5 at the origin. The slope of the Lagrangian along p1 at the trial is
    # -0.2 - 0.1 * 0.6 = -0.26, and the step 0.26, to p1 = 0.76. With the gradient at the
    # origin it would be 0.25, and without the multiplier 0.2.
    problem = scaled_problem(
        2, lambda point: (point[1] - 0.7) ** 2 / 2, [lambda point: point[0] * point[1]], [False]
    )
    expansion, descent = upward_along_the_second(problem, 1.0, multipliers=np.array([0.1]))
    trial = _trial(problem, expansion, 1.0, descent, np.array([0.1, 0.0]), 1.0, 0.0)
    assert trial is not None

    corrected = _corrected(problem, expansion, 1.0, descent, trial)

    assert_allclose(corrected.point, [0.6, 0.76], rtol=1e-12)
    # What the rounding of the margin could buy is added to the cost there, at the
    # multiplier 1/10: the allowance of the margin for a point (0.1, 0.26) from the origin,
    # which is 6.7% more than for one 0.26 from the trial alone.
    from_the_origin = _margin_allowances(expansion, np.array([0.1, 0.26]))[0]
    from_the_trial = _margin_allowances(expansion, np.array([0.0, 0.26]))[0]
    assert from_the_origin > 1.05 * from_the_trial
    assert_allclose(corrected.priced - (0.76 - 0.7) ** 2 / 2, 0.1 * from_the_origin, rtol=2e-2)


def test_a_correction_that_is_no_lower_is_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    # 50 (p1 - 0.52)**2 has the slope -2 at p1 = 1/2, and a curvature of 100 where the
    # descent has 1: the step of 2 is cut at the limit, p1 = 1, where the cost is 11.52 and
    # was 0.02. The trial stays. So it does where the constraints are not restored at the end
    # of the step, where the step is nothing, and where no direction curves upward.
    steep = scaled_problem(2, lambda point: 50.0 * (point[1] - 0.52) ** 2)
    expansion, descent = upward_along_the_second(steep, 1.0)
    trial = _trial(steep, expansion, 1.0, descent, np.array([0.1, 0.0]), 1.0, 0.0)
    assert trial is not None

    assert _corrected(steep, expansion, 1.0, descent, trial) is trial

    gentle = scaled_problem(2, lambda point: (point[1] - 0.7) ** 2 / 2)
    expansion, descent = upward_along_the_second(gentle, 1.0)
    trial = _trial(gentle, expansion, 1.0, descent, np.array([0.1, 0.0]), 1.0, 0.0)
    assert trial is not None
    assert _corrected(gentle, expansion, 1.0, descent, trial) is not trial
    level = replace(descent, upward=np.zeros((2, 0)), curvatures=np.zeros(0))
    assert _corrected(gentle, expansion, 1.0, level, trial) is trial
    at_the_least = scaled_problem(2, lambda point: (point[1] - 0.5) ** 2 / 2)
    expansion, descent = upward_along_the_second(at_the_least, 1.0)
    still = _trial(at_the_least, expansion, 1.0, descent, np.array([0.1, 0.0]), 1.0, 0.0)
    assert still is not None
    assert _corrected(at_the_least, expansion, 1.0, descent, still) is still
    expansion, descent = upward_along_the_second(gentle, 1.0)
    monkeypatch.setattr(active_set, "_restored", lambda *_: None)
    assert _corrected(gentle, expansion, 1.0, descent, trial) is trial


def test_the_step_of_a_correction_is_cut_at_a_limit_as_the_trial_meets_it() -> None:
    # With s = 0.6 p0 + 0.8 p1, the cost (s - 1.9)**2 / 2 curves upward along (0.6, 0.8)
    # with the curvature 1. The trial is at (0.9, 0.5), 0.4 along p0 from the origin, where s
    # is 0.94 and the slope -0.96: the step is 0.96 along that direction, (0.576, 0.768). From
    # the trial p0 meets its upper limit after 0.1 / 0.576 of it, at (1, 0.5 + 0.8 / 6). The
    # step keeps its direction, which putting each variable on its limit, at (1, 1), would
    # not, and it is cut by the room that the trial has, not the origin, from which p1 would
    # meet its limit first.
    problem = scaled_problem(2, lambda point: (0.6 * point[0] + 0.8 * point[1] - 1.9) ** 2 / 2)
    expansion, descent = descent_of(problem, [0.5, 0.5])
    along = replace(descent, upward=np.array([[0.6], [0.8]]), curvatures=np.array([1.0]))
    trial = _trial(problem, expansion, 1.0, along, np.array([0.4, 0.0]), 1.0, 0.0)
    assert trial is not None

    corrected = _corrected(problem, expansion, 1.0, along, trial)

    assert_allclose(trial.point, [0.9, 0.5], rtol=1e-15)
    assert_allclose(corrected.point, [1.0, 0.5 + 0.8 / 6.0], rtol=1e-12)


def test_the_directions_that_curve_upward_are_given_whether_they_slope_or_not() -> None:
    # b**2 / 2 + 2 (c - 3/100)**2 - a**2 / 2 at the middle. The cost curves upward along b
    # and c, with the curvatures 1 and 4, and downward along a. Along b there is no slope,
    # and no step: b is a direction for the Newton step of a trial all the same, which is
    # taken where the slope is that of another point. a is none.
    problem = centred_problem(3, lambda a, b, c: b**2 / 2 + 2.0 * (c - 0.03) ** 2 - a**2 / 2)
    expansion, working, candidate = whole_set(problem, np.full(3, 0.5))

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert_allclose(np.abs(descent.upward), np.eye(3)[:, 1:], rtol=0.0, atol=1e-12)
    assert_allclose(descent.curvatures, [1.0, 4.0], rtol=1e-12)
    assert sorted(abs(move[0]) for move in descent.moves) == [0.0, 0.5, 0.5]


def test_the_saddle_under_a_bound_with_a_small_multiplier_is_left_along_a_way_that_bends() -> None:
    # The second example of issue 101 with every variable from 0 to 1 and 1/2 at the saddle,
    # so that each counts as 1/2 in size there and a fall has to be more than 64 rounding
    # errors of terms of that size, 7e-15. The way down bends: v follows K u**2 / 2 and w
    # has to make up for v, which a straight move does not do, and the cost rises again
    # before its fall counts. The Newton step at each trial does it. The least is where v
    # meets its limit, u**2 = 1 / K, with w = -v - H u: the cost is M / 2 - (C + H**2) /
    # (2 K) = -1.10528526e-8 there for u below zero, and the multiplier of the bound is
    # (C + H**2) / K. For u above zero w is stopped by its limit and cannot make up for H u,
    # and v then ends 6.4e-7 short of its own limit: the conditions of a minimum, solved in
    # 50 digits, give a cost 1.4e-14 above the least, 1.3e-6 of it, a multiplier 3.3e-8 of
    # itself lower and u**2 K = 1 - 1.3e-6. Either is a minimum, and the tolerances take both.
    small, lacking, coupling = 4.2e-7, 1.0e-2, 1.0e-4
    bend = 0.95 * lacking / small

    def cost(point: jax.Array) -> jax.Array:
        u, v, w = point - 0.5
        return small * v + (v + w) ** 2 / 2 - lacking * u**2 / 2 + coupling * u * (v + w)

    def margin(point: jax.Array) -> jax.Array:
        return (point[1] - 0.5) - bend * (point[0] - 0.5) ** 2 / 2

    problem = scaled_problem(3, cost, [margin], [False])

    result = refine(problem, np.full(3, 0.5), 1.0, 100)

    least = small / 2 - (lacking + coupling**2) / (2 * bend)
    assert result.converged
    assert_allclose(float(cost(jnp.asarray(result.point))), least, rtol=1e-4)
    assert_allclose(result.multipliers, [(lacking + coupling**2) / bend], rtol=1e-5)
    assert_allclose(result.point[1], 1.0, rtol=0.0, atol=1e-6)
    assert_allclose((result.point[0] - 0.5) ** 2, 1.0 / bend, rtol=1e-5)


@pytest.mark.parametrize(
    ("is_searched", "step_limit", "step_count"),
    [((True,), 100, 30), ((False,), 40, 40), ((True, False), 100, 60), ((False, True), 100, 61)],
)
def test_the_refinement_stops_after_thirty_steps_that_come_from_a_search(
    monkeypatch: pytest.MonkeyPatch,
    is_searched: tuple[bool, ...],
    step_limit: int,
    step_count: int,
) -> None:
    # Every assessment gives a point to move to here, between two that it goes back and
    # forth between. Where each comes from the search for a lower point, the thirty-first
    # is not taken, and the refinement ends as at its limit of steps. Steps that do not come
    # from a search are not counted: with none the limit of steps ends it, and with every
    # other one the sixty-first assessment or the sixty-second is the thirty-first search.
    asked = count()

    def assess(expansion: Any, *_: Any) -> _Assessment:
        index = next(asked)
        moved_to = np.array([0.25]) if expansion.point[0] == 0.5 else np.array([0.5])
        searched = is_searched[index % len(is_searched)]
        return _Assessment(moved_to, np.zeros(0), MESSAGE_LIMIT, is_searched=searched)

    monkeypatch.setattr(active_set, "_assess", assess)
    problem = scaled_problem(1, lambda point: point[0])

    result = refine(problem, np.array([0.5]), 1.0, step_limit)

    assert not result.converged
    assert result.message == MESSAGE_LIMIT
    assert result.step_count == step_count


@pytest.mark.parametrize("curvature", [0.0, 1.0])
def test_a_slope_within_its_error_is_no_slope(curvature: float) -> None:
    # One open variable at the middle, with a slope of 1e-10 along it. Known to 1e-9, that
    # is no slope: along a level direction it gives no move, and along one that curves
    # upward no step to the least, short or long. Known to 1e-11 it is a slope: the level
    # direction is followed downhill to the limit, and where the curvature is 1 the step to
    # the least, 1e-10, is the short step.
    def principal(error: float) -> Any:
        lagrangian = _OpenLagrangian(
            slope=np.array([1.0e-10]),
            slope_errors=np.array([error]),
            second=np.array([[curvature]]),
            second_errors=np.zeros((1, 1)),
            gradients=np.zeros((0, 1)),
            gradient_errors=np.zeros((0, 1)),
            tangent=np.eye(1),
        )
        return _principal_moves(np.array([0.5]), np.array([0]), lagrangian)

    unknown, known = principal(1.0e-9), principal(1.0e-11)

    assert unknown.moves == []
    assert_allclose(unknown.short_step, [0.0], rtol=0.0, atol=0.0)
    if curvature == 0.0:
        assert len(known.moves) == 1
        assert_allclose(known.moves[0], [-0.5], rtol=0.0, atol=0.0)
        assert_allclose(known.short_step, [0.0], rtol=0.0, atol=0.0)
    else:
        assert known.moves == []
        assert_allclose(known.short_step, [-1.0e-10], rtol=1e-12)


def test_a_variable_that_leaves_its_limit_is_told() -> None:
    # Variables on their lower limit, on their upper limit and in the middle. One that was
    # on a limit and has another value has left it, however little. One in the middle is
    # on no limit, and a point that is the same has left nothing.
    point = np.array([0.0, 1.0, 0.5])

    assert _leaves_a_limit(point, np.array([5.0e-8, 1.0, 0.5]))
    assert _leaves_a_limit(point, np.array([0.0, 1.0 - 5.0e-8, 0.5]))
    assert not _leaves_a_limit(point, np.array([0.0, 1.0, 0.6]))
    assert not _leaves_a_limit(point, point)


# A variable is on a limit where it is 0 or 1, and nowhere else. `refine` puts a variable
# that is within `ACTIVE_TOLERANCE` of a limit on it, at its start and after every step, but
# the point of a proof, from which a search starts, is taken as it is. The five tests below
# give a function a variable that is half that tolerance from a limit and not on it. Two
# comparisons of `_try_move` are held by none of them, and can be by none: the point that a
# part of a move reaches and the point where the constraints are restored both come out
# of `_on_limits`, so that neither has a variable beside a limit that is not on it.
BESIDE = 0.5 * ACTIVE_TOLERANCE


@pytest.mark.parametrize("coordinate", [BESIDE, 1.0 - BESIDE])
def test_a_variable_beside_a_limit_is_free_and_on_no_limit(coordinate: float) -> None:
    # The working set of a point holds the variables that are on a limit. One that is
    # 5e-10 from a limit is free, and counts as on no lower limit: the sign of its limit is
    # -1, as for every variable that is not on its lower limit.
    problem = scaled_problem(2, lambda point: point[0] + point[1])

    working = _working_set(_expand(problem, np.array([coordinate, 0.5]), 1.0))
    on_the_limit = _working_set(_expand(problem, np.array([round(coordinate), 0.5]), 1.0))

    assert working.is_free.tolist() == [True, True]
    assert working.limit_sign.tolist() == [-1.0, -1.0]
    assert on_the_limit.is_free.tolist() == [False, True]
    assert on_the_limit.limit_sign.tolist() == [1.0 if coordinate < 0.5 else -1.0, -1.0]


def test_a_direction_past_a_limit_is_kept_for_a_variable_beside_that_limit() -> None:
    # Only a variable that is on a limit loses the component that would take it past. One
    # that is 5e-10 inside keeps it: its move is cut where it meets the limit, and is not
    # taken from the direction.
    point = np.array([BESIDE, 1.0 - BESIDE, 0.0, 1.0])
    direction = np.array([-1.0, 1.0, -1.0, 1.0])

    assert _inward(point, direction).tolist() == [-1.0, 1.0, 0.0, 0.0]
    assert_allclose(_within_limits(point, direction, None), [-BESIDE, BESIDE, 0.0, 0.0], rtol=1e-12)


def test_a_variable_beside_a_limit_leaves_no_limit() -> None:
    # A variable leaves a limit only if it was on it. From 5e-10 inside either limit, a
    # move further inside leaves nothing, where the same move from the limit itself does.
    beside = np.array([BESIDE, 1.0 - BESIDE, 0.5])
    on_the_limits = np.array([0.0, 1.0, 0.5])
    further_inside = np.array([0.1, 0.9, 0.5])

    assert not _leaves_a_limit(beside, further_inside)
    assert _leaves_a_limit(on_the_limits, further_inside)


@pytest.mark.parametrize("is_upper", [False, True])
def test_a_trial_keeps_on_its_limit_a_variable_that_the_origin_has_beside_it(
    is_upper: bool,
) -> None:
    # The constraint p0 + p1 = 1/2, kept to by a search whose origin has p0 at 5e-10 and p1
    # at 1/2. A part of a move reaches (0, 0.3), where the constraint is 0.2 short. The
    # variable p0 was put on its limit by that part, since the origin has it off the limit,
    # and it stays there while the constraint is restored: p1 makes up for all of it, and
    # the point is (0, 1/2). Were p0 taken to be on its limit at the origin already, it
    # would be free to leave it again, and the shortest step back would raise both by 0.1.
    # At the upper limit the same with 1 - p0 and 1 - p1.
    def mirrored(point: jax.Array) -> jax.Array:
        return 1.0 - point if is_upper else point

    def total(point: jax.Array) -> jax.Array:
        return jnp.sum(mirrored(point))

    problem = scaled_problem(2, total, [lambda point: total(point) - 0.5], [True])
    origin = np.array([BESIDE, 0.5])
    reached = np.array([0.0, 0.3])
    if is_upper:
        origin, reached = 1.0 - origin, 1.0 - reached
    expansion, descent = descent_of(problem, origin)
    descent = keeping_to_the_constraint(expansion, descent)

    trial = _restored(problem, expansion, 1.0, descent, reached, np.abs(reached - origin))

    assert trial is not None
    assert_allclose(trial.point, [1.0, 0.5] if is_upper else [0.0, 0.5], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("is_upper", [False, True])
def test_a_step_that_puts_on_its_limit_a_variable_beside_it_reaches_the_limit(
    is_upper: bool,
) -> None:
    # The cost u, or 1 - u at the upper limit, from 5e-10 inside the limit, with a step
    # of 5e-10 onto it. The step is shorter than the tolerance on a step, so it gets
    # nowhere, and no such step is allowed here unless it puts a variable on a limit. It
    # does: the variable was inside its limits, by however little, and is on a limit after
    # it. Were it taken to be on the limit before, the step would put nothing there and
    # would not be taken.
    problem = scaled_problem(1, lambda point: 1.0 - point[0] if is_upper else point[0])
    start = 1.0 - BESIDE if is_upper else BESIDE
    limit = 1.0 if is_upper else 0.0
    expansion = _expand(problem, np.array([start]), 1.0)
    is_free = np.array([True])
    is_held = np.zeros(0, dtype=bool)

    trial = _try_move(
        problem,
        expansion,
        1.0,
        _Leeway(*_kept_ranges(expansion, None), False),
        np.array([limit - start]),
        1.0,
        _solve(expansion, is_free, is_held),
        is_free,
        is_held,
        False,
    )

    assert abs(limit - start) < POINT_TOLERANCE
    assert trial is not None
    assert trial[0].tolist() == [limit]


def test_a_step_that_gets_nowhere_and_takes_a_variable_off_its_limit_is_passed_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The first variable is on its lower limit, and the move is the whole range of both.
    # The trial at 1/8 of the move ends 5e-8 from the point in each, with a price of -5:
    # within the 1e-7 of a step that gets nowhere, where the first variable counts as on
    # its limit still, and the next step would put it back. It is no point to move to,
    # although such a step is allowed. It does not end the search either: the trial at 1/4,
    # at a quarter of the range with a price of -1, is the point. A trial that leaves the
    # limit by 5e-8 and is far from the point in the other variable is taken, and so is one
    # within 1e-7 of the point that leaves the first variable on its limit.
    problem = scaled_problem(2, lambda point: point[0] + point[1])
    expansion, descent = descent_of(problem, [0.0, 0.5])
    along = replace(descent, moves=[np.array([1.0, 0.5])])

    def searched(near: list[float]) -> Any:
        lowest = _Trial(np.array(near), -5.0, 0.0, 0.25, 0.25, 0.0)
        further = _Trial(np.array([0.25, 0.625]), -1.0, 0.0, 0.25, 0.25, 0.0)
        start = _Trial(np.array([0.0, 0.5]), 0.0, 0.0, 0.25, 0.25, 0.0)
        nowhere = _Trial(np.array([0.5, 0.75]), 5.0, 0.0, 0.25, 0.25, 0.0)
        given = {0.0: start, 0.125: lowest, 0.25: further}
        fake_trials(monkeypatch, lambda _move, part: given.get(part, nowhere))
        return _lowest_point(problem, expansion, 1.0, any_step(), 10.0, along)

    assert POINT_TOLERANCE > 5.0e-8
    assert_allclose(searched([5.0e-8, 0.5 + 5.0e-8]), [0.25, 0.625], rtol=0.0, atol=0.0)
    assert_allclose(searched([5.0e-8, 0.7]), [5.0e-8, 0.7], rtol=0.0, atol=0.0)
    assert_allclose(searched([0.0, 0.5 + 5.0e-8]), [0.0, 0.5 + 5.0e-8], rtol=0.0, atol=0.0)


def test_a_step_that_gets_nowhere_is_measured_from_the_given_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The moves start at the point of the proof, 8e-8 from the given point, and no step that
    # gets nowhere is allowed. A trial 1.5e-7 from the given point is a step that gets
    # somewhere, and is taken, although it is 7e-8 from the start of the moves. One 5e-8 from
    # the given point gets nowhere, and is refused, although it is 1.3e-7 from that start.
    problem = scaled_problem(1, lambda point: point[0])
    expansion, descent = descent_of(problem, [0.5])
    along = replace(descent, origin=np.array([0.5 + 8.0e-8]), moves=[np.array([0.4])])
    strict = _Leeway(np.zeros(0), np.zeros(0), False)

    def searched(place: float) -> Any:
        given = {0.0: tried(0.5 + 8.0e-8, 0.0), 0.25: tried(place, -1.0)}
        fake_trials(monkeypatch, lambda _move, part: given.get(part, tried(0.9, 5.0)))
        return _lowest_point(problem, expansion, 1.0, strict, 10.0, along)

    assert 7.0e-8 < POINT_TOLERANCE < 1.3e-7
    assert_allclose(searched(0.5 + 1.5e-7), [0.5 + 1.5e-7], rtol=0.0, atol=0.0)
    assert searched(0.5 - 5.0e-8) is None


def test_a_limit_is_left_where_the_given_point_is_on_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # The given point has its variable on the lower limit. The moves start 5e-8 inside, at
    # the point of a proof whose limit lets the variable go. A trial 8e-8 from the limit is
    # within 1e-7 of the given point and has taken its variable off the limit: it is passed
    # over, although the start of the moves was on no limit, and the trial at 1/8 is the point.
    problem = scaled_problem(1, lambda point: point[0])
    expansion, descent = descent_of(problem, [0.0])
    along = replace(descent, origin=np.array([5.0e-8]), moves=[np.array([0.5])])
    given = {0.0: tried(5.0e-8, 0.0), 0.125: tried(8.0e-8, -5.0), 0.25: tried(0.125, -1.0)}
    fake_trials(monkeypatch, lambda _move, part: given.get(part, tried(0.5, 5.0)))

    found = _lowest_point(problem, expansion, 1.0, any_step(), 10.0, along)

    assert found is not None
    assert_allclose(found, [0.125], rtol=0.0, atol=0.0)


def test_a_step_to_the_least_is_a_move_by_what_the_model_gives_before_a_limit_cuts_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (b - b0 - 1/100)**2 / 2 + 2 (c - 1/100)**2 from b = b0, 5e-8 below its upper limit, and
    # c = 0, with the moves made from the point itself. The model is least 1/100 along each,
    # which is a step that counts. The limit of b cuts the step along both after 5e-6 of it,
    # at (5e-8, 5e-8), and the step along b alone at 5e-8: each is a move all the same, since
    # it puts b on its limit, and there is no short step. Along c alone the step is whole.
    monkeypatch.setattr(active_set, "_held_point", lambda *_: None)
    below = 0.5 - 5.0e-8

    def cost(b: jax.Array, c: jax.Array) -> jax.Array:
        return (b - below - 0.01) ** 2 / 2 + 2.0 * (c - 0.01) ** 2

    expansion, working, candidate = whole_set(centred_problem(2, cost), [0.5 + below, 0.5])

    descent = _falling_moves(expansion, working.limit_sign, candidate)

    assert len(descent.moves) == 3
    assert_allclose(descent.moves[0], [5.0e-8, 5.0e-8], rtol=1e-6)
    assert_allclose(descent.moves[1], [5.0e-8, 0.0], rtol=1e-6, atol=1e-18)
    assert_allclose(descent.moves[2], [0.0, 0.01], rtol=1e-9, atol=1e-18)
    assert_allclose(descent.short_step, [0.0, 0.0], rtol=0.0, atol=0.0)


def test_a_step_to_the_least_is_no_move_by_what_a_limit_forbids_of_it() -> None:
    # The second derivatives [[1, 1/2], [1/2, 3/10]] with the slope (p, 0), p = -1.6e-8, and
    # every direction open. The inverse is [[6, -10], [-10, 20]], so that the model is least
    # at (-6 p, 10 p) = (9.6e-8, -1.6e-7). The eigenvalues are 0.65 -+ s with s**2 = 0.3725,
    # both above zero, and the part of that step along the flatter direction is, by the
    # projector (H - (0.65 + s) I) / (-2 s) on it, -p ((s - 0.35) / (2 s), -1 / (4 s)) /
    # (0.65 - s) = (8.60e-8, -1.65e-7). The part along the other is what is left, (1.0e-8,
    # 5.2e-9).
    #
    # From the middle of both ranges the whole step is a move, 1.6e-7 long, and so is the
    # part along the flatter direction. With the second variable on its lower limit the
    # limit forbids the second component of both, and what is left moves the first variable
    # by 9.6e-8 and by 8.6e-8, and brings no variable onto a limit: there is no move, and
    # the whole step is the short one. Found by the seventh review of the change, which had
    # these two as moves by the 1.6e-7 that the limit forbids. With the slope the other way
    # both steps are reversed and take the second variable off its limit, by 1.6e-7 and
    # 1.65e-7, which the limit does not forbid: they are moves.
    #
    # The upper limit is the mirror of this. With the second variable on it, the reversed
    # steps would raise that variable, which the limit forbids, and what is left moves the
    # first variable by 9.6e-8 and by 8.6e-8 the other way: no move, and the reversed whole
    # step is the short one. The steps as they first were lower that variable off its upper
    # limit, and are moves. Found by the eighth review, for which a copy of the code that
    # left out what a limit forbids at the lower limit alone passed this test.
    #
    # A limit that forbids one component leaves the other to count. With the first variable
    # on its upper limit and the second in the middle, the limit forbids the 9.6e-8 and the
    # 8.6e-8 of the two steps, and what is left lowers the second variable by 1.6e-7 and by
    # 1.65e-7: two moves along the second variable alone, and no short step. The lower
    # limit with the slope the other way is the mirror. Found by the ninth review, for
    # which a copy of the code that took a step with any forbidden component for no move
    # passed this test.
    #
    # All of this holds whichever variable the limit is on. With the two variables
    # exchanged, which exchanges the components of every step, and the first of them on its
    # lower limit, the limit forbids the 1.6e-7 and the 1.65e-7, and what is left moves the
    # second variable by 9.6e-8 and by 8.6e-8: no move, and what is left of the whole step
    # is the short one. The upper limit with the slope the other way is the mirror. Found
    # by the tenth review, for which a copy of the code that left what a limit forbids out
    # of the count for the last variable alone passed this test.
    slope = -1.6e-8
    root = np.sqrt(0.3725)
    whole_step = -slope * np.array([6.0, -10.0])
    flatter = -slope * np.array([(root - 0.35) / (2 * root), -1 / (4 * root)]) / (0.65 - root)

    def principal(
        way: float,
        second_variable: float,
        first_variable: float = 0.5,
        is_exchanged: bool = False,
    ) -> Any:
        order = slice(None, None, -1) if is_exchanged else slice(None)
        lagrangian = _OpenLagrangian(
            slope=np.array([way * slope, 0.0])[order],
            slope_errors=np.zeros(2),
            second=np.array([[1.0, 0.5], [0.5, 0.3]])[order, order],
            second_errors=np.zeros((2, 2)),
            gradients=np.zeros((0, 2)),
            gradient_errors=np.zeros((0, 2)),
            tangent=np.eye(2),
        )
        origin = np.array([first_variable, second_variable])
        return _principal_moves(origin, np.array([0, 1]), lagrangian)

    in_the_middle, on_the_limit, off_the_limit = (
        principal(1.0, 0.5),
        principal(1.0, 0.0),
        principal(-1.0, 0.0),
    )
    on_the_upper_limit, off_the_upper_limit = principal(-1.0, 1.0), principal(1.0, 1.0)

    assert len(in_the_middle.moves) == 2
    assert_allclose(in_the_middle.moves[0], whole_step, rtol=1e-9)
    assert_allclose(in_the_middle.moves[1], flatter, rtol=1e-9)
    assert_allclose(in_the_middle.short_step, [0.0, 0.0], rtol=0.0, atol=0.0)
    assert on_the_limit.moves == []
    assert_allclose(on_the_limit.short_step, [whole_step[0], 0.0], rtol=1e-9, atol=0.0)
    assert len(off_the_limit.moves) == 2
    assert_allclose(off_the_limit.moves[0], -whole_step, rtol=1e-9)
    assert_allclose(off_the_limit.moves[1], -flatter, rtol=1e-9)
    assert_allclose(off_the_limit.short_step, [0.0, 0.0], rtol=0.0, atol=0.0)
    assert on_the_upper_limit.moves == []
    assert_allclose(on_the_upper_limit.short_step, [-whole_step[0], 0.0], rtol=1e-9, atol=0.0)
    assert len(off_the_upper_limit.moves) == 2
    assert_allclose(off_the_upper_limit.moves[0], whole_step, rtol=1e-9)
    assert_allclose(off_the_upper_limit.moves[1], flatter, rtol=1e-9)
    assert_allclose(off_the_upper_limit.short_step, [0.0, 0.0], rtol=0.0, atol=0.0)
    for way, first_variable in ((1.0, 1.0), (-1.0, 0.0)):
        with_one_left = principal(way, 0.5, first_variable)
        assert len(with_one_left.moves) == 2
        assert_allclose(with_one_left.moves[0], [0.0, way * whole_step[1]], rtol=1e-9, atol=0.0)
        assert_allclose(with_one_left.moves[1], [0.0, way * flatter[1]], rtol=1e-9, atol=0.0)
        assert_allclose(with_one_left.short_step, [0.0, 0.0], rtol=0.0, atol=0.0)
    for way, first_variable in ((1.0, 0.0), (-1.0, 1.0)):
        on_the_other = principal(way, 0.5, first_variable, is_exchanged=True)
        assert on_the_other.moves == []
        left_of_it = [0.0, way * whole_step[0]]
        assert_allclose(on_the_other.short_step, left_of_it, rtol=1e-9, atol=0.0)


def test_a_slope_that_a_limit_forbids_most_of_is_not_followed() -> None:
    # p x + x**2 / 2 + x y / 2 + 3 y**2 / 20 over x >= 0, from x = 0 with y on its lower
    # limit, 0, and p = -1.6e-8: the second derivatives and the slope of the test before
    # this one. For x >= 0 and y >= 0 the cost is at least p x + x**2 / 2, which is least
    # at x = -p: the least is 1.6e-8 from the start, less than the 1e-7 from which a move
    # of the refinement counts, so that the start is a right result and is kept. The model
    # has its least along the open directions 1.6e-7 beyond the limit of y, which was taken
    # for a step that counts: the start was left for a point 1.2e-8 away.
    slope = -1.6e-8

    def cost(point: jax.Array) -> jax.Array:
        x, y = point[0] - 0.5, point[1]
        return slope * x + x**2 / 2 + x * y / 2 + 3 * y**2 / 20

    problem = scaled_problem(2, cost, [lambda point: point[0] - 0.5], [False])
    problem = replace(problem, offsets=np.array([-0.5, 0.0]))

    result = refine(problem, np.array([0.5, 0.0]), 1.0, 50)

    assert result.converged
    assert result.step_count == 0
    assert_allclose(result.point, [0.5, 0.0], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("room", [5.0e-8, 2.0e-7])
def test_a_slope_towards_a_limit_within_the_tolerance_is_followed_onto_it(room: float) -> None:
    # The sixth example of the table of validation-saddles-verified-as-minima,
    # t**2 / 2 - t / 10 + q + a q over
    # q >= 0 with t = b + 1e-9 a, where the upper limit of b is `room` beyond the start and
    # not 1/2. The cost falls as t rises: b goes to its limit, which lowers the cost by
    # room / 10, and from there a rises to its own, half its range away, which raises t by
    # 5e-10 more. The least is -(room + 5e-10) / 10 + (room + 5e-10)**2 / 2, with the
    # multiplier 1 + a = 3/2. The step to the least of the model is 1/10 long, and the limit
    # cuts it to `room`: it is a move also where that is less than 1e-7, found by the
    # sixth review of the change, which had the start converged again for 5e-8.
    width = 0.5 + room

    def cost(point: jax.Array) -> jax.Array:
        a, b, q = point[0] - 0.5, width * point[1] - 0.5, point[2] - 0.5
        along = b + 1.0e-9 * a
        return along**2 / 2 - 0.1 * along + q + a * q

    problem = scaled_problem(3, cost, [lambda point: point[2] - 0.5], [False])
    problem = replace(problem, offsets=np.array([-0.5, -0.5 / width, -0.5]))

    result = refine(problem, np.array([0.5, 0.5 / width, 0.5]), 1.0, 50)

    least = -(room + 5.0e-10) / 10 + (room + 5.0e-10) ** 2 / 2
    assert result.converged
    assert_allclose(result.point, [1.0, 1.0, 0.5], rtol=0.0, atol=0.0)
    assert_allclose(float(cost(jnp.asarray(result.point))), least, rtol=1e-6)
    assert_allclose(result.multipliers, [1.5], rtol=1e-12)


def rationals(rows: list[list[Any]]) -> list[list[Fraction]]:
    """Return rows of numbers as rows of rationals."""
    return [[Fraction(entry) for entry in row] for row in rows]


def none_below_zero(count: int) -> list[list[Fraction]]:
    """Return the conditions that keep each of some unknowns from falling below zero."""
    return [
        [Fraction(-1 if column == row else 0) for column in range(count)] for row in range(count)
    ]


EXACT_PROGRAMS: dict[
    str, tuple[list[Any], list[list[Any]], list[Any], Fraction, list[Fraction] | None]
] = {
    # x + y under x <= 2, y <= 3 and x + y <= 4: the last condition gives 4, on the edge from
    # (1, 3) to (2, 2).
    "an edge": ([1, 1], [[1, 0], [0, 1], [1, 1]], [2, 3, 4], Fraction(4), None),
    # -x under x >= -3: 3, at an unknown below zero.
    "an unknown below zero": ([-1], [[-1]], [3], Fraction(3), [Fraction(-3)]),
    # x under 3 x <= 1: a third, and no float.
    "a third": ([1], [[3]], [1], Fraction(1, 3), [Fraction(1, 3)]),
    # The least and the largest of x + y under x >= 1, y >= 2 and x + y <= 5, where zero meets
    # no condition but the last: 3 at (1, 2), and 5.
    "rooms below zero, the least": (
        [-1, -1],
        [[-1, 0], [0, -1], [1, 1]],
        [-1, -2, 5],
        Fraction(-3),
        [Fraction(1), Fraction(2)],
    ),
    "rooms below zero, the largest": (
        [1, 1],
        [[-1, 0], [0, -1], [1, 1]],
        [-1, -2, 5],
        Fraction(5),
        None,
    ),
    # x under x + y = -2, as two conditions, and x <= 7: 7 at (7, -9).
    "an equality": (
        [1, 0],
        [[1, 1], [-1, -1], [1, 0]],
        [-2, 2, 7],
        Fraction(7),
        [Fraction(7), Fraction(-9)],
    ),
    # Beale's program, on which the rule of the largest rate goes round for ever: the largest of
    # 3 a / 4 - 150 b + c / 50 - 6 d under a / 4 - 60 b - c / 25 + 9 d <= 0,
    # a / 2 - 90 b - c / 50 + 3 d <= 0, c <= 1 and no unknown below zero. With c = 1 and
    # b = d = 0 the first two conditions are a <= 4/25 and a <= 1/25: the value is
    # 3/100 + 1/50 = 1/20, at (1/25, 0, 1, 0).
    "a program that cycles": (
        [Fraction(3, 4), -150, Fraction(1, 50), -6],
        [
            [Fraction(1, 4), -60, Fraction(-1, 25), 9],
            [Fraction(1, 2), -90, Fraction(-1, 50), 3],
            [0, 0, 1, 0],
            *none_below_zero(4),
        ],
        [0, 0, 1, 0, 0, 0, 0],
        Fraction(1, 20),
        [Fraction(1, 25), Fraction(0), Fraction(1), Fraction(0)],
    ),
}


@pytest.mark.parametrize("name", EXACT_PROGRAMS)
def test_an_exact_program_gives_the_largest_value_and_unknowns_that_reach_it(name: str) -> None:
    gains, rates, room, value, point = EXACT_PROGRAMS[name]
    exact_gains, exact_rates = rationals([gains])[0], rationals(rates)
    exact_room = rationals([room])[0]

    best = _exact_largest(exact_gains, exact_rates, exact_room)

    assert best is not None
    assert best.value == value
    assert point is None or best.point == point
    # The unknowns meet every condition and give the value, to the letter.
    reached = [
        sum(rate * unknown for rate, unknown in zip(row, best.point, strict=True))
        for row in exact_rates
    ]
    assert all(quantity <= bound for quantity, bound in zip(reached, exact_room, strict=True))
    assert (
        sum(gain * unknown for gain, unknown in zip(exact_gains, best.point, strict=True)) == value
    )
    # Twice the gains give twice the value, and a condition that every point meets changes nothing.
    doubled = _exact_largest([2 * gain for gain in exact_gains], exact_rates, exact_room)
    spare = _exact_largest(
        exact_gains, [*exact_rates, [Fraction(0)] * len(gains)], [*exact_room, Fraction(1)]
    )
    assert doubled is not None
    assert spare is not None
    assert (doubled.value, spare.value) == (2 * value, value)


def test_an_exact_program_that_nothing_bounds_has_no_value_and_one_without_a_point_has_none() -> (
    None
):
    # x under x >= 0: no condition stops it. The unknowns that are returned meet the condition.
    # x <= 0 with x >= 1: no unknown meets both. And the function that is zero everywhere has
    # the value zero wherever a point exists, which is how a program is asked whether it has one.
    unbounded = _exact_largest([Fraction(1)], [[Fraction(-1)]], [Fraction(0)])
    empty = _exact_largest([Fraction(1)], rationals([[1], [-1]]), rationals([[0, -1]])[0])
    level = _exact_largest([Fraction(0)], rationals([[1], [-1]]), rationals([[5, -2]])[0])

    assert unbounded is not None
    assert unbounded.value is None
    assert unbounded.point[0] >= 0
    assert empty is None
    assert level is not None
    assert level.value == 0
    assert 2 <= level.point[0] <= 5


@pytest.mark.parametrize("seed", range(40))
def test_an_exact_program_agrees_with_another_solver(seed: int) -> None:
    # Programs of two to five unknowns, with small whole rates, under four to nine conditions
    # that the origin meets by 1 to 4. For every other seed each unknown is kept between -3
    # and 3 besides, by conditions like the others. Their largest value is taken by SciPy's
    # solver HiGHS as well, which works in floats and by another method. It is the same number
    # to rounding, and the same answer where nothing bounds the function, which is so for no
    # program whose unknowns are kept.
    generator = np.random.default_rng(seed)
    count, conditions = int(generator.integers(2, 6)), int(generator.integers(4, 10))
    gains = generator.integers(-3, 4, count)
    rates = generator.integers(-3, 4, (conditions, count))
    room = generator.integers(1, 5, conditions)
    is_boxed = seed % 2 == 0
    if is_boxed:
        rates = np.vstack([rates, np.eye(count, dtype=int), -np.eye(count, dtype=int)])
        room = np.concatenate([room, np.full(2 * count, 3)])

    best = _exact_largest(
        rationals([gains.tolist()])[0], rationals(rates.tolist()), rationals([room.tolist()])[0]
    )
    other = linprog(-gains, A_ub=rates, b_ub=room, bounds=(None, None), method="highs")

    assert best is not None
    if other.status == 3:
        assert best.value is None
        assert not is_boxed
    else:
        assert other.status == 0
        assert other.fun is not None
        assert best.value is not None
        assert_allclose(float(best.value), -other.fun, rtol=1e-9, atol=1e-12)


def test_the_program_of_balance_has_the_pulls_the_signs_and_the_reach_of_a_move() -> None:
    # The cost 5 (u0 - 1/2)**2 + 4 u0 + 5 u1 over 2 u0 + 3 u1 >= 4, at (1/2, 1), where the
    # margin vanishes and u1 is on its upper limit. With the multiplier m and the move d of u0
    # the pull is 4 + 10 d - 2 m along u0 and 5 - 3 m along u1. Along u0 it is nothing either
    # way, within 64 roundings of its terms, 4 + 2 * 2 + 1e-7 * 10. The upper limit holds u1
    # where what is left of the gradient along it is not above zero: 5 - 3 m is at most 64
    # roundings of 5 + 3 * 2. Then m is not negative, and d is within 1e-7 either way.
    problem = scaled_problem(
        2,
        lambda point: 5.0 * (point[0] - 0.5) ** 2 + 4.0 * point[0] + 5.0 * point[1],
        [lambda point: 2.0 * point[0] + 3.0 * point[1] - 4.0],
        [False],
    )
    expansion = _expand(problem, np.array([0.5, 1.0]), 1.0)
    working = _working_set(expansion)

    balance = _balance_program(expansion, working, np.array([2.0]), False)

    own = [Fraction(64.0 * EPSILON * (8.0 + 1.0e-6)), Fraction(64.0 * EPSILON * 11.0)]
    reach = Fraction(1.0e-7)
    assert (working.is_free.tolist(), working.limit_sign[1]) == ([True, False], -1.0)
    assert (balance.active.tolist(), balance.free.tolist()) == ([0], [0])
    assert balance.rates == rationals([[-2, 10], [2, -10], [-3, 0], [-1, 0], [0, 1], [0, -1]])
    assert balance.room == [own[0] - 4, own[0] + 4, own[1] - 5, Fraction(0), reach, reach]

    # Where the value counts, a pull may be off by 64 roundings of the cost and of its terms
    # if that is more. The cost is 7 at the point, and its terms come to
    # 4 / 2 + 5 + 10 / 8 = 8.25 with the variables at 1/2 and 1: 15.25 together, which is
    # more than the terms of either pull. With the multiplier 10 the terms of the pulls are
    # 4 + 2 * 10 + 1e-7 * 10 and 5 + 3 * 10, which are more than that: each pull then keeps
    # the rounding of its own terms.
    counted = _balance_program(expansion, working, np.array([2.0]), True)
    larger = _balance_program(expansion, working, np.array([10.0]), True)

    known = Fraction(64.0 * EPSILON * 15.25)
    own = [Fraction(64.0 * EPSILON * (24.0 + 1.0e-6)), Fraction(64.0 * EPSILON * 35.0)]
    assert (expansion.value, expansion.value_terms) == (7.0, 8.25)
    assert counted.rates == larger.rates == balance.rates
    assert counted.room == [known - 4, known + 4, known - 5, Fraction(0), reach, reach]
    assert larger.room == [own[0] - 4, own[0] + 4, own[1] - 5, Fraction(0), reach, reach]


BALANCED_CASES: dict[
    str, tuple[Any, list[list[float]], list[bool], list[float], list[list[float]]]
] = {
    # Case 1 of issue 66: two variables in units 2**66 apart, the second on its upper limit,
    # two equalities and an inequality. The balance along the first variable gives the first
    # multiplier as -327680 - 3 * 2**28 times the second plus 2**41 times the third. The pull
    # on the second variable is then 5 * 2**29 + 2**44 times the second multiplier, which
    # holds the variable only where that multiplier is at most -5 * 2**-15, and the third is
    # at least zero: the first is at least -327680 + 15 * 2**13 = -204800.
    "issue 66, case 1": (
        lambda point: -5.0 * 2.0**-35 * point[0] - 15.0 * 2.0**29 * point[1],
        [[2.0**-51, 2.0**15], [3.0 * 2.0**-23, 2.0**43], [-(2.0**-10), -(2.0**56)]],
        [True, True, False],
        [0.5, 1.0],
        [[-204800.0, np.inf], [-np.inf, -5.0 * 2.0**-15], [0.0, np.inf]],
    ),
    # Case 2 of issue 66: the equalities a = (1, 1, 2, 1) and b = a + 2**-19 (1, 0, 1, 0) and
    # the inequality a - b, with a cost whose gradient is 3 a - b. With the multiplier m of
    # a - b, which is at least zero, those of a and b are 3 - m and m - 1.
    "issue 66, case 2": (
        lambda point: jnp.array([2.0 - 2.0**-19, 2.0, 4.0 - 2.0**-19, 2.0]) @ point,
        [
            [1.0, 1.0, 2.0, 1.0],
            [1.0 + 2.0**-19, 1.0, 2.0 + 2.0**-19, 1.0],
            [-(2.0**-19), 0.0, -(2.0**-19), 0.0],
        ],
        [True, True, False],
        [0.5, 0.5, 0.5, 0.5],
        [[-np.inf, 3.0], [-1.0, np.inf], [0.0, np.inf]],
    ),
    # Case 3 of issue 67: P = (0, 1, 2, 0) twice, W = (0, 3, 1, 0) and Z = (1, 1, 1, 1), with a
    # gradient of the cost of 2 P + W and a curvature of 1e4 along the first variable. The
    # two multipliers of P add up to 2 and that of W is 1. That of Z is nothing: it is all of
    # the pull along the fourth variable, which is free and which nothing curves.
    "issue 67, case 3": (
        lambda point: 5.0e3 * (point[0] - 0.5) ** 2 + 5.0 * point[1] + 5.0 * point[2],
        [[0.0, 1.0, 2.0, 0.0], [0.0, 1.0, 2.0, 0.0], [0.0, 3.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]],
        [False, False, False, False],
        [0.5, 0.5, 0.5, 0.5],
        [[0.0, 2.0], [0.0, 2.0], [1.0, 1.0], [0.0, 0.0]],
    ),
}


@pytest.mark.parametrize("name", BALANCED_CASES)
def test_the_ends_of_the_multipliers_over_the_program_are_those_of_exact_arithmetic(
    name: str,
) -> None:
    # Linear margins that vanish at the point, each with its gradient as given. Every pull is
    # allowed the rounding of its own terms. The ends are those of the comments above, to a
    # part in 1e6 of the largest multiplier that bounds them, which a move of 1e-7 and those
    # roundings stay within.
    cost, rows, is_equality, point, expected = BALANCED_CASES[name]
    centre = jnp.asarray(point)

    def margin(row: jax.Array) -> ScalarFunction:
        return lambda place: row @ (place - centre)

    margins = [margin(jnp.asarray(row)) for row in rows]
    problem = scaled_problem(len(point), cost, margins, is_equality)
    expansion = _expand(problem, np.array(point), 1.0)
    working = _working_set(expansion)
    reported = np.zeros(len(rows))

    ranges = _balanced_ranges(_balance_program(expansion, working, reported, False), len(rows))

    assert ranges is not None
    assert_allclose(ranges, expected, rtol=1e-6, atol=1e-6)


def test_a_program_of_balance_without_a_point_has_no_ranges() -> None:
    # The cost u0 + u1 over u0 + u1 >= 1 at (1/2, 1/2): the multiplier 1 balances it. With
    # the cost u0 + 2 u1 none does, and a move changes nothing of a linear problem.
    margin = [lambda point: point[0] + point[1] - 1.0]
    balanced = _expand(
        scaled_problem(2, lambda point: point[0] + point[1], margin, [False]),
        np.array([0.5, 0.5]),
        1.0,
    )
    lacking = _expand(
        scaled_problem(2, lambda point: point[0] + 2.0 * point[1], margin, [False]),
        np.array([0.5, 0.5]),
        1.0,
    )
    reported = np.array([1.0])

    with_point = _balanced_ranges(
        _balance_program(balanced, _working_set(balanced), reported, False), 1
    )
    without = _balanced_ranges(_balance_program(lacking, _working_set(lacking), reported, False), 1)

    assert with_point is not None
    assert_allclose(with_point, [[1.0, 1.0]], rtol=1e-12)
    assert without is None


def test_gradients_that_depend_on_one_another_to_the_letter_alone_get_the_programs_ranges() -> None:
    # Case 2 of issue 66, with the multipliers -1, 3 and 4. Rounding leaves the three
    # gradients independent, with a pivot just above the tolerance, and each range was the
    # multiplier given. To the letter the third is the first less the second: with its
    # multiplier m, which is not negative, those of the first two are 3 - m and m - 1, as
    # `BALANCED_CASES` has it. The gradients are 2**-19 apart, so that the 64 roundings of
    # each pull, of terms that come to 12 at the most, move an end by no more than 1e-6.
    first = np.array([1.0, 1.0, 2.0, 1.0])
    second = np.array([1.0 + 2.0**-19, 1.0, 2.0 + 2.0**-19, 1.0])
    multipliers = np.array([-1.0, 3.0, 4.0])
    expansion = linear_corner(
        [first, second, first - second], multipliers, [True, True, False], [0.5] * 4
    )
    free = np.arange(4)
    gradients, bends, scales = active_set._gradient_rows(expansion, np.arange(3), free)
    counted = active_set._factor_gradients(
        gradients / scales[:, None], bends / scales[:, None], np.array([True, True, False])
    )

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert counted[3] == 3
    assert active_set._exact_rank(active_set._fractions(gradients)) == 2
    assert_allclose(ranges, [[-np.inf, 3.0], [-1.0, np.inf], [0.0, np.inf]], rtol=0.0, atol=1e-6)
    assert not np.signbit(ranges[2, 0])


@pytest.mark.parametrize(
    ("rows", "rank"),
    [
        ([[1, 2, 3], [2, 4, 6], [1, 0, 1]], 2),
        ([[0, 0, 0], [0, 0, 0]], 0),
        ([[0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 1, 1]], 3),
        # The second row is the first but for one part in 2**60, which no float sum shows.
        ([[1, 1], [1, Fraction(2**60 + 1, 2**60)]], 2),
        ([[Fraction(1, 3), Fraction(1, 7)], [Fraction(7, 3), 1]], 1),
    ],
)
def test_the_exact_rank_counts_the_rows_that_are_no_combination_of_the_others(
    rows: list[list[Any]], rank: int
) -> None:
    exact = np.array(rationals(rows), dtype=np.object_).reshape(len(rows), -1)

    assert active_set._exact_rank(exact) == rank
    assert active_set._exact_rank(exact[::-1]) == rank


def shared_sum(free_count: int, held_count: int) -> Any:
    """Expand a point where the margin u0 + u1 - 1 is given twice, among other variables.

    The multipliers 1 and 2 balance the cost, which curves by 1 along every variable. The
    variables after the first two are in no margin: ``free_count - 2`` of them are free, and
    ``held_count`` are on their lower limits, which the cost pulls them against.
    """
    count = free_count + held_count
    rows = np.zeros((2, count))
    rows[:, :2] = 1.0
    pull = [0.0] * free_count + [1.0] * held_count
    return corner_of_linear_margins(rows, [1.0, 2.0], pull=pull)


@pytest.mark.parametrize(
    ("free_count", "held_count", "is_asked"),
    [
        # 16 unknowns and 62 conditions, then 17 unknowns.
        (14, 4, True),
        (15, 0, False),
        # 16 unknowns with 64 conditions, then with 65.
        (14, 6, True),
        (14, 7, False),
    ],
)
def test_the_program_of_balance_is_asked_up_to_16_unknowns_and_64_conditions(
    monkeypatch: pytest.MonkeyPatch, free_count: int, held_count: int, is_asked: bool
) -> None:
    # The margin of `shared_sum`, with gradients that are taken as not told apart. The
    # unknowns of the program are the two multipliers and the move of each free variable. Its
    # conditions are two for the pull along each free variable and two for its move, one for
    # the pull on each held variable, and one for the sign of each multiplier: 4 f + h + 2.
    # Where it is asked, the two multipliers share their sum, 3 but for what a move of 1e-7
    # along the first two variables changes the gradient by. Where it is not, nothing is known
    # of the ranges.
    expansion = shared_sum(free_count, held_count)
    working = _working_set(expansion)
    balance = _balance_program(expansion, working, np.array([1.0, 2.0]), False)
    monkeypatch.setattr(active_set, "_dependence", lambda *_: None)

    ranges = _multiplier_ranges(expansion, np.array([1.0, 2.0])).ends

    assert len(balance.rates[0]) == 2 + free_count
    assert len(balance.rates) == 4 * free_count + held_count + 2
    assert (len(balance.rates[0]) <= 16 and len(balance.rates) <= 64) == is_asked
    assert active_set._is_asked(expansion, working) == is_asked
    if is_asked:
        assert_allclose(ranges, [[0.0, 3.0 + 1.0e-7], [0.0, 3.0 + 1.0e-7]], rtol=1e-12, atol=0.0)
    else:
        assert np.all(np.isnan(ranges))


@pytest.mark.parametrize(("spare_count", "is_asked"), [(9, True), (10, False)])
def test_ranges_that_were_numbers_stay_where_the_program_is_not_asked(
    monkeypatch: pytest.MonkeyPatch, spare_count: int, is_asked: bool
) -> None:
    # Case 2 of issue 66 with more variables, which are in no margin and free: 3 multipliers
    # and 4 + n moves. With 13 moves the program is asked and gives the ranges of that case.
    # With 14 it is not, and each range is the multiplier given, as it was before the program:
    # the gradients are then not asked either whether they depend on one another to the
    # letter, which costs rational arithmetic that grows with the size and would change
    # nothing.
    exact_rank = active_set._exact_rank
    ranked: list[int] = []

    def counting(rows: Any) -> int:
        ranked.append(1)
        return exact_rank(rows)

    monkeypatch.setattr(active_set, "_exact_rank", counting)
    first = np.array([1.0, 1.0, 2.0, 1.0] + [0.0] * spare_count)
    second = first + 2.0**-19 * np.array([1.0, 0.0, 1.0, 0.0] + [0.0] * spare_count)
    multipliers = np.array([-1.0, 3.0, 4.0])
    point = [0.5] * (4 + spare_count)
    expansion = linear_corner(
        [first, second, first - second], multipliers, [True, True, False], point
    )

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert (3 + 4 + spare_count <= 16) == is_asked
    assert ranked == [1] * is_asked
    if is_asked:
        assert_allclose(
            ranges, [[-np.inf, 3.0], [-1.0, np.inf], [0.0, np.inf]], rtol=0.0, atol=1e-6
        )
    else:
        assert ranges.tolist() == [[-1.0, -1.0], [3.0, 3.0], [4.0, 4.0]]


def test_the_program_of_balance_is_not_asked_where_other_multipliers_give_another_curvature() -> (
    None
):
    # The margin of `shared_sum` with nothing besides. The program gives each multiplier from
    # 0 to 3 + 1e-7. With a working set that is marked as giving another curvature for other
    # multipliers, the second derivatives of the program would change with its unknowns: it
    # is not asked, and nothing is known of the ranges.
    expansion = shared_sum(2, 0)
    working = _working_set(expansion)
    marked = replace(working, base=replace(working.base, is_ambiguous=True))
    multipliers = np.array([1.0, 2.0])

    asked = active_set._program_ranges(expansion, working, multipliers).ends
    unasked = active_set._program_ranges(expansion, marked, multipliers).ends

    assert not working.base.is_ambiguous
    assert (active_set._is_asked(expansion, working), active_set._is_asked(expansion, marked)) == (
        True,
        False,
    )
    assert_allclose(asked, [[0.0, 3.0 + 1.0e-7], [0.0, 3.0 + 1.0e-7]], rtol=1e-12, atol=0.0)
    assert np.all(np.isnan(unasked))


def test_an_end_or_a_multiplier_beyond_the_floats_is_the_largest_float() -> None:
    # A program of one multiplier m, with 10**-400 m <= 1 and m >= 0, written by hand: its
    # upper end is 10**400, which no float is. The end is given as the largest float. With
    # m >= 10**400 in the place of the first condition, the multiplier of the program that is
    # nearest to 1 is 10**400, and is reported as the largest float as well.
    huge = Fraction(10) ** 400
    none = np.zeros(0, dtype=np.intp)
    bounded = active_set._Balance(
        [[1 / huge], [Fraction(-1)]], [Fraction(1), Fraction(0)], np.array([0]), none
    )
    beyond = active_set._Balance([[Fraction(-1)]], [-huge], np.array([0]), none)

    ends = _balanced_ranges(bounded, 1)
    nearest = active_set._nearest_multipliers(beyond, np.array([1.0]))

    assert ends is not None
    assert ends.tolist() == [[0.0, np.finfo(np.float64).max]]
    assert nearest.tolist() == [np.finfo(np.float64).max]


def held_corner(pull: float) -> Any:
    """Expand the cost 5 (u0 - 1/2)**2 + 4 u0 + p u1 over 2 u0 + 3 u1 >= 4 at (1/2, 1).

    The margin vanishes there and u1 is on its upper limit. With the multiplier m and the move
    d of u0, the balance along u0 is 4 + 10 d = 2 m, and the limit holds u1 where
    p - 3 m is not above zero.
    """
    problem = scaled_problem(
        2,
        lambda point: 5.0 * (point[0] - 0.5) ** 2 + 4.0 * point[0] + pull * point[1],
        [lambda point: 2.0 * point[0] + 3.0 * point[1] - 4.0],
        [False],
    )
    return _expand(problem, np.array([0.5, 1.0]), 1.0)


@pytest.mark.parametrize(
    ("multiplier", "move", "is_met"),
    [
        # The multiplier 2 balances the gradient along u0 with no move, and holds u1.
        (2.0, 0.0, True),
        # Another multiplier leaves a pull along u0, which a move of 1/20 would take away:
        # it is further than the tolerance on a step.
        (2.25, 0.0, False),
        (2.25, 0.05, False),
        # A move within the tolerance, with the multiplier that it asks for.
        (2.0 + 4.0e-7, 8.0e-8, True),
    ],
)
def test_multipliers_and_a_move_are_held_to_every_condition_of_the_program(
    multiplier: float, move: float, is_met: bool
) -> None:
    expansion = held_corner(5.0)
    balance = _balance_program(expansion, _working_set(expansion), np.array([2.0]), False)

    met = active_set._is_met(balance, np.array([multiplier]), np.array([move, 0.0]))

    assert met is is_met


def test_the_move_that_a_point_lacks_is_the_shortest_that_balances_it() -> None:
    # The corner of `held_corner`. With p = 5 the multiplier 2 balances it where it is: it
    # lacks nothing. With p = 7 the limit holds u1 only from m = 7/3 on, which the balance
    # along u0 has with a move of (2 * 7/3 - 4) / 10 = 1/15 and no shorter one. And where the
    # cost does not curve, no move changes the gradient: there is none.
    balanced, lacking = held_corner(5.0), held_corner(7.0)
    flat = scaled_problem(
        2,
        lambda point: 4.0 * point[0] + 7.0 * point[1],
        [lambda point: 2.0 * point[0] + 3.0 * point[1] - 4.0],
        [False],
    )
    level = _expand(flat, np.array([0.5, 1.0]), 1.0)
    multipliers = np.array([2.0])

    moves = [
        active_set._missing_move(expansion, _working_set(expansion), multipliers)
        for expansion in (balanced, lacking, level)
    ]

    assert moves[0] is None
    assert moves[1] is not None
    assert moves[2] is not None
    assert_allclose(moves[1], [1.0 / 15.0, 0.0], rtol=1e-12)
    assert moves[2].tolist() == [0.0, 0.0]


@pytest.mark.parametrize(
    ("pull", "values", "taken"),
    [
        (5.0, (None, None), None),
        # The cost is 9 at the corner with p = 7, and 8 roundings of the two values are
        # 8 * 2.2e-16 * 18 = 3.2e-14: a trial that ends 5e-14 lower is lower, and one that ends
        # 2.5e-14 lower, as high, or that takes nothing, is not. The first of the two trials
        # that ends lower is taken, and the second is made only where the first is not.
        (7.0, (6.5, 6.0), 0),
        (7.0, (9.0 - 5.0e-14, None), 0),
        (7.0, (9.0 - 2.5e-14, 6.5), 1),
        (7.0, (9.0, 9.0 - 5.0e-14), 1),
        (7.0, (None, 6.5), 1),
        (7.0, (9.0 - 2.5e-14, 9.0), None),
        (7.0, (None, 9.0 - 2.5e-14), None),
        (7.0, (None, None), None),
    ],
)
def test_a_verified_point_that_is_not_balanced_is_left_only_for_a_lower_one(
    pull: float, values: tuple[float | None, float | None], taken: int | None
) -> None:
    # The corner of `held_corner`, taken as verified with the multiplier 2. Balanced, with
    # p = 5, it is reported as it is, and no move is tried. With p = 7 it lacks a move of 1/15
    # along u0. The direction of that move is tried first, as far as the limits allow: u0 is
    # half of its range below its upper limit, and that move is 1/2 long. The move of 1/15
    # itself is tried after it. Each is tried whole or in part, as a move of the model of the
    # working set. Where a trial ends lower by more than the rounding of the cost, the
    # refinement goes on from its end. Where neither does, the point stays verified, and is
    # marked as not balanced.
    expansion = held_corner(pull)
    working = _working_set(expansion)
    verified = _Assessment(None, np.array([2.0]), MESSAGE_VERIFIED, working=working)
    ends = ([0.9, 1.0], [0.55, 1.0])
    tried: list[tuple[Any, ...]] = []

    def try_move(*given: Any) -> _Taken | None:
        tried.append(given)
        value = values[len(tried) - 1]
        return None if value is None else _Taken(np.array(ends[len(tried) - 1]), False, value)

    assessment = active_set._asked_for_balance(expansion, working, try_move, verified)

    if pull == 5.0:
        assert tried == []
        assert assessment is verified
        return
    assert len(tried) == (1 if taken == 0 else 2)
    for given, length in zip(tried, (0.5, 1.0 / 15.0), strict=False):
        move, allowed, solution, is_free, is_active, is_whole_only = given
        assert_allclose(move, [length, 0.0], rtol=1e-12)
        assert (allowed, is_whole_only) == (1.0, False)
        assert solution is working.base
        assert (is_free.tolist(), is_active.tolist()) == ([True, False], [True])
    if taken is None:
        assert assessment == replace(verified, is_balanced=False)
    else:
        assert assessment.moved_to is not None
        assert assessment.moved_to.tolist() == ends[taken]
        assert assessment.message == MESSAGE_LIMIT


def test_a_point_that_is_not_verified_is_not_asked_for_its_balance() -> None:
    # The corner of `held_corner` with p = 7, which is not balanced, as an assessment that
    # did not verify it: nothing is asked and nothing is tried.
    expansion = held_corner(7.0)
    working = _working_set(expansion)
    refused = _Assessment(None, np.zeros(1), MESSAGE_NO_DECREASE)

    def try_move(*_: Any) -> _Taken | None:
        raise AssertionError("no move is to be tried")

    assert active_set._asked_for_balance(expansion, working, try_move, refused) is refused


def test_the_ranges_of_a_point_that_is_not_balanced_are_not_known() -> None:
    # The margin of `shared_sum` given twice, with a third margin that does not hold at the
    # point. Balanced, the two multipliers go from 0 to 3. Marked as not balanced, no
    # multipliers are those of the point: the ranges of the two are unknown, and the third
    # keeps its multiplier, zero.
    rows = np.array([[1.0, 1.0], [1.0, 1.0]])
    centre = jnp.array([0.5, 0.5])
    problem = scaled_problem(
        2,
        lambda point: 3.0 * jnp.sum(point) + 0.5 * jnp.sum((point - centre) ** 2),
        [
            lambda point: jnp.asarray(rows[0]) @ (point - centre),
            lambda point: jnp.asarray(rows[1]) @ (point - centre),
            lambda point: point[0] - 0.25,
        ],
        [False, False, False],
    )
    expansion = _expand(problem, np.array([0.5, 0.5]), 1.0)
    working = _working_set(expansion)
    verified = _Assessment(None, np.array([1.0, 2.0, 0.0]), MESSAGE_VERIFIED, working=working)

    known = active_set._reported(expansion, verified).ends
    unknown = active_set._reported(expansion, replace(verified, is_balanced=False)).ends
    without = active_set._reported(
        expansion, replace(verified, is_balanced=False, working=None)
    ).ends

    assert_allclose(known, [[0.0, 3.0], [0.0, 3.0], [0.0, 0.0]], rtol=0.0, atol=1e-9)
    assert np.all(np.isnan(unknown[:2]))
    assert unknown[2].tolist() == [0.0, 0.0]
    assert_allclose(without, unknown, rtol=0.0, atol=0.0, equal_nan=True)
    # A point that is not verified has the multipliers of its assessment and no ranges,
    # whatever its working set would give.
    refused = active_set._reported(
        expansion, _Assessment(None, np.array([1.0, 2.0, 0.0]), MESSAGE_NO_DECREASE)
    )
    assert refused.multipliers.tolist() == [1.0, 2.0, 0.0]
    assert refused.ends.tolist() == [[0.0, 0.0]] * 3


@pytest.mark.parametrize(("spare_count", "is_asked"), [(14, True), (15, False)])
def test_the_move_that_a_point_lacks_is_not_looked_for_in_a_program_that_is_too_large(
    monkeypatch: pytest.MonkeyPatch, spare_count: int, is_asked: bool
) -> None:
    # The corner of `held_corner` with p = 7, which lacks a move of 1/15 along u0, among more
    # variables that are free, at the least of a curvature of their own and in no margin: the
    # program has one multiplier and 1 + n moves. With 16 unknowns it is solved. With 17 it is
    # not, and nothing is known of the balance of the point: it lacks no move that is known.
    # The program is then not set up either, so that the multipliers at hand are not checked
    # against it: nothing would follow from the check.
    balance_program = active_set._balance_program
    set_up: list[int] = []

    def counting(*given: Any) -> Any:
        set_up.append(1)
        return balance_program(*given)

    monkeypatch.setattr(active_set, "_balance_program", counting)

    def cost(point: jax.Array) -> jax.Array:
        spare = jnp.sum((point[2:] - 0.5) ** 2)
        return 5.0 * (point[0] - 0.5) ** 2 + 4.0 * point[0] + 7.0 * point[1] + spare

    problem = scaled_problem(
        2 + spare_count, cost, [lambda point: 2.0 * point[0] + 3.0 * point[1] - 4.0], [False]
    )
    expansion = _expand(problem, np.array([0.5, 1.0] + [0.5] * spare_count), 1.0)
    working = _working_set(expansion)

    move = active_set._missing_move(expansion, working, np.array([2.0]))
    marked = replace(working, base=replace(working.base, is_ambiguous=True))

    assert (2 + spare_count <= 16) == is_asked
    assert set_up == [1] * is_asked
    if is_asked:
        assert move is not None
        # A spare variable does not move but for the 64 roundings that its pull is known to,
        # over its curvature of 2.
        assert_allclose(move, [1.0 / 15.0] + [0.0] * (1 + spare_count), rtol=1e-12, atol=1e-12)
        # Nor is it looked for where other multipliers would give another curvature.
        assert active_set._missing_move(expansion, marked, np.array([2.0])) is None
    else:
        assert move is None


def test_a_point_with_no_free_variable_and_a_limit_that_does_not_hold_it_lacks_no_move() -> None:
    # The cost -u at u = 0, with no constraint: the limit does not hold the variable, which
    # the cost pulls into the range. The program has no unknown at all, and its one condition
    # fails: the point is not balanced, and there is no move to make it so.
    expansion = _expand(scaled_problem(1, lambda point: -point[0]), np.array([0.0]), 1.0)
    working = _working_set(expansion)

    move = active_set._missing_move(expansion, working, np.zeros(0))

    assert working.is_free.tolist() == [False]
    assert move is not None
    assert move.tolist() == [0.0]


def test_multipliers_that_are_of_a_point_of_the_program_are_reported_as_they_are() -> None:
    # The margin of `shared_sum` given twice: the two multipliers come to 3, within what a
    # move of 1e-7 changes the gradient by, which is 1e-7 for a curvature of 1. The
    # multipliers 1 and 2 are of a point of the program, and are kept to the last digit. The
    # multipliers 1 and 1 are not. A pair of the program comes to 3 - 1e-7 at the least, and
    # the pair whose largest difference from 1 and 1 is least has each at half of that.
    expansion = shared_sum(2, 0)
    balance = _balance_program(expansion, _working_set(expansion), np.array([1.0, 2.0]), False)

    kept = active_set._nearest_multipliers(balance, np.array([1.0, 2.0]))
    nearest = active_set._nearest_multipliers(balance, np.array([1.0, 1.0]))

    assert kept.tolist() == [1.0, 2.0]
    assert_allclose(nearest, [1.5 - 0.5e-7, 1.5 - 0.5e-7], rtol=1e-12)


def test_the_move_that_given_multipliers_ask_for_takes_the_pull_from_the_free_variables() -> None:
    # The corner of `held_corner` with p = 7: along u0, which is free, the pull is
    # 4 + 10 d - 2 m, and nothing with d = (2 m - 4) / 10. The variable on its limit does
    # not move.
    expansion = held_corner(7.0)
    balance = _balance_program(expansion, _working_set(expansion), np.array([2.0]), False)

    steps = [
        active_set._balancing_step(expansion, balance, np.array([multiplier]))
        for multiplier in (2.0, 2.25, 1.0)
    ]

    assert_allclose(steps, [[0.0, 0.0], [0.05, 0.0], [-0.2, 0.0]], rtol=1e-12, atol=1e-15)


def curved_corner() -> Any:
    """Expand the corner of `held_corner` with p = 7 and (u0 - 1/2)**2 added to its margin.

    The margin and its gradient are what they were at (1/2, 1). With the multiplier m the
    Lagrangian curves by 10 - 2 m along u0, and the pull along u0 is 4 + (10 - 2 m) d - 2 m.
    """
    problem = scaled_problem(
        2,
        lambda point: 5.0 * (point[0] - 0.5) ** 2 + 4.0 * point[0] + 7.0 * point[1],
        [lambda point: 2.0 * point[0] + 3.0 * point[1] - 4.0 + (point[0] - 0.5) ** 2],
        [False],
    )
    return _expand(problem, np.array([0.5, 1.0]), 1.0)


def test_the_curvature_of_a_constraint_counts_with_the_multiplier_given() -> None:
    # The corner of `curved_corner` with the multiplier 9/4: the Lagrangian curves by
    # 10 - 9/2 = 11/2 along u0, which is the rate of the move in the pull there, and the pull
    # 4 + 11 d / 2 - 9/2 is nothing with a move of 1/11.
    expansion = curved_corner()
    multipliers = np.array([2.25])

    balance = _balance_program(expansion, _working_set(expansion), multipliers, False)
    step = active_set._balancing_step(expansion, balance, multipliers)

    assert balance.rates[:2] == rationals([[-2, 5.5], [2, -5.5]])
    assert_allclose(step, [1.0 / 11.0, 0.0], rtol=1e-12, atol=0.0)


def test_the_program_is_not_solved_where_the_multipliers_at_hand_meet_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The corner of `held_corner` with p = 5, which the multiplier 2 balances with no move:
    # the check of one pass settles it, and no program is solved. With the multiplier 9/4
    # the move that it asks for is 1/20, further than the tolerance: the program is solved.
    expansion = held_corner(5.0)
    working = _working_set(expansion)
    solved: list[int] = []
    exact_largest = active_set._exact_largest

    def counting(*program: Any) -> Any:
        solved.append(1)
        return exact_largest(*program)

    monkeypatch.setattr(active_set, "_exact_largest", counting)

    assert active_set._missing_move(expansion, working, np.array([2.0])) is None
    assert solved == []
    assert active_set._missing_move(expansion, working, np.array([2.25])) is None
    assert solved == [1]


def test_a_point_verified_with_a_limit_released_has_the_ranges_of_the_program() -> None:
    # The first case of issue 67. The margins A = u0 + 2 u1 - 1/2 and B = u0 + u1 + u2 - 1/2,
    # the second given twice, with the cost 1e4 (u0 - 1/2)**2 / 2 + 2 u0 + 3 u1 + 0.999 u2,
    # at (1/2, 0, 0). With the multiplier a of A, the sum b of those of B and a move d of
    # u0, the balance along u0 is a + b = 2 + 1e4 d, the limit holds u1 if 2 a + b <= 3, and
    # u2 if b <= 0.999. With no move that leaves a <= 1 and b >= 1: no multipliers are those
    # of the point itself. With a move of up to 1e-7 the sum s = a + b goes from 1.999 to
    # 2.001, and a <= 3 - s with b = s - a <= 0.999 asks s <= 1.9995. So a goes from
    # 1.999 - 0.999 = 1 to 3 - 1.999 = 1.001, and each multiplier of B from 0 to 0.999.
    problem = scaled_problem(
        3,
        lambda point: (
            1.0e4 * (point[0] - 0.5) ** 2 / 2.0
            + 2.0 * point[0]
            + 3.0 * point[1]
            + (1.0 - 1.0e-3) * point[2]
        ),
        [
            lambda point: point[0] + 2.0 * point[1] - 0.5,
            lambda point: point[0] + point[1] + point[2] - 0.5,
            lambda point: point[0] + point[1] + point[2] - 0.5,
        ],
        [False, False, False],
    )

    result = refine(problem, np.array([0.5, 0.0, 0.0]), 1.0, 50)

    assert result.converged
    assert result.point.tolist() == [0.5, 0.0, 0.0]
    assert_allclose(
        result.multiplier_ranges,
        [[1.0, 1.001], [0.0, 0.999], [0.0, 0.999]],
        rtol=1e-9,
        atol=1e-12,
    )
    # The multipliers reported are of a point of that program: within the ranges, and with
    # a sum between 1.999 and 1.9995.
    low, high = result.multiplier_ranges.T
    assert np.all((result.multipliers >= low) & (result.multipliers <= high))
    assert 1.999 - 1e-9 <= float(np.sum(result.multipliers)) <= 1.9995 + 1e-9


def test_a_multiplier_reported_as_zero_leaves_the_ranges_of_the_program() -> None:
    # The second case of issue 67. The margins C = u0 - u2 and D = -u0 + u1 + u2 - 1 with the
    # cost 1e4 (u0 - 1/2)**2 / 2 + (u2 - 1/2)**2 / 2 - u0 + 0.999 u1 + u2, at (1/2, 1, 1/2).
    # With the multipliers c and d and the moves d0 and d2, the balance along u0 is
    # c - d = -1 + 1e4 d0 and along u2 it is c - d = -1 - d2, and the upper limit holds u1
    # if d >= 0.999. So d = c + 1 + d2 with a move d2 of up to 1e-7 either way: c goes from 0
    # and d from 1 - 1e-7, and nothing bounds either from above.
    problem = scaled_problem(
        3,
        lambda point: (
            1.0e4 * (point[0] - 0.5) ** 2 / 2.0
            + (point[2] - 0.5) ** 2 / 2.0
            - point[0]
            + (1.0 - 1.0e-3) * point[1]
            + point[2]
        ),
        [
            lambda point: point[0] - point[2],
            lambda point: -point[0] + point[1] + point[2] - 1.0,
        ],
        [False, False],
    )

    result = refine(problem, np.array([0.5, 1.0, 0.5]), 1.0, 50)

    assert result.converged
    assert result.point.tolist() == [0.5, 1.0, 0.5]
    assert_allclose(result.multiplier_ranges[:, 0], [0.0, 1.0 - 1.0e-7], rtol=1e-9, atol=1e-12)
    assert np.all(np.isposinf(result.multiplier_ranges[:, 1]))
    difference = float(result.multipliers[1] - result.multipliers[0])
    assert_allclose(difference, 1.0, rtol=0.0, atol=1.0e-7 + 1e-12)


@pytest.mark.parametrize("missing", [None, [0.0, 0.0], [0.1, 0.1]])
def test_a_converged_point_that_is_not_balanced_keeps_its_place_and_has_no_ranges(
    monkeypatch: pytest.MonkeyPatch, missing: list[float] | None
) -> None:
    # The cost 3 (u0 + u1) + ((u0 - 1/2)**2 + (u1 - 1/2)**2) / 2 over u0 + u1 >= 1, from
    # (1/2, 1/2): the margin holds the point with the multiplier 3, which is the only one,
    # and the point is balanced. Told that it is not, with no move that would balance it or
    # with one along which the cost rises, the refinement ends where it is all the same,
    # converged, with the multiplier of its model and with a range that is not known.
    problem = scaled_problem(
        2,
        lambda point: 3.0 * jnp.sum(point) + jnp.sum((point - 0.5) ** 2) / 2.0,
        [lambda point: point[0] + point[1] - 1.0],
        [False],
    )
    if missing is not None:
        monkeypatch.setattr(active_set, "_missing_move", lambda *_: np.array(missing))

    result = refine(problem, np.array([0.5, 0.5]), 1.0, 50)

    assert result.converged
    assert result.message == MESSAGE_VERIFIED
    assert (result.point.tolist(), result.step_count) == ([0.5, 0.5], 0)
    assert_allclose(result.multipliers, [3.0], rtol=1e-12)
    if missing is None:
        assert_allclose(result.multiplier_ranges, [[3.0, 3.0]], rtol=1e-12)
    else:
        assert np.all(np.isnan(result.multiplier_ranges))


def test_a_slope_below_what_the_quantity_is_known_to_leaves_a_point_balanced() -> None:
    # The cost 1 + s u with s = 1e-15, at u = 1/2 and with no constraint. Over the whole range
    # of u the slope changes the cost by 1e-15, and the cost is known to 64 roundings of its
    # value and of its terms, 1.4e-14 * (1 + s): the point is balanced. Without the 1 the
    # cost and its terms come to s, and 64 roundings of that are far below the slope: the
    # point is not balanced, and no move makes it so, since nothing curves.
    # A cost of -1 + s u is known to the same as one of 1 + s u: it is the magnitude of the
    # value that counts.
    slope = 1.0e-15
    known = _expand(scaled_problem(1, lambda point: 1.0 + slope * point[0]), np.array([0.5]), 1.0)
    below = _expand(scaled_problem(1, lambda point: slope * point[0] - 1.0), np.array([0.5]), 1.0)
    bare = _expand(scaled_problem(1, lambda point: slope * point[0]), np.array([0.5]), 1.0)

    lacking = [
        active_set._missing_move(expansion, _working_set(expansion), np.zeros(0))
        for expansion in (known, below, bare)
    ]

    assert 64.0 * EPSILON * slope < slope < 64.0 * EPSILON * 1.0
    assert lacking[0] is None
    assert lacking[1] is None
    assert lacking[2] is not None
    assert lacking[2].tolist() == [0.0]


@pytest.mark.parametrize(
    ("place", "up", "down"),
    [(0.5, 1.0e-7, 1.0e-7), (5.0e-8, 1.0e-7, 5.0e-8), (1.0 - 2.0e-8, 1.0 - (1.0 - 2.0e-8), 1.0e-7)],
)
def test_the_move_of_the_program_stops_at_a_limit(place: float, up: float, down: float) -> None:
    # The cost u**2 with no constraint. The one unknown of the program is the move of u, and
    # its last two conditions bound it: by 1e-7 either way, and by the distance to a limit
    # where that is nearer, which a free variable can be.
    expansion = _expand(scaled_problem(1, lambda point: point[0] ** 2), np.array([place]), 1.0)
    working = _working_set(expansion)

    balance = _balance_program(expansion, working, np.zeros(0), False)

    assert working.is_free.tolist() == [True]
    assert balance.rates == rationals([[2], [-2], [1], [-1]])
    assert balance.room[2:] == [Fraction(up), Fraction(down)]


def test_the_nearest_multipliers_have_the_least_largest_difference() -> None:
    # The equalities u0 + u1 = 1 and 3 (u0 + u1) = 3 with the cost
    # 3 (u0 + u1) + ((u0 - 1/2)**2 + (u1 - 1/2)**2) / 2, at (1/2, 1/2). Along either variable
    # the balance is m1 + 3 m2 = 3 + d, with a move d of up to 1e-7. From the multipliers 5
    # and 0, which are no such pair, the pair 5 - t and -t is one where 5 - 4 t = 3 + d, and
    # t is least with the largest move: t = 1/2 - 0.25e-7. Any other pair of the program is
    # further from 5 or from 0 than that.
    centre = jnp.array([0.5, 0.5])
    problem = scaled_problem(
        2,
        lambda point: 3.0 * jnp.sum(point) + 0.5 * jnp.sum((point - centre) ** 2),
        [lambda point: jnp.sum(point - centre), lambda point: 3.0 * jnp.sum(point - centre)],
        [True, True],
    )
    expansion = _expand(problem, np.array([0.5, 0.5]), 1.0)
    given = np.array([5.0, 0.0])
    balance = _balance_program(expansion, _working_set(expansion), given, False)

    nearest = active_set._nearest_multipliers(balance, given)

    assert_allclose(nearest, [4.5 + 0.25e-7, -0.5 + 0.25e-7], rtol=1e-12)


@pytest.mark.parametrize("move", [0.0, 1.0e-7])
def test_a_condition_that_is_met_with_nothing_to_spare_is_met(move: float) -> None:
    # The cost (u - 1/2)**2 over u >= 1/2, at u = 1/2. The multiplier 0 is not negative, with
    # nothing to spare. With a move of 1e-7, which is the tolerance to the last digit, the
    # pull is 2e-7 - m, and the multiplier 2e-7 balances it.
    problem = scaled_problem(
        1, lambda point: (point[0] - 0.5) ** 2, [lambda point: point[0] - 0.5], [False]
    )
    expansion = _expand(problem, np.array([0.5]), 1.0)
    balance = _balance_program(expansion, _working_set(expansion), np.zeros(1), False)

    assert active_set._is_met(balance, np.array([2.0 * move]), np.array([move]))


def test_the_move_that_a_point_lacks_has_the_least_reach_of_those_that_balance_it() -> None:
    # The cost 5 (u0 - 1/2)**2 + 5 (u2 - 1/2)**2 + 4 u0 + 7 u1 + 6 u2 over
    # 2 u0 + 3 u1 + 2 u2 >= 5, at (1/2, 1, 1/2), with u1 on its upper limit. The limit holds
    # u1 from the multiplier m = 7/3 on, and the balance along the two others asks the moves
    # (2 m - 4) / 10 of u0 and (2 m - 6) / 10 of u2: 1/15 and -2/15 with m = 7/3, and with
    # m = 5/2 a tenth either way, which is the least that the longer of the two can be.
    problem = scaled_problem(
        3,
        lambda point: (
            5.0 * (point[0] - 0.5) ** 2
            + 5.0 * (point[2] - 0.5) ** 2
            + 4.0 * point[0]
            + 7.0 * point[1]
            + 6.0 * point[2]
        ),
        [lambda point: 2.0 * point[0] + 3.0 * point[1] + 2.0 * point[2] - 5.0],
        [False],
    )
    expansion = _expand(problem, np.array([0.5, 1.0, 0.5]), 1.0)

    move = active_set._missing_move(expansion, _working_set(expansion), np.array([2.0]))

    assert move is not None
    assert_allclose(move, [0.1, 0.0, -0.1], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(("place", "expected"), [(0.9, 1.0 / 15.0), (0.98, 0.0)])
def test_the_move_that_a_point_lacks_stays_within_the_limits(place: float, expected: float) -> None:
    # The corner of `held_corner` with p = 7, with u0 at another place: it lacks a move of
    # 1/15 upward along u0. From 0.9 the upper limit is a tenth away, which is further than
    # the move is long, and the move is the 1/15. From 0.98 the limit is nearer than that,
    # and no move within the limits balances the point.
    problem = scaled_problem(
        2,
        lambda point: 5.0 * (point[0] - place) ** 2 + 4.0 * point[0] + 7.0 * point[1],
        [lambda point: 2.0 * (point[0] - place) + 3.0 * (point[1] - 1.0)],
        [False],
    )
    expansion = _expand(problem, np.array([place, 1.0]), 1.0)

    move = active_set._missing_move(expansion, _working_set(expansion), np.array([2.0]))

    assert move is not None
    assert_allclose(move, [expected, 0.0], rtol=1e-12, atol=0.0)


def test_a_point_that_lacks_a_move_that_does_not_exist_has_none_tried() -> None:
    # The cost 4 u0 + 7 u1 over 2 u0 + 3 u1 >= 4 at (1/2, 1): the limit holds u1 only from the
    # multiplier 7/3 on, the balance along u0 asks for 2, and nothing curves, so that no move
    # changes either. The point is not balanced, there is no move to try, and none is tried.
    problem = scaled_problem(
        2,
        lambda point: 4.0 * point[0] + 7.0 * point[1],
        [lambda point: 2.0 * point[0] + 3.0 * point[1] - 4.0],
        [False],
    )
    expansion = _expand(problem, np.array([0.5, 1.0]), 1.0)
    working = _working_set(expansion)
    verified = _Assessment(None, np.array([2.0]), MESSAGE_VERIFIED, working=working)

    def try_move(*_: Any) -> _Taken | None:
        raise AssertionError("no move is to be tried")

    assessment = active_set._asked_for_balance(expansion, working, try_move, verified)

    assert assessment == replace(verified, is_balanced=False)


def test_the_move_that_a_point_lacks_is_tried_as_far_as_the_other_constraints_allow() -> None:
    # The corner of `held_corner` with p = 7 and one more margin, 0.52 - u0, which does not
    # hold at u0 = 1/2. The point lacks a move of 1/15 along u0, and the margin is at zero
    # once u0 has risen by 0.02. That is 0.04 of the move of 1/2 to the limit of u0, which is
    # tried first, and 0.3 of the move of 1/15 itself: each trial is told so.
    problem = scaled_problem(
        2,
        lambda point: 5.0 * (point[0] - 0.5) ** 2 + 4.0 * point[0] + 7.0 * point[1],
        [lambda point: 2.0 * point[0] + 3.0 * point[1] - 4.0, lambda point: 0.52 - point[0]],
        [False, False],
    )
    expansion = _expand(problem, np.array([0.5, 1.0]), 1.0)
    working = _working_set(expansion)
    verified = _Assessment(None, np.array([2.0, 0.0]), MESSAGE_VERIFIED, working=working)
    tried: list[tuple[Any, ...]] = []

    def try_move(*given: Any) -> _Taken | None:
        tried.append(given)
        return None

    active_set._asked_for_balance(expansion, working, try_move, verified)

    assert working.is_active.tolist() == [True, False]
    [(to_the_limit, allowed_first, *_), (move, allowed, *_)] = tried
    assert_allclose(to_the_limit, [0.5, 0.0], rtol=1e-12, atol=0.0)
    assert_allclose(allowed_first, 0.04, rtol=1e-12)
    assert_allclose(move, [1.0 / 15.0, 0.0], rtol=1e-12, atol=0.0)
    assert_allclose(allowed, 0.3, rtol=1e-12)


def test_the_move_that_a_point_lacks_is_the_shortest_under_an_equality() -> None:
    # The cost 5 (u0 - 1/2)**2 + 5 (u1 - 1/2)**2 + 4 u0 + 6 u1 over 2 u0 + 2 u1 = 2, at
    # (1/2, 1/2). With the multiplier m the balance asks the moves (2 m - 4) / 10 of u0 and
    # (2 m - 6) / 10 of u1, and any m gives a pair that balances the point: 0 and -1/5 with
    # m = 2, 1/5 and 0 with m = 3. The longer of the two is least with m = 5/2, a tenth
    # either way.
    problem = scaled_problem(
        2,
        lambda point: (
            5.0 * (point[0] - 0.5) ** 2
            + 5.0 * (point[1] - 0.5) ** 2
            + 4.0 * point[0]
            + 6.0 * point[1]
        ),
        [lambda point: 2.0 * point[0] + 2.0 * point[1] - 2.0],
        [True],
    )
    expansion = _expand(problem, np.array([0.5, 0.5]), 1.0)

    move = active_set._missing_move(expansion, _working_set(expansion), np.array([2.0]))

    assert move is not None
    assert_allclose(move, [0.1, -0.1], rtol=1e-12, atol=0.0)


def curved_beside_a_limit() -> Any:
    """Expand the cost u0 + u1 + (u0 - 1/2)**2 / 2 at (1/2, 0), over two margins.

    The margins are A = u0 - 1/2 and B = u1 + 1e4 (u0 - 1/2)**2 / 2, and u1 is on its lower
    limit. At the point the balance along u0 gives the multiplier 1 to A, and the limit holds
    u1 with any multiplier of B from 0 to 1. At (1/2 + d, 0) the gradient of B along u0 is
    1e4 d, and the balance there is 1 + d - a - 1e4 d b = 0: over the points within 1e-7 the
    multiplier of A goes from 1 - 1e-7 (1e4 - 1) to 1 + 1e-7 (1e4 - 1), with b at 1.
    """
    problem = scaled_problem(
        2,
        lambda point: point[0] + point[1] + (point[0] - 0.5) ** 2 / 2.0,
        [
            lambda point: point[0] - 0.5,
            lambda point: point[1] + 1.0e4 * (point[0] - 0.5) ** 2 / 2.0,
        ],
        [False, False],
    )
    return _expand(problem, np.array([0.5, 0.0]), 1.0)


@pytest.mark.parametrize("second", [0.0, 0.5, 1.0])
def test_the_ends_are_not_asked_of_a_program_whose_constraints_curve(second: float) -> None:
    # The point of `curved_beside_a_limit`, with the multipliers 1 and b, which balance the
    # gradient to the letter for any b from 0 to 1. The program takes the curvature of B with
    # the b given: it has 1 + d (1 - 1e4 b) for the multiplier of A, which goes 1e-7 either
    # side of 1 with b = 0 and 0.001 either side with b = 1, where the ends over the points
    # within 1e-7 are the second. The ends that such a program gives depend on the
    # multipliers given, and it is not asked for them: nothing is known of the ranges from
    # it. Whether the point is balanced is asked all the same, and it is.
    expansion = curved_beside_a_limit()
    working = _working_set(expansion)
    multipliers = np.array([1.0, second])
    balance = _balance_program(expansion, working, multipliers, False)

    by_the_program = _balanced_ranges(balance, 2)
    reported = active_set._program_ranges(expansion, working, multipliers)

    reach = 1.0e-7 * abs(1.0 - 1.0e4 * second)
    assert by_the_program is not None
    assert_allclose(by_the_program[0], [1.0 - reach, 1.0 + reach], rtol=1e-9)
    assert (working.is_free.tolist(), working.is_active.tolist()) == ([True, False], [True, True])
    assert active_set._is_asked(expansion, working)
    assert not active_set._are_ends_asked(expansion, working)
    assert np.all(np.isnan(reported.ends))
    assert reported.multipliers.tolist() == [1.0, second]
    assert active_set._missing_move(expansion, working, multipliers) is None
    # The search gives the ends from multipliers that balance, as it did: 1, and 0 to 1.
    assert_allclose(
        _multiplier_ranges(expansion, multipliers).ends,
        [[1.0, 1.0], [0.0, 1.0]],
        rtol=1e-9,
        atol=1e-12,
    )


@pytest.mark.parametrize("has_third", [True, False])
def test_gradients_that_depend_to_the_letter_have_no_ranges_beside_a_curved_constraint(
    has_third: bool,
) -> None:
    # Case 2 of issue 66 with 1e-9 (u3 - 1/2)**2 added to its first equality, which changes
    # no gradient at the point and is too little for the refinement to count the gradients
    # as depending on one another. To the letter the third is still the first less the
    # second, and each multiplier is one among others: up to 3, from -1 and from 0 at the
    # point, as in that case. A range of the multiplier given alone would say that it is the
    # only one. The program is not asked for the ends beside a constraint that curves along a
    # free variable, so that nothing is known of them: every end is nan, and the multipliers
    # are those given. Without the third margin the multipliers 3 and -1 balance the cost,
    # the two gradients are independent to the letter as well, and each range is the
    # multiplier given.
    first = jnp.array([1.0, 1.0, 2.0, 1.0])
    second = jnp.array([1.0 + 2.0**-19, 1.0, 2.0 + 2.0**-19, 1.0])
    centre = jnp.full(4, 0.5)
    multipliers = np.array([-1.0, 3.0, 4.0]) if has_third else np.array([3.0, -1.0])
    margins = [
        lambda point: first @ (point - centre) + 1.0e-9 * (point[3] - 0.5) ** 2,
        lambda point: second @ (point - centre),
        lambda point: (first - second) @ (point - centre),
    ]
    count = 3 if has_third else 2
    problem = scaled_problem(
        4,
        lambda point: (3.0 * first - second) @ point,
        margins[:count],
        [True, True, False][:count],
    )
    expansion = _expand(problem, np.full(4, 0.5), 1.0)
    working = _working_set(expansion)

    reported = _multiplier_ranges(expansion, multipliers)

    assert active_set._is_asked(expansion, working)
    assert not active_set._are_ends_asked(expansion, working)
    assert reported.multipliers.tolist() == multipliers.tolist()
    if has_third:
        assert np.all(np.isnan(reported.ends))
    else:
        assert reported.ends.tolist() == [[3.0, 3.0], [-1.0, -1.0]]


def test_a_constraint_that_curves_between_a_free_variable_and_a_held_one_is_curved() -> None:
    # The cost u0 + u1 at (1/2, 0) over u0 >= 1/2 and u1 + 1e4 (u0 - 1/2) u1 >= 0, with u1 on
    # its lower limit. The second margin has no second derivative along u0 alone, and one
    # between u0 and u1: with the multiplier b, a move d of u0 changes the pull on u1 by
    # -1e4 b d. That is of first order in the move as well, and the ends are not asked of the
    # program. With a plain second margin, u1 >= 0, they are, also beside a third margin,
    # 1 - u1 - (u0 - 1/2)**2, which is curved along u0 and does not hold at the point: it has
    # no multiplier to change a pull by.
    def expanded(bend: float) -> Any:
        problem = scaled_problem(
            2,
            lambda point: point[0] + point[1],
            [
                lambda point: point[0] - 0.5,
                lambda point: point[1] + bend * (point[0] - 0.5) * point[1],
                lambda point: 1.0 - point[1] - (point[0] - 0.5) ** 2,
            ],
            [False, False, False],
        )
        return _expand(problem, np.array([0.5, 0.0]), 1.0)

    curved, plain = expanded(1.0e4), expanded(0.0)

    assert curved.margins_hessian[1].tolist() == [[0.0, 1.0e4], [1.0e4, 0.0]]
    assert plain.margins_hessian[2].tolist() == [[-2.0, 0.0], [0.0, 0.0]]
    assert _working_set(plain).is_active.tolist() == [True, True, False]
    assert active_set._is_asked(curved, _working_set(curved))
    assert not active_set._are_ends_asked(curved, _working_set(curved))
    assert active_set._are_ends_asked(plain, _working_set(plain))


@pytest.mark.parametrize(("is_equality", "condition_count"), [(True, 63), (False, 65)])
def test_an_equality_adds_no_condition_to_the_program(
    is_equality: bool, condition_count: int
) -> None:
    # The margin u0 + u1 - 1 given twice, with 14 free variables and 7 on their lower limits:
    # 16 unknowns, and 4 * 14 + 7 = 63 conditions for the pulls and the moves. An equality has
    # no sign to keep, and the program of two is asked. Two inequalities have one each: 65
    # conditions, which is one too many.
    rows = np.zeros((2, 21))
    rows[:, :2] = 1.0
    multipliers = np.array([1.0, 2.0])
    expansion = linear_corner(rows, multipliers, [is_equality] * 2, [0.5] * 14 + [0.0] * 7)
    working = _working_set(expansion)

    balance = _balance_program(expansion, working, multipliers, False)

    assert (len(balance.rates[0]), len(balance.rates)) == (16, condition_count)
    assert active_set._is_asked(expansion, working) == (condition_count <= 64)


def test_a_point_beside_a_curved_constraint_is_asked_whether_it_is_balanced() -> None:
    # The corner of `curved_corner`, with the multiplier 2: the Lagrangian curves by
    # 10 - 2 * 2 = 6 along u0, the balance there is 4 + 6 d - 2 m = 0, and the upper limit
    # holds u1 from m = 7/3 on. The point is not balanced, and the least move that balances it
    # is (2 * 7/3 - 4) / 6 = 1/9, but for the 64 roundings of the value that a pull may be off
    # by. The ends are not asked of that program, since its margin is curved along u0, and
    # the question of balance is.
    expansion = curved_corner()
    working = _working_set(expansion)

    move = active_set._missing_move(expansion, working, np.array([2.0]))

    assert not active_set._are_ends_asked(expansion, working)
    assert move is not None
    assert_allclose(move, [1.0 / 9.0, 0.0], rtol=1e-11, atol=0.0)


def test_a_verified_point_beside_a_curved_constraint_has_the_move_that_it_lacks_tried() -> None:
    # The corner of `curved_corner`, taken as verified with the multiplier 2: it lacks a move
    # of 1/9 along u0, as the test above has it, and the ends are not asked of its program.
    # The move is tried all the same, after the move of 1/2 to the upper limit of u0 along
    # its direction, each with nothing outside the working set to stop it. Where the trials
    # take nothing, the point stays verified and is marked as not balanced.
    expansion = curved_corner()
    working = _working_set(expansion)
    verified = _Assessment(None, np.array([2.0]), MESSAGE_VERIFIED, working=working)
    tried: list[tuple[Any, ...]] = []

    def try_move(*given: Any) -> _Taken | None:
        tried.append(given)
        return None

    assessment = active_set._asked_for_balance(expansion, working, try_move, verified)

    [(to_the_limit, allowed_first, *_), (move, allowed, *_)] = tried
    assert_allclose(to_the_limit, [0.5, 0.0], rtol=1e-12, atol=0.0)
    assert_allclose(move, [1.0 / 9.0, 0.0], rtol=1e-11, atol=0.0)
    assert (allowed_first, allowed) == (1.0, 1.0)
    assert assessment == replace(verified, is_balanced=False)


@pytest.mark.parametrize("second", [0.0, 0.5, 1.0])
def test_a_constraint_that_curves_along_a_held_variable_alone_has_the_ends_of_the_program(
    second: float,
) -> None:
    # The point of `curved_beside_a_limit` with the margin B = u1 + 1e4 u1**2 / 2 in the place
    # of its second one: it curves along u1 alone, which is on its limit and does not move,
    # so that no move changes a pull by it. The balance along u0 is 1 + d - a = 0, and the
    # limit holds u1 with any b from 0 to 1: the ends are 1 - 1e-7 to 1 + 1e-7 and 0 to 1,
    # whichever b is given.
    problem = scaled_problem(
        2,
        lambda point: point[0] + point[1] + (point[0] - 0.5) ** 2 / 2.0,
        [lambda point: point[0] - 0.5, lambda point: point[1] + 1.0e4 * point[1] ** 2 / 2.0],
        [False, False],
    )
    expansion = _expand(problem, np.array([0.5, 0.0]), 1.0)
    working = _working_set(expansion)

    reported = active_set._program_ranges(expansion, working, np.array([1.0, second]))

    assert expansion.margins_hessian[1].tolist() == [[0.0, 0.0], [0.0, 1.0e4]]
    assert active_set._are_ends_asked(expansion, working)
    assert_allclose(
        reported.ends, [[1.0 - 1.0e-7, 1.0 + 1.0e-7], [0.0, 1.0]], rtol=1e-12, atol=1e-12
    )


def test_a_constraint_outside_the_working_set_adds_nothing_to_the_size_of_the_program() -> None:
    # The margin u0 + u1 - 1 given twice, with 14 free variables and 6 on their lower limits:
    # 16 unknowns and 4 * 14 + 6 + 2 = 64 conditions, the largest program that is asked. A
    # third inequality, u0 >= 1/4, has a margin of 1/4 at the point and is no part of the
    # working set: it has no multiplier and no sign to keep, and the program is asked all the
    # same.
    centre = jnp.array([0.5] * 14 + [0.0] * 6)
    pull = jnp.array([0.0] * 14 + [1.0] * 6)
    problem = scaled_problem(
        20,
        lambda point: (
            3.0 * (point[0] + point[1]) + pull @ point + 0.5 * jnp.sum((point - centre) ** 2)
        ),
        [
            lambda point: point[0] + point[1] - 1.0,
            lambda point: point[0] + point[1] - 1.0,
            lambda point: point[0] - 0.25,
        ],
        [False, False, False],
    )
    expansion = _expand(problem, np.asarray(centre), 1.0)
    working = _working_set(expansion)

    balance = _balance_program(expansion, working, np.array([1.0, 2.0, 0.0]), False)

    assert working.is_active.tolist() == [True, True, False]
    assert (len(balance.rates[0]), len(balance.rates)) == (16, 64)
    assert active_set._is_asked(expansion, working)


def test_the_direction_of_a_missing_move_is_tried_up_to_the_first_limit_along_it() -> None:
    # The cost 5 (u0 - 1/2)**2 + 5 (u2 - 1/2)**2 + 4 u0 + 7 u1 + 6 u2 over
    # 2 u0 + 3 u1 + 2 u2 >= 4.7, with u1 on its upper limit, at (1/4, 1, 0.6): the gradient
    # along u0 and u2 is 3/2 and 7 there, and the multiplier m balances them with the moves
    # (2 m - 3/2) / 10 and (2 m - 7) / 10. The limit holds u1 from m = 7/3 on, and from there
    # the first move is the longer one and grows with m: the move that the point lacks has
    # m = 7/3, and is (19/60, 0, -7/30). Along its direction u0 meets its upper limit after
    # 3/4, when u2 has fallen by 3/4 * 14/19 = 21/38 and is still above its lower limit: the
    # direction is first tried as far as that, and not with each variable at its own limit,
    # which would be (3/4, 0, -0.6).
    place = jnp.array([0.25, 1.0, 0.6])
    problem = scaled_problem(
        3,
        lambda point: (
            5.0 * (point[0] - 0.5) ** 2
            + 5.0 * (point[2] - 0.5) ** 2
            + 4.0 * point[0]
            + 7.0 * point[1]
            + 6.0 * point[2]
        ),
        [lambda point: jnp.array([2.0, 3.0, 2.0]) @ (point - place)],
        [False],
    )
    expansion = _expand(problem, np.asarray(place), 1.0)
    working = _working_set(expansion)
    verified = _Assessment(None, np.array([2.0]), MESSAGE_VERIFIED, working=working)
    tried: list[Any] = []

    def try_move(move: Any, *_: Any) -> _Taken | None:
        tried.append(move)
        return None

    active_set._asked_for_balance(expansion, working, try_move, verified)

    assert expansion.margins.tolist() == [0.0]
    assert_allclose(
        tried,
        [[0.75, 0.0, -21.0 / 38.0], [19.0 / 60.0, 0.0, -7.0 / 30.0]],
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("second", [np.eye(2)[::-1], np.eye(2)], ids=["not a number", "infinite"])
def test_a_set_of_conditions_with_a_rate_that_is_not_finite_in_its_units_is_refused(
    second: Any,
) -> None:
    # Two sets of two conditions in two unknowns. The first has the rates of the identity in
    # units of 1: alone, its singular values are both 1, and the matrix that gives its shares
    # is the identity. The second has a unit of 1e-200 for its first unknown and for its first
    # condition, whose product underflows to zero. With a rate of 1 from each unknown to the
    # other condition and none to its own, its rate of zero between the two is 0/0 in those
    # units, which is not a number. With the rates of the identity, its rate of 1 between the
    # two is 1/0, which is infinite. The decomposition can take neither, and the two sets
    # together are refused for either.
    rates = np.stack([np.eye(2), second])
    unknown_scales = np.array([[1.0, 1.0], [1.0e-200, 1.0]])
    condition_scales = np.array([[1.0, 1.0], [1.0e-200, 1.0]])

    alone = active_set._scaling(rates[:1], unknown_scales[:1], condition_scales[:1])
    with (
        np.errstate(divide="ignore", invalid="ignore"),
        pytest.raises(active_set._RateNotFiniteError),
    ):
        active_set._scaling(rates, unknown_scales, condition_scales)

    assert alone.ratio.tolist() == [1.0]
    assert_allclose(alone.inverse[0], np.eye(2), rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize(
    ("is_equality", "lowest"),
    [
        ([False] * 6, [0.0] * 6),
        ([True] * 10, [-math.inf] * 10),
        ([False] + [True] * 8, [0.0] + [-math.inf] * 8),
    ],
    ids=["the six inequalities of issue 149", "ten equalities", "an inequality before equalities"],
)
def test_a_chain_of_gradients_with_entries_of_1e30_and_1e_minus_30_has_its_ends(
    is_equality: list[bool], lowest: list[float]
) -> None:
    # One variable more than there are margins, all but the last on their lower limits and
    # the last free at 1/2, a cost of 1e30 u0, and margins that vanish at the point: margin j
    # is 1e-30 u_j - 1e30 u_(j+1), and the last is 1e-30 times the last variable on a limit.
    # No margin has a part along the free variable. The limit holds u0 where
    # 1e30 - 1e-30 m0 is not negative, and u_j where 1e30 m_(j-1) - 1e-30 m_j is not: m0
    # goes up to 1e60, and each multiplier after it up to 1e60 times the one before, which
    # is beyond the floats from the sixth on. Nothing else bounds a multiplier but its sign:
    # that of an inequality is not negative, and that of an equality has no lower end, since
    # the conditions hold with every multiplier as far below zero as the one before it asks.
    # The program of balance knows the pull along u0 within 64 roundings of its one term,
    # 1e30, and the multipliers given, which are zero, leave no other pull a term.
    #
    # On its way the search for the ends meets a set of conditions in units so far apart that
    # the product of two of them underflows to zero, and a rate of zero is then not a number
    # in those units. It stops there, and the ends are those of the program of balance, which
    # are exact and give the largest float for an end beyond the floats. The first case is
    # that of issue 149, in which the decomposition of such a set raised an error. In the two
    # others a search that went on without the set gave a lower end of zero for multipliers
    # of equalities: the first four of the ten, and the second of the nine.
    big, count = 1.0e30, len(is_equality)
    rows = np.zeros((count, count + 1))
    rows[np.arange(count), np.arange(count)] = 1.0 / big
    rows[np.arange(count - 1), np.arange(1, count)] = -big

    def margin(row: jax.Array) -> ScalarFunction:
        return lambda point: row @ point

    problem = scaled_problem(
        count + 1,
        lambda point: big * point[0],
        [margin(row) for row in jnp.asarray(rows)],
        is_equality,
    )
    expansion = _expand(problem, np.array([0.0] * count + [0.5]), 1.0)

    ranges = _multiplier_ranges(expansion, np.zeros(count)).ends

    assert _working_set(expansion).is_free.tolist() == [False] * count + [True]
    assert ranges[:, 0].tolist() == lowest
    assert_allclose(ranges[:5, 1], [1.0e60, 1.0e120, 1.0e180, 1.0e240, 1.0e300], rtol=1e-12)
    assert ranges[5:, 1].tolist() == [np.finfo(np.float64).max] * (count - 5)


def test_a_chain_of_such_gradients_along_free_variables_has_the_ends_of_the_program() -> None:
    # The six margins of the chain of issue 149 along seven variables that are all free at
    # 1/2, with the last margin given twice, and the multipliers 1, 0, 1, 0, 1 for the first
    # five and 0 for the two copies. Along each of the variables 0 to 5 only one of the
    # gradients that have an entry there then has a multiplier that is not zero, so that the
    # gradient of the cost is their sum to the letter in floats: 1e-30 along the variables 0,
    # 2 and 4, and -1e30 along 1, 3 and 5. No gradient has a part along the last variable.
    # Which gradients depend on which is found from sets of conditions in the same units as
    # the ends are, and a rate is not finite in them: the ends are those of the program of
    # balance, with no warning on the way.
    #
    # That program allows the pull along each variable 64 roundings of its terms with the
    # multipliers given, which are 2e-30 along the variables 0, 2 and 4, 2e30 along 1, 3 and
    # 5, and nothing along the last. With d for 128 roundings, and the multipliers of
    # inequalities not negative:
    #
    # - along u0, 1e-30 (1 - m0) is within 1e-30 d: m0 goes from 1 - d to 1 + d;
    # - along u1, 1e30 (m0 - 1) - 1e-30 m1 is within 1e30 d: m1 goes from 0 to 2e60 d;
    # - along u2, 1e-30 (1 - m2) + 1e30 m1 is within 1e-30 d: m2 goes from 1 - d to
    #   1 + d + 1e60 m1, which is 2e120 d as far as floats tell;
    # - and so on: m3 from 0 to 2e180 d, m4 from 1 - d to 2e240 d, and the two copies, whose
    #   sum takes the place of one multiplier, each from 0 to 2e300 d.
    big, count = 1.0e30, 6
    rows = np.zeros((count + 1, count + 1))
    rows[np.arange(count), np.arange(count)] = 1.0 / big
    rows[np.arange(count - 1), np.arange(1, count)] = -big
    rows[count] = rows[count - 1]
    multipliers = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    expansion = linear_corner(rows, multipliers, [False] * (count + 1), [0.5] * (count + 1))
    allowed = 128.0 * np.finfo(np.float64).eps

    ranges = _multiplier_ranges(expansion, multipliers).ends

    assert _working_set(expansion).is_free.tolist() == [True] * (count + 1)
    assert expansion.gradient.tolist() == [1.0 / big, -big, 1.0 / big, -big, 1.0 / big, -big, 0.0]
    # An end beside 1 is compared by its distance from 1, which is exact in floats.
    assert_allclose(1.0 - ranges[[0, 2, 4], 0], allowed, rtol=1e-12)
    assert ranges[[1, 3, 5, 6], 0].tolist() == [0.0] * 4
    assert_allclose(ranges[0, 1] - 1.0, allowed, rtol=1e-12)
    assert_allclose(
        ranges[1:, 1], [2.0 * allowed * 1.0e60**power for power in (1, 2, 3, 4, 5, 5)], rtol=1e-12
    )
