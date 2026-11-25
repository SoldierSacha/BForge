"""Tests of the second-order verification and refinement of an optimum.

`optimize` exercises `refine` on whole problems. These tests give it scaled problems
written by hand, at starting points that the optimizer run before it reaches only by
chance: a hair away from a limit, from a constraint or from a saddle, and outside the
constraints. Each expected value is derived in the test.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge._active_set import (
    ACTIVE_TOLERANCE,
    FEASIBILITY_TOLERANCE,
    MESSAGE_INFEASIBLE,
    MESSAGE_LIMIT,
    MESSAGE_NO_DECREASE,
    MESSAGE_VERIFIED,
    POINT_TOLERANCE,
    ScaledProblem,
    _assess,
    _closest_step,
    _closing_step,
    _expand,
    _kept_ranges,
    _Leeway,
    _restore,
    _settling_step,
    _solve,
    _try_move,
    _ways_down,
    refine,
)

ScalarFunction = Callable[[jax.Array], jax.Array]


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
    # than the 1e-9 within which a variable counts as on a limit: the point counts as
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
    # u1 = 1, the only way down takes u0 off its limit and is stopped at once by the
    # limit of u1: a step that must be taken although it is shorter than the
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
    # the only direction of negative curvature that keeps the first constraint
    # lowers u0.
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
    # the first two, is the minimum. There the gradient of the cost, (1, -1), is that
    # of the first margin, (2 x, -1), plus 1 - 2 x times that of the second, (1, 0):
    # the multipliers are 1, 1 - 2e-5 and, for the third, zero.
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
    # start: the second is the one that binds, and following the first leaves the
    # feasible set at third order. On the square the cost is smallest at the origin,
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
    # (1 / phi**2 - 2 / phi) db**2 = -db**2. That way raises u0, which reaches its
    # upper limit after a rise of a. From a = 5e-8 that is within the tolerance on a
    # step: the move, (a, phi a, 0), is worth taking, but the point counts as on the
    # limit already, so it does not show that the point can be left. From a = 2e-7
    # it is a way down like any other.
    curvature = jnp.array([[2.0, -2.0, -2.0], [-2.0, 0.0, 4.0], [-2.0, 4.0, 0.0]])
    slope = jnp.array([0.0, -2.0, 1.0])
    problem = scaled_problem(3, lambda point: 0.5 * point @ curvature @ point + slope @ point)
    is_free = np.array([True, True, False])
    is_active = np.zeros(0, dtype=bool)
    golden_ratio = 0.5 * (1.0 + np.sqrt(5.0))
    found = []
    for gap in (5.0e-8, 2.0e-7):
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
    (near_ways, near_landings, _), (far_ways, far_landings, _) = found
    assert near_ways == []
    assert far_landings == []
    for (move, allowed), gap in ((near_landings[0], 5.0e-8), (far_ways[0], 2.0e-7)):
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

    def part_of_each_move(*request: Any) -> tuple[np.ndarray, bool]:
        # The request is the move, the fraction of it that is allowed, the model, the
        # variables free to move, the constraints held and whether to try it whole only.
        is_free, is_whole_only = request[3], request[5]
        asked.append((is_free.tolist(), is_whole_only))
        return is_free.astype(np.float64), False

    assessment = _assess(expansion, part_of_each_move, True)

    assert asked == [([True, False], False), ([True, True], True), ([True, True], True)]
    assert assessment.moved_to is not None
    assert_allclose(assessment.moved_to, [1.0, 0.0], rtol=0.0, atol=0.0)
    assert assessment.message == MESSAGE_LIMIT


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
    # the first way down is stopped by the constraint at 0.38 of its length. That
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
    # as far as its rounding error hides the violation: 2.4e-7, more than the
    # tolerance on a step, for a fall that is within the rounding error of the cost.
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
    # margin is -u3**2 / 2: the corner is a minimum. Along u3 the model has no
    # slope and no curvature, and the second margin stays within its rounding error
    # for 1.2e-7, more than the tolerance on a step: the point may go there and
    # back, at no cost, but not for ever.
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
    # first order.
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
    # the gradient, (-4 u0 + u1 - 1, u0 - 2), is (0, -1): it holds u1 on its upper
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
    # 5e-8. Putting u0 on that limit and keeping the plane takes 5e-8 from the other
    # variables together: all of it from u1, the only one that is free to move.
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
    # is the slope 4e-8, which a step of the tolerance, 1e-7, would cancel twice
    # over: the constraint does not clearly pull the point, and there is no step.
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
