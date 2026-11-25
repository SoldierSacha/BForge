"""Tests of the second-order verification and refinement of an optimum.

`optimize` exercises `refine` on whole problems. These tests give it scaled problems
written by hand, at starting points that the optimizer run before it reaches only by
chance: a hair away from a limit, from a constraint or from a saddle, and outside the
constraints. Each expected value is derived in the test.
"""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge._active_set import (
    FEASIBILITY_TOLERANCE,
    MESSAGE_INFEASIBLE,
    MESSAGE_LIMIT,
    MESSAGE_NO_DECREASE,
    MESSAGE_VERIFIED,
    POINT_TOLERANCE,
    ScaledProblem,
    _closest_step,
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
    # With x = 2 u0 - 1 and y = 2 u1 - 1, minimize x subject to y = x**2 and y >= 0.
    # On the parabola y is never negative, so the inequality restricts nothing, and x
    # falls to its lower limit: the minimum is x = -1, y = 1, which is u = (0, 1).
    # There u0 is held by its limit and u1 is free, and the cost does not depend on
    # u1, so the multiplier of the equality is zero, like that of the inequality.
    # At x = 0 the parabola touches y = 0, where the two gradients are the same, and
    # just beside it they differ by 4 x: a start there is not a minimum either.
    problem = scaled_problem(
        2,
        lambda point: 2.0 * point[0] - 1.0,
        [
            lambda point: (2.0 * point[1] - 1.0) - (2.0 * point[0] - 1.0) ** 2,
            lambda point: 2.0 * point[1] - 1.0,
        ],
        [True, False],
    )
    start = np.array([0.5 + distance / 2.0, 0.5 + distance**2 / 2.0])

    result = refine(problem, start, 1.0, 50)

    assert result.converged
    assert_allclose(result.point, [0.0, 1.0], rtol=0.0, atol=1e-9)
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


def test_a_saddle_on_a_curved_constraint_beside_a_limit_all_but_reached() -> None:
    # Minimize u H u / 2 + g u subject to two curved inequalities, with the matrices
    # below. At s = (0, 1/2, 3/4) the first holds with equality and the gradient
    # (-3/4, 13/4, 9/4), and the gradient of the cost, (-3/2, 13/2, 9/2), is twice
    # that: the point is stationary with the multipliers (2, 0). The direction
    # d = (0, 9/13, -1) keeps u0 on its limit and the first constraint to first
    # order, and takes the second inside, at the rate 43/26. Along it the Lagrangian
    # has the curvature d H d - 2 d C d = -10/13 - 2 (4/13)**2 = -162/169: a saddle.
    # The start is within 1e-8 of it with u0 off its limit by 3e-9, where the only
    # direction of negative curvature that keeps the first constraint lowers u0.
    #
    # The way out leads to (0, 1, z), on the limits of u0 and u1, where the first
    # constraint is z**2 / 2 + 2 z - 1/32 = 0, so that z = sqrt(65) / 4 - 2. The cost
    # there is z**2 + 4 z + 5 = 81/16. For u2 the gradient of the cost, 4 + 2 z, is
    # twice that of the constraint, 2 + z: the multiplier is 2 again. What is left of
    # the gradient is 2 - 4 z for u0 and -1 for u1, which hold them on their limits,
    # and the second constraint, 11/8 - 2 z there, is not met with equality.
    curvature = jnp.array([[2.0, 0.0, -2.0], [0.0, 0.0, 2.0], [-2.0, 2.0, 2.0]])
    slope = jnp.array([0.0, 5.0, 2.0])
    first_bend = jnp.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    second_bend = jnp.array([[-1.0, -1.0, 1.0], [-1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])

    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * point @ curvature @ point + slope @ point

    def first(point: jax.Array) -> jax.Array:
        return jnp.array([-2.0, 2.0, 1.0]) @ point + 0.5 * point @ first_bend @ point - 2.53125

    def second(point: jax.Array) -> jax.Array:
        return jnp.array([0.0, -1.0, -2.0]) @ point + 0.5 * point @ second_bend @ point + 1.875

    problem = scaled_problem(3, cost, [first, second], [False, False])

    result = refine(problem, np.array([3.0e-9, 0.5 + 1.0e-8, 0.75]), 1.0, 50)

    depth = np.sqrt(65.0) / 4.0 - 2.0
    assert result.converged
    assert_allclose(result.point, [0.0, 1.0, depth], rtol=0.0, atol=1e-9)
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


def test_equalities_that_touch_at_the_only_point_that_meets_both_are_not_left() -> None:
    # With x = 2 u0 - 1 and y = 2 u1 - 1, the equalities x = y**2 and
    # x = y**2 - y**3 are both met only where y**3 = 0: at the origin, u = (1/2, 1/2),
    # which is therefore the minimum of any cost. Their gradients are the same there,
    # so the second-order conditions cannot be verified and the point is reported as
    # not converged. The cost -y falls along either curve, but following one leaves
    # the other: the point may only go as far as the rounding error of the margins
    # hides the difference, y**3, which is no further than 1e-4 for an error of 1e-12.
    problem = scaled_problem(
        2,
        lambda point: -(2.0 * point[1] - 1.0),
        [
            lambda point: (2.0 * point[0] - 1.0) - (2.0 * point[1] - 1.0) ** 2,
            lambda point: (
                (2.0 * point[0] - 1.0) - (2.0 * point[1] - 1.0) ** 2 + (2.0 * point[1] - 1.0) ** 3
            ),
        ],
        [True, True],
    )

    result = refine(problem, np.array([0.5, 0.5]), 1.0, 200)

    assert not result.converged
    assert result.message == MESSAGE_NO_DECREASE
    assert_allclose(result.point, [0.5, 0.5], rtol=0.0, atol=1e-4)
    assert_allclose(
        np.asarray(problem.margins(jnp.asarray(result.point))), [0.0, 0.0], rtol=0.0, atol=1e-12
    )
