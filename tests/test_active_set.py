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
from numpy.testing import assert_allclose

from bforge._active_set import (
    MESSAGE_INFEASIBLE,
    MESSAGE_LIMIT,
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
    # gradient (2, -1) pushes both variables against their limits.
    problem = scaled_problem(2, lambda point: -((point[0] - point[1] + 0.5) ** 2) + 3.0 * point[0])

    result = refine(problem, np.array([5.0e-8, 0.5 + 5.0e-8]), 1.0, 10)

    assert POINT_TOLERANCE > 5.0e-8
    assert result.converged
    assert_allclose(result.point, [0.0, 1.0], atol=1e-12)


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
        assert_allclose(result.point, [1.0, 1.0], atol=1e-12)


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
