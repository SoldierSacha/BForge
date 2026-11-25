"""Tests of the second-order verification and refinement of an optimum.

`optimize` exercises `refine` on whole problems. These tests give it scaled problems
written by hand, at starting points that the optimizer run before it reaches only by
chance: a hair away from a limit or from a constraint, and outside the constraints.
Each expected value is derived in the test.
"""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from bforge._active_set import (
    MESSAGE_LIMIT,
    MESSAGE_VERIFIED,
    POINT_TOLERANCE,
    ScaledProblem,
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
