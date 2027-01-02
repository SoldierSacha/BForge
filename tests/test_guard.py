"""Tests of the guard for operations whose derivative is not finite at an edge.

The guard is no physics, so the invariants CLAUDE.md lists for fields do not apply: it
has no divergence, no symmetry, no far-field limit and no coil current. What must hold
is that it gives the value of the operation where that is defined and the value asked
for elsewhere, that its derivative there is zero, and that an element at which the
operation is undefined leaves the derivatives of the other elements as they are, in
forward and in reverse mode. The expected derivatives are those of a quotient and of a
square root, in closed form.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge._guard import (
    all_positive,
    every_entry_is_finite,
    guarded,
    guarded_formula,
    none_is_nan,
)

Mode = Callable[..., Callable[..., tuple[jax.Array, ...]]]

MODES = pytest.mark.parametrize("mode", [jax.jacfwd, jax.jacrev], ids=["forward", "reverse"])
HOLDS = pytest.mark.parametrize("hold", [False, True], ids=["stand-in", "hold"])

# A denominator that is zero in the second of three entries, and a shared numerator.
DENOMINATOR = jnp.asarray([2.0, 0.0, 4.0])
NUMERATOR = jnp.asarray(3.0)


def test_unguarded_quotient_has_the_fault_that_the_guard_removes() -> None:
    # 3 / 0 is inf, and its derivative with respect to the numerator is 1 / 0. Reverse
    # mode multiplies it by the zero that the two other entries pass back, which is nan.
    by_numerator = np.asarray(jax.jacrev(jnp.divide)(NUMERATOR, DENOMINATOR))

    assert np.all(np.isnan(by_numerator[[0, 2]]))


@MODES
@HOLDS
def test_guarded_quotient_keeps_the_derivatives_of_the_other_entries(
    mode: Mode, hold: bool
) -> None:
    # d(y / x) / dy = 1 / x and d(y / x) / dx = -y / x^2, for y = 3 and x = 2 and 4.
    def quotient(numerator: jax.Array, denominator: jax.Array) -> jax.Array:
        return guarded(jnp.divide, denominator != 0.0, numerator, denominator, hold=hold)

    value = quotient(NUMERATOR, DENOMINATOR)
    by_numerator, by_denominator = mode(quotient, argnums=(0, 1))(NUMERATOR, DENOMINATOR)

    assert_allclose(value, [1.5, np.inf, 0.75], rtol=1e-15)
    assert_allclose(by_numerator, [0.5, 0.0, 0.25], rtol=1e-15)
    assert_allclose(by_denominator, np.diag([-0.75, 0.0, -0.1875]), rtol=1e-15)


@HOLDS
def test_guarded_gives_the_value_asked_for_where_the_operation_is_undefined(hold: bool) -> None:
    radicand = jnp.asarray([4.0, -1.0, 9.0])

    root = guarded(jnp.sqrt, radicand > 0.0, radicand, otherwise=-7.0, hold=hold)

    assert_allclose(root, [2.0, -7.0, 3.0], rtol=1e-15)


@MODES
@HOLDS
def test_derivative_of_a_guarded_root_is_zero_where_its_slope_is_infinite(
    mode: Mode, hold: bool
) -> None:
    # d(sqrt(x)) / dx = 1 / (2 sqrt(x)): 1/4 at 4, 1/6 at 9 and infinite at 0, where the
    # guard gives the root, zero, with a derivative of zero.
    def root(radicand: jax.Array) -> jax.Array:
        return guarded(jnp.sqrt, radicand > 0.0, radicand, hold=hold)

    radicand = jnp.asarray([4.0, 0.0, 9.0])

    assert_allclose(root(radicand), [2.0, 0.0, 3.0], rtol=1e-15)
    assert_allclose(mode(root)(radicand), np.diag([0.25, 0.0, 1.0 / 6.0]), rtol=1e-15)


@MODES
def test_held_operation_is_not_evaluated_at_a_stand_in(mode: Mode) -> None:
    # 1 / (x - 1) has no value at the stand-in of 1 that the default puts in. With the
    # arguments held it is evaluated at the argument itself, where it is 1 / 2 with the
    # derivative -1 / 4 at x = 3, and no derivative passes from the entry at x = 1.
    def reciprocal(shifted: jax.Array, scale: jax.Array) -> jax.Array:
        return guarded(
            lambda x, factor: factor / (x - 1.0), shifted != 1.0, shifted, scale, hold=True
        )

    by_argument, by_scale = mode(reciprocal, argnums=(0, 1))(
        jnp.asarray([3.0, 1.0]), jnp.asarray(1.0)
    )

    assert_allclose(by_argument, np.diag([-0.25, 0.0]), rtol=1e-15)
    assert_allclose(by_scale, [0.5, 0.0], rtol=1e-15)


@MODES
def test_formula_is_held_wherever_it_has_no_value(mode: Mode) -> None:
    # p / e for a shared p = 3 and e = 0.5, 0, nan and inf: the values are 6, inf, nan and
    # 0. The derivative with respect to p is 1 / e = 2 at the first entry and 1 / inf = 0
    # at the last, and zero where the formula has no value.
    def quotient(power: jax.Array, efficiency: jax.Array) -> jax.Array:
        return guarded_formula(jnp.divide, power, efficiency)

    efficiency = jnp.asarray([0.5, 0.0, jnp.nan, jnp.inf])
    value = quotient(NUMERATOR, efficiency)
    by_power, by_efficiency = mode(quotient, argnums=(0, 1))(NUMERATOR, efficiency)

    assert_allclose(value, [6.0, np.inf, np.nan, 0.0], rtol=1e-15)
    assert_allclose(by_power, [2.0, 0.0, 0.0, 0.0], rtol=1e-15)
    assert_allclose(by_efficiency, np.diag([-12.0, 0.0, 0.0, 0.0]), rtol=1e-15)


@MODES
def test_formula_given_an_argument_that_is_not_a_number_leaves_the_other_entries(
    mode: Mode,
) -> None:
    # A product of a shared factor 3 with 2, nan, inf and 5: the derivative with respect
    # to the factor is the other one, 2 and 5, where the product has a value.
    def product(shared: jax.Array, own: jax.Array) -> jax.Array:
        return guarded_formula(jnp.multiply, shared, own)

    by_shared, _ = mode(product, argnums=(0, 1))(
        NUMERATOR, jnp.asarray([2.0, jnp.nan, jnp.inf, 5.0])
    )

    assert_allclose(by_shared, [2.0, 0.0, 0.0, 5.0], rtol=1e-15)


@MODES
def test_formula_is_held_where_it_is_said_not_to_be_smooth(mode: Mode) -> None:
    # The root of zero is zero, a value, with an infinite slope: the formula has to say so.
    def root(radicand: jax.Array) -> jax.Array:
        return guarded_formula(jnp.sqrt, radicand, is_smooth=radicand > 0.0)

    radicand = jnp.asarray([4.0, 0.0, 9.0])

    assert_allclose(root(radicand), [2.0, 0.0, 3.0], rtol=1e-15)
    assert_allclose(mode(root)(radicand), np.diag([0.25, 0.0, 1.0 / 6.0]), rtol=1e-15)


def test_none_is_nan_counts_infinity_as_a_number_and_broadcasts() -> None:
    found = none_is_nan(jnp.asarray([1.0, jnp.nan, jnp.inf]), 2.0, jnp.asarray([[0.0], [jnp.nan]]))

    assert_allclose(found, [[True, False, True], [False, False, False]], rtol=0.0)


def test_all_positive_is_false_at_zero_below_it_and_for_no_number() -> None:
    found = all_positive(jnp.asarray([1.0, 0.0, -1.0, jnp.nan, jnp.inf]), 2.0)

    assert_allclose(found, [True, False, False, False, True], rtol=0.0)
    assert_allclose(
        all_positive(jnp.asarray([1.0, 3.0]), jnp.asarray([[2.0], [0.0]])),
        [[True, True], [False, False]],
        rtol=0.0,
    )


def test_every_entry_is_finite_is_one_answer_for_arrays_of_any_shapes() -> None:
    grid, row = jnp.asarray([[1.0, -2.0], [0.0, 3.0]]), jnp.asarray([1.0e300, -1.0e-300, 0.0])

    assert every_entry_is_finite(grid, row, 2).shape == ()
    assert bool(every_entry_is_finite(grid, row, 2))
    for not_finite in (jnp.nan, jnp.inf, -jnp.inf):
        assert not bool(every_entry_is_finite(grid.at[1, 0].set(not_finite), row, 2))
        assert not bool(every_entry_is_finite(grid, row.at[2].set(not_finite), 2))
        assert not bool(every_entry_is_finite(grid, row, not_finite))
    # Nothing is not finite where there is nothing: no quantity, and one without entries.
    assert bool(every_entry_is_finite())
    assert bool(every_entry_is_finite(jnp.zeros((0, 3)), 1.0))


def test_derivative_of_a_value_that_is_put_in_is_its_own() -> None:
    # The value wanted outside the domain can be a quantity that is differentiated: it
    # then keeps its derivative, 3 here, where the operation would have had 1.
    slope = jax.grad(
        lambda quantity: guarded(lambda same: same, False, quantity, otherwise=3.0 * quantity)
    )(jnp.asarray(1.0))

    assert_allclose(slope, 3.0, rtol=1e-15)


def test_guard_is_compiled_and_returns_float64() -> None:
    guarded_root = jax.jit(lambda radicand: guarded(jnp.sqrt, radicand > 0.0, radicand))

    root = guarded_root(np.asarray([4.0, 0.0], dtype=np.float32))

    assert root.dtype == jnp.float64
    assert_allclose(root, [2.0, 0.0], rtol=1e-15)
