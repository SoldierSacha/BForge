"""Tests of the smooth minimum and the smooth maximum that the models of a coil set share.

The smooth maximum is the Kreisselmeier-Steinhauser function of G. A. Wrenn, "An indirect
method for numerical optimization using the Kreisselmeier-Steinhauser function", NASA
Contractor Report 4220 (1989), Eqs. (3) and (4), with the multiplier
``1 / smoothing_scale``, and the smooth minimum is that function of the negated values,
negated, with the multiplier ``1 / smoothing_length``. The expected values come from
that report: its bound, Eq. (6), its derivative, Eq. (5), and the sum of Eq. (3)
written out for two values and for values that are equal. The derivative with respect
to the smoothing length is that of Eq. (3), taken by hand in
`slope_in_the_smoothing_length`. None comes from the code under test.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from bforge._smooth import smooth_maximum, smooth_minimum


def slope_in_the_smoothing_length(values: list[float], smoothing_length: float) -> float:
    """Derivative of the smooth minimum of finite values in its smoothing length.

    With ``Z`` the sum of ``exp(-g_k / l)``, Eq. (3) of Wrenn is ``-l ln Z``, and its
    derivative in ``l`` is ``-ln Z - sum(g_k exp(-g_k / l)) / (l Z)``.

    Parameters
    ----------
    values : list[float]
        The values ``g_k``, in any units. All are finite.
    smoothing_length : float
        The smoothing length ``l``, in the units of the values.

    Returns
    -------
    float
        The derivative, dimensionless.
    """
    exponentials = [math.exp(-value / smoothing_length) for value in values]
    weighted = sum(value * weight for value, weight in zip(values, exponentials, strict=True))
    return -math.log(sum(exponentials)) - weighted / (smoothing_length * sum(exponentials))


def formula_of_wrenn(values: ArrayLike, smoothing_length: ArrayLike) -> jax.Array:
    """Eq. (3) of Wrenn for a smooth minimum, written with no rule of its own.

    Parameters
    ----------
    values : ArrayLike
        The values, in any units and of any shape.
    smoothing_length : ArrayLike
        The smoothing length, in the units of the values, a scalar.

    Returns
    -------
    jax.Array
        The smooth minimum, in the units of the values, a scalar.
    """
    length = jnp.asarray(smoothing_length, dtype=jnp.float64)
    smooth: jax.Array = -length * logsumexp(-jnp.ravel(jnp.asarray(values)) / length)
    return smooth


def test_equal_values_lie_below_their_value_by_the_logarithm_of_their_number() -> None:
    # Eq. (3) for K equal values g: -l ln(K exp(-g / l)) = g - l ln K, which is the
    # lower end of the bound of Eq. (6).
    for value_count in (1, 2, 37):
        result = smooth_minimum(jnp.full(value_count, 0.7), 0.05)
        assert_allclose(result, 0.7 - 0.05 * math.log(value_count), rtol=1e-14)


def test_two_values_give_the_sum_of_wrenn() -> None:
    # Eq. (3) written out: -l ln(exp(-1.0 / l) + exp(-1.3 / l)) with l = 0.2.
    expected = -0.2 * math.log(math.exp(-5.0) + math.exp(-6.5))
    assert_allclose(smooth_minimum(jnp.asarray([1.0, 1.3]), 0.2), expected, rtol=1e-14)
    # A negative value is a value like any other.
    expected = -0.2 * math.log(math.exp(5.0) + math.exp(-6.5))
    assert_allclose(smooth_minimum(jnp.asarray([-1.0, 1.3]), 0.2), expected, rtol=1e-14)


@pytest.mark.parametrize("smoothing_length", [1.0e-3, 0.1, 1.0, 30.0])
def test_result_lies_within_the_bound_of_wrenn(smoothing_length: float) -> None:
    # Eq. (6), for the negated values: min - l ln K <= result <= min.
    values = np.random.default_rng(3).uniform(-2.0, 5.0, size=(5, 10))
    result = float(smooth_minimum(jnp.asarray(values), smoothing_length))
    smallest = float(np.min(values))
    assert result <= smallest
    assert result >= smallest - smoothing_length * math.log(values.size)


def test_small_smoothing_length_gives_the_smallest_value() -> None:
    values = jnp.asarray([3.0, 0.25, 1.0, 0.2500001])
    assert_allclose(smooth_minimum(values, 1.0e-10), 0.25, rtol=1e-14)


def test_derivative_is_the_weight_of_each_value() -> None:
    # Eq. (5): the derivative with respect to a value is its exponential over the sum
    # of the exponentials, so the derivatives add up to one.
    values = np.array([0.4, 0.1, 0.9, 0.15])
    smoothing_length = 0.1
    exponential = np.exp(-values / smoothing_length)
    gradient = jax.grad(smooth_minimum)(jnp.asarray(values), smoothing_length)
    assert_allclose(gradient, exponential / np.sum(exponential), rtol=1e-13)
    assert_allclose(np.sum(gradient), 1.0, rtol=1e-14)


def test_value_at_infinity_has_no_weight() -> None:
    with_infinity = jnp.asarray([1.0, jnp.inf, 1.3])
    assert_allclose(
        smooth_minimum(with_infinity, 0.2),
        smooth_minimum(jnp.asarray([1.0, 1.3]), 0.2),
        rtol=1e-14,
    )
    gradient = jax.grad(smooth_minimum)(with_infinity, 0.2)
    assert_allclose(gradient[1], 0.0, atol=0.0)
    assert_allclose(np.sum(gradient), 1.0, rtol=1e-14)


def test_derivative_in_the_smoothing_length_is_that_of_wrenn() -> None:
    # A wrong sign or a missing factor of the length in either term fails this.
    values = [0.4, 0.1, 0.9, 0.15]
    slope = jax.grad(smooth_minimum, argnums=1)(jnp.asarray(values), 0.1)
    assert_allclose(slope, slope_in_the_smoothing_length(values, 0.1), rtol=1e-12)


def test_value_at_infinity_has_no_weight_in_the_derivative_in_the_smoothing_length() -> None:
    # The values 1 and 2 at the length 0.5 give -0.365334, and a third value at
    # infinity, which has no weight, leaves that as it is.
    with_infinity = jnp.asarray([1.0, 2.0, jnp.inf])
    expected = slope_in_the_smoothing_length([1.0, 2.0], 0.5)
    assert_allclose(expected, -0.365334, rtol=1e-6)
    slope = jax.grad(smooth_minimum, argnums=1)(with_infinity, 0.5)
    assert_allclose(slope, expected, rtol=1e-12)
    compiled = jax.jit(jax.grad(smooth_minimum, argnums=1))(with_infinity, 0.5)
    assert_allclose(compiled, expected, rtol=1e-12)


def test_value_at_infinity_has_no_weight_in_the_second_derivatives() -> None:
    with_infinity = jnp.asarray([1.0, jnp.inf, 2.0])
    without = jnp.asarray([1.0, 2.0])
    second = jax.grad(jax.grad(smooth_minimum, argnums=1), argnums=1)
    assert_allclose(second(with_infinity, 0.5), second(without, 0.5), rtol=1e-12)
    mixed = jax.grad(jax.grad(smooth_minimum, argnums=1), argnums=0)
    assert_allclose(mixed(with_infinity, 0.5)[jnp.asarray([0, 2])], mixed(without, 0.5), rtol=1e-12)
    assert_allclose(mixed(with_infinity, 0.5)[1], 0.0, atol=0.0)


@pytest.mark.parametrize("smoothing_length", [0.5, 1.0e-3])
def test_values_and_derivatives_in_the_values_are_those_of_the_formula_in_every_bit(
    smoothing_length: float,
) -> None:
    # The rule that keeps a value at infinity out of the derivative in the smoothing
    # length changes neither the value nor the derivative in a value: a long run of an
    # optimizer that started before the rule goes on from the same numbers.
    values = jnp.asarray([[0.4, 0.1, jnp.inf], [0.9, 0.15, 0.1004]])
    for transform in (lambda function: function, jax.jit):
        assert_allclose(
            transform(smooth_minimum)(values, smoothing_length),
            transform(formula_of_wrenn)(values, smoothing_length),
            rtol=0.0,
        )
        assert_allclose(
            transform(jax.grad(smooth_minimum))(values, smoothing_length),
            transform(jax.grad(formula_of_wrenn))(values, smoothing_length),
            rtol=0.0,
        )


def test_no_value_and_values_at_infinity_give_infinity() -> None:
    assert smooth_minimum(jnp.full(3, jnp.inf), 0.2) == jnp.inf
    assert smooth_minimum(jnp.zeros(0), 0.2) == jnp.inf
    assert smooth_minimum(jnp.zeros((0, 4)), 0.2) == jnp.inf


def test_nan_value_and_zero_smoothing_length_give_nan() -> None:
    assert np.isnan(smooth_minimum(jnp.asarray([1.0, jnp.nan]), 0.2))
    assert np.isnan(smooth_minimum(jnp.asarray([1.0, 1.3]), 0.0))


@pytest.mark.parametrize("scale", [1.0e-30, 1.0e30])
def test_very_large_and_very_small_values_do_not_overflow(scale: float) -> None:
    # The other two values are 100 and 200 smoothing lengths above the smallest, so
    # they add exp(-100) and exp(-200) to the sum, far below rounding.
    result = smooth_minimum(scale * jnp.asarray([1.0, 2.0, 3.0]), 0.01 * scale)
    assert_allclose(result, scale, rtol=1e-14)


def test_result_is_a_float64_scalar_and_compiles() -> None:
    values = jnp.asarray([[1.0, 1.3], [2.0, 1.1]])
    result = smooth_minimum(values, 0.2)
    assert result.shape == ()
    assert result.dtype == jnp.float64
    assert smooth_minimum(jnp.asarray([1, 2]), 1).dtype == jnp.float64
    assert_allclose(jax.jit(smooth_minimum)(values, 0.2), result, rtol=1e-14)


def test_equal_values_lie_below_their_smooth_maximum_by_the_logarithm_of_their_number() -> None:
    # Eq. (3) for K equal values g: s ln(K exp(g / s)) = g + s ln K, which is the upper
    # end of the bound of Eq. (6).
    for value_count in (1, 2, 37):
        result = smooth_maximum(jnp.full(value_count, 0.7), 0.05)
        assert_allclose(result, 0.7 + 0.05 * math.log(value_count), rtol=1e-14)


def test_smooth_maximum_of_two_values_is_the_sum_of_wrenn() -> None:
    # Eq. (3) written out: s ln(exp(1.0 / s) + exp(1.3 / s)) with s = 0.2.
    expected = 0.2 * math.log(math.exp(5.0) + math.exp(6.5))
    assert_allclose(smooth_maximum(jnp.asarray([1.0, 1.3]), 0.2), expected, rtol=1e-14)
    # A negative value is a value like any other.
    expected = 0.2 * math.log(math.exp(-5.0) + math.exp(6.5))
    assert_allclose(smooth_maximum(jnp.asarray([-1.0, 1.3]), 0.2), expected, rtol=1e-14)


@pytest.mark.parametrize("smoothing_scale", [1.0e-3, 0.1, 1.0, 30.0])
def test_smooth_maximum_lies_within_the_bound_of_wrenn(smoothing_scale: float) -> None:
    # Eq. (6): max <= result <= max + s ln K.
    values = np.random.default_rng(3).uniform(-2.0, 5.0, size=(5, 10))
    result = float(smooth_maximum(jnp.asarray(values), smoothing_scale))
    largest = float(np.max(values))
    assert result >= largest
    assert result <= largest + smoothing_scale * math.log(values.size)


def test_small_smoothing_scale_gives_the_largest_value() -> None:
    values = jnp.asarray([3.0, 0.25, 1.0, 2.9999999])
    assert_allclose(smooth_maximum(values, 1.0e-10), 3.0, rtol=1e-14)


def test_derivative_of_the_smooth_maximum_is_the_weight_of_each_value() -> None:
    # Eq. (5): the derivative with respect to a value is its exponential over the sum
    # of the exponentials, so the derivatives add up to one.
    values = np.array([0.4, 0.1, 0.9, 0.85])
    smoothing_scale = 0.1
    exponential = np.exp(values / smoothing_scale)
    gradient = jax.grad(smooth_maximum)(jnp.asarray(values), smoothing_scale)
    assert_allclose(gradient, exponential / np.sum(exponential), rtol=1e-13)
    assert_allclose(np.sum(gradient), 1.0, rtol=1e-14)


def test_value_at_minus_infinity_has_no_weight_in_a_smooth_maximum() -> None:
    with_infinity = jnp.asarray([1.0, -jnp.inf, 1.3])
    assert_allclose(
        smooth_maximum(with_infinity, 0.2),
        smooth_maximum(jnp.asarray([1.0, 1.3]), 0.2),
        rtol=1e-14,
    )
    gradient = jax.grad(smooth_maximum)(with_infinity, 0.2)
    assert_allclose(gradient[1], 0.0, atol=0.0)
    assert_allclose(np.sum(gradient), 1.0, rtol=1e-14)


def test_value_at_minus_infinity_has_no_weight_in_the_derivative_in_the_smoothing_scale() -> None:
    # The smooth maximum of -1, -2 and minus infinity is minus the smooth minimum of
    # 1, 2 and infinity, so its derivative in the scale is the opposite, +0.365334.
    with_infinity = jnp.asarray([-1.0, -jnp.inf, -2.0])
    slope = jax.grad(smooth_maximum, argnums=1)(with_infinity, 0.5)
    assert_allclose(slope, -slope_in_the_smoothing_length([1.0, 2.0], 0.5), rtol=1e-12)


def test_no_value_and_values_at_minus_infinity_give_minus_infinity() -> None:
    assert smooth_maximum(jnp.full(3, -jnp.inf), 0.2) == -jnp.inf
    assert smooth_maximum(jnp.zeros(0), 0.2) == -jnp.inf
    assert smooth_maximum(jnp.zeros((0, 4)), 0.2) == -jnp.inf


def test_nan_value_and_zero_smoothing_scale_give_nan() -> None:
    assert np.isnan(smooth_maximum(jnp.asarray([1.0, jnp.nan]), 0.2))
    assert np.isnan(smooth_maximum(jnp.asarray([1.0, 1.3]), 0.0))


@pytest.mark.parametrize("scale", [1.0e-30, 1.0e30])
def test_smooth_maximum_of_very_large_and_very_small_values_does_not_overflow(
    scale: float,
) -> None:
    # The other two values are 100 and 200 smoothing scales below the largest, so they
    # add exp(-100) and exp(-200) to the sum, far below rounding.
    result = smooth_maximum(scale * jnp.asarray([1.0, 2.0, 3.0]), 0.01 * scale)
    assert_allclose(result, 3.0 * scale, rtol=1e-14)


def test_smooth_maximum_is_a_float64_scalar_and_compiles() -> None:
    values = jnp.asarray([[1.0, 1.3], [2.0, 1.1]])
    result = smooth_maximum(values, 0.2)
    assert result.shape == ()
    assert result.dtype == jnp.float64
    assert smooth_maximum(jnp.asarray([1, 2]), 1).dtype == jnp.float64
    assert smooth_maximum(np.asarray([1.0, 2.0], dtype=np.float32), 1).dtype == jnp.float64
    assert_allclose(jax.jit(smooth_maximum)(values, 0.2), result, rtol=1e-14)
