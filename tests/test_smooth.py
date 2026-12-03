"""Tests of the smooth minimum that the clearances and the bend radius share.

The smooth minimum is the Kreisselmeier-Steinhauser function of G. A. Wrenn, "An indirect
method for numerical optimization using the Kreisselmeier-Steinhauser function", NASA
Contractor Report 4220 (1989), Eqs. (3) and (4), for the negated values and the
multiplier ``1 / smoothing_length``. The expected values come from that report: its
bound, Eq. (6), its derivative, Eq. (5), and the sum of Eq. (3) written out for two
values and for values that are equal. None comes from the code under test.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge._smooth import smooth_minimum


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
