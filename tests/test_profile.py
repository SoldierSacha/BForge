"""Tests of the integrals over the radial profiles of a plasma."""

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge._profile import is_in_profile_domain, profile_integral


@pytest.mark.parametrize("exponent", [0.0, 0.35, 1.0, 2.6, 6.0])
def test_integral_of_a_power_of_the_shape_is_its_closed_form(exponent: float) -> None:
    # The integral from 0 to 1 of u**a du is 1 / (a + 1).
    integral = profile_integral(jnp.asarray(exponent), jnp.ones_like)

    assert_allclose(integral, 1.0 / (exponent + 1.0), rtol=1e-12)


def test_integral_takes_the_function_of_the_shape() -> None:
    # The integral from 0 to 1 of u**a * u**2 du is 1 / (a + 3), and that of
    # u**a / (1 + u) for a = 0 is ln 2.
    squared = profile_integral(jnp.asarray(1.5), lambda shape: shape**2)
    saturating = profile_integral(jnp.asarray(0.0), lambda shape: 1.0 / (1.0 + shape))

    assert_allclose(squared, 1.0 / 4.5, rtol=1e-12)
    assert_allclose(saturating, np.log(2.0), rtol=1e-12)


def test_integral_broadcasts_over_exponents_and_the_batch_of_the_function() -> None:
    # Each exponent with each of two scale factors of the function: a * u**b.
    exponents = jnp.asarray([0.0, 1.0, 2.0])
    scales = jnp.asarray([[1.0], [3.0]])

    integral = profile_integral(exponents, lambda shape: scales[..., None] * shape)

    expected = np.array([[1.0], [3.0]]) / (np.array([0.0, 1.0, 2.0]) + 2.0)
    assert_allclose(integral, expected, rtol=1e-12)


def test_domain_of_the_profiles_is_where_no_exponent_is_negative() -> None:
    # A profile (1 - rho**2)**a is infinite at the plasma edge for a negative a, so the
    # domain is where neither exponent is negative. Zero is a flat profile.
    density_exponents = jnp.asarray([0.0, 0.35, -0.1, 0.35, -2.0])
    temperature_exponents = jnp.asarray([0.0, 1.2, 1.2, -0.1, -3.0])

    is_inside = is_in_profile_domain(density_exponents, temperature_exponents)

    assert np.asarray(is_inside).tolist() == [True, True, False, False, False]
