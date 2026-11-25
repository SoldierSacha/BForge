"""Tests of the tail of Bulirsch's algorithm for the complete elliptic integral cel.

The integral is cel(k_c, 1, c, s), the integral from 0 to pi/2 of
(c cos^2 + s sin^2) / sqrt(cos^2 + k_c^2 sin^2) (Ortner et al., Magnetism 3, 11 (2023),
DOI 10.3390/magnetism3010002, Eq. 13 with p = 1). The function under test takes the
state of the algorithm after its first step: the mean 1 + k_c, the product k_c, the
sum c + s and the cross term 2 (s + c k_c).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge._elliptic import bulirsch_cel_tail


def cel_by_quadrature(
    complementary_modulus: float, cosine_weight: float, sine_weight: float
) -> float:
    """Integrate the definition of cel(k_c, 1, c, s) with 400-point Gauss-Legendre quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(400)
    angle = 0.25 * np.pi * (nodes + 1.0)
    cosine_squared, sine_squared = np.cos(angle) ** 2, np.sin(angle) ** 2
    integrand = (cosine_weight * cosine_squared + sine_weight * sine_squared) / np.sqrt(
        cosine_squared + complementary_modulus**2 * sine_squared
    )
    return float(0.25 * np.pi * np.sum(weights * integrand))


def cel(
    complementary_modulus: float, cosine_weight: float, sine_weight: float, scale: float = 1.0
) -> float:
    """Evaluate cel(k_c, 1, c, s) through the function under test.

    The function under test is homogeneous: with its starting values scaled by ``scale``
    as below, it returns the integral divided by ``scale``.
    """
    return scale * float(
        bulirsch_cel_tail(
            scale * (1.0 + complementary_modulus),
            scale**2 * complementary_modulus,
            cosine_weight + sine_weight,
            scale * 2.0 * (sine_weight + cosine_weight * complementary_modulus),
        )
    )


def first_kind(modulus: float) -> float:
    """K(k) = cel(k', 1, 1, 1), with k' the complementary modulus."""
    return cel(float(np.sqrt(1.0 - modulus**2)), 1.0, 1.0)


def second_kind(modulus: float) -> float:
    """E(k) = cel(k', 1, 1, k'^2)."""
    complementary_modulus = float(np.sqrt(1.0 - modulus**2))
    return cel(complementary_modulus, 1.0, complementary_modulus**2)


@pytest.mark.parametrize("complementary_modulus", [1.0, 0.9, 0.5, 0.1])
@pytest.mark.parametrize(
    ("cosine_weight", "sine_weight"), [(1.0, 1.0), (1.0, 0.3), (-1.0, 1.0), (0.2, -0.7)]
)
def test_matches_quadrature_of_the_definition(
    complementary_modulus: float, cosine_weight: float, sine_weight: float
) -> None:
    expected = cel_by_quadrature(complementary_modulus, cosine_weight, sine_weight)

    assert_allclose(
        cel(complementary_modulus, cosine_weight, sine_weight), expected, rtol=1e-13, atol=1e-14
    )


@pytest.mark.parametrize("scale", [3.7, 1.0e-60, 1.0e60])
def test_scaled_starting_values_give_the_scaled_integral(scale: float) -> None:
    # Each pass of the algorithm keeps the degree of every quantity in the scale, so
    # scaling the starting values as in `cel` divides the result by the scale.
    expected = cel_by_quadrature(0.4, 1.0, 0.3)

    assert_allclose(cel(0.4, 1.0, 0.3, scale), expected, rtol=1e-13)


def test_zero_modulus_gives_half_pi() -> None:
    # With k = 0 the integrand of K and of E is 1, so both integrals are pi / 2.
    assert_allclose(first_kind(0.0), 0.5 * np.pi, rtol=1e-15)
    assert_allclose(second_kind(0.0), 0.5 * np.pi, rtol=1e-15)


@pytest.mark.parametrize("modulus", [0.1, 0.6, 0.95, 0.999999, 1.0 - 1e-12])
def test_legendre_relation(modulus: float) -> None:
    # DLMF Eq. 19.7.1: E(k) K'(k) + E'(k) K(k) - K(k) K'(k) = pi / 2, where a prime
    # denotes the same integral at the complementary modulus. It ties the two integrals
    # together for moduli up to the logarithmic singularity of K at k = 1.
    complementary = float(np.sqrt(1.0 - modulus**2))

    relation = (
        second_kind(modulus) * first_kind(complementary)
        + second_kind(complementary) * first_kind(modulus)
        - first_kind(modulus) * first_kind(complementary)
    )

    assert_allclose(relation, 0.5 * np.pi, rtol=1e-13)


def test_broadcasts_over_arrays_and_returns_float64() -> None:
    complementary_modulus = np.array([[0.9], [0.5]])
    sum_term = np.array([2.0, 1.3])

    result = bulirsch_cel_tail(
        1.0 + complementary_modulus,
        complementary_modulus,
        sum_term,
        2.0 * (1.0 + complementary_modulus),
    )

    assert isinstance(result, jax.Array)
    assert result.shape == (2, 2)
    assert result.dtype == jnp.float64


def test_derivative_of_the_first_kind_matches_its_closed_form() -> None:
    # dK/dk = (E - k'^2 K) / (k k'^2) (DLMF Eq. 19.4.1).
    modulus = 0.6
    complementary_squared = 1.0 - modulus**2

    def first_kind_traced(traced_modulus: jax.Array) -> jax.Array:
        complementary_modulus = jnp.sqrt(1.0 - traced_modulus**2)
        return bulirsch_cel_tail(
            1.0 + complementary_modulus,
            complementary_modulus,
            2.0,
            2.0 * (1.0 + complementary_modulus),
        )

    expected = (second_kind(modulus) - complementary_squared * first_kind(modulus)) / (
        modulus * complementary_squared
    )

    assert_allclose(jax.grad(first_kind_traced)(jnp.asarray(modulus)), expected, rtol=1e-12)
