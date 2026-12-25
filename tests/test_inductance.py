"""Tests of the inductance matrix of a coil set and of its magnetic energy.

The mutual inductance of two coils is the double integral along their centre lines of
M. Landreman, S. Hurwitz and T. M. Antonsen, arXiv:2310.12087, Eq. (5). The
self-inductance is the regularized integral of S. Hurwitz, M. Landreman and T. M.
Antonsen, arXiv:2310.09313, Eq. (10), for a round conductor, and of arXiv:2310.12087,
Eq. (11), for a rectangular one. Expected values come from closed forms that are stated
beside each test, from Eq. (10) integrated here by Gauss-Legendre quadrature, or from
the vector potential of a loop and of a polyline, which release 0 validated. None comes
from the code under test.

The comparison of a solenoid with the current sheet of Lorenz is a consistency check: its
tolerance was set after the result was known, as section 6.2 of ``docs/validation.md``
says. The comparisons with SIMSOPT at the end are the validation: their tolerances were
fixed before SIMSOPT was run.

Of the invariants CLAUDE.md lists, these apply and are tested: symmetry (of the matrix,
under rotation, translation and scaling, and under the reversal of one coil) and the
far-field limit of the mutual inductance, in which two loops are two dipoles. The
linearity in ``coil_current`` becomes that the energy is quadratic in the currents.
Zero divergence does not apply: an inductance is one number for a pair of coils, not a
field.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray
from scipy.special import ellipe, ellipk

from bforge import (
    MU_0,
    coil_set_magnetic_energy,
    curve_filament_vertices,
    curve_inductance_matrix,
    curve_length,
    curve_position,
    filament_vector_potential,
    loop_vector_potential,
    stored_magnetic_energy,
    winding_pack_inductance_matrix,
)

FloatArray = NDArray[np.float64]

# A proper rotation: 0.7 rad about z, then 1.1 rad about x.
ROTATION: FloatArray = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
TRANSLATION: FloatArray = np.array([0.4, -1.3, 2.2])

# The two non-planar curves of tests/test_coil_force.py, which do not touch: order 2, no
# symmetry, about 1.6 m by 1 m, and the same displaced and tilted.
GENERAL_CURVE: FloatArray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.6, 0.0, 0.0],
        [0.1, 0.0, 0.25],
        [0.0, 0.05, 0.3],
    ]
)
OTHER_CURVE: FloatArray = (GENERAL_CURVE * np.array([0.8, 1.1, 0.9])) @ ROTATION.T + np.array(
    [[0.3, 0.2, 2.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
)
TWO_COILS: FloatArray = np.stack([GENERAL_CURVE, OTHER_CURVE])

COIL_RADIUS = 2.0
CONDUCTOR_RADIUS = 0.05
PACK_WIDTH = 0.06
PACK_RATIO = 1.5


def circle_coefficients(coil_radius: float, centre: tuple[float, float, float]) -> FloatArray:
    """Coefficients of a circle parallel to the plane z = 0, counter-clockwise seen from +z."""
    return np.array([centre, [0.0, coil_radius, 0.0], [coil_radius, 0.0, 0.0]])


def curve_derivative_at(
    curve_coefficients: FloatArray, curve_parameter: FloatArray, derivative_order: int
) -> FloatArray:
    """Differentiate the Fourier series of a curve at given values of its parameter."""
    row = np.arange(curve_coefficients.shape[0])
    harmonic = (row + 1) // 2
    # A cosine is a sine a quarter turn ahead, and so is each derivative.
    phase = harmonic * curve_parameter[..., None] + 0.5 * np.pi * (derivative_order + (row + 1) % 2)
    derivative: FloatArray = (harmonic**derivative_order * np.sin(phase)) @ curve_coefficients
    return derivative


def coaxial_mutual_inductance(first_radius: float, second_radius: float, distance: float) -> float:
    """Mutual inductance of two coaxial circular loops with parallel currents, in H.

    The double integral along the two circles of J. C. Maxwell, A Treatise on
    Electricity and Magnetism, vol. 2, 1st ed. (1873), Art. 701, times
    ``mu_0 / (4 pi)`` for SI units, written in complete elliptic integrals:
    ``M = mu_0 sqrt(R1 R2) [(2/k - k) K(k^2) - (2/k) E(k^2)]`` with
    ``k^2 = 4 R1 R2 / ((R1 + R2)^2 + d^2)``. The closed form that this edition prints
    beside the integral has another prefactor, sign and modulus, and is not this one.
    """
    modulus_squared = (
        4.0 * first_radius * second_radius / ((first_radius + second_radius) ** 2 + distance**2)
    )
    modulus = np.sqrt(modulus_squared)
    return float(
        MU_0
        * np.sqrt(first_radius * second_radius)
        * (
            (2.0 / modulus - modulus) * ellipk(modulus_squared)
            - 2.0 / modulus * ellipe(modulus_squared)
        )
    )


def circle_self_inductance(coil_radius: float, regularization: float) -> float:
    """Regularized self-inductance of a circular coil in closed form, in H.

    Eqs. (11) and (12) of arXiv:2310.09313, in which ``regularization`` is the square
    of the length added to the squared distance, ``a^2 / sqrt(e)`` there:
    ``L = mu_0 R / (2 sqrt(2)) * 4 / sqrt(2 + alpha) [(1 + alpha) K(m) - (2 + alpha) E(m)]``
    with ``alpha = regularization / (2 R^2)`` and the parameter ``m = 2 / (2 + alpha)``.
    """
    offset = regularization / (2.0 * coil_radius**2)
    parameter = 2.0 / (2.0 + offset)
    integral = (
        4.0
        / np.sqrt(2.0 + offset)
        * ((1.0 + offset) * ellipk(parameter) - (2.0 + offset) * ellipe(parameter))
    )
    return float(MU_0 * coil_radius / (2.0 * np.sqrt(2.0)) * integral)


def rectangle_shape_term(width: float, height: float) -> float:
    """The number ``k`` of Eq. (13) of arXiv:2310.12087 for a rectangle, as printed."""
    return float(
        4.0 * height / (3.0 * width) * np.arctan(width / height)
        + 4.0 * width / (3.0 * height) * np.arctan(height / width)
        + height**2 / (6.0 * width**2) * np.log(height / width)
        + width**2 / (6.0 * height**2) * np.log(width / height)
        - (width**4 - 6.0 * width**2 * height**2 + height**4)
        / (6.0 * width**2 * height**2)
        * np.log(width / height + height / width)
    )


def rectangle_regularization(width: float, height: float) -> float:
    """The term ``delta a b`` of Eqs. (11) and (12) of arXiv:2310.12087, in m^2."""
    return float(np.exp(rectangle_shape_term(width, height) - 25.0 / 6.0) * width * height)


def self_inductance_by_quadrature(curve_coefficients: FloatArray, regularization: float) -> float:
    """Integrate Eq. (10) of arXiv:2310.09313 for one curve, in H.

    The integral over the difference of the two parameters is by Gauss-Legendre
    quadrature on panels that shrink towards zero, where the integrand has a peak of
    the width of the regularization. What is left is a smooth periodic function of the
    other parameter, which the uniform grid integrates.
    """
    nodes, weights = np.polynomial.legendre.leggauss(32)
    edges = np.array([0.0, 1e-3, 1e-2, 1e-1, 1.0, np.pi])
    half_width = 0.5 * np.diff(edges)[:, None]
    middle = 0.5 * (edges[1:] + edges[:-1])[:, None]
    positive_offset = (middle + half_width * nodes).ravel()
    offset = np.concatenate([-positive_offset, positive_offset])
    offset_weight = np.tile((half_width * weights).ravel(), 2)

    grid_size = 96
    curve_parameter = 2.0 * np.pi * np.arange(grid_size) / grid_size
    other_parameter = curve_parameter[:, None] + offset[None, :]
    position = curve_derivative_at(curve_coefficients, curve_parameter, 0)
    other_position = curve_derivative_at(curve_coefficients, other_parameter, 0)
    velocity = curve_derivative_at(curve_coefficients, curve_parameter, 1)
    other_velocity = curve_derivative_at(curve_coefficients, other_parameter, 1)
    separation = position[:, None, :] - other_position
    alignment = np.sum(velocity[:, None, :] * other_velocity, axis=-1)
    integrand = alignment / np.sqrt(np.sum(separation**2, axis=-1) + regularization)
    return float(MU_0 / (4.0 * np.pi) * 2.0 * np.pi / grid_size * np.sum(integrand @ offset_weight))


# The mutual inductance.


@pytest.mark.parametrize(("second_radius", "distance"), [(1.4, 0.8), (2.0, 1.0), (3.0, -1.5)])
def test_mutual_inductance_of_two_coaxial_loops(second_radius: float, distance: float) -> None:
    # The loops are at z = 0 and z = distance, both counter-clockwise, so the flux of
    # one through the other is positive. The sum over the uniform grid converges
    # geometrically for loops that are apart, and with 64 points its error is far below
    # the tolerance.
    coil_set = np.stack(
        [
            circle_coefficients(COIL_RADIUS, (0.0, 0.0, 0.0)),
            circle_coefficients(second_radius, (0.0, 0.0, distance)),
        ]
    )
    matrix = curve_inductance_matrix(coil_set, 64, CONDUCTOR_RADIUS)
    expected = coaxial_mutual_inductance(COIL_RADIUS, second_radius, distance)
    assert expected > 0.0
    assert_allclose(matrix[0, 1], expected, rtol=1e-10)
    assert_allclose(matrix[1, 0], expected, rtol=1e-10)
    # The same from the flux of the first loop through the second, which is the line
    # integral of its vector potential, 2 pi r A_phi, per unit of its current.
    vector_potential = loop_vector_potential([[second_radius, 0.0, distance]], COIL_RADIUS, 1.0)
    azimuthal_potential = vector_potential[0, 1]
    assert_allclose(matrix[0, 1], 2.0 * np.pi * second_radius * azimuthal_potential, rtol=1e-10)


@pytest.mark.parametrize(
    ("direction", "dipole_factor"), [((0.0, 0.0, 1.0), 2.0), ((1.0, 0.0, 0.0), -1.0)]
)
def test_mutual_inductance_of_two_distant_loops_is_that_of_two_dipoles(
    direction: tuple[float, float, float], dipole_factor: float
) -> None:
    # A small loop of area S1 with the current I is the dipole I S1, whose field at
    # the distance d is mu_0 I S1 / (4 pi d^3) times 2 along its axis and times -1
    # in its plane (D. J. Griffiths, Introduction to Electrodynamics, 4th ed.,
    # Eq. (5.88)). Its flux through a second small loop with the same axis is that
    # field times S2, so M = factor mu_0 S1 S2 / (4 pi d^3): positive for two loops on
    # one axis and negative for two loops side by side. The next term is smaller by
    # the order of (R / d)^2, which is 1e-4 here.
    second_radius = 1.5
    distance = 200.0
    centre = (distance * direction[0], distance * direction[1], distance * direction[2])
    coil_set = np.stack(
        [
            circle_coefficients(COIL_RADIUS, (0.0, 0.0, 0.0)),
            circle_coefficients(second_radius, centre),
        ]
    )
    matrix = curve_inductance_matrix(coil_set, 8, CONDUCTOR_RADIUS)
    first_area = np.pi * COIL_RADIUS**2
    second_area = np.pi * second_radius**2
    expected = dipole_factor * MU_0 * first_area * second_area / (4.0 * np.pi * distance**3)
    assert_allclose(matrix[0, 1], expected, rtol=2e-3)


def test_mutual_inductance_is_the_flux_of_the_vector_potential() -> None:
    # M = (1 / I) times the line integral along the second coil of the vector potential
    # of the first, which is here that of a polyline of 2000 segments through the
    # first coil. A chord departs from its curve by a fraction of the order of
    # (pi / 2000)^2 / 2 = 1.2e-6 of its size, and the coils are about one size apart.
    point_count = 64
    vector_potential = np.asarray(
        filament_vector_potential(
            curve_position(OTHER_CURVE, point_count),
            curve_filament_vertices(GENERAL_CURVE, 2000),
            1.0,
        )
    )
    curve_parameter = 2.0 * np.pi * np.arange(point_count) / point_count
    velocity = curve_derivative_at(OTHER_CURVE, curve_parameter, 1)
    expected = 2.0 * np.pi / point_count * np.sum(vector_potential * velocity)
    matrix = curve_inductance_matrix(TWO_COILS, point_count, CONDUCTOR_RADIUS)
    assert_allclose(matrix[0, 1], expected, rtol=1e-5)


# The self-inductance.


def test_quadrature_of_the_regularized_integral_reproduces_the_circle() -> None:
    # The quadrature that the test of a general curve relies on, against the closed
    # form of the same integral on a circle.
    regularization = CONDUCTOR_RADIUS**2 / np.sqrt(np.e)
    assert_allclose(
        self_inductance_by_quadrature(
            circle_coefficients(COIL_RADIUS, (0.3, -0.2, 0.1)), regularization
        ),
        circle_self_inductance(COIL_RADIUS, regularization),
        rtol=1e-11,
    )


@pytest.mark.parametrize("conductor_radius", [0.4, 0.05, 0.01])
def test_self_inductance_of_a_circular_coil_with_a_round_conductor(
    conductor_radius: float,
) -> None:
    # Eqs. (11) and (12) of arXiv:2310.09313. The sum over the grid has an error that
    # falls as the inverse square of the number of points until the grid resolves
    # a / R, and geometrically after that: with 1024 points it is below 1e-6.
    circle = circle_coefficients(COIL_RADIUS, (0.0, 0.0, 0.0))[None]
    matrix = curve_inductance_matrix(circle, 1024, conductor_radius)
    expected = circle_self_inductance(COIL_RADIUS, conductor_radius**2 / np.sqrt(np.e))
    assert matrix.shape == (1, 1)
    assert_allclose(matrix[0, 0], expected, rtol=1e-6)


@pytest.mark.parametrize("conductor_radius", [0.04, 0.01])
def test_self_inductance_of_a_thin_circular_coil(conductor_radius: float) -> None:
    # Eq. (14) of arXiv:2310.09313: L = mu_0 R (ln(8 R / a) - 7/4), the classical
    # result for a uniform current density, to the order of (a / R)^2. A constant of
    # 2 in place of 7/4, which is the coil without the field inside its conductor,
    # would be off by about 5%.
    circle = circle_coefficients(COIL_RADIUS, (0.0, 0.0, 0.0))[None]
    matrix = curve_inductance_matrix(circle, 1024, conductor_radius)
    expected = MU_0 * COIL_RADIUS * (np.log(8.0 * COIL_RADIUS / conductor_radius) - 1.75)
    assert_allclose(matrix[0, 0], expected, rtol=(conductor_radius / COIL_RADIUS) ** 2)


@pytest.mark.parametrize("conductor_radius", [1.0e-15, 1.0e-20, 1.0e-30])
def test_self_inductance_follows_the_logarithm_of_the_radius_of_the_thinnest_conductors(
    conductor_radius: float,
) -> None:
    # Near its diagonal the integrand of Eq. (10) of arXiv:2310.09313 is
    # s^2 / sqrt(s^2 u^2 + a^2 / sqrt(e)), with s the speed of the curve and u the difference
    # of the two parameters. Its integral over u holds the radius a of a thin conductor in
    # -2 s ln(a), so the inductance holds it in -mu_0 l ln(a) / (2 pi), with l the length of
    # the coil. On the diagonal the integrand is s^2 e^(1/4) / a, and so is the peak that is
    # taken out of it: their difference has to be free of rounding.
    thicker_radius = 1.0e-6
    thin = curve_inductance_matrix(GENERAL_CURVE[None], 64, conductor_radius)[0, 0]
    thicker = curve_inductance_matrix(GENERAL_CURVE[None], 64, thicker_radius)[0, 0]
    length = curve_length(GENERAL_CURVE, 64)
    expected = MU_0 * length / (2.0 * np.pi) * np.log(thicker_radius / conductor_radius)
    assert_allclose(thin - thicker, expected, rtol=1e-11)


def test_shape_term_of_a_square_has_the_printed_values() -> None:
    # arXiv:2310.12087 prints k = 2.5565 and delta = 0.19985 for a square, below its
    # Eq. (13). This checks the copy of that equation above.
    assert_allclose(rectangle_shape_term(1.0, 1.0), 2.5565, rtol=2e-5)
    assert_allclose(rectangle_regularization(1.0, 1.0), 0.19985, rtol=3e-5)


@pytest.mark.parametrize(("width", "ratio"), [(0.06, 1.5), (0.04, 1.0), (0.02, 0.1)])
def test_self_inductance_of_a_circular_coil_with_a_rectangular_conductor(
    width: float, ratio: float
) -> None:
    # Eq. (11) of arXiv:2310.12087 is Eq. (10) of arXiv:2310.09313 with delta a b in
    # the place of a^2 / sqrt(e), so on a circle it has the same closed form.
    height = width / ratio
    circle = circle_coefficients(COIL_RADIUS, (0.0, 0.0, 0.0))[None]
    matrix = winding_pack_inductance_matrix(circle, 1024, width, ratio)
    expected = circle_self_inductance(COIL_RADIUS, rectangle_regularization(width, height))
    assert_allclose(matrix[0, 0], expected, rtol=1e-6)
    # Eq. (92) of arXiv:2310.12087, the limit of a small cross-section:
    # L = mu_0 R (ln(8 R / sqrt(a b)) + 1/12 - k / 2), to the order of a b / R^2.
    thin_limit = (
        MU_0
        * COIL_RADIUS
        * (
            np.log(8.0 * COIL_RADIUS / np.sqrt(width * height))
            + 1.0 / 12.0
            - 0.5 * rectangle_shape_term(width, height)
        )
    )
    assert_allclose(matrix[0, 0], thin_limit, rtol=width * height / COIL_RADIUS**2)


def test_self_inductance_of_a_thin_tape_is_that_of_its_mean_distance() -> None:
    # A source other than arXiv:2310.12087. A circular coil whose cross-section has
    # the geometric mean distance D from itself has L = mu_0 R (ln(8 R / D) - 2)
    # (Maxwell, Treatise, Art. 706), and a line of length b has D = b exp(-3/2) =
    # 0.22313 b (Art. 692, example (5)). The tape is 1e-4 as thick as it is wide.
    tape_width = 0.02
    circle = circle_coefficients(COIL_RADIUS, (0.0, 0.0, 0.0))[None]
    matrix = winding_pack_inductance_matrix(circle, 1024, 1.0e-4 * tape_width, 1.0e-4)
    expected = MU_0 * COIL_RADIUS * (np.log(8.0 * COIL_RADIUS / (0.22313 * tape_width)) - 2.0)
    assert_allclose(matrix[0, 0], expected, rtol=1e-4)


@pytest.mark.parametrize(
    ("point_count", "rtol"),
    [(128, 2e-5), (256, 1e-6)],
)
def test_self_inductance_of_a_general_curve_is_the_regularized_integral(
    point_count: int, rtol: float
) -> None:
    # The sum over the grid adds back the exact integral of the term it subtracts, so
    # it converges to Eq. (10) of arXiv:2310.09313 itself and not to its limit for a
    # thin conductor, which is 6e-5 away here.
    matrix = curve_inductance_matrix(GENERAL_CURVE[None], point_count, CONDUCTOR_RADIUS)
    expected = self_inductance_by_quadrature(GENERAL_CURVE, CONDUCTOR_RADIUS**2 / np.sqrt(np.e))
    assert_allclose(matrix[0, 0], expected, rtol=rtol)


def test_inductance_is_the_same_for_a_pack_on_its_side() -> None:
    # The regularization depends on the two sides alone, so a pack of 0.06 m by
    # 0.04 m and one of 0.04 m by 0.06 m have the same inductance.
    assert_allclose(
        winding_pack_inductance_matrix(TWO_COILS, 24, 0.06, 1.5),
        winding_pack_inductance_matrix(TWO_COILS, 24, 0.04, 1.0 / 1.5),
        rtol=1e-12,
    )


# The matrix of a coil set.


def test_matrix_holds_the_self_inductances_and_the_mutual_inductances() -> None:
    point_count = 32
    round_matrix = np.asarray(curve_inductance_matrix(TWO_COILS, point_count, CONDUCTOR_RADIUS))
    pack_matrix = np.asarray(
        winding_pack_inductance_matrix(TWO_COILS, point_count, PACK_WIDTH, PACK_RATIO)
    )
    assert round_matrix.shape == (2, 2)
    for coil, curve in enumerate((GENERAL_CURVE, OTHER_CURVE)):
        assert_allclose(
            round_matrix[coil, coil],
            curve_inductance_matrix(curve[None], point_count, CONDUCTOR_RADIUS)[0, 0],
            rtol=1e-13,
        )
        assert_allclose(
            pack_matrix[coil, coil],
            winding_pack_inductance_matrix(curve[None], point_count, PACK_WIDTH, PACK_RATIO)[0, 0],
            rtol=1e-13,
        )
    # The mutual inductance does not depend on the conductor.
    assert_allclose(pack_matrix[0, 1], round_matrix[0, 1], rtol=1e-13)
    assert pack_matrix[0, 0] != round_matrix[0, 0]


def test_matrix_is_symmetric_and_positive_definite() -> None:
    # The energy of any currents is positive, so the matrix is positive definite.
    matrix = np.asarray(curve_inductance_matrix(TWO_COILS, 32, CONDUCTOR_RADIUS))
    assert_allclose(matrix, matrix.T, rtol=1e-12)
    assert np.all(np.linalg.eigvalsh(matrix) > 0.0)


def test_matrix_does_not_change_when_the_coil_set_turns_and_moves() -> None:
    moved = TWO_COILS @ ROTATION.T
    moved[:, 0, :] += TRANSLATION
    assert_allclose(
        curve_inductance_matrix(moved, 32, CONDUCTOR_RADIUS),
        curve_inductance_matrix(TWO_COILS, 32, CONDUCTOR_RADIUS),
        rtol=1e-10,
    )


def test_matrix_scales_with_the_size() -> None:
    # Scaling every length by a factor, the conductor included, multiplies every
    # inductance by that factor.
    scale = 7.5
    assert_allclose(
        curve_inductance_matrix(scale * TWO_COILS, 32, scale * CONDUCTOR_RADIUS),
        scale * np.asarray(curve_inductance_matrix(TWO_COILS, 32, CONDUCTOR_RADIUS)),
        rtol=1e-11,
    )
    assert_allclose(
        winding_pack_inductance_matrix(scale * TWO_COILS, 32, scale * PACK_WIDTH, PACK_RATIO),
        scale * np.asarray(winding_pack_inductance_matrix(TWO_COILS, 32, PACK_WIDTH, PACK_RATIO)),
        rtol=1e-11,
    )


def test_reversing_one_coil_reverses_its_mutual_inductances() -> None:
    # Negating the sine coefficients runs through the same points in the opposite
    # order, which reverses the direction of the current in that coil.
    reversed_set = TWO_COILS.copy()
    reversed_set[1, 1::2] *= -1.0
    matrix = np.asarray(curve_inductance_matrix(TWO_COILS, 32, CONDUCTOR_RADIUS))
    reversed_matrix = curve_inductance_matrix(reversed_set, 32, CONDUCTOR_RADIUS)
    assert_allclose(reversed_matrix, matrix * np.array([[1.0, -1.0], [-1.0, 1.0]]), rtol=1e-10)


def test_rows_of_zeros_pad_a_coil_of_lower_order() -> None:
    circle = circle_coefficients(COIL_RADIUS, (0.3, 0.2, 2.5))
    padded_circle = np.concatenate([circle, np.zeros((2, 3))])
    matrix = curve_inductance_matrix(np.stack([GENERAL_CURVE, padded_circle]), 32, CONDUCTOR_RADIUS)
    assert_allclose(
        matrix[1, 1],
        curve_inductance_matrix(circle[None], 32, CONDUCTOR_RADIUS)[0, 0],
        rtol=1e-13,
    )
    assert np.isfinite(matrix[0, 1])


# A solenoid of thin tape, against the current sheet of Lorenz.

SOLENOID_RADIUS = 1.0
SOLENOID_LENGTH = 4.0
# Nagaoka's coefficient for a diameter over length of 0.50, and Rosa's correction term B
# for a winding of 2 to 15 turns: E. B. Rosa and F. W. Grover, "Formulas and tables for
# the calculation of mutual and self-inductance", Bull. Bur. Stand. 8, 1 (1912), Sci.
# Pap. 169, Table XXI on p. 224 and Table VIII on p. 199.
NAGAOKA_COEFFICIENT = 0.818136
ROSA_MUTUAL_CORRECTION = {2: 0.1137, 3: 0.1663, 4: 0.1973, 5: 0.2180, 10: 0.2664, 15: 0.2857}


def lorenz_solenoid_inductance(turn_count: int) -> float:
    """Self-inductance of a cylindrical current sheet, in H.

    Lorenz's formula, Eq. (72) of Rosa and Grover (1912), p. 118, with ``mu_0`` for the
    ``4 pi`` of its electromagnetic units: ``L = (8 mu_0 n^2 a^3 / (3 b^2)) [(2 k^2 - 1)
    / k^3 E + (1 - k^2) / k^3 F - 1]`` with ``k^2 = 4 a^2 / (4 a^2 + b^2)``, for the
    radius ``a``, the length ``b`` and ``n`` turns.
    """
    modulus_squared = 4.0 * SOLENOID_RADIUS**2 / (4.0 * SOLENOID_RADIUS**2 + SOLENOID_LENGTH**2)
    modulus = np.sqrt(modulus_squared)
    bracket = (
        (2.0 * modulus_squared - 1.0) / modulus**3 * ellipe(modulus_squared)
        + (1.0 - modulus_squared) / modulus**3 * ellipk(modulus_squared)
        - 1.0
    )
    return float(
        8.0 * MU_0 * turn_count**2 * SOLENOID_RADIUS**3 / (3.0 * SOLENOID_LENGTH**2) * bracket
    )


def mutual_correction_of_strips(turn_count: int) -> float:
    """Rosa's correction term B for a winding of a number of turns, from its definition.

    ``B = (2 / n) sum_m (n - m) ln(m / R_m)``, with ``R_m`` the geometric mean distance,
    in units of the pitch, of two strips of the current sheet whose centres are ``m``
    pitches apart (Rosa and Grover (1912), Table VIII). The heading of that table prints
    the sum with the weight ``m``. Its values up to 15 turns are those of the weight
    ``n - m``, the number of pairs of turns that are ``m`` pitches apart: 0.1663 for three
    turns, where the weight ``m`` gives 0.1051. The strips are two segments of one line,
    each as long as the pitch. The logarithm of their geometric mean distance is the mean
    of ``ln|x - y|`` over the two, and integrating the logarithm twice
    gives ``ln R_m = [(m + 1)^2 ln(m + 1) + (m - 1)^2 ln(m - 1) - 2 m^2 ln m] / 2 - 3/2``.
    """
    spacing = np.arange(1, turn_count)
    below = np.maximum(spacing - 1, 1)
    log_mean_distance = (
        0.5
        * (
            (spacing + 1) ** 2 * np.log(spacing + 1)
            + (spacing - 1) ** 2 * np.log(below)
            - 2.0 * spacing**2 * np.log(spacing)
        )
        - 1.5
    )
    return float(
        2.0 / turn_count * np.sum((turn_count - spacing) * (np.log(spacing) - log_mean_distance))
    )


def solenoid_inductance(turn_count: int, point_count: int) -> float:
    """Sum of the inductance matrix of circular turns of thin tape that tile a cylinder.

    Each turn is a strip as wide as the pitch and 1e-4 as thick, so that together the
    turns are the current sheet. With the same current in every turn the inductance of
    the winding is the sum of all entries of the matrix.
    """
    pitch = SOLENOID_LENGTH / turn_count
    height = (np.arange(turn_count) + 0.5) * pitch - 0.5 * SOLENOID_LENGTH
    coil_set = np.stack(
        [circle_coefficients(SOLENOID_RADIUS, (0.0, 0.0, turn_height)) for turn_height in height]
    )
    matrix = winding_pack_inductance_matrix(coil_set, point_count, 1.0e-4 * pitch, 1.0e-4)
    return float(jnp.sum(matrix))


def test_formula_of_lorenz_has_the_coefficient_of_nagaoka() -> None:
    # Nagaoka writes the same inductance as that of a long solenoid times a
    # coefficient, Eq. (75) of Rosa and Grover (1912): L = mu_0 pi a^2 n^2 K / b. This
    # checks the copy of Lorenz's formula above against the tabulated coefficient.
    long_solenoid = MU_0 * np.pi * SOLENOID_RADIUS**2 / SOLENOID_LENGTH
    assert_allclose(lorenz_solenoid_inductance(1) / long_solenoid, NAGAOKA_COEFFICIENT, rtol=1e-6)


@pytest.mark.parametrize(("turn_count", "printed"), sorted(ROSA_MUTUAL_CORRECTION.items()))
def test_correction_of_rosa_follows_from_the_mean_distances(
    turn_count: int, printed: float
) -> None:
    # The sum of the definition against the printed values, which have four digits.
    assert_allclose(mutual_correction_of_strips(turn_count), printed, rtol=0.0, atol=5e-5)


def test_printed_correction_for_many_turns_is_near_the_sum_of_its_definition() -> None:
    # For 20 turns and more the printed values are above the sum of the definition, by
    # up to 0.0011 and not evenly: Table VIII has 0.3148 for 40 turns and 0.3257 for
    # 80, where the sum gives 0.3142 and 0.3246. The test of the solenoid uses the sum.
    # The difference is 2e-5 of the inductance of its solenoids.
    assert_allclose(mutual_correction_of_strips(40), 0.3148, rtol=0.0, atol=1.5e-3)
    assert_allclose(mutual_correction_of_strips(80), 0.3257, rtol=0.0, atol=1.5e-3)


def test_solenoid_of_thin_tape_is_the_sum_of_the_closed_forms_of_its_turns() -> None:
    # What the matrix should hold, from closed forms: `coaxial_mutual_inductance` for
    # each pair of turns, of which 2 (n - m) are m pitches apart, and Eq. (12) of
    # arXiv:2310.09313 for each turn. Neighbouring turns are a tenth of the radius
    # apart, and with 128 points the error of the sum is about 1e-6.
    turn_count = 40
    pitch = SOLENOID_LENGTH / turn_count
    self_inductance = circle_self_inductance(
        SOLENOID_RADIUS, rectangle_regularization(1.0e-4 * pitch, pitch)
    )
    mutual_inductances = sum(
        2.0
        * (turn_count - spacing)
        * coaxial_mutual_inductance(SOLENOID_RADIUS, SOLENOID_RADIUS, spacing * pitch)
        for spacing in range(1, turn_count)
    )
    assert_allclose(
        solenoid_inductance(turn_count, 128),
        turn_count * self_inductance + mutual_inductances,
        rtol=1e-5,
    )


def test_solenoid_of_thin_tape_is_the_current_sheet_less_the_correction_of_rosa() -> None:
    # The matrix has the self-inductance of each strip and, for two turns, the mutual
    # inductance of two filaments at their centres. The current sheet has that of the
    # two strips, which is larger. Rosa's correction for a winding, Eq. (80) of Rosa
    # and Grover (1912), L = L_s - mu_0 a n (A + B) in SI units, has that difference
    # as its term B. Its term A is the same for the self-inductance of a turn, which
    # is zero here, where a turn is the strip itself. The correction is 1.2% of the
    # inductance for 40 turns and 0.6% for 80.
    #
    # B takes the mutual inductance of two turns as that of two long straight strips,
    # which is its logarithm. What that leaves out is of second order in the pitch,
    # and is bounded here by a tenth of the squared pitch over the squared radius.
    #
    # Two neighbouring turns are a pitch apart, and the sum for their mutual inductance
    # needs points that are closer than that: 128 on the 40 turns and 256 on the 80.
    remainder = {}
    for turn_count, point_count in ((40, 128), (80, 256)):
        pitch = SOLENOID_LENGTH / turn_count
        current_sheet = lorenz_solenoid_inductance(turn_count)
        correction = MU_0 * SOLENOID_RADIUS * turn_count * mutual_correction_of_strips(turn_count)
        tolerance = 0.1 * (pitch / SOLENOID_RADIUS) ** 2
        inductance = solenoid_inductance(turn_count, point_count)
        assert_allclose(inductance, current_sheet - correction, rtol=tolerance)
        # The correction is ten times the tolerance or more, so the test would fail
        # without it.
        assert correction > 10.0 * tolerance * current_sheet
        remainder[turn_count] = inductance / (current_sheet - correction) - 1.0
    # Second order in the pitch: twice the turns leave a quarter of the difference.
    assert_allclose(remainder[80] / remainder[40], 0.25, rtol=0.1)


# The magnetic energy.


def test_energy_of_two_coils() -> None:
    # W = L1 I1^2 / 2 + L2 I2^2 / 2 + M I1 I2 (J. D. Jackson, Classical
    # Electrodynamics, 3rd ed., Eq. (5.152)). With L1 = 2 H, L2 = 3 H, M = 0.5 H,
    # I1 = 10 A and I2 = -4 A: 100 + 24 - 20 = 104 J.
    inductance_matrix = [[2.0, 0.5], [0.5, 3.0]]
    assert_allclose(coil_set_magnetic_energy(inductance_matrix, [10.0, -4.0]), 104.0, rtol=1e-14)
    # With I2 = 4 A the mutual term changes sign, 100 + 24 + 20 = 144 J: currents of
    # opposite sign in coils that link each other store less energy.
    assert_allclose(coil_set_magnetic_energy(inductance_matrix, [10.0, 4.0]), 144.0, rtol=1e-14)


def test_energy_of_one_coil_is_half_its_inductance_times_its_squared_current() -> None:
    assert_allclose(coil_set_magnetic_energy([[1.6e-3]], [12.5e6]), 1.25e11, rtol=1e-14)


def test_energy_is_quadratic_in_the_currents_and_positive() -> None:
    matrix = curve_inductance_matrix(TWO_COILS, 32, CONDUCTOR_RADIUS)
    coil_currents = np.array([3.0e5, -1.7e5])
    energy = float(coil_set_magnetic_energy(matrix, coil_currents))
    assert energy > 0.0
    assert_allclose(
        coil_set_magnetic_energy(matrix, -2.5 * coil_currents), 6.25 * energy, rtol=1e-13
    )
    assert_allclose(coil_set_magnetic_energy(matrix, np.zeros(2)), 0.0, atol=0.0)


def test_energy_of_equal_currents_is_that_of_the_summed_matrix() -> None:
    # With the same current in every coil the energy is that of one circuit whose
    # inductance is the sum of all entries, which is the `coil_set_inductance` of the
    # plant, and `stored_magnetic_energy` gives it.
    matrix = curve_inductance_matrix(TWO_COILS, 32, CONDUCTOR_RADIUS)
    coil_current = 3.0e5
    assert_allclose(
        coil_set_magnetic_energy(matrix, np.full(2, coil_current)),
        stored_magnetic_energy(coil_current, jnp.sum(matrix)),
        rtol=1e-13,
    )


# Differentiation and compilation.

ENTRY_WEIGHTS: FloatArray = np.array([[1.0, -3.0], [0.0, 2.0]])


def weighted_inductance(coil_set_coefficients: jax.Array, conductor_radius: jax.Array) -> jax.Array:
    """Weighted sum of the entries of the inductance matrix of a coil set."""
    matrix = curve_inductance_matrix(coil_set_coefficients, 16, conductor_radius)
    return jnp.sum(ENTRY_WEIGHTS * matrix)


def test_gradient_matches_a_finite_difference() -> None:
    coefficients = jnp.asarray(TWO_COILS)
    conductor_radius = jnp.asarray(CONDUCTOR_RADIUS)
    coefficient_gradient, radius_gradient = jax.grad(weighted_inductance, argnums=(0, 1))(
        coefficients, conductor_radius
    )
    step = 1e-6
    for coil, row, column in [(0, 0, 1), (0, 2, 0), (1, 1, 1), (1, 4, 2)]:
        offset = jnp.zeros_like(coefficients).at[coil, row, column].set(step)
        finite_difference = (
            weighted_inductance(coefficients + offset, conductor_radius)
            - weighted_inductance(coefficients - offset, conductor_radius)
        ) / (2.0 * step)
        assert_allclose(
            coefficient_gradient[coil, row, column],
            finite_difference,
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(coefficient_gradient))),
        )
    radius_step = 1e-7
    radius_difference = (
        weighted_inductance(coefficients, conductor_radius + radius_step)
        - weighted_inductance(coefficients, conductor_radius - radius_step)
    ) / (2.0 * radius_step)
    assert_allclose(radius_gradient, radius_difference, rtol=1e-6)


def test_gradient_of_the_energy_with_respect_to_the_currents_is_the_flux() -> None:
    # dW / dI_i is the flux through coil i, the sum over j of L_ij I_j.
    matrix = curve_inductance_matrix(TWO_COILS, 16, CONDUCTOR_RADIUS)
    coil_currents = jnp.asarray([3.0e5, -1.7e5])
    flux = jax.grad(coil_set_magnetic_energy, argnums=1)(matrix, coil_currents)
    assert_allclose(flux, np.asarray(matrix) @ np.asarray(coil_currents), rtol=1e-12)


def test_functions_compile() -> None:
    point_count = 12
    compiled_round = jax.jit(
        lambda coefficients, radius: curve_inductance_matrix(coefficients, point_count, radius)
    )
    compiled_pack = jax.jit(
        lambda coefficients, width, ratio: winding_pack_inductance_matrix(
            coefficients, point_count, width, ratio
        )
    )
    assert_allclose(
        compiled_round(TWO_COILS, CONDUCTOR_RADIUS),
        curve_inductance_matrix(TWO_COILS, point_count, CONDUCTOR_RADIUS),
        rtol=1e-12,
    )
    assert_allclose(
        compiled_pack(TWO_COILS, PACK_WIDTH, PACK_RATIO),
        winding_pack_inductance_matrix(TWO_COILS, point_count, PACK_WIDTH, PACK_RATIO),
        rtol=1e-12,
    )
    matrix = curve_inductance_matrix(TWO_COILS, point_count, CONDUCTOR_RADIUS)
    assert_allclose(
        jax.jit(coil_set_magnetic_energy)(matrix, np.array([1.0, 2.0])),
        coil_set_magnetic_energy(matrix, [1.0, 2.0]),
        rtol=1e-12,
    )


def test_results_are_float64() -> None:
    integer_circles = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 3], [0, 2, 0], [2, 0, 0]]]
    assert curve_inductance_matrix(integer_circles, 4, 1).dtype == jnp.float64
    assert winding_pack_inductance_matrix(integer_circles, 4, 1, 2).dtype == jnp.float64
    energy = coil_set_magnetic_energy([[2, 1], [1, 3]], [1, 2])
    assert isinstance(energy, jax.Array)
    assert energy.dtype == jnp.float64
    assert energy.shape == ()


# Arguments outside the domain.


@pytest.mark.parametrize("conductor_radius", [0.0, -0.05])
def test_conductor_radius_that_is_not_positive_gives_nan_self_inductances(
    conductor_radius: float,
) -> None:
    matrix = np.asarray(curve_inductance_matrix(TWO_COILS, 8, conductor_radius))
    assert np.all(np.isnan(np.diag(matrix)))
    assert_allclose(
        matrix[0, 1], curve_inductance_matrix(TWO_COILS, 8, CONDUCTOR_RADIUS)[0, 1], rtol=1e-13
    )


@pytest.mark.parametrize(("width", "ratio"), [(0.0, 1.5), (-0.06, 1.5), (0.06, 0.0), (0.06, -1.5)])
def test_winding_pack_that_is_not_positive_gives_nan_self_inductances(
    width: float, ratio: float
) -> None:
    matrix = np.asarray(winding_pack_inductance_matrix(TWO_COILS, 8, width, ratio))
    assert np.all(np.isnan(np.diag(matrix)))
    assert np.isfinite(matrix[0, 1])


def test_coils_that_touch_have_no_finite_mutual_inductance() -> None:
    # Two coils on the same centre line: the distance between them is zero at every
    # point of the grid.
    matrix = np.asarray(
        curve_inductance_matrix(np.stack([GENERAL_CURVE, GENERAL_CURVE]), 8, CONDUCTOR_RADIUS)
    )
    assert not np.isfinite(matrix[0, 1])
    assert not np.isfinite(matrix[1, 0])
    assert np.all(np.isfinite(np.diag(matrix)))


def test_energy_of_coils_that_touch_passes_no_derivative_on() -> None:
    # Two coils on one centre line have a mutual inductance that is not finite, and so is
    # the energy of the set. Its derivative with respect to a current would be a flux
    # that is not finite either, and reverse mode would carry the product of it with zero
    # to every other result that the currents enter. The energy passes none on: beside
    # it, the entries of the matrix keep their derivative with respect to the currents,
    # which is zero.
    coefficients = np.stack([GENERAL_CURVE, GENERAL_CURVE, OTHER_CURVE])

    def matrix_and_energy(coil_currents: jax.Array) -> jax.Array:
        matrix = curve_inductance_matrix(coefficients, 8, CONDUCTOR_RADIUS)
        return jnp.concatenate(
            [matrix.ravel(), coil_set_magnetic_energy(matrix, coil_currents)[None]]
        )

    coil_currents = jnp.asarray([3.0e5, -1.7e5, 2.0e5])
    values = np.asarray(matrix_and_energy(coil_currents))
    by_currents = np.asarray(jax.jacrev(matrix_and_energy)(coil_currents))

    assert not np.isfinite(values[-1])
    assert_allclose(by_currents, np.zeros((10, 3)), atol=0.0)


@pytest.mark.parametrize("current", [np.nan, np.inf, -np.inf])
def test_energy_of_a_current_that_is_not_finite_passes_no_derivative_on(current: float) -> None:
    matrix = curve_inductance_matrix(TWO_COILS, 8, CONDUCTOR_RADIUS)

    energy, (by_matrix, by_currents) = jax.value_and_grad(coil_set_magnetic_energy, argnums=(0, 1))(
        matrix, jnp.asarray([3.0e5, current])
    )

    assert not np.isfinite(energy)
    assert_allclose(by_matrix, np.zeros((2, 2)), atol=0.0)
    assert_allclose(by_currents, np.zeros(2), atol=0.0)


def central_difference(
    entry: Callable[[jax.Array], jax.Array], coefficients: FloatArray, index: tuple[int, int, int]
) -> float:
    """Central difference of a function of a coil set in one of its coefficients."""
    offset = np.zeros_like(coefficients)
    offset[index] = 1e-6
    return float(
        (entry(jnp.asarray(coefficients + offset)) - entry(jnp.asarray(coefficients - offset)))
        / 2e-6
    )


def test_coils_that_touch_leave_the_derivatives_of_the_other_entries() -> None:
    # The first two coils are on one centre line, so their mutual inductance is not finite.
    # The self-inductance of the third coil and its mutual inductance with the first are.
    # Neither depends on the second coil, and their derivatives in the other two are
    # compared with central differences.
    coefficients = np.stack([GENERAL_CURVE, GENERAL_CURVE, OTHER_CURVE])

    def finite_entries(coil_set_coefficients: jax.Array) -> jax.Array:
        matrix = curve_inductance_matrix(coil_set_coefficients, 16, CONDUCTOR_RADIUS)
        return matrix[2, 2] + 0.5 * matrix[0, 2]

    gradient = np.asarray(jax.grad(finite_entries)(jnp.asarray(coefficients)))

    assert_allclose(gradient[1], np.zeros_like(GENERAL_CURVE), atol=0.0)
    for index in [(0, 0, 1), (0, 2, 0), (2, 1, 1), (2, 4, 2)]:
        assert_allclose(
            gradient[index],
            central_difference(finite_entries, coefficients, index),
            rtol=1e-6,
            atol=1e-6 * np.abs(gradient).max(),
        )


@pytest.mark.parametrize("conductor_radius", [0.0, -0.05])
def test_conductor_radius_that_is_not_positive_leaves_the_derivatives_of_a_mutual_inductance(
    conductor_radius: float,
) -> None:
    # A mutual inductance does not depend on the radius of the conductors, so its
    # derivative with respect to it is zero, and those in the coefficients are compared
    # with central differences.
    def mutual_inductance(coil_set_coefficients: jax.Array, radius: ArrayLike) -> jax.Array:
        return curve_inductance_matrix(coil_set_coefficients, 8, radius)[0, 1]

    by_coefficients, by_radius = jax.grad(mutual_inductance, argnums=(0, 1))(
        jnp.asarray(TWO_COILS), jnp.asarray(conductor_radius)
    )

    assert_allclose(by_radius, 0.0, atol=0.0)
    for index in [(0, 0, 1), (0, 2, 0), (1, 1, 1), (1, 4, 2)]:
        assert_allclose(
            by_coefficients[index],
            central_difference(
                lambda coefficients: mutual_inductance(coefficients, conductor_radius),
                TWO_COILS,
                index,
            ),
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(by_coefficients))),
        )


@pytest.mark.parametrize(("width", "ratio"), [(0.0, 1.5), (-0.06, 1.5), (0.06, 0.0), (0.06, -1.5)])
def test_winding_pack_that_is_not_positive_leaves_the_derivatives_of_a_mutual_inductance(
    width: float, ratio: float
) -> None:
    # As for a round conductor: no mutual inductance depends on the cross-section.
    def mutual_inductance(
        coil_set_coefficients: jax.Array, pack_width: ArrayLike, pack_ratio: ArrayLike
    ) -> jax.Array:
        matrix = winding_pack_inductance_matrix(coil_set_coefficients, 8, pack_width, pack_ratio)
        return matrix[0, 1]

    by_coefficients, by_width, by_ratio = jax.grad(mutual_inductance, argnums=(0, 1, 2))(
        jnp.asarray(TWO_COILS), jnp.asarray(width), jnp.asarray(ratio)
    )

    assert_allclose([by_width, by_ratio], 0.0, atol=0.0)
    for index in [(0, 0, 1), (1, 4, 2)]:
        assert_allclose(
            by_coefficients[index],
            central_difference(
                lambda coefficients: mutual_inductance(coefficients, width, ratio),
                TWO_COILS,
                index,
            ),
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(by_coefficients))),
        )


@pytest.mark.parametrize("point_count", [0, -2])
def test_no_points_give_nan(point_count: int) -> None:
    matrix = np.asarray(curve_inductance_matrix(TWO_COILS, point_count, CONDUCTOR_RADIUS))
    assert matrix.shape == (2, 2)
    assert np.all(np.isnan(matrix))


def test_no_coils_give_an_empty_matrix() -> None:
    no_coils = np.zeros((0, 5, 3))
    assert curve_inductance_matrix(no_coils, 8, CONDUCTOR_RADIUS).shape == (0, 0)
    assert winding_pack_inductance_matrix(no_coils, 8, PACK_WIDTH, PACK_RATIO).shape == (0, 0)
    assert_allclose(coil_set_magnetic_energy(np.zeros((0, 0)), np.zeros(0)), 0.0, atol=0.0)


@pytest.mark.parametrize(
    ("matrix_shape", "currents_shape", "wrong_argument"),
    [
        ((2, 3), (2,), "inductance_matrix"),
        ((2,), (2,), "inductance_matrix"),
        ((2, 2, 2), (2,), "inductance_matrix"),
        ((2, 2), (3,), "coil_currents"),
        ((2, 2), (), "coil_currents"),
        ((2, 2), (2, 1), "coil_currents"),
        # A length of one must not be stretched to the number of coils.
        ((1, 3), (3,), "inductance_matrix"),
        ((3, 1), (3,), "inductance_matrix"),
        ((1, 1), (3,), "coil_currents"),
        ((3, 3), (1,), "coil_currents"),
    ],
)
def test_energy_of_shapes_that_do_not_match_raises(
    matrix_shape: tuple[int, ...], currents_shape: tuple[int, ...], wrong_argument: str
) -> None:
    with pytest.raises(ValueError, match=f"{wrong_argument} must have shape"):
        coil_set_magnetic_energy(np.ones(matrix_shape), np.ones(currents_shape))


@pytest.mark.parametrize("wrong_shape", [(3,), (5, 3), (2, 5, 2), (1, 2, 5, 3)])
def test_wrong_shapes_raise(wrong_shape: tuple[int, ...]) -> None:
    wrong = np.ones(wrong_shape)
    with pytest.raises(ValueError, match=r"coil_set_coefficients must have shape \(C, M, 3\)"):
        curve_inductance_matrix(wrong, 4, 0.1)
    with pytest.raises(ValueError, match=r"coil_set_coefficients must have shape \(C, M, 3\)"):
        winding_pack_inductance_matrix(wrong, 4, 0.1, 1.0)


# Comparison with SIMSOPT 1.11.1. The expected values are copied from the output of
# validation/simsopt_inductance.py, the script of section 6.1 of docs/validation.md,
# where the tolerances were fixed before the script was run: the mutual inductance of
# GENERAL_CURVE and OTHER_CURVE summed over 64 points of each, and the self-inductance of
# GENERAL_CURVE, summed by SIMSOPT over 4096 points, with a round conductor of radius
# 0.05 m and with a rectangular one of 0.06 m by 0.04 m.

SIMSOPT_MUTUAL_INDUCTANCE = 1.1794252206908533e-07
SIMSOPT_ROUND_SELF_INDUCTANCE = 6.226854293229241e-06
SIMSOPT_RECTANGULAR_SELF_INDUCTANCE = 7.2249349306845715e-06


def test_mutual_inductance_matches_simsopt() -> None:
    matrix = curve_inductance_matrix(TWO_COILS, 64, CONDUCTOR_RADIUS)
    assert_allclose(matrix[0, 1], SIMSOPT_MUTUAL_INDUCTANCE, rtol=1e-8)


def test_self_inductance_of_a_round_conductor_matches_simsopt() -> None:
    matrix = curve_inductance_matrix(GENERAL_CURVE[None], 256, CONDUCTOR_RADIUS)
    assert_allclose(matrix[0, 0], SIMSOPT_ROUND_SELF_INDUCTANCE, rtol=1e-5)


def test_self_inductance_of_a_rectangular_conductor_matches_simsopt() -> None:
    matrix = winding_pack_inductance_matrix(GENERAL_CURVE[None], 256, PACK_WIDTH, PACK_RATIO)
    assert_allclose(matrix[0, 0], SIMSOPT_RECTANGULAR_SELF_INDUCTANCE, rtol=1e-5)
