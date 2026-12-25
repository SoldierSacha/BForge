"""Tests of the self-field of a coil and of the force per length on it.

The self-field is the regularized Biot-Savart integral of S. Hurwitz, M. Landreman
and T. M. Antonsen, arXiv:2310.09313, Eq. (17), which the code evaluates in the form
of Eq. (26). Expected values come from closed forms that are stated beside each test,
or from Eq. (17) integrated here by adaptive quadrature, never from the code under
test.

Of the invariants CLAUDE.md lists, these apply and are tested: linearity in
``coil_current`` (the self-force is quadratic in it, the force between two coils
linear in each current), symmetry (rotation, translation, scaling, reversal of the
direction of the curve, and the equal and opposite forces of two coils on each
other) and the far-field limit of the force between two coils. Zero divergence does
not apply: the self-field is known only on the centre line of the coil. The
far-field limit does not apply to the self-field, which is evaluated on the coil.

A check of the self-force that does not rest on arXiv:2310.09313, against a bundle of
filaments that fills the conductor, is in ``tests/test_winding_pack.py``, with the
bundle it shares with the tests of the rectangular conductor. It is a consistency
check: its tolerance was set after the result was known.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.special import ellipe, ellipk

from bforge import (
    MU_0,
    curve_curvature,
    curve_filament_vertices,
    curve_force_per_length,
    curve_position,
    curve_self_force_per_length,
    curve_self_magnetic_field,
    curve_tangent,
    filament_magnetic_field,
)

FloatArray = NDArray[np.float64]

# A proper rotation: 0.7 rad about z, then 1.1 rad about x.
ROTATION: FloatArray = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
TRANSLATION: FloatArray = np.array([0.4, -1.3, 2.2])

# A non-planar curve of order 2 with no symmetry, about 1.6 m by 1 m, whose speed
# varies by a factor of about two along it.
GENERAL_CURVE: FloatArray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.6, 0.0, 0.0],
        [0.1, 0.0, 0.25],
        [0.0, 0.05, 0.3],
    ]
)
# A second curve of the same kind, displaced and tilted so that the two do not touch.
OTHER_CURVE: FloatArray = (GENERAL_CURVE * np.array([0.8, 1.1, 0.9])) @ ROTATION.T + np.array(
    [[0.3, 0.2, 2.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
)

COIL_RADIUS = 2.0
CONDUCTOR_RADIUS = 0.05
COIL_CURRENT = 3.0e5


def circle_coefficients(coil_radius: float, height: float = 0.0) -> FloatArray:
    """Coefficients of a circle about the z axis, counter-clockwise seen from +z."""
    return np.array([[0.0, 0.0, height], [0.0, coil_radius, 0.0], [coil_radius, 0.0, 0.0]])


def outward_unit_vectors(point_count: int) -> FloatArray:
    """Unit vectors away from the z axis at the points of the circle of radius COIL_RADIUS."""
    position = np.asarray(curve_position(circle_coefficients(COIL_RADIUS), point_count))
    outward: FloatArray = position / COIL_RADIUS
    return outward


def curve_derivative_at(
    curve_coefficients: FloatArray, curve_parameter: float, derivative_order: int
) -> FloatArray:
    """Differentiate the Fourier series of a curve at one value of its parameter."""
    row = np.arange(curve_coefficients.shape[0])
    harmonic = (row + 1) // 2
    # A cosine is a sine a quarter turn ahead, and so is each derivative.
    phase = harmonic * curve_parameter + 0.5 * np.pi * (derivative_order + (row + 1) % 2)
    derivative: FloatArray = (harmonic**derivative_order * np.sin(phase)) @ curve_coefficients
    return derivative


def speed_on_grid(curve_coefficients: FloatArray, point_count: int) -> FloatArray:
    """Speed of a curve with respect to its parameter, on the uniform grid."""
    grid = 2.0 * np.pi * np.arange(point_count) / point_count
    speed: FloatArray = np.array(
        [np.linalg.norm(curve_derivative_at(curve_coefficients, angle, 1)) for angle in grid]
    )
    return speed


def total_force(
    force_per_length: jax.Array, curve_coefficients: FloatArray, point_count: int
) -> FloatArray:
    """Integrate a force per length along a curve, over the uniform grid."""
    speed = speed_on_grid(curve_coefficients, point_count)
    total: FloatArray = (
        2.0 * np.pi / point_count * np.sum(np.asarray(force_per_length) * speed[:, None], axis=0)
    )
    return total


def regularized_field_by_quadrature(
    curve_coefficients: FloatArray,
    curve_parameter: float,
    coil_current: float,
    conductor_radius: float,
) -> FloatArray:
    """Integrate Eq. (17) of arXiv:2310.09313 at one point by adaptive quadrature."""
    field_point = curve_derivative_at(curve_coefficients, curve_parameter, 0)
    regularization = conductor_radius**2 / np.sqrt(np.e)

    def integrand(source_offset: float, component: int) -> float:
        source_parameter = curve_parameter + source_offset
        separation = field_point - curve_derivative_at(curve_coefficients, source_parameter, 0)
        source_velocity = curve_derivative_at(curve_coefficients, source_parameter, 1)
        kernel = np.cross(source_velocity, separation)
        return float(kernel[component] / (separation @ separation + regularization) ** 1.5)

    # The integrand peaks within a few conductor radii of both ends of the interval.
    breakpoints = [1e-3, 1e-2, 1e-1, 2.0 * np.pi - 1e-1, 2.0 * np.pi - 1e-2, 2.0 * np.pi - 1e-3]
    integral = np.array(
        [
            quad(
                integrand,
                0.0,
                2.0 * np.pi,
                args=(component,),
                points=breakpoints,
                limit=1000,
                epsabs=0.0,
                epsrel=1e-11,
            )[0]
            for component in range(3)
        ]
    )
    field: FloatArray = MU_0 * coil_current / (4.0 * np.pi) * integral
    return field


def singularity_integral_error(conductor_radius_over_speed: float) -> float:
    """Error of Eq. (25) of arXiv:2310.09313, in units of mu_0 I kappa / (4 pi).

    Eq. (25) replaces the integral of the term of Eq. (24) by its limit for a small
    conductor radius, ``ln(8 |r'| / a) - 3/4``. This is the limit minus the integral.
    """
    offset = conductor_radius_over_speed**2 / (2.0 * np.sqrt(np.e))

    def integrand(angle: float) -> float:
        one_minus_cosine = 2.0 * np.sin(0.5 * angle) ** 2
        return float(one_minus_cosine / (2.0**1.5 * (one_minus_cosine + offset) ** 1.5))

    integral = 2.0 * quad(integrand, 0.0, np.pi, points=[1e-3, 1e-2, 1e-1], limit=1000)[0]
    return float(np.log(8.0 / conductor_radius_over_speed) - 0.75 - integral)


def coaxial_loop_force(
    first_radius: float, second_radius: float, separation: float, current_product: float
) -> float:
    """Attractive force between two coaxial circular loops with parallel currents.

    The mutual inductance of the loops is the double integral along the two circles
    of J. C. Maxwell, A Treatise on Electricity and Magnetism, vol. 2, 1st ed. (1873),
    Art. 701, times ``mu_0 / (4 pi)`` for SI units, written in complete elliptic
    integrals: ``M = mu_0 sqrt(R1 R2) [(2/k - k) K(k^2) - (2/k) E(k^2)]`` with
    ``k^2 = 4 R1 R2 / ((R1 + R2)^2 + d^2)``. The closed form that this edition prints
    beside the integral has another prefactor, sign and modulus, and is not this one.
    The force is ``-I1 I2 dM/dd``. With
    ``dK/dk = (E - (1 - k^2) K) / (k (1 - k^2))``, ``dE/dk = (E - K) / k`` and
    ``dk/dd = -k^3 d / (4 R1 R2)``, it is
    ``mu_0 I1 I2 d k / (4 sqrt(R1 R2)) [(2 - k^2) / (1 - k^2) E - 2 K]``.
    """
    modulus_squared = (
        4.0 * first_radius * second_radius / ((first_radius + second_radius) ** 2 + separation**2)
    )
    bracket = (2.0 - modulus_squared) / (1.0 - modulus_squared) * ellipe(
        modulus_squared
    ) - 2.0 * ellipk(modulus_squared)
    return float(
        MU_0
        * current_product
        * separation
        * np.sqrt(modulus_squared)
        / (4.0 * np.sqrt(first_radius * second_radius))
        * bracket
    )


def force_from_other_curve(
    curve_coefficients: FloatArray,
    point_count: int,
    coil_current: float,
    other_coefficients: FloatArray,
    other_point_count: int,
    other_current: float,
) -> jax.Array:
    """Force per length on a curve in the field of the polyline of another."""
    magnetic_field = filament_magnetic_field(
        curve_position(curve_coefficients, point_count),
        curve_filament_vertices(other_coefficients, other_point_count),
        other_current,
    )
    return curve_force_per_length(curve_coefficients, point_count, coil_current, magnetic_field)


# The self-field of a circle.


@pytest.mark.parametrize("point_count", [5, 16, 61])
@pytest.mark.parametrize("conductor_radius", [0.4, 0.05, 2.0e-4])
def test_self_field_of_a_circle(point_count: int, conductor_radius: float) -> None:
    # On a circle the integrand of Eq. (26) vanishes identically, and what is left is
    # mu_0 I / (4 pi R) (ln(8 R / a) - 3/4) along the axis: the field that gives the
    # force of Eq. (9). A counter-clockwise current gives a field along +z, as at the
    # centre of the loop.
    magnetic_field = curve_self_magnetic_field(
        circle_coefficients(COIL_RADIUS), point_count, COIL_CURRENT, conductor_radius
    )
    expected_strength = (
        MU_0
        * COIL_CURRENT
        / (4.0 * np.pi * COIL_RADIUS)
        * (np.log(8.0 * COIL_RADIUS / conductor_radius) - 0.75)
    )
    expected = np.tile([0.0, 0.0, expected_strength], (point_count, 1))
    assert_allclose(magnetic_field, expected, rtol=1e-12, atol=1e-12 * expected_strength)


def test_self_force_of_a_circle_is_the_hoop_force() -> None:
    # Eq. (9) of arXiv:2310.09313: mu_0 I^2 / (4 pi R) (ln(8 R / a) - 3/4), outward.
    # It also follows by virtual work from the self-inductance of Eq. (14),
    # L = mu_0 R (ln(8 R / a) - 7/4): the total outward force is
    # (I^2 / 2) dL/dR = (mu_0 I^2 / 2) (ln(8 R / a) - 3/4), over a length 2 pi R.
    point_count = 12
    force = curve_self_force_per_length(
        circle_coefficients(COIL_RADIUS), point_count, COIL_CURRENT, CONDUCTOR_RADIUS
    )
    expected_strength = (
        MU_0
        * COIL_CURRENT**2
        / (4.0 * np.pi * COIL_RADIUS)
        * (np.log(8.0 * COIL_RADIUS / CONDUCTOR_RADIUS) - 0.75)
    )
    outward = outward_unit_vectors(point_count)
    assert_allclose(force, expected_strength * outward, rtol=1e-12, atol=1e-12 * expected_strength)


# The self-field of a general curve.


def test_self_field_of_a_general_curve_matches_the_regularized_integral() -> None:
    # Eq. (26) differs from Eq. (17) by the error of Eq. (25), which is of the order
    # of (a / |r'|)^2 = 1e-4 times the logarithmic term here, and by the error of the
    # sum over the grid. For one coil at this ratio of the conductor radius to the
    # size of the coil, the paper reports 1% for that error with 12 Gauss-Legendre
    # points, and with slightly more on a uniform grid (its Fig. 9 and the text beside
    # it). The error falls about as the inverse square of the number of points, which
    # puts it near 1e-4 with 128, ten times below the tolerance.
    point_count = 128
    conductor_radius = 0.01
    magnetic_field = np.asarray(
        curve_self_magnetic_field(GENERAL_CURVE, point_count, COIL_CURRENT, conductor_radius)
    )
    for point in range(0, point_count, 16):
        expected = regularized_field_by_quadrature(
            GENERAL_CURVE, 2.0 * np.pi * point / point_count, COIL_CURRENT, conductor_radius
        )
        assert_allclose(
            magnetic_field[point], expected, rtol=1e-3, atol=1e-3 * np.linalg.norm(expected)
        )


def test_net_self_force_vanishes_to_the_error_of_the_analytic_term() -> None:
    # A coil exerts no net force on itself. Eq. (17) has this property exactly: the
    # integrand of the net force is r' x (r~' x (r - r~)) f(|r - r~|), of which one
    # part is odd under the exchange of the two points and the other is a total
    # derivative. Eq. (26) does not, on a curve whose speed |r'| varies, because it
    # replaces the integral of the subtracted term by its limit for a small conductor,
    # Eq. (25). That changes the field at each point by the error of Eq. (25) times
    # mu_0 I kappa / (4 pi), along the binormal, so the net force is at most
    # mu_0 I^2 / (4 pi) times the largest error times the integral of the curvature
    # over the length. The error grows with a / |r'|, so it is largest where the
    # speed is smallest.
    point_count = 256
    conductor_radius = 0.05
    force = curve_self_force_per_length(GENERAL_CURVE, point_count, COIL_CURRENT, conductor_radius)
    speed = speed_on_grid(GENERAL_CURVE, point_count)
    largest_error = abs(singularity_integral_error(conductor_radius / float(np.min(speed))))
    total_curvature = (
        2.0
        * np.pi
        / point_count
        * np.sum(np.asarray(curve_curvature(GENERAL_CURVE, point_count)) * speed)
    )
    force_bound = MU_0 * COIL_CURRENT**2 / (4.0 * np.pi) * largest_error * total_curvature
    net_force = total_force(force, GENERAL_CURVE, point_count)
    # The bound is three orders of magnitude below the force that the coil would
    # feel if the forces on its parts did not cancel.
    uncancelled_force = float(
        2.0 * np.pi / point_count * np.sum(np.linalg.norm(force, axis=-1) * speed)
    )
    assert force_bound < 1e-3 * uncancelled_force
    assert_allclose(net_force, np.zeros(3), atol=force_bound)


def test_error_of_the_analytic_term_is_second_order_in_the_conductor_radius() -> None:
    # The bound of the test above rests on this: the error of Eq. (25) is of the
    # order of (a / |r'|)^2, with a logarithm.
    assert 0.0 < singularity_integral_error(0.01) < 1e-4
    assert 0.0 < singularity_integral_error(0.1) < 1e-2
    assert singularity_integral_error(0.05) < singularity_integral_error(0.1)


# The force per length in a given field.


def test_force_per_length_in_a_uniform_field() -> None:
    # dF/dl = I e1 x B. On a counter-clockwise circle in a field along +z the tangent
    # is the azimuthal unit vector and the force is I B, outward.
    point_count = 8
    field_strength = 5.0
    force = curve_force_per_length(
        circle_coefficients(COIL_RADIUS),
        point_count,
        COIL_CURRENT,
        np.tile([0.0, 0.0, field_strength], (point_count, 1)),
    )
    outward = outward_unit_vectors(point_count)
    assert_allclose(
        force,
        COIL_CURRENT * field_strength * outward,
        rtol=1e-12,
        atol=1e-12 * COIL_CURRENT * field_strength,
    )


def test_one_field_vector_is_a_uniform_field_with_no_net_force() -> None:
    # A closed coil in a uniform field feels no net force: the integral of I dl x B
    # is I (closed integral of dl) x B = 0.
    point_count = 64
    force = curve_force_per_length(GENERAL_CURVE, point_count, COIL_CURRENT, [[0.3, -0.2, 0.9]])
    assert force.shape == (point_count, 3)
    typical_force = COIL_CURRENT * 1.0 * 8.0
    assert_allclose(
        total_force(force, GENERAL_CURVE, point_count), np.zeros(3), atol=1e-12 * typical_force
    )


def test_self_force_is_the_force_in_the_self_field() -> None:
    point_count = 32
    self_field = curve_self_magnetic_field(
        GENERAL_CURVE, point_count, COIL_CURRENT, CONDUCTOR_RADIUS
    )
    assert_allclose(
        curve_self_force_per_length(GENERAL_CURVE, point_count, COIL_CURRENT, CONDUCTOR_RADIUS),
        curve_force_per_length(GENERAL_CURVE, point_count, COIL_CURRENT, self_field),
        rtol=1e-14,
    )


def test_force_is_perpendicular_to_the_tangent() -> None:
    point_count = 32
    force = np.asarray(
        curve_self_force_per_length(GENERAL_CURVE, point_count, COIL_CURRENT, CONDUCTOR_RADIUS)
    )
    tangent = np.asarray(curve_tangent(GENERAL_CURVE, point_count))
    assert_allclose(
        np.sum(force * tangent, axis=-1),
        np.zeros(point_count),
        atol=1e-12 * np.max(np.linalg.norm(force, axis=-1)),
    )


# The force between two coils.


@pytest.mark.parametrize(
    ("second_radius", "separation", "second_current"),
    [(1.4, 0.8, 2.0e5), (2.0, 0.5, -1.0e5), (3.0, -1.5, 2.0e5)],
)
def test_force_between_two_coaxial_loops(
    second_radius: float, separation: float, second_current: float
) -> None:
    # The first loop is at z = 0 and the second at z = separation. Parallel currents
    # attract, so the force on the second loop is along -z when it is above the first
    # and the currents have the same sign.
    point_count = 16
    polyline_point_count = 2000
    force = force_from_other_curve(
        circle_coefficients(second_radius, separation),
        point_count,
        second_current,
        circle_coefficients(COIL_RADIUS),
        polyline_point_count,
        COIL_CURRENT,
    )
    axial_force = 2.0 * np.pi * second_radius * np.asarray(force)[:, 2]
    expected = -coaxial_loop_force(
        COIL_RADIUS, second_radius, separation, COIL_CURRENT * second_current
    )
    # A polyline of N segments lies inside its circle by up to R (pi / N)^2 / 2, which
    # is 1.2e-6 R here. At a distance of a quarter of R or more from the other loop
    # that changes the field by a few times 1e-6 of itself.
    assert_allclose(axial_force, np.full(point_count, expected), rtol=2e-5)
    # The radial forces on the points of the loop sum to zero.
    assert_allclose(
        np.sum(np.asarray(force)[:, :2], axis=0), np.zeros(2), atol=1e-9 * abs(expected)
    )


def test_force_between_two_distant_loops_is_that_of_two_dipoles() -> None:
    # Two coaxial magnetic dipoles m1 and m2 along the axis, a distance d apart,
    # attract with the force 3 mu_0 m1 m2 / (2 pi d^4). It is the gradient of
    # m2 . B1 (D. J. Griffiths, Introduction to Electrodynamics, 4th ed., Eq. (6.3))
    # in the field B1 = mu_0 m1 / (2 pi z^3) of the first on its axis (Eq. (5.88)).
    # A loop has the moment I pi R^2, and the next term of the force is smaller by
    # the order of (R / d)^2, which is 1e-4 here.
    second_radius = 1.5
    separation = 200.0
    second_current = 2.0e5
    point_count = 8
    force = force_from_other_curve(
        circle_coefficients(second_radius, separation),
        point_count,
        second_current,
        circle_coefficients(COIL_RADIUS),
        400,
        COIL_CURRENT,
    )
    axial_force = 2.0 * np.pi * second_radius * np.mean(np.asarray(force)[:, 2])
    first_moment = COIL_CURRENT * np.pi * COIL_RADIUS**2
    second_moment = second_current * np.pi * second_radius**2
    expected = -3.0 * MU_0 * first_moment * second_moment / (2.0 * np.pi * separation**4)
    assert_allclose(axial_force, expected, rtol=2e-3)


def test_two_coils_exert_equal_and_opposite_forces() -> None:
    # Each total force is summed over the grid of one curve in the field of the
    # polyline of the other. With N segments a polyline departs from its curve by a
    # fraction of the order of (pi / N)^2 / 2 = 3e-5 of its size, and the coils are
    # about one size apart.
    point_count = 400
    other_current = -1.7e5
    force_on_first = total_force(
        force_from_other_curve(
            GENERAL_CURVE, point_count, COIL_CURRENT, OTHER_CURVE, point_count, other_current
        ),
        GENERAL_CURVE,
        point_count,
    )
    force_on_second = total_force(
        force_from_other_curve(
            OTHER_CURVE, point_count, other_current, GENERAL_CURVE, point_count, COIL_CURRENT
        ),
        OTHER_CURVE,
        point_count,
    )
    assert np.linalg.norm(force_on_first) > 0.0
    assert_allclose(
        force_on_second, -force_on_first, rtol=0.0, atol=1e-3 * np.linalg.norm(force_on_first)
    )


def test_force_between_two_coils_is_linear_in_each_current() -> None:
    point_count = 24
    reference = force_from_other_curve(
        GENERAL_CURVE, point_count, COIL_CURRENT, OTHER_CURVE, 48, 1.0e5
    )
    scaled = force_from_other_curve(
        GENERAL_CURVE, point_count, -2.0 * COIL_CURRENT, OTHER_CURVE, 48, 3.0e5
    )
    assert_allclose(scaled, -6.0 * np.asarray(reference), rtol=1e-12)


# Invariants of the self-field and the self-force.


def test_self_field_is_linear_and_self_force_quadratic_in_the_current() -> None:
    point_count = 24
    arguments = (GENERAL_CURVE, point_count)
    assert_allclose(
        curve_self_magnetic_field(*arguments, -2.5 * COIL_CURRENT, CONDUCTOR_RADIUS),
        -2.5 * np.asarray(curve_self_magnetic_field(*arguments, COIL_CURRENT, CONDUCTOR_RADIUS)),
        rtol=1e-12,
    )
    # Reversing the current reverses the field and leaves the force unchanged.
    assert_allclose(
        curve_self_force_per_length(*arguments, -2.5 * COIL_CURRENT, CONDUCTOR_RADIUS),
        6.25 * np.asarray(curve_self_force_per_length(*arguments, COIL_CURRENT, CONDUCTOR_RADIUS)),
        rtol=1e-12,
    )


def test_self_field_and_self_force_turn_and_move_with_the_curve() -> None:
    point_count = 24
    moved_curve = GENERAL_CURVE @ ROTATION.T
    moved_curve[0] += TRANSLATION
    for function in (curve_self_magnetic_field, curve_self_force_per_length):
        original = np.asarray(function(GENERAL_CURVE, point_count, COIL_CURRENT, CONDUCTOR_RADIUS))
        moved = function(moved_curve, point_count, COIL_CURRENT, CONDUCTOR_RADIUS)
        assert_allclose(
            moved, original @ ROTATION.T, rtol=1e-9, atol=1e-9 * np.max(np.abs(original))
        )


def test_self_field_scales_inversely_with_the_size() -> None:
    # Scaling every length by a factor, the conductor radius included, divides the
    # field of a given current by that factor, and the force per length with it.
    point_count = 24
    scale = 7.5
    for function in (curve_self_magnetic_field, curve_self_force_per_length):
        original = np.asarray(function(GENERAL_CURVE, point_count, COIL_CURRENT, CONDUCTOR_RADIUS))
        scaled = function(
            scale * GENERAL_CURVE, point_count, COIL_CURRENT, scale * CONDUCTOR_RADIUS
        )
        assert_allclose(scaled, original / scale, rtol=1e-11)


def test_reversing_the_curve_reverses_the_field_and_keeps_the_force() -> None:
    # Negating the sine coefficients runs through the same points in the opposite
    # order: point j of the reversed curve is point N - j of the original.
    point_count = 24
    reversed_curve = GENERAL_CURVE.copy()
    reversed_curve[1::2] *= -1.0
    same_points = (-np.arange(point_count)) % point_count
    field = np.asarray(
        curve_self_magnetic_field(GENERAL_CURVE, point_count, COIL_CURRENT, CONDUCTOR_RADIUS)
    )
    force = np.asarray(
        curve_self_force_per_length(GENERAL_CURVE, point_count, COIL_CURRENT, CONDUCTOR_RADIUS)
    )
    assert_allclose(
        curve_self_magnetic_field(reversed_curve, point_count, COIL_CURRENT, CONDUCTOR_RADIUS),
        -field[same_points],
        rtol=1e-10,
        atol=1e-10 * np.max(np.abs(field)),
    )
    assert_allclose(
        curve_self_force_per_length(reversed_curve, point_count, COIL_CURRENT, CONDUCTOR_RADIUS),
        force[same_points],
        rtol=1e-10,
        atol=1e-10 * np.max(np.abs(force)),
    )


# Differentiation and compilation.


def squared_self_force(curve_coefficients: jax.Array, conductor_radius: jax.Array) -> jax.Array:
    """Sum of the squared self-force per length over the points of a curve."""
    force = curve_self_force_per_length(curve_coefficients, 16, COIL_CURRENT, conductor_radius)
    return jnp.sum(force**2)


def test_gradient_matches_a_finite_difference() -> None:
    coefficients = jnp.asarray(GENERAL_CURVE)
    conductor_radius = jnp.asarray(CONDUCTOR_RADIUS)
    coefficient_gradient, radius_gradient = jax.grad(squared_self_force, argnums=(0, 1))(
        coefficients, conductor_radius
    )
    step = 1e-6
    for row, column in [(0, 1), (1, 1), (2, 0), (4, 2)]:
        offset = jnp.zeros_like(coefficients).at[row, column].set(step)
        finite_difference = (
            squared_self_force(coefficients + offset, conductor_radius)
            - squared_self_force(coefficients - offset, conductor_radius)
        ) / (2.0 * step)
        assert_allclose(
            coefficient_gradient[row, column],
            finite_difference,
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(coefficient_gradient))),
        )
    radius_step = 1e-7
    radius_difference = (
        squared_self_force(coefficients, conductor_radius + radius_step)
        - squared_self_force(coefficients, conductor_radius - radius_step)
    ) / (2.0 * radius_step)
    assert_allclose(radius_gradient, radius_difference, rtol=1e-6)


def test_field_and_gradient_are_finite_where_the_curve_is_straight() -> None:
    # The curve (cos(phi), sin(phi) + sin(3 phi) / 9, 0) has r'' = 0 at phi = pi / 2,
    # which is point 2 of a grid of 8. Its curvature is zero there and its binormal
    # undefined, but kappa e3 = r' x r'' / |r'|^3 is zero.
    straight_point_curve = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0 / 9.0, 0.0],
        ]
    )
    assert_allclose(curve_curvature(straight_point_curve, 8)[2], 0.0, atol=1e-14)

    def field_at_the_straight_point(curve_coefficients: jax.Array) -> jax.Array:
        return curve_self_magnetic_field(curve_coefficients, 8, COIL_CURRENT, CONDUCTOR_RADIUS)[
            2, 2
        ]

    assert np.isfinite(field_at_the_straight_point(straight_point_curve))
    assert np.all(np.isfinite(jax.grad(field_at_the_straight_point)(straight_point_curve)))


def test_functions_compile() -> None:
    point_count = 12
    compiled_field = jax.jit(
        lambda coefficients, current, radius: curve_self_magnetic_field(
            coefficients, point_count, current, radius
        )
    )
    assert_allclose(
        compiled_field(GENERAL_CURVE, COIL_CURRENT, CONDUCTOR_RADIUS),
        curve_self_magnetic_field(GENERAL_CURVE, point_count, COIL_CURRENT, CONDUCTOR_RADIUS),
        rtol=1e-12,
    )


def test_results_are_float64() -> None:
    integer_circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    assert curve_self_magnetic_field(integer_circle, 4, 1, 0.1).dtype == jnp.float64
    assert curve_self_force_per_length(integer_circle, 4, 1, 0.1).dtype == jnp.float64
    assert curve_force_per_length(integer_circle, 4, 1, [[0, 0, 1]]).dtype == jnp.float64


# Arguments outside the domain.


@pytest.mark.parametrize("conductor_radius", [0.0, -0.05])
def test_conductor_radius_that_is_not_positive_gives_nan(conductor_radius: float) -> None:
    for function in (curve_self_magnetic_field, curve_self_force_per_length):
        result = function(GENERAL_CURVE, 8, COIL_CURRENT, conductor_radius)
        assert result.shape == (8, 3)
        assert np.all(np.isnan(result))


def test_curve_that_is_a_single_point_gives_nan() -> None:
    result = curve_self_magnetic_field(np.zeros((3, 3)), 4, COIL_CURRENT, CONDUCTOR_RADIUS)
    assert np.all(np.isnan(result))


@pytest.mark.parametrize("point_count", [0, -2])
def test_no_points_give_empty_results(point_count: int) -> None:
    assert curve_self_magnetic_field(GENERAL_CURVE, point_count, 1.0, 0.1).shape == (0, 3)
    assert curve_self_force_per_length(GENERAL_CURVE, point_count, 1.0, 0.1).shape == (0, 3)
    no_field = np.zeros((0, 3))
    assert curve_force_per_length(GENERAL_CURVE, point_count, 1.0, no_field).shape == (0, 3)


def test_nan_in_the_field_stays_at_its_point() -> None:
    magnetic_field = np.ones((6, 3))
    magnetic_field[4] = np.nan
    force = np.asarray(curve_force_per_length(GENERAL_CURVE, 6, COIL_CURRENT, magnetic_field))
    assert np.all(np.isnan(force[4]))
    assert np.all(np.isfinite(np.delete(force, 4, axis=0)))


@pytest.mark.parametrize("wrong_shape", [(3,), (4, 2), (2, 3, 3)])
def test_wrong_shapes_raise(wrong_shape: tuple[int, ...]) -> None:
    wrong = np.ones(wrong_shape)
    with pytest.raises(ValueError, match="curve_coefficients must have shape"):
        curve_self_magnetic_field(wrong, 4, 1.0, 0.1)
    with pytest.raises(ValueError, match="curve_coefficients must have shape"):
        curve_self_force_per_length(wrong, 4, 1.0, 0.1)
    with pytest.raises(ValueError, match="curve_coefficients must have shape"):
        curve_force_per_length(wrong, 4, 1.0, np.ones((4, 3)))
    with pytest.raises(ValueError, match="magnetic_field must have shape"):
        curve_force_per_length(GENERAL_CURVE, 4, 1.0, wrong)


@pytest.mark.parametrize(("point_count", "wrong_shape"), [(8, (5, 3)), (1, (5, 3)), (8, (8, 2))])
def test_field_that_is_not_one_for_each_point_raises(
    point_count: int, wrong_shape: tuple[int, ...]
) -> None:
    # Item 7 of issue 118: five fields for eight points raised a TypeError of JAX, and
    # five fields for one point gave five forces.
    with pytest.raises(ValueError, match="magnetic_field must have shape"):
        curve_force_per_length(GENERAL_CURVE, point_count, 1.0, np.ones(wrong_shape))


def test_uniform_field_is_the_same_field_at_each_point() -> None:
    uniform = np.array([[0.3, -0.2, 0.5]])
    assert_allclose(
        curve_force_per_length(GENERAL_CURVE, 8, 1.0e5, uniform),
        curve_force_per_length(GENERAL_CURVE, 8, 1.0e5, np.tile(uniform, (8, 1))),
        rtol=1e-15,
    )


# Comparison with SIMSOPT 1.11.1. The expected values are copied from the output of
# validation/simsopt_coil_force.py, the script of section 4 of docs/validation.md, where
# the tolerances were fixed before the script was run. They are at points 0, 8, ..., 56
# of 64 on GENERAL_CURVE, with 300 kA in a conductor of radius 0.05 m, and OTHER_CURVE
# carries -170 kA.

SIMSOPT_SELF_FIELD: FloatArray = np.array(
    [
        [-0.07222989614681144, -0.04334317939997799, 0.1274571103277926],
        [-0.05027353049487858, -0.0153294619133224, 0.10174454240909919],
        [-0.00745643388121219, 0.03547287769337654, 0.06446819680945784],
        [0.00905863470531761, 0.0742172337307609, 0.08954766910610777],
        [0.07147251774917839, 0.07155194037951754, 0.11476454151365358],
        [0.04312871796730218, 0.02462285409815932, 0.07942448534738712],
        [0.01977662813900993, -0.04604459364181014, 0.08318609454660206],
        [0.00082463929374218, -0.05136792075718871, 0.07885524195495346],
    ]
)
SIMSOPT_SELF_FORCE: FloatArray = np.array(
    [
        [39390.14972958672, -16272.415327284876, 16788.77076273506],
        [11128.39063346914, 30751.584805042294, 10131.931497306918],
        [2848.2294136400606, 19233.579300448077, -10253.625889104216],
        [-20934.02077342455, 22596.007630415843, -16609.91902342209],
        [-39763.05899039778, 3376.5337790613025, 22658.291154281695],
        [-9776.485981720161, -22936.989349551844, 12419.613983112735],
        [-4645.941818019196, -25497.429464841854, -13008.637090453733],
        [18721.52956770695, -17582.84022659695, -11649.605398350102],
    ]
)
SIMSOPT_FORCE_FROM_OTHER_COIL: FloatArray = np.array(
    [
        [416.9824254656709, 521.1170926439246, -1209.0271554741175],
        [-947.1013736970004, -1869.9348883978996, -106.21210837347566],
        [-6.287978979163151, -1418.7341698105279, 22.6367243249872],
        [479.4844421881042, -1015.5354903749316, -123.43960311795797],
        [918.7963745265945, -349.426219329239, -1066.3709884691152],
        [-333.6011277791953, 538.2945720532703, -1353.1463180712392],
        [-325.930644974542, 24.589879102854475, -912.6058059287172],
        [387.3817595572089, 162.59899670069353, -949.1786389944427],
    ]
)
SIMSOPT_POINT_COUNT = 64
SIMSOPT_OTHER_CURRENT = -1.7e5


def largest_relative_difference(computed: jax.Array, reference: FloatArray) -> float:
    """Largest difference at a compared point over the largest reference magnitude."""
    difference = np.linalg.norm(np.asarray(computed)[::8] - reference, axis=-1)
    return float(np.max(difference) / np.max(np.linalg.norm(reference, axis=-1)))


def test_self_field_matches_simsopt() -> None:
    self_field = curve_self_magnetic_field(
        GENERAL_CURVE, SIMSOPT_POINT_COUNT, COIL_CURRENT, CONDUCTOR_RADIUS
    )
    assert largest_relative_difference(self_field, SIMSOPT_SELF_FIELD) < 1e-8


def test_self_force_matches_simsopt() -> None:
    self_force = curve_self_force_per_length(
        GENERAL_CURVE, SIMSOPT_POINT_COUNT, COIL_CURRENT, CONDUCTOR_RADIUS
    )
    assert largest_relative_difference(self_force, SIMSOPT_SELF_FORCE) < 1e-8


def test_force_from_another_coil_matches_simsopt() -> None:
    force = force_from_other_curve(
        GENERAL_CURVE, SIMSOPT_POINT_COUNT, COIL_CURRENT, OTHER_CURVE, 2000, SIMSOPT_OTHER_CURRENT
    )
    assert largest_relative_difference(force, SIMSOPT_FORCE_FROM_OTHER_COIL) < 1e-5
