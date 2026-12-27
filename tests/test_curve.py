"""Tests of closed curves given by Fourier coefficients.

Expected values come from closed forms that are derived beside each test from the
definitions of the tangent, the curvature and the torsion in S. Hurwitz, M. Landreman
and T. M. Antonsen, arXiv:2310.09313, Eqs. (1a), (3a) and (3b), and of the length in
C. Zhu et al., Nucl. Fusion 58, 016008 (2018), Eq. (14). Those of the fit of a curve
to the vertices of a polyline come from the series through given points of S. G.
Johnson, "Notes on FFT-based differentiation", MIT Applied Mathematics (2011),
section 2, and from the curve that the vertices were taken from. Section 15.1 of
``docs/validation.md`` has the cases of the fit and their tolerances, which were
committed before the fit was written. Those of the variance of the speed come from
curves whose speed is known in closed form, with the variance as F. Wechsung et al.,
PNAS 119, e2202084119 (2022), Supporting Information, name it before their Eq. [4]:
that of the incremental arc length, here over the square of its mean.

Of the invariants CLAUDE.md lists, symmetry applies and is tested: translation,
rotation, reflection, scaling and reversal of the direction, and for the fit
translation, rotation, scaling, reversal of the direction and linearity in the
vertices. Zero divergence, linearity in ``coil_current`` and the far-field limit do
not apply, because these functions compute the geometry of a curve and no field. The
one test that involves a field checks the orientation of the curve through
`filament_magnetic_field`.
"""

from collections.abc import Callable
from fractions import Fraction
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray
from scipy.special import ellipe

from bforge import (
    MU_0,
    curve_curvature,
    curve_filament_vertices,
    curve_length,
    curve_position,
    curve_speed_variance,
    curve_tangent,
    curve_torsion,
    filament_curve_coefficients,
    filament_magnetic_field,
)
from bforge.curve import (
    _KEPT_BASIS_COUNT,
    _cross_product_rounding,
    _curve_derivative,
    _curve_derivative_rounding,
    _harmonic_basis,
    _kept_harmonic_basis,
)

FloatArray = NDArray[np.float64]
CurveFunction = Callable[[ArrayLike, int], jax.Array]

POINT_FUNCTIONS: list[CurveFunction] = [
    curve_position,
    curve_tangent,
    curve_curvature,
    curve_torsion,
    curve_filament_vertices,
]
ALL_FUNCTIONS: list[CurveFunction] = [*POINT_FUNCTIONS, curve_length, curve_speed_variance]

# A proper rotation: 0.7 rad about z, then 1.1 rad about x.
ROTATION: FloatArray = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])

# A non-planar curve of order 3 with no symmetry, whose curvature is nowhere zero.
GENERAL_CURVE: FloatArray = np.array(
    [
        [0.3, -0.2, 0.1],
        [0.1, 1.2, 0.2],
        [1.5, -0.1, 0.1],
        [0.05, 0.1, 0.3],
        [-0.1, 0.05, 0.2],
        [0.02, -0.03, 0.05],
        [0.04, 0.01, -0.06],
    ]
)
SADDLE_HEIGHT = 0.3
# r = (cos(phi), 0, 0) runs along a line and turns back at phi = 0 and pi.
TURNING_LINE: FloatArray = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
# Nine and ten points that lie on no curve of low order, in m, for the series through
# given points.
ODD_POINTS: FloatArray = np.array(
    [
        [1.9, 0.3, -0.4],
        [1.1, 1.4, 0.2],
        [-0.2, 1.8, 0.9],
        [-1.3, 0.7, -0.1],
        [-1.7, -0.6, -1.2],
        [-0.9, -1.5, 0.5],
        [0.4, -2.0, 1.6],
        [1.2, -1.1, -0.7],
        [2.0, -0.2, 0.8],
    ]
)
EVEN_POINTS: FloatArray = np.vstack([ODD_POINTS, [[1.5, 0.9, -1.9]]])


def closed(points: FloatArray) -> FloatArray:
    """Polyline through the points that ends at its first point."""
    return np.vstack([points, points[:1]])


def assert_close_over_the_largest(result: ArrayLike, expected: ArrayLike, tolerance: float) -> None:
    """Assert that the largest difference is within a fraction of the largest expected entry."""
    expected_entries = np.asarray(expected, dtype=np.float64)
    largest = float(np.max(np.abs(expected_entries)))
    assert_allclose(
        np.asarray(result, dtype=np.float64), expected_entries, rtol=0.0, atol=tolerance * largest
    )


def angles(point_count: int) -> FloatArray:
    """Curve parameter of each point of the uniform grid."""
    return 2.0 * np.pi * np.arange(point_count) / point_count


def circle(radius: float) -> FloatArray:
    """Circle in the plane z = 0, counter-clockwise seen from +z.

    Rows are the constant, the sine and the cosine of order 1, so that the curve is
    (R cos(phi), R sin(phi), 0).
    """
    return np.array([[0.0, 0.0, 0.0], [0.0, radius, 0.0], [radius, 0.0, 0.0]])


def ellipse(semi_axis_x: float, semi_axis_y: float) -> FloatArray:
    """Ellipse (a cos(phi), b sin(phi), 0)."""
    return np.array([[0.0, 0.0, 0.0], [0.0, semi_axis_y, 0.0], [semi_axis_x, 0.0, 0.0]])


def saddle(height: float) -> FloatArray:
    """The curve (cos(phi), sin(phi), h cos(2 phi))."""
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, height],
        ]
    )


def test_position_is_the_fourier_series_in_the_documented_row_order() -> None:
    # Zhu et al., Eq. (2), written out for order 2 with every coefficient different,
    # so that swapping the sine and cosine rows, or two orders, changes the result.
    coefficients = np.array(
        [
            [0.5, -1.0, 2.0],
            [0.1, 0.2, 0.3],
            [1.1, 1.2, 1.3],
            [-0.4, 0.5, -0.6],
            [0.7, -0.8, 0.9],
        ]
    )
    phi = angles(7)[:, None]
    expected = (
        coefficients[0]
        + coefficients[1] * np.sin(phi)
        + coefficients[2] * np.cos(phi)
        + coefficients[3] * np.sin(2.0 * phi)
        + coefficients[4] * np.cos(2.0 * phi)
    )
    assert_allclose(curve_position(coefficients, 7), expected, rtol=1e-13, atol=1e-15)


def test_even_number_of_rows_leaves_out_the_highest_cosine() -> None:
    coefficients = np.array([[0.5, -1.0, 2.0], [0.1, 0.2, 0.3], [1.1, 1.2, 1.3], [-0.4, 0.5, -0.6]])
    padded = np.vstack([coefficients, np.zeros((1, 3))])
    for curve_function in ALL_FUNCTIONS:
        assert_allclose(
            curve_function(coefficients, 9), curve_function(padded, 9), rtol=1e-15, atol=0.0
        )


def test_circle_matches_its_closed_forms() -> None:
    # r = (R cos, R sin, 0): the unit tangent is (-sin, cos, 0), the curvature of a
    # circle is 1/R, a plane curve has no torsion, and the circumference is 2 pi R.
    radius, point_count = 2.5, 12
    phi = angles(point_count)
    coefficients = circle(radius)
    zeros = np.zeros(point_count)
    assert_allclose(
        curve_position(coefficients, point_count),
        np.column_stack([radius * np.cos(phi), radius * np.sin(phi), zeros]),
        rtol=1e-14,
        atol=1e-15,
    )
    assert_allclose(
        curve_tangent(coefficients, point_count),
        np.column_stack([-np.sin(phi), np.cos(phi), zeros]),
        rtol=1e-14,
        atol=1e-15,
    )
    assert_allclose(curve_curvature(coefficients, point_count), 1.0 / radius, rtol=1e-14)
    assert_allclose(curve_torsion(coefficients, point_count), 0.0, rtol=0.0, atol=1e-15)
    assert_allclose(curve_length(coefficients, point_count), 2.0 * np.pi * radius, rtol=1e-14)


def test_ellipse_curvature_matches_closed_form() -> None:
    # For r = (a cos, b sin, 0): r' = (-a sin, b cos, 0) and r'' = (-a cos, -b sin, 0),
    # so |r' x r''| = a b and |r'|**2 = a**2 sin**2 + b**2 cos**2, and Eq. (3a) gives
    # kappa = a b / (a**2 sin**2 + b**2 cos**2)**1.5.
    semi_axis_x, semi_axis_y, point_count = 2.0, 0.5, 16
    phi = angles(point_count)
    expected = (
        semi_axis_x
        * semi_axis_y
        / (semi_axis_x**2 * np.sin(phi) ** 2 + semi_axis_y**2 * np.cos(phi) ** 2) ** 1.5
    )
    assert_allclose(
        curve_curvature(ellipse(semi_axis_x, semi_axis_y), point_count), expected, rtol=1e-13
    )


def test_ellipse_length_matches_the_complete_elliptic_integral() -> None:
    # The perimeter of an ellipse with semi-axes a > b is 4 a E(m) with the parameter
    # m = 1 - b**2 / a**2 (NIST DLMF 19.30.2 with 19.2.8). SciPy evaluates E.
    semi_axis_x, semi_axis_y = 2.0, 1.0
    expected = 4.0 * semi_axis_x * ellipe(1.0 - semi_axis_y**2 / semi_axis_x**2)
    coefficients = ellipse(semi_axis_x, semi_axis_y)
    assert_allclose(curve_length(coefficients, 64), expected, rtol=1e-13)
    # The sum converges geometrically in the number of points: each doubling at
    # least squares the error.
    errors = [
        abs(float(curve_length(coefficients, point_count)) / expected - 1.0)
        for point_count in (8, 16, 32)
    ]
    assert errors[0] < 2e-3
    assert errors[1] < errors[0] ** 1.5
    assert errors[2] < errors[1] ** 1.5


def test_total_curvature_of_a_convex_plane_curve_is_a_full_turn() -> None:
    # The tangent of a closed convex plane curve turns once, so the integral of the
    # curvature over the arc length is 2 pi (M. P. do Carmo, Differential Geometry of
    # Curves and Surfaces, Prentice-Hall (1976), section 5-7, Theorem 3, of Fenchel: the
    # total curvature of a simple closed curve is 2 pi where it is a plane convex curve,
    # and larger elsewhere). The arc length element is ds = |r'| dphi,
    # with |r'|**2 = a**2 sin**2 + b**2 cos**2 for the ellipse (a cos, b sin, 0), and
    # the sum over the uniform grid converges geometrically.
    semi_axis_x, semi_axis_y, point_count = 1.5, 0.8, 64
    phi = angles(point_count)
    speed = np.sqrt(semi_axis_x**2 * np.sin(phi) ** 2 + semi_axis_y**2 * np.cos(phi) ** 2)
    curvature = np.asarray(curve_curvature(ellipse(semi_axis_x, semi_axis_y), point_count))
    assert_allclose(2.0 * np.pi / point_count * np.sum(curvature * speed), 2.0 * np.pi, rtol=1e-12)


def test_saddle_torsion_matches_hand_derivation() -> None:
    # r = (cos, sin, h cos(2 phi)) at phi = pi/4, with q = sqrt(2)/2:
    #   r'   = (-q,  q, -2h)
    #   r''  = (-q, -q,  0)
    #   r''' = ( q, -q,  8h)
    #   r' x r'' = (-sqrt(2) h, sqrt(2) h, 1), of squared norm 1 + 4 h**2
    #   (r' x r'') . r''' = -h - h + 8h = 6h
    # so Eq. (3b) gives tau = 6h / (1 + 4 h**2) and Eq. (3a) gives
    # kappa = sqrt(1 + 4 h**2) / (1 + 4 h**2)**1.5 = 1 / (1 + 4 h**2).
    height = SADDLE_HEIGHT
    torsion = np.asarray(curve_torsion(saddle(height), 8))
    curvature = np.asarray(curve_curvature(saddle(height), 8))
    assert_allclose(torsion[1], 6.0 * height / (1.0 + 4.0 * height**2), rtol=1e-13)
    assert_allclose(curvature[1], 1.0 / (1.0 + 4.0 * height**2), rtol=1e-13)
    # At phi = 0: r' = (0, 1, 0), r'' = (-1, 0, -4h), r''' = (0, -1, 0), so that
    # r' x r'' = (-4h, 0, 1) is perpendicular to r''' and the torsion is zero, and
    # kappa = sqrt(1 + 16 h**2).
    assert_allclose(torsion[0], 0.0, rtol=0.0, atol=1e-15)
    assert_allclose(curvature[0], np.sqrt(1.0 + 16.0 * height**2), rtol=1e-13)


def test_tangent_curvature_and_torsion_satisfy_the_frenet_serret_formulas() -> None:
    # Hurwitz et al., Eq. (2): de1/dphi = |r'| kappa e2 and de3/dphi = -|r'| tau e2,
    # with e2 the unit vector along de1/dphi and e3 = e1 x e2. The derivatives are
    # central differences of `curve_tangent` on a fine grid, which involve neither
    # r'' nor r''', so they check the curvature and the torsion independently.
    point_count = 16384
    spacing = 2.0 * np.pi / point_count
    position = np.asarray(curve_position(GENERAL_CURVE, point_count))
    tangent = np.asarray(curve_tangent(GENERAL_CURVE, point_count))

    def derivative(values: FloatArray) -> FloatArray:
        difference: FloatArray = (np.roll(values, -1, axis=0) - np.roll(values, 1, axis=0)) / (
            2.0 * spacing
        )
        return difference

    speed = np.linalg.norm(derivative(position), axis=-1)
    tangent_derivative = derivative(tangent)
    normal = tangent_derivative / np.linalg.norm(tangent_derivative, axis=-1, keepdims=True)
    binormal = np.cross(tangent, normal)
    expected_curvature = np.linalg.norm(tangent_derivative, axis=-1) / speed
    expected_torsion = -np.sum(derivative(binormal) * normal, axis=-1) / speed
    assert_allclose(curve_curvature(GENERAL_CURVE, point_count), expected_curvature, rtol=1e-5)
    assert_allclose(
        curve_torsion(GENERAL_CURVE, point_count), expected_torsion, rtol=1e-4, atol=1e-5
    )
    assert float(np.max(np.abs(expected_torsion))) > 0.1


def test_tangent_is_a_unit_vector_along_the_direction_of_travel() -> None:
    point_count = 2048
    tangent = np.asarray(curve_tangent(GENERAL_CURVE, point_count))
    position = np.asarray(curve_position(GENERAL_CURVE, point_count))
    assert_allclose(np.linalg.norm(tangent, axis=-1), 1.0, rtol=1e-14)
    chord = np.roll(position, -1, axis=0) - np.roll(position, 1, axis=0)
    chord_direction = chord / np.linalg.norm(chord, axis=-1, keepdims=True)
    assert_allclose(tangent, chord_direction, rtol=0.0, atol=1e-4)


def test_length_matches_the_length_of_a_fine_polygon() -> None:
    # The polygon through 20000 points of the curve is shorter than the curve by a
    # relative amount of the order of (kappa * spacing)**2 / 24, about 1e-8 here.
    vertices = np.asarray(curve_filament_vertices(GENERAL_CURVE, 20000))
    polygon_length = float(np.sum(np.linalg.norm(np.diff(vertices, axis=0), axis=-1)))
    assert_allclose(curve_length(GENERAL_CURVE, 64), polygon_length, rtol=1e-7)


def test_filament_vertices_close_the_curve() -> None:
    position = np.asarray(curve_position(GENERAL_CURVE, 10))
    vertices = np.asarray(curve_filament_vertices(GENERAL_CURVE, 10))
    assert vertices.shape == (11, 3)
    assert_allclose(vertices[:-1], position, rtol=0.0, atol=0.0)
    assert_allclose(vertices[-1], position[0], rtol=0.0, atol=0.0)


def test_circle_carries_its_current_counter_clockwise() -> None:
    # A regular polygon of n sides inscribed in a circle of radius R has n sides at
    # the distance d = R cos(pi/n) from its centre, each seen under the half-angle
    # pi/n. Griffiths, Introduction to Electrodynamics, 4th edition, Eq. 5.37 gives
    # MU_0 I sin(pi/n) / (2 pi d) for one side, so the centre field is
    # MU_0 I n tan(pi/n) / (2 pi R), along +z for a counter-clockwise current.
    radius, side_count, current = 1.7, 24, 3.0e4
    vertices = curve_filament_vertices(circle(radius), side_count)
    magnetic_field = filament_magnetic_field([[0.0, 0.0, 0.0]], vertices, current)
    expected = MU_0 * current * side_count * np.tan(np.pi / side_count) / (2.0 * np.pi * radius)
    assert_allclose(magnetic_field, [[0.0, 0.0, expected]], rtol=1e-13, atol=1e-20)


def test_translation_moves_the_position_and_nothing_else() -> None:
    shift = np.array([3.0, -2.0, 0.5])
    shifted = GENERAL_CURVE.copy()
    shifted[0] += shift
    assert_allclose(
        curve_position(shifted, 16), curve_position(GENERAL_CURVE, 16) + shift, rtol=1e-14
    )
    for curve_function in (curve_tangent, curve_curvature, curve_torsion, curve_length):
        assert_allclose(
            curve_function(shifted, 16), curve_function(GENERAL_CURVE, 16), rtol=1e-15, atol=0.0
        )


def test_rotation_turns_the_vectors_and_keeps_the_scalars() -> None:
    rotated = GENERAL_CURVE @ ROTATION.T
    for curve_function in (curve_position, curve_tangent):
        assert_allclose(
            curve_function(rotated, 16),
            np.asarray(curve_function(GENERAL_CURVE, 16)) @ ROTATION.T,
            rtol=1e-13,
            atol=1e-14,
        )
    for curve_function in (curve_curvature, curve_torsion, curve_length):
        assert_allclose(curve_function(rotated, 16), curve_function(GENERAL_CURVE, 16), rtol=1e-12)


def test_reflection_reverses_the_torsion_only() -> None:
    mirror = np.array([1.0, 1.0, -1.0])
    mirrored = GENERAL_CURVE * mirror
    assert_allclose(
        curve_torsion(mirrored, 16), -np.asarray(curve_torsion(GENERAL_CURVE, 16)), rtol=1e-13
    )
    assert_allclose(curve_curvature(mirrored, 16), curve_curvature(GENERAL_CURVE, 16), rtol=1e-13)
    assert_allclose(curve_length(mirrored, 16), curve_length(GENERAL_CURVE, 16), rtol=1e-14)
    assert_allclose(
        curve_tangent(mirrored, 16),
        np.asarray(curve_tangent(GENERAL_CURVE, 16)) * mirror,
        rtol=1e-13,
        atol=1e-15,
    )


def test_reversing_the_direction_reverses_the_tangent_only() -> None:
    # Replacing phi by -phi changes the sign of every sine row. Point j of the
    # reversed curve is point N - j of the original.
    sine_sign = np.where(np.arange(len(GENERAL_CURVE)) % 2 == 1, -1.0, 1.0)[:, None]
    reverse = GENERAL_CURVE * sine_sign
    same_points = (-np.arange(16)) % 16
    assert_allclose(
        curve_tangent(reverse, 16),
        -np.asarray(curve_tangent(GENERAL_CURVE, 16))[same_points],
        rtol=1e-13,
        atol=1e-15,
    )
    for curve_function in (curve_position, curve_curvature, curve_torsion):
        assert_allclose(
            curve_function(reverse, 16),
            np.asarray(curve_function(GENERAL_CURVE, 16))[same_points],
            rtol=1e-12,
            atol=1e-15,
        )
    assert_allclose(curve_length(reverse, 16), curve_length(GENERAL_CURVE, 16), rtol=1e-14)


@pytest.mark.parametrize("length_scale", [1e-30, 1e-3, 1e3, 1e30])
def test_scaling_the_curve_scales_each_quantity_by_its_dimension(length_scale: float) -> None:
    # Lengths scale with the curve, the curvature and the torsion inversely, and the
    # unit tangent not at all. The extreme scales must not overflow or underflow.
    scaled = GENERAL_CURVE * length_scale
    assert_allclose(
        curve_position(scaled, 16),
        np.asarray(curve_position(GENERAL_CURVE, 16)) * length_scale,
        rtol=1e-13,
    )
    assert_allclose(curve_tangent(scaled, 16), curve_tangent(GENERAL_CURVE, 16), rtol=1e-13)
    assert_allclose(
        curve_curvature(scaled, 16),
        np.asarray(curve_curvature(GENERAL_CURVE, 16)) / length_scale,
        rtol=1e-13,
    )
    assert_allclose(
        curve_torsion(scaled, 16),
        np.asarray(curve_torsion(GENERAL_CURVE, 16)) / length_scale,
        rtol=1e-12,
    )
    assert_allclose(
        curve_length(scaled, 16),
        np.asarray(curve_length(GENERAL_CURVE, 16)) * length_scale,
        rtol=1e-13,
    )


def test_position_is_linear_in_the_coefficients() -> None:
    other_curve = saddle(0.7)
    padded = np.vstack([other_curve, np.zeros((2, 3))])
    combined = 2.0 * GENERAL_CURVE - 3.0 * padded
    expected = 2.0 * np.asarray(curve_position(GENERAL_CURVE, 11)) - 3.0 * np.asarray(
        curve_position(other_curve, 11)
    )
    assert_allclose(curve_position(combined, 11), expected, rtol=1e-13, atol=1e-14)


def test_high_orders_are_evaluated_without_losing_accuracy() -> None:
    # A single cosine of order 1000 along x, sampled where its argument is a whole
    # number of quarter turns: the exact values are 1, 0, -1, 0.
    coefficients = np.zeros((2001, 3))
    coefficients[2000, 0] = 1.0
    position = np.asarray(curve_position(coefficients, 4000))
    assert_allclose(position[:4, 0], [1.0, 0.0, -1.0, 0.0], rtol=0.0, atol=1e-15)


def test_a_point_where_the_curve_stops_has_no_tangent() -> None:
    # At the turning points of TURNING_LINE, phi = 0 and pi, r' = 0: the tangent, the
    # curvature and the torsion are undefined there.
    tangent = np.asarray(curve_tangent(TURNING_LINE, 4))
    assert np.all(np.isnan(tangent[[0, 2]]))
    assert_allclose(tangent[[1, 3]], [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], rtol=0.0, atol=1e-15)
    assert np.all(np.isnan(np.asarray(curve_curvature(TURNING_LINE, 4))[[0, 2]]))
    assert np.all(np.isnan(np.asarray(curve_torsion(TURNING_LINE, 4))))


def test_a_straight_point_has_zero_curvature_and_no_torsion() -> None:
    # Away from its turning points TURNING_LINE is straight: r' x r'' = 0.
    assert_allclose(np.asarray(curve_curvature(TURNING_LINE, 4))[[1, 3]], 0.0, rtol=0.0, atol=1e-15)
    assert np.all(np.isnan(np.asarray(curve_torsion(TURNING_LINE, 4))[[1, 3]]))


# A vector that is made of rounding has no direction: item 6 of issue 118.

# (0.6, 0.48, 0.64) (cos(phi) + cos(2 phi) / 4): a straight line that is traced to and
# fro. Its first and second derivatives are parallel, and their cross product is made of
# the rounding of their coordinates alone.
SLANTED_LINE: FloatArray = np.zeros((5, 3))
SLANTED_LINE[2] = [0.6, 0.48, 0.64]
SLANTED_LINE[4] = 0.25 * SLANTED_LINE[2]


def terms_of_a_derivative(row_count: int, point_count: int, derivative_order: int) -> FloatArray:
    """What multiplies each row of a curve in its first or second derivative, at each point."""
    order = ((np.arange(row_count) + 1) // 2).astype(np.float64)
    phase = np.outer(2.0 * np.pi * np.arange(point_count) / point_count, order)
    is_sine = np.arange(row_count) % 2 == 1
    if derivative_order == 1:
        terms: FloatArray = order * np.where(is_sine, np.cos(phase), -np.sin(phase))
    else:
        terms = -(order**2) * np.where(is_sine, np.sin(phase), np.cos(phase))
    return terms


def documented_rounding_of_a_derivative(
    curve: FloatArray, point_count: int, derivative_order: int
) -> FloatArray:
    """The bound e_k of the Notes of `curve_torsion`, written out term by term."""
    terms = terms_of_a_derivative(curve.shape[0], point_count, derivative_order)
    magnitude_sum = np.linalg.norm(np.abs(terms) @ np.abs(curve), axis=1)
    bound: FloatArray = 0.5 * (curve.shape[0] + 6) * float(np.finfo(np.float64).eps) * magnitude_sum
    return bound


def test_rounding_bounds_of_a_curve_are_those_of_the_docstring() -> None:
    for derivative_order in (1, 2):
        assert_allclose(
            _curve_derivative_rounding(jnp.asarray(GENERAL_CURVE), 16, derivative_order),
            documented_rounding_of_a_derivative(GENERAL_CURVE, 16, derivative_order),
            rtol=1e-9,
        )
    # Lengths of 3 and 5 with errors of 1e-3 and 1e-4: 1e-3 * 5 + 3 * 1e-4, and three
    # halves of an epsilon times 15 for the cross product itself.
    assert_allclose(
        _cross_product_rounding(*(jnp.asarray(number) for number in (3.0, 1.0e-3, 5.0, 1.0e-4))),
        5.3e-3 + 1.5 * float(np.finfo(np.float64).eps) * 15.0,
        rtol=1e-15,
    )


def test_torsion_of_a_line_that_rounding_bends_is_nan() -> None:
    # Issue 118 found torsions of up to 6e16 per m here, where the docstring promised
    # nan: the cross product of the two derivatives was about 1e-16 of their product.
    assert np.all(np.isnan(np.asarray(curve_torsion(SLANTED_LINE, 8))))


def test_torsion_is_nan_where_the_cross_product_is_within_the_bound_of_the_docstring() -> None:
    # Each curve has one point, which is not the first, at which its acceleration lies
    # along its velocity: one row is solved for that, and is then moved by 3e-16 to 1e-12,
    # so that the cross product there is of the size of its bound, within it for some
    # curves and beyond it for others. The right-hand side is that of the Notes, written
    # out term by term. The left-hand side is the cross product of the two derivatives,
    # formed as `curve_torsion` forms it.
    rng = np.random.default_rng(118)
    epsilon = float(np.finfo(np.float64).eps)
    just_within = just_beyond = 0
    for _ in range(300):
        row_count, point_count = int(rng.choice([5, 7, 9])), int(rng.choice([5, 7, 8, 12, 16]))
        curve = rng.normal(size=(row_count, 3))
        place = int(rng.integers(1, point_count))
        rate_over_speed = float(rng.choice([-1.0, 1.0]) * 10.0 ** rng.uniform(-1.0, 1.0))
        weights = (
            terms_of_a_derivative(row_count, point_count, 2)
            - rate_over_speed * terms_of_a_derivative(row_count, point_count, 1)
        )[place]
        row = 1 + int(np.argmax(np.abs(weights[1:])))
        others = np.delete(np.arange(row_count), row)
        curve[row] = -(weights[others] @ curve[others]) / weights[row]
        curve[row] += 10.0 ** rng.uniform(-15.5, -12.0) * rng.normal(size=3)

        coefficients = jnp.asarray(curve)
        velocity = _curve_derivative(coefficients, point_count, 1)
        acceleration = _curve_derivative(coefficients, point_count, 2)
        cross = jnp.cross(velocity, acceleration)
        cross_length = float(jnp.sqrt(jnp.sum(cross * cross, axis=-1))[place])
        speed = float(jnp.linalg.norm(velocity[place]))
        rate = float(jnp.linalg.norm(acceleration[place]))
        bound = (
            documented_rounding_of_a_derivative(curve, point_count, 1)[place] * rate
            + speed * documented_rounding_of_a_derivative(curve, point_count, 2)[place]
            + 1.5 * epsilon * speed * rate
        )
        # A cross product within 1e-6 of its bound may round to either side of it.
        if abs(cross_length / bound - 1.0) < 1.0e-6:
            continue
        is_nan = bool(np.isnan(np.asarray(curve_torsion(curve, point_count))[place]))
        assert is_nan == (cross_length <= bound)
        just_within += int(0.5 < cross_length / bound < 1.0)
        just_beyond += int(1.0 < cross_length / bound < 2.0)
    # The comparison is made on both sides of the bound, within a factor of two of it.
    assert just_within >= 8
    assert just_beyond >= 8


def test_torsion_of_a_plane_curve_far_from_the_origin_is_zero_and_not_nan() -> None:
    # The constant term does not enter a derivative, so an ellipse 3000 m from the
    # origin keeps a cross product far above the rounding of its terms.
    ellipse = [[1000.0, -3000.0, 2000.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]]
    assert_allclose(curve_torsion(ellipse, 16), 0.0, atol=1e-15)


@pytest.mark.parametrize("exponent", [-12.0, -9.0, -6.0, -3.0])
def test_torsion_near_a_straight_point_is_right_to_the_rounding_of_its_terms(
    exponent: float,
) -> None:
    # At the first point of a curve of five rows the velocity is the first sine row and
    # twice the second, the acceleration is minus the first cosine row and four times the
    # second, and the third derivative is minus the first sine row and eight times the
    # second. Here the acceleration is minus three times the velocity, and the first
    # cosine row is then moved across the velocity by 10^exponent, so that the exact
    # cross product has that size. The expected torsion is taken in exact arithmetic.
    curve = np.array(
        [[0.0, 0.0, 0.0], [1.0, 2.0, -1.0], [17.0, -8.0, -3.0], [1.0, -1.0, 2.0], [-2.0, 2.0, 3.0]]
    )
    curve[2, 1] += 10.0**exponent
    rows = [[Fraction(float(entry)) for entry in row] for row in curve]
    velocity = [rows[1][i] + 2 * rows[3][i] for i in range(3)]
    acceleration = [-(rows[2][i] + 4 * rows[4][i]) for i in range(3)]
    jerk = [-(rows[1][i] + 8 * rows[3][i]) for i in range(3)]
    cross = [
        velocity[1] * acceleration[2] - velocity[2] * acceleration[1],
        velocity[2] * acceleration[0] - velocity[0] * acceleration[2],
        velocity[0] * acceleration[1] - velocity[1] * acceleration[0],
    ]
    zero = Fraction(0)
    squared_length = sum((part * part for part in cross), zero)
    expected = float(sum((cross[i] * jerk[i] for i in range(3)), zero) / squared_length)
    length = float(squared_length) ** 0.5
    jerk_length = float(sum((part * part for part in jerk), zero)) ** 0.5

    coefficients = jnp.asarray(curve)
    bound = float(
        _cross_product_rounding(
            jnp.linalg.norm(jnp.asarray([float(part) for part in velocity])),
            _curve_derivative_rounding(coefficients, 8, 1)[0],
            jnp.linalg.norm(jnp.asarray([float(part) for part in acceleration])),
            _curve_derivative_rounding(coefficients, 8, 2)[0],
        )
    )
    torsion = float(curve_torsion(curve, 8)[0])

    # The cross product is above four times its bound, so the torsion is returned, and
    # it is off by the bound in the numerator and twice the bound in the squared length.
    assert length > 4.0 * bound
    assert_allclose(
        torsion,
        expected,
        rtol=0.0,
        atol=4.0 * bound * (jerk_length / length**2 + abs(expected) / length),
    )


def test_a_curve_without_coefficients_is_a_point_at_the_origin() -> None:
    no_coefficients = np.zeros((0, 3))
    assert_allclose(curve_position(no_coefficients, 5), np.zeros((5, 3)), rtol=0.0, atol=0.0)
    assert_allclose(curve_length(no_coefficients, 5), 0.0, rtol=0.0, atol=0.0)
    assert np.all(np.isnan(np.asarray(curve_tangent(no_coefficients, 5))))


def test_no_points_gives_empty_results_and_no_length() -> None:
    expected_shapes = [(0, 3), (0, 3), (0,), (0,), (0, 3)]
    for curve_function, expected_shape in zip(POINT_FUNCTIONS, expected_shapes, strict=True):
        assert curve_function(GENERAL_CURVE, 0).shape == expected_shape
    assert np.isnan(float(curve_length(GENERAL_CURVE, 0)))
    assert np.isnan(float(curve_speed_variance(GENERAL_CURVE, 0)))
    assert np.isnan(float(curve_speed_variance(GENERAL_CURVE, -2)))


def test_results_are_float64_jax_arrays_of_the_documented_shapes() -> None:
    expected_shapes = [(6, 3), (6, 3), (6,), (6,), (7, 3), (), ()]
    integer_coefficients = [[0, 0, 0], [0, 2, 0], [2, 0, 1]]
    for curve_function, expected_shape in zip(ALL_FUNCTIONS, expected_shapes, strict=True):
        result = curve_function(np.asarray(integer_coefficients), 6)
        assert isinstance(result, jax.Array)
        assert result.dtype == jnp.float64
        assert result.shape == expected_shape


def test_gradient_of_the_length_of_a_circle_with_respect_to_its_radius() -> None:
    # L = 2 pi R, so dL/dR = 2 pi.
    def length_of_circle(radius: jax.Array) -> jax.Array:
        coefficients = jnp.zeros((3, 3)).at[1, 1].set(radius).at[2, 0].set(radius)
        return curve_length(coefficients, 8)

    assert_allclose(jax.grad(length_of_circle)(jnp.asarray(1.3)), 2.0 * np.pi, rtol=1e-14)


def test_gradient_with_respect_to_coefficients_matches_finite_differences() -> None:
    direction = np.cos(np.arange(GENERAL_CURVE.size, dtype=np.float64)).reshape(GENERAL_CURVE.shape)
    step = 1e-6

    def total(coefficients: jax.Array) -> jax.Array:
        return (
            curve_length(coefficients, 16)
            + jnp.sum(curve_curvature(coefficients, 16))
            + jnp.sum(curve_torsion(coefficients, 16))
        )

    gradient = jax.grad(total)(jnp.asarray(GENERAL_CURVE))
    finite_difference = (
        total(jnp.asarray(GENERAL_CURVE + step * direction))
        - total(jnp.asarray(GENERAL_CURVE - step * direction))
    ) / (2.0 * step)
    assert_allclose(jnp.sum(gradient * direction), finite_difference, rtol=1e-7)


def uneven_curve(amplitude: jax.Array | float) -> jax.Array:
    """A closed curve whose speed is ``A + B cos(phi)``, as coefficients of order 2, in m.

    The curve is ``x = cos(phi) + (e / 4) cos(2 phi)``, ``y = sin(phi) + (e / 4) sin(2 phi)``
    and ``z = B sin(phi)``, with ``e`` the amplitude. Its squared speed is
    ``1 + e^2 / 4 + e cos(phi) + B^2 cos(phi)^2``, which is the square of
    ``A + B cos(phi)`` for ``A^2 = 1 + e^2 / 4`` and ``B = e / (2 A)``.
    """
    mean_speed = jnp.sqrt(1.0 + 0.25 * jnp.asarray(amplitude) ** 2)
    speed_amplitude = amplitude / (2.0 * mean_speed)
    return jnp.stack(
        [
            jnp.zeros(3),
            jnp.stack([0.0, 1.0, speed_amplitude]),
            jnp.asarray([1.0, 0.0, 0.0]),
            jnp.stack([0.0, 0.25 * amplitude, 0.0]),
            jnp.stack([0.25 * amplitude, 0.0, 0.0]),
        ]
    )


def test_curve_traced_at_a_constant_speed_has_no_variance_of_the_speed() -> None:
    circle = np.array([[0.3, -1.0, 2.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]])
    for point_count in (1, 4, 64):
        assert_allclose(curve_speed_variance(circle, point_count), 0.0, atol=1e-28)


@pytest.mark.parametrize("amplitude", [0.2, 1.0, 1.9])
def test_speed_variance_of_a_curve_whose_speed_is_a_cosine(amplitude: float) -> None:
    # The speed A + B cos(phi) has the mean A and the variance B^2 / 2, so the result
    # is B^2 / (2 A^2) = e^2 / (8 (1 + e^2 / 4)^2). The speed is of order 1 and its
    # square of order 2, so three points or more sum both exactly.
    expected = amplitude**2 / (8.0 * (1.0 + 0.25 * amplitude**2) ** 2)
    for point_count in (3, 5, 64):
        assert_allclose(
            curve_speed_variance(uneven_curve(amplitude), point_count), expected, rtol=1e-13
        )


def test_speed_variance_of_an_ellipse_matches_the_complete_elliptic_integral() -> None:
    # The squared speed a^2 sin^2 + b^2 cos^2 has the mean (a^2 + b^2) / 2, and the
    # speed the mean L / (2 pi) with L = 4 a E(1 - b^2 / a^2) the circumference, so the
    # variance over the squared mean is (a^2 + b^2) / 2 / (2 a E / pi)^2 - 1.
    semi_major, semi_minor = 2.0, 1.0
    ellipse = np.array([[0.0, 0.0, 0.0], [0.0, semi_minor, 0.0], [semi_major, 0.0, 0.0]])
    mean_speed = 2.0 * semi_major * ellipe(1.0 - (semi_minor / semi_major) ** 2) / np.pi
    expected = 0.5 * (semi_major**2 + semi_minor**2) / mean_speed**2 - 1.0
    assert_allclose(curve_speed_variance(ellipse, 128), expected, rtol=1e-12)
    # The value of the docstring.
    assert_allclose(expected, 0.0515, rtol=1e-3)


def test_speed_variance_of_a_nearly_even_curve_keeps_its_digits() -> None:
    # The ellipse of semi-axes 1 + e and 1 has the speed 1 + e sin(phi)^2 to the first order
    # in e, and sin(phi)^2 has the variance 1/8. With e = 1e-8 the result is 1.25e-17, below
    # the rounding of the mean of the squared speed. The rounding of a speed, 1e-16, is 1e-8
    # of its part that varies, and the relative error of the result is of that order.
    excess = 1.0e-8
    ellipse = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0 + excess, 0.0, 0.0]])
    assert_allclose(curve_speed_variance(ellipse, 64), excess**2 / 8.0, rtol=1e-6)


def test_speed_variance_belongs_to_the_parameter_and_not_to_the_curve() -> None:
    # The unit circle with the parameter phi + d sin(phi) in the place of phi is the
    # same circle, traced at the speed 1 + d cos(phi): the variance of the speed over
    # the squared mean is d^2 / 2, where the circle traced evenly has none. The curve
    # of order 24 through 64 of its points is that circle to rounding, since the
    # harmonics of cos(phi + d sin(phi)) fall as the Bessel functions J_n(d).
    unevenness = 0.3
    parameter = 2.0 * np.pi * np.arange(64) / 64
    angle = parameter + unevenness * np.sin(parameter)
    points = np.stack([np.cos(angle), np.sin(angle), np.zeros(64)], axis=1)
    curve = filament_curve_coefficients(np.concatenate([points, points[:1]]), 24)

    position = np.asarray(curve_position(curve, 200))
    assert_allclose(np.hypot(position[:, 0], position[:, 1]), 1.0, rtol=1e-12)
    assert_allclose(curve_speed_variance(curve, 64), 0.5 * unevenness**2, rtol=1e-10)


def test_speed_variance_does_not_change_when_the_curve_is_moved_turned_or_reversed() -> None:
    expected = curve_speed_variance(GENERAL_CURVE, 32)
    assert float(expected) > 1e-3
    moved = GENERAL_CURVE.copy()
    moved[0] += np.array([0.4, -2.0, 1.5])
    assert_allclose(curve_speed_variance(moved, 32), expected, rtol=1e-13)
    assert_allclose(curve_speed_variance(GENERAL_CURVE @ ROTATION.T, 32), expected, rtol=1e-13)
    # Reversing the direction reverses the sign of every sine row.
    reversed_curve = GENERAL_CURVE.copy()
    reversed_curve[1::2] *= -1.0
    assert_allclose(curve_speed_variance(reversed_curve, 32), expected, rtol=1e-13)


@pytest.mark.parametrize("length_scale", [1e-30, 1e-3, 1e3, 1e30])
def test_speed_variance_does_not_change_with_the_size_of_the_curve(length_scale: float) -> None:
    assert_allclose(
        curve_speed_variance(length_scale * GENERAL_CURVE, 32),
        curve_speed_variance(GENERAL_CURVE, 32),
        rtol=1e-13,
    )


def test_speed_variance_of_a_single_point_is_nan() -> None:
    assert np.isnan(float(curve_speed_variance(np.array([[1.0, 2.0, 3.0]]), 8)))
    assert np.isnan(float(curve_speed_variance(np.zeros((3, 3)), 8)))


def test_gradient_of_the_speed_variance_with_respect_to_the_unevenness_of_a_curve() -> None:
    # With f = e^2 / (8 A^4) and A^2 = 1 + e^2 / 4: df/de = e (2 - e^2 / 2) / (8 A^6).
    amplitude = 0.7
    mean_speed_squared = 1.0 + 0.25 * amplitude**2
    expected = amplitude * (2.0 - 0.5 * amplitude**2) / (8.0 * mean_speed_squared**3)

    def variance(curve_amplitude: jax.Array) -> jax.Array:
        return curve_speed_variance(uneven_curve(curve_amplitude), 16)

    assert_allclose(jax.grad(variance)(jnp.asarray(amplitude)), expected, rtol=1e-12)


def test_compiled_functions_match_the_interpreted_ones() -> None:
    for curve_function in ALL_FUNCTIONS:
        compiled = jax.jit(curve_function, static_argnums=1)
        assert_allclose(
            compiled(GENERAL_CURVE, 16), curve_function(GENERAL_CURVE, 16), rtol=1e-13, atol=1e-15
        )


@pytest.mark.parametrize("point_count", [7, 8, 16, 127])
def test_fit_recovers_the_coefficients_of_a_curve_from_its_polyline(point_count: int) -> None:
    # Section 15.1 of docs/validation.md. GENERAL_CURVE has the order 3, and the sums
    # over N points of the products of two harmonics of orders k and l vanish unless
    # k = l as long as k + l < N, so that seven points or more give the coefficients
    # back.
    vertices = curve_filament_vertices(GENERAL_CURVE, point_count)

    coefficients = filament_curve_coefficients(vertices, 3)

    assert_close_over_the_largest(coefficients, GENERAL_CURVE, 1e-13)


def test_fit_at_a_higher_order_than_the_curve_adds_rows_of_zeros() -> None:
    # Section 15.1 of docs/validation.md: 16 points resolve the orders up to 7, and
    # GENERAL_CURVE has none above 3.
    vertices = curve_filament_vertices(GENERAL_CURVE, 16)

    coefficients = filament_curve_coefficients(vertices, 5)

    expected = np.vstack([GENERAL_CURVE, np.zeros((4, 3))])
    assert coefficients.shape == (11, 3)
    assert_close_over_the_largest(coefficients, expected, 1e-13)


@pytest.mark.parametrize("points", [ODD_POINTS, EVEN_POINTS], ids=["nine points", "ten points"])
def test_fit_at_half_the_number_of_points_passes_through_them(points: FloatArray) -> None:
    # Section 15.1 of docs/validation.md. The series through N points that oscillates
    # least between them has the orders up to N / 2 (S. G. Johnson, "Notes on FFT-based
    # differentiation", section 2), so the order 5 holds all of it for nine and for ten
    # points. For ten points its cosine of order 5 has the coefficient
    # (1 / N) sum x_j (-1)^j: twice that, as SIMSOPT has it, would miss every point by
    # that coefficient.
    coefficients = filament_curve_coefficients(closed(points), 5)

    assert_close_over_the_largest(curve_position(coefficients, points.shape[0]), points, 1e-13)


def test_fit_passes_through_an_odd_number_of_points_from_the_order_below_half() -> None:
    # The series through nine points has the orders up to 4 and nine coefficients for
    # each coordinate, as many as there are points (S. G. Johnson, "Notes on FFT-based
    # differentiation", section 2: the term of the order N / 2 is absent for odd N). So
    # the order 4 passes through the points, and the order 3, with seven coefficients,
    # cannot.
    complete = filament_curve_coefficients(closed(ODD_POINTS), 4)
    cut = filament_curve_coefficients(closed(ODD_POINTS), 3)

    assert_close_over_the_largest(curve_position(complete, 9), ODD_POINTS, 1e-13)
    assert np.max(np.abs(np.asarray(curve_position(cut, 9)) - ODD_POINTS)) > 0.1


def test_highest_cosine_of_an_even_number_of_points_is_not_doubled() -> None:
    # Section 15.1 of docs/validation.md. Eight points of
    # (1 + 0.5 cos(4 phi), sin(4 phi), 0): the first coordinate is 1.5 and 0.5 in turn,
    # so its mean is 1 and (1 / 8) sum x_j (-1)^j = 0.5. sin(4 phi) is zero at each of
    # the eight points, which cannot be told from no curve: every coefficient of the
    # second coordinate is zero.
    phi = angles(8)
    points = np.stack([1.0 + 0.5 * np.cos(4.0 * phi), np.sin(4.0 * phi), np.zeros(8)], axis=-1)

    coefficients = np.asarray(filament_curve_coefficients(closed(points), 4))

    assert_allclose(coefficients[0, 0], 1.0, rtol=1e-13)
    assert_allclose(coefficients[8, 0], 0.5, rtol=1e-13)
    assert_allclose(coefficients[1:8, 0], 0.0, rtol=0.0, atol=1e-13)
    assert_allclose(coefficients[:, 1:], 0.0, rtol=0.0, atol=1e-13)


def test_fit_cut_below_half_the_number_of_points_is_the_closest_curve_of_its_order() -> None:
    # The sum of the squared distances from the curve to the points, each at its own
    # parameter, is smallest where its derivative with respect to every coefficient
    # vanishes: where the differences are orthogonal, over the points, to the constant
    # and to the sine and the cosine of every order that is kept. It is also below the
    # sum of a curve with one coefficient moved.
    order = 2
    coefficients = np.asarray(filament_curve_coefficients(closed(EVEN_POINTS), order))
    difference = np.asarray(curve_position(coefficients, 10)) - EVEN_POINTS
    phi = angles(10)
    harmonics = [np.ones(10)]
    for harmonic in range(1, order + 1):
        harmonics += [np.sin(harmonic * phi), np.cos(harmonic * phi)]

    assert np.max(np.abs(difference)) > 0.1
    assert_allclose(np.asarray(harmonics) @ difference, 0.0, rtol=0.0, atol=1e-13)
    moved = coefficients.copy()
    moved[3, 1] += 1e-3
    moved_difference = np.asarray(curve_position(moved, 10)) - EVEN_POINTS
    assert np.sum(moved_difference**2) > np.sum(difference**2)


def test_fit_above_half_the_number_of_points_adds_rows_of_zeros() -> None:
    # Nine points hold the orders up to 4. The rows of the orders 5 and 6 are zero, where
    # sums over the points alone would give the lower orders again under their names.
    coefficients = np.asarray(filament_curve_coefficients(closed(ODD_POINTS), 6))

    assert coefficients.shape == (13, 3)
    assert_allclose(coefficients[9:], 0.0, rtol=0.0, atol=0.0)
    assert_allclose(
        coefficients[:9],
        filament_curve_coefficients(closed(ODD_POINTS), 4),
        rtol=1e-13,
        atol=1e-14,
    )


def test_fit_of_order_zero_is_the_mean_of_the_points() -> None:
    coefficients = filament_curve_coefficients(closed(ODD_POINTS), 0)

    assert_allclose(coefficients, [np.mean(ODD_POINTS, axis=0)], rtol=1e-14)


def test_fit_leaves_out_the_last_vertex_whatever_it_is() -> None:
    # The last vertex is taken to repeat the first and is not compared with it.
    open_polyline = np.vstack([ODD_POINTS, [[7.0, -8.0, 9.0]]])

    assert_allclose(
        filament_curve_coefficients(open_polyline, 3),
        filament_curve_coefficients(closed(ODD_POINTS), 3),
        rtol=0.0,
        atol=0.0,
    )


def test_fit_is_linear_in_the_vertices() -> None:
    other_points = ODD_POINTS[::-1] * np.array([0.5, -1.5, 2.0])
    combined = 2.0 * ODD_POINTS - 3.0 * other_points
    coefficients = np.asarray(filament_curve_coefficients(closed(ODD_POINTS), 3))
    other_coefficients = np.asarray(filament_curve_coefficients(closed(other_points), 3))
    expected = 2.0 * coefficients - 3.0 * other_coefficients

    assert_allclose(
        filament_curve_coefficients(closed(combined), 3), expected, rtol=1e-13, atol=1e-14
    )


def test_fit_of_a_moved_and_turned_polyline_is_the_moved_and_turned_curve() -> None:
    # A rotation turns every row of the coefficients, and a translation moves the
    # constant row alone.
    shift = np.array([3.0, -2.0, 0.5])
    coefficients = np.asarray(filament_curve_coefficients(closed(EVEN_POINTS), 3))
    expected = coefficients @ ROTATION.T
    expected[0] += shift

    moved = filament_curve_coefficients(closed(EVEN_POINTS @ ROTATION.T + shift), 3)

    assert_allclose(moved, expected, rtol=1e-13, atol=1e-14)


def test_fit_of_the_points_in_the_reverse_order_reverses_the_sines() -> None:
    # Point j of the reversed polyline is point N - j of the polyline, which is the
    # curve at the parameter -phi_j: the cosines are even in the parameter and the
    # sines odd.
    reversed_points = np.vstack([EVEN_POINTS[:1], EVEN_POINTS[:0:-1]])
    coefficients = np.asarray(filament_curve_coefficients(closed(EVEN_POINTS), 4))
    expected = coefficients.copy()
    expected[1::2] *= -1.0

    assert_allclose(
        filament_curve_coefficients(closed(reversed_points), 4), expected, rtol=1e-13, atol=1e-14
    )


@pytest.mark.parametrize("length_scale", [1e-30, 1e-3, 1e3, 1e30])
def test_fit_scales_with_the_polyline(length_scale: float) -> None:
    assert_allclose(
        filament_curve_coefficients(closed(length_scale * ODD_POINTS), 3),
        length_scale * np.asarray(filament_curve_coefficients(closed(ODD_POINTS), 3)),
        rtol=1e-13,
        atol=1e-14 * length_scale,
    )


@pytest.mark.parametrize("vertex_count", [0, 1])
def test_fit_of_a_polyline_without_points_is_nan(vertex_count: int) -> None:
    # With the last vertex left out, no point is left to fit.
    coefficients = filament_curve_coefficients(np.ones((vertex_count, 3)), 2)

    assert coefficients.shape == (5, 3)
    assert np.all(np.isnan(np.asarray(coefficients)))


def test_fit_of_a_negative_order_has_no_rows() -> None:
    assert filament_curve_coefficients(closed(ODD_POINTS), -1).shape == (0, 3)


def test_fit_is_a_float64_jax_array_for_vertices_of_lower_precision() -> None:
    vertices = closed(ODD_POINTS).astype(np.float32)

    coefficients = filament_curve_coefficients(vertices, 2)

    assert isinstance(coefficients, jax.Array)
    assert coefficients.dtype == jnp.float64
    assert coefficients.shape == (5, 3)
    assert_allclose(
        coefficients,
        filament_curve_coefficients(vertices.astype(np.float64), 2),
        rtol=1e-15,
        atol=0.0,
    )


def test_derivative_of_the_fit_is_the_fit_of_the_change_of_the_vertices() -> None:
    # The fit is linear in the vertices, so its derivative along a change of the
    # vertices is the fit of that change.
    vertices = jnp.asarray(closed(EVEN_POINTS))
    change = jnp.asarray(closed(np.cos(np.arange(30.0)).reshape(10, 3)))

    _, derivative = jax.jvp(
        lambda moved: filament_curve_coefficients(moved, 3), (vertices,), (change,)
    )

    assert_allclose(derivative, filament_curve_coefficients(change, 3), rtol=1e-13, atol=1e-15)


def test_compiled_fit_matches_the_interpreted_one() -> None:
    compiled = jax.jit(filament_curve_coefficients, static_argnums=1)

    assert_allclose(
        compiled(closed(EVEN_POINTS), 4),
        filament_curve_coefficients(closed(EVEN_POINTS), 4),
        rtol=1e-13,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "vertices", [np.zeros(3), np.zeros((3, 2)), np.zeros((2, 3, 3)), np.zeros((3, 4))]
)
def test_fit_of_a_wrong_shape_raises_value_error(vertices: FloatArray) -> None:
    with pytest.raises(ValueError, match="filament_vertices must have shape"):
        filament_curve_coefficients(vertices, 2)


@pytest.mark.parametrize("curve_function", ALL_FUNCTIONS)
@pytest.mark.parametrize(
    "coefficients", [np.zeros(3), np.zeros((3, 2)), np.zeros((2, 3, 3)), np.zeros((3, 4))]
)
def test_wrong_shape_raises_value_error(
    curve_function: CurveFunction, coefficients: FloatArray
) -> None:
    with pytest.raises(ValueError, match="curve_coefficients must have shape"):
        curve_function(coefficients, 8)


def test_harmonic_basis_is_built_once_and_is_a_constant_of_a_traced_program() -> None:
    # The basis depends on three numbers and on the precision of JAX, so it is built once
    # for each of these and kept. A program that JAX traces takes it as a constant, and so
    # holds no cosine and no sine. A basis that is first asked for while a program is
    # traced must be a plain array all the same: kept as a value of that trace, it could
    # not be used again.
    _kept_harmonic_basis.cache_clear()
    assert _harmonic_basis(5, 8, 1) is _harmonic_basis(5, 8, 1)
    # A number of points that is given as an array without dimensions, which cannot be
    # looked up as it stands, names the same result.
    as_arrays: list[Any] = [np.asarray(8), jnp.asarray(8)]
    for point_count in as_arrays:
        assert _harmonic_basis(5, point_count, 1) is _harmonic_basis(5, 8, 1)
    assert _kept_harmonic_basis.cache_info().currsize == 1
    # An array with a dimension is no number, and is refused as before.
    with_a_dimension: Any = np.array([8])
    with pytest.raises(TypeError):
        _harmonic_basis(5, with_a_dimension, 1)
    traced = jax.make_jaxpr(lambda rows: _curve_derivative(rows, 8, 1))(np.zeros((5, 3)))
    assert not {"cos", "sin"} & {equation.primitive.name for equation in traced.eqns}
    coefficients = np.arange(21.0).reshape(7, 3)
    compiled = jax.jit(lambda rows: _harmonic_basis(7, 9, 2) @ rows)(coefficients)
    kept = _harmonic_basis(7, 9, 2)
    assert not isinstance(kept, jax.core.Tracer)
    # Second derivatives of the constant, sin t, cos t, sin 2t, cos 2t, sin 3t and cos 3t.
    angle = 2.0 * np.pi * np.arange(9) / 9
    expected = np.stack(
        [np.zeros(9)]
        + [-(order**2) * wave(order * angle) for order in (1, 2, 3) for wave in (np.sin, np.cos)],
        axis=1,
    )
    assert_allclose(np.asarray(kept), expected, rtol=1e-13, atol=1e-13)
    assert_allclose(np.asarray(compiled), expected @ coefficients, rtol=1e-13)


def test_harmonic_basis_is_kept_for_the_precision_that_it_was_built_in() -> None:
    # `bforge` turns 64 bits on, and a caller can turn them off for a while. A basis that
    # is built then has 32 bits. Kept for the three numbers alone, it would be handed to
    # every later call with 64 bits, whose result would be right to 1e-7 of itself only.
    _kept_harmonic_basis.cache_clear()
    with jax.enable_x64(False):
        with_32_bits = _harmonic_basis(5, 7, 1)
    with_64_bits = _harmonic_basis(5, 7, 1)

    assert with_32_bits.dtype == np.float32
    assert with_64_bits.dtype == np.float64
    # First derivatives of the constant, sin t, cos t, sin 2t and cos 2t.
    angle = 2.0 * np.pi * np.arange(7) / 7
    expected = np.stack(
        [
            np.zeros(7),
            np.cos(angle),
            -np.sin(angle),
            2.0 * np.cos(2.0 * angle),
            -2.0 * np.sin(2.0 * angle),
        ],
        axis=1,
    )
    assert_allclose(np.asarray(with_64_bits), expected, rtol=1e-13, atol=1e-13)
    assert_allclose(np.asarray(with_32_bits), expected, rtol=1e-5, atol=1e-5)


def test_harmonic_basis_does_not_take_true_for_one() -> None:
    # `True` equals 1 and is no number of points: asked for after the basis of one point
    # has been kept, it must still be refused, as it is when nothing is kept.
    _kept_harmonic_basis.cache_clear()
    with_one_point = _harmonic_basis(3, 1, 0)
    not_a_number: Any = True

    with pytest.raises(TypeError):
        _harmonic_basis(3, not_a_number, 0)
    assert _harmonic_basis(3, 1, 0) is with_one_point


def test_harmonic_basis_keeps_a_bounded_number_of_results() -> None:
    # A sweep over the number of points must not fill the memory: beyond
    # `_KEPT_BASIS_COUNT` results, the one that was used longest ago is dropped, and is
    # built again when it is next asked for. The threes differ in the order of the
    # derivative alone, which costs no new shape to compile.
    _kept_harmonic_basis.cache_clear()
    kept = [_harmonic_basis(1, 1, order) for order in range(_KEPT_BASIS_COUNT)]
    for order, basis in enumerate(kept):
        assert _harmonic_basis(1, 1, order) is basis
    _harmonic_basis(1, 1, _KEPT_BASIS_COUNT)
    assert _harmonic_basis(1, 1, 1) is kept[1]
    rebuilt = _harmonic_basis(1, 1, 0)
    assert rebuilt is not kept[0]
    # The constant term, which is 1 at the one point.
    assert_allclose(np.asarray(rebuilt), [[1.0]], rtol=0.0)
