"""Tests of closed curves given by Fourier coefficients.

Expected values come from closed forms that are derived beside each test from the
definitions of the tangent, the curvature and the torsion in S. Hurwitz, M. Landreman
and T. M. Antonsen, arXiv:2310.09313, Eqs. (1a), (3a) and (3b), and of the length in
C. Zhu et al., Nucl. Fusion 58, 016008 (2018), Eq. (14).

Of the invariants CLAUDE.md lists, symmetry applies and is tested: translation,
rotation, reflection, scaling and reversal of the direction. Zero divergence,
linearity in ``coil_current`` and the far-field limit do not apply, because these
functions compute the geometry of a curve and no field. The one test that involves
a field checks the orientation of the curve through `filament_magnetic_field`.
"""

from collections.abc import Callable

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
    curve_tangent,
    curve_torsion,
    filament_magnetic_field,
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
ALL_FUNCTIONS: list[CurveFunction] = [*POINT_FUNCTIONS, curve_length]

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
    # curvature over the arc length is 2 pi (do Carmo, Differential Geometry of
    # Curves and Surfaces, section 5-7). The arc length element is ds = |r'| dphi,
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
    coefficients = saddle(height)
    assert_allclose(
        curve_torsion(coefficients, 8)[1], 6.0 * height / (1.0 + 4.0 * height**2), rtol=1e-13
    )
    assert_allclose(curve_curvature(coefficients, 8)[1], 1.0 / (1.0 + 4.0 * height**2), rtol=1e-13)
    # At phi = 0: r' = (0, 1, 0), r'' = (-1, 0, -4h), r''' = (0, -1, 0), so that
    # r' x r'' = (-4h, 0, 1) is perpendicular to r''' and the torsion is zero, and
    # kappa = sqrt(1 + 16 h**2).
    assert_allclose(curve_torsion(coefficients, 8)[0], 0.0, rtol=0.0, atol=1e-15)
    assert_allclose(
        curve_curvature(coefficients, 8)[0], np.sqrt(1.0 + 16.0 * height**2), rtol=1e-13
    )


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
    # r = (cos(phi), 0, 0) runs along a line and turns back at phi = 0 and pi, where
    # r' = 0: the tangent, the curvature and the torsion are undefined there.
    turning_line = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    tangent = np.asarray(curve_tangent(turning_line, 4))
    assert np.all(np.isnan(tangent[[0, 2]]))
    assert_allclose(tangent[[1, 3]], [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], rtol=0.0, atol=1e-15)
    assert np.all(np.isnan(np.asarray(curve_curvature(turning_line, 4))[[0, 2]]))
    assert np.all(np.isnan(np.asarray(curve_torsion(turning_line, 4))))


def test_a_straight_point_has_zero_curvature_and_no_torsion() -> None:
    # Away from its turning points the line above is straight: r' x r'' = 0.
    turning_line = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert_allclose(np.asarray(curve_curvature(turning_line, 4))[[1, 3]], 0.0, rtol=0.0, atol=1e-15)
    assert np.all(np.isnan(np.asarray(curve_torsion(turning_line, 4))[[1, 3]]))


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


def test_results_are_float64_jax_arrays_of_the_documented_shapes() -> None:
    expected_shapes = [(6, 3), (6, 3), (6,), (6,), (7, 3), ()]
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


def test_compiled_functions_match_the_interpreted_ones() -> None:
    for curve_function in ALL_FUNCTIONS:
        compiled = jax.jit(curve_function, static_argnums=1)
        assert_allclose(
            compiled(GENERAL_CURVE, 16), curve_function(GENERAL_CURVE, 16), rtol=1e-13, atol=1e-15
        )


@pytest.mark.parametrize("curve_function", ALL_FUNCTIONS)
@pytest.mark.parametrize(
    "coefficients", [np.zeros(3), np.zeros((3, 2)), np.zeros((2, 3, 3)), np.zeros((3, 4))]
)
def test_wrong_shape_raises_value_error(
    curve_function: CurveFunction, coefficients: FloatArray
) -> None:
    with pytest.raises(ValueError, match="curve_coefficients must have shape"):
        curve_function(coefficients, 8)
