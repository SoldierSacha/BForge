"""Tests of the field and vector potential of a filamentary coil of straight segments.

Expected values come from Griffiths, Introduction to Electrodynamics, 4th edition, or
from a derivation written out beside the test. Every invariant CLAUDE.md lists applies
to both functions and is tested here: zero divergence, linearity in ``coil_current``,
symmetry and the far-field limit. The divergence of the vector potential is zero only
for a closed coil, which is the case tested.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from bforge import MU_0, filament_magnetic_field, filament_vector_potential

FloatArray = NDArray[np.float64]
FilamentFunction = Callable[[jax.Array, FloatArray, float], jax.Array]

# A proper rotation: 0.7 rad about z, then 1.1 rad about x.
ROTATION: FloatArray = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])

# A bent, open, non-planar polyline and points that lie off it.
OPEN_POLYLINE: FloatArray = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.2, -0.1], [1.4, 1.1, 0.3], [0.6, 1.8, 1.0], [-0.5, 1.2, 0.4]]
)
OFF_CONDUCTOR_POINTS: FloatArray = np.array(
    [[0.3, 0.9, 0.2], [2.0, -1.0, 0.5], [-1.2, 0.4, -0.8], [0.7, 0.7, 2.5]]
)

# Coordinates that are exact binary fractions, so that a point a binary fraction of the
# way along a segment is on it exactly, with no rounding.
DYADIC_POLYLINE: FloatArray = np.array(
    [[0.5, 0.25, -1.0], [2.0, -1.25, 0.75], [-0.5, 1.5, 2.25], [-1.75, 0.5, 0.125]]
)


def regular_polygon(circumradius: float, side_count: int) -> FloatArray:
    """Closed polygon in the plane z = 0, counter-clockwise seen from +z."""
    angles = 2.0 * np.pi * np.arange(side_count + 1) / side_count
    return np.column_stack(
        [circumradius * np.cos(angles), circumradius * np.sin(angles), np.zeros(side_count + 1)]
    )


def polygon_axis_field(
    circumradius: float, side_count: int, height: float, coil_current: float
) -> float:
    """Axial field of a regular polygon at ``height`` on its axis.

    Derived by hand from Griffiths Eq. 5.37. One side has half-length
    h = R sin(pi/n) and its midpoint lies at distance d = sqrt(a**2 + z**2) from the
    field point, where a = R cos(pi/n) is the apothem. Eq. 5.37 with
    sin(theta_2) = -sin(theta_1) = h / sqrt(h**2 + d**2) gives a field of magnitude
    MU_0 I h / (2 pi d sqrt(h**2 + d**2)), perpendicular to the plane through the side
    and the field point. Its axial component is that magnitude times a / d. Using
    h**2 + d**2 = R**2 + z**2 and summing the n sides:

        B_z = MU_0 I n R**2 sin(pi/n) cos(pi/n)
              / (2 pi (R**2 cos(pi/n)**2 + z**2) sqrt(R**2 + z**2))
    """
    half_angle = np.pi / side_count
    return float(
        MU_0
        * coil_current
        * side_count
        * circumradius**2
        * np.sin(half_angle)
        * np.cos(half_angle)
        / (
            2.0
            * np.pi
            * (circumradius**2 * np.cos(half_angle) ** 2 + height**2)
            * np.sqrt(circumradius**2 + height**2)
        )
    )


def loop_axis_field(coil_radius: float, height: float, coil_current: float) -> float:
    """Axial field of a circular loop on its axis, Griffiths Eq. 5.41."""
    return float(MU_0 * coil_current * coil_radius**2 / (2.0 * (coil_radius**2 + height**2) ** 1.5))


def test_finite_segment_matches_closed_form() -> None:
    # Griffiths Eq. 5.37: B = MU_0 I / (4 pi s) * (sin(theta_2) - sin(theta_1)), where
    # the angles are measured at the field point from the perpendicular to the wire, so
    # sin(theta) = z / sqrt(z**2 + s**2) for an end at height z. For current along +z
    # and a field point on +x the right-hand rule gives a field along +y.
    lower_end, upper_end, distance, coil_current = -0.3, 1.1, 0.7, 250.0
    expected = (
        MU_0
        * coil_current
        / (4.0 * np.pi * distance)
        * (upper_end / np.hypot(upper_end, distance) - lower_end / np.hypot(lower_end, distance))
    )

    magnetic_field = filament_magnetic_field(
        [[distance, 0.0, 0.0]], [[0.0, 0.0, lower_end], [0.0, 0.0, upper_end]], coil_current
    )

    assert_allclose(magnetic_field, [[0.0, expected, 0.0]], rtol=1e-13, atol=1e-20)


def test_long_wire_matches_infinite_wire() -> None:
    # Griffiths Eq. 5.38: B = MU_0 I / (2 pi s), circling the current by the right-hand
    # rule. A wire of half-length 1e5 s differs from the infinite wire by s**2 / (2 a**2),
    # which is 5e-11.
    distance, coil_current = 0.02, 1.5e4
    half_length = 1e5 * distance
    expected = MU_0 * coil_current / (2.0 * np.pi * distance)

    magnetic_field = filament_magnetic_field(
        [[distance, 0.0, 0.3], [0.0, distance, -0.2], [-distance, 0.0, 0.0]],
        [[0.0, 0.0, -half_length], [0.0, 0.0, half_length]],
        coil_current,
    )

    assert_allclose(
        magnetic_field,
        [[0.0, expected, 0.0], [-expected, 0.0, 0.0], [0.0, -expected, 0.0]],
        rtol=1e-9,
        atol=1e-9 * expected,
    )


@pytest.mark.parametrize("height", [0.0, 0.25, -0.6, 3.0])
def test_polygon_on_axis_matches_closed_form(height: float) -> None:
    circumradius, side_count, coil_current = 0.5, 7, 1200.0
    expected = polygon_axis_field(circumradius, side_count, height, coil_current)

    magnetic_field = filament_magnetic_field(
        [[0.0, 0.0, height]], regular_polygon(circumradius, side_count), coil_current
    )

    assert_allclose(magnetic_field, [[0.0, 0.0, expected]], rtol=1e-13, atol=1e-13 * expected)


@pytest.mark.parametrize("height", [0.0, 0.4, -1.5])
def test_many_sided_polygon_approaches_circular_loop(height: float) -> None:
    # An inscribed polygon with n sides differs from the circle by a relative error of
    # order (pi / n)**2, which is 6e-7 for n = 4096.
    coil_radius, coil_current = 0.8, 5.0e5
    expected = loop_axis_field(coil_radius, height, coil_current)

    magnetic_field = filament_magnetic_field(
        [[0.0, 0.0, height]], regular_polygon(coil_radius, 4096), coil_current
    )

    assert_allclose(magnetic_field, [[0.0, 0.0, expected]], rtol=1e-5, atol=1e-13 * expected)


def test_polygon_error_falls_at_second_order() -> None:
    # Straight segments with their ends on the curve converge at second order in the
    # number of segments (McGreivy et al., arXiv:2105.12522, section I), so doubling
    # the sides divides the error by four.
    coil_radius, height, coil_current = 0.8, 0.4, 1.0
    expected = loop_axis_field(coil_radius, height, coil_current)

    def axial_field_error(side_count: int) -> float:
        polygon = regular_polygon(coil_radius, side_count)
        magnetic_field = filament_magnetic_field([[0.0, 0.0, height]], polygon, coil_current)
        return abs(float(magnetic_field[0, 2]) - expected)

    assert_allclose(axial_field_error(64) / axial_field_error(128), 4.0, rtol=1e-2)


def test_reversed_loop_reverses_the_axial_field() -> None:
    # A counter-clockwise loop seen from +z gives a field along +z at its centre
    # (right-hand rule); the same loop traversed clockwise gives -z.
    polygon = regular_polygon(1.0, 12)

    counter_clockwise = filament_magnetic_field([[0.0, 0.0, 0.0]], polygon, 1.0)
    clockwise = filament_magnetic_field([[0.0, 0.0, 0.0]], polygon[::-1], 1.0)

    assert float(counter_clockwise[0, 2]) > 0.0
    assert_allclose(clockwise, -np.asarray(counter_clockwise), rtol=1e-13)


def test_far_field_is_a_magnetic_dipole() -> None:
    # Griffiths Eq. 5.89: B = MU_0 / (4 pi r**3) * (3 (m . r_hat) r_hat - m), where the
    # dipole moment m of a planar loop is its current times its area, along the normal
    # set by the right-hand rule. A regular polygon with n sides and circumradius R has
    # area (n / 2) R**2 sin(2 pi / n). The next multipole is smaller by (R / r)**2,
    # which is 1e-6 here.
    circumradius, side_count, coil_current = 1.0, 6, 3.0e3
    dipole_moment = np.array(
        [
            0.0,
            0.0,
            coil_current * 0.5 * side_count * circumradius**2 * np.sin(2 * np.pi / side_count),
        ]
    )
    directions = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, -0.48, 0.64], [-0.36, 0.8, -0.48]]
    )
    position = 1.0e3 * directions
    expected = (
        MU_0
        / (4.0 * np.pi * 1.0e9)
        * (3.0 * (directions @ dipole_moment)[:, None] * directions - dipole_moment)
    )

    magnetic_field = filament_magnetic_field(
        position, regular_polygon(circumradius, side_count), coil_current
    )

    assert_allclose(magnetic_field, expected, rtol=1e-5, atol=1e-5 * np.abs(expected).max())


def jacobian_at(
    filament_function: FilamentFunction, filament_vertices: FloatArray, point: FloatArray
) -> FloatArray:
    """Jacobian d F_i / d x_j of a filament function at one point, by automatic differentiation."""

    def value_at(single_point: jax.Array) -> jax.Array:
        return filament_function(single_point[None, :], filament_vertices, 1.0e3)[0]

    return np.asarray(jax.jacfwd(value_at)(jnp.asarray(point)))


def curl_from_jacobian(jacobian: FloatArray) -> FloatArray:
    """Curl of a vector field from its Jacobian d F_i / d x_j."""
    return np.array(
        [
            jacobian[2, 1] - jacobian[1, 2],
            jacobian[0, 2] - jacobian[2, 0],
            jacobian[1, 0] - jacobian[0, 1],
        ]
    )


@pytest.mark.parametrize("point", OFF_CONDUCTOR_POINTS)
def test_divergence_is_zero(point: FloatArray) -> None:
    # div B = 0 everywhere off the conductor, for an open polyline too.
    jacobian = jacobian_at(filament_magnetic_field, OPEN_POLYLINE, point)

    assert abs(np.trace(jacobian)) < 1e-12 * np.linalg.norm(jacobian)


@pytest.mark.parametrize("point", OFF_CONDUCTOR_POINTS)
def test_curl_is_zero_for_a_closed_coil(point: FloatArray) -> None:
    # Ampere's law: curl B = 0 where no current flows. This holds only for a closed
    # coil, because an open polyline does not carry a steady current.
    closed_coil = np.vstack([OPEN_POLYLINE, OPEN_POLYLINE[:1]])
    jacobian = jacobian_at(filament_magnetic_field, closed_coil, point)

    assert np.linalg.norm(jacobian - jacobian.T) < 1e-12 * np.linalg.norm(jacobian)


def test_field_is_linear_in_coil_current() -> None:
    unit_current_field = np.asarray(
        filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 1.0)
    )

    assert_allclose(
        filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 3.7e4),
        3.7e4 * unit_current_field,
        rtol=1e-13,
    )
    assert_allclose(
        filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, -2.0),
        -2.0 * unit_current_field,
        rtol=1e-13,
    )
    assert not np.any(filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 0.0))


def test_field_rotates_with_the_coil() -> None:
    # A vector field: rotating coil and field points by Q rotates B by Q.
    reference = np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0))

    rotated = filament_magnetic_field(
        OFF_CONDUCTOR_POINTS @ ROTATION.T, OPEN_POLYLINE @ ROTATION.T, 40.0
    )

    assert_allclose(rotated, reference @ ROTATION.T, rtol=1e-12, atol=1e-18)


def test_field_is_a_pseudovector_under_reflection() -> None:
    # B is an axial vector: reflecting coil and field points through the plane z = 0
    # maps B to -(reflection) B, so B_x and B_y change sign and B_z does not.
    reflection = np.diag([1.0, 1.0, -1.0])
    reference = np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0))

    reflected = filament_magnetic_field(
        OFF_CONDUCTOR_POINTS @ reflection, OPEN_POLYLINE @ reflection, 40.0
    )

    assert_allclose(reflected, -reference @ reflection, rtol=1e-12, atol=1e-18)


def test_field_is_unchanged_by_translation() -> None:
    shift = np.array([3.0, -7.0, 11.0])
    reference = np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0))

    shifted = filament_magnetic_field(OFF_CONDUCTOR_POINTS + shift, OPEN_POLYLINE + shift, 40.0)

    assert_allclose(shifted, reference, rtol=1e-11, atol=1e-18)


def test_field_of_a_polyline_is_the_sum_of_its_parts() -> None:
    whole = filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0)
    first_part = np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE[:3], 40.0))
    second_part = np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE[2:], 40.0))

    assert_allclose(whole, first_part + second_part, rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("length_scale", [1e-30, 1e30])
def test_extreme_length_scales_do_not_overflow(length_scale: float) -> None:
    # Biot-Savart: scaling every length by k at fixed current scales B by 1 / k.
    reference = np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0))

    scaled = np.asarray(
        filament_magnetic_field(
            length_scale * OFF_CONDUCTOR_POINTS, length_scale * OPEN_POLYLINE, 40.0
        )
    )

    assert_allclose(scaled * length_scale, reference, rtol=1e-12)


def test_extreme_coil_currents_do_not_overflow() -> None:
    reference = np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 1.0))

    for coil_current in (1e-30, 1e30):
        assert_allclose(
            filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, coil_current),
            coil_current * reference,
            rtol=1e-13,
        )


def test_point_on_the_conductor_is_nan_for_that_point_only() -> None:
    on_a_segment = 0.5 * (DYADIC_POLYLINE[1] + DYADIC_POLYLINE[2])
    at_a_vertex = DYADIC_POLYLINE[3]
    position = np.vstack([on_a_segment, OFF_CONDUCTOR_POINTS[0], at_a_vertex])

    magnetic_field = np.asarray(filament_magnetic_field(position, DYADIC_POLYLINE, 40.0))

    assert np.all(np.isnan(magnetic_field[[0, 2]]))
    assert_allclose(
        magnetic_field[1],
        np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS[:1], DYADIC_POLYLINE, 40.0))[0],
        rtol=1e-13,
    )


@pytest.mark.parametrize("shift", [0.0, 1024.0, -1048576.0])
@pytest.mark.parametrize("fraction", [0.125, 0.25, 0.5, 0.875])
def test_point_exactly_on_a_slanted_segment_is_nan(shift: float, fraction: float) -> None:
    # The shifts are powers of two, so the shifted coordinates stay exact. For some of
    # these points the two unit vectors from the ends of the segment do not sum to
    # exactly zero because of rounding, so the result is nan only if that rounding is
    # allowed for.
    coil = DYADIC_POLYLINE + shift
    on_a_segment = coil[1] + fraction * (coil[2] - coil[1])

    magnetic_field = filament_magnetic_field(on_a_segment[None, :], coil, 40.0)

    assert np.all(np.isnan(magnetic_field))


def test_points_computed_along_two_hundred_segments_are_nan() -> None:
    # The place of a point along a segment is itself rounded, and by how much depends on the
    # coordinates of both ends. The segments have random ends in a cube of 8 m, and each is
    # joined to the next, so that one polyline holds them all. In exact arithmetic each point
    # is within 5e-16 m of its segment, a fifth at most of the distance that the functions
    # allow for the rounding of these coordinates, so it cannot be told from a point on it.
    generator = np.random.default_rng(0)
    ends = generator.uniform(-4.0, 4.0, (200, 2, 3))
    fraction = generator.uniform(0.0, 1.0, (200, 1))
    on_a_segment = ends[:, 0] + fraction * (ends[:, 1] - ends[:, 0])
    polyline = ends.reshape(-1, 3)

    for function in (filament_magnetic_field, filament_vector_potential):
        assert np.all(np.isnan(jax.jit(function)(on_a_segment, polyline, 40.0)))


def test_point_a_hundred_rounding_errors_from_a_segment_is_finite() -> None:
    # The allowance for rounding must not swallow points that are off the conductor.
    # At s = 3e-14 m beside the middle of a 2 m segment the field is that of an
    # infinite wire, MU_0 I / (2 pi s) (Griffiths Eq. 5.38). The coordinates are of
    # order 1 m, so their rounding error of 1e-16 m limits the accuracy to about 1%.
    distance, coil_current = 3.0e-14, 40.0
    axis = np.array([0.6, 0.48, 0.64])
    normal = np.array([0.8, -0.36, -0.48])

    magnetic_field = filament_magnetic_field(
        (distance * normal)[None, :], np.vstack([-axis, axis]), coil_current
    )

    expected = MU_0 * coil_current / (2.0 * np.pi * distance) * np.cross(axis, normal)
    assert_allclose(
        magnetic_field, expected[None, :], rtol=5e-2, atol=5e-2 * np.abs(expected).max()
    )


@pytest.mark.parametrize("far_distance", [1.0e8, 1.0e12, 1.0e17, 1.0e25])
def test_field_far_from_a_single_segment_matches_closed_form(far_distance: float) -> None:
    # Griffiths Eq. 5.37 on the perpendicular bisector of a segment of length L, where
    # sin(theta_2) = -sin(theta_1) = (L / 2) / sqrt(r**2 + L**2 / 4):
    # B = MU_0 I L / (4 pi r sqrt(r**2 + L**2 / 4)), along (current direction) x (radial).
    # The directions are oblique to the axes so that no component is exact by chance.
    coil_current, length = 40.0, 1.0
    axis = np.array([0.6, 0.48, 0.64])
    radial = np.array([0.8, -0.36, -0.48])
    expected = (
        MU_0
        * coil_current
        * length
        / (4.0 * np.pi * far_distance * np.hypot(far_distance, 0.5 * length))
        * np.cross(axis, radial)
    )

    magnetic_field = filament_magnetic_field(
        (far_distance * radial)[None, :],
        np.vstack([-0.5 * length * axis, 0.5 * length * axis]),
        coil_current,
    )

    assert_allclose(
        magnetic_field, expected[None, :], rtol=1e-12, atol=1e-12 * np.abs(expected).max()
    )


def test_point_very_close_to_a_segment_is_finite_and_correct() -> None:
    # At a distance s much smaller than the segment, the field tends to that of an
    # infinite wire, MU_0 I / (2 pi s) (Griffiths Eq. 5.38), with a relative correction
    # of order (s / L)**2. Here s = 1e-9 m beside the middle of a 2 m segment.
    distance, coil_current = 1.0e-9, 40.0
    axis = np.array([0.6, 0.0, 0.8])
    normal = np.array([0.0, 1.0, 0.0])

    magnetic_field = filament_magnetic_field(
        (distance * normal)[None, :], np.vstack([-axis, axis]), coil_current
    )

    expected = MU_0 * coil_current / (2.0 * np.pi * distance) * np.cross(axis, normal)
    assert_allclose(
        magnetic_field, expected[None, :], rtol=1e-6, atol=1e-6 * np.abs(expected).max()
    )


def test_gradient_with_respect_to_a_field_point_at_the_origin_is_finite() -> None:
    def axial_field(single_point: jax.Array) -> jax.Array:
        return filament_magnetic_field(single_point[None, :], regular_polygon(1.0, 8), 40.0)[0, 2]

    assert np.all(np.isfinite(jax.grad(axial_field)(jnp.zeros(3))))


def test_point_on_the_extension_of_a_segment_has_zero_field() -> None:
    # dl x (r - r') vanishes all along the segment when r lies on its line.
    magnetic_field = filament_magnetic_field(
        [[0.0, 0.0, 3.0], [0.0, 0.0, -2.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], 40.0
    )

    assert not np.any(magnetic_field)


def test_repeated_vertex_contributes_nothing() -> None:
    with_repeat = np.insert(OPEN_POLYLINE, 2, OPEN_POLYLINE[2], axis=0)

    assert_allclose(
        filament_magnetic_field(OFF_CONDUCTOR_POINTS, with_repeat, 40.0),
        np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0)),
        rtol=1e-13,
    )


def test_single_vertex_has_no_segments_and_no_field() -> None:
    magnetic_field = filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE[:1], 40.0)

    assert magnetic_field.shape == OFF_CONDUCTOR_POINTS.shape
    assert not np.any(magnetic_field)


def test_result_is_a_float64_jax_array_of_the_position_shape() -> None:
    magnetic_field = filament_magnetic_field([[2, 0, 0], [0, 3, 1]], [[0, 0, 0], [0, 0, 1]], 1)

    assert isinstance(magnetic_field, jax.Array)
    assert magnetic_field.dtype == jnp.float64
    assert magnetic_field.shape == (2, 3)


def test_no_field_points_gives_an_empty_result() -> None:
    assert filament_magnetic_field(np.empty((0, 3)), OPEN_POLYLINE, 1.0).shape == (0, 3)


def test_gradient_with_respect_to_coil_current() -> None:
    # B is linear in the current, so d B_z / d I = B_z / I.
    def axial_field(coil_current: jax.Array) -> jax.Array:
        return filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, coil_current)[0, 2]

    expected = float(axial_field(jnp.asarray(40.0))) / 40.0

    assert_allclose(jax.grad(axial_field)(jnp.asarray(40.0)), expected, rtol=1e-13)


def test_gradient_with_respect_to_vertices_matches_finite_differences() -> None:
    def axial_field(filament_vertices: jax.Array) -> jax.Array:
        return filament_magnetic_field(OFF_CONDUCTOR_POINTS, filament_vertices, 40.0)[0, 2]

    gradient = np.asarray(jax.grad(axial_field)(jnp.asarray(OPEN_POLYLINE)))

    step = 1e-6
    finite_difference = np.empty_like(OPEN_POLYLINE)
    for index in np.ndindex(*OPEN_POLYLINE.shape):
        offset = np.zeros_like(OPEN_POLYLINE)
        offset[index] = step
        finite_difference[index] = (
            float(axial_field(jnp.asarray(OPEN_POLYLINE + offset)))
            - float(axial_field(jnp.asarray(OPEN_POLYLINE - offset)))
        ) / (2.0 * step)
    assert np.all(np.isfinite(gradient))
    assert_allclose(gradient, finite_difference, rtol=1e-6, atol=1e-6 * np.abs(gradient).max())


@pytest.mark.parametrize("filament_function", [filament_magnetic_field, filament_vector_potential])
def test_point_on_the_conductor_leaves_the_derivatives_at_another_point(
    filament_function: FilamentFunction,
) -> None:
    # One point on a segment and one on a vertex, beside a point off the coil. Reverse mode
    # passes a zero back through the two points on the conductor, which must leave the
    # derivatives at the third point as they are: the result over the current, to which
    # it is proportional, and central differences in the vertices.
    on_a_segment = 0.5 * (DYADIC_POLYLINE[1] + DYADIC_POLYLINE[2])
    position = jnp.asarray(np.vstack([on_a_segment, OFF_CONDUCTOR_POINTS[0], DYADIC_POLYLINE[3]]))
    coil_current = 40.0

    def off_the_conductor(filament_vertices: FloatArray) -> FloatArray:
        return np.asarray(filament_function(position, filament_vertices, coil_current)[1])

    by_vertices, by_current = jax.jacrev(
        lambda vertices, current: filament_function(position, vertices, current)[1], argnums=(0, 1)
    )(jnp.asarray(DYADIC_POLYLINE), jnp.asarray(coil_current))

    assert_allclose(by_current, off_the_conductor(DYADIC_POLYLINE) / coil_current, rtol=1e-13)
    step = 1e-6
    finite_difference = np.empty((3, *DYADIC_POLYLINE.shape))
    for index in np.ndindex(*DYADIC_POLYLINE.shape):
        offset = np.zeros_like(DYADIC_POLYLINE)
        offset[index] = step
        finite_difference[(slice(None), *index)] = (
            off_the_conductor(DYADIC_POLYLINE + offset)
            - off_the_conductor(DYADIC_POLYLINE - offset)
        ) / (2.0 * step)
    assert_allclose(
        by_vertices, finite_difference, rtol=1e-6, atol=1e-6 * np.abs(finite_difference).max()
    )


@pytest.mark.parametrize("filament_function", [filament_magnetic_field, filament_vector_potential])
@pytest.mark.parametrize("missing", [np.nan, np.inf])
def test_point_that_is_not_finite_leaves_the_derivatives_at_another_point(
    filament_function: Callable[..., jax.Array], missing: float
) -> None:
    # A point that another function hands over can be nan, as one of a field line that
    # has ended is. It gets nan, and the result at the point beside it keeps its
    # derivative with respect to the current, which is the result over the current.
    position = jnp.asarray([OFF_CONDUCTOR_POINTS[0], [missing, 0.0, 0.5]])

    def result(coil_current: jax.Array) -> jax.Array:
        return filament_function(position, OPEN_POLYLINE, coil_current)

    values = np.asarray(result(jnp.asarray(40.0)))
    by_current = np.asarray(jax.jacrev(result)(jnp.asarray(40.0)))

    assert np.all(np.isnan(values[1]))
    assert_allclose(by_current[0], values[0] / 40.0, rtol=1e-13)


@pytest.mark.parametrize("filament_function", [filament_magnetic_field, filament_vector_potential])
@pytest.mark.parametrize("coil_current", [np.nan, np.inf])
def test_current_that_is_not_finite_passes_no_derivative_on(
    filament_function: Callable[..., jax.Array], coil_current: float
) -> None:
    # A product with such a current has it as its derivative with respect to the
    # vertices. The result is not finite and passes none on.
    def result(filament_vertices: jax.Array) -> jax.Array:
        return filament_function(OFF_CONDUCTOR_POINTS, filament_vertices, coil_current)

    values = np.asarray(result(jnp.asarray(OPEN_POLYLINE)))
    by_vertices = np.asarray(jax.jacrev(result)(jnp.asarray(OPEN_POLYLINE)))

    assert not np.any(np.isfinite(values))
    assert_allclose(by_vertices, np.zeros((*values.shape, *OPEN_POLYLINE.shape)), atol=0.0)


def test_compiled_function_matches_the_interpreted_one() -> None:
    compiled = jax.jit(filament_magnetic_field)

    assert_allclose(
        compiled(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0),
        np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0)),
        rtol=1e-13,
    )


@pytest.mark.parametrize(
    ("position", "filament_vertices", "argument_name"),
    [
        ([1.0, 0.0, 0.0], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], "position"),
        ([[1.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], "position"),
        ([[1.0, 0.0, 0.0]], [0.0, 0.0, 0.0], "filament_vertices"),
        ([[1.0, 0.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]], "filament_vertices"),
    ],
)
def test_wrong_shape_raises_value_error(
    position: list[float] | list[list[float]],
    filament_vertices: list[float] | list[list[float]],
    argument_name: str,
) -> None:
    with pytest.raises(ValueError, match=argument_name):
        filament_magnetic_field(position, filament_vertices, 1.0)


def segment_potential(
    distance_along: float, perpendicular_distance: float, length: float, coil_current: float
) -> float:
    """Vector potential of one straight segment, along the direction of its current.

    Derived by direct integration of A = MU_0 I / (4 pi) * integral of dl / |r - r'|.
    With u the distance of the field point along the segment from its start and s its
    perpendicular distance from the line,

        integral from 0 to L of dz / sqrt((u - z)**2 + s**2)
            = asinh((L - u) / s) + asinh(u / s).
    """
    return float(
        MU_0
        * coil_current
        / (4.0 * np.pi)
        * (
            np.arcsinh((length - distance_along) / perpendicular_distance)
            + np.arcsinh(distance_along / perpendicular_distance)
        )
    )


@pytest.mark.parametrize(
    ("distance_along", "perpendicular_distance"),
    [(0.4, 0.7), (-0.9, 0.3), (2.6, 1.5), (0.7, 1.0e-6), (0.7, 5.0e3)],
)
def test_potential_of_a_segment_matches_closed_form(
    distance_along: float, perpendicular_distance: float
) -> None:
    length, coil_current = 1.4, 250.0
    axis = np.array([0.6, 0.48, 0.64])
    normal = np.array([0.8, -0.36, -0.48])
    position = (distance_along * axis + perpendicular_distance * normal)[None, :]
    expected = (
        segment_potential(distance_along, perpendicular_distance, length, coil_current) * axis
    )

    vector_potential = filament_vector_potential(
        position, np.vstack([np.zeros(3), length * axis]), coil_current
    )

    assert_allclose(vector_potential, expected[None, :], rtol=1e-9)


@pytest.mark.parametrize("far_distance", [1.0e8, 1.0e12, 1.0e17, 1.0e25])
def test_potential_far_from_a_single_segment_matches_closed_form(far_distance: float) -> None:
    # On the perpendicular bisector the closed form above is 2 asinh(L / (2 r)).
    length, coil_current = 1.0, 40.0
    axis = np.array([0.6, 0.48, 0.64])
    radial = np.array([0.8, -0.36, -0.48])
    expected = segment_potential(0.5 * length, far_distance, length, coil_current) * axis

    vector_potential = filament_vector_potential(
        (far_distance * radial)[None, :],
        np.vstack([-0.5 * length * axis, 0.5 * length * axis]),
        coil_current,
    )

    assert_allclose(vector_potential, expected[None, :], rtol=1e-12)


def test_potential_on_the_extension_of_a_segment_matches_closed_form() -> None:
    # At a distance D beyond the end of a segment of length L, on its line,
    # the integral of dz / (L + D - z) from 0 to L is log((L + D) / D).
    length, beyond, coil_current = 1.0, 2.0, 40.0
    expected = MU_0 * coil_current / (4.0 * np.pi) * np.log((length + beyond) / beyond)

    vector_potential = filament_vector_potential(
        [[0.0, 0.0, length + beyond]], [[0.0, 0.0, 0.0], [0.0, 0.0, length]], coil_current
    )

    assert_allclose(vector_potential, [[0.0, 0.0, expected]], rtol=1e-13)


def test_potential_difference_beside_a_long_wire() -> None:
    # The field of an infinite wire is MU_0 I / (2 pi s) around it (Griffiths Eq. 5.38).
    # With A along the wire, B = curl A gives B_phi = -dA_z/ds, so
    # A_z(s_1) - A_z(s_2) = MU_0 I / (2 pi) * log(s_2 / s_1). The potential itself
    # diverges with the length of the wire; only this difference has a limit.
    near, far, coil_current = 0.02, 0.07, 1.5e4
    half_length = 1.0e6
    expected = MU_0 * coil_current / (2.0 * np.pi) * np.log(far / near)

    vector_potential = np.asarray(
        filament_vector_potential(
            [[near, 0.0, 0.0], [0.0, far, 0.0]],
            [[0.0, 0.0, -half_length], [0.0, 0.0, half_length]],
            coil_current,
        )
    )

    assert_allclose(vector_potential[0, 2] - vector_potential[1, 2], expected, rtol=1e-9)
    assert not np.any(vector_potential[:, :2])


@pytest.mark.parametrize("point", OFF_CONDUCTOR_POINTS)
def test_curl_of_the_potential_is_the_magnetic_field(point: FloatArray) -> None:
    # B = curl A holds segment by segment, so it holds for an open polyline too.
    curl = curl_from_jacobian(jacobian_at(filament_vector_potential, OPEN_POLYLINE, point))

    magnetic_field = filament_magnetic_field(point[None, :], OPEN_POLYLINE, 1.0e3)

    assert_allclose(curl[None, :], magnetic_field, rtol=1e-11)


@pytest.mark.parametrize("point", OFF_CONDUCTOR_POINTS)
def test_divergence_of_the_potential_is_zero_for_a_closed_coil(point: FloatArray) -> None:
    # div A = MU_0 I / (4 pi) * (1 / R_start - 1 / R_end) summed over the segments, which
    # cancels only when the coil closes (the Coulomb gauge of a steady current).
    closed_coil = np.vstack([OPEN_POLYLINE, OPEN_POLYLINE[:1]])
    jacobian = jacobian_at(filament_vector_potential, closed_coil, point)

    assert abs(np.trace(jacobian)) < 1e-12 * np.linalg.norm(jacobian)


def test_potential_vanishes_on_the_axis_of_a_regular_polygon() -> None:
    # Every side is equally far from a point on the axis, so the sides contribute
    # equal multiples of their direction vectors, which sum to zero around the polygon.
    polygon = regular_polygon(0.5, 7)
    side_scale = MU_0 * 1200.0 / (4.0 * np.pi)

    vector_potential = filament_vector_potential([[0.0, 0.0, 0.25]], polygon, 1200.0)

    assert_allclose(vector_potential, np.zeros((1, 3)), atol=1e-14 * side_scale)


def test_far_potential_is_that_of_a_magnetic_dipole() -> None:
    # Griffiths Eq. 5.85: A = MU_0 / (4 pi) * m x r_hat / r**2, with the dipole moment m
    # of a planar loop equal to its current times its area, along the normal set by the
    # right-hand rule. The next multipole is smaller by (R / r)**2, which is 1e-6 here.
    circumradius, side_count, coil_current = 1.0, 6, 3.0e3
    area = 0.5 * side_count * circumradius**2 * np.sin(2 * np.pi / side_count)
    dipole_moment = np.array([0.0, 0.0, coil_current * area])
    directions = np.array([[1.0, 0.0, 0.0], [0.6, -0.48, 0.64], [-0.36, 0.8, -0.48]])
    expected = MU_0 / (4.0 * np.pi * 1.0e6) * np.cross(dipole_moment, directions)

    vector_potential = filament_vector_potential(
        1.0e3 * directions, regular_polygon(circumradius, side_count), coil_current
    )

    assert_allclose(vector_potential, expected, rtol=1e-5, atol=1e-5 * np.abs(expected).max())


def test_potential_is_linear_in_coil_current() -> None:
    unit_current_potential = np.asarray(
        filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 1.0)
    )

    for coil_current in (3.7e4, -2.0, 1e-30, 1e30):
        assert_allclose(
            filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, coil_current),
            coil_current * unit_current_potential,
            rtol=1e-13,
        )
    assert not np.any(filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 0.0))


def test_potential_rotates_and_reflects_as_a_vector() -> None:
    # A is a polar vector: it follows the coil under a rotation and under a reflection,
    # without the sign change that the field has under a reflection.
    reflection = np.diag([1.0, 1.0, -1.0])
    reference = np.asarray(filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0))

    for transform in (ROTATION, reflection):
        transformed = filament_vector_potential(
            OFF_CONDUCTOR_POINTS @ transform.T, OPEN_POLYLINE @ transform.T, 40.0
        )
        assert_allclose(transformed, reference @ transform.T, rtol=1e-12, atol=1e-18)


def test_potential_is_unchanged_by_translation_and_reversed_with_the_current() -> None:
    shift = np.array([3.0, -7.0, 11.0])
    reference = np.asarray(filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0))

    shifted = filament_vector_potential(OFF_CONDUCTOR_POINTS + shift, OPEN_POLYLINE + shift, 40.0)
    reversed_coil = filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE[::-1], 40.0)

    assert_allclose(shifted, reference, rtol=1e-11, atol=1e-18)
    assert_allclose(reversed_coil, -reference, rtol=1e-13)


def test_potential_of_a_polyline_is_the_sum_of_its_parts() -> None:
    whole = filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0)
    first_part = np.asarray(
        filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE[:3], 40.0)
    )
    second_part = np.asarray(
        filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE[2:], 40.0)
    )

    assert_allclose(whole, first_part + second_part, rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("length_scale", [1e-30, 1e30])
def test_potential_does_not_depend_on_the_length_scale(length_scale: float) -> None:
    # A = MU_0 I / (4 pi) * integral of dl / |r - r'| is unchanged when every length is
    # scaled by the same factor.
    reference = np.asarray(filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0))

    scaled = filament_vector_potential(
        length_scale * OFF_CONDUCTOR_POINTS, length_scale * OPEN_POLYLINE, 40.0
    )

    assert_allclose(scaled, reference, rtol=1e-12)


@pytest.mark.parametrize("shift", [0.0, 1024.0, -1048576.0])
@pytest.mark.parametrize("fraction", [0.125, 0.25, 0.5, 0.875])
def test_potential_exactly_on_a_slanted_segment_is_nan(shift: float, fraction: float) -> None:
    coil = DYADIC_POLYLINE + shift
    on_a_segment = coil[1] + fraction * (coil[2] - coil[1])
    position = np.vstack([on_a_segment, coil[3], OFF_CONDUCTOR_POINTS[0] + shift])

    vector_potential = np.asarray(filament_vector_potential(position, coil, 40.0))

    assert np.all(np.isnan(vector_potential[:2]))
    assert np.all(np.isfinite(vector_potential[2]))


def test_potential_ignores_a_repeated_vertex_and_is_zero_for_a_single_vertex() -> None:
    with_repeat = np.insert(OPEN_POLYLINE, 2, OPEN_POLYLINE[2], axis=0)

    assert_allclose(
        filament_vector_potential(OFF_CONDUCTOR_POINTS, with_repeat, 40.0),
        np.asarray(filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE, 40.0)),
        rtol=1e-13,
    )
    single_vertex = filament_vector_potential(OFF_CONDUCTOR_POINTS, OPEN_POLYLINE[:1], 40.0)
    assert single_vertex.shape == OFF_CONDUCTOR_POINTS.shape
    assert not np.any(single_vertex)


def test_derivative_of_the_potential_with_respect_to_a_repeated_vertex() -> None:
    # A segment dl that is short against its distance r from the field point has the
    # potential MU_0 I dl / (4 pi r), by the integral that `segment_potential` states. So the
    # potential of a vertex that is repeated changes with the second of the two by
    # MU_0 I / (4 pi r) times the unit matrix, and with the first by minus that.
    coil_current = 40.0
    vertex, point = OPEN_POLYLINE[2], OFF_CONDUCTOR_POINTS[0]

    def potential(filament_vertices: jax.Array) -> jax.Array:
        return filament_vector_potential(point[None, :], filament_vertices, coil_current)[0]

    derivative = jax.jit(jax.jacrev(potential))(jnp.asarray([vertex, vertex]))

    expected = MU_0 * coil_current / (4.0 * np.pi * np.linalg.norm(point - vertex)) * np.eye(3)
    assert_allclose(derivative[:, 1], expected, rtol=1e-13, atol=1e-13 * np.max(expected))
    assert_allclose(derivative[:, 0], -expected, rtol=1e-13, atol=1e-13 * np.max(expected))


def test_potential_is_a_float64_jax_array_and_validates_its_arguments() -> None:
    vector_potential = filament_vector_potential([[2, 0, 0], [0, 3, 1]], [[0, 0, 0], [0, 0, 1]], 1)

    assert isinstance(vector_potential, jax.Array)
    assert vector_potential.dtype == jnp.float64
    assert vector_potential.shape == (2, 3)
    with pytest.raises(ValueError, match="position"):
        filament_vector_potential([1.0, 0.0, 0.0], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], 1.0)
    with pytest.raises(ValueError, match="filament_vertices"):
        filament_vector_potential([[1.0, 0.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]], 1.0)


def test_gradient_of_the_potential_with_respect_to_vertices_is_finite() -> None:
    # Includes a repeated vertex, whose zero-length segment must not spoil the gradient.
    with_repeat = np.insert(OPEN_POLYLINE, 2, OPEN_POLYLINE[2], axis=0)

    def potential_component(filament_vertices: jax.Array) -> jax.Array:
        return filament_vector_potential(OFF_CONDUCTOR_POINTS, filament_vertices, 40.0)[0, 2]

    gradient = np.asarray(jax.grad(potential_component)(jnp.asarray(with_repeat)))
    compiled = jax.jit(filament_vector_potential)(OFF_CONDUCTOR_POINTS, with_repeat, 40.0)

    assert np.all(np.isfinite(gradient))
    assert_allclose(
        compiled,
        np.asarray(filament_vector_potential(OFF_CONDUCTOR_POINTS, with_repeat, 40.0)),
        rtol=1e-13,
    )
