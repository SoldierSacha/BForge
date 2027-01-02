"""Tests of the points, the normal, the element areas and the average radii of a boundary.

The boundary is the Fourier series of J. Lion et al., Nucl. Fusion 61, 126021 (2021),
Eqs. (1) and (2), and its normal is that of M. Landreman and E. Paul, arXiv:1803.03187,
Eqs. (16) and (C1). Expected values are closed forms of a torus, also with a term of a
high toroidal order, and of a rotating ellipse, points worked out by hand, the series as a
test writes it out term by term, and the tangents that JAX takes from that series. None
comes from the code under test.

The cases and the tolerances of the tests named after section 14.1 of
``docs/validation.md`` were committed there before this code existed. The comparison
with SIMSOPT is in ``tests/test_stage_two_validation.py``.

Of the invariants CLAUDE.md lists, symmetry applies and is tested: a boundary scaled as
a whole, and a torus, whose elements follow the number of field periods through the step
of the grid alone. The symmetry of a stellarator is that of the series, which the tests
check term by term: the image of a point of half a field period under the half turn
about the x axis is in the other half, where the functions give no point. Linearity in
``coil_current``, zero divergence and the far-field limit do not apply: the functions
give a surface and no field.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from bforge import surface_element_area, surface_normal, surface_position
from bforge.surface import _average_radii, _surface_area_vector

FloatArray = NDArray[np.float64]
SurfaceFunction = Callable[..., jax.Array]

TORUS_MAJOR_RADIUS = 3.0
TORUS_MINOR_RADIUS = 1.0
# Entry [m, n + N] holds R_mn and Z_mn. A torus has the poloidal orders 0 and 1 and the
# toroidal order 0 alone.
TORUS: FloatArray = np.array(
    [[[TORUS_MAJOR_RADIUS, 0.0]], [[TORUS_MINOR_RADIUS, TORUS_MINOR_RADIUS]]]
)

ELLIPSE_MAJOR_RADIUS = 1.0
ELLIPSE_MEAN_RADIUS = 0.22
ELLIPSE_AMPLITUDE = 0.07
ELLIPSE_FIELD_PERIODS = 2
# R = R0 + a cos(theta) + e cos(theta - Np phi) and Z = a sin(theta) - e sin(theta -
# Np phi): at phi = 0 an ellipse of semi-axes a + e along R and a - e along Z, which
# turns by half a turn in each field period.
ROTATING_ELLIPSE: FloatArray = np.array(
    [
        [[0.0, 0.0], [ELLIPSE_MAJOR_RADIUS, 0.0], [0.0, 0.0]],
        [
            [0.0, 0.0],
            [ELLIPSE_MEAN_RADIUS, ELLIPSE_MEAN_RADIUS],
            [ELLIPSE_AMPLITUDE, -ELLIPSE_AMPLITUDE],
        ],
    ]
)

# A boundary with no symmetry beyond that of a stellarator: poloidal orders 0 to 2 and
# toroidal orders -1 to 1, every coefficient different from zero but Z_00, which
# multiplies the sine of zero.
GENERIC_FIELD_PERIODS = 3
GENERIC_BOUNDARY: FloatArray = np.array(
    [
        [[0.02, 0.01], [1.0, 0.0], [0.05, -0.04]],
        [[0.03, 0.02], [0.25, 0.3], [-0.06, 0.05]],
        [[0.004, -0.006], [0.02, -0.015], [0.01, 0.008]],
    ]
)
GENERIC_GRID = (7, 5)


def grid_angles(
    field_period_count: int, poloidal_point_count: int, toroidal_point_count: int
) -> tuple[FloatArray, FloatArray]:
    """Poloidal and toroidal angle of each point of half a field period, in rad.

    The poloidal angles are 2 pi j / Ntheta and the toroidal ones (k + 1/2) pi /
    (Np Nphi), and the toroidal index changes fastest.
    """
    poloidal = 2.0 * np.pi * np.arange(poloidal_point_count) / poloidal_point_count
    toroidal = (
        np.pi
        * (np.arange(toroidal_point_count) + 0.5)
        / (field_period_count * toroidal_point_count)
    )
    return np.repeat(poloidal, toroidal_point_count), np.tile(toroidal, poloidal_point_count)


def series_position(
    coefficients: jax.Array | FloatArray,
    field_period_count: int,
    poloidal_angle: jax.Array,
    toroidal_angle: jax.Array,
) -> jax.Array:
    """One point of a boundary, in m, from Eqs. (1) and (2) of Lion et al., term by term."""
    toroidal_order_count = (coefficients.shape[1] - 1) // 2
    radius = jnp.asarray(0.0)
    height = jnp.asarray(0.0)
    for poloidal_order in range(coefficients.shape[0]):
        for toroidal_order in range(-toroidal_order_count, toroidal_order_count + 1):
            phase = (
                poloidal_order * poloidal_angle
                - field_period_count * toroidal_order * toroidal_angle
            )
            term = coefficients[poloidal_order, toroidal_order + toroidal_order_count]
            radius = radius + term[0] * jnp.cos(phase)
            height = height + term[1] * jnp.sin(phase)
    return jnp.stack([radius * jnp.cos(toroidal_angle), radius * jnp.sin(toroidal_angle), height])


def whole_surface_area_and_volume(
    coefficients: FloatArray,
    field_period_count: int,
    poloidal_point_count: int,
    toroidal_point_count: int,
) -> tuple[float, float]:
    """Area, in m^2, and volume, in m^3, that the three functions give for a whole boundary.

    The volume is that of the divergence theorem: a third of the sum of r . n dS. Both
    sums are 2 Np times those over the points of half a field period.
    """
    grid = (field_period_count, poloidal_point_count, toroidal_point_count)
    position = np.asarray(surface_position(coefficients, *grid))
    normal = np.asarray(surface_normal(coefficients, *grid))
    element_area = np.asarray(surface_element_area(coefficients, *grid))
    area = 2.0 * field_period_count * np.sum(element_area)
    volume = (
        2.0 * field_period_count * np.sum(np.sum(position * normal, axis=1) * element_area) / 3.0
    )
    return float(area), float(volume)


# Section 14.1 of docs/validation.md: closed forms, at tolerances fixed before the code.


@pytest.mark.parametrize("field_period_count", [1, 2, 5])
@pytest.mark.parametrize("grid", [(3, 1), (8, 5), (16, 4)])
def test_torus_has_its_area_and_its_volume(field_period_count: int, grid: tuple[int, int]) -> None:
    # A torus of major radius R0 and minor radius a has the area 4 pi^2 a R0 and the
    # volume 2 pi^2 a^2 R0. The summands are of order 2 at most in the poloidal angle,
    # so 3 poloidal points sum them exactly.
    area, volume = whole_surface_area_and_volume(TORUS, field_period_count, *grid)

    assert_allclose(area, 4.0 * np.pi**2 * TORUS_MINOR_RADIUS * TORUS_MAJOR_RADIUS, rtol=1e-13)
    assert_allclose(volume, 2.0 * np.pi**2 * TORUS_MINOR_RADIUS**2 * TORUS_MAJOR_RADIUS, rtol=1e-13)


@pytest.mark.parametrize("grid", [(4, 2), (12, 5)])
def test_rotating_ellipse_has_its_volume(grid: tuple[int, int]) -> None:
    # In every plane through the axis the cross-section is an ellipse of semi-axes
    # a + e and a - e about the point at the major radius R0, so its area is
    # pi (a^2 - e^2) and its centroid is at R0. The volume is the integral over the
    # toroidal angle of the area times the radius of the centroid:
    # 2 pi^2 R0 (a^2 - e^2). With the sign of Z_11 reversed the cross-section would be
    # a circle of varying radius and the volume 2 pi^2 R0 (a^2 + e^2), 23% more.
    _, volume = whole_surface_area_and_volume(ROTATING_ELLIPSE, ELLIPSE_FIELD_PERIODS, *grid)

    expected = (
        2.0 * np.pi**2 * ELLIPSE_MAJOR_RADIUS * (ELLIPSE_MEAN_RADIUS**2 - ELLIPSE_AMPLITUDE**2)
    )
    assert_allclose(volume, expected, rtol=1e-13)


def generic_tangents() -> tuple[FloatArray, FloatArray]:
    """Derivatives of the generic boundary with respect to its two angles, taken by JAX."""
    poloidal_angle, toroidal_angle = grid_angles(GENERIC_FIELD_PERIODS, *GENERIC_GRID)

    def position(angles: jax.Array) -> jax.Array:
        return series_position(GENERIC_BOUNDARY, GENERIC_FIELD_PERIODS, angles[0], angles[1])

    jacobian = np.asarray(
        jax.vmap(jax.jacfwd(position))(jnp.stack([poloidal_angle, toroidal_angle], axis=1))
    )
    return jacobian[:, :, 0], jacobian[:, :, 1]


def test_normal_is_perpendicular_to_both_tangents_and_points_outward() -> None:
    poloidal_tangent, toroidal_tangent = generic_tangents()

    normal = np.asarray(surface_normal(GENERIC_BOUNDARY, GENERIC_FIELD_PERIODS, *GENERIC_GRID))

    for tangent in (poloidal_tangent, toroidal_tangent):
        unit_tangent = tangent / np.linalg.norm(tangent, axis=1)[:, None]
        assert_allclose(np.sum(normal * unit_tangent, axis=1), 0.0, atol=1e-12)
    assert_allclose(np.linalg.norm(normal, axis=1), 1.0, rtol=1e-12)
    # The normal is along dr/dphi x dr/dtheta, which points away from the magnetic axis
    # where the poloidal angle turns counter-clockwise in the plane of R and Z.
    assert np.all(np.sum(normal * np.cross(toroidal_tangent, poloidal_tangent), axis=1) > 0.0)
    position = np.asarray(surface_position(GENERIC_BOUNDARY, GENERIC_FIELD_PERIODS, *GENERIC_GRID))
    toroidal_angle = np.arctan2(position[:, 1], position[:, 0])
    axis = np.stack([np.cos(toroidal_angle), np.sin(toroidal_angle), np.zeros_like(toroidal_angle)])
    assert np.all(np.sum(normal * (position - axis.T), axis=1) > 0.0)


def test_element_area_is_the_product_of_the_tangents_times_the_steps_of_the_grid() -> None:
    poloidal_tangent, toroidal_tangent = generic_tangents()
    poloidal_point_count, toroidal_point_count = GENERIC_GRID
    steps = (2.0 * np.pi / poloidal_point_count) * (
        np.pi / (GENERIC_FIELD_PERIODS * toroidal_point_count)
    )

    element_area = surface_element_area(GENERIC_BOUNDARY, GENERIC_FIELD_PERIODS, *GENERIC_GRID)

    expected = np.linalg.norm(np.cross(toroidal_tangent, poloidal_tangent), axis=1) * steps
    assert_allclose(element_area, expected, rtol=1e-12)


# The points, from the series and by hand.


def test_points_are_those_of_the_series_written_out() -> None:
    poloidal_angle, toroidal_angle = grid_angles(GENERIC_FIELD_PERIODS, *GENERIC_GRID)
    expected = np.array(
        [
            series_position(GENERIC_BOUNDARY, GENERIC_FIELD_PERIODS, poloidal, toroidal)
            for poloidal, toroidal in zip(poloidal_angle, toroidal_angle, strict=True)
        ]
    )

    position = surface_position(GENERIC_BOUNDARY, GENERIC_FIELD_PERIODS, *GENERIC_GRID)

    assert_allclose(position, expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize(
    ("toroidal_order", "expected_height"),
    [(1, -0.2), (-1, 0.2)],
    ids=["against the toroidal angle", "with the toroidal angle"],
)
def test_one_helical_term_is_at_the_phase_of_the_series(
    toroidal_order: int, expected_height: float
) -> None:
    # R = 1 + b cos(theta - Np n phi) and Z = b sin(theta - Np n phi), with b = 0.2 m
    # and three field periods. One toroidal point is at phi = pi / 6, where Np phi is a
    # quarter turn. At theta = 0 the phase is then minus a quarter turn for n = 1 and
    # plus a quarter turn for n = -1: R = 1 m and Z = -b or +b.
    coefficients = np.zeros((2, 3, 2))
    coefficients[0, 1, 0] = 1.0
    coefficients[1, 1 + toroidal_order] = [0.2, 0.2]

    position = surface_position(coefficients, 3, 4, 1)

    expected = [np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), expected_height]
    assert_allclose(position[0], expected, rtol=1e-13)


def test_the_last_axis_holds_the_radius_first_and_the_height_second() -> None:
    # R = 2 + 0.5 cos(theta) and Z = 0.1 sin(theta): at theta = pi / 2, the second of
    # four poloidal points, R = 2 m and Z = 0.1 m. With one field period and one
    # toroidal point, phi is a quarter turn, so the point is (0, 2, 0.1) m.
    coefficients = np.array([[[2.0, 0.0]], [[0.5, 0.1]]])

    position = surface_position(coefficients, 1, 4, 1)

    assert_allclose(position[1], [0.0, 2.0, 0.1], rtol=1e-13, atol=1e-14)


def test_points_run_through_the_toroidal_angle_first() -> None:
    # Two poloidal and three toroidal points of the torus, with one field period: the
    # toroidal angles pi / 6, pi / 2 and 5 pi / 6 at theta = 0, where R = R0 + a, and
    # then the same at theta = pi, where R = R0 - a.
    position = surface_position(TORUS, 1, 2, 3)

    toroidal_angle = np.array([np.pi / 6.0, np.pi / 2.0, 5.0 * np.pi / 6.0])
    direction = np.stack([np.cos(toroidal_angle), np.sin(toroidal_angle), np.zeros(3)], axis=1)
    expected = np.concatenate(
        [
            (TORUS_MAJOR_RADIUS + TORUS_MINOR_RADIUS) * direction,
            (TORUS_MAJOR_RADIUS - TORUS_MINOR_RADIUS) * direction,
        ]
    )
    assert_allclose(position, expected, rtol=1e-13, atol=1e-14)


def test_normal_and_element_area_of_a_torus() -> None:
    # On a torus the outward normal is (cos(theta) cos(phi), cos(theta) sin(phi),
    # sin(theta)), and the element of area a (R0 + a cos(theta)) dtheta dphi.
    field_period_count, poloidal_point_count, toroidal_point_count = 2, 6, 3
    grid = (field_period_count, poloidal_point_count, toroidal_point_count)
    poloidal_angle, toroidal_angle = grid_angles(*grid)

    normal = surface_normal(TORUS, *grid)
    element_area = surface_element_area(TORUS, *grid)

    expected_normal = np.stack(
        [
            np.cos(poloidal_angle) * np.cos(toroidal_angle),
            np.cos(poloidal_angle) * np.sin(toroidal_angle),
            np.sin(poloidal_angle),
        ],
        axis=1,
    )
    steps = (2.0 * np.pi / poloidal_point_count) * (
        np.pi / (field_period_count * toroidal_point_count)
    )
    expected_area = (
        TORUS_MINOR_RADIUS
        * (TORUS_MAJOR_RADIUS + TORUS_MINOR_RADIUS * np.cos(poloidal_angle))
        * steps
    )
    assert_allclose(normal, expected_normal, rtol=1e-13, atol=1e-14)
    assert_allclose(element_area, expected_area, rtol=1e-13)


def test_one_poloidal_point_stands_for_the_whole_turn() -> None:
    # The point is on the outer side of the torus, theta = 0, so its element is
    # a (R0 + a) = 4 m^2 times the turn 2 pi and the half field period pi.
    element_area = jax.jit(surface_element_area, static_argnums=(1, 2, 3))(TORUS, 1, 1, 1)

    assert_allclose(element_area, [8.0 * np.pi**2], rtol=1e-13)


def test_average_radii_of_a_surface_with_a_high_toroidal_order() -> None:
    # With the terms of the torus and 0.1 m at the poloidal order 1 and the toroidal order
    # 12, R + i Z = 3 + exp(i theta) (1 + 0.1 exp(-12 i phi)). Every cross-section is a circle
    # about R = 3 m, with the squared radius 1.01 + 0.2 cos(12 phi) m^2. The squared average
    # minor radius is the mean of that over the toroidal angle, 1.01 m^2, and the volume is
    # 2 pi 3 m times the mean area, so the average major radius is 3 m.
    boundary = np.zeros((2, 25, 2))
    boundary[:, 12] = TORUS[:, 0]
    boundary[1, 24] = 0.1

    major_radius, minor_radius = jax.jit(_average_radii, static_argnums=1)(boundary, 1)

    assert_allclose(major_radius, TORUS_MAJOR_RADIUS, rtol=1e-13)
    assert_allclose(minor_radius, np.sqrt(1.01), rtol=1e-13)


# Symmetry.


def test_boundary_scales_as_a_whole() -> None:
    # A boundary whose coefficients are all three times larger has points three times
    # farther from the origin, the same normals and elements nine times larger.
    grid = (GENERIC_FIELD_PERIODS, *GENERIC_GRID)

    assert_allclose(
        surface_position(3.0 * GENERIC_BOUNDARY, *grid),
        3.0 * np.asarray(surface_position(GENERIC_BOUNDARY, *grid)),
        rtol=1e-13,
    )
    assert_allclose(
        surface_normal(3.0 * GENERIC_BOUNDARY, *grid),
        surface_normal(GENERIC_BOUNDARY, *grid),
        rtol=1e-12,
        atol=1e-13,
    )
    assert_allclose(
        surface_element_area(3.0 * GENERIC_BOUNDARY, *grid),
        9.0 * np.asarray(surface_element_area(GENERIC_BOUNDARY, *grid)),
        rtol=1e-13,
    )


def test_element_of_a_torus_halves_when_the_field_periods_double() -> None:
    # A torus has no term that depends on the toroidal angle, so the number of field
    # periods sets the toroidal step of the grid and nothing else: with twice the field
    # periods, half a field period is half as long and every element half as large.
    one_period = np.asarray(surface_element_area(TORUS, 1, 6, 5))
    two_periods = np.asarray(surface_element_area(TORUS, 2, 6, 5))

    assert_allclose(two_periods, 0.5 * one_period, rtol=1e-13)


# JAX: derivatives, compilation and types.


def test_derivative_of_the_area_of_a_torus_is_that_of_its_closed_form() -> None:
    # The area of half a field period of a torus is 2 pi^2 a R0 / Np. Its derivative
    # with respect to R_00 is 2 pi^2 a / Np, and with respect to R_10 and Z_10 together,
    # which is the minor radius, 2 pi^2 R0 / Np.
    field_period_count = 2

    def half_period_area(coefficients: jax.Array) -> jax.Array:
        return jnp.sum(surface_element_area(coefficients, field_period_count, 8, 3))

    gradient = np.asarray(jax.grad(half_period_area)(jnp.asarray(TORUS)))

    assert_allclose(
        gradient[0, 0, 0], 2.0 * np.pi**2 * TORUS_MINOR_RADIUS / field_period_count, rtol=1e-12
    )
    assert_allclose(
        gradient[1, 0, 0] + gradient[1, 0, 1],
        2.0 * np.pi**2 * TORUS_MAJOR_RADIUS / field_period_count,
        rtol=1e-12,
    )


@pytest.mark.parametrize("function", [surface_position, surface_normal, surface_element_area])
def test_functions_compile(function: SurfaceFunction) -> None:
    compiled = jax.jit(
        lambda coefficients: function(coefficients, GENERIC_FIELD_PERIODS, *GENERIC_GRID)
    )

    assert_allclose(
        compiled(GENERIC_BOUNDARY),
        function(GENERIC_BOUNDARY, GENERIC_FIELD_PERIODS, *GENERIC_GRID),
        rtol=1e-13,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    ("function", "shape"),
    [(surface_position, (6, 3)), (surface_normal, (6, 3)), (surface_element_area, (6,))],
)
def test_results_are_float64(function: SurfaceFunction, shape: tuple[int, ...]) -> None:
    integer_torus = [[[3, 0]], [[1, 1]]]

    for coefficients in (integer_torus, np.asarray(integer_torus, dtype=np.float32)):
        result = function(coefficients, 2, 3, 2)

        assert isinstance(result, jax.Array)
        assert result.dtype == jnp.float64
        assert result.shape == shape


# Arguments outside the domain.


@pytest.mark.parametrize(
    ("poloidal_point_count", "toroidal_point_count"), [(0, 4), (4, 0), (-2, 4), (4, -1), (0, 0)]
)
def test_no_points_give_empty_results(poloidal_point_count: int, toroidal_point_count: int) -> None:
    grid = (2, poloidal_point_count, toroidal_point_count)

    assert surface_position(TORUS, *grid).shape == (0, 3)
    assert surface_normal(TORUS, *grid).shape == (0, 3)
    assert surface_element_area(TORUS, *grid).shape == (0,)


def test_no_field_periods_give_nan() -> None:
    assert np.all(np.isnan(np.asarray(surface_position(TORUS, 0, 4, 3))[:, :2]))
    assert np.all(np.isnan(np.asarray(surface_normal(TORUS, 0, 4, 3))))
    assert np.all(np.isnan(np.asarray(surface_element_area(TORUS, 0, 4, 3))))


def test_boundary_without_extent_has_no_normal() -> None:
    # The term R_00 alone is a circle about the axis: every element has no area, and
    # the normal is not defined.
    circle = np.array([[[2.0, 0.0]]])

    assert_allclose(surface_element_area(circle, 2, 4, 3), np.zeros(12), atol=1e-300)
    assert np.all(np.isnan(np.asarray(surface_normal(circle, 2, 4, 3))))
    # The area is the length of a vector that vanishes here, which has no derivative at
    # zero. This area is zero whatever the two coefficients are, and the derivative is
    # returned as zero.
    gradient = jax.grad(lambda coefficients: jnp.sum(surface_element_area(coefficients, 2, 4, 3)))(
        jnp.asarray(circle)
    )
    assert_allclose(gradient, np.zeros_like(circle), atol=0.0)


# A vector that is made of rounding has no direction: item 6 of issue 118.


def documented_rounding_of_the_area_vector(
    coefficients: FloatArray, field_periods: int, poloidal_count: int, toroidal_count: int
) -> FloatArray:
    """The bound of the Notes of `surface_normal`, written out term by term."""
    half_epsilon = 0.5 * float(np.finfo(np.float64).eps)
    toroidal_limit = coefficients.shape[1] // 2
    term_count = coefficients.shape[0] * coefficients.shape[1]
    bounds = []
    for poloidal_index in range(poloidal_count):
        for toroidal_index in range(toroidal_count):
            poloidal_angle = 2.0 * np.pi * poloidal_index / poloidal_count
            period_angle = np.pi * (toroidal_index + 0.5) / toroidal_count
            toroidal_angle = period_angle / field_periods
            # The radius, its two derivatives and those of the height, and their errors.
            value = np.zeros(5)
            error = np.zeros(5)
            for poloidal_order in range(coefficients.shape[0]):
                for column in range(coefficients.shape[1]):
                    toroidal_order = column - toroidal_limit
                    radius_term, height_term = coefficients[poloidal_order, column]
                    phase = poloidal_order * poloidal_angle - toroidal_order * period_angle
                    rate = field_periods * toroidal_order
                    weight = half_epsilon * (
                        5.0 * (poloidal_order * poloidal_angle + abs(toroidal_order) * period_angle)
                        + 4.0
                        + term_count
                    )
                    value += [
                        radius_term * np.cos(phase),
                        -poloidal_order * radius_term * np.sin(phase),
                        poloidal_order * height_term * np.cos(phase),
                        rate * radius_term * np.sin(phase),
                        -rate * height_term * np.cos(phase),
                    ]
                    error += weight * np.abs(
                        [
                            radius_term,
                            poloidal_order * radius_term,
                            poloidal_order * height_term,
                            rate * radius_term,
                            rate * height_term,
                        ]
                    )
            radius, radius_poloidal, height_poloidal, radius_toroidal, height_toroidal = value
            turn = half_epsilon * (4.0 * toroidal_angle + 3.0)
            poloidal_error = 1.5 * (error[1] + turn * abs(radius_poloidal)) + error[2]
            radial_size = abs(radius_toroidal) + abs(radius)
            radial_error = error[3] + error[0] + (turn + half_epsilon) * radial_size
            toroidal_error = 1.5 * radial_error + error[4]
            poloidal_length = np.hypot(radius_poloidal, height_poloidal)
            toroidal_length = np.sqrt(radius_toroidal**2 + radius**2 + height_toroidal**2)
            bounds.append(
                toroidal_error * poloidal_length
                + toroidal_length * poloidal_error
                + 3.0 * half_epsilon * toroidal_length * poloidal_length
            )
    return np.array(bounds)


def test_rounding_bound_of_the_normal_is_that_of_the_docstring() -> None:
    grid = (ELLIPSE_FIELD_PERIODS, 6, 4)
    bound = _surface_area_vector(ROTATING_ELLIPSE, *grid)[2]

    assert_allclose(
        bound, documented_rounding_of_the_area_vector(ROTATING_ELLIPSE, *grid), rtol=1e-9
    )


def test_flat_ring_has_no_normal_at_its_edges() -> None:
    # R = 3 + cos(theta) and Z = 0. The poloidal derivative is -sin(theta) along the
    # radius: zero at the outer edge, and at the inner edge the sine of an angle that is
    # pi to rounding, 1.2e-16, where issue 118 found the normal (0, 0, 1). Between the
    # edges the ring is flat, and its normal is along z.
    flat_ring = np.array([[[3.0, 0.0]], [[1.0, 0.0]]])
    normal = np.asarray(surface_normal(flat_ring, 1, 4, 1))

    assert np.all(np.isnan(normal[[0, 2]]))
    assert_allclose(normal[[1, 3]], [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], rtol=0.0, atol=1e-15)


def test_normal_is_nan_where_the_area_vector_is_within_the_bound_of_the_docstring() -> None:
    # Rings that are flat but for a height of 3e-17 to 3e-13 m, with a major radius that
    # changes with the toroidal angle: where the radius does not change with the poloidal
    # angle, the area vector is that height times the radius, which is of the size of its
    # bound: within it at some points and beyond it at others. The right-hand side is that
    # of the Notes, written out term by term. The left-hand side is the cross product of
    # the two derivatives as the library forms it.
    rng = np.random.default_rng(118)
    just_within = just_beyond = 0
    for _ in range(100):
        grid = (int(rng.choice([1, 2, 5])), int(rng.choice([4, 6, 8, 12])), int(rng.integers(1, 4)))
        ring = np.zeros((3, 3, 2))
        ring[0, 1, 0] = 3.0 + 0.3 * rng.normal()
        ring[1, 1] = [1.0, 10.0 ** rng.uniform(-16.5, -12.5)]
        ring[2, 1, 0] = 0.1 * rng.normal()
        ring[0, 2, 0] = 0.05 * rng.normal()

        ratio = np.linalg.norm(
            np.asarray(_surface_area_vector(ring, *grid)[0]), axis=1
        ) / documented_rounding_of_the_area_vector(ring, *grid)
        is_nan = np.isnan(np.asarray(surface_normal(ring, *grid))).all(axis=1)
        # An area vector within 1e-6 of its bound may round to either side of it.
        is_clear = np.abs(ratio - 1.0) >= 1.0e-6
        assert_array_equal(is_nan[is_clear], (ratio <= 1.0)[is_clear])
        just_within += int(np.sum((ratio > 0.5) & (ratio < 1.0) & is_clear))
        just_beyond += int(np.sum((ratio > 1.0) & (ratio < 2.0) & is_clear))
    # The comparison is made on both sides of the bound, within a factor of two of it.
    assert just_within >= 8
    assert just_beyond >= 8


def test_normals_of_boundaries_with_an_extent_are_all_returned() -> None:
    # No point of a torus or of the rotating ellipse has parallel derivatives: the bound
    # of rounding refuses none of them.
    assert np.all(np.isfinite(np.asarray(surface_normal(TORUS, 5, 64, 16))))
    assert np.all(
        np.isfinite(np.asarray(surface_normal(ROTATING_ELLIPSE, ELLIPSE_FIELD_PERIODS, 64, 32)))
    )


# R = 3 + cos(theta) - cos(2 theta) and Z = sin(theta) - sin(2 theta) / 2: both
# derivatives with respect to the poloidal angle vanish at the angle zero, so the points
# there have an element without area and no normal.
PINCHED_BOUNDARY: FloatArray = np.array([[[3.0, 0.0]], [[1.0, 1.0]], [[-1.0, -0.5]]])
PINCHED_GRID = (2, 4, 3)
# The points at the poloidal angle zero come first.
PINCHED_POINT_COUNT = PINCHED_GRID[2]


@pytest.mark.parametrize("function", [surface_normal, surface_element_area])
def test_point_without_a_normal_leaves_the_derivatives_at_the_other_points(
    function: SurfaceFunction,
) -> None:
    # Reverse mode passes a zero back through the points without a normal, which must
    # leave the derivatives at the others as they are: central differences.
    def elsewhere(coefficients: FloatArray | jax.Array) -> jax.Array:
        return function(coefficients, *PINCHED_GRID)[PINCHED_POINT_COUNT:]

    jacobian = np.asarray(jax.jacrev(elsewhere)(jnp.asarray(PINCHED_BOUNDARY)))

    step = 1e-6
    for index in np.ndindex(*PINCHED_BOUNDARY.shape):
        offset = np.zeros_like(PINCHED_BOUNDARY)
        offset[index] = step
        finite_difference = np.asarray(
            elsewhere(PINCHED_BOUNDARY + offset) - elsewhere(PINCHED_BOUNDARY - offset)
        ) / (2.0 * step)
        assert_allclose(
            jacobian[(..., *index)],
            finite_difference,
            rtol=1e-6,
            atol=1e-6 * np.abs(jacobian).max(),
        )


def test_element_without_area_has_a_derivative_of_zero() -> None:
    # The area is the length of a vector that is linear in the coefficients and zero here:
    # it rises on either side, has no slope, and its derivative is returned as zero.
    at_the_pinch = np.asarray(surface_element_area(PINCHED_BOUNDARY, *PINCHED_GRID))
    jacobian = np.asarray(
        jax.jacrev(lambda coefficients: surface_element_area(coefficients, *PINCHED_GRID))(
            jnp.asarray(PINCHED_BOUNDARY)
        )
    )

    assert_allclose(at_the_pinch[:PINCHED_POINT_COUNT], np.zeros(PINCHED_POINT_COUNT), atol=0.0)
    assert np.all(
        np.isnan(np.asarray(surface_normal(PINCHED_BOUNDARY, *PINCHED_GRID))[:PINCHED_POINT_COUNT])
    )
    assert_allclose(
        jacobian[:PINCHED_POINT_COUNT],
        np.zeros((PINCHED_POINT_COUNT, *PINCHED_BOUNDARY.shape)),
        atol=0.0,
    )


def test_element_area_at_the_edges_of_a_flat_ring_is_zero_or_rounding() -> None:
    # Point 8 of issue 134. R = 3 + cos(theta) and Z = 0, with one field period, four
    # poloidal angles and one toroidal angle: the area of an element is
    # R |dR/dtheta| (2 pi / 4) pi, with R = R_00 + R_10 cos(theta) and
    # dR/dtheta = -R_10 sin(theta). Between the edges that is 3 pi^2 / 2, 14.80 m^2. At
    # the outer edge the sine is zero, and so are the area and its derivatives. At the
    # inner edge, where the two derivatives of the surface are parallel too, the angle
    # is pi to rounding and its sine is 1.2e-16: the area is 2 sin(pi) pi^2 / 2, which
    # is 1.2e-15 m^2 as computed, and not zero. Its derivatives there are those of that
    # product: sin(pi) pi^2 / 2 with R_00, and (-1 + 2) sin(pi) pi^2 / 2 with R_10, both
    # 6.0e-16 m. They are zero with the two coefficients of Z: the first does not enter
    # the area vector, and the second changes it along the radius, across its direction
    # there, which is along z.
    flat_ring = np.array([[[3.0, 0.0]], [[1.0, 0.0]]])
    area = np.asarray(surface_element_area(flat_ring, 1, 4, 1))
    jacobian = np.asarray(
        jax.jacrev(lambda coefficients: surface_element_area(coefficients, 1, 4, 1))(
            jnp.asarray(flat_ring)
        )
    )
    rounding = np.sin(np.pi) * 0.5 * np.pi**2

    assert_allclose(area[[1, 3]], [1.5 * np.pi**2, 1.5 * np.pi**2], rtol=1e-15)
    assert_allclose(area[0], 0.0, atol=0.0)
    assert_allclose(area[2], 2.0 * rounding, rtol=1e-12)
    assert_allclose(rounding, 6.0e-16, rtol=1e-2)
    assert np.all(np.isnan(np.asarray(surface_normal(flat_ring, 1, 4, 1))[[0, 2]]))
    assert_allclose(jacobian[0], np.zeros(flat_ring.shape), atol=0.0)
    assert_allclose(jacobian[2], [[[rounding, 0.0]], [[rounding, 0.0]]], rtol=1e-12, atol=1e-30)


def test_no_field_periods_leave_the_derivative_of_the_height() -> None:
    # Without field periods a point has no toroidal angle, and its x and y are nan. Its
    # height is the series of Z, of which the test takes the term Z_10 sin(theta): its
    # derivative with respect to Z_10 is sin(theta), and with respect to an R it is zero.
    poloidal_point_count, toroidal_point_count = 4, 3
    jacobian = np.asarray(
        jax.jacrev(
            lambda coefficients: surface_position(
                coefficients, 0, poloidal_point_count, toroidal_point_count
            )[:, 2]
        )(jnp.asarray(TORUS))
    )

    poloidal_angle = np.repeat(
        2.0 * np.pi * np.arange(poloidal_point_count) / poloidal_point_count, toroidal_point_count
    )
    assert_allclose(jacobian[:, 1, 0, 1], np.sin(poloidal_angle), rtol=1e-13, atol=1e-15)
    assert_allclose(jacobian[..., 0], np.zeros((12, 2, 1)), atol=0.0)


def test_average_radii_of_a_surface_without_a_cross_section() -> None:
    # R = R0 + a cos(theta) with no height: the cross-section is a line and has no area,
    # so the minor radius is zero and there is no major radius. The minor radius is the
    # root of the area over pi, whose slope at zero is infinite: its derivative is
    # returned as zero.
    without_height = np.array([[[TORUS_MAJOR_RADIUS, 0.0]], [[TORUS_MINOR_RADIUS, 0.0]]])

    major_radius, minor_radius = _average_radii(without_height, 2)
    derivative = jax.grad(lambda coefficients: _average_radii(coefficients, 2)[1])(
        jnp.asarray(without_height)
    )

    assert not np.isfinite(major_radius)
    assert_allclose(minor_radius, 0.0, atol=0.0)
    assert_allclose(derivative, np.zeros_like(without_height), atol=0.0)


def test_no_field_periods_leave_no_average_radii() -> None:
    assert np.all(np.isnan(np.asarray(_average_radii(TORUS, 0))))


def test_no_field_periods_leave_the_derivatives_of_another_surface() -> None:
    # The normal and the areas of a surface without field periods are nan. Beside them,
    # the area of half a field period of the same torus with two periods keeps its
    # derivative with respect to R_00, which is 2 pi^2 a / Np.
    def areas(coefficients: jax.Array) -> jax.Array:
        return jnp.stack(
            [
                jnp.sum(surface_element_area(coefficients, 2, 8, 3)),
                jnp.sum(surface_element_area(coefficients, 0, 8, 3)),
                jnp.sum(surface_normal(coefficients, 0, 8, 3)),
            ]
        )

    values = np.asarray(areas(jnp.asarray(TORUS)))
    jacobian = np.asarray(jax.jacrev(areas)(jnp.asarray(TORUS)))

    assert np.all(np.isnan(values[1:]))
    assert_allclose(jacobian[0, 0, 0, 0], 2.0 * np.pi**2 * TORUS_MINOR_RADIUS / 2, rtol=1e-12)
    assert_allclose(jacobian[1:], np.zeros((2, *TORUS.shape)), atol=0.0)


def test_sum_over_the_points_is_exact_for_a_polynomial_summand_alone() -> None:
    # On the rotating ellipse the summand of the volume, r . N, is a trigonometric
    # polynomial of order 2 in both angles, and 4 by 2 points sum it exactly: the test
    # of its volume above. The summand of its area, |N|, is the root of a polynomial
    # and no polynomial, so the same points leave an error, which more points remove.
    # The area has no closed form: it is compared with that of 64 by 32 points.
    def whole_area(grid: tuple[int, int]) -> float:
        return whole_surface_area_and_volume(ROTATING_ELLIPSE, ELLIPSE_FIELD_PERIODS, *grid)[0]

    converged = whole_area((64, 32))

    assert abs(whole_area((4, 2)) / converged - 1.0) > 1e-4
    assert_allclose(whole_area((32, 16)), converged, rtol=1e-13)


def test_no_poloidal_orders_give_the_origin() -> None:
    assert_allclose(surface_position(np.zeros((0, 3, 2)), 2, 4, 3), np.zeros((12, 3)), atol=1e-300)


@pytest.mark.parametrize(
    "wrong_shape", [(), (3,), (2, 3), (2, 2, 2), (2, 0, 2), (2, 3, 3), (1, 2, 3, 2)]
)
@pytest.mark.parametrize("function", [surface_position, surface_normal, surface_element_area])
def test_wrong_shapes_of_the_coefficients_raise(
    function: SurfaceFunction, wrong_shape: tuple[int, ...]
) -> None:
    # The toroidal orders run from -N to N, so their number is odd.
    with pytest.raises(
        ValueError, match=r"plasma_surface_coefficients must have shape \(M \+ 1, 2N \+ 1, 2\)"
    ):
        function(np.ones(wrong_shape), 2, 4, 3)
