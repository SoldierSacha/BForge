"""Tests of the magnetic field and vector potential of a circular current loop.

The loop lies in the plane z = 0, centred on the origin, with its current
counter-clockwise seen from +z. Expected values come from Griffiths, Introduction to
Electrodynamics, 4th edition, from 40-digit numerical integration of the defining
integrals, from their quadrature by SciPy just inside the conductor, or from the
independent polygon solver in ``bforge.filament``. Every invariant CLAUDE.md lists
applies and is tested: zero divergence, linearity in ``coil_current``, symmetry and the
far-field limit.
"""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad

from bforge import (
    MU_0,
    filament_magnetic_field,
    filament_vector_potential,
    loop_magnetic_field,
    loop_vector_potential,
)

FloatArray = NDArray[np.float64]
LoopFunction = Callable[[ArrayLike, ArrayLike, ArrayLike], jax.Array]

OFF_CONDUCTOR_POINTS: FloatArray = np.array(
    [
        [0.3, 0.9, 0.2],
        [2.0, -1.0, 0.5],
        [-0.1, 0.05, -0.8],
        [0.7, 0.2, 0.01],
        [0.0, 0.0, 0.4],
        [0.39, 0.0, 0.1],
        [0.0, 0.41, 0.1],
    ]
)

# (rho, z, B_rho, B_z, A_phi) for a loop of radius 0.8 m carrying 100 A, in SI units.
# From 40-digit Gauss-Legendre quadrature (mpmath) of the Biot-Savart integral and of
# A = MU_0 I / (4 pi) * integral of dl / |r - r'|, with MU_0 = 1.25663706127e-6. These
# values were not produced by bforge.
QUADRATURE_REFERENCES = [
    (0.3, 0.25, 1.3291962235855387e-5, 7.1794615600855287e-5, 1.0511461882667474e-5),
    (1.7, -0.4, -3.6586095517966941e-6, -3.6200850528377244e-6, 6.807945728489464e-6),
    (0.79, 0.01, 0.0010056792683252382, 0.0010707495386048577, 8.2697441675294028e-5),
    (0.001, 0.5, 4.0359558272841722e-8, 4.7893291391906986e-5, 2.3946649777272253e-8),
]


def regular_polygon(circumradius: float, side_count: int) -> FloatArray:
    """Closed polygon in the plane z = 0, counter-clockwise seen from +z."""
    angles = 2.0 * np.pi * np.arange(side_count + 1) / side_count
    return np.column_stack(
        [circumradius * np.cos(angles), circumradius * np.sin(angles), np.zeros(side_count + 1)]
    )


def jacobian_at(loop_function: LoopFunction, point: FloatArray) -> FloatArray:
    """Jacobian d F_i / d x_j of a loop function at one point, by automatic differentiation."""

    def value_at(single_point: jax.Array) -> jax.Array:
        return loop_function(single_point[None, :], 0.8, 1.0e3)[0]

    return np.asarray(jax.jacfwd(value_at)(jnp.asarray(point)))


@pytest.mark.parametrize("height", [0.0, 0.25, -0.6, 3.0, 1.0e3])
def test_field_on_the_axis_matches_closed_form(height: float) -> None:
    # Griffiths Eq. 5.41: B_z = MU_0 I R**2 / (2 (R**2 + z**2)**1.5). At the centre this
    # is MU_0 I / (2 R). The current is counter-clockwise seen from +z, so the field
    # points along +z.
    coil_radius, coil_current = 0.8, 1200.0
    expected = MU_0 * coil_current * coil_radius**2 / (2.0 * (coil_radius**2 + height**2) ** 1.5)

    magnetic_field = loop_magnetic_field([[0.0, 0.0, height]], coil_radius, coil_current)

    assert_allclose(magnetic_field, [[0.0, 0.0, expected]], rtol=1e-14)


@pytest.mark.parametrize(
    ("radial_distance", "height", "radial_field", "axial_field", "azimuthal_potential"),
    QUADRATURE_REFERENCES,
)
def test_field_and_potential_match_numerical_integration(
    radial_distance: float,
    height: float,
    radial_field: float,
    axial_field: float,
    azimuthal_potential: float,
) -> None:
    # The field point is placed at an azimuth of 0.7 rad, so that the Cartesian
    # components test the directions of the radial and azimuthal unit vectors.
    cosine, sine = np.cos(0.7), np.sin(0.7)
    position = [[radial_distance * cosine, radial_distance * sine, height]]

    magnetic_field = loop_magnetic_field(position, 0.8, 100.0)
    vector_potential = loop_vector_potential(position, 0.8, 100.0)

    assert_allclose(
        magnetic_field, [[radial_field * cosine, radial_field * sine, axial_field]], rtol=1e-12
    )
    assert_allclose(
        vector_potential,
        [[-azimuthal_potential * sine, azimuthal_potential * cosine, 0.0]],
        rtol=1e-12,
    )


def test_field_and_potential_match_a_many_sided_polygon() -> None:
    # The polygon solver uses a different formula. An inscribed polygon with n sides
    # differs from the circle by a relative error of order (pi / n)**2, 6e-7 for n = 4096.
    polygon = regular_polygon(0.8, 4096)

    assert_allclose(
        loop_magnetic_field(OFF_CONDUCTOR_POINTS, 0.8, 250.0),
        np.asarray(filament_magnetic_field(OFF_CONDUCTOR_POINTS, polygon, 250.0)),
        rtol=1e-5,
        atol=1e-12,
    )
    assert_allclose(
        loop_vector_potential(OFF_CONDUCTOR_POINTS, 0.8, 250.0),
        np.asarray(filament_vector_potential(OFF_CONDUCTOR_POINTS, polygon, 250.0)),
        rtol=1e-5,
        atol=1e-12,
    )


@pytest.mark.parametrize("far_distance", [1.0e3, 1.0e12, 1.0e25])
def test_far_field_is_a_magnetic_dipole(far_distance: float) -> None:
    # Griffiths Eq. 5.89: B = MU_0 / (4 pi r**3) * (3 (m . r_hat) r_hat - m), and
    # Eq. 5.85: A = MU_0 / (4 pi) * m x r_hat / r**2, with m = I pi R**2 along +z. The
    # next multipole is smaller by (R / r)**2, which is 1e-6 at the nearest distance.
    coil_radius, coil_current = 1.0, 3.0e3
    dipole_moment = np.array([0.0, 0.0, coil_current * np.pi * coil_radius**2])
    directions = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, -0.48, 0.64]])
    expected_field = (
        MU_0
        / (4.0 * np.pi * far_distance**3)
        * (3.0 * (directions @ dipole_moment)[:, None] * directions - dipole_moment)
    )
    expected_potential = (
        MU_0 / (4.0 * np.pi * far_distance**2) * np.cross(dipole_moment, directions)
    )
    position = far_distance * directions

    assert_allclose(
        loop_magnetic_field(position, coil_radius, coil_current),
        expected_field,
        rtol=1e-5,
        atol=1e-5 * np.abs(expected_field).max(),
    )
    assert_allclose(
        loop_vector_potential(position, coil_radius, coil_current),
        expected_potential,
        rtol=1e-5,
        atol=1e-5 * np.abs(expected_potential).max(),
    )


def test_far_field_keeps_full_precision() -> None:
    # At r = 1e8 R the dipole formula is exact to (R / r)**2 = 1e-16, so it tests the
    # accuracy of the loop formula itself, where the textbook form loses digits.
    coil_radius, coil_current, far_distance = 1.0, 3.0e3, 1.0e8
    direction = np.array([0.6, -0.48, 0.64])
    dipole_moment = np.array([0.0, 0.0, coil_current * np.pi * coil_radius**2])
    expected = (
        MU_0
        / (4.0 * np.pi * far_distance**3)
        * (3.0 * (direction @ dipole_moment) * direction - dipole_moment)
    )

    magnetic_field = loop_magnetic_field(
        (far_distance * direction)[None, :], coil_radius, coil_current
    )

    assert_allclose(magnetic_field, expected[None, :], rtol=1e-13)


def test_field_close_to_the_loop_is_that_of_a_straight_wire() -> None:
    # At a distance d much smaller than R the conductor looks straight, and
    # |B| tends to MU_0 I / (2 pi d) (Griffiths Eq. 5.38), with a relative correction of
    # order (d / R) log(R / d), which is 1e-4 here. Just outside the loop in its plane
    # the field of a counter-clockwise current points along -z.
    coil_radius, coil_current, distance = 1.0, 40.0, 1.0e-5
    expected = MU_0 * coil_current / (2.0 * np.pi * distance)

    magnetic_field = loop_magnetic_field(
        [[coil_radius + distance, 0.0, 0.0], [coil_radius, 0.0, distance]],
        coil_radius,
        coil_current,
    )

    assert_allclose(magnetic_field[0], [0.0, 0.0, -expected], rtol=1e-3, atol=1e-3 * expected)
    assert_allclose(magnetic_field[1], [expected, 0.0, 0.0], rtol=1e-3, atol=1e-3 * expected)


@pytest.mark.parametrize("distance", [1.0e-2, 1.0e-4, 1.0e-6])
def test_field_just_inside_the_loop_matches_numerical_integration(distance: float) -> None:
    # The law of Biot and Savart for a point of the plane of the loop, at the distance d from
    # the conductor on its inner side: with phi the angle from it along the loop and
    # s = 2 sin(phi / 2), B_z = MU_0 I R / (4 pi) times the integral over the loop of
    # (d + rho s**2 / 2) / (d**2 + R rho s**2)**(3/2). The docstring promises a relative
    # error of the order of the machine epsilon times R / d, which is 2e-10 at 1e-6.
    coil_radius, coil_current = 1.0, 40.0
    radial_distance = coil_radius - distance
    exact_distance = coil_radius - radial_distance

    def integrand(angle: float) -> float:
        chord_squared = 4.0 * np.sin(0.5 * angle) ** 2
        return float(
            (exact_distance + 0.5 * radial_distance * chord_squared)
            / (exact_distance**2 + coil_radius * radial_distance * chord_squared) ** 1.5
        )

    # The integrand falls off over angles of the order of d / R, so the interval is split there.
    half_integral = quad(
        integrand,
        0.0,
        np.pi,
        points=np.geomspace(0.5 * distance, 0.5, 12),
        epsabs=0.0,
        epsrel=1e-12,
        limit=200,
    )[0]
    expected = MU_0 * coil_current * coil_radius / (2.0 * np.pi) * half_integral

    magnetic_field = loop_magnetic_field([[radial_distance, 0.0, 0.0]], coil_radius, coil_current)

    assert_allclose(magnetic_field[0, 2], expected, rtol=1e-9)


@pytest.mark.parametrize("point", OFF_CONDUCTOR_POINTS)
def test_divergence_and_curl_of_the_field_are_zero(point: FloatArray) -> None:
    # div B = 0 everywhere, and curl B = 0 off the conductor (Ampere's law). The last
    # point is on the axis, where the cylindrical formulas are singular but B is smooth.
    jacobian = jacobian_at(loop_magnetic_field, point)

    assert abs(np.trace(jacobian)) < 1e-12 * np.linalg.norm(jacobian)
    assert np.linalg.norm(jacobian - jacobian.T) < 1e-12 * np.linalg.norm(jacobian)


@pytest.mark.parametrize("point", OFF_CONDUCTOR_POINTS)
def test_curl_of_the_potential_is_the_field_and_its_divergence_is_zero(point: FloatArray) -> None:
    jacobian = jacobian_at(loop_vector_potential, point)
    curl = np.array(
        [
            jacobian[2, 1] - jacobian[1, 2],
            jacobian[0, 2] - jacobian[2, 0],
            jacobian[1, 0] - jacobian[0, 1],
        ]
    )

    magnetic_field = np.asarray(loop_magnetic_field(point[None, :], 0.8, 1.0e3))[0]

    assert_allclose(curl, magnetic_field, rtol=1e-11, atol=1e-11 * np.linalg.norm(magnetic_field))
    assert abs(np.trace(jacobian)) < 1e-12 * np.linalg.norm(jacobian)


@pytest.mark.parametrize("height", [0.0, 0.3, -1.2])
def test_second_derivatives_of_the_field_on_the_axis(height: float) -> None:
    # Off the conductor B_z is harmonic, and by symmetry its two transverse second
    # derivatives are equal on the axis, so each is minus half the axial one. With the
    # on-axis field B_0(z) = c (R**2 + z**2)**-1.5, c = MU_0 I R**2 / 2 (Griffiths
    # Eq. 5.41), the axial one is
    # B_0''(z) = c (15 z**2 (R**2 + z**2)**-3.5 - 3 (R**2 + z**2)**-2.5).
    # At the centre of a loop of unit radius and current the transverse ones are
    # 3 MU_0 / 4.
    coil_radius, coil_current = 0.8, 40.0
    distance_squared = coil_radius**2 + height**2
    axial_second_derivative = (
        0.5
        * MU_0
        * coil_current
        * coil_radius**2
        * (15.0 * height**2 * distance_squared**-3.5 - 3.0 * distance_squared**-2.5)
    )

    def axial_field(point: jax.Array) -> jax.Array:
        return loop_magnetic_field(point[None, :], coil_radius, coil_current)[0, 2]

    hessian = jax.hessian(axial_field)(jnp.asarray([0.0, 0.0, height]))

    expected = np.diag(
        [-0.5 * axial_second_derivative, -0.5 * axial_second_derivative, axial_second_derivative]
    )
    assert_allclose(hessian, expected, rtol=1e-11, atol=1e-11 * abs(axial_second_derivative))


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
@pytest.mark.parametrize("point", OFF_CONDUCTOR_POINTS)
def test_every_component_is_harmonic_off_the_conductor(
    loop_function: LoopFunction, point: FloatArray
) -> None:
    # curl B = 0 and div B = 0 give laplacian(B) = 0, and in the Coulomb gauge
    # laplacian(A) = -MU_0 J = 0, for each Cartesian component. This checks second
    # derivatives at points on and off the axis, including across radial distance 0.5,
    # where the implementation changes between two forms of the same expression.
    def component(single_point: jax.Array, index: int) -> jax.Array:
        return loop_function(single_point[None, :], 0.8, 1.0e3)[0, index]

    # The scale of a second derivative is the size of the quantity over the radius
    # squared. It is used as a floor because some second derivatives vanish: those of a
    # component that is zero by symmetry, and all of them on the axis at half a radius
    # from the plane of the loop, where the on-axis field has its inflection.
    second_derivative_scale = (
        float(np.linalg.norm(loop_function(point[None, :], 0.8, 1.0e3))) / 0.8**2
    )
    for index in range(3):
        hessian = np.asarray(jax.hessian(partial(component, index=index))(jnp.asarray(point)))
        assert abs(np.trace(hessian)) <= 1e-10 * max(
            float(np.linalg.norm(hessian)), second_derivative_scale
        )


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
def test_linear_in_coil_current(loop_function: LoopFunction) -> None:
    unit_current = np.asarray(loop_function(OFF_CONDUCTOR_POINTS, 0.8, 1.0))

    for coil_current in (3.7e4, -2.0, 1e-30, 1e30):
        assert_allclose(
            loop_function(OFF_CONDUCTOR_POINTS, 0.8, coil_current),
            coil_current * unit_current,
            rtol=1e-13,
        )
    assert not np.any(loop_function(OFF_CONDUCTOR_POINTS, 0.8, 0.0))


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
def test_rotates_with_the_field_point_about_the_axis(loop_function: LoopFunction) -> None:
    # The loop is unchanged by a rotation about z, so rotating the field points rotates
    # the result.
    angle = 1.3
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    reference = np.asarray(loop_function(OFF_CONDUCTOR_POINTS, 0.8, 40.0))

    rotated = loop_function(OFF_CONDUCTOR_POINTS @ rotation.T, 0.8, 40.0)

    assert_allclose(rotated, reference @ rotation.T, rtol=1e-12, atol=1e-18)


def test_reflection_through_the_plane_of_the_loop() -> None:
    # The loop is its own mirror image in z = 0. B is an axial vector, so its in-plane
    # components change sign and B_z does not. A is a polar vector with no z component,
    # so it is unchanged.
    reflection = np.diag([1.0, 1.0, -1.0])
    mirrored_points = OFF_CONDUCTOR_POINTS @ reflection

    assert_allclose(
        loop_magnetic_field(mirrored_points, 0.8, 40.0),
        -np.asarray(loop_magnetic_field(OFF_CONDUCTOR_POINTS, 0.8, 40.0)) @ reflection,
        rtol=1e-13,
    )
    assert_allclose(
        loop_vector_potential(mirrored_points, 0.8, 40.0),
        np.asarray(loop_vector_potential(OFF_CONDUCTOR_POINTS, 0.8, 40.0)),
        rtol=1e-13,
    )


@pytest.mark.parametrize("length_scale", [1e-30, 1e30])
def test_extreme_length_scales_do_not_overflow(length_scale: float) -> None:
    # Scaling every length by k at fixed current scales B by 1 / k and leaves A unchanged.
    scaled_points = length_scale * OFF_CONDUCTOR_POINTS

    assert_allclose(
        np.asarray(loop_magnetic_field(scaled_points, length_scale * 0.8, 40.0)) * length_scale,
        np.asarray(loop_magnetic_field(OFF_CONDUCTOR_POINTS, 0.8, 40.0)),
        rtol=1e-12,
    )
    assert_allclose(
        loop_vector_potential(scaled_points, length_scale * 0.8, 40.0),
        np.asarray(loop_vector_potential(OFF_CONDUCTOR_POINTS, 0.8, 40.0)),
        rtol=1e-12,
    )


def test_smallest_loop_seen_from_the_largest_distance_is_a_dipole() -> None:
    # The widest ratio of lengths in the supported range: R = 1e-30 m, r = 1e30 m. On
    # the axis, Griffiths Eq. 5.41 reduces to MU_0 I R**2 / (2 r**3).
    coil_radius, far_distance, coil_current = 1.0e-30, 1.0e30, 1.0
    expected = MU_0 * coil_current * 1.0e-60 / (2.0 * 1.0e90)

    magnetic_field = loop_magnetic_field([[0.0, 0.0, far_distance]], coil_radius, coil_current)

    assert_allclose(magnetic_field, [[0.0, 0.0, expected]], rtol=1e-13)


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
def test_negative_radius_is_treated_as_its_absolute_value(loop_function: LoopFunction) -> None:
    assert_allclose(
        loop_function(OFF_CONDUCTOR_POINTS, -0.8, 40.0),
        np.asarray(loop_function(OFF_CONDUCTOR_POINTS, 0.8, 40.0)),
        rtol=1e-15,
    )


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
def test_point_on_the_loop_is_nan_for_that_point_only(loop_function: LoopFunction) -> None:
    # (3, 4, 0) is exactly on a loop of radius 5: 3**2 + 4**2 = 5**2 with no rounding.
    position = [[5.0, 0.0, 0.0], [1.0, 2.0, 0.5], [3.0, 4.0, 0.0], [0.0, -5.0, 0.0]]

    result = np.asarray(loop_function(position, 5.0, 40.0))

    assert np.all(np.isnan(result[[0, 2, 3]]))
    assert np.all(np.isfinite(result[1]))


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
def test_point_on_the_loop_leaves_the_derivatives_at_another_point(
    loop_function: LoopFunction,
) -> None:
    # Two points on a loop of radius 5 beside one off it. Reverse mode passes a zero back
    # through the two on the loop, which must leave the derivatives at the third as they
    # are: the result over the current, to which it is proportional, and a central
    # difference in the radius.
    position = [[5.0, 0.0, 0.0], [1.0, 2.0, 0.5], [3.0, 4.0, 0.0]]

    def off_the_loop(coil_radius: ArrayLike, coil_current: ArrayLike) -> jax.Array:
        return loop_function(position, coil_radius, coil_current)[1]

    by_radius, by_current = jax.jacrev(off_the_loop, argnums=(0, 1))(
        jnp.asarray(5.0), jnp.asarray(40.0)
    )

    assert_allclose(by_current, np.asarray(off_the_loop(5.0, 40.0)) / 40.0, rtol=1e-13)
    step = 1e-5
    finite_difference = np.asarray(
        off_the_loop(5.0 + step, 40.0) - off_the_loop(5.0 - step, 40.0)
    ) / (2.0 * step)
    assert_allclose(
        by_radius, finite_difference, rtol=1e-7, atol=1e-7 * np.abs(finite_difference).max()
    )


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
def test_loop_of_zero_radius_leaves_the_derivatives_of_another_loop(
    loop_function: LoopFunction,
) -> None:
    # Two loops with one current in one result. The loop of zero radius gives nan, and the
    # other one its result over the current, to which it is proportional.
    def both_loops(coil_current: ArrayLike) -> jax.Array:
        return jnp.stack(
            [loop_function(OFF_CONDUCTOR_POINTS, radius, coil_current) for radius in (0.8, 0.0)]
        )

    derivative = np.asarray(jax.jacrev(both_loops)(jnp.asarray(40.0)))

    assert np.all(np.isnan(np.asarray(both_loops(40.0))[1]))
    assert_allclose(
        derivative[0], np.asarray(loop_function(OFF_CONDUCTOR_POINTS, 0.8, 40.0)) / 40.0, rtol=1e-13
    )


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
@pytest.mark.parametrize("missing", [np.nan, np.inf])
def test_point_that_is_not_finite_leaves_the_derivatives_at_another_point(
    loop_function: LoopFunction, missing: float
) -> None:
    # A point that another function hands over can be nan, as one of a field line that
    # has ended is. It gets nan, and the result at the point beside it keeps its
    # derivative with respect to the current, which is the result over the current.
    position = [[0.3, 0.9, 0.2], [missing, 0.0, 0.5]]

    def result(coil_current: ArrayLike) -> jax.Array:
        return loop_function(position, 0.8, coil_current)

    values = np.asarray(result(40.0))
    by_current = np.asarray(jax.jacrev(result)(jnp.asarray(40.0)))

    assert np.all(np.isnan(values[1]))
    assert_allclose(by_current[0], values[0] / 40.0, rtol=1e-13)


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
@pytest.mark.parametrize("coil_current", [np.nan, np.inf])
def test_current_that_is_not_finite_passes_no_derivative_on(
    loop_function: LoopFunction, coil_current: float
) -> None:
    # A product with such a current has it as its derivative with respect to the radius.
    # The result passes none on.
    def result(coil_radius: ArrayLike) -> jax.Array:
        return loop_function(OFF_CONDUCTOR_POINTS, coil_radius, coil_current)

    values = np.asarray(result(0.8))
    by_radius = np.asarray(jax.jacrev(result)(jnp.asarray(0.8)))

    assert not np.all(np.isfinite(values))
    assert_allclose(by_radius, np.zeros_like(values), atol=0.0)


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
@pytest.mark.parametrize("coil_radius", [1.0e-30, 0.8, 3.0, 1.0e30])
def test_point_computed_on_the_loop_is_nan(loop_function: LoopFunction, coil_radius: float) -> None:
    # Points (R cos t, R sin t, 0) are on the loop only to rounding: their computed
    # radius differs from R by up to a few machine epsilons, which the allowance covers.
    angles = np.linspace(0.1, 6.2, 41)
    position = np.column_stack(
        [coil_radius * np.cos(angles), coil_radius * np.sin(angles), np.zeros_like(angles)]
    )

    assert np.all(np.isnan(loop_function(position, coil_radius, 40.0)))


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
def test_zero_radius_or_a_nan_position_gives_nan_in_every_component(
    loop_function: LoopFunction,
) -> None:
    assert np.all(np.isnan(loop_function(OFF_CONDUCTOR_POINTS, 0.0, 40.0)))
    with_nan = np.asarray(loop_function([[np.nan, 0.2, 0.1], [0.3, 0.9, 0.2]], 0.8, 40.0))
    assert np.all(np.isnan(with_nan[0]))
    assert np.all(np.isfinite(with_nan[1]))


def test_point_a_few_hundred_rounding_errors_from_the_loop_is_finite() -> None:
    # The allowance for rounding must not swallow points that are off the conductor:
    # 1e-13 of the radius is about 450 machine epsilons.
    magnetic_field = loop_magnetic_field([[1.0 + 1.0e-13, 0.0, 0.0]], 1.0, 40.0)

    expected = MU_0 * 40.0 / (2.0 * np.pi * 1.0e-13)
    assert_allclose(magnetic_field, [[0.0, 0.0, -expected]], rtol=1e-2, atol=1e-2 * expected)


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
@pytest.mark.parametrize("coil_radius", [2.0**-30, 1.0, 2.0**30])
@pytest.mark.parametrize("direction", ["outward", "inward", "along the axis"])
@pytest.mark.parametrize(("epsilon_count", "on_conductor"), [(4, True), (5, False)])
def test_allowance_for_rounding_ends_at_four_machine_epsilons(
    loop_function: LoopFunction,
    coil_radius: float,
    direction: str,
    epsilon_count: int,
    on_conductor: bool,
) -> None:
    # With a radius that is a power of two, the point is k eps of the radius from the
    # conductor in the arithmetic of the module as well: in the plane of the loop, the
    # scaled radial distance 1 + k eps (or 1 - k eps) squares to 1 + 2k eps (1 - 2k eps)
    # and its square root rounds back to it, because (k eps)**2 is far below half a unit
    # in the last place; along the axis the radial distance is exactly 1. Either way the
    # squared distance from the conductor is (k eps)**2 exactly, against (4 eps)**2.
    offset = epsilon_count * np.finfo(np.float64).eps
    scaled_position = {
        "outward": [1.0 + offset, 0.0, 0.0],
        "inward": [1.0 - offset, 0.0, 0.0],
        "along the axis": [1.0, 0.0, offset],
    }[direction]
    position = coil_radius * np.asarray([scaled_position])
    assert np.all(position / coil_radius == scaled_position)

    result = loop_function(position, coil_radius, 40.0)

    if on_conductor:
        assert np.all(np.isnan(result))
    else:
        assert np.all(np.isfinite(result))


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
def test_result_is_a_float64_jax_array_and_position_is_validated(
    loop_function: LoopFunction,
) -> None:
    result = loop_function([[2, 0, 0], [0, 3, 1]], 1, 1)

    assert isinstance(result, jax.Array)
    assert result.dtype == jnp.float64
    assert result.shape == (2, 3)
    assert loop_function(np.empty((0, 3)), 1.0, 1.0).shape == (0, 3)
    with pytest.raises(ValueError, match="position"):
        loop_function([1.0, 0.0, 0.0], 1.0, 1.0)


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
def test_gradient_with_respect_to_coil_radius_matches_finite_differences(
    loop_function: LoopFunction,
) -> None:
    def component(coil_radius: jax.Array) -> jax.Array:
        return loop_function(OFF_CONDUCTOR_POINTS, coil_radius, 40.0)[0, 1]

    step = 1e-6
    finite_difference = (
        float(component(jnp.asarray(0.8 + step))) - float(component(jnp.asarray(0.8 - step)))
    ) / (2.0 * step)

    assert_allclose(jax.grad(component)(jnp.asarray(0.8)), finite_difference, rtol=1e-7)


@pytest.mark.parametrize("loop_function", [loop_magnetic_field, loop_vector_potential])
def test_compiled_function_matches_the_interpreted_one(loop_function: LoopFunction) -> None:
    assert_allclose(
        jax.jit(loop_function)(OFF_CONDUCTOR_POINTS, 0.8, 40.0),
        np.asarray(loop_function(OFF_CONDUCTOR_POINTS, 0.8, 40.0)),
        rtol=1e-13,
    )
