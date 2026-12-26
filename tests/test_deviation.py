"""Tests of the sensitivity of the squared flux to deviations of the coils.

With deviations of the standard deviation ``sigma``, the expected relative squared flux
of a coil set is ``f + sigma^2 S`` to second order: its value plus half the sum of its
second derivatives times the covariances of the deviations (JCGM 100:2008, Eq. (H.10)).
The covariance is the periodic kernel of F. Wechsung et al., Nucl. Fusion 62, 076034
(2022), Eqs. (2) and (3), over its value at zero. Expected values are that equation
with the closed form of the field of a loop, the same equation with the covariance of
the positions and the tangents of a coil as the source prints it, Eq. (5), and the mean
over coil sets drawn with that covariance. None comes from the code under test.

The cases and the tolerances of the tests named after sections 17.1 and 17.2 of
``docs/validation.md`` were committed there before this code existed.

Of the invariants CLAUDE.md lists, symmetry applies and is tested: the field periods of
a coil set given as coils, and the result under a change of the unit of length. Linearity
in ``coil_current`` does not apply, because the relative squared flux does not change
with the size of the field: the result is tested not to change with the size of the
currents. Zero divergence and the far-field limit do not apply: the result is one number
and no field.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from bforge import (
    MU_0,
    curve_set_deviation_sensitivity,
    loop_magnetic_field,
    surface_element_area,
    surface_normal,
    surface_position,
)
from bforge.deviation import _deviation_variance

FloatArray = NDArray[np.float64]

# The coaxial pair of section 17.1: one coil in half a field period of one, the circle of
# radius 1 m in the plane z = 0.8 m, whose image under the half turn about the x axis is
# the circle in the plane z = -0.8 m with its current in the same sense.
PAIR_RADIUS = 1.0
PAIR_HEIGHT = 0.8
PAIR_CURRENT = 1.0e5
PAIR_COIL: FloatArray = np.array(
    [[[0.0, 0.0, PAIR_HEIGHT], [0.0, PAIR_RADIUS, 0.0], [PAIR_RADIUS, 0.0, 0.0]]]
)
PAIR_POINT_COUNT = 96
TORUS_MAJOR_RADIUS = 1.0
TORUS_MINOR_RADIUS = 0.3
TORUS: FloatArray = np.array(
    [[[TORUS_MAJOR_RADIUS, 0.0]], [[TORUS_MINOR_RADIUS, TORUS_MINOR_RADIUS]]]
)
TORUS_GRID = (12, 8)

FIELD_PERIODS = 2
POINT_COUNT = 32
SOURCE_ANGLE = 0.4 * np.pi
# The whole turns over which the kernel as printed is summed.
WHOLE_TURNS = np.arange(-5, 6)
# The half turn about the x axis, and the turn by one of two field periods about z.
HALF_TURN: FloatArray = np.array([1.0, -1.0, -1.0])
PERIOD_TURN: FloatArray = np.array([-1.0, -1.0, 1.0])


def base_coil(toroidal_angle: float, sine_two: FloatArray, cosine_two: FloatArray) -> FloatArray:
    """A coil around the circle R = 1 m, z = 0, as coefficients of order 2, in m.

    It is the coil of ``tests/test_symmetry.py``: a circle of radius 0.5 m about the
    point of that circle at the given toroidal angle, in the plane through the axis
    there, with second harmonics given by their radial, toroidal and vertical components.
    """
    radial = np.array([np.cos(toroidal_angle), np.sin(toroidal_angle), 0.0])
    toroidal = np.array([-np.sin(toroidal_angle), np.cos(toroidal_angle), 0.0])
    vertical = np.array([0.0, 0.0, 1.0])
    frame = np.stack([radial, toroidal, vertical])
    return np.stack([radial, -0.5 * vertical, 0.5 * radial, sine_two @ frame, cosine_two @ frame])


# BASE_COILS and BASE_CURRENTS of tests/test_symmetry.py: two coils in half a field
# period of two.
BASE_COILS: FloatArray = np.stack(
    [
        base_coil(np.pi / 8.0, np.array([0.0, 0.05, 0.0]), np.array([0.03, 0.0, 0.0])),
        base_coil(3.0 * np.pi / 8.0, np.array([0.0, -0.03, 0.02]), np.array([0.0, 0.04, 0.0])),
    ]
)
BASE_CURRENTS: FloatArray = np.array([1.0e5, 1.3e5])
# The currents of the eight coils of the torus, in the order of `images`: the images
# under the half turn about the x axis carry their currents reversed.
EIGHT_CURRENTS: FloatArray = np.concatenate(
    [BASE_CURRENTS, -BASE_CURRENTS, BASE_CURRENTS, -BASE_CURRENTS]
)
# The rotating ellipse of tests/test_surface.py, with two field periods: entry
# [m, n + 1] holds R_mn and Z_mn.
ROTATING_ELLIPSE: FloatArray = np.array(
    [[[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.22, 0.22], [0.07, -0.07]]]
)
ELLIPSE_GRID = (12, 5)


def relative_flux(field: jax.Array, normal: FloatArray, area: FloatArray) -> jax.Array:
    """Half the sum of the squared normal field over the squared field, times the areas."""
    return 0.5 * jnp.sum(jnp.sum(field * normal, axis=1) ** 2 / jnp.sum(field**2, axis=1) * area)


def whole_torus(vertical_radius: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Points, unit normals and element areas of a whole torus, from its closed form.

    The cross-section is an ellipse of the semi-axes 0.3 m along R and ``vertical_radius``
    along Z. The poloidal angles are ``2 pi j / 12`` and the toroidal angles the middles
    of 16 equal parts of a turn, which are the 8 of half the one field period and their
    images.
    """
    poloidal_count, toroidal_count = TORUS_GRID[0], 2 * TORUS_GRID[1]
    poloidal = np.repeat(2.0 * np.pi * np.arange(poloidal_count) / poloidal_count, toroidal_count)
    toroidal = np.tile(
        2.0 * np.pi * (np.arange(toroidal_count) + 0.5) / toroidal_count, poloidal_count
    )
    radius = TORUS_MAJOR_RADIUS + TORUS_MINOR_RADIUS * np.cos(poloidal)
    position = np.stack(
        [radius * np.cos(toroidal), radius * np.sin(toroidal), vertical_radius * np.sin(poloidal)],
        axis=1,
    )
    # The derivative with respect to the toroidal angle crossed with that with respect
    # to the poloidal angle, over the distance from the axis.
    area_vector = np.stack(
        [
            vertical_radius * np.cos(poloidal) * np.cos(toroidal),
            vertical_radius * np.cos(poloidal) * np.sin(toroidal),
            TORUS_MINOR_RADIUS * np.sin(poloidal),
        ],
        axis=1,
    )
    length = np.linalg.norm(area_vector, axis=1)
    steps = (2.0 * np.pi / poloidal_count) * (2.0 * np.pi / toroidal_count)
    return position, area_vector / length[:, None], radius * length * steps


def images(vectors: FloatArray) -> FloatArray:
    """Vectors and their images under the symmetries of two field periods.

    The last axis holds the Cartesian components. The result has a new first axis of
    length four: the vectors, their images under the half turn about the x axis, and
    both again in the second field period.
    """
    return np.stack(
        [vectors, vectors * HALF_TURN, vectors * PERIOD_TURN, vectors * HALF_TURN * PERIOD_TURN]
    )


def whole_ellipse() -> tuple[FloatArray, FloatArray, FloatArray]:
    """Points, unit normals and element areas of the whole rotating ellipse.

    Those of half a field period, from the functions that section 14 validated, with
    their images under the two symmetries written out here.
    """
    grid = (ROTATING_ELLIPSE, FIELD_PERIODS, *ELLIPSE_GRID)
    position = images(np.asarray(surface_position(*grid))).reshape(-1, 3)
    normal = images(np.asarray(surface_normal(*grid))).reshape(-1, 3)
    return position, normal, np.tile(np.asarray(surface_element_area(*grid)), 4)


def series_matrices(row_count: int, point_count: int) -> tuple[FloatArray, FloatArray]:
    """Each term of the Fourier series of a curve at its points, and its derivative.

    The series is written out here: row 0 is the constant, row ``2 n - 1`` the sine and
    row ``2 n`` the cosine of the order ``n``. Both results have shape
    ``(point_count, row_count)``, and the derivative is with respect to the curve
    parameter.
    """
    angle = 2.0 * np.pi * np.arange(point_count) / point_count
    row = np.arange(row_count)
    order = ((row + 1) // 2).astype(np.float64)
    phase = order[None, :] * angle[:, None]
    is_sine = row[None, :] % 2 == 1
    harmonic: FloatArray = np.where(is_sine, np.sin(phase), np.cos(phase))
    slope: FloatArray = order[None, :] * np.where(is_sine, np.cos(phase), -np.sin(phase))
    return harmonic, slope


def curve_points(curve_coefficients: FloatArray, point_count: int) -> tuple[FloatArray, FloatArray]:
    """Positions of a curve at its points and their derivatives with respect to its parameter."""
    harmonic, slope = series_matrices(curve_coefficients.shape[0], point_count)
    return harmonic @ curve_coefficients, slope @ curve_coefficients


def eight_coils() -> tuple[FloatArray, FloatArray, FloatArray]:
    """Positions, tangents and currents of the eight coils of the set, at their points.

    The positions and the tangents have shape ``(8, 32, 3)``, and the currents are
    ``EIGHT_CURRENTS``.
    """
    points = [curve_points(coil, POINT_COUNT) for coil in BASE_COILS]
    position = np.stack([point[0] for point in points])
    tangent = np.stack([point[1] for point in points])
    return (
        images(position).reshape(8, POINT_COUNT, 3),
        images(tangent).reshape(8, POINT_COUNT, 3),
        EIGHT_CURRENTS,
    )


def coil_points_field(
    coil_position: jax.Array | FloatArray,
    coil_tangent: jax.Array | FloatArray,
    coil_current: jax.Array | float,
    position: FloatArray,
) -> jax.Array:
    """Field of one coil given by the positions and the tangents at its points, in T.

    The sum over the points of the law of Biot and Savart,
    ``mu_0 I / (2 N) sum_j r'_j x (x - r_j) / |x - r_j|^3``, with no Fourier series.
    """
    separation = position[:, None, :] - coil_position[None, :, :]
    kernel = jnp.cross(coil_tangent[None, :, :], separation) / (
        jnp.sum(separation**2, axis=-1, keepdims=True) ** 1.5
    )
    return MU_0 * coil_current / (2.0 * coil_position.shape[0]) * jnp.sum(kernel, axis=1)


def coil_points_flux(
    coil_position: jax.Array | FloatArray,
    coil_tangent: jax.Array | FloatArray,
    coil_currents: FloatArray,
    boundary: tuple[FloatArray, FloatArray, FloatArray],
) -> jax.Array:
    """Relative squared flux through a boundary of coils given by positions and tangents."""
    position, normal, area = boundary
    fields = jax.vmap(coil_points_field, in_axes=(0, 0, 0, None))(
        jnp.asarray(coil_position), jnp.asarray(coil_tangent), jnp.asarray(coil_currents), position
    )
    return relative_flux(jnp.sum(fields, axis=0), normal, area)


def printed_kernel(difference: FloatArray, correlation_angle: float, derivative: int) -> FloatArray:
    """The periodic kernel of the source for a unit ``sigma``, or one of its derivatives.

    ``exp(-d^2 / (2 l^2))`` summed over ``d + 2 pi j`` for the whole turns ``j`` from -5
    to 5, Eqs. (2) and (3), differentiated up to twice with respect to ``d``.
    """
    shifted = np.asarray(difference)[..., None] + 2.0 * np.pi * WHOLE_TURNS
    gaussian = np.exp(-(shifted**2) / (2.0 * correlation_angle**2))
    factor = [
        np.ones_like(shifted),
        -shifted / correlation_angle**2,
        shifted**2 / correlation_angle**4 - 1.0 / correlation_angle**2,
    ][derivative]
    summed: FloatArray = np.sum(factor * gaussian, axis=-1)
    return summed


def printed_covariance(correlation_angle: float) -> FloatArray:
    """Covariance of a component of a deviation and of its derivative at the points of a coil.

    Eq. (5) of the source for a unit ``sigma``, of shape ``(2, 32, 2, 32)``: the first
    and the third axis tell the deviation from its derivative with respect to the curve
    parameter.
    """
    angle = 2.0 * np.pi * np.arange(POINT_COUNT) / POINT_COUNT
    difference = angle[:, None] - angle[None, :]
    kernel = [printed_kernel(difference, correlation_angle, order) for order in range(3)]
    covariance = np.empty((2, POINT_COUNT, 2, POINT_COUNT))
    covariance[0, :, 0, :] = kernel[0]
    covariance[0, :, 1, :] = -kernel[1]
    covariance[1, :, 0, :] = kernel[1]
    covariance[1, :, 1, :] = -kernel[2]
    return covariance


def value_at_zero(correlation_angle: float) -> float:
    """The kernel as printed at zero, over ``sigma^2``: ``c(l)`` of section 17.1."""
    return float(printed_kernel(np.zeros(()), correlation_angle, 0))


@pytest.fixture(scope="module")
def source_angle_sensitivity() -> float:
    """The sensitivity of the coil set of two field periods at the angle of the source."""
    return float(
        curve_set_deviation_sensitivity(
            BASE_COILS,
            POINT_COUNT,
            BASE_CURRENTS,
            FIELD_PERIODS,
            ROTATING_ELLIPSE,
            *ELLIPSE_GRID,
            SOURCE_ANGLE,
        )
    )


# Section 17.1 of docs/validation.md: a closed form and the covariance as printed, at
# tolerances fixed before the code.


def second_derivatives_in_the_shifts_of_the_pair(vertical_radius: float) -> FloatArray:
    """Second derivatives of the flux of the coaxial pair in the shifts of its two loops.

    The flux is through the torus of the given vertical semi-axis, with the field of each
    loop from its closed form. The result has shape ``(6, 6)``, in 1: the three
    components of the shift of the upper loop and then those of the lower.
    """
    position, normal, area = whole_torus(vertical_radius)
    upper_centre = np.array([0.0, 0.0, PAIR_HEIGHT])
    lower_centre = np.array([0.0, 0.0, -PAIR_HEIGHT])

    def shifted_pair_flux(shifts: jax.Array) -> jax.Array:
        # A loop that is shifted has, at a point, the field of the loop about the origin
        # at the point less its centre and its shift.
        upper_field = loop_magnetic_field(
            position - upper_centre - shifts[0], PAIR_RADIUS, PAIR_CURRENT
        )
        lower_field = loop_magnetic_field(
            position - lower_centre - shifts[1], PAIR_RADIUS, PAIR_CURRENT
        )
        return relative_flux(upper_field + lower_field, normal, area)

    return np.asarray(jax.hessian(shifted_pair_flux)(jnp.zeros((2, 3)))).reshape(6, 6)


def test_infinite_angle_gives_half_the_laplacian_in_the_shift_of_each_loop() -> None:
    second_derivatives = second_derivatives_in_the_shifts_of_the_pair(TORUS_MINOR_RADIUS)
    # Eq. (H.10) with independent shifts of the variance sigma^2 in each direction.
    half_laplacian = 0.5 * float(np.trace(second_derivatives))

    sensitivity = curve_set_deviation_sensitivity(
        PAIR_COIL, PAIR_POINT_COUNT, [PAIR_CURRENT], 1, TORUS, *TORUS_GRID, np.inf
    )

    assert_allclose(sensitivity, half_laplacian, rtol=1e-8)
    # The curvatures along the axis and across it are of the size of their sum, so the
    # sum is no difference of large numbers.
    assert abs(half_laplacian) > 0.1 * np.abs(np.diag(second_derivatives)).max()


def test_sensitivity_is_negative_where_the_field_crosses_the_boundary_along_its_normal() -> None:
    # A torus flattened to 0.02 m lies across the field of the pair, so that the relative
    # squared flux is near its largest value and deviations lower it on average.
    vertical_radius = 0.02
    flattened_torus = [[[TORUS_MAJOR_RADIUS, 0.0]], [[TORUS_MINOR_RADIUS, vertical_radius]]]
    second_derivatives = second_derivatives_in_the_shifts_of_the_pair(vertical_radius)
    half_laplacian = 0.5 * float(np.trace(second_derivatives))

    sensitivity = curve_set_deviation_sensitivity(
        PAIR_COIL, PAIR_POINT_COUNT, [PAIR_CURRENT], 1, flattened_torus, *TORUS_GRID, np.inf
    )

    assert half_laplacian < 0.0
    assert_allclose(sensitivity, half_laplacian, rtol=1e-8)


@pytest.mark.parametrize("correlation_angle", [SOURCE_ANGLE, np.pi])
def test_sensitivity_is_that_of_the_covariance_as_printed(correlation_angle: float) -> None:
    coil_position, coil_tangent, currents = eight_coils()
    boundary = whole_ellipse()
    covariance = printed_covariance(correlation_angle)

    fields = [
        coil_points_field(coil_position[coil], coil_tangent[coil], currents[coil], boundary[0])
        for coil in range(8)
    ]
    trace = 0.0
    for coil in range(8):
        other_field = sum(fields) - fields[coil]

        def flux_of_one_coil(
            own: jax.Array, coil: int = coil, other_field: jax.Array = other_field
        ) -> jax.Array:
            own_field = coil_points_field(own[0], own[1], currents[coil], boundary[0])
            return relative_flux(other_field + own_field, boundary[1], boundary[2])

        own = jnp.stack([coil_position[coil], coil_tangent[coil]])
        # The axes are, twice, the position or the tangent, the point and the component.
        second_derivatives = np.asarray(jax.hessian(flux_of_one_coil)(own))
        trace += float(np.einsum("aicbjc,aibj->", second_derivatives, covariance))
    # Eq. (H.10): half the sum of the second derivatives times the covariances, which is
    # c(l) S for a unit sigma.
    expected = 0.5 * trace / value_at_zero(correlation_angle)

    sensitivity = curve_set_deviation_sensitivity(
        BASE_COILS,
        POINT_COUNT,
        BASE_CURRENTS,
        FIELD_PERIODS,
        ROTATING_ELLIPSE,
        *ELLIPSE_GRID,
        correlation_angle,
    )

    assert_allclose(sensitivity, expected, rtol=1e-8)


def test_value_at_zero_of_the_kernel_as_printed() -> None:
    # c(l) of section 17.1: the sum over whole turns adds 7.5e-6 to the variance at the
    # angle of the source and 27% at pi.
    assert_allclose(value_at_zero(SOURCE_ANGLE), 1.0 + 2.0 * np.exp(-12.5), rtol=1e-12)
    whole_turns = np.arange(1, 4)
    assert_allclose(
        value_at_zero(np.pi), 1.0 + 2.0 * np.sum(np.exp(-2.0 * whole_turns**2)), rtol=1e-12
    )


# Section 17.2 of docs/validation.md: the mean over sampled coil sets, at the tolerance
# of the plan.


def test_mean_flux_of_sampled_coil_sets_grows_by_the_sensitivity(
    source_angle_sensitivity: float,
) -> None:
    standard_deviation = 1.0e-3
    pair_count = 2000
    coil_position, coil_tangent, currents = eight_coils()
    boundary = whole_ellipse()

    # One draw of 64 numbers, the deviation and its derivative at the 32 points, has the
    # covariance of Eq. (5), which has fewer than 64 directions of a variance above
    # rounding: the draw is made along its eigenvectors.
    covariance = printed_covariance(SOURCE_ANGLE).reshape(2 * POINT_COUNT, 2 * POINT_COUNT)
    variance, direction = np.linalg.eigh(covariance)
    kept = variance > 1e-12 * variance.max()
    assert kept.sum() < 2 * POINT_COUNT
    factor = direction[:, kept] * np.sqrt(variance[kept])
    generator = np.random.default_rng(16)
    # The axes are the pair, the coil, the component, and the deviation or its derivative
    # at each point.
    draws = generator.standard_normal((pair_count, 8, 3, int(kept.sum()))) @ factor.T
    draws = standard_deviation * draws.reshape(pair_count, 8, 3, 2, POINT_COUNT)
    position_deviation = np.moveaxis(draws[:, :, :, 0, :], 2, 3)
    tangent_deviation = np.moveaxis(draws[:, :, :, 1, :], 2, 3)

    def pair_flux(position_shift: jax.Array, tangent_shift: jax.Array) -> jax.Array:
        # A coil set with the deviations and one with their opposites are as probable as
        # one another, and their mean has no term of first order.
        return 0.5 * (
            coil_points_flux(
                coil_position + position_shift, coil_tangent + tangent_shift, currents, boundary
            )
            + coil_points_flux(
                coil_position - position_shift, coil_tangent - tangent_shift, currents, boundary
            )
        )

    design_flux = float(
        coil_points_flux(jnp.asarray(coil_position), jnp.asarray(coil_tangent), currents, boundary)
    )
    sampled_flux = np.asarray(
        jax.lax.map(lambda pair: pair_flux(*pair), (position_deviation, tangent_deviation))
    )
    increase = sampled_flux - design_flux
    mean_increase = float(np.mean(increase))
    standard_error = float(np.std(increase, ddof=1)) / np.sqrt(pair_count)

    # With the kernel as printed the variance at a point is sigma^2 c(l).
    expected = standard_deviation**2 * value_at_zero(SOURCE_ANGLE) * source_angle_sensitivity
    assert standard_error < 0.05 * expected
    assert abs(mean_increase - expected) < 4.0 * standard_error


# The orders of a deviation, and its variances.


@pytest.mark.parametrize(("point_count", "highest_order"), [(8, 3), (9, 4)])
def test_series_of_a_deviation_has_the_orders_below_half_the_number_of_points(
    point_count: int, highest_order: int
) -> None:
    # Eight points tell the orders 0 to 3 apart and nine the orders 0 to 4: an even and
    # an odd number of points. At a correlation angle of 0.3 rad each of those orders has
    # a weight above 0.9, so the result depends on where the series is cut. The expected
    # value is Eq. (H.10) with the Fourier coefficients of the deviation of each of the
    # eight coils as the quantities, the series and the sum of the field being those
    # written in this file.
    correlation_angle = 0.3
    row_count = 2 * highest_order + 1
    harmonic, slope = series_matrices(row_count, point_count)
    padded = np.concatenate([BASE_COILS, np.zeros((2, row_count - 5, 3))], axis=1)
    coil_rows = jnp.asarray(images(padded).reshape(8, row_count, 3))
    boundary = whole_ellipse()
    order = (np.arange(row_count) + 1) // 2
    weight = np.where(order == 0, 1.0, 2.0 * np.exp(-0.5 * (order * correlation_angle) ** 2))
    # One weight for the constant and one for each order, over which the variance at a
    # point is shared.
    variance = weight / (weight[0] + np.sum(weight[2::2]))

    expected = 0.0
    for coil in range(8):

        def flux_of_deviation(deviation: jax.Array, coil: int = coil) -> jax.Array:
            rows = coil_rows.at[coil].add(deviation)
            return coil_points_flux(harmonic @ rows, slope @ rows, EIGHT_CURRENTS, boundary)

        second_derivatives = jax.hessian(flux_of_deviation)(jnp.zeros((row_count, 3)))
        own = np.einsum("mcmc->mc", np.asarray(second_derivatives))
        expected += 0.5 * float(np.sum(variance[:, None] * own))

    sensitivity = curve_set_deviation_sensitivity(
        BASE_COILS,
        point_count,
        BASE_CURRENTS,
        FIELD_PERIODS,
        ROTATING_ELLIPSE,
        *ELLIPSE_GRID,
        correlation_angle,
    )

    assert_allclose(sensitivity, expected, rtol=1e-10)


def test_variances_of_one_order_by_hand() -> None:
    # Three points keep the order 1: the weights are 1 for the constant and
    # 2 exp(-l^2 / 2) for its sine and for its cosine, over their sum for one of each.
    weight = 2.0 * np.exp(-0.5)

    assert_allclose(
        _deviation_variance(3, 1.0), np.array([1.0, weight, weight]) / (1.0 + weight), rtol=1e-14
    )


def test_covariance_of_the_series_is_the_kernel_over_its_value_at_zero() -> None:
    row_count = POINT_COUNT - 1
    angle = 2.0 * np.pi * np.arange(POINT_COUNT) / POINT_COUNT
    harmonic, _ = series_matrices(row_count, POINT_COUNT)

    variance = np.asarray(_deviation_variance(row_count, SOURCE_ANGLE))
    covariance = (harmonic * variance) @ harmonic.T

    printed = printed_kernel(angle[:, None] - angle[None, :], SOURCE_ANGLE, 0)
    assert_allclose(np.diag(covariance), np.ones(POINT_COUNT), rtol=1e-13)
    assert_allclose(covariance, printed / value_at_zero(SOURCE_ANGLE), rtol=0.0, atol=1e-13)


def test_infinite_angle_leaves_the_constant_alone() -> None:
    assert_allclose(_deviation_variance(5, np.inf), [1.0, 0.0, 0.0, 0.0, 0.0], rtol=0.0, atol=0.0)


def test_angle_of_zero_gives_every_order_from_one_the_weight_two() -> None:
    assert_allclose(
        _deviation_variance(5, 0.0), np.array([1.0, 2.0, 2.0, 2.0, 2.0]) / 5.0, rtol=1e-15
    )


def test_variances_follow_the_magnitude_of_the_angle() -> None:
    assert_allclose(_deviation_variance(7, -0.8), _deviation_variance(7, 0.8), rtol=1e-15)


def test_no_orders_have_no_variances() -> None:
    assert _deviation_variance(0, 1.0).shape == (0,)


# Invariants.

SMALL_GRID = (6, 3)
SMALL_POINT_COUNT = 12


def small_case(
    coil_set_coefficients: FloatArray | jax.Array = BASE_COILS,
    coil_currents: FloatArray | jax.Array = BASE_CURRENTS,
    plasma_surface_coefficients: FloatArray = ROTATING_ELLIPSE,
    correlation_angle: float | jax.Array = SOURCE_ANGLE,
) -> jax.Array:
    """The sensitivity of the coil set of two field periods on a coarse grid."""
    return curve_set_deviation_sensitivity(
        coil_set_coefficients,
        SMALL_POINT_COUNT,
        coil_currents,
        FIELD_PERIODS,
        plasma_surface_coefficients,
        *SMALL_GRID,
        correlation_angle,
    )


@pytest.fixture(scope="module")
def small_sensitivity() -> float:
    """The sensitivity of the coarse case as it is given."""
    return float(small_case())


@pytest.mark.parametrize("factor", [3.0, -0.25])
def test_sensitivity_does_not_change_with_the_size_of_the_currents(
    factor: float, small_sensitivity: float
) -> None:
    assert_allclose(small_case(coil_currents=factor * BASE_CURRENTS), small_sensitivity, rtol=1e-10)


def test_sensitivity_changes_with_the_ratio_of_the_currents(small_sensitivity: float) -> None:
    other = float(small_case(coil_currents=BASE_CURRENTS * np.array([1.0, 2.0])))

    assert abs(other - small_sensitivity) > 1e-3 * abs(small_sensitivity)


@pytest.mark.parametrize(("length", "current"), [(3.0, 1.0), (1e30, 1e-30), (1e-30, 1e30)])
def test_sensitivity_does_not_change_with_the_units(
    length: float, current: float, small_sensitivity: float
) -> None:
    # The flux is an area and the variance of a deviation another, so that their ratio
    # is the same in any unit of length. The second and the third case have a field of
    # 1e-60 and of 1e60 times that of the first.
    scaled = small_case(
        coil_set_coefficients=length * BASE_COILS,
        coil_currents=current * BASE_CURRENTS,
        plasma_surface_coefficients=length * ROTATING_ELLIPSE,
    )

    assert_allclose(scaled, small_sensitivity, rtol=1e-10)


def test_field_periods_can_be_given_as_coils(small_sensitivity: float) -> None:
    # The same torus with one field period: the coils of the second field period are
    # given with those of the first, the toroidal orders of the boundary are twice what
    # they were, and half a field period has twice the toroidal points.
    coils = np.concatenate([BASE_COILS, BASE_COILS * PERIOD_TURN])
    boundary = np.zeros((2, 5, 2))
    boundary[:, ::2, :] = ROTATING_ELLIPSE

    one_period = curve_set_deviation_sensitivity(
        coils,
        SMALL_POINT_COUNT,
        np.tile(BASE_CURRENTS, 2),
        1,
        boundary,
        SMALL_GRID[0],
        2 * SMALL_GRID[1],
        SOURCE_ANGLE,
    )

    assert_allclose(one_period, small_sensitivity, rtol=1e-10)


def test_rows_of_zeros_that_pad_a_coil_change_nothing(small_sensitivity: float) -> None:
    padded = np.concatenate([BASE_COILS, np.zeros((2, 4, 3))], axis=1)

    assert_allclose(small_case(coil_set_coefficients=padded), small_sensitivity, rtol=1e-12)


def test_coil_of_a_higher_order_than_its_points_tell_apart() -> None:
    # Four points keep the order 1 of a deviation, and the coils are of the order 2: the
    # deviation is added to the first three rows of each.
    case = (FIELD_PERIODS, ROTATING_ELLIPSE, *SMALL_GRID, SOURCE_ANGLE)
    padded = np.concatenate([BASE_COILS, np.zeros((2, 2, 3))], axis=1)

    sensitivity = curve_set_deviation_sensitivity(BASE_COILS, 4, BASE_CURRENTS, *case)

    assert np.isfinite(sensitivity)
    assert_allclose(
        curve_set_deviation_sensitivity(padded, 4, BASE_CURRENTS, *case), sensitivity, rtol=1e-12
    )


def test_angle_far_above_a_turn_is_a_rigid_shift() -> None:
    assert_allclose(
        small_case(correlation_angle=1.0e3), small_case(correlation_angle=np.inf), rtol=1e-14
    )


def test_sensitivity_changes_with_the_angle(small_sensitivity: float) -> None:
    rigid = float(small_case(correlation_angle=np.inf))

    assert abs(rigid - small_sensitivity) > 1e-2 * abs(small_sensitivity)


# JAX.


def test_derivative_with_respect_to_a_current_is_that_of_a_difference() -> None:
    def of_second_current(second_current: jax.Array) -> jax.Array:
        return small_case(coil_currents=jnp.stack([jnp.asarray(BASE_CURRENTS[0]), second_current]))

    step = 1.0e-4 * BASE_CURRENTS[1]
    difference = (
        of_second_current(jnp.asarray(BASE_CURRENTS[1] + step))
        - of_second_current(jnp.asarray(BASE_CURRENTS[1] - step))
    ) / (2.0 * step)

    assert_allclose(
        jax.grad(of_second_current)(jnp.asarray(BASE_CURRENTS[1])), difference, rtol=1e-6
    )


def of_angle(correlation_angle: float | jax.Array) -> jax.Array:
    """The sensitivity of the coarse case at the given correlation angle."""
    return small_case(correlation_angle=correlation_angle)


def test_derivative_with_respect_to_the_angle_is_that_of_a_difference() -> None:
    step = 1.0e-4
    difference = (of_angle(SOURCE_ANGLE + step) - of_angle(SOURCE_ANGLE - step)) / (2.0 * step)

    assert_allclose(jax.grad(of_angle)(SOURCE_ANGLE), difference, rtol=1e-6)


def test_derivative_with_respect_to_an_infinite_angle_is_zero() -> None:
    # The weight of every order from 1 is 2 exp(-n^2 l^2 / 2), whose slope
    # -2 n^2 l exp(-n^2 l^2 / 2) tends to zero as the angle l grows.
    assert_allclose(jax.grad(of_angle)(np.inf), 0.0, atol=0.0)


def test_infinite_angle_leaves_the_derivative_with_respect_to_a_current() -> None:
    # With the angle held, forward mode multiplies its rate of zero by the derivative with
    # respect to it, which must leave the derivative with respect to a current as it is:
    # a central difference.
    def of_second_current(second_current: jax.Array, correlation_angle: float) -> jax.Array:
        return small_case(
            coil_currents=jnp.stack([jnp.asarray(BASE_CURRENTS[0]), second_current]),
            correlation_angle=correlation_angle,
        )

    second_current = jnp.asarray(BASE_CURRENTS[1])
    step = 1.0e-4 * BASE_CURRENTS[1]
    difference = (
        of_second_current(second_current + step, np.inf)
        - of_second_current(second_current - step, np.inf)
    ) / (2.0 * step)

    for derivative in (jax.jacfwd, jax.jacrev):
        by_current, by_angle = derivative(of_second_current, argnums=(0, 1))(second_current, np.inf)
        assert_allclose(by_current, difference, rtol=1e-6)
        assert_allclose(by_angle, 0.0, atol=0.0)


def test_function_compiles_and_maps_over_the_angle(small_sensitivity: float) -> None:
    compiled = jax.jit(
        lambda coils, currents, angle: small_case(coils, currents, correlation_angle=angle)
    )
    angles = jnp.asarray([SOURCE_ANGLE, np.inf])

    assert_allclose(
        compiled(BASE_COILS, BASE_CURRENTS, SOURCE_ANGLE), small_sensitivity, rtol=1e-10
    )
    assert_allclose(
        jax.vmap(of_angle)(angles),
        [small_sensitivity, float(of_angle(np.inf))],
        rtol=1e-10,
    )


def test_result_is_float64() -> None:
    torus = [[[1, 0]], [[0.25, 0.25]]]
    coil = [[[1, 0, 0], [0, 0, -0.5], [0.5, 0, 0]]]
    for dtype in (np.int64, np.float32):
        result = curve_set_deviation_sensitivity(
            np.asarray(4 * np.asarray(coil), dtype=dtype),
            8,
            np.asarray([2], dtype=dtype),
            3,
            np.asarray(4 * np.asarray(torus), dtype=dtype),
            4,
            2,
            dtype(1),
        )

        assert isinstance(result, jax.Array)
        assert result.dtype == jnp.float64
        assert result.shape == ()
        assert np.isfinite(result)


# Arguments outside the domain.


def test_no_currents_leave_no_field_and_give_nan() -> None:
    assert np.isnan(small_case(coil_currents=np.zeros(2)))


def test_boundary_point_on_a_point_of_a_coil_gives_nan() -> None:
    torus = np.array([[[1.0, 0.0]], [[0.3, 0.3]]])
    boundary_point = np.asarray(surface_position(torus, FIELD_PERIODS, 4, 1))[0]
    # The point of a coil at the curve parameter zero is its constant plus its cosine of
    # the order 1: it is the first point of the boundary, which is at the height zero.
    coil = np.array(
        [[[boundary_point[0], boundary_point[1], 0.5], [0.3, 0.0, 0.0], [0.0, 0.0, -0.5]]]
    )

    sensitivity = curve_set_deviation_sensitivity(coil, 8, [1.0e5], FIELD_PERIODS, torus, 4, 1, 1.0)

    assert boundary_point[2] == 0.0
    assert np.isnan(sensitivity)


def test_no_coils_give_zero() -> None:
    assert small_case(np.zeros((0, 5, 3)), np.zeros(0)) == 0.0


@pytest.mark.parametrize("point_count", [0, -3])
def test_no_points_on_a_coil_leave_no_deviation_and_give_zero(point_count: int) -> None:
    sensitivity = curve_set_deviation_sensitivity(
        BASE_COILS, point_count, BASE_CURRENTS, FIELD_PERIODS, ROTATING_ELLIPSE, *SMALL_GRID, 1.0
    )

    assert sensitivity == 0.0


@pytest.mark.parametrize("grid", [(0, 3), (6, 0)])
def test_no_points_of_the_boundary_give_zero(grid: tuple[int, int]) -> None:
    sensitivity = curve_set_deviation_sensitivity(
        BASE_COILS, SMALL_POINT_COUNT, BASE_CURRENTS, FIELD_PERIODS, ROTATING_ELLIPSE, *grid, 1.0
    )

    assert sensitivity == 0.0


@pytest.mark.parametrize("field_period_count", [0, -2])
def test_no_field_periods_leave_no_coil_and_give_zero(field_period_count: int) -> None:
    sensitivity = curve_set_deviation_sensitivity(
        BASE_COILS,
        SMALL_POINT_COUNT,
        BASE_CURRENTS,
        field_period_count,
        ROTATING_ELLIPSE,
        *SMALL_GRID,
        1.0,
    )

    assert sensitivity == 0.0


@pytest.mark.parametrize("wrong_shape", [(3,), (5, 3), (2, 5, 2), (1, 2, 5, 3)])
def test_wrong_shapes_of_the_coil_set_raise(wrong_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="coil_set_coefficients"):
        small_case(coil_set_coefficients=np.ones(wrong_shape))


@pytest.mark.parametrize("wrong_shape", [(), (1,), (3,), (2, 1)])
def test_wrong_shapes_of_the_currents_raise(wrong_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="coil_currents"):
        small_case(coil_currents=np.ones(wrong_shape))


@pytest.mark.parametrize("wrong_shape", [(3,), (2, 3), (2, 2, 2), (2, 3, 3), (1, 2, 3, 2)])
def test_wrong_shapes_of_the_boundary_raise(wrong_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="plasma_surface_coefficients"):
        small_case(plasma_surface_coefficients=np.ones(wrong_shape))
