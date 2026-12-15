"""Tests of the coils and the currents that the symmetry of a stellarator completes.

A field with the symmetry of a stellarator has ``(B_R, B_phi, B_Z)(R, -phi, -Z) =
(-B_R, B_phi, B_Z)(R, phi, Z)`` (L.-M. Imbert-Gérard, E. J. Paul and A. M. Wright,
arXiv:1908.05360, Eqs. (332) to (334)), and one with ``Np`` field periods is the same
after a turn of ``2 pi / Np`` about the ``z`` axis. Expected values are images worked
out by hand, the law of Ampère, those two symmetries of the field and points that
SIMSOPT prints. None comes from the code under test.

The cases and the tolerances of the tests named after section 14.1 of
``docs/validation.md`` were committed there before this code existed. The order of the
coils is compared with SIMSOPT in ``tests/test_stage_two_validation.py`` for two field
periods, and here for three and five, with the points that SIMSOPT prints (section 14.4).

Of the invariants CLAUDE.md lists, these apply and are tested: symmetry (the two
symmetries of the field of the completed coil set) and linearity in ``coil_current``
(the currents of the images follow those of the coils of half a field period, and the
circulation of the field follows their sum). Zero divergence and the far-field limit
are tested for the field itself, in ``tests/test_coil_set.py``: the two functions here
give coils and currents, and no field.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from bforge import (
    MU_0,
    curve_position,
    curve_set_magnetic_field,
    symmetric_coil_currents,
    symmetric_coil_set,
)

FloatArray = NDArray[np.float64]

FIELD_PERIODS = 2
POINT_COUNT = 64


def base_coil(toroidal_angle: float, sine_two: FloatArray, cosine_two: FloatArray) -> FloatArray:
    """A coil around the circle R = 1 m, z = 0, as coefficients of order 2, in m.

    Its first harmonics are a circle of radius 0.5 m about the point of that circle at
    the given toroidal angle, in the plane through the axis there. The current flows in
    the direction of increasing curve parameter, which is down the leg that is away
    from the axis. The second harmonics are given by their components along the
    radial, the toroidal and the vertical direction at that angle.
    """
    radial = np.array([np.cos(toroidal_angle), np.sin(toroidal_angle), 0.0])
    toroidal = np.array([-np.sin(toroidal_angle), np.cos(toroidal_angle), 0.0])
    vertical = np.array([0.0, 0.0, 1.0])
    frame = np.stack([radial, toroidal, vertical])
    return np.stack([radial, -0.5 * vertical, 0.5 * radial, sine_two @ frame, cosine_two @ frame])


# Two coils in half a field period of two, at the toroidal angles pi / 8 and 3 pi / 8,
# with second harmonics of up to 0.05 m that take them out of their planes.
BASE_COILS: FloatArray = np.stack(
    [
        base_coil(np.pi / 8.0, np.array([0.0, 0.05, 0.0]), np.array([0.03, 0.0, 0.0])),
        base_coil(3.0 * np.pi / 8.0, np.array([0.0, -0.03, 0.02]), np.array([0.0, 0.04, 0.0])),
    ]
)
BASE_CURRENTS: FloatArray = np.array([1.0e5, 1.3e5])


def cylindrical_components(vectors: FloatArray, toroidal_angle: FloatArray) -> FloatArray:
    """Components of vectors along the radial, the toroidal and the vertical direction."""
    cosine, sine = np.cos(toroidal_angle), np.sin(toroidal_angle)
    return np.stack(
        [
            vectors[:, 0] * cosine + vectors[:, 1] * sine,
            -vectors[:, 0] * sine + vectors[:, 1] * cosine,
            vectors[:, 2],
        ],
        axis=1,
    )


def cartesian_points(
    radius: FloatArray, toroidal_angle: FloatArray, height: FloatArray
) -> FloatArray:
    """Points given by their cylindrical coordinates, in m."""
    return np.stack(
        [radius * np.cos(toroidal_angle), radius * np.sin(toroidal_angle), height], axis=1
    )


def circulation_about_the_axis(coil_currents: FloatArray | jax.Array) -> float:
    """Integral of the field of the eight coils along the circle R = 1 m, z = 0, in T m.

    The circle is followed in the direction of increasing toroidal angle, over 128
    points.
    """
    step_count = 128
    toroidal_angle = 2.0 * np.pi * np.arange(step_count) / step_count
    zero = np.zeros(step_count)
    field = np.asarray(
        curve_set_magnetic_field(
            symmetric_coil_set(BASE_COILS, FIELD_PERIODS),
            POINT_COUNT,
            coil_currents,
            cartesian_points(zero + 1.0, toroidal_angle, zero),
        )
    )
    toroidal_field = cylindrical_components(field, toroidal_angle)[:, 1]
    return float(np.sum(toroidal_field) * 2.0 * np.pi / step_count)


# Section 14.1 of docs/validation.md: the law of Ampère and the two symmetries of the
# field, at tolerances fixed before the code.


def test_field_circulates_about_the_axis_with_the_current_of_every_coil() -> None:
    # The circle passes through all eight coils, and each coil and each image carries
    # its current through it in the same sense: down the leg away from the axis, which
    # by the right-hand rule gives a field along the direction of increasing toroidal
    # angle. So the integral is mu_0 times 2 Np (I_1 + I_2).
    circulation = circulation_about_the_axis(symmetric_coil_currents(BASE_CURRENTS, FIELD_PERIODS))

    assert_allclose(circulation, 2 * FIELD_PERIODS * MU_0 * np.sum(BASE_CURRENTS), rtol=1e-10)


def test_circulation_vanishes_where_the_images_under_the_half_turn_keep_their_currents() -> None:
    # The half turn about the x axis reverses the sense in which a coil goes around the
    # circle. With the same current in such an image as in its coil, the two cancel.
    not_reversed = np.tile(BASE_CURRENTS, 2 * FIELD_PERIODS)

    circulation = circulation_about_the_axis(not_reversed)

    assert abs(circulation) < 1e-10 * 2 * FIELD_PERIODS * MU_0 * np.sum(BASE_CURRENTS)


def test_circulation_follows_the_sum_of_the_currents() -> None:
    currents = np.array([-2.0e5, 0.7e5])

    circulation = circulation_about_the_axis(symmetric_coil_currents(currents, FIELD_PERIODS))

    assert_allclose(circulation, 2 * FIELD_PERIODS * MU_0 * np.sum(currents), rtol=1e-10)


def test_field_has_the_symmetry_of_a_stellarator_and_the_field_periods() -> None:
    generator = np.random.default_rng(14)
    radius = generator.uniform(0.8, 1.2, 12)
    toroidal_angle = generator.uniform(0.0, 2.0 * np.pi, 12)
    height = generator.uniform(-0.15, 0.15, 12)
    coil_set = symmetric_coil_set(BASE_COILS, FIELD_PERIODS)
    currents = symmetric_coil_currents(BASE_CURRENTS, FIELD_PERIODS)

    def components(angle: FloatArray, vertical: FloatArray) -> FloatArray:
        field = curve_set_magnetic_field(
            coil_set, POINT_COUNT, currents, cartesian_points(radius, angle, vertical)
        )
        return cylindrical_components(np.asarray(field), angle)

    here = components(toroidal_angle, height)
    mirrored = components(-toroidal_angle, -height)
    next_period = components(toroidal_angle + 2.0 * np.pi / FIELD_PERIODS, height)

    largest_field = np.max(np.linalg.norm(here, axis=1))
    parity = np.array([-1.0, 1.0, 1.0])
    assert np.max(np.linalg.norm(mirrored - parity * here, axis=1)) < 1e-12 * largest_field
    assert np.max(np.linalg.norm(next_period - here, axis=1)) < 1e-12 * largest_field
    # The radial field is not small, so the reversed sign of the first component is
    # tested: with the currents of the images not reversed it would fail.
    assert np.max(np.abs(here[:, 0])) > 1e-3 * largest_field


# The images, by hand.


def test_images_of_one_coil_with_two_field_periods() -> None:
    # A turn of half a turn about z takes (x, y, z) to (-x, -y, z), and the half turn
    # about the x axis takes (x, y, z) to (x, -y, -z). Every row of coefficients is a
    # vector and is mapped alike. The order is: the coil, its image under the half
    # turn about x, and then the same two turned about z.
    coil = np.array([[[1.0, 2.0, 3.0], [0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]]])

    images = symmetric_coil_set(coil, 2)

    expected = np.array(
        [
            [[1.0, 2.0, 3.0], [0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]],
            [[1.0, -2.0, -3.0], [0.1, -0.2, -0.3], [-0.4, -0.5, -0.6]],
            [[-1.0, -2.0, 3.0], [-0.1, -0.2, 0.3], [0.4, -0.5, 0.6]],
            [[-1.0, 2.0, -3.0], [-0.1, 0.2, -0.3], [0.4, 0.5, -0.6]],
        ]
    )
    # Turns by whole quarter turns are exact.
    assert_array_equal(images, expected)


def test_quarter_turns_are_exact() -> None:
    # With four field periods the turns about z are by quarter turns: (x, y, z) goes
    # to (-y, x, z), (-x, -y, z) and (y, -x, z).
    coil = np.array([[[1.0, 2.0, 3.0]]])

    images = symmetric_coil_set(coil, 4)

    expected = [
        [1.0, 2.0, 3.0],
        [1.0, -2.0, -3.0],
        [-2.0, 1.0, 3.0],
        [-2.0, -1.0, -3.0],
        [-1.0, -2.0, 3.0],
        [-1.0, 2.0, -3.0],
        [2.0, -1.0, 3.0],
        [2.0, 1.0, -3.0],
    ]
    assert_array_equal(images[:, 0, :], expected)


def test_images_with_three_field_periods() -> None:
    # A turn by a third of a turn about z takes (1, 0, 0) to (-1/2, sqrt(3)/2, 0), and
    # the half turn about x is applied after it.
    coil = np.array([[[1.0, 0.0, 2.0]]])
    half_root_three = 0.5 * np.sqrt(3.0)

    images = symmetric_coil_set(coil, 3)

    expected = [
        [1.0, 0.0, 2.0],
        [1.0, 0.0, -2.0],
        [-0.5, half_root_three, 2.0],
        [-0.5, -half_root_three, -2.0],
        [-0.5, -half_root_three, 2.0],
        [-0.5, half_root_three, -2.0],
    ]
    assert_allclose(images[:, 0, :], expected, rtol=1e-14, atol=1e-15)


def test_coils_of_half_a_field_period_keep_their_order_in_every_group() -> None:
    # Two coils: first the two as given, then their two images under the half turn
    # about x, then the same four turned about z by half a turn.
    coils = np.array([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]])

    images = symmetric_coil_set(coils, 2)

    expected = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [1.0, -2.0, -3.0],
        [4.0, -5.0, -6.0],
        [-1.0, -2.0, 3.0],
        [-4.0, -5.0, 6.0],
        [-1.0, 2.0, -3.0],
        [-4.0, 5.0, -6.0],
    ]
    assert_array_equal(images[:, 0, :], expected)


def test_currents_are_reversed_in_the_images_under_the_half_turn() -> None:
    currents = symmetric_coil_currents([3.0, -5.0], 2)

    assert_array_equal(currents, [3.0, -5.0, -3.0, 5.0, 3.0, -5.0, -3.0, 5.0])


def test_one_field_period_gives_a_coil_and_its_image_under_the_half_turn() -> None:
    coil = np.array([[[1.0, 2.0, 3.0], [0.1, 0.2, 0.3]]])

    assert_array_equal(
        symmetric_coil_set(coil, 1),
        [[[1.0, 2.0, 3.0], [0.1, 0.2, 0.3]], [[1.0, -2.0, -3.0], [0.1, -0.2, -0.3]]],
    )
    assert_array_equal(symmetric_coil_currents([7.0], 1), [7.0, -7.0])


# Section 14.4 of docs/validation.md: two coils, none of whose images is another, as the
# rows of their constant, first sine and first cosine, in m, and what
# validation/simsopt_coil_order.py prints for them with SIMSOPT 1.11.1: the first point of
# every coil, in m, in its order.
ORDER_COILS: FloatArray = np.array(
    [
        [[1.0, 0.2, 0.1], [0.1, -0.3, 0.4], [0.5, 0.1, -0.2]],
        [[0.8, 0.5, -0.1], [-0.2, 0.4, 0.3], [0.3, 0.2, 0.4]],
    ]
)
ORDER_CURRENTS: FloatArray = np.array([1.0e5, 1.3e5])
SIMSOPT_FIRST_POINTS: dict[int, FloatArray] = {
    3: np.array(
        [
            [1.5, 0.30000000000000004, -0.1],
            [1.1, 0.7, 0.30000000000000004],
            [1.5, -0.30000000000000004, 0.1],
            [1.1, -0.7, -0.30000000000000004],
            [-1.0098076211353315, 1.149038105676658, -0.1],
            [-1.156217782649107, 0.6026279441628828, 0.30000000000000004],
            [-1.0098076211353315, -1.149038105676658, 0.1],
            [-1.156217782649107, -0.6026279441628828, -0.30000000000000004],
            [-0.4901923788646691, -1.4490381056766577, -0.1],
            [0.05621778264910633, -1.3026279441628825, 0.30000000000000004],
            [-0.4901923788646691, 1.4490381056766577, 0.1],
            [0.05621778264910633, 1.3026279441628825, -0.30000000000000004],
        ]
    ),
    5: np.array(
        [
            [1.5, 0.30000000000000004, -0.1],
            [1.1, 0.7, 0.30000000000000004],
            [1.5, -0.30000000000000004, 0.1],
            [1.1, -0.7, -0.30000000000000004],
            [0.17820853667387507, 1.5192898727552144, -0.1],
            [-0.32582086759416523, 1.2624740639871321, 0.30000000000000004],
            [0.17820853667387507, -1.5192898727552144, 0.1],
            [-0.32582086759416523, -1.2624740639871321, -0.30000000000000004],
            [-1.389861067250163, 0.6389727801262256, -0.1],
            [-1.3013683704171735, 0.08025188145925757, 0.30000000000000004],
            [-1.389861067250163, -0.6389727801262256, 0.1],
            [-1.3013683704171735, -0.08025188145925757, -0.30000000000000004],
            [-1.0371899158746793, -1.124382976751194, -0.1],
            [-0.4784690172077112, -1.2128756735841835, 0.30000000000000004],
            [-1.0371899158746793, 1.124382976751194, 0.1],
            [-0.4784690172077112, 1.2128756735841835, -0.30000000000000004],
            [0.748842446450967, -1.3338796761302463, -0.1],
            [1.0056582552190496, -0.8298502718622061, 0.30000000000000004],
            [0.748842446450967, 1.3338796761302463, 0.1],
            [1.0056582552190496, 0.8298502718622061, -0.30000000000000004],
        ]
    ),
}


@pytest.mark.parametrize("field_period_count", [3, 5])
def test_order_of_the_coils_is_that_of_simsopt(field_period_count: int) -> None:
    # With two field periods a half turn before the turn gives the same coils as one
    # after it. With three and five it gives them in another order.
    expected = SIMSOPT_FIRST_POINTS[field_period_count]
    images = symmetric_coil_set(ORDER_COILS, field_period_count)
    first_points = np.stack([np.asarray(curve_position(image, 8))[0] for image in images])

    assert_allclose(first_points, expected, rtol=0.0, atol=1e-12 * np.max(np.abs(expected)))
    assert_array_equal(
        symmetric_coil_currents(ORDER_CURRENTS, field_period_count),
        np.tile([1.0e5, 1.3e5, -1.0e5, -1.3e5], field_period_count),
    )


def test_points_of_an_image_are_the_images_of_the_points() -> None:
    # The map is linear, so it acts on a point of the curve as on its coefficients. The
    # half turn about x follows the turn about z.
    field_period_count = 3
    images = np.asarray(symmetric_coil_set(BASE_COILS, field_period_count))
    points = np.asarray(curve_position(BASE_COILS[1], 16))
    half_turn = np.diag([1.0, -1.0, -1.0])

    for period in range(field_period_count):
        angle = 2.0 * np.pi * period / field_period_count
        turn = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        turned = np.asarray(curve_position(images[4 * period + 1], 16))
        flipped = np.asarray(curve_position(images[4 * period + 3], 16))
        assert_allclose(turned, points @ turn.T, rtol=1e-13, atol=1e-14)
        assert_allclose(flipped, points @ (half_turn @ turn).T, rtol=1e-13, atol=1e-14)


def test_images_are_linear_in_the_coefficients() -> None:
    combined = symmetric_coil_set(2.0 * BASE_COILS - 3.0 * BASE_COILS[::-1], 3)

    expected = 2.0 * np.asarray(symmetric_coil_set(BASE_COILS, 3)) - 3.0 * np.asarray(
        symmetric_coil_set(BASE_COILS[::-1], 3)
    )
    assert_allclose(combined, expected, rtol=1e-13, atol=1e-14)


# JAX: derivatives, compilation and types.


def test_derivative_of_an_image_is_its_map() -> None:
    # The image of the coefficient (x, y, z) under the half turn about x after half a
    # turn about z is (-x, y, -z), so its derivative is diag(-1, 1, -1).
    def last_image(coefficient: jax.Array) -> jax.Array:
        return symmetric_coil_set(coefficient[None, None, :], 2)[3, 0]

    jacobian = jax.jacfwd(last_image)(jnp.asarray([1.0, 2.0, 3.0]))

    assert_array_equal(jacobian, np.diag([-1.0, 1.0, -1.0]))


def test_functions_compile() -> None:
    compiled_set = jax.jit(lambda coefficients: symmetric_coil_set(coefficients, 3))
    compiled_currents = jax.jit(lambda currents: symmetric_coil_currents(currents, 3))

    assert_allclose(
        compiled_set(BASE_COILS), symmetric_coil_set(BASE_COILS, 3), rtol=1e-13, atol=1e-14
    )
    assert_array_equal(compiled_currents(BASE_CURRENTS), symmetric_coil_currents(BASE_CURRENTS, 3))


def test_results_are_float64() -> None:
    integer_coils = [[[1, 2, 3], [0, 1, 0]], [[4, 5, 6], [1, 0, 0]]]
    coil_set = symmetric_coil_set(integer_coils, 3)
    currents = symmetric_coil_currents(np.array([1, 2], dtype=np.float32), 3)

    for result, shape in ((coil_set, (12, 2, 3)), (currents, (12,))):
        assert isinstance(result, jax.Array)
        assert result.dtype == jnp.float64
        assert result.shape == shape


# Arguments outside the domain.


@pytest.mark.parametrize("field_period_count", [0, -2])
def test_no_field_periods_give_no_coils(field_period_count: int) -> None:
    assert symmetric_coil_set(BASE_COILS, field_period_count).shape == (0, 5, 3)
    assert symmetric_coil_currents(BASE_CURRENTS, field_period_count).shape == (0,)


def test_no_coils_give_no_coils() -> None:
    assert symmetric_coil_set(np.zeros((0, 5, 3)), 2).shape == (0, 5, 3)
    assert symmetric_coil_currents(np.zeros(0), 2).shape == (0,)


@pytest.mark.parametrize("wrong_shape", [(3,), (5, 3), (2, 5, 2), (1, 2, 5, 3)])
def test_wrong_shapes_of_the_coil_set_raise(wrong_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"coil_set_coefficients must have shape \(C, M, 3\)"):
        symmetric_coil_set(np.ones(wrong_shape), 2)


@pytest.mark.parametrize("wrong_shape", [(), (2, 1), (1, 2, 1)])
def test_wrong_shapes_of_the_currents_raise(wrong_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"coil_currents must have shape \(C,\)"):
        symmetric_coil_currents(np.ones(wrong_shape), 2)
