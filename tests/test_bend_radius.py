"""Tests of the smallest bend radius of a coil and of the turns of its winding pack.

The radius of curvature is the inverse of the curvature of S. Hurwitz, M. Landreman and
T. M. Antonsen, arXiv:2310.09313, Eq. (3a), of the centre line or of the curve that a
corner of the winding pack follows (M. Landreman, S. Hurwitz and T. M. Antonsen,
arXiv:2310.12087, Eq. (6)). The result is the smooth minimum of G. A. Wrenn, NASA
Contractor Report 4220 (1989), Eqs. (3), (4) and (6), over the points of the coil.
Sections 12.2 and 12.4 of ``docs/validation.md`` fix the cases and the tolerances of the
tests that cite them. They were committed before this file and the functions existed.

Expected values come from the closed forms of a circle, of an ellipse and of a figure of
eight, from central differences of the positions of the corners, which ``curve_position``,
``winding_pack_normal`` and ``winding_pack_binormal`` give, from ``curve_curvature``,
which pull request 1 validated, and from the strain of a tape of C. Paz-Soldan,
arXiv:2003.02154, Eq. (1). None comes from the code under test.

Of the invariants CLAUDE.md lists, symmetry applies and is tested: rotation, translation,
reflection, scaling and reversal of the direction of the curve. Zero divergence,
linearity in ``coil_current`` and the far-field limit do not apply, because a bend radius
is a property of the shape of the coil and no field.
"""

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from bforge import (
    curve_bend_radius,
    curve_curvature,
    curve_position,
    tape_bending_strain,
    winding_pack_bend_radius,
    winding_pack_binormal,
    winding_pack_normal,
)

FloatArray = NDArray[np.float64]
RotationFunction = Callable[[FloatArray], FloatArray]

# The cases of section 12.2 of docs/validation.md.
POINT_COUNT = 128
SMOOTHING_LENGTH = 1.0e-4

# A proper rotation: 0.7 rad about z, then 1.1 rad about x.
ROTATION: FloatArray = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
TRANSLATION: FloatArray = np.array([0.4, -1.3, 2.2])

CIRCLE: FloatArray = np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]])
# The ellipse (0.3 + 1.6 cos(phi), -0.2 + sin(phi), 0.1), in a plane and off the origin.
ELLIPSE: FloatArray = np.array([[0.3, -0.2, 0.1], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0]])
# The non-planar curve of tests/test_tape.py: order 2, no symmetry, about 1.6 m by 1 m.
GENERAL_CURVE: FloatArray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.6, 0.0, 0.0],
        [0.1, 0.0, 0.25],
        [0.0, 0.05, 0.3],
    ]
)
# The three coils of tests/test_clearance.py.
THREE_COILS: FloatArray = np.array(
    [
        GENERAL_CURVE,
        [[0.4, 0.3, 1.1], [0.0, 1.0, 0.2], [1.5, 0.0, 0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[-0.3, 0.2, -1.3], [0.1, 0.9, 0.0], [1.4, 0.0, -0.2], [0.0, 0.1, 0.1], [0.05, 0.0, 0.15]],
    ]
)
# The curve (cos(phi), sin(phi) + sin(3 phi) / 9, 0), which is straight at phi = pi / 2.
STRAIGHT_POINT_CURVE: FloatArray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0 / 9.0, 0.0],
    ]
)


def angles(point_count: int) -> FloatArray:
    """Curve parameter of each point of the uniform grid."""
    grid: FloatArray = 2.0 * np.pi * np.arange(point_count) / point_count
    return grid


def section_rotation(parameter: FloatArray) -> FloatArray:
    """The rotation 0.6 + 0.3 sin(phi) + 0.2 cos(2 phi) of section 8.1, in rad."""
    rotation: FloatArray = 0.6 + 0.3 * np.sin(parameter) + 0.2 * np.cos(2.0 * parameter)
    return rotation


def swaying_rotation(parameter: FloatArray) -> FloatArray:
    """The rotation -0.4 + 0.2 cos(phi), in rad."""
    rotation: FloatArray = -0.4 + 0.2 * np.cos(parameter)
    return rotation


def uniform_rotation(parameter: FloatArray) -> FloatArray:
    """The rotation 0.1 rad at every point."""
    rotation: FloatArray = np.full(parameter.shape, 0.1)
    return rotation


THREE_ROTATIONS: list[RotationFunction] = [section_rotation, swaying_rotation, uniform_rotation]


def corner_radii_by_differences(
    curve_coefficients: FloatArray,
    rotation: RotationFunction,
    winding_pack_width: float,
    winding_pack_ratio: float,
    point_count: int,
    fine_count: int,
) -> FloatArray:
    """Radius of curvature of the four corner curves of a winding pack, of shape (4, N).

    The positions of the corners are taken on a grid of ``fine_count`` points, which is
    a multiple of ``point_count``, and differentiated twice with respect to the curve
    parameter by central differences of fourth order. The radius of curvature of a
    curve R is |R'|^3 / |R' x R''|.
    """
    fine_rotation = rotation(angles(fine_count))
    position = np.asarray(curve_position(curve_coefficients, fine_count))
    normal = np.asarray(winding_pack_normal(curve_coefficients, fine_count, fine_rotation))
    binormal = np.asarray(winding_pack_binormal(curve_coefficients, fine_count, fine_rotation))
    step = 2.0 * np.pi / fine_count
    radii = []
    for normal_sign, binormal_sign in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        corner = (
            position
            + normal_sign * 0.5 * winding_pack_width * normal
            + binormal_sign * 0.5 * winding_pack_width / winding_pack_ratio * binormal
        )
        ahead, behind = np.roll(corner, -1, axis=0), np.roll(corner, 1, axis=0)
        two_ahead, two_behind = np.roll(corner, -2, axis=0), np.roll(corner, 2, axis=0)
        velocity = (-two_ahead + 8.0 * ahead - 8.0 * behind + two_behind) / (12.0 * step)
        acceleration = (-two_ahead + 16.0 * ahead - 30.0 * corner + 16.0 * behind - two_behind) / (
            12.0 * step**2
        )
        radius = np.linalg.norm(velocity, axis=-1) ** 3 / np.linalg.norm(
            np.cross(velocity, acceleration), axis=-1
        )
        radii.append(radius[:: fine_count // point_count])
    corner_radii: FloatArray = np.array(radii)
    return corner_radii


# Closed forms: the validation of section 12.2 of docs/validation.md.


def test_bend_radius_of_a_circle_is_its_radius_less_the_offset_of_equal_values() -> None:
    # Every point of a circle has the radius of curvature R, so the smooth minimum of
    # N equal values is R - l ln N exactly.
    radius = curve_bend_radius(CIRCLE, POINT_COUNT, SMOOTHING_LENGTH)
    assert_allclose(radius, 2.0 - SMOOTHING_LENGTH * math.log(POINT_COUNT), rtol=1e-12)


def test_bend_radius_of_an_ellipse() -> None:
    # An ellipse of semi-axes A = 1.6 m and B = 1 m is sharpest at the two ends of its
    # long axis, where its radius of curvature is B^2 / A = 0.625 m. They are points 0
    # and 64 of the grid. Tolerance of section 12.2: l ln K = 4.85e-4 m.
    radius = curve_bend_radius(ELLIPSE, POINT_COUNT, SMOOTHING_LENGTH)
    assert_allclose(radius, 0.625, rtol=7.8e-4)
    assert 0.625 - SMOOTHING_LENGTH * math.log(POINT_COUNT) <= float(radius) <= 0.625
    # The radius of curvature (A^2 sin^2 + B^2 cos^2)^(3/2) / (A B) is 3.5e-3 m larger
    # at the points next to the two, 35 smoothing lengths, so two values carry the sum.
    assert_allclose(radius, 0.625 - SMOOTHING_LENGTH * math.log(2.0), rtol=1e-10)


@pytest.mark.parametrize(
    ("rotation", "tolerance", "tied_curves"),
    [(0.0, 3.4e-4, 2), (0.5 * math.pi, 3.7e-4, 2), (0.3, 3.5e-4, 1)],
)
def test_bend_radius_of_the_corners_of_a_winding_pack_on_a_circle(
    rotation: float, tolerance: float, tied_curves: int
) -> None:
    # The winding pack is a = 0.3 m along its normal by b = 0.6 m. At a uniform rotation
    # its corners are (a / 2) cos(alpha) + (b / 2) sin(alpha), with either sign of each
    # term, farther from the axis than the centre line, and each follows a circle. The
    # smallest has the radius R - (a / 2) |cos| - (b / 2) |sin|: 1.85 m, 1.7 m and
    # 1.768043 m. Tolerance of section 12.2: l ln K = 6.24e-4 m.
    expected = 2.0 - 0.15 * abs(math.cos(rotation)) - 0.3 * abs(math.sin(rotation))
    radius = winding_pack_bend_radius(CIRCLE, POINT_COUNT, 0.3, 0.5, rotation, SMOOTHING_LENGTH)
    assert_allclose(radius, expected, rtol=tolerance)
    # At no rotation and at a quarter turn two corners share the smallest circle, and
    # the next circle is 0.3 m or more larger: the smooth minimum is that of 2 N or of N
    # equal values.
    offset = SMOOTHING_LENGTH * math.log(tied_curves * POINT_COUNT)
    assert_allclose(radius, expected - offset, rtol=1e-10)


def test_corner_radii_of_the_closed_form_are_those_of_the_table() -> None:
    expected = [
        2.0 - 0.15 * abs(math.cos(rotation)) - 0.3 * abs(math.sin(rotation))
        for rotation in (0.0, 0.5 * math.pi, 0.3)
    ]
    assert_allclose(expected, [1.85, 1.7, 1.768043], rtol=1e-6)


def test_bend_radius_of_a_twisting_winding_pack_matches_differences() -> None:
    # Last row of the table of section 12.2: a winding pack of 0.1 m by 0.2 m on a curve
    # that does not lie in a plane, turned by the rotation of section 8.1. The radii of
    # the corner curves come from differences of fourth order with a step of 2 pi / 4096.
    reference = corner_radii_by_differences(GENERAL_CURVE, section_rotation, 0.1, 0.5, 64, 4096)
    radius = winding_pack_bend_radius(
        GENERAL_CURVE, 64, 0.1, 0.5, section_rotation(angles(64)), 1.0e-9
    )
    assert_allclose(radius, np.min(reference), rtol=1e-6)
    # The winding pack matters: the centre line bends less sharply than its inner turn.
    assert float(radius) < float(curve_bend_radius(GENERAL_CURVE, 64, 1.0e-9)) - 0.02


# The strain of a tape: section 12.2 of docs/validation.md.


def test_tape_on_its_side_is_strained_by_its_width_over_twice_the_bend_radius() -> None:
    # Eq. (1) of Paz-Soldan at the edge of the tape: w / (2 r). A tape of 4 mm that lies
    # in the plane of a circle of radius 0.5 m bends to that radius in its own plane.
    small_circle = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.0, 0.0]]
    strain = tape_bending_strain(small_circle, 8, 0.5 * math.pi, 0.004)
    radius = curve_bend_radius(small_circle, 8, 1.0e-9)
    assert_allclose(strain, 0.004 / (2.0 * float(radius)), rtol=1e-6)
    assert_allclose(strain, 0.004, rtol=1e-6)


@pytest.mark.parametrize("smoothing_length", [1.0e-9, 1.0e-2])
def test_bend_radius_bounds_the_bending_strain_of_a_tape_at_any_rotation(
    smoothing_length: float,
) -> None:
    # The strain takes the part of the curvature along the binormal of the winding pack,
    # which is at most the curvature, and the smooth minimum is at most the smallest
    # radius: the strain is at most w / (2 r) everywhere, whatever the rotation.
    tape_width = 0.004
    radius = float(curve_bend_radius(GENERAL_CURVE, 64, smoothing_length))
    largest_strains = [
        float(np.max(tape_bending_strain(GENERAL_CURVE, 64, rotation, tape_width)))
        for rotation in (0.0, 0.4, 0.5 * math.pi, section_rotation(angles(64)))
    ]
    assert max(largest_strains) <= tape_width / (2.0 * radius)


# The exact minimum on the same samples: section 12.4 of docs/validation.md.


@pytest.mark.parametrize("smoothing_length", [1.0e-2, 1.0e-3, 1.0e-4])
def test_bend_radius_lies_below_the_smallest_radius_by_the_bound_at_most(
    smoothing_length: float,
) -> None:
    # Eq. (6) of Wrenn: 0 <= r_min - result <= l ln K, with K = N for a centre line and
    # 4 N for a winding pack. The radii of the corner curves come from differences that
    # are accurate to 1e-6, which is allowed for.
    point_count = 24
    for curve, rotation in zip(THREE_COILS, THREE_ROTATIONS, strict=True):
        smallest = float(1.0 / np.max(curve_curvature(curve, point_count)))
        below = smallest - float(curve_bend_radius(curve, point_count, smoothing_length))
        assert -1.0e-12 <= below <= smoothing_length * math.log(point_count) + 1.0e-12

        corner_radii = corner_radii_by_differences(curve, rotation, 0.1, 2.0 / 3.0, 24, 6144)
        smallest = float(np.min(corner_radii))
        below = smallest - float(
            winding_pack_bend_radius(
                curve, point_count, 0.1, 2.0 / 3.0, rotation(angles(point_count)), smoothing_length
            )
        )
        allowance = 1.0e-6 * smallest
        assert -allowance <= below <= smoothing_length * math.log(4 * point_count) + allowance


def test_small_smoothing_length_gives_the_smallest_radius() -> None:
    point_count = 24
    for curve, rotation in zip(THREE_COILS, THREE_ROTATIONS, strict=True):
        assert_allclose(
            curve_bend_radius(curve, point_count, 1.0e-9),
            1.0 / np.max(curve_curvature(curve, point_count)),
            rtol=1e-7,
        )
        corner_radii = corner_radii_by_differences(curve, rotation, 0.1, 2.0 / 3.0, 24, 6144)
        assert_allclose(
            winding_pack_bend_radius(
                curve, point_count, 0.1, 2.0 / 3.0, rotation(angles(point_count)), 1.0e-9
            ),
            np.min(corner_radii),
            rtol=1e-6,
        )


def test_winding_pack_without_sides_has_the_bend_radius_of_its_centre_line() -> None:
    # With a width of zero the four corners are the centre line, so every radius is
    # counted four times, which lowers the smooth minimum by l ln 4.
    rotation = section_rotation(angles(24))
    assert_allclose(
        winding_pack_bend_radius(GENERAL_CURVE, 24, 0.0, 1.0, rotation, 1.0e-3),
        curve_bend_radius(GENERAL_CURVE, 24, 1.0e-3) - 1.0e-3 * math.log(4.0),
        rtol=1e-12,
    )


# Symmetry.


def both_radii(
    curve_coefficients: FloatArray, rotation: FloatArray, scale: float = 1.0
) -> FloatArray:
    """The two bend radii of a coil, with lengths in units of the scale."""
    radii: FloatArray = np.array(
        [
            curve_bend_radius(curve_coefficients, 16, 1.0e-2 * scale),
            winding_pack_bend_radius(
                curve_coefficients, 16, 0.1 * scale, 2.0 / 3.0, rotation, 1.0e-2 * scale
            ),
        ]
    )
    return radii


def test_radii_do_not_change_when_the_coil_is_turned_and_moved() -> None:
    rotation = section_rotation(angles(16))
    moved = GENERAL_CURVE @ ROTATION.T
    moved[0] += TRANSLATION
    assert_allclose(both_radii(moved, rotation), both_radii(GENERAL_CURVE, rotation), rtol=1e-11)


@pytest.mark.parametrize("scale", [3.0, 1.0e-30, 1.0e30])
def test_radii_follow_the_size_of_the_coil(scale: float) -> None:
    # Also at the two ends of the range in which CLAUDE.md asks that no intermediate
    # value overflows or underflows.
    rotation = section_rotation(angles(16))
    assert_allclose(
        both_radii(scale * GENERAL_CURVE, rotation, scale=scale),
        scale * both_radii(GENERAL_CURVE, rotation),
        rtol=1e-11,
    )


def test_radii_of_a_mirrored_coil_are_those_of_the_opposite_rotation() -> None:
    rotation = section_rotation(angles(16))
    mirrored = GENERAL_CURVE * np.array([1.0, 1.0, -1.0])
    assert_allclose(
        both_radii(mirrored, -rotation), both_radii(GENERAL_CURVE, rotation), rtol=1e-12
    )


def test_radii_of_a_reversed_coil_are_those_of_the_opposite_rotation() -> None:
    # Reversing the direction of the curve changes the sign of its sine coefficients and
    # the order of its points, so the rotation at point j of the reversed coil is that
    # at point N - j of the coil, with the opposite sign.
    rotation = section_rotation(angles(16))
    reversed_curve = GENERAL_CURVE.copy()
    reversed_curve[1::2] *= -1.0
    reversed_rotation = -np.roll(rotation[::-1], 1)
    assert_allclose(
        both_radii(reversed_curve, reversed_rotation),
        both_radii(GENERAL_CURVE, rotation),
        rtol=1e-11,
    )


# Derivatives.


def summed_radii(curve_coefficients: jax.Array, rotation: jax.Array) -> jax.Array:
    """Sum of the two bend radii of a coil with a twisting winding pack."""
    return curve_bend_radius(curve_coefficients, 16, 1.0e-2) + winding_pack_bend_radius(
        curve_coefficients, 16, 0.1, 2.0 / 3.0, rotation, 1.0e-2
    )


def test_gradient_matches_a_finite_difference() -> None:
    coefficients = jnp.asarray(GENERAL_CURVE)
    rotation = jnp.asarray(section_rotation(angles(16)))
    coefficient_gradient, rotation_gradient = jax.grad(summed_radii, argnums=(0, 1))(
        coefficients, rotation
    )
    step = 1e-6
    for row, column in [(0, 1), (1, 1), (2, 0), (3, 2), (4, 2)]:
        offset = jnp.zeros_like(coefficients).at[row, column].set(step)
        finite_difference = (
            summed_radii(coefficients + offset, rotation)
            - summed_radii(coefficients - offset, rotation)
        ) / (2.0 * step)
        assert_allclose(
            coefficient_gradient[row, column],
            finite_difference,
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(coefficient_gradient))),
        )
    for point in (0, 5, 11):
        offset = jnp.zeros_like(rotation).at[point].set(step)
        finite_difference = (
            summed_radii(coefficients, rotation + offset)
            - summed_radii(coefficients, rotation - offset)
        ) / (2.0 * step)
        assert_allclose(
            rotation_gradient[point],
            finite_difference,
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(rotation_gradient))),
        )


def test_bend_radius_of_a_circle_grows_with_its_radius_and_falls_with_the_winding_pack() -> None:
    # The closed forms R - l ln N and R - a / 2 - l ln(2 N) have the derivatives one
    # with respect to R and minus a half with respect to a.
    unit_circle = jnp.asarray(CIRCLE) / 2.0
    assert_allclose(
        jax.grad(lambda coil_radius: curve_bend_radius(coil_radius * unit_circle, 16, 1.0e-3))(2.0),
        1.0,
        rtol=1e-12,
    )
    assert_allclose(
        jax.grad(lambda width: winding_pack_bend_radius(CIRCLE, 16, width, 0.5, 0.0, 1.0e-3))(0.3),
        -0.5,
        rtol=1e-9,
    )


# Inputs without a result, and wrong shapes.


def test_straight_point_has_no_weight_and_a_finite_gradient() -> None:
    # The curve (cos(phi), sin(phi) + sin(3 phi) / 9, 0) has r'' = 0 at phi = pi / 2,
    # which is point 2 of a grid of 8: its radius of curvature there is infinite. The
    # result is Eq. (3) of Wrenn over the radii of the other seven points.
    curvature = np.delete(np.asarray(curve_curvature(STRAIGHT_POINT_CURVE, 8)), 2)
    expected = -1.0e-2 * math.log(float(np.sum(np.exp(-1.0 / curvature / 1.0e-2))))
    assert_allclose(curve_bend_radius(STRAIGHT_POINT_CURVE, 8, 1.0e-2), expected, rtol=1e-12)
    gradient = jax.grad(lambda coefficients: curve_bend_radius(coefficients, 8, 1.0e-2))(
        jnp.asarray(STRAIGHT_POINT_CURVE)
    )
    assert np.all(np.isfinite(gradient))
    pack_gradient = jax.grad(
        lambda coefficients: winding_pack_bend_radius(coefficients, 8, 0.1, 1.0, 0.3, 1.0e-2)
    )(jnp.asarray(STRAIGHT_POINT_CURVE))
    assert np.all(np.isfinite(pack_gradient))


def test_point_that_is_straight_without_rounding_has_no_weight() -> None:
    # The figure of eight (cos(phi), sin(2 phi), 0) has r'' = 0 at its crossing, phi = pi / 2
    # and 3 pi / 2, in floating point too. The curve of the test above keeps a curvature of
    # 6e-17 1/m from rounding. The radius of curvature is (sin(phi)^2 + 4 cos(2 phi)^2)^(3/2) over
    # |4 sin(phi) sin(2 phi) + 2 cos(phi) cos(2 phi)|. Of a grid of 64 it is smallest at
    # phi = pi / 4 and its three images, where it is 0.5^(3/2) / (4 sqrt(0.5)) = 1/8 m, and
    # the next points have 0.148 m, 230 smoothing lengths more. Four equal values carry the
    # sum.
    figure_of_eight = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]]
    radius = curve_bend_radius(figure_of_eight, 64, SMOOTHING_LENGTH)
    assert_allclose(radius, 0.125 - SMOOTHING_LENGTH * math.log(4.0), rtol=1e-12)


def test_curve_that_is_a_single_point_gives_nan() -> None:
    assert np.isnan(curve_bend_radius(np.zeros((3, 3)), 4, 1.0e-3))
    assert np.isnan(winding_pack_bend_radius(np.zeros((3, 3)), 4, 0.1, 1.0, 0.0, 1.0e-3))


def test_winding_pack_that_reaches_the_centre_of_curvature_gives_nan() -> None:
    # A side of 4 m along the normal of a circle of radius 2 m puts two corners on the
    # axis, where the corner curve is a single point.
    assert np.isnan(winding_pack_bend_radius(CIRCLE, 8, 4.0, 1.0, 0.0, 1.0e-3))


def test_winding_pack_on_a_coil_through_its_centroid_gives_nan() -> None:
    # The figure of eight (cos(phi), sin(2 phi), 0) passes through its centroid at point
    # 1 of a grid of 4, where the winding pack has no frame. Its centre line has a bend
    # radius all the same.
    figure_of_eight = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]]
    assert np.isfinite(curve_bend_radius(figure_of_eight, 4, 1.0e-3))
    assert np.isnan(winding_pack_bend_radius(figure_of_eight, 4, 0.1, 1.0, 0.0, 1.0e-3))


@pytest.mark.parametrize("point_count", [0, -2])
def test_no_points_give_infinity(point_count: int) -> None:
    assert curve_bend_radius(GENERAL_CURVE, point_count, 1.0e-3) == jnp.inf
    assert winding_pack_bend_radius(GENERAL_CURVE, point_count, 0.1, 1.0, 0.3, 1.0e-3) == jnp.inf
    assert (
        winding_pack_bend_radius(GENERAL_CURVE, point_count, 0.1, 1.0, np.zeros(0), 1.0e-3)
        == jnp.inf
    )


def test_zero_smoothing_length_gives_nan() -> None:
    assert np.isnan(curve_bend_radius(GENERAL_CURVE, 8, 0.0))
    assert np.isnan(winding_pack_bend_radius(GENERAL_CURVE, 8, 0.1, 1.0, 0.3, 0.0))


def test_wrong_shapes_raise() -> None:
    for wrong_shape in [(3,), (4, 2), (2, 3, 3)]:
        with pytest.raises(ValueError, match="curve_coefficients must have shape"):
            curve_bend_radius(np.ones(wrong_shape), 8, 1.0e-3)
        with pytest.raises(ValueError, match="curve_coefficients must have shape"):
            winding_pack_bend_radius(np.ones(wrong_shape), 8, 0.1, 1.0, 0.0, 1.0e-3)
    # A rotation is one angle, or one for each point.
    for wrong_rotation in [np.zeros(5), np.zeros(1), np.zeros((8, 1))]:
        with pytest.raises(ValueError, match="winding_pack_rotation must have shape"):
            winding_pack_bend_radius(GENERAL_CURVE, 8, 0.1, 1.0, wrong_rotation, 1.0e-3)


def test_functions_compile_and_map_over_the_smoothing_length() -> None:
    rotation = section_rotation(angles(12))
    lengths = jnp.asarray([1.0e-2, 1.0e-3])

    def radii(coefficients: jax.Array, smoothing_length: jax.Array) -> jax.Array:
        return jnp.stack(
            [
                curve_bend_radius(coefficients, 12, smoothing_length),
                winding_pack_bend_radius(coefficients, 12, 0.1, 0.5, rotation, smoothing_length),
            ]
        )

    coefficients = jnp.asarray(GENERAL_CURVE)
    reference = np.asarray(radii(coefficients, lengths[0]))
    assert_allclose(jax.jit(radii)(coefficients, lengths[0]), reference, rtol=1e-12)
    mapped = jax.vmap(lambda length: radii(coefficients, length))(lengths)
    assert mapped.shape == (2, 2)
    assert_allclose(mapped[0], reference, rtol=1e-12)


def test_results_are_float64_scalars() -> None:
    integer_circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    for result in (
        curve_bend_radius(integer_circle, 4, 1),
        winding_pack_bend_radius(integer_circle, 4, 1, 1, 0, 1),
        winding_pack_bend_radius(integer_circle, 4, 1, 1, [0, 1, 0, 1], 1),
    ):
        assert result.shape == ()
        assert result.dtype == jnp.float64
