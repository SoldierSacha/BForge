"""Tests of the strain of a tape wound along a coil.

The strains are those of C. Paz-Soldan, J. Plasma Phys. 86, 815860501 (2020),
arXiv:2003.02154, Eqs. (1) to (3), at the edge of the tape. The expected values come from
sources that are independent of the code under test and are stated beside each test: the
closed forms of a circle and of an ellipse, the lengths of the fibres of a twisted strip,
the Frenet-Serret formulas with the curvature and the torsion of ``bforge.curve``, and
SIMSOPT 1.11.1, whose values were computed at tolerances fixed in advance: section 8.1 of
``docs/validation.md``.

Of the invariants CLAUDE.md lists, symmetry applies and is tested: rotation,
translation, reflection, scaling and reversal of the direction of the curve. Zero
divergence, linearity in ``coil_current`` and the far-field limit do not apply, because a
strain is a property of the shape of the coil and no field.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad

from bforge import (
    curve_curvature,
    curve_torsion,
    tape_bending_strain,
    tape_strain,
    tape_torsional_strain,
)

FloatArray = NDArray[np.float64]
StrainFunction = Callable[[ArrayLike, int, ArrayLike, ArrayLike], jax.Array]

STRAIN_FUNCTIONS: list[StrainFunction] = [tape_bending_strain, tape_torsional_strain, tape_strain]

# A proper rotation: 0.7 rad about z, then 1.1 rad about x.
ROTATION: FloatArray = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
TRANSLATION: FloatArray = np.array([0.4, -1.3, 2.2])

# The non-planar curve of tests/test_winding_pack.py: order 2, no symmetry, about 1.6 m
# by 1 m. Its centroid frame twists about the tangent.
GENERAL_CURVE: FloatArray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.6, 0.0, 0.0],
        [0.1, 0.0, 0.25],
        [0.0, 0.05, 0.3],
    ]
)
# The ellipse (0.3 + 1.6 cos(phi), -0.2 + sin(phi), 0.1), in a plane and off the origin.
ELLIPSE: FloatArray = np.array([[0.3, -0.2, 0.1], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0]])
# The curve (cos(phi), sin(phi), 0.2 cos(2 phi)), whose curvature is nowhere zero.
SADDLE: FloatArray = np.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.2]]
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

TAPE_WIDTH = 0.004


def angles(point_count: int) -> FloatArray:
    """Curve parameter of each point of the uniform grid."""
    grid: FloatArray = 2.0 * np.pi * np.arange(point_count) / point_count
    return grid


def circle_coefficients(coil_radius: float) -> FloatArray:
    """Coefficients of a circle about the z axis, counter-clockwise seen from +z."""
    return np.array([[0.0, 0.0, 0.0], [0.0, coil_radius, 0.0], [coil_radius, 0.0, 0.0]])


def varying_rotation(point_count: int) -> FloatArray:
    """The rotation 0.6 + 0.3 sin(phi) + 0.2 cos(2 phi) on the uniform grid, in rad."""
    grid = angles(point_count)
    rotation: FloatArray = 0.6 + 0.3 * np.sin(grid) + 0.2 * np.cos(2.0 * grid)
    return rotation


def curve_derivative_on_grid(
    curve_coefficients: FloatArray, point_count: int, derivative_order: int
) -> FloatArray:
    """Differentiate the Fourier series of a curve on the uniform grid of its parameter."""
    row = np.arange(curve_coefficients.shape[0])
    harmonic = (row + 1) // 2
    # A cosine is a sine a quarter turn ahead, and so is each derivative.
    phase = harmonic[None, :] * angles(point_count)[:, None] + 0.5 * np.pi * (
        derivative_order + (row + 1) % 2
    )
    derivative: FloatArray = (harmonic**derivative_order * np.sin(phase)) @ curve_coefficients
    return derivative


def outward_frenet_rotation(curve_coefficients: FloatArray, point_count: int) -> FloatArray:
    """Rotation that puts the normal of the winding pack opposite to the Frenet normal.

    With t the tangent, n and b = t x n the normal and the binormal of the centroid
    frame, and N the Frenet normal, the winding pack normal cos(alpha) n - sin(alpha) b
    is -N where cos(alpha) = -N . n and sin(alpha) = N . b.
    """
    velocity = curve_derivative_on_grid(curve_coefficients, point_count, 1)
    acceleration = curve_derivative_on_grid(curve_coefficients, point_count, 2)
    tangent = velocity / np.linalg.norm(velocity, axis=-1, keepdims=True)
    from_centroid = (
        curve_derivative_on_grid(curve_coefficients, point_count, 0) - curve_coefficients[0]
    )
    across = from_centroid - np.sum(from_centroid * tangent, axis=-1, keepdims=True) * tangent
    centroid_normal = across / np.linalg.norm(across, axis=-1, keepdims=True)
    centroid_binormal = np.cross(tangent, centroid_normal)
    towards_centre = acceleration - np.sum(acceleration * tangent, axis=-1, keepdims=True) * tangent
    frenet_normal = towards_centre / np.linalg.norm(towards_centre, axis=-1, keepdims=True)
    rotation: FloatArray = np.arctan2(
        np.sum(frenet_normal * centroid_binormal, axis=-1),
        -np.sum(frenet_normal * centroid_normal, axis=-1),
    )
    return rotation


def test_bending_strain_of_a_circular_coil() -> None:
    # On a circle of radius R the curvature vector is -n / R, with n the normal of the
    # centroid frame, which points away from the axis. The tape lies across the binormal
    # of the winding pack, q = sin(alpha) n + cos(alpha) b, so the curvature in its
    # plane is -sin(alpha) / R and the strain at its edge, half a width w from its
    # centre line, is w |sin(alpha)| / (2 R) (Paz-Soldan, Eq. (1) at x = w / 2).
    point_count = 12
    circle = circle_coefficients(0.5)
    circle[0] = [0.3, -0.2, 0.1]
    # Wound as a pancake, face against the bobbin: the tape bends only out of its plane.
    assert_allclose(tape_bending_strain(circle, point_count, 0.0, TAPE_WIDTH), 0.0, atol=1e-17)
    # On its side, a tape of 4 mm on a radius of 0.5 m is at 0.4%, the limit that
    # Paz-Soldan takes. A missing half would give 0.8%.
    assert_allclose(
        tape_bending_strain(circle, point_count, 0.5 * np.pi, TAPE_WIDTH), 0.004, rtol=1e-13
    )
    for rotation in (0.3, -0.3):
        assert_allclose(
            tape_bending_strain(circle, point_count, rotation, TAPE_WIDTH),
            TAPE_WIDTH * np.sin(0.3) / (2.0 * 0.5),
            rtol=1e-13,
        )


def test_tape_that_keeps_its_angle_on_a_circular_coil_is_not_twisted() -> None:
    # The centroid frame of a circle turns about the axis of the circle and not about
    # the tangent, so a winding pack at a constant angle to it does not twist.
    circle = circle_coefficients(0.5)
    for rotation in (0.0, 0.3, 0.5 * np.pi):
        assert_allclose(tape_torsional_strain(circle, 12, rotation, TAPE_WIDTH), 0.0, atol=1e-17)


@pytest.mark.parametrize("point_count", [15, 16])
def test_strain_of_a_tape_that_turns_along_a_circular_coil(point_count: int) -> None:
    # On a circle of radius R = 2 m the arc length is R phi, and the winding pack turned
    # by alpha(phi) = 0.4 sin(phi) + 0.2 cos(2 phi) twists at the rate
    # -alpha'(phi) / R about the tangent, with alpha' = 0.4 cos(phi) - 0.4 sin(2 phi).
    # The strain at the edge of the tape is the squared rate times w^2 / 12
    # (Paz-Soldan, Eq. (2) at x = w / 2): half the squared rate times
    # (w^2 / 4 - w^2 / 12). A factor of 1 / 24, or the rate per angle, would fail.
    coil_radius = 2.0
    circle = circle_coefficients(coil_radius)
    grid = angles(point_count)
    rotation = 0.4 * np.sin(grid) + 0.2 * np.cos(2.0 * grid)
    twist_rate = (0.4 * np.cos(grid) - 0.4 * np.sin(2.0 * grid)) / coil_radius
    torsional = twist_rate**2 * TAPE_WIDTH**2 / 12.0
    bending = TAPE_WIDTH * np.abs(np.sin(rotation)) / (2.0 * coil_radius)
    assert_allclose(
        tape_torsional_strain(circle, point_count, rotation, TAPE_WIDTH),
        torsional,
        rtol=1e-12,
        atol=1e-12 * np.max(torsional),
    )
    assert_allclose(
        tape_bending_strain(circle, point_count, rotation, TAPE_WIDTH), bending, rtol=1e-12
    )
    # Paz-Soldan, Eq. (3): the largest strain is at one edge, where the two add.
    assert_allclose(
        tape_strain(circle, point_count, rotation, TAPE_WIDTH), bending + torsional, rtol=1e-12
    )


def test_highest_harmonic_of_an_odd_number_of_points_twists_the_tape() -> None:
    # Fifteen points hold the harmonics up to the seventh, and the trigonometric polynomial
    # through samples of 0.1 sin(7 phi) + 0.05 cos(7 phi) is that function. On the circle of
    # the test above the twist rate is its derivative over the radius.
    coil_radius = 2.0
    grid = angles(15)
    rotation = 0.1 * np.sin(7.0 * grid) + 0.05 * np.cos(7.0 * grid)
    twist_rate = (0.7 * np.cos(7.0 * grid) - 0.35 * np.sin(7.0 * grid)) / coil_radius
    torsional = twist_rate**2 * TAPE_WIDTH**2 / 12.0
    assert_allclose(
        tape_torsional_strain(circle_coefficients(coil_radius), 15, rotation, TAPE_WIDTH),
        torsional,
        rtol=1e-12,
        atol=1e-12 * np.max(torsional),
    )


def test_negative_width_reverses_the_bending_strain_and_leaves_the_torsional_one() -> None:
    # Eq. (1) of Paz-Soldan is odd in the place across the tape and Eq. (2) even. On its side
    # on a circle of radius 0.5 m a tape of 4 mm is bent by 0.4%, as above. On a circle of
    # 2 m, turned by sin(phi), it twists by 0.5 rad/m at phi = 0.
    bending = tape_bending_strain(circle_coefficients(0.5), 12, 0.5 * np.pi, -TAPE_WIDTH)
    torsional = tape_torsional_strain(circle_coefficients(2.0), 16, np.sin(angles(16)), -TAPE_WIDTH)
    assert_allclose(bending, -0.004, rtol=1e-13)
    assert_allclose(torsional[0], 0.5**2 * TAPE_WIDTH**2 / 12.0, rtol=1e-12)


def test_torsional_strain_follows_from_the_length_of_the_fibres_of_a_twisted_strip() -> None:
    # A strip of width w twisted at the rate theta per length: the fibre at the distance
    # x from the centre line is a helix, longer than the centre line by the fraction
    # sqrt(1 + theta^2 x^2) - 1. The strip is free to shorten, so the mean strain over
    # its width is zero and the edge is strained by that fraction at x = w / 2 less its
    # mean over the width. For theta w << 1 this is theta^2 w^2 / 12, and it is computed
    # here without that limit. On a circle of radius 2 m turned by alpha = sin(phi), the
    # twist rate at phi = 0 is alpha' / R = 0.5 rad/m.
    twist_rate = 0.5

    def excess_length(distance: float) -> float:
        # sqrt(1 + u^2) - 1 without the loss of digits of the difference.
        squared_slope = (twist_rate * distance) ** 2
        return float(squared_slope / (1.0 + np.sqrt(1.0 + squared_slope)))

    mean_excess = (
        quad(excess_length, -0.5 * TAPE_WIDTH, 0.5 * TAPE_WIDTH, epsabs=0.0, epsrel=1e-12)[0]
        / TAPE_WIDTH
    )
    edge_strain = excess_length(0.5 * TAPE_WIDTH) - mean_excess
    torsional = tape_torsional_strain(circle_coefficients(2.0), 16, np.sin(angles(16)), TAPE_WIDTH)
    # The two differ by terms of the order (theta w)^2 = 4e-6 of the strain.
    assert_allclose(torsional[0], edge_strain, rtol=1e-5)
    assert_allclose(edge_strain, twist_rate**2 * TAPE_WIDTH**2 / 12.0, rtol=1e-5)


def test_rotation_that_alternates_from_point_to_point_gives_no_twist() -> None:
    # Samples (-1)^j on an even number of points are the highest harmonic the grid
    # holds, cos(N phi / 2), whose derivative vanishes at every point of the grid. The
    # derivative of the trigonometric polynomial through the samples is therefore zero
    # (S. G. Johnson, "Notes on FFT-based differentiation", Algorithm 1).
    point_count = 8
    rotation = 0.1 * (-1.0) ** np.arange(point_count)
    torsional = tape_torsional_strain(circle_coefficients(2.0), point_count, rotation, TAPE_WIDTH)
    assert_allclose(torsional, 0.0, atol=1e-17)


def test_planar_coil_wound_as_a_pancake_has_no_strain() -> None:
    # In a planar coil the tangent and the vector from the centroid lie in the plane,
    # so the binormal of the centroid frame is the constant normal of the plane: the
    # curvature has no part along it, and the frame does not turn about the tangent.
    for function in STRAIN_FUNCTIONS:
        assert_allclose(function(ELLIPSE, 32, 0.0, TAPE_WIDTH), 0.0, atol=1e-17)


def test_tape_on_its_side_bends_with_the_curvature_of_an_ellipse() -> None:
    # The ellipse (a cos(phi), b sin(phi)) has the curvature
    # a b / (a^2 sin^2(phi) + b^2 cos^2(phi))^(3/2). A quarter turn puts the whole of it
    # in the plane of the tape, and the frame still does not twist.
    point_count = 32
    grid = angles(point_count)
    curvature = 1.6 * 1.0 / (1.6**2 * np.sin(grid) ** 2 + 1.0**2 * np.cos(grid) ** 2) ** 1.5
    assert_allclose(
        tape_bending_strain(ELLIPSE, point_count, 0.5 * np.pi, TAPE_WIDTH),
        0.5 * TAPE_WIDTH * curvature,
        rtol=1e-12,
    )
    assert_allclose(
        tape_torsional_strain(ELLIPSE, point_count, 0.5 * np.pi, TAPE_WIDTH), 0.0, atol=1e-17
    )


def test_bending_strains_of_two_perpendicular_tapes_give_the_curvature_of_the_curve() -> None:
    # The curvature vector is perpendicular to the tangent, so its parts along the
    # binormals of two winding packs a quarter turn apart are its two components: their
    # squares sum to the squared curvature of `curve_curvature`, whatever the rotation.
    point_count = 40
    rotation = varying_rotation(point_count)
    first = np.asarray(tape_bending_strain(GENERAL_CURVE, point_count, rotation, TAPE_WIDTH))
    second = np.asarray(
        tape_bending_strain(GENERAL_CURVE, point_count, rotation + 0.5 * np.pi, TAPE_WIDTH)
    )
    curvature = np.asarray(curve_curvature(GENERAL_CURVE, point_count))
    assert_allclose(np.hypot(first, second), 0.5 * TAPE_WIDTH * curvature, rtol=1e-12)


def test_tape_along_the_frenet_frame_twists_with_the_torsion_of_the_curve() -> None:
    # With T, N and B the Frenet frame, dN/ds = -kappa T + tau B (Frenet-Serret). A
    # winding pack whose normal is -N has the binormal T x (-N) = -B, so it twists at
    # the rate d(-N)/ds . (-B) = tau, the torsion of `curve_torsion`, and the curvature
    # vector kappa N has no part in the plane of the tape. The rotation that does this
    # is smooth, and 128 samples resolve its derivative.
    point_count = 128
    rotation = outward_frenet_rotation(SADDLE, point_count)
    assert np.max(np.abs(rotation)) < 1.0
    torsion = np.asarray(curve_torsion(SADDLE, point_count))
    curvature = np.asarray(curve_curvature(SADDLE, point_count))
    assert_allclose(
        tape_torsional_strain(SADDLE, point_count, rotation, TAPE_WIDTH),
        torsion**2 * TAPE_WIDTH**2 / 12.0,
        rtol=1e-8,
        atol=1e-8 * np.max(torsion**2) * TAPE_WIDTH**2 / 12.0,
    )
    assert_allclose(
        tape_bending_strain(SADDLE, point_count, rotation, TAPE_WIDTH),
        0.0,
        atol=1e-12 * TAPE_WIDTH * np.max(curvature),
    )


def test_strains_follow_the_tape_width_and_the_size_of_the_coil() -> None:
    # A curvature goes as the inverse of the size of the coil and so does a twist rate.
    # The bending strain is linear in the width and in the curvature, and the torsional
    # strain is quadratic in the width and in the twist rate.
    point_count = 24
    rotation = varying_rotation(point_count)
    bending = np.asarray(tape_bending_strain(GENERAL_CURVE, point_count, rotation, TAPE_WIDTH))
    torsional = np.asarray(tape_torsional_strain(GENERAL_CURVE, point_count, rotation, TAPE_WIDTH))
    assert_allclose(
        tape_bending_strain(GENERAL_CURVE, point_count, rotation, 3.0 * TAPE_WIDTH),
        3.0 * bending,
        rtol=1e-13,
    )
    assert_allclose(
        tape_torsional_strain(GENERAL_CURVE, point_count, rotation, 3.0 * TAPE_WIDTH),
        9.0 * torsional,
        rtol=1e-13,
    )
    enlarged = 2.5 * GENERAL_CURVE
    assert_allclose(
        tape_bending_strain(enlarged, point_count, rotation, TAPE_WIDTH), bending / 2.5, rtol=1e-12
    )
    assert_allclose(
        tape_torsional_strain(enlarged, point_count, rotation, TAPE_WIDTH),
        torsional / 2.5**2,
        rtol=1e-12,
        atol=1e-12 * np.max(torsional),
    )


@pytest.mark.parametrize("function", STRAIN_FUNCTIONS)
def test_strains_do_not_change_when_the_coil_is_turned_and_moved(
    function: StrainFunction,
) -> None:
    point_count = 24
    rotation = varying_rotation(point_count)
    moved_curve = GENERAL_CURVE @ ROTATION.T
    moved_curve[0] += TRANSLATION
    reference = np.asarray(function(GENERAL_CURVE, point_count, rotation, TAPE_WIDTH))
    assert_allclose(
        function(moved_curve, point_count, rotation, TAPE_WIDTH),
        reference,
        rtol=1e-11,
        atol=1e-11 * np.max(reference),
    )


@pytest.mark.parametrize("function", STRAIN_FUNCTIONS)
def test_strains_of_a_mirrored_coil_are_those_of_the_opposite_rotation(
    function: StrainFunction,
) -> None:
    # A reflection keeps the tangent and the normal of the centroid frame with the coil
    # and reverses the binormal, tangent x normal. The winding pack of the mirrored coil
    # that is the mirror image of the first is therefore turned by the opposite angle.
    point_count = 24
    rotation = varying_rotation(point_count)
    mirrored_curve = GENERAL_CURVE * np.array([1.0, 1.0, -1.0])
    reference = np.asarray(function(GENERAL_CURVE, point_count, rotation, TAPE_WIDTH))
    assert_allclose(
        function(mirrored_curve, point_count, -rotation, TAPE_WIDTH),
        reference,
        rtol=1e-12,
        atol=1e-12 * np.max(reference),
    )


@pytest.mark.parametrize("function", STRAIN_FUNCTIONS)
def test_strains_of_a_reversed_coil_are_those_of_the_opposite_rotation(
    function: StrainFunction,
) -> None:
    # Traced the other way, r(-phi), the curve has its sine rows reversed and point j
    # where point N - j was. The tangent and the binormal are reversed and the normal is
    # kept, so the same winding pack is turned by the opposite angle.
    point_count = 24
    rotation = varying_rotation(point_count)
    reversed_curve = GENERAL_CURVE.copy()
    reversed_curve[1::2] *= -1.0
    same_place = (-np.arange(point_count)) % point_count
    reference = np.asarray(function(GENERAL_CURVE, point_count, rotation, TAPE_WIDTH))
    assert_allclose(
        function(reversed_curve, point_count, -rotation[same_place], TAPE_WIDTH),
        reference[same_place],
        rtol=1e-12,
        atol=1e-12 * np.max(reference),
    )


def test_strains_are_finite_where_the_curve_is_straight() -> None:
    # The curve (cos(phi), sin(phi) + sin(3 phi) / 9, 0) has r'' = 0 at phi = pi / 2,
    # which is point 2 of a grid of 8. With no curvature there the tape does not bend,
    # whatever its angle, and the centroid frame is defined, unlike the Frenet frame.
    rotation = varying_rotation(8)
    assert_allclose(
        tape_bending_strain(STRAIGHT_POINT_CURVE, 8, rotation, TAPE_WIDTH)[2], 0.0, atol=1e-17
    )

    def strain_at_the_straight_point(curve_coefficients: jax.Array) -> jax.Array:
        return tape_strain(curve_coefficients, 8, rotation, TAPE_WIDTH)[2]

    coefficients = jnp.asarray(STRAIGHT_POINT_CURVE)
    assert np.isfinite(strain_at_the_straight_point(coefficients))
    assert np.all(np.isfinite(jax.grad(strain_at_the_straight_point)(coefficients)))


@pytest.mark.parametrize("function", [tape_bending_strain, tape_strain])
@pytest.mark.parametrize("mode", [jax.jacfwd, jax.jacrev], ids=["forward", "reverse"])
def test_derivative_of_a_bending_strain_of_zero_is_zero(
    function: StrainFunction, mode: Callable[..., Callable[..., jax.Array]]
) -> None:
    # On a circle of radius R in a plane, the curvature has the part sin(rotation) / R in
    # the plane of a tape turned by the rotation, so that the bending strain is
    # w |sin(rotation)| / (2 R) for a tape of the width w: 0.002 |sin(rotation)| for 4 mm
    # on 1 m. At a rotation of zero it is zero, with slopes of -0.002 and 0.002 per rad
    # to the two sides and no derivative, for which zero is returned. The winding pack
    # does not twist, so the whole strain is the bending strain.
    circle = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]

    def strain(winding_pack_rotation: jax.Array) -> jax.Array:
        return function(circle, 4, winding_pack_rotation, 0.004)[0]

    assert_allclose(strain(jnp.asarray(0.0)), 0.0, atol=1e-18)
    assert_allclose(mode(strain)(jnp.asarray(0.0)), 0.0, atol=0.0)
    assert_allclose(mode(strain)(jnp.asarray(1.0e-3)), 0.002 * np.cos(1.0e-3), rtol=1e-12)
    assert_allclose(mode(strain)(jnp.asarray(-1.0e-3)), -0.002 * np.cos(1.0e-3), rtol=1e-12)


@pytest.mark.parametrize("function", STRAIN_FUNCTIONS)
def test_strains_are_nan_where_the_curve_passes_through_its_centroid(
    function: StrainFunction,
) -> None:
    # The figure of eight (cos(phi), sin(2 phi), 0) passes through its centroid, the
    # origin, at phi = pi / 2, which is point 1 of a grid of 4. The winding pack has no
    # frame there.
    figure_of_eight = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]]
    strain = np.asarray(function(figure_of_eight, 4, 0.3, TAPE_WIDTH))
    assert np.isnan(strain[1])
    assert np.all(np.isfinite(strain[[0, 2]]))


@pytest.mark.parametrize("function", STRAIN_FUNCTIONS)
def test_curve_that_is_a_single_point_gives_nan(function: StrainFunction) -> None:
    assert np.all(np.isnan(function(np.zeros((3, 3)), 4, 0.0, TAPE_WIDTH)))


@pytest.mark.parametrize("function", STRAIN_FUNCTIONS)
@pytest.mark.parametrize("point_count", [0, -2])
def test_no_points_give_empty_results(function: StrainFunction, point_count: int) -> None:
    assert function(GENERAL_CURVE, point_count, 0.3, TAPE_WIDTH).shape == (0,)
    assert function(GENERAL_CURVE, point_count, np.zeros(0), TAPE_WIDTH).shape == (0,)


@pytest.mark.parametrize("function", STRAIN_FUNCTIONS)
def test_wrong_shapes_raise(function: StrainFunction) -> None:
    for wrong_shape in [(3,), (4, 2), (2, 3, 3)]:
        with pytest.raises(ValueError, match="curve_coefficients must have shape"):
            function(np.ones(wrong_shape), 8, 0.0, TAPE_WIDTH)
    # A rotation is one angle, or one for each point.
    for wrong_rotation in [np.zeros(5), np.zeros(1), np.zeros((8, 1))]:
        with pytest.raises(ValueError, match="winding_pack_rotation must have shape"):
            function(GENERAL_CURVE, 8, wrong_rotation, TAPE_WIDTH)


def summed_strain(curve_coefficients: jax.Array, rotation: jax.Array) -> jax.Array:
    """Sum over the points of a curve of the strain at the edge of the tape."""
    return jnp.sum(tape_strain(curve_coefficients, 16, rotation, TAPE_WIDTH))


def test_gradient_matches_a_finite_difference() -> None:
    coefficients = jnp.asarray(GENERAL_CURVE)
    rotation = jnp.asarray(varying_rotation(16))
    coefficient_gradient, rotation_gradient = jax.grad(summed_strain, argnums=(0, 1))(
        coefficients, rotation
    )
    step = 1e-6
    for row, column in [(0, 1), (1, 1), (2, 0), (4, 2)]:
        offset = jnp.zeros_like(coefficients).at[row, column].set(step)
        finite_difference = (
            summed_strain(coefficients + offset, rotation)
            - summed_strain(coefficients - offset, rotation)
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
            summed_strain(coefficients, rotation + offset)
            - summed_strain(coefficients, rotation - offset)
        ) / (2.0 * step)
        assert_allclose(
            rotation_gradient[point],
            finite_difference,
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(rotation_gradient))),
        )


@pytest.mark.parametrize("function", STRAIN_FUNCTIONS)
def test_functions_compile_and_map_over_the_tape_width(function: StrainFunction) -> None:
    point_count = 12
    rotation = varying_rotation(point_count)
    reference = np.asarray(function(GENERAL_CURVE, point_count, rotation, TAPE_WIDTH))
    compiled = jax.jit(
        lambda coefficients, angle, width: function(coefficients, point_count, angle, width)
    )
    assert_allclose(compiled(GENERAL_CURVE, rotation, TAPE_WIDTH), reference, rtol=1e-12)
    widths = jnp.asarray([TAPE_WIDTH, 0.012])
    mapped = jax.vmap(lambda width: function(GENERAL_CURVE, point_count, rotation, width))(widths)
    assert mapped.shape == (2, point_count)
    assert_allclose(mapped[0], reference, rtol=1e-12)


@pytest.mark.parametrize("function", STRAIN_FUNCTIONS)
def test_results_are_float64(function: StrainFunction) -> None:
    integer_circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    assert function(integer_circle, 4, 1, 1).dtype == jnp.float64
    assert function(integer_circle, 4, [0, 1, 0, 1], 1).dtype == jnp.float64


# Comparison with SIMSOPT 1.11.1. The expected values are copied from the output of
# validation/simsopt_tape_strain.py, the script of section 8.1 of docs/validation.md,
# where the tolerances were fixed before the script was run. They are at points 0, 8,
# ..., 56 of 64, for a tape of 4 mm in a winding pack turned by 0.6 + 0.3 sin(phi) + 0.2
# cos(2 phi) rad.

SIMSOPT_POINT_COUNT = 64
SIMSOPT_STRAINS: dict[str, tuple[FloatArray, FloatArray, FloatArray]] = {
    "general curve": (
        GENERAL_CURVE,
        np.array(
            [
                0.00096047997157975,
                0.00054973163487281,
                0.00078956892868839,
                0.00173858958726491,
                0.00110708134836654,
                0.00029694894961608,
                0.00083311234026274,
                0.00091603512977278,
            ]
        ),
        np.array(
            [
                2.4996532205280084e-07,
                1.3587378372085481e-07,
                5.4581950458975817e-10,
                1.5380085732350403e-10,
                1.5686808621928261e-07,
                4.0253710103294495e-07,
                1.4283147110963600e-09,
                1.5457382817492554e-07,
            ]
        ),
    ),
    "ellipse": (
        ELLIPSE,
        np.array(
            [
                2.2955394908784734e-03,
                9.7793580543952593e-04,
                5.0329506815444613e-04,
                9.7793580543952571e-04,
                2.2955394908784734e-03,
                5.0963521518203531e-04,
                7.7994856755334455e-05,
                5.0963521518203466e-04,
            ]
        ),
        np.array(
            [
                1.1999999999999999e-07,
                2.6437732221144999e-08,
                4.8820305425190694e-40,
                2.6437732221144989e-08,
                1.1999999999999991e-07,
                2.8067837264776921e-07,
                2.1266125043213058e-38,
                2.8067837264776894e-07,
            ]
        ),
    ),
}


def largest_relative_difference(computed: jax.Array, reference: FloatArray) -> float:
    """Largest difference at a compared point over the largest reference value."""
    difference = np.abs(np.asarray(computed)[::8] - reference)
    return float(np.max(difference) / np.max(reference))


@pytest.mark.parametrize("case", ["general curve", "ellipse"])
def test_strains_match_simsopt(case: str) -> None:
    curve_coefficients, simsopt_bending, simsopt_torsional = SIMSOPT_STRAINS[case]
    arguments = (
        curve_coefficients,
        SIMSOPT_POINT_COUNT,
        varying_rotation(SIMSOPT_POINT_COUNT),
        TAPE_WIDTH,
    )
    assert largest_relative_difference(tape_bending_strain(*arguments), simsopt_bending) < 1e-9
    assert largest_relative_difference(tape_torsional_strain(*arguments), simsopt_torsional) < 1e-9
