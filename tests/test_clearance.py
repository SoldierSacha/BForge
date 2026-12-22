"""Tests of the clearances between the coils of a set and from the coils to the plasma.

Each result is the smooth minimum of G. A. Wrenn, NASA Contractor Report 4220 (1989),
Eqs. (3), (4) and (6), over the gaps from sampled points to straight boxes, one for each
cross-section of a coil. Section 12 of ``docs/validation.md`` defines the gap. Its
sections 12.2 to 12.4 fix the cases and the tolerances of the tests that cite them, and
were committed before this file and the functions existed. The tests that its sections
12.5, 12.6 and 12.7 name have values and bounds that were written after the functions
existed.

Expected values come from closed forms that are stated beside each test, from a loop of
NumPy over the points and the boxes that is written here from the definitions of that
section, and from dense samplings of the surface of a winding pack built with
``curve_position``, ``winding_pack_normal`` and ``winding_pack_binormal``, which pull
requests 1 and 3 validated. None comes from the code under test.

Of the invariants CLAUDE.md lists, symmetry applies and is tested: rotation, translation,
reflection, scaling, reversal of the direction of a coil and the order of the coils. Zero
divergence, linearity in ``coil_current`` and the far-field limit do not apply, because a
clearance is a property of the shape of the coils and no field.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from bforge import (
    curve_curvature,
    curve_position,
    curve_set_coil_distance,
    curve_set_plasma_distance,
    winding_pack_binormal,
    winding_pack_normal,
    winding_pack_set_coil_clearance,
    winding_pack_set_plasma_clearance,
)

FloatArray = NDArray[np.float64]

# The cases of section 12.2 of docs/validation.md.
POINT_COUNT = 128
SMOOTHING_LENGTH = 1.0e-4
SIDE_POINT_COUNT = 3
HALF_STEP = math.pi / POINT_COUNT
CENTRE_LINE_OFFSET = SMOOTHING_LENGTH * math.log(2 * POINT_COUNT**2)
WINDING_PACK_OFFSET = SMOOTHING_LENGTH * math.log(2 * 4 * SIDE_POINT_COUNT * POINT_COUNT**2)

# A proper rotation: 0.7 rad about z, then 1.1 rad about x.
ROTATION: FloatArray = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
TRANSLATION: FloatArray = np.array([0.4, -1.3, 2.2])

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
# Three coils without symmetry, stacked along z about 1.2 m apart.
THREE_COILS: FloatArray = np.array(
    [
        GENERAL_CURVE,
        [[0.4, 0.3, 1.1], [0.0, 1.0, 0.2], [1.5, 0.0, 0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[-0.3, 0.2, -1.3], [0.1, 0.9, 0.0], [1.4, 0.0, -0.2], [0.0, 0.1, 0.1], [0.05, 0.0, 0.15]],
    ]
)
SMALL_POINT_COUNT = 24
WINDING_PACK_WIDTH = 0.1
WINDING_PACK_RATIO = 2.0 / 3.0


def angles(point_count: int) -> FloatArray:
    """Curve parameter of each point of the uniform grid."""
    grid: FloatArray = 2.0 * np.pi * np.arange(point_count) / point_count
    return grid


def varying_rotation(point_count: int) -> FloatArray:
    """The rotation 0.6 + 0.3 sin(phi) + 0.2 cos(2 phi) on the uniform grid, in rad."""
    grid = angles(point_count)
    rotation: FloatArray = 0.6 + 0.3 * np.sin(grid) + 0.2 * np.cos(2.0 * grid)
    return rotation


def three_rotations(point_count: int) -> FloatArray:
    """A rotation of the winding pack for each of the three coils, of shape (3, N)."""
    grid = angles(point_count)
    rotations: FloatArray = np.stack(
        [varying_rotation(point_count), -0.4 + 0.2 * np.cos(grid), np.full(point_count, 0.1)]
    )
    return rotations


# Sixty points of a plasma that the three coils enclose: an elliptic cylinder along z.
PLASMA_POINTS: FloatArray = np.array(
    [
        [0.05 + 0.5 * np.cos(angle), 0.4 * np.sin(angle), height]
        for height in np.linspace(-1.2, 1.0, 5)
        for angle in angles(12)
    ]
)


def circle(
    coil_radius: float, centre: tuple[float, float, float] = (0.0, 0.0, 0.0), phase: float = 0.0
) -> FloatArray:
    """Coefficients of centre + R (cos(phi + phase), sin(phi + phase), 0)."""
    return np.array(
        [
            centre,
            [-coil_radius * np.sin(phase), coil_radius * np.cos(phase), 0.0],
            [coil_radius * np.cos(phase), coil_radius * np.sin(phase), 0.0],
        ]
    )


def poloidal_circle(major_radius: float, coil_radius: float, toroidal_angle: float) -> FloatArray:
    """Coefficients of a circle about the magnetic axis of a torus about the z axis.

    The circle is R0 e_R + r (cos(phi) e_R + sin(phi) e_z), with e_R the radial unit
    vector of the half-plane at the toroidal angle. The normal of its centroid frame
    points away from the magnetic axis and its binormal along the toroidal direction.
    """
    radial = np.array([np.cos(toroidal_angle), np.sin(toroidal_angle), 0.0])
    return np.array([major_radius * radial, [0.0, 0.0, coil_radius], coil_radius * radial])


def torus_points(
    major_radius: float, minor_radius: float, poloidal_count: int, toroidal_angle: FloatArray
) -> FloatArray:
    """Points of a torus about the z axis, at every poloidal and the given toroidal angles."""
    poloidal, toroidal = np.meshgrid(angles(poloidal_count), toroidal_angle)
    radius = major_radius + minor_radius * np.cos(poloidal)
    points: FloatArray = np.stack(
        [radius * np.cos(toroidal), radius * np.sin(toroidal), minor_radius * np.sin(poloidal)],
        axis=-1,
    ).reshape(-1, 3)
    return points


COAXIAL: FloatArray = np.stack([circle(2.0), circle(2.0, (0.0, 0.0, 0.5), HALF_STEP)])
SIDE_BY_SIDE: FloatArray = np.stack([circle(1.0), circle(1.5, (4.0, 0.0, 0.0), HALF_STEP)])
CONCENTRIC: FloatArray = np.stack([circle(2.0), circle(2.6, phase=HALF_STEP)])
TORUS_MAJOR_RADIUS = 5.0
TORUS_MINOR_RADIUS = 1.0
TORUS_COIL_RADIUS = 1.8
TORUS_TOROIDAL_STEP = 2.0 * math.pi / 512
TORUS_COILS: FloatArray = np.stack(
    [
        poloidal_circle(TORUS_MAJOR_RADIUS, TORUS_COIL_RADIUS, 0.0),
        poloidal_circle(TORUS_MAJOR_RADIUS, TORUS_COIL_RADIUS, 51 * TORUS_TOROIDAL_STEP),
    ]
)
TORUS_TOROIDAL_ANGLES: FloatArray = (np.arange(-17.0, 67.0) + 0.5) * TORUS_TOROIDAL_STEP
TORUS_POINTS: FloatArray = torus_points(
    TORUS_MAJOR_RADIUS, TORUS_MINOR_RADIUS, 128, TORUS_TOROIDAL_ANGLES
)
TORUS_OFFSET = SMOOTHING_LENGTH * math.log(TORUS_POINTS.shape[0] * 2 * POINT_COUNT)


def series(
    curve_coefficients: FloatArray, parameter: FloatArray, derivative_order: int
) -> FloatArray:
    """Fourier series of a curve, differentiated, at the given curve parameters."""
    row = np.arange(curve_coefficients.shape[0])
    harmonic = (row + 1) // 2
    # A cosine is a sine a quarter turn ahead, and so is each derivative.
    phase = harmonic[None, :] * parameter[:, None] + 0.5 * np.pi * (
        derivative_order + (row + 1) % 2
    )
    derivative: FloatArray = (harmonic**derivative_order * np.sin(phase)) @ curve_coefficients
    return derivative


class Boxes(NamedTuple):
    """The straight boxes that stand for a coil, as section 12.1 defines them."""

    centre: FloatArray
    tangent: FloatArray
    normal: FloatArray
    binormal: FloatArray
    half_length: FloatArray


def boxes_of(
    curve_coefficients: FloatArray,
    point_count: int,
    winding_pack_width: float,
    winding_pack_ratio: float,
    winding_pack_rotation: ArrayLike,
) -> Boxes:
    """Boxes of a coil: h = (ds / 2) (1 + (a / 2) |kappa_1| + (b / 2) |kappa_2|)."""
    parameter = angles(point_count)
    velocity = series(curve_coefficients, parameter, 1)
    acceleration = series(curve_coefficients, parameter, 2)
    speed = np.linalg.norm(velocity, axis=-1)
    normal = np.asarray(winding_pack_normal(curve_coefficients, point_count, winding_pack_rotation))
    binormal = np.asarray(
        winding_pack_binormal(curve_coefficients, point_count, winding_pack_rotation)
    )
    curvature_normal = np.sum(acceleration * normal, axis=-1) / speed**2
    curvature_binormal = np.sum(acceleration * binormal, axis=-1) / speed**2
    stretch = (
        1.0
        + 0.5 * winding_pack_width * np.abs(curvature_normal)
        + 0.5 * winding_pack_width / winding_pack_ratio * np.abs(curvature_binormal)
    )
    return Boxes(
        series(curve_coefficients, parameter, 0),
        velocity / speed[:, None],
        normal,
        binormal,
        np.pi * speed / point_count * stretch,
    )


def box_gaps(points: FloatArray, boxes: Boxes, half_width: float, half_height: float) -> FloatArray:
    """Gap from each point to each box, of shape (points, boxes): section 12.1."""
    separation = points[:, None, :] - boxes.centre[None, :, :]
    excess_along = np.maximum(
        np.abs(np.einsum("pbi,bi->pb", separation, boxes.tangent)) - boxes.half_length, 0.0
    )
    excess_normal = np.abs(np.einsum("pbi,bi->pb", separation, boxes.normal)) - half_width
    excess_binormal = np.abs(np.einsum("pbi,bi->pb", separation, boxes.binormal)) - half_height
    outside = np.sqrt(
        np.maximum(excess_normal, 0.0) ** 2
        + np.maximum(excess_binormal, 0.0) ** 2
        + excess_along**2
    )
    depth = np.minimum(np.maximum(excess_normal, excess_binormal), 0.0)
    gaps: FloatArray = outside + depth * np.maximum(1.0 - excess_along / boxes.half_length, 0.0)
    return gaps


def segment_gaps(
    points: FloatArray, curve_coefficients: FloatArray, point_count: int
) -> FloatArray:
    """Distance from each point to each tangent segment of a centre line: section 12.1."""
    parameter = angles(point_count)
    velocity = series(curve_coefficients, parameter, 1)
    speed = np.linalg.norm(velocity, axis=-1)
    tangent = velocity / speed[:, None]
    separation = points[:, None, :] - series(curve_coefficients, parameter, 0)[None, :, :]
    along = np.einsum("pbi,bi->pb", separation, tangent)
    perpendicular = separation - along[:, :, None] * tangent[None, :, :]
    excess_along = np.maximum(np.abs(along) - np.pi * speed / point_count, 0.0)
    gaps: FloatArray = np.sqrt(np.sum(perpendicular**2, axis=-1) + excess_along**2)
    return gaps


def surface_places(
    curve_coefficients: FloatArray,
    point_count: int,
    winding_pack_width: float,
    winding_pack_ratio: float,
    winding_pack_rotation: ArrayLike,
    side_point_count: int,
) -> FloatArray:
    """Places on the four sides of every cross-section of a winding pack, of shape (n, 3)."""
    side = np.linspace(-1.0, 1.0, side_point_count)
    edge = np.ones(side_point_count)
    normal_offset = 0.5 * winding_pack_width * np.concatenate([side, side, edge, -edge])
    binormal_offset = (
        0.5 * winding_pack_width / winding_pack_ratio * np.concatenate([edge, -edge, side, side])
    )
    position = np.asarray(curve_position(curve_coefficients, point_count))
    normal = np.asarray(winding_pack_normal(curve_coefficients, point_count, winding_pack_rotation))
    binormal = np.asarray(
        winding_pack_binormal(curve_coefficients, point_count, winding_pack_rotation)
    )
    places: FloatArray = (
        position[:, None, :]
        + normal_offset[None, :, None] * normal[:, None, :]
        + binormal_offset[None, :, None] * binormal[:, None, :]
    ).reshape(-1, 3)
    return places


# Closed forms: the validation of section 12.2 of docs/validation.md.


def test_distance_of_two_coaxial_circles() -> None:
    # Two circles of radius 2 m about the same axis, 0.5 m apart, are 0.5 m apart
    # everywhere. Tolerance of section 12.2: l ln K = 1.04e-3 m and twice 3.6e-7 m.
    distance = curve_set_coil_distance(COAXIAL, POINT_COUNT, SMOOTHING_LENGTH)
    assert_allclose(distance, 0.5, rtol=2.1e-3)
    assert float(distance) >= 0.5 - CENTRE_LINE_OFFSET


def test_coaxial_distance_is_that_of_the_tangent_segments() -> None:
    # Derived by hand. A point of one circle lies midway between two cross-sections of
    # the other, R sin(pi / N) along either tangent segment, which is within its
    # half-length pi R / N, and R (1 - cos(pi / N)) to its side. Each of the 2 N points
    # is therefore sqrt(z0^2 + R^2 (1 - cos(pi / N))^2) from two segments, the next
    # segments are 9.5e-3 m farther, and the smooth minimum of 4 N equal gaps is the gap
    # less l ln(4 N).
    gap = math.hypot(0.5, 2.0 * (1.0 - math.cos(HALF_STEP)))
    expected = gap - SMOOTHING_LENGTH * math.log(4 * POINT_COUNT)
    distance = curve_set_coil_distance(COAXIAL, POINT_COUNT, SMOOTHING_LENGTH)
    assert_allclose(distance, expected, rtol=1e-10)


def test_distance_of_two_circles_side_by_side() -> None:
    # Circles of radius 1 m and 1.5 m in one plane, with centres 4 m apart, come within
    # 4 - 1 - 1.5 = 1.5 m at one place. Tolerance of section 12.2: l ln K = 1.04e-3 m
    # and twice the 4.5e-4 m by which the tangent segments of the larger lie outside it.
    distance = curve_set_coil_distance(SIDE_BY_SIDE, POINT_COUNT, SMOOTHING_LENGTH)
    assert_allclose(distance, 1.5, rtol=1.3e-3)


def test_distance_from_a_coil_where_its_points_are_farthest_apart() -> None:
    # Derived by hand. The 32 points of the ellipse (2 cos(phi), 0.5 sin(phi)) m are 1.46
    # times as far apart at the end of its short axis as on average. The plasma point stands
    # 0.02 m above the ellipse, midway in the parameter between the point at that end and the
    # next. It is 2 sin(pi / 32) m along the tangent segment of the former, within the
    # half-length 2 pi / 32 m, so its distance is its height above that segment: 0.02 m less
    # the 0.5 (1 - cos(pi / 32)) m by which the ellipse has fallen away. Segments of the mean
    # length would leave a gap there, and the distance would be 0.064 m.
    ellipse = np.array([[[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [2.0, 0.0, 0.0]]])
    half_step = math.pi / 32
    plasma_point = np.array([[2.0 * math.sin(half_step), 0.5 * math.cos(half_step) + 0.02, 0.0]])

    distance = jax.jit(curve_set_plasma_distance, static_argnums=1)(
        ellipse, 32, plasma_point, 1.0e-9
    )

    assert_allclose(distance, 0.02 - 0.5 * (1.0 - math.cos(half_step)), rtol=1e-10)


@pytest.mark.parametrize(
    ("rotation", "tolerance"), [(0.0, 8.5e-3), (0.5 * math.pi, 6.4e-3), (0.3, 9.1e-3)]
)
def test_clearance_of_two_coaxial_winding_packs(rotation: float, tolerance: float) -> None:
    # In a plane through the axis the two winding packs are rectangles of the same
    # orientation, of sides a = 0.1 m and b = 0.2 m, whose centres are z0 = 0.5 m apart
    # along a line at the angle of the rotation to the side b. Along the two sides their
    # gaps are z0 |sin| - a and z0 |cos| - b, and their distance is the hypotenuse of
    # the gaps that are positive: 0.3 m, 0.4 m and, from corner to corner, 0.281746 m.
    width, height, separation = 0.1, 0.2, 0.5
    expected = math.hypot(
        max(separation * abs(math.sin(rotation)) - width, 0.0),
        max(separation * abs(math.cos(rotation)) - height, 0.0),
    )
    clearance = winding_pack_set_coil_clearance(
        COAXIAL, POINT_COUNT, width, width / height, rotation, SIDE_POINT_COUNT, SMOOTHING_LENGTH
    )
    assert_allclose(clearance, expected, rtol=tolerance)


@pytest.mark.parametrize("rotation", [0.3, -0.3])
@pytest.mark.parametrize("side_point_count", [1, 2, 5])
def test_clearance_of_two_winding_packs_side_by_side_is_that_of_their_nearest_corners(
    rotation: float, side_point_count: int
) -> None:
    # Issue 50, section 12.7 of docs/validation.md. Two circles of radius 1 m in one
    # plane, with centres 2.5 m apart, carry winding packs of 0.2 m along the normal by
    # 0.1 m, turned by the rotation. Where the circles are nearest, the normals point at
    # one another and the two cross-sections are mirror images, so the packs are nearest
    # at one corner of each, and a corner reaches a cos + b sin beyond its centre line,
    # with a and b the half sides: the gap is 0.5 - 2 (0.1 cos 0.3 + 0.05 sin 0.3) =
    # 0.279381 m for either sign of the rotation. Both circles have a point where they
    # are nearest, so the corners are sampled places. The smooth minimum is below the gap
    # by l ln K at most, with K the number of gaps: 1.2e-5 m, 4.3e-5 of the gap, for
    # five places a side. With one place a side and 0.3 rad the result was 0.323366 m:
    # the nearest corner of each coil was the one that was left out.
    point_count, smoothing_length = 64, 1.0e-6
    coils = np.stack([circle(1.0), circle(1.0, (2.5, 0.0, 0.0))])
    expected = 0.5 - 2.0 * (0.1 * math.cos(rotation) + 0.05 * abs(math.sin(rotation)))
    clearance = winding_pack_set_coil_clearance(
        coils, point_count, 0.2, 2.0, rotation, side_point_count, smoothing_length
    )
    assert_allclose(clearance, expected, rtol=1e-4)


def test_coaxial_clearances_are_those_of_the_closed_form() -> None:
    # The three expected values of the test above, written out.
    expected = [
        math.hypot(
            max(0.5 * abs(math.sin(rotation)) - 0.1, 0.0),
            max(0.5 * abs(math.cos(rotation)) - 0.2, 0.0),
        )
        for rotation in (0.0, 0.5 * math.pi, 0.3)
    ]
    assert_allclose(expected, [0.3, 0.4, 0.281746], rtol=1e-6)


def test_clearance_of_two_concentric_winding_packs() -> None:
    # Coils of radius 2 m and 2.6 m in one plane, with winding packs 0.1 m wide along
    # the radius, leave 2.6 - 2 - 0.1 = 0.5 m. Tolerance of section 12.2: l ln K =
    # 1.29e-3 m and twice the 6.2e-4 m by which the boxes of the inner coil reach
    # beyond its outer face.
    clearance = winding_pack_set_coil_clearance(
        CONCENTRIC, POINT_COUNT, 0.1, 0.5, 0.0, SIDE_POINT_COUNT, SMOOTHING_LENGTH
    )
    assert_allclose(clearance, 0.5, rtol=5.1e-3)
    assert float(clearance) >= 0.5 - WINDING_PACK_OFFSET - 2.0 * 6.2e-4


def test_distance_of_circular_coils_from_a_torus() -> None:
    # A circle of radius 1.8 m about the magnetic axis of a torus of minor radius 1 m
    # is 0.8 m from it everywhere. Tolerance of section 12.2: l ln K = 1.48e-3 m and
    # twice the 3.0e-4 m by which the nearest points of the plasma, half a toroidal
    # step from the plane of a coil, are farther.
    distance = curve_set_plasma_distance(TORUS_COILS, POINT_COUNT, TORUS_POINTS, SMOOTHING_LENGTH)
    assert TORUS_POINTS.shape == (10752, 3)
    assert_allclose(distance, TORUS_COIL_RADIUS - TORUS_MINOR_RADIUS, rtol=2.6e-3)
    assert float(distance) >= 0.8 - TORUS_OFFSET


def test_clearance_of_winding_packs_from_a_torus() -> None:
    # The winding packs are 0.3 m along the minor radius and 0.6 m along the toroidal
    # direction. A place of the inner face at the height of the axis and y to the side
    # of the plane of the coil is sqrt((R0 - r + a / 2)^2 + y^2) from the z axis on the
    # inboard side, so the two corners, at y = b / 2, are nearest the magnetic axis and
    # R0 - sqrt((R0 - r + a / 2)^2 + b^2 / 4) - a_p = 0.636594 m from the torus. Without
    # the toroidal side it would be 0.65 m. Tolerance of section 12.2.
    width, height = 0.3, 0.6
    expected = (
        TORUS_MAJOR_RADIUS
        - math.hypot(TORUS_MAJOR_RADIUS - TORUS_COIL_RADIUS + 0.5 * width, 0.5 * height)
        - TORUS_MINOR_RADIUS
    )
    assert_allclose(expected, 0.636594, rtol=1e-6)
    clearance = winding_pack_set_plasma_clearance(
        TORUS_COILS, POINT_COUNT, width, width / height, 0.0, TORUS_POINTS, SMOOTHING_LENGTH
    )
    assert_allclose(clearance, expected, rtol=6.2e-3)


# The boxes against the winding pack: section 12.3 of docs/validation.md.

BENT_COIL: FloatArray = circle(2.0)[None, :, :]
BENT_POINT_COUNT = 32
BENT_WIDTH = 0.3
BENT_HEIGHT = 0.2
BENT_GAP = 0.05
BENT_HALF_STEP = math.pi / BENT_POINT_COUNT
BENT_SAGITTA = (2.0 * math.pi * 2.0 / BENT_POINT_COUNT) ** 2 * 0.5 / 8.0


def gap_beside_the_bent_coil(distance_from_axis: float, azimuth: float, height: float) -> float:
    """Gap of one point to the boxes of a circular coil of radius 2 m with 32 points."""
    point = [
        [distance_from_axis * math.cos(azimuth), distance_from_axis * math.sin(azimuth), height]
    ]
    return float(
        winding_pack_set_plasma_clearance(
            BENT_COIL, BENT_POINT_COUNT, BENT_WIDTH, BENT_WIDTH / BENT_HEIGHT, 0.0, point, 1.0e-9
        )
    )


def test_gap_on_the_inside_of_a_bend_is_too_large_by_the_sagitta_at_most() -> None:
    # The point is 0.05 m inside the inner face of the winding pack, at the radius
    # 1.8 m, midway between two cross-sections. Bound of section 12.3:
    # ds^2 kappa / 8 = 9.64e-3 m. The tolerance is half a unit of the last digit that
    # is printed, so that no other figure of three digits passes.
    assert_allclose(BENT_SAGITTA, 9.64e-3, rtol=5e-4)
    gap = gap_beside_the_bent_coil(1.8, BENT_HALF_STEP, 0.0)
    assert 0.0 <= gap - BENT_GAP <= BENT_SAGITTA
    # Derived by hand: the inner faces of the boxes are planes 1.85 m from the axis,
    # which the point sees at the angle pi / 32, and it is equally near two of them.
    expected = 1.85 - 1.8 * math.cos(BENT_HALF_STEP) - 1.0e-9 * math.log(2.0)
    assert_allclose(gap, expected, rtol=1e-9)


def test_gap_on_the_outside_of_a_bend_is_too_small_by_the_sagitta_at_most() -> None:
    # The point is 0.05 m outside the outer face, at the radius 2.2 m, midway between
    # two cross-sections. Bound of section 12.3: (ds^2 kappa / 8) (1 + kappa D)^2 =
    # 1.145e-2 m, with D half the diagonal of the cross-section.
    bound = BENT_SAGITTA * (1.0 + 0.5 * math.hypot(0.5 * BENT_WIDTH, 0.5 * BENT_HEIGHT)) ** 2
    # Half a unit of the last digit that is printed: 1.146e-2, which section 12.4 once
    # had, does not pass.
    assert_allclose(bound, 1.145e-2, rtol=4e-4)
    gap = gap_beside_the_bent_coil(2.2, BENT_HALF_STEP, 0.0)
    assert 0.0 <= BENT_GAP - gap <= bound
    # Derived by hand: the outer face of a box is a plane 2.15 m from the axis, and the
    # box ends pi (R + a / 2) / N along it from its cross-section, which the point
    # passes.
    beyond_the_face = 2.2 * math.cos(BENT_HALF_STEP) - 2.15
    beyond_the_end = 2.2 * math.sin(BENT_HALF_STEP) - BENT_HALF_STEP * 2.15
    expected = math.hypot(beyond_the_face, beyond_the_end) - 1.0e-9 * math.log(2.0)
    assert_allclose(gap, expected, rtol=1e-9)


def test_gap_is_exact_where_a_point_faces_a_cross_section_or_a_flat_face() -> None:
    # Third row of the table of section 12.3. The point above the flat face, midway
    # between two cross-sections, is equally near two boxes, which lowers the smooth
    # minimum by l ln 2.
    assert_allclose(gap_beside_the_bent_coil(1.8, 0.0, 0.0), BENT_GAP, rtol=1e-12)
    assert_allclose(gap_beside_the_bent_coil(2.2, 0.0, 0.0), BENT_GAP, rtol=1e-12)
    above = gap_beside_the_bent_coil(2.0, BENT_HALF_STEP, 0.5 * BENT_HEIGHT + BENT_GAP)
    assert_allclose(above, BENT_GAP - 1.0e-9 * math.log(2.0), rtol=1e-12)


def test_boxes_leave_no_wedge_on_the_outside_of_a_bend() -> None:
    # A point of the outer face itself, midway between two cross-sections, is inside
    # both boxes, by the sagitta of that face: they are long enough to meet there.
    gap = gap_beside_the_bent_coil(2.15, BENT_HALF_STEP, 0.0)
    expected = -2.15 * (1.0 - math.cos(BENT_HALF_STEP)) - 1.0e-9 * math.log(2.0)
    assert_allclose(gap, expected, rtol=1e-9)


def test_box_is_as_long_as_the_outer_corner_where_the_binormal_side_lies_along_the_bend() -> None:
    # The same solid as in the two tests of the outside of a bend, 0.3 m along the
    # radius of the coil by 0.2 m along its axis, given with its sides exchanged and a
    # quarter turn: its side along the binormal, b = 0.3 m, then lies along the radius,
    # its side along the normal, a = 0.2 m, along the axis, and the curvature has the
    # part 1 / R along the binormal alone. Derived by hand, as above: the outer face
    # of a box is a plane R + b / 2 = 2.15 m from the axis, and the box ends
    # pi (R + b / 2) / N along it from its cross-section. A box of half the spacing of
    # the centre line would end before the first point, and a longer one beyond the
    # second.
    def gap(distance_from_axis: float) -> float:
        point = [
            [
                distance_from_axis * math.cos(BENT_HALF_STEP),
                distance_from_axis * math.sin(BENT_HALF_STEP),
                0.0,
            ]
        ]
        return float(
            winding_pack_set_plasma_clearance(
                BENT_COIL, BENT_POINT_COUNT, 0.2, 2.0 / 3.0, 0.5 * math.pi, point, 1.0e-9
            )
        )

    equally_near_two_boxes = 1.0e-9 * math.log(2.0)
    on_the_outer_face = -2.15 * (1.0 - math.cos(BENT_HALF_STEP)) - equally_near_two_boxes
    assert_allclose(gap(2.15), on_the_outer_face, rtol=1e-9)
    beyond_the_face = 2.2 * math.cos(BENT_HALF_STEP) - 2.15
    beyond_the_end = 2.2 * math.sin(BENT_HALF_STEP) - BENT_HALF_STEP * 2.15
    outside = math.hypot(beyond_the_face, beyond_the_end) - equally_near_two_boxes
    assert_allclose(gap(2.2), outside, rtol=1e-9)


@pytest.mark.parametrize("beyond_the_end", [0.5, 1.0, 2.0, 4.0])
def test_depth_inside_a_box_fades_beyond_its_end(beyond_the_end: float) -> None:
    # A circle of radius 2 m with two points has two boxes, about (2, 0, 0) and
    # (-2, 0, 0), along y. With a winding pack of 0.3 m along the normal by 0.2 m a box
    # ends h = pi (R + a / 2) / 2 = 3.377 m from its cross-section. A point on the axis
    # of the first box, e beyond its end, is e from the box and 0.1 m inside its sides,
    # so its gap is e - 0.1 max(1 - e / h, 0): the depth has faded out where e reaches
    # h. The other box is 3.85 m to the side and farther.
    half_length = 0.5 * math.pi * 2.15
    point = [[2.0, half_length + beyond_the_end, 0.0]]
    gap = winding_pack_set_plasma_clearance(circle(2.0)[None, :, :], 2, 0.3, 1.5, 0.0, point, 1e-9)
    expected = beyond_the_end - 0.1 * max(1.0 - beyond_the_end / half_length, 0.0)
    assert_allclose(gap, expected, rtol=1e-9)


def twisting_rotation(parameter: FloatArray) -> FloatArray:
    """The rotation 0.5 sin(4 phi), in rad, which twists a winding pack on a circle."""
    rotation: FloatArray = 0.5 * np.sin(4.0 * parameter)
    return rotation


def section_rotation(parameter: FloatArray) -> FloatArray:
    """The rotation 0.6 + 0.3 sin(phi) + 0.2 cos(2 phi) of section 8.1, in rad."""
    rotation: FloatArray = 0.6 + 0.3 * np.sin(parameter) + 0.2 * np.cos(2.0 * parameter)
    return rotation


class BoxCase(NamedTuple):
    """A coil whose boxes are compared with its winding pack: section 12.3."""

    curve_coefficients: FloatArray
    rotation: Callable[[FloatArray], FloatArray]
    winding_pack_width: float
    winding_pack_height: float
    shell_radius: float


BOX_CASES = [
    BoxCase(circle(2.0), twisting_rotation, 0.2, 0.3, 0.25),
    BoxCase(GENERAL_CURVE, section_rotation, 0.1, 0.15, 0.15),
]


@pytest.mark.parametrize("case", BOX_CASES)
def test_gaps_to_the_boxes_are_within_the_bounds_of_the_gaps_to_the_pack(case: BoxCase) -> None:
    point_count, fine_count, shell_count = 64, 4096, 256
    width, height = case.winding_pack_width, case.winding_pack_height
    ratio = width / height
    curve = case.curve_coefficients
    # The winding pack itself: 4096 cross-sections with 41 places on a side.
    fine_rotation = case.rotation(angles(fine_count))
    surface = surface_places(curve, fine_count, width, ratio, fine_rotation, 41)
    # Points on a circle about the centre line in each of 256 cross-sections, 16 to a
    # cross-section, in the centroid frame.
    around = angles(16)
    shell: FloatArray = (
        np.asarray(curve_position(curve, shell_count))[:, None, :]
        + case.shell_radius
        * (
            np.cos(around)[None, :, None]
            * np.asarray(winding_pack_normal(curve, shell_count, 0.0))[:, None, :]
            + np.sin(around)[None, :, None]
            * np.asarray(winding_pack_binormal(curve, shell_count, 0.0))[:, None, :]
        )
    ).reshape(-1, 3)
    to_the_pack = cKDTree(surface).query(shell)[0]
    assert np.min(to_the_pack) > 0.05

    rotation = case.rotation(angles(point_count))
    to_the_boxes = np.asarray(
        jax.vmap(
            lambda point: winding_pack_set_plasma_clearance(
                curve[None, :, :],
                point_count,
                width,
                ratio,
                rotation[None, :],
                point[None, :],
                1e-9,
            )
        )(jnp.asarray(shell))
    )

    # The largest ds^2 kappa and |omega| ds of the coil, on the fine grid. The rate of
    # twist is the derivative of the normal along the coil, taken by central
    # differences, along the binormal.
    speed = np.linalg.norm(series(curve, angles(fine_count), 1), axis=-1)
    spacing = 2.0 * np.pi * speed / point_count
    curvature = np.asarray(curve_curvature(curve, fine_count))
    normal = np.asarray(winding_pack_normal(curve, fine_count, fine_rotation))
    binormal = np.asarray(winding_pack_binormal(curve, fine_count, fine_rotation))
    normal_rate = (np.roll(normal, -1, axis=0) - np.roll(normal, 1, axis=0)) / (
        4.0 * np.pi / fine_count
    )
    twist_rate = np.sum(normal_rate * binormal, axis=-1) / speed
    sagitta = float(np.max(spacing**2 * curvature)) / 8.0
    twist = float(np.max(np.abs(twist_rate) * spacing)) / 4.0
    half_diagonal = 0.5 * math.hypot(width, height)
    sampling = 2.0e-4

    too_large = sagitta + twist * min(width, height) + sampling
    too_small = (
        sagitta * (1.0 + float(np.max(curvature)) * half_diagonal) ** 2
        + twist * max(width, height)
        + sampling
    )
    assert np.max(to_the_boxes - to_the_pack) <= too_large
    assert np.max(to_the_pack - to_the_boxes) <= too_small


def test_twisting_winding_pack_on_a_circle_twists_by_one_radian_per_metre() -> None:
    # The rotation 0.5 sin(4 phi) on a circle of radius 2 m changes by 2 cos(4 phi) per
    # rad of the curve parameter and so by cos(4 phi) per metre: the bounds of the table
    # of section 12.3, 2.41e-3 + 9.82e-3 m and 2.86e-3 + 1.47e-2 m, are for 1 rad/m.
    spacing = 2.0 * math.pi * 2.0 / 64
    assert_allclose(spacing**2 * 0.5 / 8.0, 2.41e-3, rtol=2e-3)
    assert_allclose(1.0 * spacing * 0.2 / 4.0, 9.82e-3, rtol=1e-3)
    assert_allclose(
        spacing**2 * 0.5 / 8.0 * (1.0 + 0.5 * 0.5 * math.hypot(0.2, 0.3)) ** 2, 2.86e-3, rtol=2e-3
    )
    assert_allclose(1.0 * spacing * 0.3 / 4.0, 1.47e-2, rtol=2e-3)


# The exact minimum on the same samples: section 12.4 of docs/validation.md.


def centre_line_gaps() -> FloatArray:
    """Every gap that `curve_set_coil_distance` samples on the three coils."""
    points = [np.asarray(curve_position(curve, SMALL_POINT_COUNT)) for curve in THREE_COILS]
    gaps: FloatArray = np.concatenate(
        [
            segment_gaps(points[first], THREE_COILS[second], SMALL_POINT_COUNT).ravel()
            for first in range(3)
            for second in range(3)
            if first != second
        ]
    )
    return gaps


def centre_line_plasma_gaps() -> FloatArray:
    """Every gap that `curve_set_plasma_distance` samples on the three coils."""
    gaps: FloatArray = np.concatenate(
        [segment_gaps(PLASMA_POINTS, curve, SMALL_POINT_COUNT).ravel() for curve in THREE_COILS]
    )
    return gaps


def three_sets_of_boxes() -> list[Boxes]:
    """The boxes of each of the three coils."""
    return [
        boxes_of(curve, SMALL_POINT_COUNT, WINDING_PACK_WIDTH, WINDING_PACK_RATIO, rotation)
        for curve, rotation in zip(THREE_COILS, three_rotations(SMALL_POINT_COUNT), strict=True)
    ]


def winding_pack_gaps(side_point_count: int) -> FloatArray:
    """Every gap that `winding_pack_set_coil_clearance` samples on the three coils."""
    boxes = three_sets_of_boxes()
    places = [
        surface_places(
            curve,
            SMALL_POINT_COUNT,
            WINDING_PACK_WIDTH,
            WINDING_PACK_RATIO,
            rotation,
            side_point_count,
        )
        for curve, rotation in zip(THREE_COILS, three_rotations(SMALL_POINT_COUNT), strict=True)
    ]
    half_width = 0.5 * WINDING_PACK_WIDTH
    gaps: FloatArray = np.concatenate(
        [
            box_gaps(
                places[first], boxes[second], half_width, half_width / WINDING_PACK_RATIO
            ).ravel()
            for first in range(3)
            for second in range(3)
            if first != second
        ]
    )
    return gaps


def winding_pack_plasma_gaps() -> FloatArray:
    """Every gap that `winding_pack_set_plasma_clearance` samples on the three coils."""
    half_width = 0.5 * WINDING_PACK_WIDTH
    gaps: FloatArray = np.concatenate(
        [
            box_gaps(PLASMA_POINTS, boxes, half_width, half_width / WINDING_PACK_RATIO).ravel()
            for boxes in three_sets_of_boxes()
        ]
    )
    return gaps


def results_on_three_coils(smoothing_length: float) -> list[tuple[float, FloatArray]]:
    """Each function on the three coils, with the gaps that it samples."""
    rotations = three_rotations(SMALL_POINT_COUNT)
    return [
        (
            float(curve_set_coil_distance(THREE_COILS, SMALL_POINT_COUNT, smoothing_length)),
            centre_line_gaps(),
        ),
        (
            float(
                curve_set_plasma_distance(
                    THREE_COILS, SMALL_POINT_COUNT, PLASMA_POINTS, smoothing_length
                )
            ),
            centre_line_plasma_gaps(),
        ),
        (
            float(
                winding_pack_set_coil_clearance(
                    THREE_COILS,
                    SMALL_POINT_COUNT,
                    WINDING_PACK_WIDTH,
                    WINDING_PACK_RATIO,
                    rotations,
                    SIDE_POINT_COUNT,
                    smoothing_length,
                )
            ),
            winding_pack_gaps(SIDE_POINT_COUNT),
        ),
        (
            float(
                winding_pack_set_plasma_clearance(
                    THREE_COILS,
                    SMALL_POINT_COUNT,
                    WINDING_PACK_WIDTH,
                    WINDING_PACK_RATIO,
                    rotations,
                    PLASMA_POINTS,
                    smoothing_length,
                )
            ),
            winding_pack_plasma_gaps(),
        ),
    ]


def test_number_of_sampled_gaps_is_that_of_the_table() -> None:
    # The table of K of section 12.1, for C = 3 coils, N = 24 points, S = 3 places on a
    # side and P = 60 points of the plasma.
    assert centre_line_gaps().size == 3 * 2 * 24**2
    assert centre_line_plasma_gaps().size == 60 * 3 * 24
    assert winding_pack_gaps(SIDE_POINT_COUNT).size == 4 * 3 * 3 * 2 * 24**2
    assert winding_pack_plasma_gaps().size == 60 * 3 * 24
    # The three coils and the plasma are clear of each other.
    assert np.min(winding_pack_gaps(SIDE_POINT_COUNT)) > 0.05
    assert np.min(winding_pack_plasma_gaps()) > 0.05


@pytest.mark.parametrize("smoothing_length", [1.0e-2, 1.0e-3, 1.0e-4])
def test_results_lie_below_the_smallest_sampled_gap_by_the_bound_at_most(
    smoothing_length: float,
) -> None:
    # Eq. (6) of Wrenn: 0 <= g_min - result <= l ln K, to a rounding of 1e-12 m.
    for result, gaps in results_on_three_coils(smoothing_length):
        below = float(np.min(gaps)) - result
        assert -1.0e-12 <= below <= smoothing_length * math.log(gaps.size) + 1.0e-12


def test_small_smoothing_length_gives_the_smallest_sampled_gap() -> None:
    for result, gaps in results_on_three_coils(1.0e-9):
        assert_allclose(result, np.min(gaps), rtol=1e-7)


def test_winding_pack_without_sides_has_the_distance_of_its_centre_line() -> None:
    # With a width of zero every place of a cross-section is its centre and every box a
    # tangent segment, so each gap of the centre lines is sampled 4 S times, which
    # lowers the smooth minimum by l ln(4 S).
    for side_point_count in (2, 3):
        clearance = winding_pack_set_coil_clearance(
            THREE_COILS, SMALL_POINT_COUNT, 0.0, 1.0, 0.3, side_point_count, 1.0e-3
        )
        distance = curve_set_coil_distance(THREE_COILS, SMALL_POINT_COUNT, 1.0e-3)
        assert_allclose(clearance, distance - 1.0e-3 * math.log(4 * side_point_count), rtol=1e-12)
    assert_allclose(
        winding_pack_set_plasma_clearance(
            THREE_COILS, SMALL_POINT_COUNT, 0.0, 1.0, 0.3, PLASMA_POINTS, 1.0e-3
        ),
        curve_set_plasma_distance(THREE_COILS, SMALL_POINT_COUNT, PLASMA_POINTS, 1.0e-3),
        rtol=1e-12,
    )


def test_winding_pack_is_nearer_than_its_centre_line() -> None:
    rotations = three_rotations(SMALL_POINT_COUNT)
    between_coils = winding_pack_set_coil_clearance(
        THREE_COILS, SMALL_POINT_COUNT, 0.1, 2.0 / 3.0, rotations, SIDE_POINT_COUNT, 1.0e-9
    )
    to_the_plasma = winding_pack_set_plasma_clearance(
        THREE_COILS, SMALL_POINT_COUNT, 0.1, 2.0 / 3.0, rotations, PLASMA_POINTS, 1.0e-9
    )
    assert between_coils < curve_set_coil_distance(THREE_COILS, SMALL_POINT_COUNT, 1.0e-9)
    assert to_the_plasma < curve_set_plasma_distance(
        THREE_COILS, SMALL_POINT_COUNT, PLASMA_POINTS, 1.0e-9
    )


# The sampled points: the consistency checks of section 12.6 of docs/validation.md.


def crossing_circles(gap: float, point_count: int) -> FloatArray:
    """Two circles of radius 2 m that pass each other at a right angle, at a distance.

    The first lies in the plane z = 0 about the origin and the second in the plane y = 0
    about (4 + gap, 0, 0). Their nearest points are (2, 0, 0) and (2 + gap, 0, 0), where
    the first runs along y and the second along z. Each circle is turned by half a step,
    so that its nearest point lies midway between two points of its grid.
    """
    half_step = math.pi / point_count
    phase = math.pi + half_step
    second = np.array(
        [
            [4.0 + gap, 0.0, 0.0],
            [-2.0 * np.sin(phase), 0.0, 2.0 * np.cos(phase)],
            [2.0 * np.cos(phase), 0.0, 2.0 * np.sin(phase)],
        ]
    )
    coil_set: FloatArray = np.stack([circle(2.0, phase=half_step), second])
    return coil_set


@pytest.mark.parametrize("gap", [0.1, 0.3, 1.0])
def test_distance_of_crossing_centre_lines_is_too_large_by_the_sampling_at_most(gap: float) -> None:
    # The points of a coil miss its nearest place by up to half their spacing ds, which
    # for a straight line at the distance g adds up to ds^2 / (8 g), and the curve bends
    # away from the other by up to ds^2 kappa / 8 more. Section 12.6: the bound was
    # written after the result was known.
    point_count = 64
    spacing = 2.0 * math.pi * 2.0 / point_count
    distance = float(curve_set_coil_distance(crossing_circles(gap, point_count), point_count, 1e-9))
    assert 0.0 <= distance - gap <= spacing**2 / (8.0 * gap) + spacing**2 * 0.5 / 8.0


@pytest.mark.parametrize("gap", [0.05, 0.1, 0.3])
def test_clearance_of_crossing_winding_packs_is_off_by_the_stated_bounds_at_most(
    gap: float,
) -> None:
    # Winding packs of 0.1 m by 0.1 m on the two circles leave the gap between the outer
    # faces. The sampled places are ds apart along a coil and 0.05 m across a side, and
    # the boxes reach beyond the outer face of a bend by (ds^2 kappa / 8) (1 + kappa D)^2
    # at most. Section 12.6: the bounds were written after the result was known.
    point_count, side = 64, 0.1
    spacing = 2.0 * math.pi * 2.05 / point_count
    clearance = float(
        winding_pack_set_coil_clearance(
            crossing_circles(gap + side, point_count), point_count, side, 1.0, 0.0, 3, 1e-9
        )
    )
    too_large = (spacing**2 + (0.5 * side) ** 2) / (8.0 * gap)
    too_small = spacing**2 * 0.5 / 8.0 * (1.0 + 0.5 * 0.5 * math.hypot(side, side)) ** 2
    assert -too_small <= clearance - gap <= too_large


# Winding packs that overlap, and points inside a winding pack.


def overlapping_clearance(separation: ArrayLike) -> jax.Array:
    """Clearance of two coaxial coils of radius 2 m with square winding packs of 0.2 m."""
    second = jnp.asarray(circle(2.0)) + jnp.asarray([[0.0, 0.0, 1.0], [0.0] * 3, [0.0] * 3]) * (
        jnp.asarray(separation)
    )
    coil_set = jnp.stack([jnp.asarray(circle(2.0)), second])
    return winding_pack_set_coil_clearance(coil_set, 32, 0.2, 1.0, 0.0, SIDE_POINT_COUNT, 1.0e-6)


def test_overlapping_winding_packs_have_a_negative_clearance_with_a_gradient() -> None:
    # Winding packs 0.2 m high whose centres are 0.15 m apart along the axis overlap by
    # 0.05 m: the middle of a flat face of each is 0.05 m below a flat face of the other
    # and 0.1 m from its other two sides. The closed form z0 - b of the coaxial pair
    # goes on below zero, and so does its derivative of one with respect to z0.
    offset = 1.0e-6 * math.log(2 * 4 * SIDE_POINT_COUNT * 32**2)
    assert_allclose(overlapping_clearance(0.15), -0.05, rtol=offset / 0.05)
    assert float(overlapping_clearance(0.15)) <= -0.05
    assert_allclose(jax.grad(overlapping_clearance)(0.15), 1.0, rtol=1e-9)
    # Apart, the derivative is that of the closed form as well.
    assert_allclose(jax.grad(overlapping_clearance)(0.5), 1.0, rtol=1e-6)


def test_point_inside_a_winding_pack_has_its_depth_as_a_negative_gap() -> None:
    # The winding pack is 0.2 m along the normal by 0.3 m. A point at the centre of a
    # cross-section is 0.1 m below the nearest side.
    coil = circle(2.0)[None, :, :]
    at_the_centre = winding_pack_set_plasma_clearance(
        coil, 32, 0.2, 2.0 / 3.0, 0.0, [[2.0, 0.0, 0.0]], 1.0e-9
    )
    assert_allclose(at_the_centre, -0.1, rtol=1e-12)
    # A point of the centre line midway between two cross-sections is nearer the inner
    # faces of the two boxes by the sagitta R (1 - cos(pi / N)), and equally deep in both.
    midway = [[2.0 * math.cos(math.pi / 32), 2.0 * math.sin(math.pi / 32), 0.0]]
    expected = -(0.1 - 2.0 * (1.0 - math.cos(math.pi / 32))) - 1.0e-9 * math.log(2.0)
    assert_allclose(
        winding_pack_set_plasma_clearance(coil, 32, 0.2, 2.0 / 3.0, 0.0, midway, 1.0e-9),
        expected,
        rtol=1e-9,
    )
    # A point of the grid of a centre line is at no distance from it. The point of the
    # circle midway between two points of the grid is the same sagitta away from the two
    # tangent segments that stand for the circle there.
    assert_allclose(curve_set_plasma_distance(coil, 32, [[2.0, 0.0, 0.0]], 1.0e-9), 0.0, atol=1e-15)
    assert_allclose(
        curve_set_plasma_distance(coil, 32, midway, 1.0e-9),
        2.0 * (1.0 - math.cos(math.pi / 32)) - 1.0e-9 * math.log(2.0),
        rtol=1e-9,
    )


# Symmetry.


def all_results(
    coil_set: FloatArray,
    rotation: ArrayLike,
    plasma: FloatArray,
    scale: float = 1.0,
) -> FloatArray:
    """The four clearances of a coil set, with lengths in units of the scale."""
    count, width, ratio, smoothing = 16, 0.1 * scale, 2.0 / 3.0, 1.0e-2 * scale
    results: FloatArray = np.array(
        [
            curve_set_coil_distance(coil_set, count, smoothing),
            curve_set_plasma_distance(coil_set, count, plasma, smoothing),
            winding_pack_set_coil_clearance(coil_set, count, width, ratio, rotation, 2, smoothing),
            winding_pack_set_plasma_clearance(
                coil_set, count, width, ratio, rotation, plasma, smoothing
            ),
        ]
    )
    return results


def test_results_do_not_change_when_everything_is_turned_and_moved() -> None:
    rotations = three_rotations(16)
    reference = all_results(THREE_COILS, rotations, PLASMA_POINTS)
    moved_coils = THREE_COILS @ ROTATION.T
    moved_coils[:, 0, :] += TRANSLATION
    moved = all_results(moved_coils, rotations, PLASMA_POINTS @ ROTATION.T + TRANSLATION)
    assert_allclose(moved, reference, rtol=1e-11)


@pytest.mark.parametrize("scale", [3.0, 1.0e-30, 1.0e30])
def test_results_follow_the_size_of_everything(scale: float) -> None:
    # Also at the two ends of the range in which CLAUDE.md asks that no intermediate
    # value overflows or underflows.
    rotations = three_rotations(16)
    reference = all_results(THREE_COILS, rotations, PLASMA_POINTS)
    scaled = all_results(scale * THREE_COILS, rotations, scale * PLASMA_POINTS, scale=scale)
    assert_allclose(scaled, scale * reference, rtol=1e-11)


def test_results_of_mirrored_coils_are_those_of_the_opposite_rotation() -> None:
    rotations = three_rotations(16)
    reference = all_results(THREE_COILS, rotations, PLASMA_POINTS)
    mirror = np.array([1.0, 1.0, -1.0])
    mirrored = all_results(THREE_COILS * mirror, -rotations, PLASMA_POINTS * mirror)
    assert_allclose(mirrored, reference, rtol=1e-12)


def test_results_of_reversed_coils_are_those_of_the_opposite_rotation() -> None:
    # Reversing the direction of a coil changes the sign of its sine coefficients. Its
    # binormal then points the other way, so the same winding pack has the opposite
    # rotation. A uniform rotation is taken for each coil, because the points of the
    # reversed coil are in the opposite order.
    rotations = np.repeat(np.array([[0.3], [-0.2], [0.5]]), 16, axis=1)
    reference = all_results(THREE_COILS, rotations, PLASMA_POINTS)
    reversed_coils = THREE_COILS.copy()
    reversed_coils[:, 1::2, :] *= -1.0
    assert_allclose(all_results(reversed_coils, -rotations, PLASMA_POINTS), reference, rtol=1e-12)


def test_results_do_not_depend_on_the_order_of_the_coils() -> None:
    rotations = three_rotations(16)
    reference = all_results(THREE_COILS, rotations, PLASMA_POINTS)
    order = [2, 0, 1]
    reordered = all_results(THREE_COILS[order], rotations[order], PLASMA_POINTS)
    assert_allclose(reordered, reference, rtol=1e-12)


# Derivatives.


def summed_results(
    coil_set_coefficients: jax.Array, plasma_surface_position: jax.Array
) -> jax.Array:
    """Sum of the four clearances of a coil set with twisting winding packs."""
    rotations = three_rotations(16)
    return (
        curve_set_coil_distance(coil_set_coefficients, 16, 1.0e-2)
        + curve_set_plasma_distance(coil_set_coefficients, 16, plasma_surface_position, 1.0e-2)
        + winding_pack_set_coil_clearance(
            coil_set_coefficients, 16, 0.1, 2.0 / 3.0, rotations, 2, 1.0e-2
        )
        + winding_pack_set_plasma_clearance(
            coil_set_coefficients, 16, 0.1, 2.0 / 3.0, rotations, plasma_surface_position, 1.0e-2
        )
    )


def test_gradient_matches_a_finite_difference() -> None:
    coefficients = jnp.asarray(THREE_COILS)
    plasma = jnp.asarray(PLASMA_POINTS)
    coefficient_gradient, plasma_gradient = jax.grad(summed_results, argnums=(0, 1))(
        coefficients, plasma
    )
    assert np.all(np.isfinite(coefficient_gradient))
    step = 1e-6
    for coil, row, column in [(0, 0, 2), (0, 2, 0), (1, 1, 1), (1, 0, 0), (2, 4, 2), (2, 3, 1)]:
        offset = jnp.zeros_like(coefficients).at[coil, row, column].set(step)
        finite_difference = (
            summed_results(coefficients + offset, plasma)
            - summed_results(coefficients - offset, plasma)
        ) / (2.0 * step)
        assert_allclose(
            coefficient_gradient[coil, row, column],
            finite_difference,
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(coefficient_gradient))),
        )
    # The points of the plasma that are far from every coil have almost no weight, so
    # the derivative is compared along a displacement of the whole plasma.
    for direction in np.eye(3):
        finite_difference = (
            summed_results(coefficients, plasma + step * direction)
            - summed_results(coefficients, plasma - step * direction)
        ) / (2.0 * step)
        assert_allclose(
            jnp.sum(plasma_gradient @ direction),
            finite_difference,
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(plasma_gradient))),
        )


def test_distance_of_coaxial_circles_grows_with_their_separation() -> None:
    # The closed form z0 has the derivative one. The gaps that carry the weight are
    # sqrt(z0^2 + s^2) with s = 6.0e-4 m, whose derivative is below one by 7e-7.
    def distance(separation: jax.Array) -> jax.Array:
        second = jnp.asarray(circle(2.0, phase=HALF_STEP)).at[0, 2].set(separation)
        return curve_set_coil_distance(
            jnp.stack([jnp.asarray(circle(2.0)), second]), POINT_COUNT, SMOOTHING_LENGTH
        )

    assert_allclose(jax.grad(distance)(0.5), 1.0, rtol=1e-5)


def test_second_derivatives_are_finite() -> None:
    hessian = jax.hessian(overlapping_clearance)(0.5)
    assert np.isfinite(hessian)


# Inputs without a result, and wrong shapes.

ClearanceFunction = Callable[[ArrayLike, int], jax.Array]


def coil_distance(coil_set: ArrayLike, point_count: int) -> jax.Array:
    """`curve_set_coil_distance` with a smoothing length of 1 mm."""
    return curve_set_coil_distance(coil_set, point_count, 1.0e-3)


def plasma_distance(coil_set: ArrayLike, point_count: int) -> jax.Array:
    """`curve_set_plasma_distance` to the sixty points of the plasma."""
    return curve_set_plasma_distance(coil_set, point_count, PLASMA_POINTS, 1.0e-3)


def coil_clearance(coil_set: ArrayLike, point_count: int) -> jax.Array:
    """`winding_pack_set_coil_clearance` of winding packs of 0.1 m by 0.15 m."""
    return winding_pack_set_coil_clearance(
        coil_set, point_count, 0.1, 2.0 / 3.0, 0.3, SIDE_POINT_COUNT, 1.0e-3
    )


def plasma_clearance(coil_set: ArrayLike, point_count: int) -> jax.Array:
    """`winding_pack_set_plasma_clearance` of the same winding packs."""
    return winding_pack_set_plasma_clearance(
        coil_set, point_count, 0.1, 2.0 / 3.0, 0.3, PLASMA_POINTS, 1.0e-3
    )


CLEARANCE_FUNCTIONS: list[ClearanceFunction] = [
    coil_distance,
    plasma_distance,
    coil_clearance,
    plasma_clearance,
]


@pytest.mark.parametrize("function", CLEARANCE_FUNCTIONS)
@pytest.mark.parametrize("point_count", [0, -2])
def test_no_points_give_infinity(function: ClearanceFunction, point_count: int) -> None:
    assert function(THREE_COILS, point_count) == jnp.inf


@pytest.mark.parametrize("function", CLEARANCE_FUNCTIONS)
def test_no_coil_gives_infinity(function: ClearanceFunction) -> None:
    assert function(np.zeros((0, 5, 3)), 8) == jnp.inf


def test_one_coil_is_at_infinity_from_the_other_coils() -> None:
    assert curve_set_coil_distance(THREE_COILS[:1], 8, 1.0e-3) == jnp.inf
    assert winding_pack_set_coil_clearance(THREE_COILS[:1], 8, 0.1, 1.0, 0.0, 2, 1.0e-3) == jnp.inf


def test_no_point_of_the_plasma_gives_infinity() -> None:
    no_plasma = np.zeros((0, 3))
    assert curve_set_plasma_distance(THREE_COILS, 8, no_plasma, 1.0e-3) == jnp.inf
    assert (
        winding_pack_set_plasma_clearance(THREE_COILS, 8, 0.1, 1.0, 0.0, no_plasma, 1.0e-3)
        == jnp.inf
    )


@pytest.mark.parametrize("function", CLEARANCE_FUNCTIONS)
def test_coil_that_is_a_single_point_gives_nan(function: ClearanceFunction) -> None:
    coil_set = THREE_COILS.copy()
    coil_set[1, 1:, :] = 0.0
    assert np.isnan(function(coil_set, 8))


def test_coil_that_passes_through_its_centroid_has_a_distance_but_no_clearance() -> None:
    # The figure of eight (cos(phi), sin(2 phi), 0) passes through its centroid, the
    # origin, at phi = pi / 2, which is point 1 of a grid of 4. The winding pack has no
    # frame there, and a centre line needs none.
    figure_of_eight = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]]
    lifted_circle = [[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 0]]
    coil_set = np.array([figure_of_eight, lifted_circle], dtype=np.float64)
    assert np.isfinite(curve_set_coil_distance(coil_set, 4, 1.0e-3))
    assert np.isfinite(curve_set_plasma_distance(coil_set, 4, [[0.0, 0.0, 0.5]], 1.0e-3))
    assert np.isnan(winding_pack_set_coil_clearance(coil_set, 4, 0.1, 1.0, 0.0, 2, 1.0e-3))
    assert np.isnan(
        winding_pack_set_plasma_clearance(coil_set, 4, 0.1, 1.0, 0.0, [[0.0, 0.0, 0.5]], 1.0e-3)
    )


def test_zero_smoothing_length_gives_nan() -> None:
    assert np.isnan(curve_set_coil_distance(THREE_COILS, 8, 0.0))
    assert np.isnan(curve_set_plasma_distance(THREE_COILS, 8, PLASMA_POINTS, 0.0))
    assert np.isnan(winding_pack_set_coil_clearance(THREE_COILS, 8, 0.1, 1.0, 0.0, 2, 0.0))
    assert np.isnan(
        winding_pack_set_plasma_clearance(THREE_COILS, 8, 0.1, 1.0, 0.0, PLASMA_POINTS, 0.0)
    )


@pytest.mark.parametrize("function", CLEARANCE_FUNCTIONS)
def test_wrong_shapes_of_the_coil_set_raise(function: ClearanceFunction) -> None:
    for wrong_shape in [(3,), (5, 3), (2, 5, 2), (2, 2, 5, 3)]:
        with pytest.raises(ValueError, match="coil_set_coefficients must have shape"):
            function(np.ones(wrong_shape), 8)


def test_wrong_shapes_of_the_plasma_and_of_the_rotation_raise() -> None:
    for wrong_shape in [(3,), (4, 2), (2, 4, 3)]:
        wrong_plasma = np.ones(wrong_shape)
        with pytest.raises(ValueError, match="plasma_surface_position must have shape"):
            curve_set_plasma_distance(THREE_COILS, 8, wrong_plasma, 1.0e-3)
        with pytest.raises(ValueError, match="plasma_surface_position must have shape"):
            winding_pack_set_plasma_clearance(THREE_COILS, 8, 0.1, 1.0, 0.0, wrong_plasma, 1.0e-3)
    # A rotation is one angle, or one for each point of each coil: it is broadcast to
    # the shape (C, N), as `winding_pack_set_peak_field` does.
    for wrong_rotation in [np.zeros(5), np.zeros((2, 8)), np.zeros((3, 8, 1))]:
        with pytest.raises(ValueError, match="broadcast"):
            winding_pack_set_coil_clearance(THREE_COILS, 8, 0.1, 1.0, wrong_rotation, 2, 1.0e-3)
        with pytest.raises(ValueError, match="broadcast"):
            winding_pack_set_plasma_clearance(
                THREE_COILS, 8, 0.1, 1.0, wrong_rotation, PLASMA_POINTS, 1.0e-3
            )


def test_functions_compile_and_map_over_the_smoothing_length() -> None:
    rotations = three_rotations(12)
    lengths = jnp.asarray([1.0e-2, 1.0e-3])

    def results(coil_set: jax.Array, smoothing_length: jax.Array) -> jax.Array:
        return jnp.stack(
            [
                curve_set_coil_distance(coil_set, 12, smoothing_length),
                curve_set_plasma_distance(coil_set, 12, PLASMA_POINTS, smoothing_length),
                winding_pack_set_coil_clearance(
                    coil_set, 12, 0.1, 2.0 / 3.0, rotations, 2, smoothing_length
                ),
                winding_pack_set_plasma_clearance(
                    coil_set, 12, 0.1, 2.0 / 3.0, rotations, PLASMA_POINTS, smoothing_length
                ),
            ]
        )

    coil_set = jnp.asarray(THREE_COILS)
    reference = np.asarray(results(coil_set, lengths[0]))
    assert_allclose(jax.jit(results)(coil_set, lengths[0]), reference, rtol=1e-12)
    mapped = jax.vmap(lambda length: results(coil_set, length))(lengths)
    assert mapped.shape == (2, 4)
    assert_allclose(mapped[0], reference, rtol=1e-12)


def test_results_are_float64_scalars() -> None:
    integer_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 1], [0, 2, 0], [2, 0, 0]]]
    integer_plasma = [[0, 0, 0], [1, 0, 0]]
    for result in (
        curve_set_coil_distance(integer_set, 4, 1),
        curve_set_plasma_distance(integer_set, 4, integer_plasma, 1),
        winding_pack_set_coil_clearance(integer_set, 4, 1, 1, 0, 2, 1),
        winding_pack_set_plasma_clearance(integer_set, 4, 1, 1, 0, integer_plasma, 1),
    ):
        assert result.shape == ()
        assert result.dtype == jnp.float64
