"""Tests of the clearances between the coils of a set and from the coils to the plasma.

Each result is the smooth minimum of G. A. Wrenn, NASA Contractor Report 4220 (1989),
Eqs. (3), (4) and (6), over the gaps from sampled points to straight pieces, one for
each cross-section of a coil, and for the winding packs of two coils also over the
lowest gap of the straight line from each sampled place to the same place of the next
cross-section. Section 12 of ``docs/validation.md`` defines the gap, the pieces and
the lines. Its sections 12.2 to 12.4 fix the cases and the tolerances of the tests that
cite them, and were committed before this file and the functions existed. The tests
that its sections 12.5, 12.6 and 12.7 name have values and bounds that were written
after the functions existed. Section 12.8 has the cases and the tolerances of the
tests of the lines, of the slope at a gap of zero, of a flat coil and of a twisting
winding pack, which were written before the pieces and the lines were built, with what
a prototype gave already known.

Expected values come from closed forms that are stated beside each test, from NumPy
over the points, the pieces and the lines that is written here from the definitions of
that section, and from dense samplings of the surface of a winding pack built with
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
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from bforge import (
    assemble,
    at_least,
    curve_curvature,
    curve_position,
    curve_set_coil_distance,
    curve_set_plasma_distance,
    optimize,
    winding_pack_binormal,
    winding_pack_normal,
    winding_pack_set_coil_clearance,
    winding_pack_set_plasma_clearance,
)
from bforge.clearance import _in_frames, _piece_gaps

FloatArray = NDArray[np.float64]

# The cases of section 12.2 of docs/validation.md.
POINT_COUNT = 128
SMOOTHING_LENGTH = 1.0e-4
SIDE_POINT_COUNT = 3
HALF_STEP = math.pi / POINT_COUNT
CENTRE_LINE_OFFSET = SMOOTHING_LENGTH * math.log(2 * POINT_COUNT**2)
WINDING_PACK_OFFSET = SMOOTHING_LENGTH * math.log(
    2 * 4 * SIDE_POINT_COUNT * POINT_COUNT * (POINT_COUNT + 1)
)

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


class Pieces(NamedTuple):
    """The pieces that stand for a coil, as section 12.1 defines them.

    The last two fields have the shape (2, N, 3): the point of the centre line half a step
    after each cross-section, with the unit tangent there, and then the same half a step
    before it.
    """

    centre: FloatArray
    tangent: FloatArray
    normal: FloatArray
    binormal: FloatArray
    end_point: FloatArray
    end_tangent: FloatArray


def pieces_of(
    curve_coefficients: FloatArray, point_count: int, winding_pack_rotation: ArrayLike
) -> Pieces:
    """Pieces of a coil, each with the cross-sections half a step after and before it."""
    parameter = angles(point_count)
    velocity = series(curve_coefficients, parameter, 1)
    ends = [parameter + math.pi / point_count, parameter - math.pi / point_count]
    end_velocity = np.stack([series(curve_coefficients, end, 1) for end in ends])
    return Pieces(
        series(curve_coefficients, parameter, 0),
        velocity / np.linalg.norm(velocity, axis=-1, keepdims=True),
        np.asarray(winding_pack_normal(curve_coefficients, point_count, winding_pack_rotation)),
        np.asarray(winding_pack_binormal(curve_coefficients, point_count, winding_pack_rotation)),
        np.stack([series(curve_coefficients, end, 0) for end in ends]),
        end_velocity / np.linalg.norm(end_velocity, axis=-1, keepdims=True),
    )


def in_frames(points: FloatArray, pieces: Pieces) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Offsets of points from the centre of each piece along its tangent, normal and binormal.

    The points have the shape (..., 3) and each offset the shape (..., N).
    """
    separation = points[..., None, :] - pieces.centre
    return (
        np.sum(separation * pieces.tangent, axis=-1),
        np.sum(separation * pieces.normal, axis=-1),
        np.sum(separation * pieces.binormal, axis=-1),
    )


def beyond_the_ends(
    along: FloatArray, across_normal: FloatArray, across_binormal: FloatArray, pieces: Pieces
) -> FloatArray:
    """Distance along its tangent by which a place lies beyond each end of each piece.

    The place has the offsets (w, u, v) from the centre of each piece, each of shape
    (..., N). A piece ends in the plane through the point m of the centre line half a step
    away, at a right angle to the tangent n there, so the place x is beyond that end by
    (x - m) . n / (t . n) along the tangent t of the piece, taken away from the piece. The
    result has the shape (2, ..., N): beyond the end after the cross-section, then beyond
    the end before it.
    """
    place = (
        pieces.centre
        + along[..., None] * pieces.tangent
        + across_normal[..., None] * pieces.normal
        + across_binormal[..., None] * pieces.binormal
    )
    beyond = []
    for end, away in ((0, 1.0), (1, -1.0)):
        out_of_the_plane = np.sum(
            (place - pieces.end_point[end]) * pieces.end_tangent[end], axis=-1
        )
        facing = np.sum(pieces.tangent * pieces.end_tangent[end], axis=-1)
        beyond.append(away * out_of_the_plane / facing)
    return np.stack(beyond)


def lengths_from_the_centre(pieces: Pieces) -> FloatArray:
    """Length of the centre line of each piece on either side of its cross-section.

    The centre of a cross-section lies before each end of its piece by that length. The
    result has the shape (2, N), in the order of `beyond_the_ends`.
    """
    at_the_centre = np.zeros(pieces.centre.shape[0])
    return -beyond_the_ends(at_the_centre, at_the_centre, at_the_centre, pieces)


def gaps_in_frames(
    offsets: tuple[FloatArray, FloatArray, FloatArray],
    pieces: Pieces,
    half_width: float,
    half_height: float,
) -> FloatArray:
    """Gap of places, given by their offsets in the frame of each piece: section 12.1."""
    along, across_normal, across_binormal = offsets
    beyond_after, beyond_before = beyond_the_ends(
        along,
        np.clip(across_normal, -half_width, half_width),
        np.clip(across_binormal, -half_height, half_height),
        pieces,
    )
    excess_along = np.maximum(np.maximum(beyond_after, beyond_before), 0.0)
    length_after, length_before = lengths_from_the_centre(pieces)
    half_length = np.where(beyond_after > beyond_before, length_after, length_before)
    excess_normal = np.abs(across_normal) - half_width
    excess_binormal = np.abs(across_binormal) - half_height
    beyond_a_side = np.maximum(excess_normal, excess_binormal)
    beside = np.sqrt(
        np.maximum(excess_normal, 0.0) ** 2
        + np.maximum(excess_binormal, 0.0) ** 2
        + excess_along**2
    )
    between = excess_along + beyond_a_side * np.maximum(1.0 - excess_along / half_length, 0.0)
    gaps: FloatArray = np.where(beyond_a_side > 0.0, beside, between)
    return gaps


def piece_gaps(
    points: FloatArray, pieces: Pieces, half_width: float, half_height: float
) -> FloatArray:
    """Gap from each point to each piece, of shape (points, pieces): section 12.1."""
    return gaps_in_frames(in_frames(points, pieces), pieces, half_width, half_height)


def cross_section_distance(
    across_normal: FloatArray, across_binormal: FloatArray, half_width: float, half_height: float
) -> FloatArray:
    """Distance from places to a cross-section in its plane, minus the depth inside it."""
    excess_normal = np.abs(across_normal) - half_width
    excess_binormal = np.abs(across_binormal) - half_height
    beyond_a_side = np.maximum(excess_normal, excess_binormal)
    distance: FloatArray = np.where(
        beyond_a_side > 0.0,
        np.hypot(np.maximum(excess_normal, 0.0), np.maximum(excess_binormal, 0.0)),
        beyond_a_side,
    )
    return distance


def quotient_or(
    numerator: FloatArray, denominator: FloatArray, otherwise: FloatArray
) -> FloatArray:
    """The quotient, and another value where the denominator is zero."""
    is_defined = denominator != 0.0
    quotient: FloatArray = np.where(
        is_defined, numerator / np.where(is_defined, denominator, 1.0), otherwise
    )
    return quotient


def part_between_the_ends(
    first: tuple[FloatArray, FloatArray, FloatArray],
    last: tuple[FloatArray, FloatArray, FloatArray],
    pieces: Pieces,
) -> tuple[FloatArray, FloatArray]:
    """Fractions of each line between which it lies between the two ends of each piece.

    Section 12.1: the line enters the side of an end plane on which the piece lies, or
    leaves it, where its distance beyond that end changes sign. Where it leaves the side
    of one plane before it enters that of the other, the part between the two counts.
    """
    enters = np.full(first[0].shape, -np.inf)
    leaves = np.full(first[0].shape, np.inf)
    for at_the_start, at_the_end in zip(
        beyond_the_ends(*first, pieces), beyond_the_ends(*last, pieces), strict=True
    ):
        change = at_the_end - at_the_start
        crossing = quotient_or(-at_the_start, change, np.zeros_like(change))
        enters = np.where(change < 0.0, np.maximum(enters, crossing), enters)
        leaves = np.where(change > 0.0, np.minimum(leaves, crossing), leaves)
    enters, leaves = np.clip(enters, 0.0, 1.0), np.clip(leaves, 0.0, 1.0)
    return np.minimum(enters, leaves), np.maximum(enters, leaves)


def lowest_gaps_of_lines(
    start: FloatArray, end: FloatArray, pieces: Pieces, half_width: float, half_height: float
) -> FloatArray:
    """Gap from the lowest place of each straight line to each piece: section 12.1.

    The lines run from the points ``start`` to the points ``end``, each of shape
    (lines, 3), and the result has the shape (lines, pieces). The lowest place is the one
    between the two ends of the piece at which the distance to its cross-section, in the
    plane of the cross-section, is least. That distance is convex along the line and made
    of straight parts and of the distances to the four corners, so it is least at an end
    of the part, where the line crosses an axis of the cross-section or the line of one
    of its sides, where two sides are equally far, or at the foot of a corner. Every such
    place is tried here. The code under test finds the place otherwise, from the side
    of the line on which the centre lies.
    """
    first, last = in_frames(start, pieces), in_frames(end, pieces)
    low, high = part_between_the_ends(first, last, pieces)
    _, start_normal, start_binormal = first
    step_normal, step_binormal = last[1] - first[1], last[2] - first[2]
    fractions = [low, high]
    for offset in (0.0, half_width, -half_width):
        fractions.append(quotient_or(offset - start_normal, step_normal, low))
    for offset in (0.0, half_height, -half_height):
        fractions.append(quotient_or(offset - start_binormal, step_binormal, low))
    for normal_sign in (1.0, -1.0):
        for binormal_sign in (1.0, -1.0):
            # |u| - a / 2 = |v| - b / 2 on the branch with these signs of u and v.
            fractions.append(
                quotient_or(
                    half_width
                    - half_height
                    - normal_sign * start_normal
                    + binormal_sign * start_binormal,
                    normal_sign * step_normal - binormal_sign * step_binormal,
                    low,
                )
            )
            # The foot of the corner on these sides.
            fractions.append(
                quotient_or(
                    (normal_sign * half_width - start_normal) * step_normal
                    + (binormal_sign * half_height - start_binormal) * step_binormal,
                    step_normal**2 + step_binormal**2,
                    low,
                )
            )
    tried = np.clip(np.stack(fractions), low, high)
    distance = cross_section_distance(
        start_normal + tried * step_normal,
        start_binormal + tried * step_binormal,
        half_width,
        half_height,
    )
    fraction = np.take_along_axis(tried, np.argmin(distance, axis=0)[None], axis=0)[0]
    # The other end itself where the lowest place is that end, as section 12.1 has it.
    lowest = (
        np.where(fraction == 1.0, at_the_end, at_the_start + fraction * (at_the_end - at_the_start))
        for at_the_start, at_the_end in zip(first, last, strict=True)
    )
    along, across_normal, across_binormal = lowest
    return gaps_in_frames((along, across_normal, across_binormal), pieces, half_width, half_height)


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


def places_on_the_next_cross_section(places: FloatArray, point_count: int) -> FloatArray:
    """The same place of the next cross-section, for each of the `surface_places`."""
    return np.roll(places.reshape(point_count, -1, 3), -1, axis=0).reshape(-1, 3)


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
    # 1.29e-3 m and twice the 6.2e-4 m by which the pieces of the inner coil reach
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


# The pieces against the winding pack: section 12.3 of docs/validation.md.

BENT_COIL: FloatArray = circle(2.0)[None, :, :]
BENT_POINT_COUNT = 32
BENT_WIDTH = 0.3
BENT_HEIGHT = 0.2
BENT_GAP = 0.05
BENT_HALF_STEP = math.pi / BENT_POINT_COUNT
BENT_SAGITTA = (2.0 * math.pi * 2.0 / BENT_POINT_COUNT) ** 2 * 0.5 / 8.0


def gap_beside_the_bent_coil(distance_from_axis: float, azimuth: float, height: float) -> float:
    """Gap of one point to the pieces of a circular coil of radius 2 m with 32 points."""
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
    # Derived by hand: the inner faces of the pieces are planes 1.85 m from the axis,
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
    # Derived by hand: the outer face of a piece is a plane 2.15 m from the axis, and
    # two pieces meet in the plane through the axis midway between their
    # cross-sections, in which the point lies. Their outer faces meet that plane
    # 2.15 / cos(pi / 32) m from the axis, in the edge that is nearest to the point.
    expected = 2.2 - 2.15 / math.cos(BENT_HALF_STEP) - 1.0e-9 * math.log(2.0)
    assert_allclose(gap, expected, rtol=1e-9)


def test_gap_is_exact_where_a_point_faces_a_cross_section_or_a_flat_face() -> None:
    # Third row of the table of section 12.3. The point above the flat face, midway
    # between two cross-sections, is equally near two pieces, which lowers the smooth
    # minimum by l ln 2.
    assert_allclose(gap_beside_the_bent_coil(1.8, 0.0, 0.0), BENT_GAP, rtol=1e-12)
    assert_allclose(gap_beside_the_bent_coil(2.2, 0.0, 0.0), BENT_GAP, rtol=1e-12)
    above = gap_beside_the_bent_coil(2.0, BENT_HALF_STEP, 0.5 * BENT_HEIGHT + BENT_GAP)
    assert_allclose(above, BENT_GAP - 1.0e-9 * math.log(2.0), rtol=1e-12)


def test_pieces_leave_no_wedge_on_the_outside_of_a_bend() -> None:
    # A point of the outer face itself, midway between two cross-sections, is inside
    # both pieces, by the sagitta of that face: they meet there.
    gap = gap_beside_the_bent_coil(2.15, BENT_HALF_STEP, 0.0)
    expected = -2.15 * (1.0 - math.cos(BENT_HALF_STEP)) - 1.0e-9 * math.log(2.0)
    assert_allclose(gap, expected, rtol=1e-9)


def test_pieces_meet_at_the_outer_edge_where_the_binormal_side_lies_along_the_bend() -> None:
    # The same solid as in the two tests of the outside of a bend, 0.3 m along the
    # radius of the coil by 0.2 m along its axis, given with its sides exchanged and a
    # quarter turn: its side along the binormal, b = 0.3 m, then lies along the radius,
    # its side along the normal, a = 0.2 m, along the axis, and the curvature has the
    # part 1 / R along the binormal alone. Derived by hand, as above: the outer face
    # of a piece is a plane R + b / 2 = 2.15 m from the axis, and two pieces meet in
    # the edge (R + b / 2) / cos(pi / N) from the axis. Pieces that ended half the
    # spacing of the centre line from their cross-sections would leave a wedge there.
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

    equally_near_two_pieces = 1.0e-9 * math.log(2.0)
    on_the_outer_face = -2.15 * (1.0 - math.cos(BENT_HALF_STEP)) - equally_near_two_pieces
    assert_allclose(gap(2.15), on_the_outer_face, rtol=1e-9)
    outside = 2.2 - 2.15 / math.cos(BENT_HALF_STEP) - equally_near_two_pieces
    assert_allclose(gap(2.2), outside, rtol=1e-9)


# One straight piece along x about the origin, with its normal along y and its binormal
# along z. It ends 2 m from its cross-section on either side, at a right angle to its
# tangent, or 2 m after it and 1.5 m before it, in planes that are tilted about z.
STRAIGHT_PIECE = (
    jnp.zeros((1, 3)),
    jnp.asarray([[1.0, 0.0, 0.0]]),
    jnp.asarray([[0.0, 1.0, 0.0]]),
    jnp.asarray([[0.0, 0.0, 1.0]]),
)
SQUARE_ENDS = [2.0, 0.0, 0.0, 2.0, 0.0, 0.0]
TILTED_ENDS = [2.0, 0.5, 0.0, 1.5, -0.25, 0.0]


def gap_to_the_straight_piece(point: list[float], ends: list[float]) -> float:
    """Gap from a point to the piece, whose cross-section is 0.3 m along y by 0.2 m.

    The ends are given by the three numbers of the plane after the cross-section and
    the three of the plane before it: its distance from the cross-section along the
    centre line, in m, and the change of that distance per m along y and along z.
    """
    pieces = (*STRAIGHT_PIECE, *(jnp.asarray([number]) for number in ends))
    half_sides = (jnp.asarray(0.15), jnp.asarray(0.1))
    gap = _piece_gaps(_in_frames(jnp.asarray([point]), pieces), pieces, half_sides)
    return float(gap[0, 0])


@pytest.mark.parametrize("beyond_the_end", [0.5, 1.0, 2.0, 4.0])
def test_depth_between_the_sides_of_a_piece_fades_beyond_its_end(beyond_the_end: float) -> None:
    # A point on the axis of the piece, e beyond its end, is e from the piece and 0.1 m
    # from the nearest of its sides, between them, so its gap is
    # e - 0.1 max(1 - e / h, 0) with h = 2 m: the depth has faded out where e reaches
    # h. The gap is taken from the function of one piece, whose ends are set by hand.
    expected = beyond_the_end - 0.1 * max(1.0 - beyond_the_end / 2.0, 0.0)
    for side in (1.0, -1.0):
        gap = gap_to_the_straight_piece([side * (2.0 + beyond_the_end), 0.0, 0.0], SQUARE_ENDS)
        assert_allclose(gap, expected, rtol=1e-12)


def test_piece_ends_in_the_planes_of_its_ends() -> None:
    # The end after the cross-section is 2 + 0.5 y from it and the end before it
    # 1.5 - 0.25 y, in m: the first is farther from the cross-section on the side of +y
    # and the second nearer.
    # Between the sides, at y = 0.1 m, the piece ends at x = 2.05 m and at x = -1.475 m,
    # and a place 0.01 m short of either end is 0.05 m below the nearest side.
    assert_allclose(gap_to_the_straight_piece([2.04, 0.1, 0.0], TILTED_ENDS), -0.05, rtol=1e-12)
    assert_allclose(gap_to_the_straight_piece([-1.465, 0.1, 0.0], TILTED_ENDS), -0.05, rtol=1e-12)
    # 0.2 m beyond an end the depth of 0.05 m has faded by 0.2 / h, with h the distance
    # of that end from the cross-section along the centre line: 2 m after it and 1.5 m
    # before it. The two differ, so that the length of the other end does not pass.
    faded_after = 0.2 - 0.05 * (1.0 - 0.2 / 2.0)
    faded_before = 0.2 - 0.05 * (1.0 - 0.2 / 1.5)
    assert_allclose(
        gap_to_the_straight_piece([2.25, 0.1, 0.0], TILTED_ENDS), faded_after, rtol=1e-12
    )
    assert_allclose(
        gap_to_the_straight_piece([-1.675, 0.1, 0.0], TILTED_ENDS), faded_before, rtol=1e-12
    )
    # Beside the piece, 0.04 m beyond the side at y = 0.15 m, the ends are taken as they
    # are at that edge, x = 2.075 m and x = -1.4625 m: a place 0.03 m beyond either is
    # 0.05 m from the edge, by the theorem of Pythagoras.
    assert_allclose(gap_to_the_straight_piece([2.105, 0.19, 0.0], TILTED_ENDS), 0.05, rtol=1e-12)
    assert_allclose(gap_to_the_straight_piece([-1.4925, 0.19, 0.0], TILTED_ENDS), 0.05, rtol=1e-12)
    # A place beside the piece and between its ends is at its distance from the side.
    assert_allclose(gap_to_the_straight_piece([2.0, 0.19, 0.0], TILTED_ENDS), 0.04, rtol=1e-12)


def twisting_rotation(parameter: FloatArray) -> FloatArray:
    """The rotation 0.5 sin(4 phi), in rad, which twists a winding pack on a circle."""
    rotation: FloatArray = 0.5 * np.sin(4.0 * parameter)
    return rotation


def section_rotation(parameter: FloatArray) -> FloatArray:
    """The rotation 0.6 + 0.3 sin(phi) + 0.2 cos(2 phi) of section 8.1, in rad."""
    rotation: FloatArray = 0.6 + 0.3 * np.sin(parameter) + 0.2 * np.cos(2.0 * parameter)
    return rotation


def thin_pack_rotation(parameter: FloatArray) -> FloatArray:
    """The rotation 0.3 sin(15 phi), in rad, which twists a winding pack on a circle."""
    rotation: FloatArray = 0.3 * np.sin(15.0 * parameter)
    return rotation


class PieceCase(NamedTuple):
    """A coil whose pieces are compared with its winding pack: section 12.3."""

    curve_coefficients: FloatArray
    rotation: Callable[[FloatArray], FloatArray]
    winding_pack_width: float
    winding_pack_height: float
    point_count: int


TWISTING_CIRCLE = PieceCase(circle(2.0), twisting_rotation, 0.2, 0.3, 64)
TWISTING_CURVE = PieceCase(GENERAL_CURVE, section_rotation, 0.1, 0.15, 64)
THIN_PACK = PieceCase(circle(5.0), thin_pack_rotation, 0.6, 0.1, 256)


def gaps_to_the_pieces(case: PieceCase, points: FloatArray) -> FloatArray:
    """Gap of each point to the pieces of the coil of a case, in m, of shape (n,)."""
    rotation = case.rotation(angles(case.point_count))
    gaps: FloatArray = np.asarray(
        jax.vmap(
            lambda point: winding_pack_set_plasma_clearance(
                case.curve_coefficients[None, :, :],
                case.point_count,
                case.winding_pack_width,
                case.winding_pack_width / case.winding_pack_height,
                rotation[None, :],
                point[None, :],
                1e-9,
            )
        )(jnp.asarray(points))
    )
    return gaps


def corners_of_the_pack(case: PieceCase, fine_count: int) -> FloatArray:
    """The four corners of `fine_count` cross-sections of the winding pack, in m.

    The result has the shape (fine_count, 8, 3): `surface_places` gives every corner
    twice, once for each side that ends in it.
    """
    corners: FloatArray = surface_places(
        case.curve_coefficients,
        fine_count,
        case.winding_pack_width,
        case.winding_pack_width / case.winding_pack_height,
        case.rotation(angles(fine_count)),
        2,
    ).reshape(fine_count, 8, 3)
    return corners


def stand_off_bounds(case: PieceCase, fine_count: int) -> tuple[float, float]:
    """Bounds of section 12.1 on a gap to the pieces: too large by, and too small by, in m.

    They take the largest ds^2 kappa and the largest |omega| ds of the coil on a grid
    of `fine_count` points. The rate of twist is the derivative of the normal along
    the coil, taken by central differences, along the binormal.
    """
    curve, width, height = (
        case.curve_coefficients,
        case.winding_pack_width,
        case.winding_pack_height,
    )
    fine_rotation = case.rotation(angles(fine_count))
    speed = np.linalg.norm(series(curve, angles(fine_count), 1), axis=-1)
    spacing = 2.0 * np.pi * speed / case.point_count
    curvature = np.asarray(curve_curvature(curve, fine_count))
    normal = np.asarray(winding_pack_normal(curve, fine_count, fine_rotation))
    binormal = np.asarray(winding_pack_binormal(curve, fine_count, fine_rotation))
    normal_rate = (np.roll(normal, -1, axis=0) - np.roll(normal, 1, axis=0)) / (
        4.0 * np.pi / fine_count
    )
    twist_rate = np.sum(normal_rate * binormal, axis=-1) / speed
    sagitta = float(np.max(spacing**2 * curvature)) / 8.0
    twist = float(np.max(np.abs(twist_rate) * spacing)) / 4.0 * max(width, height)
    half_diagonal = 0.5 * math.hypot(width, height)
    too_small = sagitta * (1.0 + float(np.max(curvature)) * half_diagonal) ** 2 + twist
    return sagitta + twist, too_small


@pytest.mark.parametrize(
    ("case", "shell_radius"), [(TWISTING_CIRCLE, 0.25), (TWISTING_CURVE, 0.15)]
)
def test_gaps_to_the_pieces_are_within_the_bounds_of_the_gaps_to_the_pack(
    case: PieceCase, shell_radius: float
) -> None:
    fine_count, shell_count = 4096, 256
    curve = case.curve_coefficients
    # The winding pack itself: 4096 cross-sections with 41 places on a side.
    surface = surface_places(
        curve,
        fine_count,
        case.winding_pack_width,
        case.winding_pack_width / case.winding_pack_height,
        case.rotation(angles(fine_count)),
        41,
    )
    # Points on a circle about the centre line in each of 256 cross-sections, 16 to a
    # cross-section, in the centroid frame.
    around = angles(16)
    shell: FloatArray = (
        np.asarray(curve_position(curve, shell_count))[:, None, :]
        + shell_radius
        * (
            np.cos(around)[None, :, None]
            * np.asarray(winding_pack_normal(curve, shell_count, 0.0))[:, None, :]
            + np.sin(around)[None, :, None]
            * np.asarray(winding_pack_binormal(curve, shell_count, 0.0))[:, None, :]
        )
    ).reshape(-1, 3)
    to_the_pack = cKDTree(surface).query(shell)[0]
    assert np.min(to_the_pack) > 0.05

    to_the_pieces = gaps_to_the_pieces(case, shell)
    too_large, too_small = stand_off_bounds(case, fine_count)
    sampling = 2.0e-4
    assert np.max(to_the_pieces - to_the_pack) <= too_large + sampling
    assert np.max(to_the_pack - to_the_pieces) <= too_small + sampling


@pytest.mark.parametrize("case", [TWISTING_CIRCLE, TWISTING_CURVE, THIN_PACK])
def test_corners_of_a_twisting_winding_pack_are_off_its_pieces_by_the_bounds_at_most(
    case: PieceCase,
) -> None:
    # Section 12.3, a consistency check. The corners of the winding pack itself, in 16
    # cross-sections to each step of the pieces, are at no distance from the pack, so
    # their gaps to the pieces are what the pieces add and take: at most the bounds of
    # section 12.1, which have the longer side for the twist on both sides. A shell
    # about the centre line, as in the test above, does not come near these corners.
    # The corners on the circle and those of the thin winding pack are beyond the bound
    # that the shorter side would give, and those on the general curve are not. No
    # corner is deeper in a piece than 1.9e-3 m, so the bound on a gap that is too
    # small is held by the test above, and not here.
    fine_count = 16 * case.point_count
    gaps = gaps_to_the_pieces(case, corners_of_the_pack(case, fine_count).reshape(-1, 3))
    too_large, too_small = stand_off_bounds(case, fine_count)
    assert np.max(gaps) <= too_large
    assert np.min(gaps) >= -too_small


def test_corner_of_a_thin_twisting_winding_pack_is_off_its_pieces_by_the_longer_side() -> None:
    # Section 12.3, a consistency check, derived by hand to the first order of the twist
    # and without the bend. The winding pack of 0.6 m by 0.1 m on a circle of radius 5 m
    # twists by omega = 0.9 rad/m at phi = 0, and the 256 cross-sections of its pieces
    # are ds apart. At the arc length e before the plane midway between two of them, a
    # cross-section of the winding pack is turned by omega (ds / 2 - e) from the piece
    # that it lies in, and its corner is that angle times half the longer side beyond
    # the piece. The next piece is turned by omega (ds / 2 + e) the other way and begins
    # e farther on, so the corner is hypot(omega (ds / 2 + e) c, e) from it, with c half
    # the shorter side. The gap is the smaller of the two and largest where they are
    # equal: 1.314e-2 m at e = 1.27e-2 m, four times the 3.1e-3 m that the shorter side
    # would allow with the bend. The bend moves a corner by up to ds^2 kappa / 8 =
    # 3.8e-4 m, 3% of the value, and omega falls by 2% up to the plane midway between
    # the two cross-sections, before which the gap is largest: 5% in all.
    rate, spacing, half_longer, half_shorter = 0.9, 2.0 * math.pi * 5.0 / 256, 0.3, 0.05

    def nearer_to_its_piece(before_the_plane: float) -> float:
        beyond_its_piece = rate * (0.5 * spacing - before_the_plane) * half_longer
        from_the_next = math.hypot(
            rate * (0.5 * spacing + before_the_plane) * half_shorter, before_the_plane
        )
        return beyond_its_piece - from_the_next

    before_the_plane = brentq(nearer_to_its_piece, 0.0, 0.5 * spacing)
    expected = rate * (0.5 * spacing - before_the_plane) * half_longer
    assert_allclose(before_the_plane, 1.27e-2, rtol=1e-3)
    assert_allclose(expected, 1.314e-2, rtol=5e-4)
    # The corners of 513 cross-sections of the winding pack, from the first
    # cross-section of the pieces to the second.
    corners = corners_of_the_pack(THIN_PACK, 512 * THIN_PACK.point_count)[:513]
    largest = np.max(gaps_to_the_pieces(THIN_PACK, corners.reshape(-1, 3)))
    assert_allclose(largest, expected, rtol=5e-2)


def test_twisting_winding_pack_on_a_circle_twists_by_one_radian_per_metre() -> None:
    # The rotation 0.5 sin(4 phi) on a circle of radius 2 m changes by 2 cos(4 phi) per
    # rad of the curve parameter and so by cos(4 phi) per metre: the bounds of the table
    # of section 12.3, 2.41e-3 + 1.47e-2 m and 2.86e-3 + 1.47e-2 m, are for 1 rad/m.
    spacing = 2.0 * math.pi * 2.0 / 64
    assert_allclose(spacing**2 * 0.5 / 8.0, 2.41e-3, rtol=2e-3)
    assert_allclose(
        spacing**2 * 0.5 / 8.0 * (1.0 + 0.5 * 0.5 * math.hypot(0.2, 0.3)) ** 2, 2.86e-3, rtol=2e-3
    )
    assert_allclose(1.0 * spacing * 0.3 / 4.0, 1.47e-2, rtol=2e-3)


# The exact minimum on the same samples: section 12.4 of docs/validation.md.


def centre_line_gaps(coil_set: FloatArray, point_count: int) -> FloatArray:
    """Every gap that `curve_set_coil_distance` samples on a set of three coils."""
    points = [np.asarray(curve_position(curve, point_count)) for curve in coil_set]
    gaps: FloatArray = np.concatenate(
        [
            segment_gaps(points[first], coil_set[second], point_count).ravel()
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


def three_sets_of_pieces() -> list[Pieces]:
    """The pieces of each of the three coils."""
    return [
        pieces_of(curve, SMALL_POINT_COUNT, rotation)
        for curve, rotation in zip(THREE_COILS, three_rotations(SMALL_POINT_COUNT), strict=True)
    ]


def winding_pack_gaps(side_point_count: int) -> FloatArray:
    """Every gap that `winding_pack_set_coil_clearance` samples on the three coils.

    For each coil and each other coil these are the gap from every place to every piece,
    and the lowest gap to a piece of the line from every place to the same place of the
    next cross-section.
    """
    pieces = three_sets_of_pieces()
    half_width = 0.5 * WINDING_PACK_WIDTH
    gaps = []
    for first, (curve, rotation) in enumerate(
        zip(THREE_COILS, three_rotations(SMALL_POINT_COUNT), strict=True)
    ):
        places = surface_places(
            curve,
            SMALL_POINT_COUNT,
            WINDING_PACK_WIDTH,
            WINDING_PACK_RATIO,
            rotation,
            side_point_count,
        )
        next_places = places_on_the_next_cross_section(places, SMALL_POINT_COUNT)
        for second in range(3):
            if first != second:
                sides = (pieces[second], half_width, half_width / WINDING_PACK_RATIO)
                gaps.append(piece_gaps(places, *sides).ravel())
                gaps.append(np.min(lowest_gaps_of_lines(places, next_places, *sides), axis=1))
    sampled: FloatArray = np.concatenate(gaps)
    return sampled


def winding_pack_plasma_gaps() -> FloatArray:
    """Every gap that `winding_pack_set_plasma_clearance` samples on the three coils."""
    half_width = 0.5 * WINDING_PACK_WIDTH
    gaps: FloatArray = np.concatenate(
        [
            piece_gaps(PLASMA_POINTS, pieces, half_width, half_width / WINDING_PACK_RATIO).ravel()
            for pieces in three_sets_of_pieces()
        ]
    )
    return gaps


def results_on_three_coils(smoothing_length: float) -> list[tuple[float, FloatArray]]:
    """Each function on the three coils, with the gaps that it samples."""
    rotations = three_rotations(SMALL_POINT_COUNT)
    return [
        (
            float(curve_set_coil_distance(THREE_COILS, SMALL_POINT_COUNT, smoothing_length)),
            centre_line_gaps(THREE_COILS, SMALL_POINT_COUNT),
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
    assert centre_line_gaps(THREE_COILS, SMALL_POINT_COUNT).size == 3 * 2 * 24**2
    assert centre_line_plasma_gaps().size == 60 * 3 * 24
    assert winding_pack_gaps(SIDE_POINT_COUNT).size == 4 * 3 * 3 * 2 * 24 * 25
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


def test_winding_pack_without_sides_is_as_far_as_its_centre_line_to_the_stated_bounds() -> None:
    # With a width of zero every place of a cross-section is its centre and every piece
    # a part of the tangent, which ends in the planes of the cross-sections half a step
    # away and not, as a tangent segment of the centre lines does, half the spacing of
    # the points from its cross-section. A distance changes by no more than the length
    # of what it is taken to, so each gap is within the largest difference of the two
    # lengths of the gap of the centre lines.
    longest = 0.0
    for curve, pieces in zip(THREE_COILS, three_sets_of_pieces(), strict=True):
        lengths = lengths_from_the_centre(pieces)
        speed = np.linalg.norm(series(curve, angles(SMALL_POINT_COUNT), 1), axis=-1)
        longest = max(longest, float(np.max(np.abs(lengths - np.pi * speed / SMALL_POINT_COUNT))))
    to_the_plasma = winding_pack_set_plasma_clearance(
        THREE_COILS, SMALL_POINT_COUNT, 0.0, 1.0, 0.3, PLASMA_POINTS, 1.0e-3
    )
    plasma_distance = curve_set_plasma_distance(
        THREE_COILS, SMALL_POINT_COUNT, PLASMA_POINTS, 1.0e-3
    )
    assert longest < 0.05 * float(plasma_distance)
    assert abs(float(to_the_plasma - plasma_distance)) <= longest
    # Between two coils each gap of the centre lines is sampled 4 S times, which lowers
    # the smooth minimum by l ln(4 S), and the line between two points of a centre line
    # of length L passes a place at the gap g at g at the least where its nearer end is
    # sqrt(g^2 + L^2 / 4) from it, which is less than L^2 / (8 g) farther. The K gaps and
    # lines lower the result by l ln K at most.
    distance = float(curve_set_coil_distance(THREE_COILS, SMALL_POINT_COUNT, 1.0e-3))
    spacing = max(
        float(np.max(np.linalg.norm(series(curve, angles(SMALL_POINT_COUNT), 1), axis=-1)))
        for curve in THREE_COILS
    ) * (2.0 * math.pi / SMALL_POINT_COUNT)
    for side_point_count in (2, 3):
        clearance = float(
            winding_pack_set_coil_clearance(
                THREE_COILS, SMALL_POINT_COUNT, 0.0, 1.0, 0.3, side_point_count, 1.0e-3
            )
        )
        offset = 1.0e-3 * math.log(4 * side_point_count)
        count = 4 * side_point_count * 3 * 2 * SMALL_POINT_COUNT * (SMALL_POINT_COUNT + 1)
        nearer_between_points = spacing**2 / (8.0 * clearance)
        assert clearance <= distance - offset + longest
        assert clearance >= (distance - longest - nearer_between_points - 1.0e-3 * math.log(count))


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
def test_clearance_of_crossing_winding_packs_is_that_of_a_line_and_an_edge(gap: float) -> None:
    # Winding packs of 0.1 m by 0.1 m on the two circles leave the gap between the outer
    # faces, which are 2.05 m from the centres of the circles. Section 12.6: the nearest
    # places lie midway between two cross-sections of each coil, half a step x = pi / 64
    # from them. Derived by hand: the line between the middles of the outer sides of the
    # two cross-sections of one coil is a chord of its outer face, 2.05 cos(x) from its
    # centre, and the pieces of the other coil meet in an edge 2.05 / cos(x) from the
    # centre of that coil. The chord and the edge run side by side, the gap less
    # 2.05 (1 / cos(x) + cos(x) - 2) = 3.0e-6 m apart, and so do the chord of the
    # second coil and the edge of the first, which lowers the smooth minimum by l ln 2.
    # The sampled places alone, a spacing ds apart along a coil, were too far by up to
    # about ds^2 / (8 gap), 0.1 m at the smallest gap.
    point_count, side, smoothing_length = 64, 0.1, 1.0e-9
    half_step = math.pi / point_count
    clearance = float(
        winding_pack_set_coil_clearance(
            crossing_circles(gap + side, point_count),
            point_count,
            side,
            1.0,
            0.0,
            3,
            smoothing_length,
        )
    )
    between_line_and_edge = gap - 2.05 * (1.0 / math.cos(half_step) + math.cos(half_step) - 2.0)
    assert_allclose(clearance, between_line_and_edge - smoothing_length * math.log(2.0), rtol=1e-9)
    # The bound of the docstring for the bend: the pieces reach beyond the outer face by
    # (ds^2 kappa / 8) (1 + kappa D)^2 at most.
    spacing = 2.0 * math.pi * 2.05 / point_count
    too_small = spacing**2 * 0.5 / 8.0 * (1.0 + 0.5 * 0.5 * math.hypot(side, side)) ** 2
    assert -too_small <= clearance - gap <= 0.0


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
    offset = 1.0e-6 * math.log(2 * 4 * SIDE_POINT_COUNT * 32 * 33)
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
    # faces of the two pieces by the sagitta R (1 - cos(pi / N)), and equally deep in both.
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


# The lines between cross-sections, the slope at a gap of zero, a flat coil and a
# twisting winding pack: section 12.8 of docs/validation.md.


def circles_crossing_at_a_point(
    point_count: int, first_offset: float, second_offset: float, angle: float
) -> FloatArray:
    """Two circles of radius 2 m whose centre lines cross at the point (2, 0, 0).

    The first lies in the plane z = 0 about the origin. The second, about (4, 0, 0), lies
    in a plane through the x axis that is turned from the plane z = 0 by ``angle``, so
    that the two centre lines cross at that angle. The crossing lies ``first_offset``
    steps of the grid after the first point of the first coil and ``second_offset``
    steps after that of the second: at 0.5 it is midway between two points.
    """
    first_phase = 2.0 * math.pi / point_count * first_offset
    second_phase = 2.0 * math.pi / point_count * second_offset
    inward = np.array([-1.0, 0.0, 0.0])
    along = np.array([0.0, math.cos(angle), math.sin(angle)])
    second = [
        np.array([4.0, 0.0, 0.0]),
        2.0 * (math.cos(second_phase) * along - math.sin(second_phase) * inward),
        2.0 * (math.cos(second_phase) * inward + math.sin(second_phase) * along),
    ]
    coil_set: FloatArray = np.stack([circle(2.0, phase=-first_phase), second])
    return coil_set


@pytest.mark.parametrize("point_count", [64, 128])
def test_winding_packs_that_cross_between_their_cross_sections_overlap(point_count: int) -> None:
    # Issue 115, part 1. Square winding packs of 0.05 m on two circles whose centre
    # lines cross at a right angle, midway between two points of each: a face of each
    # passes through the centre line of the other, 0.025 m below its sides. The points
    # of the grid are 0.2 m and 0.1 m apart, so no sampled place is inside the other
    # winding pack. Section 12.8: the lines and the pieces are each within the sagitta
    # ds^2 kappa / 8 of the winding pack, so the result is within two of them of -0.025 m.
    sagitta = (2.0 * math.pi * 2.0 / point_count) ** 2 * 0.5 / 8.0
    coil_set = circles_crossing_at_a_point(point_count, 0.5, 0.5, 0.5 * math.pi)
    centre_lines = [np.asarray(curve_position(coil, 4 * point_count)) for coil in coil_set]
    crossing = cKDTree(centre_lines[0]).query(centre_lines[1])[0]
    assert_allclose(np.min(crossing), 0.0, atol=1e-12)
    clearance = float(
        winding_pack_set_coil_clearance(coil_set, point_count, 0.05, 1.0, 0.0, 5, 1.0e-9)
    )
    assert clearance < 0.0
    assert_allclose(clearance, -0.025, rtol=2.0 * sagitta / 0.025)


def test_no_winding_packs_that_cross_have_a_positive_clearance() -> None:
    # Issue 115, part 1: the centre lines cross anywhere between the points of the grid,
    # at 90, 45 and 20 degrees, with square winding packs of a quarter of the spacing of
    # the points to the whole of it. Twenty crossings of each are tried, with the seed 0.
    crossing_clearance = jax.jit(
        jax.vmap(
            lambda coil_set, side: winding_pack_set_coil_clearance(
                coil_set, 64, side, 1.0, 0.0, 5, 1.0e-9
            ),
            (0, None),
        )
    )
    generator = np.random.default_rng(0)
    for degrees in (90.0, 45.0, 20.0):
        coil_sets = np.stack(
            [
                circles_crossing_at_a_point(
                    64, generator.random(), generator.random(), math.radians(degrees)
                )
                for _ in range(20)
            ]
        )
        for side in (0.05, 0.1, 0.15, 0.2):
            assert np.all(np.asarray(crossing_clearance(coil_sets, side)) < 0.0)


def lowest_place_on_the_lines(
    coil_set: FloatArray, point_count: int, rotation: FloatArray, sample_count: int
) -> tuple[float, float, float]:
    """Gaps of the winding packs of two coils on densely sampled lines.

    The winding packs are 0.3 m along the normal by 0.2 m, with three places on a side.
    Returns the smallest gap of a sampled place, the smallest gap of ``sample_count``
    places on each line from a sampled place to the same place of the next
    cross-section, both from the definition of section 12.1, and the length of the
    longest of those lines, all in m.
    """
    pieces = [
        pieces_of(coil, point_count, turn) for coil, turn in zip(coil_set, rotation, strict=True)
    ]
    at_places, on_lines, longest = math.inf, math.inf, 0.0
    fraction = np.linspace(0.0, 1.0, sample_count)[None, :, None]
    for first, second in ((0, 1), (1, 0)):
        places = surface_places(coil_set[first], point_count, 0.3, 1.5, rotation[first], 3)
        next_places = places_on_the_next_cross_section(places, point_count)
        along_the_lines = places[:, None, :] + fraction * (next_places - places)[:, None, :]
        gaps = piece_gaps(along_the_lines.reshape(-1, 3), pieces[second], 0.15, 0.1)
        at_places = min(at_places, float(np.min(piece_gaps(places, pieces[second], 0.15, 0.1))))
        on_lines = min(on_lines, float(np.min(gaps)))
        longest = max(longest, float(np.max(np.linalg.norm(next_places - places, axis=-1))))
    return at_places, on_lines, longest


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_clearance_is_that_of_the_deepest_place_of_a_line_through_a_winding_pack(seed: int) -> None:
    # Two circles of radius 2 m with twelve points each, whose centre lines cross
    # anywhere between the points at 30 to 90 degrees, with winding packs that twist.
    # The points are 1 m apart, so that the winding packs pass through each other
    # between the sampled places. The gap of 2001 places on every line is taken here from
    # the definition of section 12.1, and the result is at most the lowest of them, to a
    # rounding of 1e-12 m. A gap changes by less than twice the distance between two
    # places, for a depth below half the length of a piece, so the result is below the
    # lowest of them by less than twice the spacing of the 2001 places, and by l ln K.
    point_count, sample_count, smoothing_length = 12, 2001, 1.0e-9
    generator = np.random.default_rng(seed)
    coil_set = circles_crossing_at_a_point(
        point_count,
        generator.random(),
        generator.random(),
        math.radians(generator.uniform(30.0, 90.0)),
    )
    rotation = generator.uniform(-0.5, 0.5, (2, 1)) + 0.3 * np.sin(
        angles(point_count)[None, :] + generator.uniform(0.0, 6.0, (2, 1))
    )
    at_places, on_lines, longest = lowest_place_on_the_lines(
        coil_set, point_count, rotation, sample_count
    )
    assert on_lines < 0.0
    assert on_lines < at_places - 0.01
    clearance = float(
        winding_pack_set_coil_clearance(
            coil_set, point_count, 0.3, 1.5, rotation, 3, smoothing_length
        )
    )
    between_samples = 2.0 * longest / (sample_count - 1)
    count = 4 * 3 * 2 * point_count * (point_count + 1)
    assert clearance <= on_lines + 1.0e-12
    assert clearance >= on_lines - between_samples - smoothing_length * math.log(count)


def plus_sign_clearance(radial_offset: float, axial_offset: float, side_point_count: int) -> float:
    """Clearance of two coaxial winding packs that are turned by a quarter turn to each other.

    The winding packs are 0.3 m by 0.1 m. That of the first coil, of radius 2 m, has its
    longer side along the radius. That of the second, of radius 2 m and ``radial_offset``
    at the height ``axial_offset``, has its longer side along the axis.
    """
    coil_set = np.stack([circle(2.0), circle(2.0 + radial_offset, centre=(0.0, 0.0, axial_offset))])
    rotation = np.stack([np.zeros(32), np.full(32, 0.5 * math.pi)])
    return float(
        winding_pack_set_coil_clearance(coil_set, 32, 0.3, 3.0, rotation, side_point_count, 1.0e-6)
    )


def test_winding_packs_that_overlap_like_a_plus_sign_need_places_a_shorter_side_apart() -> None:
    # Two winding packs that run side by side and are turned by a quarter turn to each
    # other overlap like a plus sign where their centres are less than
    # (0.3 - 0.1) / 2 = 0.1 m apart along the radius and along the axis: no corner of
    # one is inside the other, and the lines, which run along the coils, do not pass
    # through the other winding pack. A place on a longer side is inside the other
    # winding pack where the places are no farther apart than its shorter side, which
    # 1 + 0.3 / 0.1 = 4 places on a side give.
    generator = np.random.default_rng(0)
    for radial_offset, axial_offset in generator.uniform(-0.1, 0.1, (12, 2)):
        assert plus_sign_clearance(radial_offset, axial_offset, 4) <= 0.0
        assert plus_sign_clearance(radial_offset, axial_offset, 5) < 0.0
    # With three places on a side they are 0.15 m apart. Winding packs whose centres
    # are 0.065 m apart along the radius and 0.06 m along the axis overlap with no
    # place of one inside the other, and the result is positive, which is the limit
    # that the docstring states. The nearest place is the middle of a longer side of
    # the second winding pack, 0.06 - 0.05 = 0.01 m above the first. The middle of a
    # longer side of the first is 0.065 - 0.05 = 0.015 m beside the second, and the
    # line from the end of that side passes its outer face, 2.115 m from the axis, at
    # 2.15 cos(pi / 32)^2 - 2.115 = 0.014 m. The middle of each of the two longer
    # sides is that near at each of the 32 cross-sections, which lowers the smooth
    # minimum by l ln 64.
    too_few = plus_sign_clearance(0.065, 0.06, 3)
    assert_allclose(too_few, 0.01 - 1.0e-6 * math.log(64.0), rtol=1e-6)
    assert plus_sign_clearance(0.065, 0.06, 4) < 0.0


def gap_to_a_touching_pack(
    coil_radius: float, smoothing_length: float
) -> Callable[[ArrayLike], jax.Array]:
    """The gap, as a function of x, from the point (x, 0, 0) to a winding pack on a circle.

    The winding pack is 0.125 m along the radius by 0.25 m, on a circle of the given
    radius with 16 points, so that its inner face is at x = coil_radius - 0.0625 m.
    """
    coil_set = circle(coil_radius)[None, :, :]

    def gap(distance_from_axis: ArrayLike) -> jax.Array:
        point = jnp.zeros((1, 3)).at[0, 0].set(distance_from_axis)
        return winding_pack_set_plasma_clearance(
            coil_set, 16, 0.125, 0.5, 0.0, point, smoothing_length
        )

    return gap


@pytest.mark.parametrize("distance_from_axis", [1.9, 1.9375 - 1e-9, 1.9375, 1.9375 + 1e-9, 1.95])
def test_gap_has_its_whole_slope_where_it_is_zero(distance_from_axis: float) -> None:
    # Issue 115, part 2. The inner face of the winding pack is at x = 1.9375 m, and the
    # gap of a point on the x axis is 1.9375 - x on both sides of it: the slope is -1
    # outside the winding pack, inside it and on the face itself.
    gap = gap_to_a_touching_pack(2.0, 1.0e-6)
    assert_allclose(gap(1.9375), 0.0, atol=1e-12)
    assert_allclose(jax.grad(gap)(distance_from_axis), -1.0, rtol=1e-9)


def test_depth_in_a_winding_pack_has_a_kink_in_the_plane_in_which_two_pieces_end() -> None:
    # A limit that the docstrings state, derived by hand. A winding pack of 0.3 m along
    # the radius by 0.2 m stands on a circle of radius 1 m with 16 points. A point of
    # that circle 0.02 m above its plane is 0.08 m below a flat face of the winding
    # pack. In the plane midway between two cross-sections, in which two pieces end, it
    # is that deep in both, and the smooth minimum is lower by l ln 2. At the angle x
    # past that plane it is still 0.08 m deep in the second piece, and beyond the end
    # of the first by e = sin(x) / cos(pi / 16) along its tangent, where the depth has
    # faded: the gap to the first piece is e - 0.08 (1 - e / h), with h = tan(pi / 16) m
    # the length of the piece from its centre. To the first order of x the smooth
    # minimum of the two is -0.08 - l ln(1 + exp(-k |x| / l)), with
    # k = (1 + 0.08 / h) / cos(pi / 16): its slope is -k / 2 just before the plane and
    # k / 2 just after it, however small l is.
    half_step, length = math.pi / 16, 1.0e-2
    coil = circle(1.0)[None, :, :]

    def gap(past_the_plane: ArrayLike) -> jax.Array:
        angle = half_step + jnp.asarray(past_the_plane)
        point = jnp.stack([jnp.cos(angle), jnp.sin(angle), jnp.asarray(0.02)])[None, :]
        return winding_pack_set_plasma_clearance(coil, 16, 0.3, 1.5, 0.0, point, length)

    assert_allclose(gap(0.0), -0.08 - length * math.log(2.0), rtol=1e-9)
    slope = (1.0 + 0.08 / math.tan(half_step)) / math.cos(half_step)
    # At 1e-7 rad from the plane the exponential is 1 - 1.4e-5.
    assert_allclose(jax.grad(gap)(-1.0e-7), -0.5 * slope, rtol=1e-4)
    assert_allclose(jax.grad(gap)(1.0e-7), 0.5 * slope, rtol=1e-4)


@pytest.mark.parametrize(
    ("coil_radius", "target", "smoothing_length", "highest", "start"),
    [(2.0, 3.0, 1.0e-6, 2.0, 1.5), (1.5, 2.0, 1.0e-9, 1.6, 1.2)],
)
def test_optimizer_finds_the_multiplier_of_a_gap_of_zero(
    coil_radius: float, target: float, smoothing_length: float, highest: float, start: float
) -> None:
    # Issue 115, part 2. The square of the distance of x from a target beyond the face is
    # least, for a gap of at least zero, on the face x = R - 0.0625 m, where the gap has
    # the slope -1 and the square the slope 2 (x - target): the multiplier of the
    # constraint is 2 (target - x), 2.125 and 1.125 in the two cases. Half the slope of
    # the gap would give twice that.
    assembly = assemble(
        {
            "gap": gap_to_a_touching_pack(coil_radius, smoothing_length),
            "miss": lambda distance_from_axis: (distance_from_axis - target) ** 2,
        }
    )
    best = optimize(
        assembly,
        "miss",
        {"distance_from_axis": (0.5, highest)},
        start={"distance_from_axis": start},
        constraints=[at_least("gap", 0.0)],
    )
    assert best.converged
    assert_allclose(best.values["distance_from_axis"], coil_radius - 0.0625, rtol=1e-9)
    assert_allclose(best.multipliers[0], 2.0 * (target - coil_radius + 0.0625), rtol=1e-6)


FLAT_PAIR: FloatArray = np.stack([circle(1.0), circle(1.0, centre=(0.0, 0.0, 0.5))])


def flat_pair_clearance(
    rotation: ArrayLike, separation: ArrayLike = 0.5, smoothing_length: float = 1.0e-2
) -> jax.Array:
    """Clearance of two coaxial coils of radius 1 m with winding packs of 0.2 m by 0.133 m."""
    coil_set = jnp.asarray(FLAT_PAIR).at[1, 0, 2].set(separation)
    return winding_pack_set_coil_clearance(coil_set, 64, 0.2, 1.5, rotation, 3, smoothing_length)


@pytest.mark.parametrize("rotation", [0.0, 0.5 * math.pi])
def test_clearance_of_flat_coils_has_no_kink_in_the_rotation(rotation: float) -> None:
    # Issue 115, part 3. By the mirror symmetry of two coaxial circles the clearance is
    # an even function of the rotation about 0 and about a quarter turn, so its slope
    # there is zero if it has one. Section 12.8: the slopes over a step of 1e-6 rad
    # below and above agree to 1e-5 m/rad, and so does the derivative that JAX gives.
    step = 1.0e-6
    middle = float(flat_pair_clearance(rotation))
    below = (middle - float(flat_pair_clearance(rotation - step))) / step
    above = (float(flat_pair_clearance(rotation + step)) - middle) / step
    assert_allclose(above - below, 0.0, atol=1e-5)
    assert_allclose(jax.grad(flat_pair_clearance)(rotation), 0.0, atol=1e-5)


def test_clearance_of_flat_coils_has_no_kink_in_a_bend_out_of_their_plane() -> None:
    # Issue 115, part 3: the first coil is given a second harmonic of the height h out of
    # its plane. Turned by a quarter turn about the axis, the coil with -h is the coil
    # with h, so the clearance is even in h and its slope at h = 0 is zero if it has
    # one. The curvature of the clearance in h makes the two slopes over a step differ
    # by the step times that curvature, so they are compared over two steps.
    def clearance(height: float) -> float:
        coil_set = jnp.pad(jnp.asarray(FLAT_PAIR), ((0, 0), (0, 2), (0, 0))).at[0, 4, 2].set(height)
        return float(winding_pack_set_coil_clearance(coil_set, 64, 0.2, 1.5, 0.0, 3, 1.0e-2))

    middle = clearance(0.0)
    kinks = []
    for step in (1.0e-6, 1.0e-7):
        below = (middle - clearance(-step)) / step
        above = (clearance(step) - middle) / step
        kinks.append(above - below)
    # A kink would be the same over both steps: 5.9e-4 before the pieces ended in the
    # planes of the cross-sections half a step away.
    assert_allclose(kinks[0], 0.0, atol=1e-4)
    assert_allclose(kinks[1], 0.0, atol=2e-5)


def test_optimizer_converges_where_the_optimum_is_a_flat_coil_at_a_rotation_of_zero() -> None:
    # Issue 115, part 3: the least distance of the two coaxial coils for a clearance of
    # 0.3 m, with the rotation of the winding packs free and held at zero. The optimum
    # is at a rotation of zero, where the clearance had a kink.
    model = assemble(
        {
            "clearance": lambda distance, turn: flat_pair_clearance(turn, distance),
            "cost": lambda distance: 1.0 * distance,
        }
    )
    free = optimize(
        model,
        "cost",
        {"distance": (0.3, 1.0), "turn": (-0.4, 0.4)},
        start={"distance": 0.7, "turn": 0.2},
        constraints=[at_least("clearance", 0.3)],
    )
    held = optimize(
        model,
        "cost",
        {"distance": (0.3, 1.0)},
        start={"distance": 0.7},
        fixed={"turn": 0.0},
        constraints=[at_least("clearance", 0.3)],
    )
    assert free.converged
    assert held.converged
    assert_allclose(free.values["distance"], held.values["distance"], rtol=1e-6)
    assert_allclose(free.values["turn"], 0.0, atol=1e-4)
    assert_allclose(
        flat_pair_clearance(free.values["turn"], free.values["distance"]), 0.3, rtol=1e-6
    )


TWISTING_FINE_COUNT = 2**15


def twisting_frame(point_count: int) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """A winding pack on a circle of radius 1 m that is turned by 0.3 sin(3 phi) rad.

    Returns the rotation, in rad, and the centre, the normal and the binormal of each
    cross-section. The frame turns about the tangent by up to 0.9 rad per m.
    """
    rotation = 0.3 * np.sin(3.0 * angles(point_count))
    coil = circle(1.0)
    return (
        rotation,
        np.asarray(curve_position(coil, point_count)),
        np.asarray(winding_pack_normal(coil, point_count, rotation)),
        np.asarray(winding_pack_binormal(coil, point_count, rotation)),
    )


def gap_to_the_twisting_pack(point: FloatArray, width: float, height: float) -> float:
    """Smallest distance from a point to 32,768 cross-sections of the winding pack."""
    _, centre, normal, binormal = twisting_frame(TWISTING_FINE_COUNT)
    separation = point - centre
    across_normal = np.sum(separation * normal, axis=-1)
    across_binormal = np.sum(separation * binormal, axis=-1)
    along_squared = np.sum(separation**2, axis=-1) - across_normal**2 - across_binormal**2
    distance = np.sqrt(
        np.maximum(along_squared, 0.0)
        + np.maximum(np.abs(across_normal) - 0.5 * width, 0.0) ** 2
        + np.maximum(np.abs(across_binormal) - 0.5 * height, 0.0) ** 2
    )
    return float(np.min(distance))


@pytest.mark.parametrize(("width", "height"), [(0.6, 0.3), (0.3, 0.2)])
@pytest.mark.parametrize("point_count", [128, 512, 2048])
def test_gap_to_a_twisting_winding_pack_is_too_small_by_the_stated_bound_at_most(
    width: float, height: float, point_count: int
) -> None:
    # Issue 115, part 4. Points 0.02 m above the four corners of the winding pack, about
    # where the first piece ends on the outside of the bend, are compared with the
    # winding pack itself. The docstring bounds the gap from below: too small by up to
    # |omega| ds / 4 times the longer side, for the twist, and by
    # (ds^2 kappa / 8) (1 + kappa D)^2, for the bend, with omega = 0.9 rad/m.
    rotation, _, normal, binormal = twisting_frame(point_count)
    spacing = 2.0 * math.pi / point_count
    end = 0.5 * spacing * (1.0 + 0.5 * width)
    too_small = []
    for side in (-1.0, 1.0):
        for face in (-1.0, 1.0):
            point = (
                np.array([1.0, end, 0.0])
                + side * 0.5 * width * normal[0]
                + face * (0.5 * height + 0.02) * binormal[0]
            )
            gap = winding_pack_set_plasma_clearance(
                circle(1.0)[None, :, :],
                point_count,
                width,
                width / height,
                rotation[None, :],
                point[None, :],
                1.0e-9,
            )
            too_small.append(gap_to_the_twisting_pack(point, width, height) - float(gap))
    twist = 0.9 * spacing / 4.0 * max(width, height)
    bend = spacing**2 / 8.0 * (1.0 + 0.5 * math.hypot(width, height)) ** 2
    assert max(too_small) > 0.5 * (twist + bend)
    assert max(too_small) <= twist + bend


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


# Three circular coils of radius 2 m in planes through the z axis, 5 m from it and 120
# degrees apart: the coils of issue 112.
THREE_CIRCLES: FloatArray = np.stack(
    [poloidal_circle(5.0, 2.0, toroidal_angle) for toroidal_angle in angles(3)]
)


@pytest.mark.parametrize(
    "result",
    [
        lambda length: curve_set_coil_distance(THREE_CIRCLES, 64, length),
        lambda length: curve_set_plasma_distance(THREE_CIRCLES, 64, PLASMA_POINTS, length),
        lambda length: winding_pack_set_coil_clearance(THREE_CIRCLES, 64, 0.1, 0.5, 0.3, 3, length),
        lambda length: winding_pack_set_plasma_clearance(
            THREE_CIRCLES, 64, 0.1, 0.5, 0.3, PLASMA_POINTS, length
        ),
    ],
    ids=["coil_distance", "plasma_distance", "coil_clearance", "plasma_clearance"],
)
def test_derivative_in_the_smoothing_length_matches_a_central_difference(
    result: Callable[[ArrayLike], jax.Array],
) -> None:
    # Issue 112. The two functions between coils leave a coil out of the comparison
    # with itself by a value of inf, which has no weight in the smooth minimum and made
    # its derivative with respect to the smoothing length nan. The two to the plasma
    # have no such value, and are held to the same.
    step = 1.0e-4
    central_difference = float(result(0.1 + step) - result(0.1 - step)) / (2.0 * step)
    assert_allclose(jax.grad(result)(0.1), central_difference, rtol=1e-6)
    assert_allclose(jax.jit(jax.grad(result))(0.1), central_difference, rtol=1e-6)


def test_derivative_of_the_distance_in_the_smoothing_length_is_that_of_its_gaps() -> None:
    # The derivative of the smooth minimum of Wrenn's Eq. (3) in its length is
    # (g_smooth - sum(w_k g_k)) / l, with w_k the weight of the gap g_k. The gaps are
    # those of the 64 points of each of the three circles to the 64 tangent segments of
    # each other circle, taken here from the definition of section 12.1.
    gaps = centre_line_gaps(THREE_CIRCLES, 64)
    exponential = np.exp(-(gaps - np.min(gaps)) / 0.1)
    smooth = float(np.min(gaps)) - 0.1 * math.log(float(np.sum(exponential)))
    expected = (smooth - float(np.sum(gaps * exponential) / np.sum(exponential))) / 0.1
    slope = jax.grad(lambda length: curve_set_coil_distance(THREE_CIRCLES, 64, length))(0.1)
    assert_allclose(slope, expected, rtol=1e-10)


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


@pytest.mark.parametrize("point_count", [1, 2])
def test_fewer_than_three_points_give_a_distance_but_no_clearance(point_count: int) -> None:
    # A piece ends in the planes of the cross-sections half a step away, which bound no
    # piece on a coil of one or two points.
    assert np.isfinite(coil_distance(THREE_COILS, point_count))
    assert np.isfinite(plasma_distance(THREE_COILS, point_count))
    assert np.isnan(coil_clearance(THREE_COILS, point_count))
    assert np.isnan(plasma_clearance(THREE_COILS, point_count))


@pytest.mark.parametrize("point_count", [1, 2])
def test_fewer_than_three_points_give_no_clearance_where_the_tangents_agree(
    point_count: int,
) -> None:
    # The circle (2 cos(k phi), 2 sin(k phi), 0) m is run through k times. With k = 2 it
    # has the same tangent at its one point and half a step away, and with k = 4 at its
    # two points and half a step from each: no tangent has turned, and the planes still
    # bound no pieces that stand for the coil.
    harmonic = 2 * point_count
    wound = np.zeros((2 * harmonic + 1, 3))
    wound[2 * harmonic - 1] = [0.0, 2.0, 0.0]
    wound[2 * harmonic] = [2.0, 0.0, 0.0]
    lifted = wound + np.eye(2 * harmonic + 1, 3, k=2)
    pair = np.stack([wound, lifted])
    tangent = series(wound, angles(2 * point_count), 1)
    assert_allclose(tangent[:, 1], 2.0 * harmonic, rtol=1e-12)
    assert_allclose(tangent[:, [0, 2]], 0.0, atol=1e-12)
    assert np.isnan(winding_pack_set_coil_clearance(pair, point_count, 0.1, 1.0, 0.0, 3, 1.0e-3))
    assert np.isnan(
        winding_pack_set_plasma_clearance(
            pair, point_count, 0.1, 1.0, 0.0, [[0.0, 0.0, 0.5]], 1.0e-3
        )
    )
    assert np.isfinite(curve_set_coil_distance(pair, point_count, 1.0e-3))


def test_three_points_on_a_circle_give_a_clearance() -> None:
    # The tangent of a circle turns by 60 degrees in half a step of three points. The
    # point (1.5, 0, 0) faces the cross-section at (2, 0, 0) of a winding pack of 0.3 m
    # along the radius, 2 - 0.15 - 1.5 = 0.35 m from its inner face, and the other two
    # pieces are farther.
    clearance = winding_pack_set_plasma_clearance(
        circle(2.0)[None, :, :], 3, 0.3, 1.5, 0.0, [[1.5, 0.0, 0.0]], 1.0e-9
    )
    assert_allclose(clearance, 0.35, rtol=1e-12)


def test_coil_that_turns_by_a_right_angle_within_half_a_step_gives_nan() -> None:
    # On the ellipse (cos(phi), 2 sin(phi), 0) the tangent is along
    # (-sin(phi), 2 cos(phi), 0). With three points, the tangents at the point
    # phi = 2 pi / 3 and half a step before it, at pi / 3, have the scalar product
    # sin(2 pi / 3) sin(pi / 3) + 4 cos(2 pi / 3) cos(pi / 3) = 3 / 4 - 1 < 0: they are
    # at more than a right angle, and the plane of that cross-section bounds no piece.
    ellipse = np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, 0.0]])
    pair = np.stack([ellipse, ellipse + np.array([[0.0, 0.0, 1.0], [0.0] * 3, [0.0] * 3])])
    assert np.isnan(winding_pack_set_coil_clearance(pair, 3, 0.1, 1.0, 0.0, 3, 1.0e-3))
    assert np.isnan(
        winding_pack_set_plasma_clearance(pair, 3, 0.1, 1.0, 0.0, [[0.0, 0.0, 0.5]], 1.0e-3)
    )
    # With eight points no tangent turns that far, and the distances need no planes.
    assert np.isfinite(winding_pack_set_coil_clearance(pair, 8, 0.1, 1.0, 0.0, 3, 1.0e-3))
    assert np.isfinite(curve_set_coil_distance(pair, 3, 1.0e-3))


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
