"""Tests of the clearances between the coils of a set and from the coils to the plasma.

Each result is the smooth minimum of G. A. Wrenn, NASA Contractor Report 4220 (1989),
Eqs. (3) and (6), over the gaps from sampled points to pieces with a straight
axis, one for each cross-section of a coil, which turn about that axis with the winding
pack, and for the winding packs of two coils also over the lowest gap of the straight
line from each sampled place to the same place of the next cross-section. For the centre
lines of two coils the pieces are the tangent segments, and the straight line from each
point to the next is counted in the same way. Section 12 of
``docs/validation.md`` defines the gap, the pieces and the lines. Its sections 12.2 to
12.4 fix the cases and the tolerances of the tests that cite them, and were committed
before this file and the functions existed. The tests that its sections 12.5, 12.6 and
12.7 name have values and bounds that were written after the functions existed. Section
12.8 has the cases and the tolerances of the tests of the lines, of the slope at a gap
of zero, of a flat coil and of a twisting winding pack, which were written before the
pieces and the lines were built, with what a prototype gave already known, and those of
the tests of the turn of a piece, of the share of a line and of its search, which were
written before those were built. Its part
validation-lines-between-the-points-of-a-centre-line has the cases of the tests of the
lines between the points of a centre line: two closed forms and two bounds that were
written before the function was changed, and the rest with the tests or after them. Its
part validation-a-line-in-the-plane-of-an-end has the cases of the tests of a line that
lies in the plane in which two pieces end, which were written with the change, and its
part validation-the-gap-found-on-a-line-beside-a-piece those of the tests of the gap that
is found on a line beside a piece, which were written after the search that they hold.

Expected values come from closed forms that are stated beside each test, from NumPy
over the points, the pieces and the lines that is written here from the definitions of
that section, from dense samplings of the surface of a winding pack built with
``curve_position``, ``winding_pack_normal`` and ``winding_pack_binormal``, which pull
requests 1 and 3 validated, and from what SIMSOPT printed for the swept winding packs
of the coils of NCSX. None comes from the code under test.

Of the invariants CLAUDE.md lists, symmetry applies and is tested: rotation, translation,
reflection, scaling, reversal of the direction of a coil and the order of the coils. Zero
divergence, linearity in ``coil_current`` and the far-field limit do not apply, because a
clearance is a property of the shape of the coils and no field.
"""

import hashlib
import math
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from bforge import (
    OptimizationResult,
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
from bforge.clearance import (
    _in_frames,
    _line_segment_gaps,
    _lowest_gaps_of_lines,
    _lowest_segment_gap_of_lines,
    _part_between_ends,
    _piece_gaps,
    _smallest_pack_gap,
)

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

    The fields `end_point` and `end_tangent` have the shape (2, N, 3): the point of the
    centre line half a step after each cross-section, with the unit tangent there, and
    then the same half a step before it. The field `turn` has the shape (2, N): the angle
    by which the frame turns about the tangent from each cross-section to the next, in
    rad, and then the angle by which it has turned from the one before.
    """

    centre: FloatArray
    tangent: FloatArray
    normal: FloatArray
    binormal: FloatArray
    end_point: FloatArray
    end_tangent: FloatArray
    turn: FloatArray


def turn_to_the_next(tangent: FloatArray, normal: FloatArray) -> FloatArray:
    """Angle by which a frame turns about the tangent from each cross-section to the next.

    Section 12.1: the normal is carried to the next cross-section by the least turn that
    takes one tangent t to the next t', which is the turn about t x t' by the angle
    between the two, here by the formula of Rodrigues. The result is the angle from the
    carried normal to the next normal about the next tangent, in rad, of shape (N,).
    """
    next_tangent, next_normal = np.roll(tangent, -1, axis=0), np.roll(normal, -1, axis=0)
    axis = np.cross(tangent, next_tangent)
    sine = np.linalg.norm(axis, axis=-1, keepdims=True)
    cosine = np.sum(tangent * next_tangent, axis=-1, keepdims=True)
    unit_axis = axis / np.where(sine > 0.0, sine, 1.0)
    carried = (
        cosine * normal
        + sine * np.cross(unit_axis, normal)
        + (1.0 - cosine) * np.sum(unit_axis * normal, axis=-1, keepdims=True) * unit_axis
    )
    turn: FloatArray = np.arctan2(
        np.sum(np.cross(carried, next_normal) * next_tangent, axis=-1),
        np.sum(carried * next_normal, axis=-1),
    )
    return turn


def pieces_of(
    curve_coefficients: FloatArray, point_count: int, winding_pack_rotation: ArrayLike
) -> Pieces:
    """Pieces of a coil, each with the cross-sections half a step after and before it."""
    parameter = angles(point_count)
    velocity = series(curve_coefficients, parameter, 1)
    ends = [parameter + math.pi / point_count, parameter - math.pi / point_count]
    end_velocity = np.stack([series(curve_coefficients, end, 1) for end in ends])
    tangent = velocity / np.linalg.norm(velocity, axis=-1, keepdims=True)
    normal = np.asarray(winding_pack_normal(curve_coefficients, point_count, winding_pack_rotation))
    to_the_next = turn_to_the_next(tangent, normal)
    return Pieces(
        series(curve_coefficients, parameter, 0),
        tangent,
        normal,
        np.asarray(winding_pack_binormal(curve_coefficients, point_count, winding_pack_rotation)),
        np.stack([series(curve_coefficients, end, 0) for end in ends]),
        end_velocity / np.linalg.norm(end_velocity, axis=-1, keepdims=True),
        np.stack([to_the_next, np.roll(to_the_next, 1)]),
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


def angle_of_the_parabola(
    offsets: tuple[FloatArray, FloatArray, FloatArray],
    steps: tuple[FloatArray, FloatArray, FloatArray],
    pieces: Pieces,
) -> tuple[FloatArray, FloatArray]:
    """Angle of the parabola of each piece at the given places, and its rate along a line.

    Section 12.1. A place with the offsets (w, u, v) in the frame of a piece lies at
    w / mu along it, where mu is the mean of the two ratios of the lengths of the piece at
    (u, v), after and before its cross-section, to those on its centre line, and is
    mu + max(1 / 2 - mu, 0)^2 below one half. The angle there is that of the parabola
    through (-h_-, -Theta_- / 2), (0, 0) and (h_+, Theta_+ / 2), in the form of Lagrange,
    with h the two lengths on the centre line and Theta the two turns of the frame.

    The rate is the derivative of that angle along the straight line through the place
    whose offsets change by ``steps``, per unit of that change, taken by hand: mu is
    linear in u and v, the place changes by (dw - s dmu) / mu, and the parabola by its
    slope times that.
    """
    along, across_normal, across_binormal = offsets
    on_the_centre_line = np.zeros_like(along)
    length_after, length_before = lengths_from_the_centre(pieces)

    def stretch_at(normal_offset: FloatArray, binormal_offset: FloatArray) -> FloatArray:
        """Mean ratio of the two lengths of a piece at the offsets to those on its centre line."""
        longer_after, longer_before = -beyond_the_ends(
            on_the_centre_line, normal_offset, binormal_offset, pieces
        )
        mean: FloatArray = 0.5 * (longer_after / length_after + longer_before / length_before)
        return mean

    stretch = stretch_at(across_normal, across_binormal)
    stretch_rate = stretch_at(across_normal + steps[1], across_binormal + steps[2]) - stretch
    below_one_half = np.maximum(0.5 - stretch, 0.0)
    factor = stretch + below_one_half**2
    place = along / factor
    place_rate = (steps[0] - place * stretch_rate * (1.0 - 2.0 * below_one_half)) / factor
    to_the_next, from_the_last = pieces.turn
    whole_length = length_after + length_before
    rise = 0.5 * to_the_next / (length_after * whole_length)
    fall = 0.5 * from_the_last / (length_before * whole_length)
    angle = rise * place * (place + length_before) - fall * place * (place - length_after)
    angle_rate = (
        rise * (2.0 * place + length_before) - fall * (2.0 * place - length_after)
    ) * place_rate
    return angle, angle_rate


def turn_at(
    offsets: tuple[FloatArray, FloatArray, FloatArray], pieces: Pieces
) -> tuple[FloatArray, FloatArray]:
    """Cosine and sine of the angle by which each piece is turned at the given places.

    Section 12.1: the rational cosine and sine of half the angle of the parabola.
    """
    no_step = np.zeros_like(offsets[0])
    angle, _ = angle_of_the_parabola(offsets, (no_step, no_step, no_step), pieces)
    half = 0.5 * angle
    return (1.0 - half**2) / (1.0 + half**2), 2.0 * half / (1.0 + half**2)


def gaps_in_frames(
    offsets: tuple[FloatArray, FloatArray, FloatArray],
    pieces: Pieces,
    half_width: float,
    half_height: float,
) -> FloatArray:
    """Gap of places, given by their offsets in the frame of each piece: section 12.1."""
    along = offsets[0]
    cosine, sine = turn_at(offsets, pieces)
    across_normal = cosine * offsets[1] + sine * offsets[2]
    across_binormal = cosine * offsets[2] - sine * offsets[1]
    # The nearest place of the turned cross-section, in the frame that is not turned.
    held_normal = np.clip(across_normal, -half_width, half_width)
    held_binormal = np.clip(across_binormal, -half_height, half_height)
    beyond_after, beyond_before = beyond_the_ends(
        along,
        cosine * held_normal - sine * held_binormal,
        cosine * held_binormal + sine * held_normal,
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
    plane of the cross-section, is least, with the cross-section turned as it is in the
    middle of that part of the line, and with the line taken as the straight line that
    touches its path in the frame that turns with the piece: in the middle it has the
    velocity of the line across the piece and, since the frame turns along the line by
    the rate of the angle 2 atan(alpha / 2) of the rational cosine and sine, that of a
    turn about the axis against it. That distance is convex along the straight line and
    made of straight parts and of the distances to the four corners, so it is least at
    an end of the part, where the line crosses an axis of the cross-section or the line
    of one of its sides, where two sides are equally far, or at the foot of a corner.
    Every such place is tried here. The code under test finds the place otherwise, from
    the side of the line on which the centre lies, and takes the rate of the angle by
    `jax.jvp` where it is taken by hand here.
    """
    first, last = in_frames(start, pieces), in_frames(end, pieces)
    low, high = part_between_the_ends(first, last, pieces)
    middle = 0.5 * (low + high)
    steps = (last[0] - first[0], last[1] - first[1], last[2] - first[2])
    at_the_middle = (
        first[0] + middle * steps[0],
        first[1] + middle * steps[1],
        first[2] + middle * steps[2],
    )
    angle, angle_rate = angle_of_the_parabola(at_the_middle, steps, pieces)
    half = 0.5 * angle
    cosine, sine = (1.0 - half**2) / (1.0 + half**2), 2.0 * half / (1.0 + half**2)
    turn_rate = angle_rate / (1.0 + half**2)
    middle_normal = cosine * at_the_middle[1] + sine * at_the_middle[2]
    middle_binormal = cosine * at_the_middle[2] - sine * at_the_middle[1]
    step_normal = cosine * steps[1] + sine * steps[2] + turn_rate * middle_binormal
    step_binormal = cosine * steps[2] - sine * steps[1] - turn_rate * middle_normal
    start_normal = middle_normal - middle * step_normal
    start_binormal = middle_binormal - middle * step_binormal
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


def tangent_segments(
    curve_coefficients: FloatArray, point_count: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Centre, unit tangent and half-length of each tangent segment of a centre line."""
    parameter = angles(point_count)
    velocity = series(curve_coefficients, parameter, 1)
    speed = np.linalg.norm(velocity, axis=-1)
    centre: FloatArray = series(curve_coefficients, parameter, 0)
    return centre, velocity / speed[:, None], np.pi * speed / point_count


def gaps_from_segments(
    separation: FloatArray, tangent: FloatArray, half_length: FloatArray
) -> FloatArray:
    """Distance to each tangent segment from the places that are apart from its centre as given.

    The separation has the shape (P, N, 3) for P places and the N segments: section 12.1.
    """
    along = np.einsum("pbi,bi->pb", separation, tangent)
    perpendicular = separation - along[:, :, None] * tangent[None, :, :]
    excess_along = np.maximum(np.abs(along) - half_length, 0.0)
    gaps: FloatArray = np.sqrt(np.sum(perpendicular**2, axis=-1) + excess_along**2)
    return gaps


def segment_gaps(
    points: FloatArray, curve_coefficients: FloatArray, point_count: int
) -> FloatArray:
    """Distance from each point to each tangent segment of a centre line: section 12.1."""
    centre, tangent, half_length = tangent_segments(curve_coefficients, point_count)
    return gaps_from_segments(points[:, None, :] - centre[None, :, :], tangent, half_length)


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
    # two cross-sections. Bound of section 12.3, which is exact on a circle:
    # (1 / kappa + D) (sec(ds kappa / 2) - 1) = 1.055e-2 m, with D half the diagonal of
    # the cross-section.
    bound = (2.0 + 0.5 * math.hypot(BENT_WIDTH, BENT_HEIGHT)) * (
        1.0 / math.cos(BENT_HALF_STEP) - 1.0
    )
    # Half a unit of the last digit that is printed.
    assert_allclose(bound, 1.055e-2, rtol=4e-4)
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
NO_TURN = [0.0, 0.0, 0.0, 0.0]
STRAIGHT_HALF_SIDES = (jnp.asarray(0.15), jnp.asarray(0.1))


def numbers_of_a_piece(ends: list[float], turn: list[float]) -> tuple[jax.Array, ...]:
    """The numbers of the ends and of the turn of one piece, each of shape (1,)."""
    return tuple(jnp.asarray([number]) for number in (*ends, *turn))


def gap_to_the_straight_piece(
    point: list[float], ends: list[float], turn: list[float] = NO_TURN
) -> float:
    """Gap from a point to the piece, whose cross-section is 0.3 m along y by 0.2 m.

    The ends are given by the three numbers of the plane after the cross-section and
    the three of the plane before it: its distance from the cross-section along the
    centre line, in m, and the change of that distance per m along y and along z. The
    turn is given by four numbers: the change of the place along the piece per m along
    y and along z, in 1/m, and half the angle by which the piece is turned at a place,
    per m along it, in rad/m, with the change of that rate per m, in rad/m^2.
    """
    gap = _piece_gaps(
        _in_frames(jnp.asarray([point]), STRAIGHT_PIECE),
        numbers_of_a_piece(ends, turn),
        STRAIGHT_HALF_SIDES,
    )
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


def turned_about_x(offsets: tuple[float, float], angle: float) -> list[float]:
    """The point at x = 1 m with the given offsets in the frame turned about x by an angle."""
    across_normal, across_binormal = offsets
    return [
        1.0,
        across_normal * math.cos(angle) - across_binormal * math.sin(angle),
        across_normal * math.sin(angle) + across_binormal * math.cos(angle),
    ]


def test_piece_turns_about_its_tangent_along_its_length() -> None:
    # Derived by hand. Half the angle of the turn is t = w (A + B w) at the place w
    # along the piece, and the cosine and the sine of the turn are (1 - t^2) / (1 + t^2)
    # and 2 t / (1 + t^2), which are those of the angle 2 atan(t). With A = 0.05 rad/m
    # the piece is turned by 2 atan(0.05) at w = 1 m and by the opposite angle at
    # w = -1 m: a point at the offsets (0.18, 0.14) m in the turned frame is 0.03 m and
    # 0.04 m beyond the two sides that meet in a corner, 0.05 m from it.
    steady = [0.0, 0.0, 0.05, 0.0]
    angle = 2.0 * math.atan(0.05)
    point = turned_about_x((0.18, 0.14), angle)
    assert_allclose(gap_to_the_straight_piece(point, SQUARE_ENDS, steady), 0.05, rtol=1e-12)
    mirrored = [-1.0, point[1], -point[2]]
    assert_allclose(gap_to_the_straight_piece(mirrored, SQUARE_ENDS, steady), 0.05, rtol=1e-12)
    # A piece that is not turned has the corner 0.009 m farther from the first point.
    unturned = math.hypot(point[1] - 0.15, point[2] - 0.1)
    assert_allclose(gap_to_the_straight_piece(point, SQUARE_ENDS), unturned, rtol=1e-12)
    assert unturned > 0.059
    # With B = 0.01 rad/m^2 half the angle is 0.06 rad at w = 1 m and -0.04 rad at
    # w = -1 m.
    changing = [0.0, 0.0, 0.05, 0.01]
    point = turned_about_x((0.18, 0.14), 2.0 * math.atan(0.06))
    assert_allclose(gap_to_the_straight_piece(point, SQUARE_ENDS, changing), 0.05, rtol=1e-12)
    point = turned_about_x((0.18, 0.14), 2.0 * math.atan(-0.04))
    point[0] = -1.0
    assert_allclose(gap_to_the_straight_piece(point, SQUARE_ENDS, changing), 0.05, rtol=1e-12)


def test_place_along_a_piece_follows_the_length_of_the_piece_at_the_place() -> None:
    # Derived by hand. A piece that is longer by the factor mu = 1 + 0.5 u at the
    # offset u along its normal has the place w / mu along it: the point at w = 1 m and
    # u = 0.2 m, on the normal, is at 1 / 1.1 m, where the piece is turned by
    # a = 2 atan(0.05 / 1.1). Its offsets in the turned frame are 0.2 cos(a) and
    # -0.2 sin(a), so it is 0.2 cos(a) - 0.15 m beyond the side.
    stretched = [0.5, 0.0, 0.05, 0.0]
    angle = 2.0 * math.atan(0.05 / 1.1)
    assert_allclose(
        gap_to_the_straight_piece([1.0, 0.2, 0.0], SQUARE_ENDS, stretched),
        0.2 * math.cos(angle) - 0.15,
        rtol=1e-12,
    )
    # Below one half the factor is mu + (1 / 2 - mu)^2, which stays above one quarter:
    # at u = -1.2 m it is 0.4 + 0.01. The point is then 1.2 cos(a) - 0.15 m beyond one
    # side and 1.2 sin(a) - 0.1 m beyond the other, with a = 2 atan(0.05 / 0.41).
    angle = 2.0 * math.atan(0.05 / 0.41)
    assert_allclose(
        gap_to_the_straight_piece([1.0, -1.2, 0.0], SQUARE_ENDS, stretched),
        math.hypot(1.2 * math.cos(angle) - 0.15, 1.2 * math.sin(angle) - 0.1),
        rtol=1e-12,
    )
    # At u = -3 m, beyond the line on which the piece has no length, mu is -0.5 and the
    # factor 0.5: the place stays finite and has the sign of w.
    angle = 2.0 * math.atan(0.05 / 0.5)
    assert_allclose(
        gap_to_the_straight_piece([1.0, -3.0, 0.0], SQUARE_ENDS, stretched),
        math.hypot(3.0 * math.cos(angle) - 0.15, 3.0 * math.sin(angle) - 0.1),
        rtol=1e-12,
    )


LINE_RADIUS = 0.17
# The direction from the axis of the straight piece, from its normal, in which a place
# 0.17 m from the axis is equally deep below the two sides that meet in the corner at
# (0.15, 0.1) m: 0.17 (cos(x) - sin(x)) = 0.05.
DEEPEST_DIRECTION = math.acos(0.05 / (LINE_RADIUS * math.sqrt(2.0))) - 0.25 * math.pi


def lowest_gap_of_a_line_along_the_turning_piece(first_direction: float) -> float:
    """Lowest gap that is found for a line along a piece that turns, in m.

    The line is parallel to the axis of the straight piece, 0.17 m from it in the given
    direction from the normal of the cross-section, in rad, and runs from 1 m before the
    cross-section to 1 m after it. Half the angle of the turn of the piece is 0.1 rad/m
    times the place along it.
    """
    across = (LINE_RADIUS * math.cos(first_direction), LINE_RADIUS * math.sin(first_direction))
    start = tuple(jnp.asarray([[coordinate]]) for coordinate in (-1.0, *across))
    end = tuple(jnp.asarray([[coordinate]]) for coordinate in (1.0, *across))
    lowest = _lowest_gaps_of_lines(
        (start[0], start[1], start[2]),
        (end[0], end[1], end[2]),
        numbers_of_a_piece(SQUARE_ENDS, [0.0, 0.0, 0.1, 0.0]),
        STRAIGHT_HALF_SIDES,
    )
    return float(lowest[0, 0])


def test_line_along_a_piece_that_turns_a_corner_into_it_has_the_depth_of_its_lowest_place() -> None:
    # Derived by hand. A line along a piece keeps its offsets across the piece, and in
    # the frame that turns with the piece it moves on a circle about the axis, of the
    # radius r = 0.17 m here, against the turn. The corner of the cross-section is
    # hypot(0.15, 0.1) = 0.180 m from the axis, so the line is inside the piece where it
    # passes the corner, and deepest in the direction x of DEEPEST_DIRECTION, by
    # 0.15 - r cos(x) = 7.42e-3 m. The piece is turned by 2 atan(0.1 w) at the place w
    # along it. A line that lies in the direction x in the cross-section itself is
    # deepest there, in the middle of its part between the two ends of the piece, and
    # the search from that middle finds the place to rounding. At its two ends, turned
    # by 0.199 rad, it is 0.019 m outside the piece: a search that took the line as it
    # lies in the frame of the middle, in which it does not move, found an end.
    depth = 0.15 - LINE_RADIUS * math.cos(DEEPEST_DIRECTION)
    assert_allclose(depth, 7.42e-3, rtol=1e-3)
    assert_allclose(
        lowest_gap_of_a_line_along_the_turning_piece(DEEPEST_DIRECTION), -depth, rtol=1e-12
    )
    # A line that lies 2 atan(0.05) = 0.0999 rad beyond that direction is deepest at
    # w = 0.5 m, by the same depth. The search takes its path in the turning frame as
    # the straight line that touches the circle in the middle of the part, which the
    # circle leaves by r (1 - cos(d)) at the angle d from the middle: the place that is
    # found is above the lowest by no more than that at the two places, r d^2 in all,
    # 1.7e-3 m.
    off_the_middle = 2.0 * math.atan(0.05)
    found = lowest_gap_of_a_line_along_the_turning_piece(DEEPEST_DIRECTION + off_the_middle)
    assert -depth - 1.0e-12 <= found <= -depth + LINE_RADIUS * off_the_middle**2
    assert_allclose(LINE_RADIUS * off_the_middle**2, 1.7e-3, rtol=2e-3)


def gap_of_a_line_over_a_corner(towards_the_piece: float) -> tuple[float, float]:
    """Smooth minimum of the gaps of one line over a corner of the straight piece.

    The line lies in the plane of the cross-section, 0.3 m along y by 0.2 m, and runs
    from 0.1 m beyond one side that ends in the corner at (0.15, 0.1) m to 0.1 m
    beyond the other, at 45 degrees to both. Its middle is 0.02 m beyond the corner
    along both, less the given shift of the line towards the piece, in m. Returns the
    result, in m, for the smoothing length at which the exponential of each end is a
    quarter of that of the lowest place, and that smoothing length, in m.
    """
    middle = 0.02 - towards_the_piece
    lowest = math.sqrt(2.0) * middle if middle > 0.0 else middle
    at_an_end = 0.1 - towards_the_piece
    smoothing_length = (at_an_end - lowest) / math.log(4.0)
    # A third place, 5 m from the piece, closes the round of lines: the two lines to it
    # are lowest at their other ends.
    places = jnp.asarray(
        [
            [
                [0.0, 0.25 - towards_the_piece, 0.04 - towards_the_piece],
                [0.0, 0.09 - towards_the_piece, 0.2 - towards_the_piece],
                [0.0, 5.15, 5.1],
            ]
        ]
    )
    pieces = (*STRAIGHT_PIECE, *numbers_of_a_piece(SQUARE_ENDS, NO_TURN))
    result = _smallest_pack_gap(places, pieces, STRAIGHT_HALF_SIDES, smoothing_length)
    return float(result), smoothing_length


def test_line_is_counted_without_a_kink_and_lies_above_its_lowest_place_by_the_bound() -> None:
    # Section 12.1, derived by hand. With X the exponential exp(-g* / l) of the lowest
    # place of a line and E the sum of those of its two ends, the line adds
    # (X - E)^2 / X to the sum of the smooth minimum, which is then X (1 - r + r^2) with
    # r = E / X. That is least at r = 1 / 2, where it is 3 X / 4: the result is
    # g* + l ln(4 / 3). The line passes the corner at g* = 0.02 sqrt(2) m and its ends
    # are 0.1 m beyond the sides, so r = 2 exp(-(0.1 - g*) / l) is one half for
    # l = (0.1 - g*) / ln 4.
    result, smoothing_length = gap_of_a_line_over_a_corner(0.0)
    lowest = 0.02 * math.sqrt(2.0)
    assert_allclose(smoothing_length, (0.1 - lowest) / math.log(4.0), rtol=1e-12)
    assert_allclose(result, lowest + smoothing_length * math.log(4.0 / 3.0), rtol=1e-12)
    # The limit that the docstring states: moved by 0.025 m towards the piece, the line
    # passes 0.005 m below both sides at its middle, with its ends 0.075 m beyond them.
    # The result is positive, 0.0116 m, for a winding pack that the line passes through
    # less deep than l ln(4 / 3) = 0.0166 m.
    result, smoothing_length = gap_of_a_line_over_a_corner(0.025)
    assert_allclose(smoothing_length, 0.08 / math.log(4.0), rtol=1e-12)
    assert_allclose(result, -0.005 + smoothing_length * math.log(4.0 / 3.0), rtol=1e-12)
    assert result > 0.011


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


class StandOff(NamedTuple):
    """Bounds of section 12.1 on a gap to the pieces of a coil.

    A gap is too large by `too_large` at most and too small by `too_small` at most, in
    m, and beside a twisting winding pack it is too large by the factor `beside` at most.
    """

    too_large: float
    too_small: float
    beside: float


def stand_off_bounds(case: PieceCase, fine_count: int) -> StandOff:
    """Bounds of section 12.1 for the coil of a case, from a grid of `fine_count` points.

    The frame turns about the tangent by the derivative of the normal along the
    binormal, per rad of the curve parameter, taken by central differences, and the
    derivative of that rate by central differences again. The bend takes the largest
    curvature with the largest spacing.
    """
    curve, width, height = (
        case.curve_coefficients,
        case.winding_pack_width,
        case.winding_pack_height,
    )
    fine_rotation = case.rotation(angles(fine_count))
    fine_step = 2.0 * np.pi / fine_count
    speed = np.linalg.norm(series(curve, angles(fine_count), 1), axis=-1)
    spacing = 2.0 * np.pi * speed / case.point_count
    curvature = np.asarray(curve_curvature(curve, fine_count))
    normal = np.asarray(winding_pack_normal(curve, fine_count, fine_rotation))
    binormal = np.asarray(winding_pack_binormal(curve, fine_count, fine_rotation))
    normal_rate = (np.roll(normal, -1, axis=0) - np.roll(normal, 1, axis=0)) / (2.0 * fine_step)
    turn_rate = np.sum(normal_rate * binormal, axis=-1)
    turn_change = (np.roll(turn_rate, -1) - np.roll(turn_rate, 1)) / (2.0 * fine_step)
    half_diagonal = 0.5 * math.hypot(width, height)
    largest_curvature = float(np.max(curvature))
    sagitta = float(np.max(spacing**2 * curvature)) / 8.0
    twist = (
        float(np.max(np.abs(turn_change)))
        * (2.0 * math.pi / case.point_count) ** 2
        / 16.0
        * max(width, height)
    )
    outside = (1.0 / largest_curvature + half_diagonal) * (
        1.0 / math.cos(0.5 * float(np.max(spacing)) * largest_curvature) - 1.0
    )
    beside = math.hypot(
        1.0,
        float(np.max(np.abs(turn_rate) / speed))
        * half_diagonal
        / (1.0 - largest_curvature * half_diagonal),
    )
    return StandOff(sagitta + twist, outside + twist, beside)


@pytest.mark.parametrize(
    ("case", "shell_radius"),
    [(TWISTING_CIRCLE, 0.25), (TWISTING_CURVE, 0.15), (TWISTING_CIRCLE, 1.0)],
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
    bounds = stand_off_bounds(case, fine_count)
    sampling = 2.0e-4
    largest = bounds.beside * (to_the_pack + bounds.too_large) + sampling
    assert np.all(to_the_pieces <= largest)
    assert np.max(to_the_pack - to_the_pieces) <= bounds.too_small + sampling
    # The factor is needed: 0.8 m and more from the twisting winding pack on the circle
    # a gap is too large by more than the bend and the twist allow.
    if shell_radius == 1.0:
        assert np.max(to_the_pieces - to_the_pack) > bounds.too_large + sampling


def largest_corner_gaps(case: PieceCase) -> tuple[float, float]:
    """Largest and smallest gap of the corners of the winding pack of a case, in m.

    The corners are those of the pack itself in 16 cross-sections to each step of the
    pieces. They are at no distance from the pack, so their gaps to the pieces are what
    the pieces add and take.
    """
    fine_count = 16 * case.point_count
    gaps = gaps_to_the_pieces(case, corners_of_the_pack(case, fine_count).reshape(-1, 3))
    return float(np.max(gaps)), float(np.min(gaps))


@pytest.mark.parametrize("case", [TWISTING_CIRCLE, TWISTING_CURVE, THIN_PACK])
def test_corners_of_a_twisting_winding_pack_are_off_its_pieces_by_the_bounds_at_most(
    case: PieceCase,
) -> None:
    # Section 12.3, a consistency check: the gaps of the corners of the winding pack
    # itself are within the bounds of section 12.1, which are of the second order in
    # the spacing. A shell about the centre line, as in the test above, does not come
    # near these corners.
    largest, smallest = largest_corner_gaps(case)
    bounds = stand_off_bounds(case, 16 * case.point_count)
    assert largest <= bounds.too_large
    assert smallest >= -bounds.too_small
    # The bounds are not slack: the corners reach beyond half of the first.
    assert largest > 0.5 * bounds.too_large


@pytest.mark.parametrize("case", [TWISTING_CIRCLE, TWISTING_CURVE, THIN_PACK])
def test_corners_of_a_twisting_winding_pack_are_four_times_nearer_with_twice_the_points(
    case: PieceCase,
) -> None:
    # The pieces turn with the winding pack, so the error at a twisting pack is of the
    # second order in the spacing of the points: twice the points bring the corners of
    # the pack four times nearer to the pieces. Pieces that kept the frame of their
    # cross-section left the corners off by |omega| ds / 4 times the longer side, which
    # halves with twice the points.
    largest, _ = largest_corner_gaps(case)
    largest_of_finer, _ = largest_corner_gaps(case._replace(point_count=2 * case.point_count))
    assert_allclose(largest / largest_of_finer, 4.0, rtol=0.1)


def test_corner_of_a_thin_twisting_winding_pack_is_off_its_pieces_by_the_change_of_its_twist() -> (
    None
):
    # Section 12.3, a consistency check, derived by hand. The winding pack of 0.6 m by
    # 0.1 m on a circle of radius 5 m is turned by 0.3 sin(15 phi) rad, and the centroid
    # frame of a plane circle does not turn about the tangent. In the plane midway
    # between two of the 256 cross-sections, at phi_m, both pieces that end there are
    # turned by the mean of the rotations of their two cross-sections, which differs
    # from the rotation of the pack there by
    # delta = 0.3 sin(15 phi_m) (1 - cos(15 pi / 256)):
    # the mean of a sine over two places is the sine midway times the cosine of half
    # their difference. A corner of the pack is then delta times half the longer side
    # beyond the flat face of the pieces, to the first order of delta. The bend adds to
    # it: the pieces are straight, so their centre is R (sec(pi / 256) - 1) outside the
    # centre line in that plane, which lifts the face that is turned towards the axis of
    # the circle off the pack by the sine of the rotation times that. The plane with
    # the largest sum is the one beside phi = pi / 30, where the rotation is largest:
    # 1.515e-3 + 1.11e-4 = 1.626e-3 m. The bar of a piece is also wider across that
    # plane by sec(pi / 256), which moves a corner by 2e-5 m along the radius: 1% in all.
    step = 2.0 * math.pi / 256
    midway = (round(math.pi / 30.0 / step - 0.5) + 0.5) * step
    rotation = 0.3 * math.sin(15.0 * midway)
    off_by_the_twist = rotation * (1.0 - math.cos(15.0 * math.pi / 256)) * 0.3
    off_by_the_bend = 5.0 * (1.0 / math.cos(math.pi / 256) - 1.0) * math.sin(rotation)
    assert_allclose(off_by_the_twist, 1.515e-3, rtol=5e-4)
    assert_allclose(off_by_the_bend, 1.11e-4, rtol=5e-3)
    largest, _ = largest_corner_gaps(THIN_PACK)
    assert_allclose(largest, off_by_the_twist + off_by_the_bend, rtol=1e-2)


def test_bounds_of_the_twisting_winding_pack_on_a_circle_are_those_of_the_table() -> None:
    # The rotation 0.5 sin(4 phi) on a circle of radius 2 m changes by 2 cos(4 phi) per
    # rad of the curve parameter, so by cos(4 phi) rad/m, and that rate by -8 sin(4 phi)
    # per rad squared. The bounds of the table of section 12.3 for 64 points: the bend
    # 2.41e-3 m inside and (2 + D) (sec(pi / 64) - 1) = 2.63e-3 m outside, with D half
    # the diagonal of 0.2 m by 0.3 m, the twist 8 (2 pi / 64)^2 / 16 times the longer
    # side, 1.446e-3 m, and the factor sqrt(1 + (D / (1 - D / 2))^2) = 1.0194 beside the
    # pack, for 1 rad/m.
    bounds = stand_off_bounds(TWISTING_CIRCLE, 4096)
    half_diagonal = 0.5 * math.hypot(0.2, 0.3)
    bend_inside = (2.0 * math.pi * 2.0 / 64) ** 2 * 0.5 / 8.0
    bend_outside = (2.0 + half_diagonal) * (1.0 / math.cos(math.pi / 64) - 1.0)
    twist = 8.0 * (2.0 * math.pi / 64) ** 2 / 16.0 * 0.3
    assert_allclose(bend_inside, 2.41e-3, rtol=2e-3)
    assert_allclose(bend_outside, 2.63e-3, rtol=2e-3)
    assert_allclose(twist, 1.446e-3, rtol=5e-4)
    assert_allclose(bounds.too_large, bend_inside + twist, rtol=1e-4)
    assert_allclose(bounds.too_small, bend_outside + twist, rtol=1e-4)
    assert_allclose(
        bounds.beside, math.hypot(1.0, half_diagonal / (1.0 - 0.5 * half_diagonal)), rtol=1e-5
    )
    assert_allclose(bounds.beside, 1.0194, rtol=1e-4)


# The exact minimum on the same samples: section 12.4 of docs/validation.md.


def centre_line_gaps(coil_set: FloatArray, point_count: int, with_lines: bool = True) -> FloatArray:
    """Every gap that `curve_set_coil_distance` samples on a set of three coils.

    For each coil and each other coil these are the gap from every point to every
    tangent segment, and the lowest gap to a segment of the line from every point to
    the next. Without the lines they are the gaps of the points alone.
    """
    points = [np.asarray(curve_position(curve, point_count)) for curve in coil_set]
    gaps = []
    for first in range(3):
        for second in range(3):
            if first != second:
                gaps.append(segment_gaps(points[first], coil_set[second], point_count).ravel())
                if with_lines:
                    gaps.append(
                        lowest_gaps_of_centre_lines(points[first], coil_set[second], point_count)
                    )
    sampled: FloatArray = np.concatenate(gaps)
    return sampled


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


def winding_pack_gaps(side_point_count: int, with_lines: bool = True) -> FloatArray:
    """Every gap that `winding_pack_set_coil_clearance` samples on the three coils.

    For each coil and each other coil these are the gap from every place to every piece,
    and the lowest gap to a piece of the line from every place to the same place of the
    next cross-section. Without the lines they are the gaps of the places alone.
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
                if with_lines:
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
    assert centre_line_gaps(THREE_COILS, SMALL_POINT_COUNT).size == 3 * 2 * 24 * 25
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
    # Eq. (6) of Wrenn: 0 <= g_min - result <= l ln K, to a rounding of 1e-12 m. Between
    # coils a line enters the sum otherwise than a gap, section 12.1: the result is not
    # above the smallest gap of a point or a place, and above the lowest gap of a line
    # by l ln(4 / 3) at the most.
    results = results_on_three_coils(smoothing_length)
    for result, gaps in results:
        below = float(np.min(gaps)) - result
        assert below <= smoothing_length * math.log(gaps.size) + 1.0e-12
    for index in (1, 3):
        result, gaps = results[index]
        assert result <= float(np.min(gaps)) + 1.0e-12
    without_lines = (
        centre_line_gaps(THREE_COILS, SMALL_POINT_COUNT, with_lines=False),
        winding_pack_gaps(SIDE_POINT_COUNT, with_lines=False),
    )
    for index, of_points in zip((0, 2), without_lines, strict=True):
        between_coils, gaps_and_lines = results[index]
        assert between_coils <= float(np.min(of_points)) + 1.0e-12
        assert (
            between_coils
            <= float(np.min(gaps_and_lines)) + smoothing_length * math.log(4.0 / 3.0) + 1.0e-12
        )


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
    # Between two coils each gap of the centre lines is sampled 4 S times, and so is each
    # line between two points, which lowers the smooth minimum by l ln(4 S). Since issue
    # 128 the distance of the centre lines counts those lines too. The gap of a point
    # differs by no more than the largest difference of the two lengths. The gap of a
    # line has no such bound, because the clearance takes it at one place for each
    # piece: the test allows that difference either way, 1.26 cm, as a consistency
    # check. That is more than the offset, 2.08 and 2.48 mm, which
    # test_clearance_without_sides_of_turned_circles_is_their_distance_less_the_offset
    # holds.
    distance = float(curve_set_coil_distance(THREE_COILS, SMALL_POINT_COUNT, 1.0e-3))
    for side_point_count in (2, 3):
        clearance = float(
            winding_pack_set_coil_clearance(
                THREE_COILS, SMALL_POINT_COUNT, 0.0, 1.0, 0.3, side_point_count, 1.0e-3
            )
        )
        offset = 1.0e-3 * math.log(4 * side_point_count)
        assert abs(clearance - (distance - offset)) <= longest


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


def crossing_circles(
    gap: float, point_count: int, radii: tuple[float, float] = (2.0, 2.0)
) -> FloatArray:
    """Two circles that pass each other at a right angle, at a distance.

    The radii are R1 and R2, both 2 m unless they are given. The first circle lies in
    the plane z = 0 about the origin and the second in the plane y = 0 about
    (R1 + R2 + gap, 0, 0). Their nearest points are (R1, 0, 0) and (R1 + gap, 0, 0),
    where the first runs along y and the second along z. Each circle is turned by half
    a step, so that its nearest point lies midway between two points of its grid.
    """
    first_radius, second_radius = radii
    half_step = math.pi / point_count
    phase = math.pi + half_step
    second = np.array(
        [
            [first_radius + second_radius + gap, 0.0, 0.0],
            [-second_radius * np.sin(phase), 0.0, second_radius * np.cos(phase)],
            [second_radius * np.cos(phase), 0.0, second_radius * np.sin(phase)],
        ]
    )
    coil_set: FloatArray = np.stack([circle(first_radius, phase=half_step), second])
    return coil_set


def offset_to_tangent_segment(gap: float, point_count: int) -> tuple[float, float]:
    """Offsets in x and z from a line of one crossing circle to the nearest tangent segment.

    With R = 2 m and theta = pi / N, the two points of the first circle beside its
    nearest place are (R cos(theta), -+R sin(theta), 0), and the line between them is
    along y at x = R cos(theta) and z = 0. The two points of the second circle beside
    its nearest place are R sin(theta) above and below the plane z = 0. The tangent at
    such a point meets that plane on the x axis, R / cos(theta) from the centre of the
    circle and R tan(theta) from the point, and runs from there along
    (sin(theta), 0, cos(theta)). The tangent segment has the half-length R theta, so it
    stops w = R (tan(theta) - theta) short of the plane, at
    (4 + gap - R / cos(theta) + w sin(theta), 0, w cos(theta)). Farther along the segment
    the distance to the line grows, so this end is its nearest place, and it faces the
    middle of the line.
    """
    half_step = math.pi / point_count
    short = 2.0 * (math.tan(half_step) - half_step)
    offset_x = (
        gap
        + 4.0
        - 2.0 / math.cos(half_step)
        - 2.0 * math.cos(half_step)
        + short * math.sin(half_step)
    )
    return offset_x, short * math.cos(half_step)


def line_to_tangent_segments(gap: float, point_count: int) -> float:
    """Lowest gap of a line of one crossing circle to the tangent segments of the other."""
    return math.hypot(*offset_to_tangent_segment(gap, point_count))


@pytest.mark.parametrize("gap", [0.1, 0.3, 1.0])
def test_distance_of_crossing_centre_lines_is_that_of_a_line_and_a_tangent_segment(
    gap: float,
) -> None:
    # The nearest place of each circle is midway between two of its points, so the points
    # miss it: they are too far by 4.01e-2, 1.56e-2 and 4.80e-3 m, which was the result up
    # to issue 128. The line between the two points passes the place. One line of each
    # circle is lower than its ends, by far more than the smoothing length, and the two
    # have the same lowest gap, so the result is that gap less l ln 2:
    # validation-lines-between-the-points-of-a-centre-line.
    point_count, length = 64, 1.0e-9
    distance = curve_set_coil_distance(crossing_circles(gap, point_count), point_count, length)
    expected = line_to_tangent_segments(gap, point_count) - length * math.log(2.0)
    assert_allclose(distance, expected, rtol=1e-12)
    assert_allclose(distance, gap, rtol=0.0, atol=1.1e-6)


@pytest.mark.parametrize("point_count", [64, 128, 256])
def test_distance_of_centre_lines_that_touch_between_their_points_is_small(
    point_count: int,
) -> None:
    # The two circles of issue 128, which touch midway between two points of each. The
    # points alone gave half their spacing: 0.0981, 0.0491 and 0.0245 m. The lines give
    # the closed form above with a gap of zero. That is, to 1e-4 of itself, the
    # w cos(theta) by which the tangent segments of one circle stop short of the plane
    # of the other, 7.88e-5, 9.86e-6 and 1.23e-6 m, and the result is below it by
    # l ln 2 = 6.9e-7 m: 7.81e-5, 9.16e-6 and 5.4e-7 m. The result is a difference of
    # coordinates of 2 to 4 m, which rounding holds to some 1e-16 m: that is 2e-10 of
    # the smallest of the three.
    length = 1.0e-6
    distance = curve_set_coil_distance(crossing_circles(0.0, point_count), point_count, length)
    expected = line_to_tangent_segments(0.0, point_count) - length * math.log(2.0)
    assert_allclose(distance, expected, rtol=1e-8)
    assert float(distance) < 2.0e-3 * (2.0 * math.pi * 2.0 / point_count)


def line_and_segment(start: ArrayLike, step: ArrayLike, centre: ArrayLike) -> jax.Array:
    """Lowest gap of `_line_segment_gaps` from a line to a segment along x of 1 m either way."""
    return _line_segment_gaps(
        jnp.asarray(start, dtype=jnp.float64),
        jnp.asarray(step, dtype=jnp.float64),
        jnp.asarray(centre, dtype=jnp.float64),
        jnp.asarray([1.0, 0.0, 0.0]),
        jnp.asarray(1.0),
    )


def test_lowest_gap_of_a_line_and_a_segment_that_pass_each_other_is_between_them() -> None:
    # The segment runs along x through the origin, 1 m either way. The line runs from
    # (-0.25, -0.5, 2) along (1, 1, 0), level and 2 m above it. Seen from above the two
    # meet at (0.25, 0): halfway along the line and 0.25 m from the centre of the
    # segment, inside both, so the lowest gap is the 2 m between the levels. With the
    # wrong sign between the two terms of either place, the place on the line is at -1
    # of its length or that on the segment 1.25 m from its centre, outside, and the
    # ends are farther.
    gap = line_and_segment([-0.25, -0.5, 2.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0])
    assert_allclose(gap, 2.0, rtol=1e-15)


@pytest.mark.parametrize("centre", [3.0, -3.0])
def test_lowest_gap_of_a_line_beyond_an_end_of_a_segment_is_from_that_end(centre: float) -> None:
    # The line runs along y from (0, -1, 1) to (0, 1, 1), and the segment along x from
    # 2 m to 4 m, or from -4 m to -2 m. The end of the segment at 2 m, or at -2 m, faces
    # the middle of the line, 2 m away in x and 1 m in z.
    gap = line_and_segment([0.0, -1.0, 1.0], [0.0, 2.0, 0.0], [centre, 0.0, 0.0])
    assert_allclose(gap, math.sqrt(5.0), rtol=1e-15)


def test_lowest_gap_of_a_line_whose_end_is_nearest_is_not_below_the_gap_of_that_end() -> None:
    # The line runs along y from (0.5, 2, 0) to (0.5, 4, 0), and the segment along x from
    # -1 m to 1 m. The nearest place of the line is its first end, which is 2 m from the
    # segment: that is the gap of a point, which the points have. The function leaves
    # the ends of a line out and takes its first end against the nearer end of the
    # segment, hypot(0.5, 2) m, which is not below those 2 m. Taken along the whole of
    # the line, the place nearest to that end of the segment would be 2 m before the
    # line begins, and 0.5 m from it.
    gap = line_and_segment([0.5, 2.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0])
    assert_allclose(gap, math.hypot(0.5, 2.0), rtol=1e-15)
    assert float(gap) >= 2.0


def test_lowest_gap_of_a_line_and_a_segment_that_are_parallel_is_between_their_ends() -> None:
    # Both run along x: the line from 0 to 2 m at the height 1 m, and the segment from
    # 4 m to 6 m at the height zero. The two equations for the place have no single
    # solution. The end of the line at 2 m and the end of the segment at 4 m are
    # nearest: hypot(2, 1) m.
    gap = line_and_segment([0.0, 0.0, 1.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0])
    assert_allclose(gap, math.sqrt(5.0), rtol=1e-15)


def test_lowest_gap_of_a_line_along_the_middle_of_a_segment_is_from_the_ends_of_the_segment() -> (
    None
):
    # Both run along x: the segment from -1 m to 1 m at the height zero, and the line
    # from -0.125 m to 0.125 m at the height 1 m, above its middle. The two are 1 m apart
    # all along the line, at its two ends as well, and that is the gap of a point, which
    # the points have. For parallel lines the function takes the ends of the segment
    # alone: each is hypot(0.875, 1) m from the nearer end of the line, which is not
    # below that 1 m. The two equations for the place have no single solution, and a
    # quotient by zero is returned as zero: taken as a place, that would be the first
    # end of the line against the centre of the segment, hypot(0.125, 1) m apart.
    gap = line_and_segment([-0.125, 0.0, 1.0], [0.25, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert_allclose(gap, math.hypot(0.875, 1.0), rtol=1e-15)
    assert float(gap) >= 1.0


@pytest.mark.parametrize("centre", [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
def test_lowest_gap_of_a_line_that_meets_a_segment_is_zero_with_a_slope_of_zero(
    centre: list[float],
) -> None:
    # The line runs along y from (0, -1, 0) to (0, 1, 0) and meets the segment along x
    # at the origin: in its middle, and at each of its ends. The gap is zero there, and
    # its slope has no finite value, so it is returned as zero and not as nan.
    start, step = jnp.asarray([0.0, -1.0, 0.0]), [0.0, 2.0, 0.0]
    assert_allclose(line_and_segment(start, step, centre), 0.0, atol=1e-300)
    slopes = jax.grad(lambda moved: line_and_segment(moved, step, centre))(start)
    assert_allclose(slopes, np.zeros(3), atol=1e-300)


@pytest.mark.parametrize(("last_height", "slope"), [(-1.0, 1.0), (1.0, -1.0)])
def test_slope_of_the_lowest_gap_of_a_line_between_two_segments_is_through_the_last(
    last_height: float, slope: float
) -> None:
    # The line runs along x from (-0.5, 0, 0) to (0.5, 0, 0). Two segments run along y,
    # 1 m either way, one through (0, 0, 1) and one through (0, 0, -1): each passes the
    # middle of the line at 1 m, so both hold its lowest gap. Raising the line takes it
    # from the lower segment, with a slope of +1, and towards the upper one, with a
    # slope of -1. The slope of the smallest is taken through the last of the segments
    # that hold it: +1 with the lower segment last, and -1 with the upper one last.
    start, end = jnp.asarray([[-0.5, 0.0, 0.0]]), jnp.asarray([[0.5, 0.0, 0.0]])
    segments = (
        jnp.asarray([[0.0, 0.0, -last_height], [0.0, 0.0, last_height]]),
        jnp.asarray([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
        jnp.asarray([1.0, 1.0]),
    )
    upwards = jnp.asarray([0.0, 0.0, 1.0])

    def lowest_gap(raised: jax.Array) -> jax.Array:
        """Lowest gap of the line, raised by a height, to the two segments."""
        moved = raised * upwards
        return _lowest_segment_gap_of_lines(start + moved, end + moved, segments)[0]

    assert_allclose(lowest_gap(jnp.asarray(0.0)), 1.0, rtol=1e-15)
    assert_allclose(jax.grad(lowest_gap)(jnp.asarray(0.0)), slope, rtol=1e-15)


def lowest_gaps_of_centre_lines(
    points: FloatArray, curve_coefficients: FloatArray, point_count: int
) -> FloatArray:
    """Lowest gap of the line from each point to the next, to the tangent segments of a curve.

    Found by a search along each line, and not by the closed form of the package. The
    gap from a place to one segment, by the definition of section 12.1, is the distance
    to a convex set, so along a line it is a convex function of the place. A search by
    thirds therefore finds its smallest value for each segment by itself, and the lowest
    gap of a line is the smallest of those over the segments. The gap to the nearest
    segment has more than one lowest place along several of the 144 lines of the three
    coils of section 12.4, so one search along a line for all the segments at once would
    not do.
    """
    centre, tangent, half_length = tangent_segments(curve_coefficients, point_count)
    steps = np.roll(points, -1, axis=0) - points

    def gaps(fraction: FloatArray) -> FloatArray:
        """Gap from one place of each line, for each segment, to that segment."""
        places = points[:, None, :] + fraction[:, :, None] * steps[:, None, :]
        return gaps_from_segments(places - centre[None, :, :], tangent, half_length)

    lower = np.zeros((len(points), point_count))
    upper = np.ones_like(lower)
    for _ in range(60):
        third = (upper - lower) / 3.0
        is_before = gaps(lower + third) < gaps(upper - third)
        lower, upper = (
            np.where(is_before, lower, lower + third),
            np.where(is_before, upper - third, upper),
        )
    # The interval is 3e-11 of the line by now. A lowest place at an end is taken there.
    found = np.minimum(
        gaps(0.5 * (lower + upper)), np.minimum(gaps(lower * 0.0), gaps(upper * 0.0 + 1.0))
    )
    lowest: FloatArray = np.min(found, axis=1)
    return lowest


def distance_with_lines(
    coil_set: FloatArray, point_count: int, smoothing_length: float
) -> tuple[float, int, float]:
    """The distance from its definition, the number of lines that count, and the lowest gap.

    The definition is that of validation-lines-between-the-points-of-a-centre-line. For
    each coil and each other coil, the gaps g of the points enter the sum of the smooth
    minimum as exp(-g / l), and the line from each point to the next adds
    max(X - E, 0)**2 / X, with X = exp(-g* / l) for its lowest gap g* and E the sum of
    the exponentials of its two ends.
    """
    points = [np.asarray(curve_position(curve, point_count)) for curve in coil_set]
    pairs = [
        (
            segment_gaps(points[first], coil_set[second], point_count),
            lowest_gaps_of_centre_lines(points[first], coil_set[second], point_count),
        )
        for first in range(len(coil_set))
        for second in range(len(coil_set))
        if first != second
    ]
    lowest_gap = min(min(float(gaps.min()), float(lowest.min())) for gaps, lowest in pairs)
    total, counted = 0.0, 0
    for gaps, lowest in pairs:
        of_point = np.exp(-(gaps - lowest_gap) / smoothing_length).sum(axis=1)
        of_ends = of_point + np.roll(of_point, -1)
        of_line = np.exp(-(lowest - lowest_gap) / smoothing_length)
        is_lower = of_line > of_ends
        share = np.where(is_lower, (of_line - of_ends) ** 2 / np.where(is_lower, of_line, 1.0), 0.0)
        total += float(of_point.sum() + share.sum())
        counted += int(np.sum(share > 0.0))
    return lowest_gap - smoothing_length * math.log(total), counted, lowest_gap


@pytest.mark.parametrize(
    ("smoothing_length", "expected_count"), [(1.0e-4, 1), (1.0e-3, 3), (1.0e-2, 0)]
)
def test_distance_is_the_sum_over_points_and_lines_of_its_definition(
    smoothing_length: float, expected_count: int
) -> None:
    # The three coils of section 12.4, whose nearest place is at a point. One line and
    # three lines elsewhere count at the two shorter lengths, and none at the longest,
    # where the result is that of the points alone.
    expected, counted, _ = distance_with_lines(THREE_COILS, SMALL_POINT_COUNT, smoothing_length)
    distance = curve_set_coil_distance(THREE_COILS, SMALL_POINT_COUNT, smoothing_length)
    assert counted == expected_count
    assert_allclose(distance, expected, rtol=1e-13)


@pytest.mark.parametrize("smoothing_length", [1.0e-3, 1.0e-2, 3.0e-2, 0.1])
def test_distance_with_lines_is_within_its_two_bounds(smoothing_length: float) -> None:
    # A line with its two ends adds 3 X / 4 to the sum at the least, where E = X / 2, so
    # the result is at most g* + l ln(4 / 3) for the lowest line. A line adds X at the
    # most, so the K = C (C - 1) N**2 gaps of the points and the C (C - 1) N lines lower
    # the result by l ln(K + C (C - 1) N) at the most below the lowest of them all. The
    # circles pass each other at 0.1 m, where the points are 4.0e-2 m too far, and the
    # lengths go from far below that to above it.
    point_count = 64
    coil_set = crossing_circles(0.1, point_count)
    distance = float(curve_set_coil_distance(coil_set, point_count, smoothing_length))
    lowest_line = line_to_tangent_segments(0.1, point_count)
    assert distance <= lowest_line + smoothing_length * math.log(4.0 / 3.0)
    count = 2 * point_count**2 + 2 * point_count
    assert distance >= lowest_line - smoothing_length * math.log(count)
    expected, _, lowest_gap = distance_with_lines(coil_set, point_count, smoothing_length)
    assert_allclose(lowest_gap, lowest_line, rtol=1e-10)
    assert_allclose(distance, expected, rtol=1e-12)


def test_slopes_of_the_distance_where_a_line_holds_it_are_those_of_the_closed_form() -> None:
    # The crossing circles at 0.1 m with a length of 1e-6 m: the result is the closed
    # form less l ln 2. Moving the second circle along x changes the gap alone, so the
    # slope in the x of its centre is that of hypot(gap + c, d) in the gap, which is the
    # offset in x over the result, and the slope in the length is -ln 2. The slope
    # through a segment that is not one of the two nearest fails both.
    point_count, length = 64, 1.0e-6
    coil_set = jnp.asarray(crossing_circles(0.1, point_count))
    slopes = jax.grad(curve_set_coil_distance, argnums=(0, 2))(coil_set, point_count, length)
    offset_x, _ = offset_to_tangent_segment(0.1, point_count)
    lowest_line = line_to_tangent_segments(0.1, point_count)
    assert_allclose(slopes[0][1, 0, 0], offset_x / lowest_line, rtol=1e-9)
    assert_allclose(slopes[1], -math.log(2.0), rtol=1e-9)


def test_slope_of_the_distance_has_no_jump_where_a_line_begins_to_count() -> None:
    # A line begins to count at the smoothing length at which X = E. Its share is
    # (X - E)**2 / X, which rises from zero with a slope of zero, so the slope of the
    # result in the length is the same just below and just above that length. On the
    # crossing circles at 0.1 m the length is found here by halving, between 0.02 m,
    # where two lines count, and 0.2 m, where none does.
    point_count = 64
    coil_set = crossing_circles(0.1, point_count)
    counts, longer = 0.02, 0.2
    assert distance_with_lines(coil_set, point_count, counts)[1] == 2
    assert distance_with_lines(coil_set, point_count, longer)[1] == 0
    for _ in range(40):
        middle = 0.5 * (counts + longer)
        if distance_with_lines(coil_set, point_count, middle)[1] > 0:
            counts = middle
        else:
            longer = middle
    slope = jax.grad(lambda length: curve_set_coil_distance(coil_set, point_count, length))
    below, above = float(slope(counts * (1.0 - 1.0e-6))), float(slope(longer * (1.0 + 1.0e-6)))
    assert_allclose(below, above, rtol=1e-5)
    # A line counts only where its lowest gap is more than l ln 2 below the mean of the
    # smallest gaps of its ends, which are about hypot(g, ds / 2) from the other circle,
    # less than ds^2 / (8 g) farther than the line: the length is below
    # ds^2 / (8 g ln 2), 0.070 m. Each end is as near to two tangent segments as to one,
    # so that E has four such terms and the length is near
    # (hypot(g, ds / 2) - g) / ln 4 = 0.0290 m. It is 0.0284 m: the 3% were set after that
    # was seen.
    spacing = 2.0 * math.pi * 2.0 / point_count
    assert counts < spacing**2 / (8.0 * 0.1 * math.log(2.0))
    assert_allclose(counts, (math.hypot(0.1, 0.5 * spacing) - 0.1) / math.log(4.0), rtol=0.03)
    # Well below that length the lines hold the result, and the slope is another.
    assert abs(float(slope(0.02)) - above) > 0.1 * abs(above)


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
    # (1 / kappa + D) (sec(ds kappa / 2) - 1) at most.
    too_small = (2.0 + 0.5 * math.hypot(side, side)) * (1.0 / math.cos(half_step) - 1.0)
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


def test_derivative_at_a_point_inside_a_winding_pack_jumps_where_two_sides_are_equally_near() -> (
    None
):
    # The winding pack of the test above: 0.2 m along the normal, which on this circle
    # is the radius, by 0.3 m along z. A point of the cross-section at (2 + a, 0, b) is
    # 0.1 - |a| below the nearer of the two longer sides and 0.15 - |b| below the nearer
    # of the two shorter ones, and its gap is minus the smaller depth. With respect to
    # a, the gap has the slope of |a| where a longer side is the nearest, and none
    # where a shorter one is. The nearest side changes on the line midway between the
    # longer sides, a = 0 with |b| < 0.05, and on the diagonals from the corners,
    # b = a + 0.05 for a and b above zero.
    coil = circle(2.0)[None, :, :]

    def slope_along_the_normal(normal_offset: float, height: float) -> float:
        return float(
            jax.grad(
                lambda offset: winding_pack_set_plasma_clearance(
                    coil,
                    32,
                    0.2,
                    2.0 / 3.0,
                    0.0,
                    jnp.stack([2.0 + offset, 0.0, height])[None],
                    1e-9,
                )
            )(jnp.asarray(normal_offset))
        )

    # Midway between the longer sides.
    assert_allclose(slope_along_the_normal(-1.0e-3, 0.02), -1.0, rtol=1e-9)
    assert_allclose(slope_along_the_normal(1.0e-3, 0.02), 1.0, rtol=1e-9)
    # On the diagonal from the corner at (2.1, 0, 0.15) m, at a = 0.06 m and b = 0.11 m.
    assert_allclose(slope_along_the_normal(0.059, 0.11), 0.0, atol=1e-9)
    assert_allclose(slope_along_the_normal(0.061, 0.11), 1.0, rtol=1e-9)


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
    steps before that of the second: at 0.5 it is midway between two points.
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


@pytest.mark.parametrize("gap", [0.1, 0.3])
@pytest.mark.parametrize("side_point_count", [2, 3])
def test_clearance_without_sides_of_turned_circles_is_their_distance_less_the_offset(
    gap: float, side_point_count: int
) -> None:
    # Two circles of radius 2 m that pass each other at a right angle at the gap, with 64
    # points on each. Each is turned so that its nearest place lies 0.3 of a step from
    # one of its points, and one line of each then holds the smallest gap: 0.29 and 0.27
    # of its length from one of its ends, and 0.062 and 0.068 m from the middle of a
    # tangent segment of the other circle, which reaches 0.098 m either way. The points
    # are 15 and 4.6 mm farther. That part of the tangent is in the piece as well, so the
    # lowest gap of the
    # line to the pieces is the same, and neither line is in a plane in which two pieces
    # end. With a width of zero every place of a cross-section is its centre, so each of
    # the two lines is in the clearance 4 S times, and with a length of 1e-9 m nothing
    # else counts: the clearance is the distance less l ln(4 S), 2.08e-9 m for two
    # places on a side and 2.48e-9 m for three. The distance is that of its definition,
    # in NumPy, and the places and the gaps above are those of a scan along the two
    # lines.
    point_count, length = 64, 1.0e-9
    coil_set = circles_crossing_at_a_point(point_count, 0.3, 0.3, 0.5 * math.pi)
    coil_set[1, 0, 0] += gap
    distance, line_count, _ = distance_with_lines(coil_set, point_count, length)
    assert line_count == 2
    clearance = winding_pack_set_coil_clearance(
        coil_set, point_count, 0.0, 1.0, 0.3, side_point_count, length
    )
    assert_allclose(clearance, distance - length * math.log(4 * side_point_count), rtol=1e-12)


# A line in the plane of an end: validation-a-line-in-the-plane-of-an-end (issue 152).

# The sixty-four gaps, in m, at which the clearance without sides was found to change
# with the rotation of the winding pack.
IN_PLANE_GAPS = [0.05 + 0.01 * index for index in range(60)] + [
    0.123456,
    0.2718281828,
    0.31415926,
    0.7071,
]


@pytest.mark.parametrize("radii", [(2.0, 2.0), (3.0, 2.0)])
def test_clearance_without_sides_of_crossing_circles_does_not_change_with_the_rotation(
    radii: tuple[float, float],
) -> None:
    # Two circles that pass each other at a right angle, with 64 points each and each
    # turned by half a step of x = pi / 64, so that the line between the two points
    # beside its nearest place is the chord at R cos(x) from its centre. That chord lies
    # in the plane in which the two pieces of the other circle beside its nearest place
    # end, and they end where their axes meet, R' / cos(x) from the centre of that
    # circle. The lowest gap of the chord of the circle of radius R to the pieces of the
    # circle of radius R' is therefore g + R (1 - cos(x)) - R' (1 / cos(x) - 1). With
    # equal radii both chords have it. With 3 m and 2 m the chord of the smaller circle
    # is lower than that of the larger by 1 m (1 / cos(x) - cos(x)), 2.4 mm, and holds
    # the smallest gap alone. With a width of zero every place of a cross-section is its
    # centre, so each chord is in the clearance 4 S times, and with a length of 1e-9 m
    # nothing else counts: the clearance is the lowest gap less l ln(4 S n), with n the
    # number of chords that have it. A winding pack without sides has no rotation, so the
    # result is the same at every rotation. Up to issue 152 it was l ln 2 higher, or
    # 2.4 mm higher with the two radii, at 5 to 19 of these gaps with each of the three
    # rotations that are not zero, where the place at which the plane cut the chord was
    # made of rounding.
    point_count, side_point_count, length = 64, 2, 1.0e-9
    half_step = math.pi / point_count
    smaller, larger = min(radii), max(radii)
    chord_count = 2 if smaller == larger else 1
    clearance = jax.jit(
        lambda coil_set, rotation: winding_pack_set_coil_clearance(
            coil_set, point_count, 0.0, 1.0, rotation, side_point_count, length
        )
    )
    for gap in IN_PLANE_GAPS:
        lowest_gap = (
            gap + smaller * (1.0 - math.cos(half_step)) - larger * (1.0 / math.cos(half_step) - 1.0)
        )
        expected = lowest_gap - length * math.log(4 * side_point_count * chord_count)
        coil_set = crossing_circles(gap, point_count, radii)
        for rotation in (0.0, 0.3, 1.1, -0.7):
            assert_allclose(clearance(coil_set, rotation), expected, rtol=1e-12)


def end_planes(
    after: tuple[float, float, float], before: tuple[float, float, float]
) -> tuple[jax.Array, ...]:
    """The numbers of the two planes in which one piece ends, as `_part_between_ends` takes them.

    Each plane is the length of the piece from its cross-section to that end, in m, and
    the slopes of that length along the normal and the binormal: the piece ends at
    ``w = h_0 + k_u u + k_v v`` after its cross-section and at ``-w`` of that before it.
    """
    return tuple(jnp.asarray([number]) for number in (*after, *before))


def places(
    along: ArrayLike, across_normal: ArrayLike, across_binormal: ArrayLike
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Ends of lines by their offsets from a piece, in m, as `_part_between_ends` takes them."""
    return jnp.asarray(along), jnp.asarray(across_normal), jnp.asarray(across_binormal)


def test_line_in_the_plane_of_an_end_is_not_cut_where_its_ends_differ_by_rounding() -> None:
    # Two thousand lines in the plane w = 0.1 + 0.3 u - 0.2 v, in which a piece ends after
    # its cross-section. Each end of a line is put in the plane as floating-point numbers
    # can, and then moved off it by up to three epsilons of its w, which is up to six
    # units in its last place. Every line lies on the side of the other plane on which the
    # piece is, so the whole of it is between the two planes, from the fraction 0 to the
    # fraction 1.
    random = np.random.default_rng(152)
    across = random.uniform(-0.5, 0.5, (2, 2, 2000, 1))
    units = random.integers(-3, 4, (2, 2000, 1))
    along = (0.1 + 0.3 * across[:, 0] - 0.2 * across[:, 1]) * (
        1.0 + units * np.finfo(np.float64).eps
    )
    first, last = _part_between_ends(
        places(along[0], across[0, 0], across[0, 1]),
        places(along[1], across[1, 0], across[1, 1]),
        end_planes((0.1, 0.3, -0.2), (0.4, -0.1, 0.25)),
    )
    assert_allclose(first, np.zeros((2000, 1)), atol=0.0)
    assert_allclose(last, np.ones((2000, 1)), rtol=0.0)


@pytest.mark.parametrize(
    ("after", "before", "across", "along", "largest_count"),
    [
        ((1.0, 0.0, 0.0), (1.0e3, 0.0, 0.0), (0.3, 0.2), 1.0, 96),
        ((1.0, 0.5, 0.0), (1.0e3, 0.0, 0.0), (2.0, 0.3), 2.0, 112),
        ((1.0, 0.0, 0.25), (1.0e3, 0.0, 0.0), (0.3, 4.0), 2.0, 112),
        ((1.0e3, 0.0, 0.0), (1.0, 0.0, 0.0), (0.3, 0.2), -1.0, 96),
    ],
)
def test_line_is_in_the_plane_of_an_end_up_to_64_roundings_of_the_terms_of_its_distance(
    after: tuple[float, float, float],
    before: tuple[float, float, float],
    across: tuple[float, float],
    along: float,
    largest_count: int,
) -> None:
    # A line starts in the plane of an end, exactly, and ends k units in the last place
    # of its w beyond it, at the same u and v. The distance beyond the plane changes by
    # those k units. The rule of validation-a-line-in-the-plane-of-an-end takes the
    # change as zero up to 64 rounding errors, each half an epsilon, of
    # |h_0| + |w| + |k_u u| + |k_v v| with the last three of both ends: 32 epsilons of 3,
    # 7, 7 and 3 here, with one epsilon the unit of a w of 1 and two the unit of a w of
    # 2. That is 96, 112, 112 and 96 units. Up to there the plane does not cut the line,
    # which is whole. One unit further it does, at the start of the line, where the line
    # is in the plane: nothing of it is left. The other plane is 1 km away.
    unit = float(np.spacing(abs(along)))
    for count, last_fraction in ((largest_count, 1.0), (largest_count + 1, 0.0)):
        first, last = _part_between_ends(
            places([[along]], [[across[0]]], [[across[1]]]),
            places([[along + math.copysign(count * unit, along)]], [[across[0]]], [[across[1]]]),
            end_planes(after, before),
        )
        assert_allclose(first, np.zeros((1, 1)), atol=0.0)
        assert_allclose(last, np.full((1, 1), last_fraction), rtol=0.0, atol=0.0)


# The gap that is found on a line beside a piece:
# validation-the-gap-found-on-a-line-beside-a-piece (issue 152).

# A straight piece whose two ends lean away from its cross-section beside its side at
# u = 0.15 m: it ends at w = 2 + 0.5 u after the cross-section and at -w = 1.5 + 0.25 u
# before it.
LEANING_ENDS = [2.0, 0.5, 0.0, 1.5, 0.25, 0.0]


def gaps_beside_an_untwisted_piece(
    offsets: tuple[FloatArray, FloatArray, FloatArray], ends: list[float]
) -> tuple[FloatArray, FloatArray]:
    """Gap of places beside the straight piece of 0.3 m by 0.2 m, and their distance across it.

    Section 12.1, for a piece that does not turn and for places that are not between its
    sides. The offsets are those along the piece, along its normal and along its
    binormal, in m. The distance across the piece is that to its cross-section in the
    plane of the cross-section. The gap has, beside it, the part by which the place is
    beyond an end of the piece, with the end taken as it is at the place of the
    cross-section that is nearest to the place.
    """
    along, normal, binormal = offsets
    held_normal, held_binormal = np.clip(normal, -0.15, 0.15), np.clip(binormal, -0.1, 0.1)
    across = np.hypot(normal - held_normal, binormal - held_binormal)
    beyond = np.maximum(
        np.maximum(
            along - (ends[0] + ends[1] * held_normal + ends[2] * held_binormal),
            -along - (ends[3] + ends[4] * held_normal + ends[5] * held_binormal),
        ),
        0.0,
    )
    return np.hypot(across, beyond), across


@pytest.mark.parametrize(("direction", "slope"), [(1.0, 0.25), (-1.0, 0.5)])
def test_gap_found_on_a_line_along_a_piece_has_the_part_beyond_the_end_at_the_nearest_edge(
    direction: float, slope: float
) -> None:
    # By hand. A line runs along the piece with LEANING_ENDS, 0.4 m beside its side at
    # u = 0.15 m, from 3 m before the cross-section to 3 m after it, and back. Between
    # the two planes as they are at the line, at u = 0.55 m, it runs from w = -1.6375 m
    # to w = 2.275 m. Every place of it is 0.4 m from the piece across it, so the search,
    # which looks across the piece, takes the first place of that part: the place in the
    # plane of the end that the line comes from. At the edge nearest to the line the
    # piece ends at w = -1.5375 m and at w = 2.075 m, so that place is 0.25 times 0.4 m,
    # or 0.5 times 0.4 m, beyond the end, and its gap is 0.4 sqrt(1 + k^2) m with the
    # slope k of that plane: 0.4123 m and 0.4472 m. The lowest gap of the line is 0.4 m,
    # at its places beside the piece that are not beyond an end. So the gap that is found
    # is above the lowest gap of the line by 0.4 (sec(beta) - 1) m, with tan(beta) = k.
    beside = 0.4
    found = _lowest_gaps_of_lines(
        places([[-3.0 * direction]], [[0.15 + beside]], [[0.0]]),
        places([[3.0 * direction]], [[0.15 + beside]], [[0.0]]),
        numbers_of_a_piece(LEANING_ENDS, NO_TURN),
        STRAIGHT_HALF_SIDES,
    )
    assert_allclose(found, [[beside * math.hypot(1.0, slope)]], rtol=1e-12)
    along = np.linspace(-3.0, 3.0, 6001)
    gaps, _ = gaps_beside_an_untwisted_piece(
        (along, np.full(6001, 0.15 + beside), np.zeros(6001)), LEANING_ENDS
    )
    assert_allclose(np.min(gaps), beside, rtol=1e-15)


def test_gap_found_on_a_line_beside_a_piece_is_within_the_lean_of_its_ends_of_the_lowest() -> None:
    # Three hundred straight pieces of 0.3 m by 0.2 m that do not turn, each with ends
    # 1 m to 2 m from its cross-section that lean by slopes of up to 0.5 along the normal
    # and along the binormal, and beside each a straight line whose two ends are 0.05 m
    # to 1 m beyond the side at u = 0.15 m, up to 1 m from the axis along the binormal
    # and up to 4 m from the cross-section along the piece. A place of the part of the
    # line between the two planes is beyond the end of the piece, as that end is at the
    # nearest edge, by no more than its distance across the piece times the slope of the
    # plane, k = hypot(k_u, k_v): the plane of an end, taken at the place and taken at
    # that edge, differs by k_u and k_v times the offsets of the place from the edge. So
    # the gap of the place is at most sqrt(1 + k^2) times its distance across. The search
    # takes the place of the part that is nearest across the piece, at the distance d,
    # and no place of the part has a gap below d. The gap found is therefore at least the
    # lowest gap of the part and at most d sqrt(1 + k^2), with k the larger of the slopes
    # of the two planes. The part, its lowest gap and d are taken here from 20,001 places
    # of each line, which are up to 4e-4 m apart: the lowest gap and d of the places are
    # above those of the line by 2e-4 m at the most.
    random = np.random.default_rng(1522)
    fraction = np.linspace(0.0, 1.0, 20001)
    compared = 0
    largest_share = 0.0
    for _ in range(300):
        ends = [
            random.uniform(1.0, 2.0),
            *random.uniform(-0.5, 0.5, 2),
            random.uniform(1.0, 2.0),
            *random.uniform(-0.5, 0.5, 2),
        ]
        first, last = (
            (random.uniform(-4.0, 4.0), 0.15 + random.uniform(0.05, 1.0), random.uniform(-1.0, 1.0))
            for _ in range(2)
        )
        found = float(
            _lowest_gaps_of_lines(
                places(*([[offset]] for offset in first)),
                places(*([[offset]] for offset in last)),
                numbers_of_a_piece(ends, NO_TURN),
                STRAIGHT_HALF_SIDES,
            )[0, 0]
        )
        along, normal, binormal = (
            first[axis] + fraction * (last[axis] - first[axis]) for axis in range(3)
        )
        in_the_part = (along <= ends[0] + ends[1] * normal + ends[2] * binormal) & (
            -along <= ends[3] + ends[4] * normal + ends[5] * binormal
        )
        if np.sum(in_the_part) < 1000:
            continue
        gaps, across = gaps_beside_an_untwisted_piece((along, normal, binormal), ends)
        nearest_across = float(np.min(across[in_the_part]))
        slope = max(math.hypot(ends[1], ends[2]), math.hypot(ends[4], ends[5]))
        assert found >= float(np.min(gaps[in_the_part])) - 2.0e-4
        assert found <= nearest_across * math.hypot(1.0, slope) + 1.0e-12
        compared += 1
        largest_share = max(
            largest_share,
            (found - nearest_across) / (nearest_across * (math.hypot(1.0, slope) - 1.0)),
        )
    # Of the 300 lines, 251 have a part of a twentieth of their length or more, and the
    # gap found on one of them is 0.98 of the way from its distance across to the bound.
    assert compared >= 200
    assert largest_share >= 0.9


@pytest.mark.parametrize("point_count", [64, 128])
@pytest.mark.parametrize("width", [0.0, 0.1, 0.2])
def test_clearance_of_circles_about_one_centre_is_the_gap_found_at_the_ends_of_their_lines(
    point_count: int, width: float
) -> None:
    # Two circles in one plane about one centre, of the radii R = 2 m and R' = 2.6 m,
    # with square winding packs of the width a that do not twist, the outer one turned
    # by half a step x = pi / N. A cross-section of the outer pack then lies in the plane
    # in which two pieces of the inner one end, and a line from one cross-section to the
    # next runs along the piece between them. On the inner face of the outer pack, at
    # r = R' - a / 2 from the centre, that line is the chord at r cos(x), and the piece
    # has its outer side at R + a / 2: the line is d = r cos(x) - R - a / 2 from the piece
    # across it, at every place. The piece ends at (R + a / 2) tan(x) from its
    # cross-section along that side and at (R + a / 2 + d) tan(x) where the line is, so
    # the two ends of the line are d tan(x) beyond its end, and their gap is d sec(x).
    # The search of the line looks across the piece, where every place is as near, to
    # rounding, and takes one of its two ends: the gap found is d sec(x) too, the line
    # is no lower than its ends and adds nothing. Each place of the inner face has that
    # gap to the two pieces that end in its plane: the three places of that side and the
    # corner of each side beside it, five, or all twelve places for a width of zero. With
    # a length of 1e-6 m nothing else counts, so the clearance is d sec(x) - l ln(2 N P)
    # with P = 5 or 12. The lowest gap of the line itself is d, in the middle of the
    # chord: d (sec(x) - 1) lower, which is 7.2e-4, 6.0e-4 and 4.8e-4 m with 64 points
    # for the three widths and 1.8e-4, 1.5e-4 and 1.2e-4 m with 128.
    length, side_point_count = 1.0e-6, 3
    half_step = math.pi / point_count
    across = (2.6 - 0.5 * width) * math.cos(half_step) - 2.0 - 0.5 * width
    place_count = 5 if width > 0.0 else 4 * side_point_count
    clearance = winding_pack_set_coil_clearance(
        np.stack([circle(2.0), circle(2.6, phase=half_step)]),
        point_count,
        width,
        1.0,
        0.0,
        side_point_count,
        length,
    )
    expected = across / math.cos(half_step) - length * math.log(2 * point_count * place_count)
    assert_allclose(clearance, expected, rtol=1e-11)
    above_the_lowest = across * (1.0 / math.cos(half_step) - 1.0)
    in_the_comment = {64: (7.2e-4, 6.0e-4, 4.8e-4), 128: (1.8e-4, 1.5e-4, 1.2e-4)}
    assert_allclose(above_the_lowest, in_the_comment[point_count][round(10.0 * width)], rtol=5e-3)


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


@pytest.mark.parametrize("smoothing_length", [1.0e-9, 1.0e-3])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_clearance_is_that_of_the_deepest_place_of_a_line_through_a_winding_pack(
    seed: int, smoothing_length: float
) -> None:
    # Two circles of radius 2 m with twelve points each, whose centre lines cross
    # anywhere between the points at 30 to 90 degrees, with winding packs that twist.
    # The points are 1 m apart, so that the winding packs pass through each other
    # between the sampled places. The gap of 2001 places on every line is taken here from
    # the definition of section 12.1. The result is above the lowest of them by
    # l ln(4 / 3) at most, and by what the search of a line leaves: the lowest place of a
    # line in a piece is searched on the straight line that touches the path of the line
    # in the frame that turns with the piece, in the middle of the part of the line in
    # that piece, so it can be less deep than the deepest place of the line. The bound of
    # section 12.1 on that is no use as a tolerance here: with lines 1 m long, across
    # pieces that turn by 0.155 rad, it is of the order of the depth itself. As a
    # consistency check, which section 12.8 records, the place found is above the lowest
    # by less than 3e-4 m in these cases, of a depth of 0.1 m. A gap changes by less than twice
    # the distance between two places, for a depth below half the length of a piece, so
    # the result is below the lowest of them by less than twice the spacing of the 2001
    # places, and by l ln K.
    point_count, sample_count = 12, 2001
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
    higher_by_the_search = 3.0e-4
    assert clearance <= on_lines + smoothing_length * math.log(4.0 / 3.0) + higher_by_the_search
    assert clearance >= on_lines - between_samples - smoothing_length * math.log(count)


def test_gradient_through_a_line_matches_a_finite_difference() -> None:
    # The winding packs of the test above with the seed 0, which pass through each
    # other between the sampled places, so that a line holds the result. The derivative
    # of the lowest gap of a line is taken through the one piece in which it is lowest:
    # the gradient and the second derivative along a direction in which both coils
    # move, turn and change their shape are compared with central differences.
    generator = np.random.default_rng(0)
    coil_set = jnp.asarray(
        circles_crossing_at_a_point(
            12, generator.random(), generator.random(), math.radians(generator.uniform(30.0, 90.0))
        )
    )
    rotation = jnp.asarray(
        generator.uniform(-0.5, 0.5, (2, 1))
        + 0.3 * np.sin(angles(12)[None, :] + generator.uniform(0.0, 6.0, (2, 1)))
    )
    direction = jnp.asarray(generator.normal(size=coil_set.shape))
    turning = jnp.asarray(generator.normal(size=rotation.shape))

    def clearance(along: float | jax.Array) -> jax.Array:
        return winding_pack_set_coil_clearance(
            coil_set + along * direction, 12, 0.3, 1.5, rotation + along * turning, 3, 1.0e-3
        )

    slope = jax.grad(clearance)
    assert_allclose(slope(0.0), (clearance(1e-6) - clearance(-1e-6)) / 2e-6, rtol=1e-6)
    assert_allclose(jax.grad(slope)(0.0), (slope(1e-6) - slope(-1e-6)) / 2e-6, rtol=1e-5)
    assert_allclose(jax.jacfwd(clearance)(0.0), slope(0.0), rtol=1e-12)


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


# Two coils of three harmonics that touch between their sampled places: issue 115, part 3.
TOUCHING_FIRST = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
TOUCHING_SECOND = np.array(
    [[0.575, 1.929, 0.522], [0.542, 0.425, -0.955], [-0.096, -1.051, -0.522]]
)


def least_cost_with_a_clearance(lowest_clearance: float) -> OptimizationResult:
    """The second coil, moved and turned to the least cost at which it keeps a clearance.

    The coil is moved by a displacement, in m, and its two harmonics are turned by the
    rotation with the Rodrigues vector (turn_x, turn_y, 0) / 2, dimensionless. The
    cost is a quadratic bowl whose lowest place has a smaller clearance than the bound,
    in m. The winding packs are 0.113 m by 0.108 m, with 24 points on a coil and a
    smoothing length of 0.01 m.
    """

    def clearance(
        shift_x: ArrayLike,
        shift_y: ArrayLike,
        shift_z: ArrayLike,
        turn_x: ArrayLike,
        turn_y: ArrayLike,
    ) -> jax.Array:
        half_turn = 0.5 * jnp.stack([jnp.asarray(turn_x), jnp.asarray(turn_y), jnp.asarray(0.0)])
        harmonics = jnp.asarray(TOUCHING_SECOND[1:])
        turned = harmonics + 2.0 * jnp.cross(
            half_turn, harmonics + jnp.cross(half_turn, harmonics)
        ) / (1.0 + half_turn @ half_turn)
        centre = jnp.asarray(TOUCHING_SECOND[:1]) + jnp.stack(
            [jnp.asarray(shift_x), jnp.asarray(shift_y), jnp.asarray(shift_z)]
        )
        coil_set = jnp.stack([jnp.asarray(TOUCHING_FIRST), jnp.concatenate([centre, turned])])
        return winding_pack_set_coil_clearance(coil_set, 24, 0.113, 1.05, 0.0, 3, 0.01)

    def cost(
        shift_x: ArrayLike,
        shift_y: ArrayLike,
        shift_z: ArrayLike,
        turn_x: ArrayLike,
        turn_y: ArrayLike,
    ) -> jax.Array:
        from_the_lowest = (
            (jnp.asarray(shift_x) - 0.034) ** 2
            + (jnp.asarray(shift_y) - 0.05) ** 2
            + (jnp.asarray(shift_z) - 0.009) ** 2
        )
        turned_from_the_lowest = (jnp.asarray(turn_x) + 0.108) ** 2 + (
            jnp.asarray(turn_y) + 0.231
        ) ** 2
        return 0.5 * from_the_lowest + 0.1 * turned_from_the_lowest

    return optimize(
        assemble({"clearance": clearance, "cost": cost}),
        "cost",
        {
            "shift_x": (-0.8, 0.8),
            "shift_y": (-0.8, 0.8),
            "shift_z": (-0.8, 0.8),
            "turn_x": (-0.6, 0.6),
            "turn_y": (-0.6, 0.6),
        },
        start={"shift_x": -0.12, "shift_y": -0.22, "shift_z": -0.166, "turn_x": 0.0, "turn_y": 0.0},
        constraints=[at_least("clearance", lowest_clearance)],
    )


def test_optimizer_converges_where_a_line_begins_to_count() -> None:
    # Issue 115, part 3, a case of the maintainer. On the way to the optimum a line
    # between two cross-sections begins to count in the clearance. While a line was
    # added as max(X - E, 0), the clearance had a kink there, at which `optimize`
    # stopped with `converged` false and a multiplier of zero. A line is added as
    # (X - E)^2 / X, without a kink.
    best = least_cost_with_a_clearance(0.016)
    assert best.converged
    assert_allclose(best.values["clearance"], 0.016, rtol=1e-6)
    # The multiplier is the change of the least cost per m by which the bound moves,
    # taken here from the least costs with the bound 0.5 mm higher and lower.
    higher = least_cost_with_a_clearance(0.0165)
    lower = least_cost_with_a_clearance(0.0155)
    assert higher.converged
    assert lower.converged
    per_metre = (higher.values["cost"] - lower.values["cost"]) / 1.0e-3
    assert per_metre > 0.1
    assert_allclose(best.multipliers[0], per_metre, rtol=1e-3)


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
def test_gap_to_a_twisting_winding_pack_is_within_the_stated_bounds(
    width: float, height: float, point_count: int
) -> None:
    # Issue 115, part 4. Points 0.02 m above the four corners of the winding pack, about
    # where the first piece ends on the outside of the bend, are compared with the
    # winding pack itself. The docstring bounds the gap from below: too small by up to
    # |d^2 theta / d phi^2| (2 pi / N)^2 / 16 times the longer side, for the twist, and
    # by (1 / kappa + D) (sec(ds kappa / 2) - 1), for the bend. The rotation
    # 0.3 sin(3 phi) changes by up to 0.9 rad per rad, which is omega = 0.9 rad/m on the
    # circle of radius 1 m, and that rate by up to 2.7 rad per rad squared. From above
    # it bounds the gap by the factor sqrt(1 + (omega D / (1 - kappa D))^2) beside the
    # winding pack, with the bend ds^2 kappa / 8 and the twist. The 32,768
    # cross-sections of the pack itself are 1.9e-4 m apart, which leaves its gap too
    # large by 2.5e-7 m at most.
    rotation, _, normal, binormal = twisting_frame(point_count)
    spacing = 2.0 * math.pi / point_count
    end = 0.5 * spacing * (1.0 + 0.5 * width)
    half_diagonal = 0.5 * math.hypot(width, height)
    twist = 2.7 * spacing**2 / 16.0 * max(width, height)
    too_small = (1.0 + half_diagonal) * (1.0 / math.cos(0.5 * spacing) - 1.0) + twist
    too_large = spacing**2 / 8.0 + twist
    beside = math.hypot(1.0, 0.9 * half_diagonal / (1.0 - half_diagonal))
    sampling = 2.5e-7
    for side in (-1.0, 1.0):
        for face in (-1.0, 1.0):
            point = (
                np.array([1.0, end, 0.0])
                + side * 0.5 * width * normal[0]
                + face * (0.5 * height + 0.02) * binormal[0]
            )
            gap = float(
                winding_pack_set_plasma_clearance(
                    circle(1.0)[None, :, :],
                    point_count,
                    width,
                    width / height,
                    rotation[None, :],
                    point[None, :],
                    1.0e-9,
                )
            )
            to_the_pack = gap_to_the_twisting_pack(point, width, height)
            assert gap >= to_the_pack - too_small - sampling
            assert gap <= beside * (to_the_pack + too_large)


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


def test_plasma_clearance_at_a_ratio_of_zero_is_its_limit_from_above_with_its_slopes() -> None:
    # At a ratio of zero the second side of a winding pack has no end. The clearance to
    # the plasma is then the limit as the ratio goes to zero from above, which a ratio of
    # 1e-12 has already: the second side is then 5e10 m from the centre line, far beyond
    # every point of the plasma. The rule on derivatives asks for the slopes from inside
    # at such an edge: those of that ratio, and none with the ratio itself. The review of
    # issue 116 found nan by the sizes on main, and zero for all three after a first fix.
    def clearance(coils: jax.Array, width: jax.Array, ratio: jax.Array) -> jax.Array:
        return winding_pack_set_plasma_clearance(
            coils, SMALL_POINT_COUNT, width, ratio, 0.2, PLASMA_POINTS, 1.0e-2
        )

    coils, width = jnp.asarray(THREE_COILS), jnp.asarray(WINDING_PACK_WIDTH)
    at_zero = (coils, width, jnp.asarray(0.0))
    inside = (coils, width, jnp.asarray(1.0e-12))

    assert_allclose(clearance(*at_zero), clearance(*inside), rtol=1e-14)
    for mode in (jax.jacfwd, jax.jacrev):
        by_coils, by_width, by_ratio = mode(clearance, argnums=(0, 1, 2))(*at_zero)
        limit_by_coils, limit_by_width, _ = mode(clearance, argnums=(0, 1, 2))(*inside)
        assert_allclose(by_coils, limit_by_coils, rtol=1e-12, atol=1e-14)
        assert_allclose(by_width, limit_by_width, rtol=1e-12)
        assert_allclose(by_ratio, 0.0, atol=0.0)
        # The slope with the width is not zero: a wider pack is nearer to the plasma.
        assert float(by_width) < -0.1


# The two coils of point 1 of issue 134, with eight points each.
KINKED_CURVE: FloatArray = np.array(
    [[0.1, 0.2, 0.0], [0.0, 1.0, 0.1], [1.3, 0.0, 0.2], [0.05, 0.1, 0.15], [0.1, -0.05, 0.1]]
)
KINKED_COILS: FloatArray = np.stack(
    [
        KINKED_CURVE,
        KINKED_CURVE
        + np.array(
            [[0.0, 0.0, 0.9], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.03, 0.0]]
        ),
    ]
)


def slope_from_above(result: Callable[[float], jax.Array]) -> float:
    """Slope of a result at zero from above, from its values at 0, 1e-7 and 1e-6.

    The difference quotient with the step h is the slope plus a term in h, to the
    leading order, so ten times the quotient of 1e-7 less that of 1e-6, over nine, is
    the slope without that term.
    """
    at_zero = float(result(0.0))
    coarse = (float(result(1.0e-6)) - at_zero) / 1.0e-6
    fine = (float(result(1.0e-7)) - at_zero) / 1.0e-7
    return (10.0 * fine - coarse) / 9.0


@pytest.mark.parametrize(
    ("smoothing_length", "in_the_issue"), [(1.0e-3, -0.425988), (1.0e-2, -0.431877)]
)
def test_slope_of_the_coil_clearance_in_the_width_at_zero_is_the_slope_from_above(
    smoothing_length: float, in_the_issue: float
) -> None:
    # Point 1 of issue 134. A width of zero is an edge of the domain, at which the
    # clearance is finite, so its derivative in the width is the slope from inside, which
    # is from above. Up to that issue it was the mean of the slopes on the two sides of
    # zero, -0.425516 and -0.438478 here, where the slopes from below are -0.425044 and
    # -0.445080: the place of a piece that is nearest to a point is held between two
    # bounds, which are equal at a width of zero. The slope from above is taken here from
    # difference quotients, and the issue has it to six digits.
    def clearance(width: float) -> jax.Array:
        return winding_pack_set_coil_clearance(
            KINKED_COILS, 8, width, 1.5, 0.2, 2, smoothing_length
        )

    expected = slope_from_above(clearance)
    assert_allclose(expected, in_the_issue, rtol=2e-6)
    assert_allclose(jax.grad(clearance)(0.0), expected, rtol=1e-6)
    assert_allclose(jax.jacfwd(clearance)(0.0), expected, rtol=1e-6)
    # A winding pack without a width has no other side either, whatever the ratio of the
    # two is: the clearance at a width of zero does not change with the ratio.
    for ratio in (1.0e-30, 1.0e30):
        assert_allclose(
            winding_pack_set_coil_clearance(KINKED_COILS, 8, 0.0, ratio, 0.2, 2, smoothing_length),
            clearance(0.0),
            rtol=1e-12,
        )


def test_slope_of_the_plasma_clearance_in_the_width_at_zero_is_the_slope_from_above() -> None:
    # Point 3 of issue 134: the docstring says which derivative a width of zero has. The
    # clearance to the plasma takes the gap to the same pieces as the clearance between
    # coils, and had the same mean of two slopes at a width of zero. The coil is the first
    # of point 1 and the points of the plasma are the eight points of the second, with a
    # smoothing length of 1e-2 m. The slope from above, taken from difference quotients,
    # is -0.444697 and the one from below -0.451407. Up to that issue -0.448052 was
    # returned, their mean.
    plasma = np.asarray(curve_position(KINKED_COILS[1], 8))

    def clearance(width: float) -> jax.Array:
        return winding_pack_set_plasma_clearance(
            KINKED_COILS[:1], 8, width, 1.5, 0.2, plasma, 1.0e-2
        )

    expected = slope_from_above(clearance)
    from_below = -slope_from_above(lambda width: clearance(-width))
    assert_allclose([expected, from_below], [-0.444697, -0.451407], rtol=2e-6)
    assert_allclose(jax.grad(clearance)(0.0), expected, rtol=1e-6)
    assert_allclose(jax.jacfwd(clearance)(0.0), expected, rtol=1e-6)


@pytest.mark.parametrize(("width", "ratio"), [(0.0, 1.5), (-0.06, 1.5), (0.06, -1.5)])
def test_slope_of_the_coil_clearance_with_the_coils_at_sides_that_are_not_positive(
    width: float, ratio: float
) -> None:
    # A width of zero puts every place at the centre of its cross-section, and a negative
    # side has no meaning, but the clearance is a number at each and changes with the
    # coils as a central difference says. A guard that held the places for such sides
    # left the value as it was and made this slope wrong: the review of issue 116.
    coils = jnp.asarray(np.stack([poloidal_circle(3.0, 1.0, angle) for angle in (0.3, 1.1, 2.0)]))
    change = jnp.asarray(np.random.default_rng(0).standard_normal(coils.shape))

    def clearance(coil_set_coefficients: jax.Array) -> jax.Array:
        return winding_pack_set_coil_clearance(coil_set_coefficients, 8, width, ratio, 0.2, 3, 0.05)

    step = 1.0e-6
    central_difference = (clearance(coils + step * change) - clearance(coils - step * change)) / (
        2.0 * step
    )
    _, slope = jax.jvp(clearance, (coils,), (change,))
    gradient = jax.grad(clearance)(coils)

    assert np.isfinite(clearance(coils))
    assert_allclose(slope, central_difference, rtol=1e-6)
    assert_allclose(jnp.sum(gradient * change), central_difference, rtol=1e-6)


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
    # each other circle, taken here from the definition of section 12.1. No line between
    # two points is lower than its ends by l ln 2 here, with l = 0.1 m, so none counts.
    gaps = centre_line_gaps(THREE_CIRCLES, 64, with_lines=False)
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


def test_derivatives_of_a_result_of_infinity_are_zero_but_in_the_smoothing_length() -> None:
    # The docstring of the clearance between coils: a result of infinity does not change
    # with the coils or the winding packs, and its derivative in the smoothing length is
    # nan or inf. It is nan here.
    def between_coils(coil_set: ArrayLike, width: ArrayLike, length: ArrayLike) -> jax.Array:
        return winding_pack_set_coil_clearance(coil_set, 8, width, 1.0, 0.0, 2, length)

    one_coil = jnp.asarray(THREE_COILS[:1])
    in_the_coil, in_the_width, in_the_length = jax.grad(between_coils, argnums=(0, 1, 2))(
        one_coil, 0.1, 1.0e-3
    )
    assert_allclose(in_the_coil, np.zeros(one_coil.shape), atol=1e-300)
    assert_allclose(in_the_width, 0.0, atol=1e-300)
    assert np.isnan(in_the_length)


# The three ways in which `winding_pack_set_plasma_clearance` has no gap to take: no coil,
# no point on the coils and no point of the plasma. Each is the coil set, the number of
# points on a coil and the points of the plasma.
NO_GAPS = [
    (np.zeros((0, 5, 3)), 8, "the plasma"),
    ("the coils", 0, "the plasma"),
    ("the coils", 8, np.zeros((0, 3))),
]


@pytest.mark.parametrize(("coil_set", "point_count", "plasma"), NO_GAPS)
@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_plasma_clearance_without_a_gap_is_a_constant_infinity(
    differentiate: Callable[..., Callable[..., tuple[jax.Array, ...]]],
    coil_set: FloatArray | str,
    point_count: int,
    plasma: FloatArray | str,
) -> None:
    # Point 2 of issue 134. Without a coil, without a point on the coils or without a
    # point of the plasma there is no gap, which the shapes say, and the result is a
    # constant: its derivatives are zero in every argument, in both modes. Up to that
    # issue some of them were nan or inf, in forward mode and in the smoothing length,
    # as the issue has it: each of the three cases fails in both modes without the change.
    coils = jnp.asarray(THREE_COILS if isinstance(coil_set, str) else coil_set)
    points = jnp.asarray(PLASMA_POINTS if isinstance(plasma, str) else plasma)

    def clearance(*arguments: ArrayLike) -> jax.Array:
        centre_lines, width, ratio, rotation, places, length = arguments
        return winding_pack_set_plasma_clearance(
            centre_lines, point_count, width, ratio, rotation, places, length
        )

    arguments = (coils, 0.1, 1.5, 0.3, points, 1.0e-3)
    assert clearance(*arguments) == jnp.inf
    for derivative in differentiate(clearance, argnums=tuple(range(6)))(*arguments):
        assert_allclose(derivative, np.zeros(np.shape(derivative)), atol=0.0)
    # The constant does not depend on the smoothing length: as the smooth minimum of no
    # gaps the result was nan at a length of zero and minus infinity at a negative one.
    for length in (0.0, -1.0e-3):
        assert clearance(coils, 0.1, 1.5, 0.3, points, length) == jnp.inf


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_plasma_clearance_without_a_gap_leaves_the_derivative_of_the_one_beside_it(
    differentiate: Callable[..., Callable[..., jax.Array]],
) -> None:
    # The case of point 2 of issue 134: one coil of four points and one point of the
    # plasma, with a clearance of 5.14083249 m, beside the clearance of the same coil to
    # no point of the plasma, which is inf, both with the same smoothing length. Up to
    # that issue reverse mode gave nan for the derivative of the first in that length:
    # it passes a zero back through the second, whose own derivative was not finite. The
    # derivative is compared with a central difference.
    coil = np.array(
        [
            [
                [0.19, 0.18, 0.02],
                [-0.01, -0.11, -1.13],
                [1.32, -0.04, 0.23],
                [0.06, 0.0, 0.35],
                [0.19, 0.06, 0.0],
            ]
        ]
    )

    def both(length: jax.Array) -> jax.Array:
        return jnp.stack(
            [
                winding_pack_set_plasma_clearance(coil, 4, 0.06, 1.5, 0.42, plasma, length)
                for plasma in (np.array([[5.45, -3.41, 1.43]]), np.zeros((0, 3)))
            ]
        )

    values = both(jnp.asarray(0.3))
    assert_allclose(values[0], 5.14083249, rtol=1e-9)
    assert values[1] == jnp.inf
    step = 1.0e-5
    central_difference = float(
        both(jnp.asarray(0.3 + step))[0] - both(jnp.asarray(0.3 - step))[0]
    ) / (2.0 * step)
    by_length = differentiate(both)(jnp.asarray(0.3))
    assert_allclose(by_length[0], central_difference, rtol=1e-8)
    assert_allclose(by_length[1], 0.0, atol=0.0)


@pytest.mark.parametrize("side_point_count", [1, 0, -1])
def test_fewer_than_two_places_on_a_side_count_as_one(side_point_count: int) -> None:
    # The docstring: a value below 2 takes the four corners, each once, which is S = 1
    # in the count K. Two places on a side are the same corners, each twice, with every
    # line twice: the sum of the smooth minimum is twice as large and the result lower
    # by l ln 2, whatever the coils are.
    def clearance(count: int) -> float:
        return float(
            winding_pack_set_coil_clearance(
                THREE_COILS, SMALL_POINT_COUNT, 0.1, 1.5, 0.3, count, 1.0e-2
            )
        )

    assert_allclose(clearance(side_point_count) - clearance(2), 1.0e-2 * math.log(2.0), rtol=1e-9)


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
    # the shape (C, N), as `winding_pack_set_peak_field` does, and the error names it
    # since issue 134.
    rotation_error = r"winding_pack_rotation must be a scalar or have a shape that broadcasts to"
    for wrong_rotation in [np.zeros(5), np.zeros((2, 8)), np.zeros((3, 8, 1))]:
        with pytest.raises(ValueError, match=rotation_error):
            winding_pack_set_coil_clearance(THREE_COILS, 8, 0.1, 1.0, wrong_rotation, 2, 1.0e-3)
        with pytest.raises(ValueError, match=rotation_error):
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


# The file simsopt/configs/NCSX.dat of SIMSOPT 1.11.1, unchanged:
# validation/data/README.md has its source and its licence.
NCSX_COILS_FILE = Path(__file__).resolve().parent.parent / "validation" / "data" / "NCSX.dat"
NCSX_COILS_FILE_SHA_256 = "2b857ca137184d0f4b5e7fa271c6cf946cf7fdfa127a19ec302d4f9731db57a7"
# SIMSOPT's `get_ncsx_data` takes the harmonics of the file up to this order.
NCSX_COIL_ORDER = 25
# What validation/simsopt_swept_packs.py printed with SIMSOPT 1.11.1, section 12.8 of
# docs/validation.md: the width of the winding packs, in m, and the smallest distances
# between the swept winding packs of coils 1 and 2 and of coils 2 and 3, in m.
NCSX_WINDING_PACK_WIDTH = 0.037743
NCSX_SWEPT_DISTANCES = (0.126482, 0.115911)
# The bounds of section 12.1 for the same two pairs with 128 points, which
# validation/clearance_lines.py swept prints: on the bend, on the twist and on a line,
# in m, and the factor beside a twisting winding pack.
NCSX_BOUNDS = ((4.16e-3, 1.83e-3, 8.09e-3, 1.1259), (3.88e-3, 6.29e-4, 4.50e-3, 1.0291))


def ncsx_coils() -> FloatArray:
    """Fourier coefficients of the three coils of NCSX, in m, of shape ``(3, 51, 3)``."""
    # A row of the file is a harmonic and holds, for each coil, the coefficients of the
    # sine and of the cosine of x, of y and of z. `curve_position` takes the constant
    # and then the sine and the cosine of each harmonic.
    rows = np.loadtxt(NCSX_COILS_FILE, delimiter=",")[: NCSX_COIL_ORDER + 1]
    harmonics = rows.reshape(NCSX_COIL_ORDER + 1, -1, 3, 2)
    coefficients: FloatArray = np.zeros((harmonics.shape[1], 2 * NCSX_COIL_ORDER + 1, 3))
    coefficients[:, 0] = harmonics[0, :, :, 1]
    coefficients[:, 1::2] = np.moveaxis(harmonics[1:, :, :, 0], 0, 1)
    coefficients[:, 2::2] = np.moveaxis(harmonics[1:, :, :, 1], 0, 1)
    return coefficients


def test_clearances_of_the_coils_of_ncsx_are_those_of_their_swept_winding_packs() -> None:
    # Section 12.8, whose case and tolerance were written before the comparison was
    # run. The winding packs have the ratio 1.5 and the rotation 0.4 sin(3 phi + 1) rad,
    # so that they twist, 5 places on a side and l = a / 1000. With r the distance
    # between the swept winding packs, B, T and L the bounds on the bend, the twist and
    # a line, F the factor beside a twisting winding pack and K = 40 N (N + 1) gaps, the
    # clearance d is within
    # r - B - T - L - l ln K - 1e-4 a <= d <= F r + B + T + L + (a / 4)^2 / (8 r) + 1e-4 a,
    # where (a / 4)^2 / (8 r) is for the places between the five on a side and 1e-4 a
    # for the digits of the printed numbers.
    assert hashlib.sha256(NCSX_COILS_FILE.read_bytes()).hexdigest() == NCSX_COILS_FILE_SHA_256
    coils = ncsx_coils()
    width = NCSX_WINDING_PACK_WIDTH
    smoothing_length = 1.0e-3 * width
    rotation = 0.4 * np.sin(3.0 * angles(128) + 1.0)
    for first, (swept, (bend, twist, line, beside)) in enumerate(
        zip(NCSX_SWEPT_DISTANCES, NCSX_BOUNDS, strict=True)
    ):
        clearance = float(
            winding_pack_set_coil_clearance(
                coils[first : first + 2], 128, width, 1.5, rotation, 5, smoothing_length
            )
        )
        stand_off = bend + twist + line + 1.0e-4 * width
        assert clearance >= swept - stand_off - smoothing_length * math.log(40 * 128 * 129)
        assert clearance <= beside * swept + stand_off + (0.25 * width) ** 2 / (8.0 * swept)
