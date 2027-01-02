"""Tests of the frame of a winding pack and of the field and force of a rectangular conductor.

The model is that of M. Landreman, S. Hurwitz and T. M. Antonsen, arXiv:2310.12087. The
expected values come from sources that are independent of it and are stated beside each
test: the field of a straight bar summed here from that of thin strips, Ampere's law, the
field of a thick circular coil summed from circular loops, the geometric mean distances of
J. C. Maxwell, and a bundle of thin filaments that fills the conductor. None comes from
the code under test.

The comparisons with the bundle of filaments are consistency checks: their tolerances
were set after the results were known, as section 5.2 of ``docs/validation.md`` says.

The bundle of filaments also checks ``curve_self_force_per_length`` of
``bforge.coil_force``, for a circular cross-section on a curve that does not lie in a
plane, independently of the paper that function follows (arXiv:2310.09313). That test is
here because it shares the bundle with the tests of the rectangular conductor.

Of the invariants CLAUDE.md lists, these apply and are tested: linearity in
``coil_current`` (the self-force is quadratic in it), symmetry (rotation, translation,
scaling, reversal of the direction of the curve, and the exchange of the two sides of the
rectangle) and zero divergence, which holds to first order in the curvature, the order of
the model. The far-field limit does not apply: the field is given only inside the
conductor and on its surface.
"""

import math
from collections.abc import Callable
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad

from bforge import (
    MU_0,
    curve_filament_vertices,
    curve_position,
    curve_self_force_per_length,
    curve_tangent,
    filament_magnetic_field,
    loop_magnetic_field,
    tape_bending_strain,
    winding_pack_bend_radius,
    winding_pack_binormal,
    winding_pack_magnetic_field,
    winding_pack_normal,
    winding_pack_peak_field,
    winding_pack_self_force_per_length,
    winding_pack_self_magnetic_field,
)
from bforge.curve import _curve_derivative, _norm, _unit_vectors
from bforge.winding_pack import _across_rounding, _from_centroid, _surface_fractions

FloatArray = NDArray[np.float64]

# A proper rotation: 0.7 rad about z, then 1.1 rad about x.
ROTATION: FloatArray = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
TRANSLATION: FloatArray = np.array([0.4, -1.3, 2.2])

# The non-planar curve of tests/test_coil_force.py: order 2, no symmetry, about 1.6 m by
# 1 m. Its centroid frame twists about the tangent.
GENERAL_CURVE: FloatArray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.6, 0.0, 0.0],
        [0.1, 0.0, 0.25],
        [0.0, 0.05, 0.3],
    ]
)
# An ellipse in a plane, off the origin. Its centroid frame does not twist, also when it
# is turned by a constant angle, so the filaments of a bundle run along its tangent.
ELLIPSE: FloatArray = np.array([[0.3, -0.2, 0.1], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0]])

COIL_CURRENT = 3.0e5
PACK_WIDTH = 0.06
PACK_RATIO = 1.5
PACK_ROTATION = 0.6
# Maxwell's geometric mean distances of a square of side 1 and of a line of length 1
# from themselves, A Treatise on Electricity and Magnetism (1873), Art. 692, examples
# (6) and (5); also E. B. Rosa and F. W. Grover, Bull. Bur. Stand. 8, 1 (1912), pp. 167
# and 169.
SQUARE_MEAN_DISTANCE = 0.44705
LINE_MEAN_DISTANCE = 0.22313


def circle_coefficients(coil_radius: float) -> FloatArray:
    """Coefficients of a circle about the z axis, counter-clockwise seen from +z."""
    return np.array([[0.0, 0.0, 0.0], [0.0, coil_radius, 0.0], [coil_radius, 0.0, 0.0]])


def curve_derivative_on_grid(
    curve_coefficients: FloatArray, point_count: int, derivative_order: int
) -> FloatArray:
    """Differentiate the Fourier series of a curve on the uniform grid of its parameter."""
    row = np.arange(curve_coefficients.shape[0])
    harmonic = (row + 1) // 2
    grid = 2.0 * np.pi * np.arange(point_count) / point_count
    # A cosine is a sine a quarter turn ahead, and so is each derivative.
    phase = harmonic[None, :] * grid[:, None] + 0.5 * np.pi * (derivative_order + (row + 1) % 2)
    derivative: FloatArray = (harmonic**derivative_order * np.sin(phase)) @ curve_coefficients
    return derivative


def curvature_vector(curve_coefficients: FloatArray, point_count: int) -> FloatArray:
    """Derivative of the tangent with respect to the arc length, on the uniform grid."""
    velocity = curve_derivative_on_grid(curve_coefficients, point_count, 1)
    acceleration = curve_derivative_on_grid(curve_coefficients, point_count, 2)
    squared_speed = np.sum(velocity**2, axis=-1, keepdims=True)
    along = np.sum(acceleration * velocity, axis=-1, keepdims=True) / squared_speed
    curvature: FloatArray = (acceleration - along * velocity) / squared_speed
    return curvature


def frame_components(
    vectors: FloatArray | jax.Array,
    curve_coefficients: FloatArray,
    point_count: int,
    point_index: int,
    rotation: float,
) -> FloatArray:
    """Components of vectors along the tangent, the normal and the binormal at one point."""
    frame = np.stack(
        [
            np.asarray(curve_tangent(curve_coefficients, point_count))[point_index],
            np.asarray(winding_pack_normal(curve_coefficients, point_count, rotation))[point_index],
            np.asarray(winding_pack_binormal(curve_coefficients, point_count, rotation))[
                point_index
            ],
        ]
    )
    components: FloatArray = np.asarray(vectors) @ frame.T
    return components


def field_at_offsets(
    curve_coefficients: FloatArray,
    point_count: int,
    point_index: int,
    pack: tuple[float, float, float],
    offsets: FloatArray,
) -> FloatArray:
    """Field of the model at offsets of shape (P, 2) in one cross-section, in T.

    ``pack`` is the width, the ratio and the rotation of the winding pack.
    """
    evaluate: Callable[[jax.Array, jax.Array], jax.Array] = jax.vmap(
        lambda normal_offset, binormal_offset: winding_pack_magnetic_field(
            curve_coefficients, point_count, COIL_CURRENT, *pack, normal_offset, binormal_offset
        )[point_index]
    )
    field: FloatArray = np.asarray(evaluate(jnp.asarray(offsets[:, 0]), jnp.asarray(offsets[:, 1])))
    return field


# A bundle of filaments that fills the conductor.


def rectangle_offsets(
    normal_count: int, binormal_count: int, width: float, ratio: float
) -> FloatArray:
    """Centres of the cells of a grid over a rectangle, as offsets of shape (K, 2) in m."""
    normal = ((np.arange(normal_count) + 0.5) / normal_count - 0.5) * width
    binormal = ((np.arange(binormal_count) + 0.5) / binormal_count - 0.5) * width / ratio
    grid = np.meshgrid(normal, binormal, indexing="ij")
    offsets: FloatArray = np.stack([grid[0].ravel(), grid[1].ravel()], axis=1)
    return offsets


def disc_offsets(filament_count: int, conductor_radius: float) -> FloatArray:
    """Points that share a disc in equal areas, as offsets of shape (K, 2) in m.

    The points are on Fermat's spiral, each turned from the last by the golden angle.
    """
    index = np.arange(filament_count)
    radius = conductor_radius * np.sqrt((index + 0.5) / filament_count)
    angle = index * np.pi * (3.0 - np.sqrt(5.0))
    offsets: FloatArray = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    return offsets


def bundle_vertices(
    curve_coefficients: FloatArray, segment_count: int, rotation: float, offsets: FloatArray
) -> FloatArray:
    """Closed polylines of the filaments of a bundle, of shape (K, S + 1, 3).

    Each filament keeps its offsets along the normal and the binormal of the winding
    pack, as a turn of a wound conductor does.
    """
    centre_line = np.asarray(curve_filament_vertices(curve_coefficients, segment_count))
    normal = np.asarray(winding_pack_normal(curve_coefficients, segment_count, rotation))
    binormal = np.asarray(winding_pack_binormal(curve_coefficients, segment_count, rotation))
    normal = np.concatenate([normal, normal[:1]])
    binormal = np.concatenate([binormal, binormal[:1]])
    vertices: FloatArray = (
        centre_line[None, :, :]
        + offsets[:, 0, None, None] * normal[None, :, :]
        + offsets[:, 1, None, None] * binormal[None, :, :]
    )
    return vertices


def bundle_field_by_filament(position: FloatArray, vertices: FloatArray) -> FloatArray:
    """Field of each filament of a bundle carrying 1 A at each point, of shape (K, P, 3)."""
    one_filament = jax.jit(
        lambda filament_vertices: filament_magnetic_field(position, filament_vertices, 1.0)
    )
    field: FloatArray = np.array([np.asarray(one_filament(filament)) for filament in vertices])
    return field


def bundle_field(
    curve_coefficients: FloatArray,
    segment_count: int,
    vertex_index: int,
    pack: tuple[float, float, float],
    offsets: FloatArray,
    filament_count: int = 16,
) -> FloatArray:
    """Field of a bundle that fills a rectangular conductor, at offsets in one cross-section.

    The bundle has ``filament_count`` filaments along each side, at the centres of the
    cells of a grid. An offset at a corner of four cells is as far as it can be from
    the filaments, and the nearest ones cancel there by symmetry.
    """
    width, ratio, rotation = pack
    vertices = bundle_vertices(
        curve_coefficients,
        segment_count,
        rotation,
        rectangle_offsets(filament_count, filament_count, width, ratio),
    )
    position = bundle_vertices(curve_coefficients, segment_count, rotation, offsets)[
        :, vertex_index, :
    ]
    filament_current = COIL_CURRENT / filament_count**2
    field: FloatArray = filament_current * np.sum(
        bundle_field_by_filament(position, vertices), axis=0
    )
    return field


def bundle_self_force(
    curve_coefficients: FloatArray,
    segment_count: int,
    vertex_indices: list[int],
    offsets: FloatArray,
) -> FloatArray:
    """Force per length of centre line that a bundle of filaments exerts on itself, in N/m.

    Each of the K filaments carries the current COIL_CURRENT / K. The force on a
    filament is that of the field of the others, ``I dr x B``, and the force that a
    filament exerts on itself is left out. The result has one row for each vertex index.
    """
    filament_count = offsets.shape[0]
    vertices = bundle_vertices(curve_coefficients, segment_count, 0.0, offsets)
    position = vertices[:, vertex_indices, :]
    parameter_step = 2.0 * np.pi / segment_count
    open_vertices = vertices[:, :-1, :]
    velocity = (
        (np.roll(open_vertices, -1, axis=1) - np.roll(open_vertices, 1, axis=1))
        / (2.0 * parameter_step)
    )[:, vertex_indices, :]
    by_filament = bundle_field_by_filament(position.reshape(-1, 3), vertices).reshape(
        filament_count, filament_count, len(vertex_indices), 3
    )
    own = np.arange(filament_count)
    by_filament[own, own] = 0.0
    filament_current = COIL_CURRENT / filament_count
    field = filament_current * np.sum(by_filament, axis=0)
    force_per_parameter = filament_current * np.sum(np.cross(velocity, field), axis=0)
    speed = np.linalg.norm(
        curve_derivative_on_grid(curve_coefficients, segment_count, 1)[vertex_indices], axis=-1
    )
    force: FloatArray = force_per_parameter / speed[:, None]
    return force


def extrapolated_bundle_self_force(
    curve_coefficients: FloatArray,
    vertex_indices: list[int],
    coarse_offsets: FloatArray,
    fine_offsets: FloatArray,
) -> FloatArray:
    """Self-force of a bundle in the limit of many filaments, from two bundles, in N/m.

    A bundle of K filaments leaves out the force of each filament on itself. That
    force is of the order of the squared current of one filament, so the sum over the
    filaments falls as 1 / K, apart from a logarithm, and the two bundles are
    extrapolated to 1 / K = 0. The polylines have 1024 segments: a segment must not be
    much longer than the distance between two filaments is across.
    """
    coarse_count, fine_count = coarse_offsets.shape[0], fine_offsets.shape[0]
    coarse = bundle_self_force(curve_coefficients, 1024, vertex_indices, coarse_offsets)
    fine = bundle_self_force(curve_coefficients, 1024, vertex_indices, fine_offsets)
    extrapolated: FloatArray = (fine_count * fine - coarse_count * coarse) / (
        fine_count - coarse_count
    )
    return extrapolated


# The frame of the winding pack.


def test_frame_of_a_circle() -> None:
    # On a circle the centroid is the centre, so the normal points away from the axis,
    # and the binormal, tangent x normal, is -z for a counter-clockwise circle.
    point_count = 12
    circle = circle_coefficients(2.0)
    circle[0] = [0.3, -0.2, 0.1]
    outward = (np.asarray(curve_position(circle, point_count)) - circle[0]) / 2.0
    downward = np.tile([0.0, 0.0, -1.0], (point_count, 1))
    assert_allclose(winding_pack_normal(circle, point_count, 0.0), outward, rtol=1e-13, atol=1e-13)
    assert_allclose(
        winding_pack_binormal(circle, point_count, 0.0), downward, rtol=1e-13, atol=1e-13
    )


def test_rotation_turns_the_normal_towards_minus_the_binormal() -> None:
    # A quarter turn takes the normal to -binormal = +z and the binormal to the normal.
    point_count = 12
    circle = circle_coefficients(2.0)
    outward = np.asarray(curve_position(circle, point_count)) / 2.0
    upward = np.tile([0.0, 0.0, 1.0], (point_count, 1))
    quarter_turn = 0.5 * np.pi
    assert_allclose(
        winding_pack_normal(circle, point_count, quarter_turn), upward, rtol=1e-13, atol=1e-13
    )
    assert_allclose(
        winding_pack_binormal(circle, point_count, quarter_turn), outward, rtol=1e-13, atol=1e-13
    )
    # A general angle, with the components stated: p = cos(alpha) n - sin(alpha) b.
    assert_allclose(
        winding_pack_normal(circle, point_count, 0.3),
        np.cos(0.3) * outward + np.sin(0.3) * upward,
        rtol=1e-13,
        atol=1e-13,
    )


def test_frame_is_orthonormal_and_right_handed() -> None:
    point_count = 40
    rotation = 0.4 + 0.3 * np.sin(2.0 * np.pi * np.arange(point_count) / point_count)
    tangent = np.asarray(curve_tangent(GENERAL_CURVE, point_count))
    normal = np.asarray(winding_pack_normal(GENERAL_CURVE, point_count, rotation))
    binormal = np.asarray(winding_pack_binormal(GENERAL_CURVE, point_count, rotation))
    for first, second, expected in [
        (normal, normal, 1.0),
        (binormal, binormal, 1.0),
        (normal, binormal, 0.0),
        (normal, tangent, 0.0),
        (binormal, tangent, 0.0),
    ]:
        assert_allclose(np.sum(first * second, axis=-1), expected, rtol=1e-13, atol=1e-13)
    assert_allclose(np.cross(tangent, normal), binormal, rtol=1e-13, atol=1e-13)


def test_zero_rotation_normal_points_away_from_the_centroid() -> None:
    # The normal is the part of the vector from the centroid that is perpendicular to
    # the tangent, so it has no part along the binormal and a positive one along itself.
    point_count = 40
    moved_curve = GENERAL_CURVE.copy()
    moved_curve[0] = TRANSLATION
    from_centroid = np.asarray(curve_position(moved_curve, point_count)) - TRANSLATION
    normal = np.asarray(winding_pack_normal(moved_curve, point_count, 0.0))
    binormal = np.asarray(winding_pack_binormal(moved_curve, point_count, 0.0))
    assert np.all(np.sum(from_centroid * normal, axis=-1) > 0.0)
    assert_allclose(np.sum(from_centroid * binormal, axis=-1), 0.0, atol=1e-13)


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


def test_frame_and_field_are_finite_where_the_curve_is_straight() -> None:
    # The curve (cos(phi), sin(phi) + sin(3 phi) / 9, 0) has r'' = 0 at phi = pi / 2,
    # which is point 2 of a grid of 8. The Frenet normal is undefined there. The
    # centroid normal is +y, away from the centroid at the origin, and the tangent is
    # -x, so the binormal, tangent x normal, is -z.
    assert_allclose(
        winding_pack_normal(STRAIGHT_POINT_CURVE, 8, 0.0)[2],
        [0.0, 1.0, 0.0],
        rtol=0.0,
        atol=1e-14,
    )
    assert_allclose(
        winding_pack_binormal(STRAIGHT_POINT_CURVE, 8, 0.0)[2],
        [0.0, 0.0, -1.0],
        rtol=0.0,
        atol=1e-14,
    )

    def field_at_the_straight_point(curve_coefficients: jax.Array) -> jax.Array:
        field = winding_pack_magnetic_field(
            curve_coefficients, 8, COIL_CURRENT, PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 0.01, -0.005
        )
        return jnp.sum(field[2] ** 2)

    def normal_at_the_straight_point(curve_coefficients: jax.Array) -> jax.Array:
        return winding_pack_normal(curve_coefficients, 8, PACK_ROTATION)[2, 1]

    coefficients = jnp.asarray(STRAIGHT_POINT_CURVE)
    for function in (field_at_the_straight_point, normal_at_the_straight_point):
        assert np.isfinite(function(coefficients))
        assert np.all(np.isfinite(jax.grad(function)(coefficients)))


def test_frame_is_nan_where_the_curve_passes_through_its_centroid() -> None:
    # The figure of eight (cos(phi), sin(2 phi), 0) passes through its centroid, the
    # origin, at phi = pi / 2, which is point 1 of a grid of 4. No direction away from
    # the centroid exists there.
    figure_of_eight = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]]
    for function in (winding_pack_normal, winding_pack_binormal):
        frame_vector = np.asarray(function(figure_of_eight, 4, 0.0))
        assert np.all(np.isnan(frame_vector[1]))
        assert np.all(np.isfinite(frame_vector[[0, 2]]))


# A vector that is made of rounding has no direction: item 6 of issue 118.


def curves_along_their_centroid_line(count: int) -> list[FloatArray]:
    """Curves whose tangent at the first point lies along the line from the centroid.

    The rows are the constant, then the sine and the cosine of the orders 1 and 2. At the
    first point the vector from the centroid is the sum of the two cosine rows, and the
    velocity is the first sine row and twice the second. The rows are whole numbers
    chosen so that the velocity is a whole multiple of that vector: the two are parallel
    exactly, and the centre is up to 3000 m from the origin.
    """
    rng = np.random.default_rng(0)
    curves: list[FloatArray] = []
    while len(curves) < count:
        outward = rng.integers(-5, 6, 3)
        if not outward.any():
            continue
        factor = int(rng.integers(1, 4) * rng.choice([-1, 1]))
        sine_2, cosine_2 = rng.integers(-3, 4, 3), rng.integers(-3, 4, 3)
        centre = rng.integers(-3, 4, 3) * int(rng.choice([1, 10, 1000]))
        rows = [centre, factor * outward - 2 * sine_2, outward - cosine_2, sine_2, cosine_2]
        curves.append(np.array(rows, dtype=np.float64))
    return curves


def exact_across(curve: FloatArray) -> tuple[FloatArray, float]:
    """Direction and length of the part of the centroid line across the tangent.

    At the first point of a curve of five rows, in exact arithmetic on the coefficients
    as they are stored: the numerator of the normal of the centroid frame.
    """
    exact = [[Fraction(float(entry)) for entry in row] for row in curve]
    from_centroid = [exact[2][i] + exact[4][i] for i in range(3)]
    velocity = [exact[1][i] + 2 * exact[3][i] for i in range(3)]
    zero = Fraction(0)
    along = sum((from_centroid[i] * velocity[i] for i in range(3)), zero) / sum(
        (rate * rate for rate in velocity), zero
    )
    across = [from_centroid[i] - along * velocity[i] for i in range(3)]
    largest = max(abs(part) for part in across)
    if largest == zero:
        return np.zeros(3), 0.0
    direction = np.array([float(part / largest) for part in across])
    length = float(largest) * float(np.linalg.norm(direction))
    return direction / np.linalg.norm(direction), length


def terms_of_the_position_and_the_velocity(
    row_count: int, point_count: int
) -> tuple[FloatArray, FloatArray]:
    """What multiplies each row of a curve in its position and in its velocity, at each point."""
    order = ((np.arange(row_count) + 1) // 2).astype(np.float64)
    phase = np.outer(2.0 * np.pi * np.arange(point_count) / point_count, order)
    is_sine = np.arange(row_count) % 2 == 1
    terms: FloatArray = np.where(is_sine, np.sin(phase), np.cos(phase))
    rates: FloatArray = order * np.where(is_sine, np.cos(phase), -np.sin(phase))
    return terms, rates


def documented_rounding_of_the_frame(curve: FloatArray, point_count: int) -> FloatArray:
    """The bound of the Notes of `winding_pack_normal`, written out term by term."""
    terms, rates = terms_of_the_position_and_the_velocity(curve.shape[0], point_count)
    position_sum = np.linalg.norm(np.abs(terms) @ np.abs(curve), axis=1)
    velocity_sum = np.linalg.norm(np.abs(rates) @ np.abs(curve), axis=1)
    from_centroid = np.linalg.norm(terms[:, 1:] @ curve[1:], axis=1)
    speed = np.linalg.norm(rates @ curve, axis=1)
    epsilon = float(np.finfo(np.float64).eps)
    bound: FloatArray = (curve.shape[0] + 6) * epsilon * (
        position_sum + from_centroid * velocity_sum / speed
    ) + 8.0 * epsilon * from_centroid
    return bound


def test_rounding_bound_of_the_frame_is_that_of_the_docstring() -> None:
    # GENERAL_CURVE, and the same 1000 m from the origin, where the position has fewer
    # digits and the bound is larger.
    far_curve = GENERAL_CURVE + 1000.0 * np.eye(GENERAL_CURVE.shape[0], 3)
    near_bound = np.asarray(_across_rounding(jnp.asarray(GENERAL_CURVE), 16))[:, 0]
    far_bound = np.asarray(_across_rounding(jnp.asarray(far_curve), 16))[:, 0]

    assert_allclose(near_bound, documented_rounding_of_the_frame(GENERAL_CURVE, 16), rtol=1e-9)
    assert_allclose(far_bound, documented_rounding_of_the_frame(far_curve, 16), rtol=1e-9)
    assert np.all(far_bound > 10.0 * near_bound)


def test_rounding_bound_of_the_frame_is_infinite_where_the_curve_has_no_speed() -> None:
    # A curve of one term is a point: the derivative of its position is zero, it has no
    # tangent, and no vector across one can be told from rounding.
    point = np.zeros((3, 3))
    point[0] = [1.0, 2.0, 3.0]

    bound = np.asarray(_across_rounding(jnp.asarray(point), 8))

    assert bound.shape == (8, 1)
    assert np.all(np.isposinf(bound))
    assert np.all(np.isnan(np.asarray(winding_pack_normal(point, 8, 0.0))))


def test_frame_has_no_direction_where_the_tangent_lies_along_the_line_from_the_centroid() -> None:
    # In exact arithmetic the numerator of the normal is zero at the first point of each
    # of these curves. Rounding leaves a vector of about 1e-16 times the coefficients,
    # whose direction means nothing: issue 118 found it returned for 374 of 399 curves.
    for curve in curves_along_their_centroid_line(200):
        assert exact_across(curve)[1] == 0.0
        assert np.all(np.isnan(np.asarray(winding_pack_normal(curve, 8, 0.0))[0]))
        assert np.all(np.isnan(np.asarray(winding_pack_binormal(curve, 8, PACK_ROTATION))[0]))
        assert np.all(np.isfinite(np.asarray(winding_pack_normal(curve, 8, 0.0))[1]))


@pytest.mark.parametrize("exponent", [-13.0, -12.0, -10.0, -8.0, -4.0])
def test_normal_near_the_line_from_the_centroid_is_right_to_the_rounding_of_its_terms(
    exponent: float,
) -> None:
    # The first sine row is moved across the line from the centroid by 10^exponent, so
    # that the exact numerator has that size. Where it is longer than twice the bound,
    # the computed one is longer than the bound and has a direction, which is off by
    # the bound over what is left of the length at the most.
    rng = np.random.default_rng(3)
    returned = 0
    for curve in curves_along_their_centroid_line(60):
        shift = np.cross(curve[2] + curve[4], rng.integers(-3, 4, 3))
        curve[1] += 10.0**exponent * shift
        expected, length = exact_across(curve)
        bound = float(_across_rounding(jnp.asarray(curve), 8)[0, 0])
        if length <= 2.0 * bound:
            continue
        normal = np.asarray(winding_pack_normal(curve, 8, 0.0))[0]
        assert_allclose(normal, expected, rtol=0.0, atol=bound / (length - bound))
        returned += 1
    # Every exponent has curves beyond the bound, so the comparison is made.
    assert returned >= 10


def test_frame_is_nan_where_its_numerator_is_within_the_bound_of_the_docstring() -> None:
    # Each curve has one point, which is not the first, at which its velocity lies along
    # the line from the centroid: one row is solved for that, and is then moved by 3e-16
    # to 1e-11 of the largest coordinate of the centre, and of 1 m at the least, so that
    # the numerator of the normal there is of the size of its bound, within it for some
    # curves and beyond it for others. The right-hand side is that of the Notes, written
    # out term by term. The left-hand side is the numerator, formed as the frame forms it.
    # Where the frame is nan, so are the strain of a tape and the bend radius of a winding
    # pack, which take the frame with its bound. Just beyond the bound the bend radius is
    # a number, and it is held to its value too, by point 10 of issue 134: the part of
    # the vector from the centroid across the tangent passes within a few of its rounding
    # errors of zero there, so the frame turns about the tangent by half a turn within
    # that distance, and each corner of the winding pack moves on a circle about the
    # centre line far faster than along it. The radius of curvature of its path is then
    # its distance from the centre line, half the diagonal D = hypot(0.005, 0.005 / 1.5)
    # m of the winding pack of 0.01 m with a ratio of 1.5, at each of the four corners.
    # The smooth minimum of values of which four are D and the others are many lengths l
    # above D is D - l ln(4), which is 4.623e-3 m with the length l = 1e-3 m. The bend
    # radius of the curves that are just beyond the bound is compared with it to a
    # relative 1e-2. On the machine that ran it first there were 26 such curves, and it
    # was below that value by a relative 1.3e-3 at the most and above it by 6.2e-6. A
    # bend radius that took the rate of the frame along the curve with ten times the
    # bound would have the rate of a frame that is nan there, which is zero, and another
    # radius: 0.26 m at the first of these curves.
    spinning_corner_radius = math.hypot(0.005, 0.005 / 1.5) - 1.0e-3 * math.log(4.0)
    assert_allclose(spinning_corner_radius, 4.623e-3, rtol=1e-4)
    rng = np.random.default_rng(118)
    just_within = just_beyond = 0
    for _ in range(300):
        row_count, point_count = int(rng.choice([5, 9])), int(rng.choice([7, 16]))
        curve = rng.normal(size=(row_count, 3))
        curve[0] = rng.normal(size=3) * 10.0 ** rng.uniform(0.0, 3.0)
        place = int(rng.integers(1, point_count))
        distance_over_speed = float(rng.choice([-1.0, 1.0]) * 10.0 ** rng.uniform(-1.0, 1.0))
        terms, rates = terms_of_the_position_and_the_velocity(row_count, point_count)
        weights = (terms - distance_over_speed * rates)[place]
        row = 1 + int(np.argmax(np.abs(weights[1:])))
        others = np.delete(np.arange(1, row_count), row - 1)
        curve[row] = -(weights[others] @ curve[others]) / weights[row]
        step = 10.0 ** rng.uniform(-15.5, -11.0) * max(1.0, float(np.abs(curve[0]).max()))
        curve[row] += step * rng.normal(size=3)

        coefficients = jnp.asarray(curve)
        outward = _from_centroid(coefficients, point_count)
        along = _unit_vectors(_curve_derivative(coefficients, point_count, 1))
        across = outward - jnp.sum(outward * along, axis=-1, keepdims=True) * along
        length = float(_norm(across)[place])
        bound = documented_rounding_of_the_frame(curve, point_count)[place]
        # A numerator within 1e-6 of its bound may round to either side of it.
        if abs(length / bound - 1.0) < 1.0e-6:
            continue
        is_within = length <= bound
        for direction in (winding_pack_normal, winding_pack_binormal):
            is_nan = np.isnan(np.asarray(direction(curve, point_count, 0.3))[place])
            assert np.all(is_nan == is_within)
        if 0.5 < length / bound < 2.0:
            strain = tape_bending_strain(curve, point_count, 0.3, 0.004)
            assert bool(np.isnan(np.asarray(strain)[place])) == is_within
            radius = winding_pack_bend_radius(curve, point_count, 0.01, 1.5, 0.3, 1.0e-3)
            assert bool(np.isnan(np.asarray(radius))) == is_within
            if not is_within:
                assert_allclose(radius, spinning_corner_radius, rtol=1e-2)
            just_within += int(is_within)
            just_beyond += int(not is_within)
    # The comparison is made on both sides of the bound, within a factor of two of it.
    assert just_within >= 8
    assert just_beyond >= 8


# The straight bar: a circle so large that its curvature does not matter.

BAR_RADIUS = 1.0e5
BAR_WIDTH = 0.3
BAR_RATIO = 1.5
BAR_HEIGHT = BAR_WIDTH / BAR_RATIO
BAR_POINT_COUNT = 8


def straight_bar_field(normal_offset: float, binormal_offset: float) -> FloatArray:
    """Field of a straight bar with COIL_CURRENT, along the normal and the binormal, in T.

    The bar is BAR_WIDTH along the normal by BAR_HEIGHT along the binormal, and the
    current flows along normal x binormal. The bar is a stack of thin strips. A wire
    with the current ``dI`` at ``(x', y')`` gives the field
    ``mu_0 dI / (2 pi) (-(y - y'), x - x') / ((x - x')^2 + (y - y')^2)`` at ``(x, y)``,
    and its integral over ``x'`` from ``-w / 2`` to ``w / 2`` is, per current in the
    strip per width and with ``d = y - y'``,
    ``mu_0 / (2 pi) (atan((x - w / 2) / d) - atan((x + w / 2) / d),
    ln(((x + w / 2)^2 + d^2) / ((x - w / 2)^2 + d^2)) / 2)``.
    The strips are summed here by adaptive quadrature.
    """
    right = normal_offset + 0.5 * BAR_WIDTH
    left = normal_offset - 0.5 * BAR_WIDTH

    def strip(source_height: float, component: int) -> float:
        distance = binormal_offset - source_height
        if component == 0:
            return float(np.arctan(left / distance) - np.arctan(right / distance))
        return float(0.5 * np.log((right**2 + distance**2) / (left**2 + distance**2)))

    inside = abs(binormal_offset) < 0.5 * BAR_HEIGHT
    integral = np.array(
        [
            quad(
                strip,
                -0.5 * BAR_HEIGHT,
                0.5 * BAR_HEIGHT,
                args=(component,),
                points=[binormal_offset] if inside else None,
                limit=400,
                epsabs=1e-12,
                epsrel=1e-9,
            )[0]
            for component in range(2)
        ]
    )
    field: FloatArray = MU_0 * COIL_CURRENT / (2.0 * np.pi * BAR_WIDTH * BAR_HEIGHT) * integral
    return field


def bar_field(offsets: FloatArray) -> FloatArray:
    """Components along (tangent, normal, binormal) of the model's field in the large circle."""
    circle = circle_coefficients(BAR_RADIUS)
    field = field_at_offsets(circle, BAR_POINT_COUNT, 0, (BAR_WIDTH, BAR_RATIO, 0.0), offsets)
    return frame_components(field, circle, BAR_POINT_COUNT, 0, 0.0)


BAR_SCALE = MU_0 * COIL_CURRENT / (2.0 * np.pi * BAR_WIDTH)


def test_field_of_a_straight_bar() -> None:
    # The curvature terms are smaller than the field of the bar by the width over the
    # radius of the circle, 3e-6, times a logarithm.
    offsets = np.array(
        [
            [0.0, 0.0],
            [0.25 * BAR_WIDTH, 0.25 * BAR_HEIGHT],
            [-0.3 * BAR_WIDTH, 0.1 * BAR_HEIGHT],
            [0.5 * BAR_WIDTH, 0.0],
            [0.0, 0.5 * BAR_HEIGHT],
            [0.1 * BAR_WIDTH, -0.5 * BAR_HEIGHT],
            [-0.5 * BAR_WIDTH, 0.3 * BAR_HEIGHT],
            [0.5 * BAR_WIDTH, 0.5 * BAR_HEIGHT],
            [-0.5 * BAR_WIDTH, -0.5 * BAR_HEIGHT],
        ]
    )
    expected = np.array([straight_bar_field(*offset) for offset in offsets])
    components = bar_field(offsets)
    assert_allclose(components[:, 1:], expected, rtol=1e-4, atol=1e-4 * BAR_SCALE)
    assert_allclose(components[:, 0], 0.0, atol=1e-4 * BAR_SCALE)


def test_field_of_a_straight_bar_turns_about_the_current() -> None:
    # A prefactor and sign case that needs no integral: on the wide face at +binormal
    # the field of a current along the tangent points along tangent x binormal, which
    # is -normal, and at the centre the field is zero.
    components = bar_field(np.array([[0.0, 0.5 * BAR_HEIGHT], [0.5 * BAR_WIDTH, 0.0], [0.0, 0.0]]))
    assert components[0, 1] < -0.5 * BAR_SCALE
    assert components[1, 2] > 0.5 * BAR_SCALE
    assert_allclose(components[2], 0.0, atol=1e-4 * BAR_SCALE)


def test_circulation_around_a_straight_bar_is_the_current() -> None:
    # Ampere's law: the line integral of the field around the surface of the bar, in
    # the sense that turns from the normal to the binormal, is mu_0 I. Each side is
    # integrated by Gauss-Legendre quadrature, whose points are not at the corners.
    node, weight = np.polynomial.legendre.leggauss(40)
    along_normal = 0.5 * BAR_WIDTH * node
    along_binormal = 0.5 * BAR_HEIGHT * node
    half_width = np.full_like(node, 0.5 * BAR_WIDTH)
    half_height = np.full_like(node, 0.5 * BAR_HEIGHT)
    sides = [
        (np.stack([along_normal, -half_height], axis=1), 1, 0.5 * BAR_WIDTH),
        (np.stack([half_width, along_binormal], axis=1), 2, 0.5 * BAR_HEIGHT),
        (np.stack([along_normal, half_height], axis=1), 1, -0.5 * BAR_WIDTH),
        (np.stack([-half_width, along_binormal], axis=1), 2, -0.5 * BAR_HEIGHT),
    ]
    circulation = sum(
        half_length * np.sum(weight * bar_field(offsets)[:, component])
        for offsets, component, half_length in sides
    )
    # The field has a logarithm in its slope at the corners, which limits the quadrature.
    assert_allclose(circulation, MU_0 * COIL_CURRENT, rtol=1e-4)


def test_curl_and_divergence_in_a_straight_bar() -> None:
    # Inside the bar, curl B = mu_0 J along the tangent, with J = I / (width height),
    # and div B = 0.
    circle = circle_coefficients(BAR_RADIUS)
    frame = jnp.stack(
        [
            winding_pack_normal(circle, BAR_POINT_COUNT, 0.0)[0],
            winding_pack_binormal(circle, BAR_POINT_COUNT, 0.0)[0],
        ]
    )

    def in_plane_field(offset: jax.Array) -> jax.Array:
        field = winding_pack_magnetic_field(
            circle, BAR_POINT_COUNT, COIL_CURRENT, BAR_WIDTH, BAR_RATIO, 0.0, offset[0], offset[1]
        )
        return frame @ field[0]

    current_density = COIL_CURRENT / (BAR_WIDTH * BAR_HEIGHT)
    for offset in ([0.02, 0.03], [-0.11, 0.01], [0.13, -0.09]):
        jacobian = np.asarray(jax.jacfwd(in_plane_field)(jnp.asarray(offset)))
        assert_allclose(jacobian[1, 0] - jacobian[0, 1], MU_0 * current_density, rtol=1e-4)
        assert_allclose(jacobian[0, 0] + jacobian[1, 1], 0.0, atol=1e-4 * MU_0 * current_density)


@pytest.mark.parametrize(
    "offset",
    [
        [-0.5 * BAR_WIDTH, 0.03],
        [0.5 * BAR_WIDTH, -0.05],
        [0.02, 0.5 * BAR_HEIGHT],
        [-0.11, -0.5 * BAR_HEIGHT],
    ],
    ids=["inner face", "outer face", "upper face", "lower face"],
)
def test_curl_and_divergence_on_a_face_of_a_straight_bar_are_those_inside(
    offset: list[float],
) -> None:
    # The derivative of the field at a place on a face of the conductor is its slope from
    # inside, so that Ampere's law holds there as it does inside: curl B = mu_0 J, with
    # J = I / (width height), and div B = 0. A derivative taken half from inside and half
    # from outside, where there is no current, gives half of that curl. Half the height
    # times the ratio over half the width rounds to just above 1, so the upper and the
    # lower face are also places that rounding has put past a face.
    circle = circle_coefficients(BAR_RADIUS)
    frame = jnp.stack(
        [
            winding_pack_normal(circle, BAR_POINT_COUNT, 0.0)[0],
            winding_pack_binormal(circle, BAR_POINT_COUNT, 0.0)[0],
        ]
    )

    def in_plane_field(place: jax.Array) -> jax.Array:
        field = winding_pack_magnetic_field(
            circle, BAR_POINT_COUNT, COIL_CURRENT, BAR_WIDTH, BAR_RATIO, 0.0, place[0], place[1]
        )
        return frame @ field[0]

    current_density = COIL_CURRENT / (BAR_WIDTH * BAR_HEIGHT)
    for mode in (jax.jacfwd, jax.jacrev):
        jacobian = np.asarray(mode(in_plane_field)(jnp.asarray(offset)))
        assert_allclose(jacobian[1, 0] - jacobian[0, 1], MU_0 * current_density, rtol=1e-4)
        assert_allclose(jacobian[0, 0] + jacobian[1, 1], 0.0, atol=1e-4 * MU_0 * current_density)


# The thick circular coil.

THICK_COIL_RADIUS = 2.0


def thick_coil_field_from_loops(
    width: float, ratio: float, normal_offset: float, binormal_offset: float
) -> FloatArray:
    """Field in a circular coil with a rectangular cross-section, summed from loops, in T.

    The field is at point 0 of the circle of radius THICK_COIL_RADIUS, where the normal
    is +x and the binormal -z. The current density of the model has the same magnitude
    everywhere, so the 80 by 80 loops through the centres of the cells of a grid over
    the cross-section carry equal currents. The offsets must be at corners of cells.
    """
    loop_count = 80
    offsets = rectangle_offsets(loop_count, loop_count, width, ratio)
    total = np.zeros(3)
    for loop_normal_offset in np.unique(offsets[:, 0]):
        loop_heights = -offsets[offsets[:, 0] == loop_normal_offset, 1]
        position = np.stack(
            [
                np.full(loop_count, THICK_COIL_RADIUS + normal_offset),
                np.zeros(loop_count),
                -binormal_offset - loop_heights,
            ],
            axis=1,
        )
        total += np.sum(
            np.asarray(
                loop_magnetic_field(
                    position, THICK_COIL_RADIUS + loop_normal_offset, COIL_CURRENT / loop_count**2
                )
            ),
            axis=0,
        )
    return total


def thick_coil_error(width: float, normal_fraction: float, binormal_fraction: float) -> float:
    """Relative difference between the model and the sum of loops at one point."""
    ratio = 1.5
    normal_offset = 0.5 * width * normal_fraction
    binormal_offset = 0.5 * width / ratio * binormal_fraction
    expected = thick_coil_field_from_loops(width, ratio, normal_offset, binormal_offset)
    field = field_at_offsets(
        circle_coefficients(THICK_COIL_RADIUS),
        16,
        0,
        (width, ratio, 0.0),
        np.array([[normal_offset, binormal_offset]]),
    )[0]
    return float(np.linalg.norm(field - expected) / np.linalg.norm(expected))


@pytest.mark.parametrize(
    ("normal_fraction", "binormal_fraction"), [(0.0, 0.0), (0.5, 0.5), (-0.5, 0.25), (0.75, -0.5)]
)
def test_field_in_a_thick_circular_coil(normal_fraction: float, binormal_fraction: float) -> None:
    # The model is of first order in the width of the conductor over the radius of the
    # coil, so its error is of second order: 0.15^2 = 2% for the thick coil and nine
    # times less for one a third as thick. Without the terms of the curvature the error
    # at these points is 4% to 18% for the thick coil.
    thick_error = thick_coil_error(0.3, normal_fraction, binormal_fraction)
    thin_error = thick_coil_error(0.1, normal_fraction, binormal_fraction)
    assert thick_error < 2e-2
    assert thin_error < 2.5e-3
    assert thin_error < thick_error / 5.0


# The self-field and the self-force.


def hoop_force(coil_radius: float, mean_distance: float) -> float:
    """Outward force per length on a circular coil with a small cross-section, in N/m.

    The self-inductance of a circular coil of radius ``R`` whose cross-section has the
    geometric mean distance ``D`` from itself is ``L = mu_0 R (ln(8 R / D) - 2)``
    (Maxwell, Treatise, Art. 706). The work of the force in a change of the radius is
    ``I^2 dL / 2``, so the force per length is ``I^2 / (4 pi R) dL/dR``, which is
    ``mu_0 I^2 / (4 pi R) (ln(8 R / D) - 1)``.
    """
    return float(
        MU_0
        * COIL_CURRENT**2
        / (4.0 * np.pi * coil_radius)
        * (np.log(8.0 * coil_radius / mean_distance) - 1.0)
    )


def rectangle_mean_distance(width: float, height: float) -> float:
    """Geometric mean distance of a rectangle from itself, in m.

    Maxwell, Treatise, Art. 692, example (6); Rosa and Grover (1912), p. 167.
    """
    diagonal_squared = width**2 + height**2
    logarithm = (
        0.5 * np.log(diagonal_squared)
        - width**2 / (12.0 * height**2) * np.log(diagonal_squared / width**2)
        - height**2 / (12.0 * width**2) * np.log(diagonal_squared / height**2)
        + 2.0 * width / (3.0 * height) * np.arctan(height / width)
        + 2.0 * height / (3.0 * width) * np.arctan(width / height)
        - 25.0 / 12.0
    )
    return float(np.exp(logarithm))


def test_mean_distance_of_a_rectangle_has_the_printed_values() -> None:
    # The formula above against the two numbers that Maxwell prints.
    assert_allclose(rectangle_mean_distance(1.0, 1.0), SQUARE_MEAN_DISTANCE, rtol=1e-5)
    assert_allclose(rectangle_mean_distance(1.0, 1e-6), LINE_MEAN_DISTANCE, rtol=1e-5)


@pytest.mark.parametrize(
    ("width", "ratio", "mean_distance", "rtol"),
    [
        (2.0e-3, 1.0, SQUARE_MEAN_DISTANCE * 2.0e-3, 2e-6),
        (2.0e-3, 1.0e6, LINE_MEAN_DISTANCE * 2.0e-3, 2e-6),
        (2.0e-9, 1.0e-6, LINE_MEAN_DISTANCE * 2.0e-3, 2e-6),
        (3.0e-3, 3.0, rectangle_mean_distance(3.0e-3, 1.0e-3), 1e-9),
        (0.1, 0.25, rectangle_mean_distance(0.1, 0.4), 1e-3),
    ],
)
def test_self_force_of_a_circle_is_the_hoop_force(
    width: float, ratio: float, mean_distance: float, rtol: float
) -> None:
    # The printed mean distances have five digits, which the logarithm turns into 2e-6
    # of the force. The last case is a thick conductor, whose error is of the order of
    # the squared ratio of its size to the radius of the coil.
    coil_radius = 2.0
    point_count = 8
    circle = circle_coefficients(coil_radius)
    outward = np.asarray(curve_position(circle, point_count)) / coil_radius
    expected = hoop_force(coil_radius, mean_distance)
    force = winding_pack_self_force_per_length(circle, point_count, COIL_CURRENT, width, ratio)
    assert_allclose(force, expected * outward, rtol=rtol, atol=rtol * expected)
    # The field that gives this force is along +z for a counter-clockwise current.
    field = winding_pack_self_magnetic_field(circle, point_count, COIL_CURRENT, width, ratio)
    upward = np.tile([0.0, 0.0, expected / COIL_CURRENT], (point_count, 1))
    assert_allclose(field, upward, rtol=rtol, atol=rtol * expected / COIL_CURRENT)


def test_self_force_is_the_force_in_the_self_field() -> None:
    point_count = 24
    arguments = (GENERAL_CURVE, point_count, COIL_CURRENT, PACK_WIDTH, PACK_RATIO)
    tangent = np.asarray(curve_tangent(GENERAL_CURVE, point_count))
    self_field = np.asarray(winding_pack_self_magnetic_field(*arguments))
    assert_allclose(
        winding_pack_self_force_per_length(*arguments),
        COIL_CURRENT * np.cross(tangent, self_field),
        rtol=1e-12,
    )


def test_self_field_is_the_same_for_a_pack_on_its_side() -> None:
    # The regularized field does not depend on the orientation of the rectangle, so a
    # pack of 0.06 m by 0.04 m and one of 0.04 m by 0.06 m have the same.
    point_count = 24
    assert_allclose(
        winding_pack_self_magnetic_field(GENERAL_CURVE, point_count, COIL_CURRENT, 0.06, 1.5),
        winding_pack_self_magnetic_field(GENERAL_CURVE, point_count, COIL_CURRENT, 0.04, 1 / 1.5),
        rtol=1e-12,
    )


# The bundle of filaments.

BUNDLE_POINT_COUNT = 64
BUNDLE_PACK = (PACK_WIDTH, PACK_RATIO, PACK_ROTATION)
# Corners of cells of the 16 by 16 grid of filaments, inside the conductor.
BUNDLE_FRACTIONS: FloatArray = np.array([[0.0, 0.0], [0.5, 0.5], [-0.5, 0.25], [0.75, -0.5]])
BUNDLE_OFFSETS: FloatArray = BUNDLE_FRACTIONS * np.array(
    [0.5 * PACK_WIDTH, 0.5 * PACK_WIDTH / PACK_RATIO]
)


def model_and_bundle_components(
    curve_coefficients: FloatArray, point_index: int
) -> tuple[FloatArray, FloatArray]:
    """Field of the model and of a bundle at BUNDLE_OFFSETS, along (tangent, normal, binormal)."""
    segment_count = 512
    model = field_at_offsets(
        curve_coefficients, BUNDLE_POINT_COUNT, point_index, BUNDLE_PACK, BUNDLE_OFFSETS
    )
    bundle = bundle_field(
        curve_coefficients,
        segment_count,
        point_index * segment_count // BUNDLE_POINT_COUNT,
        BUNDLE_PACK,
        BUNDLE_OFFSETS,
    )
    arguments = (curve_coefficients, BUNDLE_POINT_COUNT, point_index, PACK_ROTATION)
    return frame_components(model, *arguments), frame_components(bundle, *arguments)


@pytest.mark.parametrize("point_index", [0, 8, 27])
def test_field_in_a_planar_coil_is_that_of_a_bundle_of_filaments(point_index: int) -> None:
    # The frame of a planar curve does not twist, so the filaments run along the
    # tangent of the centre line, as the current of the model does, and all three
    # components are compared. The model's error is of the order of the squared ratio
    # of the width, 0.06 m, to the radius of curvature, at least 0.6 m: 1%. At the
    # centre of the pack, where the field of a straight bar is zero, the terms of the
    # curvature are the whole field.
    model, bundle = model_and_bundle_components(ELLIPSE, point_index)
    strength = np.linalg.norm(bundle, axis=-1, keepdims=True)
    assert np.all(np.abs(model - bundle) < 1e-2 * strength)


@pytest.mark.parametrize("point_index", [0, 8, 24, 40])
def test_field_across_a_twisting_coil_is_that_of_a_bundle_of_filaments(point_index: int) -> None:
    # On a curve that does not lie in a plane the centroid frame twists about the
    # tangent, and filaments that keep their place in the winding pack wind around the
    # centre line. The model has the current along the tangent of the centre line, so
    # it lacks the field of that winding, which is along the tangent. The two
    # components across the tangent are compared.
    model, bundle = model_and_bundle_components(GENERAL_CURVE, point_index)
    strength = np.linalg.norm(bundle, axis=-1, keepdims=True)
    assert np.all(np.abs(model - bundle)[:, 1:] < 1.5e-2 * strength)


def tangential_fractions_at_the_peak(
    point_index: int, side_point_count: int
) -> tuple[float, float, float]:
    """Tangential fractions of two fields where the model's is largest in a cross-section.

    The cross-section is that of GENERAL_CURVE with BUNDLE_PACK at one of
    BUNDLE_POINT_COUNT points. Returns the field strength of the model at the sampled
    place of its surface where that is largest, in T, the size of the tangential
    component of the field of a bundle there over the strength of that field, and the
    same of the field of the model.
    """
    side = np.linspace(-1.0, 1.0, side_point_count)
    edge = np.ones(side_point_count)
    fractions = np.concatenate(
        [
            np.stack([side, edge], axis=1),
            np.stack([side, -edge], axis=1),
            np.stack([edge, side], axis=1),
            np.stack([-edge, side], axis=1),
        ]
    )
    offsets = fractions * np.array([0.5 * PACK_WIDTH, 0.5 * PACK_WIDTH / PACK_RATIO])
    model = field_at_offsets(GENERAL_CURVE, BUNDLE_POINT_COUNT, point_index, BUNDLE_PACK, offsets)
    strength = np.linalg.norm(model, axis=-1)
    place = int(np.argmax(strength))
    frame = (GENERAL_CURVE, BUNDLE_POINT_COUNT, point_index, PACK_ROTATION)
    segment_count = 512
    bundle = frame_components(
        bundle_field(
            GENERAL_CURVE,
            segment_count,
            point_index * segment_count // BUNDLE_POINT_COUNT,
            BUNDLE_PACK,
            offsets[place][None, :],
        ),
        *frame,
    )[0]
    model_along = frame_components(model[place][None, :], *frame)[0, 0]
    return (
        float(strength[place]),
        float(abs(bundle[0]) / np.linalg.norm(bundle)),
        float(abs(model_along) / strength[place]),
    )


def test_field_along_a_twisting_coil_is_small_where_the_field_peaks() -> None:
    # A bundle of filaments that fills the conductor has a field along the tangent,
    # the fraction f of its field strength. Not all of it is that of the winding, and
    # the model has a field along the tangent of its own, that of its regularized field
    # on a centre line that does not lie in a plane: the fraction g of its field
    # strength. Where the two fields are the same across the tangent, their squared
    # strengths differ by the difference of the squares of their tangential components,
    # so that the field strength of the model is lower than that of the bundle by
    # (f^2 - g^2) / 2 of itself, and higher where g is the larger. This test measures f
    # and g at the place on the surface of each of 16 cross-sections where the model
    # has its largest field, and at that place of the cross-section with the largest
    # field of all 64. It holds both below 1e-2, and so the error of the largest field
    # strength from the field along the tangent within 5e-5 either way. Both bounds
    # were set after f and g had been measured: section 5.2 of docs/validation.md
    # records the values, which validation/winding_pack_tangential.py prints.
    side_point_count = 9
    peak = np.asarray(
        winding_pack_peak_field(
            GENERAL_CURVE, BUNDLE_POINT_COUNT, COIL_CURRENT, *BUNDLE_PACK, side_point_count
        )
    )
    for point_index in [int(np.argmax(peak)), *range(0, BUNDLE_POINT_COUNT, 4)]:
        strength, bundle_fraction, model_fraction = tangential_fractions_at_the_peak(
            point_index, side_point_count
        )
        assert_allclose(strength, peak[point_index], rtol=1e-12)
        assert bundle_fraction < 1e-2
        assert model_fraction < 1e-2


BUNDLE_FORCE_POINTS = [0, 128, 384, 640]


def test_self_force_of_a_rectangular_pack_is_that_of_a_bundle_of_filaments() -> None:
    # Points 0, 8, 24 and 40 of 64 are vertices 0, 128, 384 and 640 of 1024. The pack
    # is 0.12 m by 0.04 m, and the bundles have 17 by 6 and 24 by 8 filaments in
    # nearly square cells.
    width, ratio = 0.12, 3.0
    expected = extrapolated_bundle_self_force(
        GENERAL_CURVE,
        BUNDLE_FORCE_POINTS,
        rectangle_offsets(17, 6, width, ratio),
        rectangle_offsets(24, 8, width, ratio),
    )
    force = np.asarray(
        winding_pack_self_force_per_length(GENERAL_CURVE, 256, COIL_CURRENT, width, ratio)
    )[[0, 32, 96, 160]]
    assert np.all(
        np.linalg.norm(force - expected, axis=-1) < 5e-3 * np.linalg.norm(expected, axis=-1)
    )


def test_self_force_of_a_circular_conductor_is_that_of_a_bundle_of_filaments() -> None:
    # The check of `curve_self_force_per_length` that does not rest on arXiv:2310.09313:
    # 100 and 200 filaments in a disc of radius 0.05 m. With 200 filaments the bundle
    # is 0.9% below the function, by the forces of the filaments on themselves.
    conductor_radius = 0.05
    expected = extrapolated_bundle_self_force(
        GENERAL_CURVE,
        BUNDLE_FORCE_POINTS,
        disc_offsets(100, conductor_radius),
        disc_offsets(200, conductor_radius),
    )
    force = np.asarray(
        curve_self_force_per_length(GENERAL_CURVE, 256, COIL_CURRENT, conductor_radius)
    )[[0, 32, 96, 160]]
    assert np.all(
        np.linalg.norm(force - expected, axis=-1) < 5e-3 * np.linalg.norm(expected, axis=-1)
    )


# Zero divergence on a curved coil.


def test_divergence_vanishes_to_first_order_in_the_curvature() -> None:
    # With x and y the offsets along the normal p and the binormal q, a length along
    # the coil at (x, y) is h = 1 - kappa_1 x - kappa_2 y times that on the centre line
    # (arXiv:2310.12087, Eq. (9)), where kappa_1 and kappa_2 are the components of the
    # curvature vector along p and q. The field of the model along the tangent is that
    # of its regularized field, which is the same over a cross-section and changes
    # along the coil over the scale of the centre line: it adds to the divergence at
    # the second order alone, and up to there the divergence is
    # (d(h B_p)/dx + d(h B_q)/dy) / h. The field of a straight bar alone leaves
    # -(kappa_1 B_p + kappa_2 B_q), of first order, which the terms of the curvature
    # must cancel. What is left is of the second order, smaller than the first by the
    # width of the pack over the radius of curvature, 0.06 here.
    point_count, point_index = 32, 5
    frame = jnp.stack(
        [
            winding_pack_normal(GENERAL_CURVE, point_count, PACK_ROTATION)[point_index],
            winding_pack_binormal(GENERAL_CURVE, point_count, PACK_ROTATION)[point_index],
        ]
    )
    curvature = np.asarray(frame) @ curvature_vector(GENERAL_CURVE, point_count)[point_index]

    def in_plane_field(offset: jax.Array) -> jax.Array:
        field = winding_pack_magnetic_field(
            GENERAL_CURVE, point_count, COIL_CURRENT, *BUNDLE_PACK, offset[0], offset[1]
        )
        return frame @ field[point_index]

    def scaled_field(offset: jax.Array) -> jax.Array:
        return (1.0 - jnp.asarray(curvature) @ offset) * in_plane_field(offset)

    current_density_scale = MU_0 * COIL_CURRENT * PACK_RATIO / PACK_WIDTH**2
    for offset in ([0.01, 0.005], [-0.02, 0.012], [0.024, -0.015]):
        point = jnp.asarray(offset)
        jacobian = np.asarray(jax.jacfwd(scaled_field)(point))
        divergence = jacobian[0, 0] + jacobian[1, 1]
        first_order = abs(float(curvature @ np.asarray(in_plane_field(point))))
        assert first_order > 1e-4 * current_density_scale
        assert abs(divergence) < 0.15 * first_order


# Invariants.


def field_arguments(
    curve_coefficients: FloatArray, coil_current: float = COIL_CURRENT
) -> tuple[FloatArray, int, float, float, float, float, float, float]:
    """Arguments of `winding_pack_magnetic_field` for one interior point of each cross-section."""
    return (
        curve_coefficients,
        24,
        coil_current,
        PACK_WIDTH,
        PACK_RATIO,
        PACK_ROTATION,
        0.012,
        -0.007,
    )


def test_fields_are_linear_and_self_force_quadratic_in_the_current() -> None:
    assert_allclose(
        winding_pack_magnetic_field(*field_arguments(GENERAL_CURVE, -2.5 * COIL_CURRENT)),
        -2.5 * np.asarray(winding_pack_magnetic_field(*field_arguments(GENERAL_CURVE))),
        rtol=1e-12,
    )
    pack = (PACK_WIDTH, PACK_RATIO)
    for function, factor in (
        (winding_pack_self_magnetic_field, -2.5),
        (winding_pack_self_force_per_length, 6.25),
    ):
        assert_allclose(
            function(GENERAL_CURVE, 24, -2.5 * COIL_CURRENT, *pack),
            factor * np.asarray(function(GENERAL_CURVE, 24, COIL_CURRENT, *pack)),
            rtol=1e-12,
        )
    # The largest field strength is linear in the size of the current.
    peak_arguments = (PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 5)
    assert_allclose(
        winding_pack_peak_field(GENERAL_CURVE, 24, -2.5 * COIL_CURRENT, *peak_arguments),
        2.5 * np.asarray(winding_pack_peak_field(GENERAL_CURVE, 24, COIL_CURRENT, *peak_arguments)),
        rtol=1e-12,
    )


def test_frame_and_fields_turn_and_move_with_the_curve() -> None:
    moved_curve = GENERAL_CURVE @ ROTATION.T
    moved_curve[0] += TRANSLATION
    vector_results: list[Callable[[FloatArray], jax.Array]] = [
        lambda curve: winding_pack_normal(curve, 24, PACK_ROTATION),
        lambda curve: winding_pack_binormal(curve, 24, PACK_ROTATION),
        lambda curve: winding_pack_self_magnetic_field(
            curve, 24, COIL_CURRENT, PACK_WIDTH, PACK_RATIO
        ),
        lambda curve: winding_pack_self_force_per_length(
            curve, 24, COIL_CURRENT, PACK_WIDTH, PACK_RATIO
        ),
        lambda curve: winding_pack_magnetic_field(*field_arguments(curve)),
    ]
    for result in vector_results:
        original = np.asarray(result(GENERAL_CURVE))
        assert_allclose(
            result(moved_curve),
            original @ ROTATION.T,
            rtol=1e-9,
            atol=1e-9 * np.max(np.abs(original)),
        )
    peak_arguments = (COIL_CURRENT, PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 5)
    assert_allclose(
        winding_pack_peak_field(moved_curve, 24, *peak_arguments),
        winding_pack_peak_field(GENERAL_CURVE, 24, *peak_arguments),
        rtol=1e-9,
    )


def test_fields_scale_inversely_with_the_size() -> None:
    # Scaling every length by a factor, the winding pack and the offsets included,
    # divides the field of a given current by that factor.
    scale = 7.5
    original = np.asarray(winding_pack_magnetic_field(*field_arguments(GENERAL_CURVE)))
    scaled = winding_pack_magnetic_field(
        scale * GENERAL_CURVE,
        24,
        COIL_CURRENT,
        scale * PACK_WIDTH,
        PACK_RATIO,
        PACK_ROTATION,
        scale * 0.012,
        scale * -0.007,
    )
    assert_allclose(scaled, original / scale, rtol=1e-10)
    peak_arguments = (PACK_RATIO, PACK_ROTATION, 5)
    assert_allclose(
        winding_pack_peak_field(
            scale * GENERAL_CURVE, 24, COIL_CURRENT, scale * PACK_WIDTH, *peak_arguments
        ),
        np.asarray(
            winding_pack_peak_field(GENERAL_CURVE, 24, COIL_CURRENT, PACK_WIDTH, *peak_arguments)
        )
        / scale,
        rtol=1e-10,
    )


def test_reversing_the_curve_reverses_the_field_at_the_same_place() -> None:
    # Negating the sine coefficients runs through the same points in the opposite
    # order: point j of the reversed curve is point N - j of the original. The tangent
    # reverses, the normal away from the centroid stays, and the binormal reverses, so
    # with a rotation of zero the same place has the opposite binormal offset. The
    # current there flows the other way, which reverses the field.
    point_count = 24
    reversed_curve = GENERAL_CURVE.copy()
    reversed_curve[1::2] *= -1.0
    same_points = (-np.arange(point_count)) % point_count
    pack = (COIL_CURRENT, PACK_WIDTH, PACK_RATIO, 0.0)
    field = np.asarray(
        winding_pack_magnetic_field(GENERAL_CURVE, point_count, *pack, 0.012, -0.007)
    )
    assert_allclose(
        winding_pack_magnetic_field(reversed_curve, point_count, *pack, 0.012, 0.007),
        -field[same_points],
        rtol=1e-10,
        atol=1e-10 * np.max(np.abs(field)),
    )
    force = np.asarray(winding_pack_self_force_per_length(GENERAL_CURVE, point_count, *pack[:3]))
    assert_allclose(
        winding_pack_self_force_per_length(reversed_curve, point_count, *pack[:3]),
        force[same_points],
        rtol=1e-10,
        atol=1e-10 * np.max(np.abs(force)),
    )


def test_field_is_the_same_for_a_pack_on_its_side() -> None:
    # A quarter turn takes the normal p to -q and the binormal q to p. A pack of the
    # other width and the inverse ratio, turned by a quarter turn, is the same
    # conductor, and the place x p + y q in it has the offsets (-y, x).
    point_count = 24
    quarter_turn = 0.5 * np.pi
    field = winding_pack_magnetic_field(*field_arguments(GENERAL_CURVE))
    on_its_side = winding_pack_magnetic_field(
        GENERAL_CURVE,
        point_count,
        COIL_CURRENT,
        PACK_WIDTH / PACK_RATIO,
        1.0 / PACK_RATIO,
        PACK_ROTATION + quarter_turn,
        0.007,
        0.012,
    )
    assert_allclose(on_its_side, field, rtol=1e-10)
    peak = winding_pack_peak_field(
        GENERAL_CURVE, point_count, COIL_CURRENT, PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 5
    )
    peak_on_its_side = winding_pack_peak_field(
        GENERAL_CURVE,
        point_count,
        COIL_CURRENT,
        PACK_WIDTH / PACK_RATIO,
        1.0 / PACK_RATIO,
        PACK_ROTATION + quarter_turn,
        5,
    )
    assert_allclose(peak_on_its_side, peak, rtol=1e-10)


def test_offsets_and_rotation_may_differ_from_point_to_point() -> None:
    point_count = 6
    rotation = np.linspace(0.0, 0.5, point_count)
    normal_offset = np.linspace(-0.02, 0.02, point_count)
    binormal_offset = np.linspace(0.01, -0.01, point_count)
    together = np.asarray(
        winding_pack_magnetic_field(
            GENERAL_CURVE,
            point_count,
            COIL_CURRENT,
            PACK_WIDTH,
            PACK_RATIO,
            rotation,
            normal_offset,
            binormal_offset,
        )
    )
    for point_index in range(point_count):
        one_by_one = winding_pack_magnetic_field(
            GENERAL_CURVE,
            point_count,
            COIL_CURRENT,
            PACK_WIDTH,
            PACK_RATIO,
            rotation[point_index],
            normal_offset[point_index],
            binormal_offset[point_index],
        )
        assert_allclose(together[point_index], one_by_one[point_index], rtol=1e-12)


# The largest field strength.


def test_peak_field_of_a_straight_bar_is_at_the_middle_of_its_narrow_faces() -> None:
    # The field of a bar is strongest at its edges, as that of a thin strip is: the
    # sum of the strips is 3% larger at the middle of a narrow face than at the middle
    # of a wide one, and the largest sample is the former.
    expected = np.linalg.norm(straight_bar_field(0.5 * BAR_WIDTH, 0.0))
    assert expected > 1.02 * np.linalg.norm(straight_bar_field(0.0, 0.5 * BAR_HEIGHT))
    peak = winding_pack_peak_field(
        circle_coefficients(BAR_RADIUS), BAR_POINT_COUNT, COIL_CURRENT, BAR_WIDTH, BAR_RATIO, 0.0, 9
    )
    assert peak.shape == (BAR_POINT_COUNT,)
    assert_allclose(peak, expected, rtol=1e-4)


def test_peak_field_adds_the_field_of_other_coils() -> None:
    # Alone, the bar has its largest field on the narrow faces. On the wide face at
    # -binormal its field is along +normal, 3% weaker, so a uniform field along +normal
    # adds its full strength to the largest field strength there.
    circle = circle_coefficients(BAR_RADIUS)
    arguments = (circle, BAR_POINT_COUNT, COIL_CURRENT, BAR_WIDTH, BAR_RATIO, 0.0, 9)
    other_strength = 0.35
    other_field = other_strength * np.asarray(winding_pack_normal(circle, BAR_POINT_COUNT, 0.0))
    expected = np.linalg.norm(straight_bar_field(0.0, 0.5 * BAR_HEIGHT)) + other_strength
    assert_allclose(winding_pack_peak_field(*arguments, other_field), expected, rtol=1e-4)
    # One vector is a uniform field: along z it is along the binormal at every point,
    # and adds to the field at the middle of a narrow face.
    narrow_face = np.linalg.norm(straight_bar_field(0.5 * BAR_WIDTH, 0.0)) + 10.0
    assert_allclose(winding_pack_peak_field(*arguments, [[0.0, 0.0, 10.0]]), narrow_face, rtol=1e-4)


def test_fewer_than_two_places_on_a_side_are_the_four_corners() -> None:
    # Issue 50. In halves of the two sides, along the normal and along the binormal, the
    # corners are (-1, 1), (1, 1), (1, -1) and (-1, -1). With fewer than two places on a
    # side the places were (-1, 1), (-1, -1), (1, -1) and (-1, -1): one corner twice and
    # the corner (1, 1) never.
    for side_point_count in (1, 0, -3):
        normal_fraction, binormal_fraction = _surface_fractions(side_point_count)
        assert_array_equal(
            np.hstack([normal_fraction, binormal_fraction]),
            [[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]],
        )


def test_places_on_a_side_run_from_corner_to_corner_from_two_upwards() -> None:
    # What `winding_pack_peak_field` documents: S places on each side, evenly spaced from
    # corner to corner. The two sides across the binormal come first, then the two across
    # the normal, each from -1 to 1. Written out for three places and for two, which are
    # the four corners, each twice.
    normal_fraction, binormal_fraction = _surface_fractions(3)
    assert_array_equal(normal_fraction[:, 0], [-1, 0, 1, -1, 0, 1, 1, 1, 1, -1, -1, -1])
    assert_array_equal(binormal_fraction[:, 0], [1, 1, 1, -1, -1, -1, -1, 0, 1, -1, 0, 1])
    normal_fraction, binormal_fraction = _surface_fractions(2)
    assert_array_equal(normal_fraction[:, 0], [-1, 1, -1, 1, 1, 1, -1, -1])
    assert_array_equal(binormal_fraction[:, 0], [1, 1, -1, -1, -1, 1, -1, 1])


@pytest.mark.parametrize("side_point_count", [1, 0, -3])
@pytest.mark.parametrize("rotation", [PACK_ROTATION, PACK_ROTATION + np.pi])
def test_peak_field_at_fewer_than_two_places_a_side_is_that_of_the_four_corners(
    rotation: float, side_point_count: int
) -> None:
    # Two places on a side are its two corners, so the peak field with two is the largest
    # over the four corners, and the peak field with fewer than two must be the same. A
    # pack turned by half a turn is the same conductor with its corners renamed. With
    # that rotation the field of this coil peaks at the corner that was left out before
    # issue 50, and the result was too low at every cross-section, by up to 6%.
    arguments = (GENERAL_CURVE, 24, COIL_CURRENT, PACK_WIDTH, PACK_RATIO, rotation)
    assert_allclose(
        winding_pack_peak_field(*arguments, side_point_count),
        winding_pack_peak_field(*arguments, 2),
        rtol=1e-13,
    )


def test_peak_field_is_the_largest_of_the_sampled_surface() -> None:
    # With two points on each side the samples are the four corners.
    point_count, point_index = 16, 3
    half_sides = np.array([0.5 * PACK_WIDTH, 0.5 * PACK_WIDTH / PACK_RATIO])
    corners = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]]) * half_sides
    corner_strength = np.linalg.norm(
        field_at_offsets(GENERAL_CURVE, point_count, point_index, BUNDLE_PACK, corners), axis=-1
    )
    arguments = (GENERAL_CURVE, point_count, COIL_CURRENT, *BUNDLE_PACK)
    assert_allclose(
        winding_pack_peak_field(*arguments, 2)[point_index], np.max(corner_strength), rtol=1e-12
    )
    # A count below 2 samples the four corners.
    assert_allclose(
        winding_pack_peak_field(*arguments, 0),
        winding_pack_peak_field(*arguments, 1),
        rtol=1e-12,
    )
    # More samples can only find a larger field, and the field inside is not larger.
    fine_peak = np.asarray(winding_pack_peak_field(*arguments, 17))
    assert np.all(fine_peak >= np.asarray(winding_pack_peak_field(*arguments, 2)))
    interior = field_at_offsets(
        GENERAL_CURVE, point_count, point_index, BUNDLE_PACK, BUNDLE_OFFSETS
    )
    assert np.all(np.linalg.norm(interior, axis=-1) < fine_peak[point_index])


# Differentiation and compilation.


def squared_field(curve_coefficients: jax.Array, winding_pack_width: jax.Array) -> jax.Array:
    """Sum of the squared field at one interior place of each cross-section."""
    field = winding_pack_magnetic_field(
        curve_coefficients,
        16,
        COIL_CURRENT,
        winding_pack_width,
        PACK_RATIO,
        PACK_ROTATION,
        0.012,
        -0.007,
    )
    return jnp.sum(field**2)


def summed_peak_field(curve_coefficients: jax.Array, winding_pack_width: jax.Array) -> jax.Array:
    """Sum over the cross-sections of the largest field strength, corners included."""
    return jnp.sum(
        winding_pack_peak_field(
            curve_coefficients, 16, COIL_CURRENT, winding_pack_width, PACK_RATIO, PACK_ROTATION, 5
        )
    )


def squared_self_force(curve_coefficients: jax.Array, winding_pack_width: jax.Array) -> jax.Array:
    """Sum of the squared self-force per length over the points of a curve."""
    force = winding_pack_self_force_per_length(
        curve_coefficients, 16, COIL_CURRENT, winding_pack_width, PACK_RATIO
    )
    return jnp.sum(force**2)


@pytest.mark.parametrize("function", [squared_field, summed_peak_field, squared_self_force])
def test_gradient_matches_a_finite_difference(
    function: Callable[[jax.Array, jax.Array], jax.Array],
) -> None:
    coefficients = jnp.asarray(GENERAL_CURVE)
    width = jnp.asarray(PACK_WIDTH)
    coefficient_gradient, width_gradient = jax.grad(function, argnums=(0, 1))(coefficients, width)
    step = 1e-6
    for row, column in [(0, 1), (1, 1), (2, 0), (4, 2)]:
        offset = jnp.zeros_like(coefficients).at[row, column].set(step)
        finite_difference = (
            function(coefficients + offset, width) - function(coefficients - offset, width)
        ) / (2.0 * step)
        assert_allclose(
            coefficient_gradient[row, column],
            finite_difference,
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(coefficient_gradient))),
        )
    width_step = 1e-7
    width_difference = (
        function(coefficients, width + width_step) - function(coefficients, width - width_step)
    ) / (2.0 * width_step)
    assert_allclose(width_gradient, width_difference, rtol=1e-6)


def test_gradient_with_respect_to_the_ratio_is_finite_at_the_corners() -> None:
    # The field is finite at a corner of the conductor, where its slope across the
    # surface is not, and the largest field strength samples the corners.
    def corner_peak(winding_pack_ratio: jax.Array) -> jax.Array:
        return jnp.sum(
            winding_pack_peak_field(
                GENERAL_CURVE, 8, COIL_CURRENT, PACK_WIDTH, winding_pack_ratio, PACK_ROTATION, 2
            )
        )

    ratio = jnp.asarray(PACK_RATIO)
    step = 1e-6
    finite_difference = (corner_peak(ratio + step) - corner_peak(ratio - step)) / (2.0 * step)
    assert_allclose(jax.grad(corner_peak)(ratio), finite_difference, rtol=1e-6)


# A circular coil of radius 2 m with 1 MA in a winding pack of 0.05 m along the normal by
# 0.1 m along the binormal.
FACE_CIRCLE = [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]]


def field_in_the_face_coil(
    winding_pack_width: ArrayLike = 0.05,
    winding_pack_ratio: ArrayLike = 0.5,
    normal_offset: ArrayLike = 0.0,
    binormal_offset: ArrayLike = 0.0,
    component: int = 2,
) -> jax.Array:
    """One Cartesian component of the field at a place of the first cross-section, in T."""
    return winding_pack_magnetic_field(
        FACE_CIRCLE,
        8,
        1.0e6,
        winding_pack_width,
        winding_pack_ratio,
        0.0,
        normal_offset,
        binormal_offset,
    )[0, component]


# A function of one argument, the value of the argument at which the place is on a face,
# and the sign of the change of the argument that moves the place into the conductor.
FACE_SLOPES: dict[str, tuple[Callable[[ArrayLike], jax.Array], float, float]] = {
    "the normal offset": (lambda a: field_in_the_face_coil(normal_offset=a), -0.025, 1.0),
    "the binormal offset": (
        lambda a: field_in_the_face_coil(binormal_offset=a, component=0),
        0.05,
        -1.0,
    ),
    "the width, with the place held": (
        lambda a: field_in_the_face_coil(winding_pack_width=a, normal_offset=-0.025),
        0.05,
        1.0,
    ),
    "the ratio, with the place held": (
        lambda a: field_in_the_face_coil(winding_pack_ratio=a, binormal_offset=0.05, component=0),
        0.5,
        -1.0,
    ),
}


@pytest.mark.parametrize("name", FACE_SLOPES)
def test_derivative_of_the_field_on_a_face_is_the_slope_from_inside(name: str) -> None:
    # The field is finite on a face of the conductor and has no meaning beyond it. The
    # expected slope is the difference quotient of the field between the face and a
    # place 1e-7 of the argument inside, which is off by that step times the second
    # derivative over the first: below 1e-5 of the slope for these four.
    function, face, inward = FACE_SLOPES[name]
    step = 1.0e-7 * inward

    quotient = (function(face + step) - function(face)) / step

    assert_allclose(jax.grad(function)(face), quotient, rtol=1e-5)


def test_derivative_of_the_field_one_float_past_a_face_is_the_slope_from_inside() -> None:
    # An offset that rounding has put one float past a face has the field of the face,
    # and the same slope from inside.
    function, face, _ = FACE_SLOPES["the normal offset"]
    past_the_face = float(np.nextafter(face, -1.0))

    assert_allclose(function(past_the_face), function(face), rtol=1e-15)
    assert_allclose(jax.grad(function)(past_the_face), jax.grad(function)(face), rtol=1e-12)


def test_functions_compile() -> None:
    point_count = 12
    compiled_field = jax.jit(
        lambda coefficients, current, width: winding_pack_magnetic_field(
            coefficients, point_count, current, width, PACK_RATIO, PACK_ROTATION, 0.012, -0.007
        )
    )
    assert_allclose(
        compiled_field(GENERAL_CURVE, COIL_CURRENT, PACK_WIDTH),
        winding_pack_magnetic_field(
            GENERAL_CURVE,
            point_count,
            COIL_CURRENT,
            PACK_WIDTH,
            PACK_RATIO,
            PACK_ROTATION,
            0.012,
            -0.007,
        ),
        rtol=1e-12,
    )
    compiled_peak = jax.jit(
        lambda coefficients, width: winding_pack_peak_field(
            coefficients, point_count, COIL_CURRENT, width, PACK_RATIO, PACK_ROTATION, 5
        )
    )
    assert_allclose(
        compiled_peak(GENERAL_CURVE, PACK_WIDTH),
        winding_pack_peak_field(
            GENERAL_CURVE, point_count, COIL_CURRENT, PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 5
        ),
        rtol=1e-12,
    )


def test_results_are_float64() -> None:
    integer_circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    assert winding_pack_normal(integer_circle, 4, 0).dtype == jnp.float64
    assert winding_pack_binormal(integer_circle, 4, 0).dtype == jnp.float64
    assert winding_pack_self_magnetic_field(integer_circle, 4, 1, 1, 2).dtype == jnp.float64
    assert winding_pack_self_force_per_length(integer_circle, 4, 1, 1, 2).dtype == jnp.float64
    assert winding_pack_magnetic_field(integer_circle, 4, 1, 1, 2, 0, 0, 0).dtype == jnp.float64
    assert winding_pack_peak_field(integer_circle, 4, 1, 1, 2, 0, 3).dtype == jnp.float64


# Arguments outside the domain.


@pytest.mark.parametrize(
    ("normal_offset", "binormal_offset", "inside"),
    [
        (0.5 * PACK_WIDTH, 0.5 * PACK_WIDTH / PACK_RATIO, True),
        (-0.5 * PACK_WIDTH, 0.0, True),
        (0.51 * PACK_WIDTH, 0.0, False),
        (0.0, -0.51 * PACK_WIDTH / PACK_RATIO, False),
        (-PACK_WIDTH, PACK_WIDTH, False),
    ],
)
def test_field_outside_the_conductor_is_nan(
    normal_offset: float, binormal_offset: float, inside: bool
) -> None:
    field = winding_pack_magnetic_field(
        GENERAL_CURVE,
        8,
        COIL_CURRENT,
        PACK_WIDTH,
        PACK_RATIO,
        PACK_ROTATION,
        normal_offset,
        binormal_offset,
    )
    assert field.shape == (8, 3)
    if inside:
        assert np.all(np.isfinite(field))
    else:
        assert np.all(np.isnan(field))


def test_field_outside_the_conductor_is_nan_point_by_point() -> None:
    normal_offset = np.array([0.0, PACK_WIDTH, 0.01, -PACK_WIDTH])
    field = np.asarray(
        winding_pack_magnetic_field(
            GENERAL_CURVE,
            4,
            COIL_CURRENT,
            PACK_WIDTH,
            PACK_RATIO,
            PACK_ROTATION,
            normal_offset,
            0.0,
        )
    )
    assert np.all(np.isnan(field[[1, 3]]))
    assert np.all(np.isfinite(field[[0, 2]]))


# Places on the surface whose offsets are computed from the sides, each in a way that
# rounds the offset over half its side to 1 + 2.2e-16: half the side along the binormal
# from the width and the ratio, the same from the two sides, and the corner between the
# face of the first and a face along the normal.
SURFACE_PLACES = [
    (0.06, 7.0, 0.0, 0.06 / (2.0 * 7.0)),
    (0.249, 0.249 / 0.314, 0.0, 0.314 / 2.0),
    (0.06, 7.0, 0.03, 0.06 / (2.0 * 7.0)),
]


@pytest.mark.parametrize(("width", "ratio", "normal_offset", "binormal_offset"), SURFACE_PLACES)
def test_field_on_the_surface_survives_the_rounding_of_its_offset(
    width: float, ratio: float, normal_offset: float, binormal_offset: float
) -> None:
    # The field is continuous up to the surface, so a place moved inside by 4 units of
    # rounding has the same field to far better than the tolerance.
    def field_at(scale: float) -> FloatArray:
        return np.asarray(
            winding_pack_magnetic_field(
                GENERAL_CURVE,
                8,
                COIL_CURRENT,
                width,
                ratio,
                PACK_ROTATION,
                normal_offset * scale,
                binormal_offset * scale,
            )
        )

    assert 2.0 * binormal_offset * ratio / width > 1.0
    assert_allclose(field_at(1.0), field_at(1.0 - 4.0 * np.finfo(np.float64).eps), rtol=1.0e-12)


def test_field_just_outside_the_surface_is_still_nan() -> None:
    width, ratio, normal_offset, binormal_offset = SURFACE_PLACES[0]
    field = winding_pack_magnetic_field(
        GENERAL_CURVE,
        8,
        COIL_CURRENT,
        width,
        ratio,
        PACK_ROTATION,
        normal_offset,
        binormal_offset * (1.0 + 1.0e-9),
    )
    assert np.all(np.isnan(field))


# A width that is a power of two, with a ratio of 1, so that an offset of half the width
# times 1 + k eps gives an offset over half its side of exactly 1 + k eps.
EDGE_WIDTH = 0.0625


@pytest.mark.parametrize("on_normal_face", [True, False])
@pytest.mark.parametrize(("epsilon_count", "inside"), [(4, True), (5, False)])
def test_surface_margin_ends_at_four_machine_epsilons(
    on_normal_face: bool, epsilon_count: int, inside: bool
) -> None:
    offset = 0.5 * EDGE_WIDTH * (1.0 + epsilon_count * np.finfo(np.float64).eps)
    normal_offset, binormal_offset = (offset, 0.0) if on_normal_face else (0.0, offset)
    assert 2.0 * offset / EDGE_WIDTH == 1.0 + epsilon_count * np.finfo(np.float64).eps
    field = winding_pack_magnetic_field(
        GENERAL_CURVE,
        8,
        COIL_CURRENT,
        EDGE_WIDTH,
        1.0,
        PACK_ROTATION,
        normal_offset,
        binormal_offset,
    )
    if inside:
        assert np.all(np.isfinite(field))
    else:
        assert np.all(np.isnan(field))


@pytest.mark.parametrize(("width", "ratio"), [(0.0, 1.5), (-0.06, 1.5), (0.06, 0.0), (0.06, -1.5)])
def test_pack_that_is_not_positive_gives_nan(width: float, ratio: float) -> None:
    results = [
        winding_pack_self_magnetic_field(GENERAL_CURVE, 8, COIL_CURRENT, width, ratio),
        winding_pack_self_force_per_length(GENERAL_CURVE, 8, COIL_CURRENT, width, ratio),
        winding_pack_magnetic_field(GENERAL_CURVE, 8, COIL_CURRENT, width, ratio, 0.0, 0.0, 0.0),
        winding_pack_peak_field(GENERAL_CURVE, 8, COIL_CURRENT, width, ratio, 0.0, 3),
    ]
    for result in results:
        assert result.shape[0] == 8
        assert np.all(np.isnan(result))


def test_curve_that_is_a_single_point_gives_nan() -> None:
    single_point = np.zeros((3, 3))
    assert np.all(np.isnan(winding_pack_normal(single_point, 4, 0.0)))
    assert np.all(np.isnan(winding_pack_binormal(single_point, 4, 0.0)))
    assert np.all(
        np.isnan(winding_pack_magnetic_field(single_point, 4, 1.0, 0.1, 1.0, 0.0, 0.0, 0.0))
    )
    assert np.all(np.isnan(winding_pack_peak_field(single_point, 4, 1.0, 0.1, 1.0, 0.0, 3)))


@pytest.mark.parametrize("point_count", [0, -2])
def test_no_points_give_empty_results(point_count: int) -> None:
    vector_results = [
        winding_pack_normal(GENERAL_CURVE, point_count, 0.0),
        winding_pack_binormal(GENERAL_CURVE, point_count, 0.0),
        winding_pack_self_magnetic_field(GENERAL_CURVE, point_count, 1.0, 0.1, 1.0),
        winding_pack_self_force_per_length(GENERAL_CURVE, point_count, 1.0, 0.1, 1.0),
        winding_pack_magnetic_field(GENERAL_CURVE, point_count, 1.0, 0.1, 1.0, 0.0, 0.0, 0.0),
    ]
    for result in vector_results:
        assert result.shape == (0, 3)
    assert winding_pack_peak_field(GENERAL_CURVE, point_count, 1.0, 0.1, 1.0, 0.0, 3).shape == (0,)


@pytest.mark.parametrize("wrong_shape", [(3,), (4, 2), (2, 3, 3)])
def test_wrong_shapes_raise(wrong_shape: tuple[int, ...]) -> None:
    wrong = np.ones(wrong_shape)
    message = "curve_coefficients must have shape"
    with pytest.raises(ValueError, match=message):
        winding_pack_normal(wrong, 4, 0.0)
    with pytest.raises(ValueError, match=message):
        winding_pack_binormal(wrong, 4, 0.0)
    with pytest.raises(ValueError, match=message):
        winding_pack_self_magnetic_field(wrong, 4, 1.0, 0.1, 1.0)
    with pytest.raises(ValueError, match=message):
        winding_pack_self_force_per_length(wrong, 4, 1.0, 0.1, 1.0)
    with pytest.raises(ValueError, match=message):
        winding_pack_magnetic_field(wrong, 4, 1.0, 0.1, 1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match=message):
        winding_pack_peak_field(wrong, 4, 1.0, 0.1, 1.0, 0.0, 3)
    with pytest.raises(ValueError, match="magnetic_field must have shape"):
        winding_pack_peak_field(GENERAL_CURVE, 4, 1.0, 0.1, 1.0, 0.0, 3, wrong)


@pytest.mark.parametrize(
    ("point_count", "wrong_shape"), [(8, (5,)), (8, (5, 8)), (8, (1,)), (1, (5,)), (0, (1,))]
)
def test_rotation_that_is_not_one_for_each_point_raises(
    point_count: int, wrong_shape: tuple[int, ...]
) -> None:
    # Item 7 of issue 118: some of these raised an error of JAX that did not name the
    # argument, and some returned as many results as the rotation had entries.
    wrong = np.full(wrong_shape, 0.1)
    message = "winding_pack_rotation must have shape"
    with pytest.raises(ValueError, match=message):
        winding_pack_normal(GENERAL_CURVE, point_count, wrong)
    with pytest.raises(ValueError, match=message):
        winding_pack_binormal(GENERAL_CURVE, point_count, wrong)
    with pytest.raises(ValueError, match=message):
        winding_pack_magnetic_field(GENERAL_CURVE, point_count, 1.0, 0.1, 1.0, wrong, 0.0, 0.0)
    with pytest.raises(ValueError, match=message):
        winding_pack_peak_field(GENERAL_CURVE, point_count, 1.0, 0.1, 1.0, wrong, 3)


@pytest.mark.parametrize(("point_count", "wrong_shape"), [(8, (5, 3)), (1, (5, 3)), (8, (8, 2))])
def test_field_that_is_not_one_for_each_point_raises(
    point_count: int, wrong_shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="magnetic_field must have shape"):
        winding_pack_peak_field(
            GENERAL_CURVE, point_count, 1.0, 0.1, 1.0, 0.0, 3, np.ones(wrong_shape)
        )


def test_rotation_at_each_point_and_one_rotation_give_the_same_frame() -> None:
    # A scalar stands for every point: both are accepted, and agree.
    at_each_point = np.full(8, PACK_ROTATION)
    for function in (winding_pack_normal, winding_pack_binormal):
        assert_allclose(
            function(GENERAL_CURVE, 8, at_each_point),
            function(GENERAL_CURVE, 8, PACK_ROTATION),
            rtol=1e-15,
        )


def test_uniform_field_is_the_same_field_at_each_point() -> None:
    uniform = np.array([[0.3, -0.2, 0.5]])
    assert_allclose(
        winding_pack_peak_field(GENERAL_CURVE, 8, 1.0e5, 0.1, 1.0, 0.0, 3, uniform),
        winding_pack_peak_field(
            GENERAL_CURVE, 8, 1.0e5, 0.1, 1.0, 0.0, 3, np.tile(uniform, (8, 1))
        ),
        rtol=1e-15,
    )


# Comparison with SIMSOPT 1.11.1. The expected values are copied from the output of
# validation/simsopt_winding_pack.py, the script of section 5.1 of docs/validation.md,
# where the tolerances were fixed before the script was run. They are at points 0, 8,
# ..., 56 of 64 on GENERAL_CURVE, with 300 kA in a winding pack of 0.06 m by 0.04 m
# turned by 0.6 rad.

SIMSOPT_SELF_FIELD: FloatArray = np.array(
    [
        [-0.08488879587547812, -0.04978670512268255, 0.14538799761846374],
        [-0.05642772828068973, -0.01663682425216522, 0.11201603301392549],
        [-0.00848106914899798, 0.04099081017722206, 0.06816808349568096],
        [0.00802969568450328, 0.08618151301832791, 0.09968173534761011],
        [0.08612041581853047, 0.08333095182648277, 0.13240553976490205],
        [0.04906789610673632, 0.02796027560551486, 0.08613807596701832],
        [0.02281904137926181, -0.0545441032207867, 0.09170090994480999],
        [0.00264931201463496, -0.05891614752957655, 0.08555976042098701],
    ]
)
SIMSOPT_SELF_FORCE: FloatArray = np.array(
    [
        [44977.310728848075, -18891.48224614098, 19792.04020074273],
        [12282.350739875365, 33993.09953668947, 11235.912744915828],
        [3291.2816446662255, 20385.32262879379, -11848.613920798407],
        [-23755.91331691283, 24892.30146972989, -19607.43802976219],
        [-45978.295055652976, 4379.125074772236, 27149.568171805637],
        [-10453.508900168203, -25148.5389560786, 14117.935132634198],
        [-5503.550146432484, -28210.039316059243, -15409.940410010939],
        [20691.518691436137, -18869.15266903783, -13633.933355326066],
    ]
)
SIMSOPT_NORMAL: FloatArray = np.array(
    [
        [0.7148454382758026, -0.4218305908965348, 0.5577230064827485],
        [0.22252752389882072, 0.8629778358299006, 0.4535975705113522],
        [-0.080277539943777, 0.9539575522342861, 0.2889991437975973],
        [-0.4002910304188085, 0.9025810329716083, 0.15847577065959692],
        [-0.6992903237330192, 0.20286577472816592, 0.685447678949539],
        [-0.2666805055956486, -0.7871959943082077, 0.5560611247698954],
        [0.1112616116076675, -0.9436992886703829, 0.3115325125014692],
        [0.4726562915954294, -0.8459931873212427, 0.24676214665402224],
    ]
)
SIMSOPT_BINORMAL: FloatArray = np.array(
    [
        [0.6767482895717515, 0.2164836116990565, -0.7036665392268137],
        [0.5596560930621034, 0.26789369735060775, -0.78423084893307],
        [0.2553208851679096, 0.2999416418824985, -0.9191551866044743],
        [-0.4500005915110851, -0.0429564562521423, -0.8919945125985537],
        [-0.6928097077808486, -0.42854600569172113, -0.579968128271103],
        [-0.6085032931230577, -0.3098958588876554, -0.7305397312279985],
        [-0.31740041860111967, -0.33080455341940745, -0.8887211720831346],
        [0.4668948273665205, 0.00291613042409719, -0.8843080438182934],
    ]
)
SIMSOPT_POINT_COUNT = 64


def largest_relative_difference(computed: jax.Array, reference: FloatArray) -> float:
    """Largest difference at a compared point over the largest reference magnitude."""
    difference = np.linalg.norm(np.asarray(computed)[::8] - reference, axis=-1)
    return float(np.max(difference) / np.max(np.linalg.norm(reference, axis=-1)))


def test_self_field_and_self_force_match_simsopt() -> None:
    arguments = (GENERAL_CURVE, SIMSOPT_POINT_COUNT, COIL_CURRENT, PACK_WIDTH, PACK_RATIO)
    self_field = winding_pack_self_magnetic_field(*arguments)
    self_force = winding_pack_self_force_per_length(*arguments)
    assert largest_relative_difference(self_field, SIMSOPT_SELF_FIELD) < 1e-8
    assert largest_relative_difference(self_force, SIMSOPT_SELF_FORCE) < 1e-8


def test_frame_matches_simsopt() -> None:
    arguments = (GENERAL_CURVE, SIMSOPT_POINT_COUNT, PACK_ROTATION)
    assert largest_relative_difference(winding_pack_normal(*arguments), SIMSOPT_NORMAL) < 1e-10
    assert largest_relative_difference(winding_pack_binormal(*arguments), SIMSOPT_BINORMAL) < 1e-10


# The centre, the middle of a side, a place inside and a corner of the winding pack, as
# offsets along its normal and its binormal, in m.
TANGENTIAL_OFFSETS = [(0.0, 0.0), (0.03, 0.0), (-0.012, 0.016), (0.03, -0.02)]


@pytest.mark.parametrize(("normal_offset", "binormal_offset"), TANGENTIAL_OFFSETS)
def test_field_along_the_tangent_is_that_of_the_self_field_of_simsopt(
    normal_offset: float, binormal_offset: float
) -> None:
    # Of the four terms of Eq. (16) of arXiv:2310.12087 the regularized field alone has
    # a component along the tangent: the other three are along the normal and the
    # binormal of the winding pack. Anywhere in a cross-section the field of the model
    # along the tangent is therefore that of the regularized field, which SIMSOPT
    # gives. With the tangent as the cross product of SIMSOPT's normal and binormal, it
    # is 5.2e-3, -9.5e-3, -1.0e-2, -1.1e-3, 8.4e-5, -1.2e-2, -9.4e-3 and 4.5e-3 T at the
    # eight points. The tolerance is that of the self-field in section 5.1 of
    # docs/validation.md: 1e-8 of the largest magnitude of SIMSOPT's field.
    tangent = np.cross(SIMSOPT_NORMAL, SIMSOPT_BINORMAL)
    field = np.asarray(
        winding_pack_magnetic_field(
            GENERAL_CURVE,
            SIMSOPT_POINT_COUNT,
            COIL_CURRENT,
            PACK_WIDTH,
            PACK_RATIO,
            PACK_ROTATION,
            normal_offset,
            binormal_offset,
        )
    )[::8]
    expected = np.sum(SIMSOPT_SELF_FIELD * tangent, axis=-1)
    tolerance = 1e-8 * np.max(np.linalg.norm(SIMSOPT_SELF_FIELD, axis=-1))
    assert_allclose(np.sum(field * tangent, axis=-1), expected, rtol=0.0, atol=tolerance)


@pytest.mark.parametrize(("normal_offset", "binormal_offset"), TANGENTIAL_OFFSETS)
def test_field_along_the_tangent_vanishes_on_a_planar_coil(
    normal_offset: float, binormal_offset: float
) -> None:
    # At a point of a centre line that lies in a plane the Biot-Savart integrand is
    # normal to the plane, and the tangent lies in it: the regularized field has no
    # component along the tangent, and the model has none anywhere in a cross-section.
    # What is left is rounding, held to 1e-12 of the largest field strength.
    point_count = 32
    tangent = np.asarray(curve_tangent(ELLIPSE, point_count))
    field = np.asarray(
        winding_pack_magnetic_field(
            ELLIPSE, point_count, COIL_CURRENT, *BUNDLE_PACK, normal_offset, binormal_offset
        )
    )
    rounding = 1e-12 * np.max(np.linalg.norm(field, axis=-1))
    assert_allclose(np.sum(field * tangent, axis=-1), 0.0, atol=rounding)
