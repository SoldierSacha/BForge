"""Tests of the closed field line of the coils of a stellarator, and of what makes it an axis.

The line is found by `bforge._axis`, which `stellarator_coils` takes the field strength and
the residue from. Section 20.1 of ``docs/validation.md`` has the cases and the tolerances.
Expected values come from five places, and none from the module:

- a field line that SciPy follows through a Biot-Savart sum written out here. By the
  symmetry of a stellarator a line that crosses the half line ``phi = 0``, ``Z = 0`` and
  comes to ``Z = 0`` again half a field period later is closed (S. R. Hudson, thesis
  (1997), section 3.1). The lines beside it are followed with it through a whole field
  period, by the derivatives of that sum, and the trace of their map gives the residue
  (Eq. (1.29) of the same thesis);
- a closed form for a hyperbolic line: circular coils about the circle on which the
  vertical field of two loops about the ``z`` axis vanishes, in complete elliptic
  integrals;
- symmetry: where the plane of each coil is a mirror plane of all of them, every line closes,
  and in a vertical field of one sign none does;
- the Legendre series of a sine, for the ripple of coils that the rule on the points of a line
  refuses;
- polynomials, for the sums over the points of a line, and `surface_position`, for the line
  that the search starts from.

Of the invariants CLAUDE.md lists, two apply and are tested: the axis and the residue do not
depend on the size of the currents and the axis scales with the coils, and the axis has the
symmetry of a stellarator by construction, which the first test checks against the line of
SciPy. Divergence and the far field do not apply to a line.

What the solver gives where there is no axis is ``nan``, which `assert_allclose` takes for
equal to ``nan``. The tests that compare two of its results do not (``equal_nan=False``).
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ellipe, ellipk, spherical_jn

from bforge import (
    MU_0,
    _axis,
    surface_position,
    symmetric_coil_currents,
    symmetric_coil_set,
)

FloatArray = NDArray[np.float64]

POINT_COUNT = 64
VERTICAL: FloatArray = np.array([0.0, 0.0, 1.0])


def directions(toroidal_angle: float) -> FloatArray:
    """The unit vectors away from the z axis, around it and along it, one in each row."""
    cosine, sine = np.cos(toroidal_angle), np.sin(toroidal_angle)
    return np.array([[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def circle_about(
    toroidal_angle: float, radius: float, centre: ArrayLike = (1.0, 0.0)
) -> FloatArray:
    """A circular coil in the plane through the z axis, about a point at R and Z in m."""
    radial, _, vertical = directions(toroidal_angle)
    distance, height = np.asarray(centre)
    return np.stack([distance * radial + height * vertical, -radius * vertical, radius * radial])


def base_coil(
    toroidal_angle: float, sine_two: ArrayLike, cosine_two: ArrayLike, radius: float
) -> FloatArray:
    """A coil around the circle R = 1 m, z = 0, as ``base_coil`` of ``tests/test_coils.py``."""
    second_harmonics = np.stack([np.asarray(sine_two), np.asarray(cosine_two)])
    return np.concatenate(
        [circle_about(toroidal_angle, radius), second_harmonics @ directions(toroidal_angle)]
    )


class CoilCase(NamedTuple):
    """The coils of half a field period, whose symmetry gives those of the torus."""

    base_coils: FloatArray
    """Their coefficients, in m, of shape ``(C, M, 3)``."""
    base_currents: FloatArray
    """Their currents, in A, of shape ``(C,)``."""
    field_periods: int
    """Number of field periods."""

    def coils(self) -> FloatArray:
        """The coefficients of every coil of the torus, in m."""
        return np.asarray(symmetric_coil_set(self.base_coils, self.field_periods))

    def currents(self) -> FloatArray:
        """The current of every coil of the torus, in A."""
        return np.asarray(symmetric_coil_currents(self.base_currents, self.field_periods))


def two_coils(
    first: tuple[ArrayLike, ArrayLike],
    second: tuple[ArrayLike, ArrayLike],
    currents: tuple[float, float] = (1.0e5, 1.3e5),
    radius: float = 0.5,
) -> CoilCase:
    """Two coils in half of one of two field periods, each from its second harmonics.

    These are the sine and the cosine coefficient that `base_coil` takes, in m. The currents
    are in A.
    """
    coils = [base_coil(np.pi / 8.0, *first, radius), base_coil(3.0 * np.pi / 8.0, *second, radius)]
    return CoilCase(np.stack(coils), np.array(currents), 2)


# The two coils of section 18.1, whose currents differ. Their closed line is an axis.
TWO_COILS = two_coils(
    ([0.0, 0.06, 0.0], [0.03, 0.06, 0.0]),
    ([0.0, -0.06, 0.02], [0.0, 0.06, 0.0]),
)
# Those of section 14.1, with other second harmonics. Their closed line is hyperbolic.
HYPERBOLIC_COILS = two_coils(
    ([0.0, 0.05, 0.0], [0.03, 0.0, 0.0]),
    ([0.0, -0.03, 0.02], [0.0, 0.04, 0.0]),
)
# Two coils between which lines come within half a millimetre of closing, and none closes.
NEARLY_CLOSING_COILS = two_coils(
    ([0.0, 0.1, 0.0], [0.02, 0.0, 0.0]),
    ([0.0, -0.1, 0.02], [0.02, 0.02, 0.0]),
    radius=0.4,
)
# Two coils drawn at random, whose closed line passes 0.031 m from the centre line of one of
# them. The points of the solver do not resolve the field there: without the rule that says so
# it would give a residue of 171. And the centre line of their boundary, of the toroidal orders
# to 4.
CLOSE_COILS = CoilCase(
    np.array(
        [
            [
                [0.992, 0.147, 0.01],
                [0.006, 0.015, -0.185],
                [0.181, 0.01, -0.011],
                [0.0, -0.01, -0.007],
                [-0.012, -0.013, -0.025],
                [0.057, 0.062, 0.016],
                [-0.038, 0.036, 0.149],
            ],
            [
                [0.901, 0.457, 0.008],
                [0.024, 0.005, -0.179],
                [0.156, 0.087, -0.019],
                [-0.026, -0.001, 0.007],
                [-0.001, -0.01, 0.033],
                [0.01, 0.139, -0.045],
                [-0.093, 0.033, 0.114],
            ],
        ]
    ),
    np.array([1.39e5, 7.3e4]),
    5,
)
CLOSE_CENTRE_LINE: FloatArray = np.concatenate(
    [
        np.zeros((4, 2)),
        [[0.768, 0.0], [0.154, -0.041], [-0.038, -0.01], [-0.011, 0.016], [0.019, 0.006]],
    ]
)
# A loop of radius 1 m about the z axis at the height 0.8 m: the symmetry adds one at -0.8 m.
LOOP_HEIGHT = 0.8
LOOP: FloatArray = np.array([[0.0, 0.0, LOOP_HEIGHT], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
# The centre line R = 1 m, Z = 0 of a boundary, as the terms of the poloidal order 0 of
# `plasma_surface_coefficients`: one toroidal order, R and Z. And its minor radius, in m.
CIRCLE: FloatArray = np.array([[1.0, 0.0]])
MINOR_RADIUS = 0.2


def leaning_coils(lean: float) -> CoilCase:
    """Two coils with second harmonics of one size in m along the toroidal direction.

    The residue grows with them and is above 1 from 0.183 m on. The lines beside the closed
    line then run away from it, on the other side after each field period.
    """
    return two_coils(
        ([0.0, lean, 0.0], [0.0, lean, 0.0]),
        ([0.0, -lean, 0.0], [0.0, lean, 0.0]),
        currents=(1.0e5, 1.0e5),
    )


def wound_circles(winding_radius: float) -> CoilCase:
    """Circles whose centres wind about the circle R = 1 m once in each of three periods."""
    circles = []
    for angle in (np.arange(3) + 0.5) * np.pi / 9.0:
        distance = 1.0 + winding_radius * np.cos(3.0 * angle)
        height = winding_radius * np.sin(3.0 * angle)
        circles.append(circle_about(angle, 0.4, [distance, height]))
    return CoilCase(np.stack(circles), np.full(3, 1.0e5), 3)


def even_circles(
    count: int, field_periods: int, radius: float, major_radius: float = 1.0
) -> FloatArray:
    """Circles evenly spaced over half a field period, about the circle R at the height zero."""
    angles = (np.arange(count) + 0.5) * np.pi / (count * field_periods)
    return np.stack([circle_about(angle, radius, [major_radius, 0.0]) for angle in angles])


class Axis(NamedTuple):
    """What the solver gives for the coils of a torus."""

    position: jax.Array
    """Points of the axis, in m, of shape ``(K, 3)``."""
    line_element: jax.Array
    """The piece of the axis that each point stands for, in m, of shape ``(K, 3)``."""
    residue: jax.Array
    """Residue of the closed line, dimensionless, a scalar."""


def axis_of(
    coils: ArrayLike,
    currents: ArrayLike,
    field_periods: int,
    centre_line: ArrayLike = CIRCLE,
    minor_radius: ArrayLike = MINOR_RADIUS,
) -> Axis:
    """The axis of the coils of a torus, looked for within the minor radius of a centre line."""
    return Axis(
        *_axis.magnetic_axis(
            jnp.asarray(coils),
            POINT_COUNT,
            jnp.asarray(currents),
            field_periods,
            jnp.asarray(centre_line),
            jnp.asarray(minor_radius),
        )
    )


def axis_of_case(
    case: CoilCase, centre_line: ArrayLike = CIRCLE, minor_radius: ArrayLike = MINOR_RADIUS
) -> Axis:
    """The same for the coils of a case."""
    return axis_of(case.coils(), case.currents(), case.field_periods, centre_line, minor_radius)


def is_axis(axis: Axis) -> bool:
    """Tell whether an axis was found, whose points are all finite or all ``nan``."""
    is_finite = np.isfinite(np.concatenate([axis.position, axis.line_element]))
    assert np.all(is_finite == is_finite[0, 0])
    return bool(is_finite[0, 0])


# ----------------------------------------------------------------------------------
# The reference: a field line by SciPy, with the map of the lines beside it.
# ----------------------------------------------------------------------------------

Sources = tuple[FloatArray, FloatArray]


def sources(coils: FloatArray, currents: FloatArray) -> Sources:
    """The points of every coil and their derivatives times the currents, by NumPy alone."""
    parameter = 2.0 * np.pi * np.arange(POINT_COUNT) / POINT_COUNT
    positions, flows = [], []
    for coil, current in zip(coils, currents, strict=True):
        position = np.tile(coil[0], (POINT_COUNT, 1))
        velocity = np.zeros((POINT_COUNT, 3))
        for order in range(1, coil.shape[0] // 2 + 1):
            sine, cosine = np.sin(order * parameter), np.cos(order * parameter)
            position += np.outer(sine, coil[2 * order - 1]) + np.outer(cosine, coil[2 * order])
            velocity += order * (
                np.outer(cosine, coil[2 * order - 1]) - np.outer(sine, coil[2 * order])
            )
        positions.append(position)
        flows.append(current * velocity)
    return np.concatenate(positions), np.concatenate(flows)


def line_rate(
    angle: float, state: FloatArray, position: FloatArray, flow: FloatArray
) -> FloatArray:
    """Rates with the toroidal angle of R, Z, the length and the map of the lines beside.

    The field is the sum of ``f x d / |d|^3`` over the points of the coils, but for a factor
    that a line does not depend on, and its derivative along a direction ``e`` that of
    ``f x e / |d|^3 - 3 (d . e) f x d / |d|^5``. The slope of a line is ``R (B_R, B_Z) /
    B_phi``, and the map ``M`` of the lines beside it, whose rows follow the length in the
    state, obeys ``dM / dphi = A M`` with the derivatives ``A`` of the slope.
    """
    axes = directions(angle)
    separation = state[0] * axes[0] + state[1] * VERTICAL - position
    distance = np.linalg.norm(separation, axis=1)[:, None]
    kernel = np.cross(flow, separation) / distance**3
    field = axes @ np.sum(kernel, axis=0)
    slope = state[0] * field[[0, 2]] / field[1]
    slope_changes = []
    for direction in (axes[0], VERTICAL):
        along = (separation @ direction)[:, None]
        kernel_change = np.cross(flow, direction) / distance**3 - 3.0 * along * kernel / distance**2
        field_change = axes @ np.sum(kernel_change, axis=0)
        slope_changes.append((state[0] * field_change[[0, 2]] - slope * field_change[1]) / field[1])
    # The distance from the z axis is a factor of the slope too.
    slope_changes[0] += field[[0, 2]] / field[1]
    map_rate = np.stack(slope_changes, axis=1) @ state[3:].reshape(2, 2)
    length_rate = np.sqrt(state[0] ** 2 + slope @ slope)
    return np.concatenate([slope, [length_rate], map_rate.ravel()])


def followed(case_sources: Sources, start_distance: float, angles: FloatArray) -> FloatArray:
    """R, Z, the length and the map at some angles, of the line through R, Z = 0 at phi = 0."""
    line = solve_ivp(
        line_rate,
        (0.0, float(angles[-1])),
        [start_distance, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        method="DOP853",
        t_eval=angles,
        args=case_sources,
        rtol=1e-12,
        atol=1e-14,
    )
    return np.asarray(line.y)


def closed_line_start(case: CoilCase, lower: float, upper: float) -> tuple[Sources, float]:
    """The sources of a case, and where between two distances its closed line starts, in m."""
    case_sources = sources(case.coils(), case.currents())
    half_period = np.array([np.pi / case.field_periods])
    start = brentq(
        lambda distance: followed(case_sources, distance, half_period)[1, -1],
        lower,
        upper,
        xtol=1e-14,
    )
    return case_sources, float(start)


def residue_by_scipy(case: CoilCase, lower: float, upper: float) -> float:
    """The residue of that line, (2 - trace) / 4 with the map of a whole field period."""
    case_sources, start = closed_line_start(case, lower, upper)
    after_a_period = followed(case_sources, start, np.array([2.0 * np.pi / case.field_periods]))
    return float((2.0 - after_a_period[3, -1] - after_a_period[6, -1]) / 4.0)


def length_of(line_element: ArrayLike, field_periods: int) -> float:
    """Length of a closed line of which the pieces in half a field period are given, in m."""
    pieces = np.linalg.norm(np.asarray(line_element), axis=1)
    return float(2.0 * field_periods * np.sum(pieces))


# ----------------------------------------------------------------------------------
# The closed line, and whether it is an axis.
# ----------------------------------------------------------------------------------


def test_axis_is_the_closed_line_that_scipy_follows() -> None:
    position, line_element, _ = axis_of_case(TWO_COILS)
    toroidal_angle = np.arctan2(position[:, 1], position[:, 0])
    half_period = np.pi / TWO_COILS.field_periods

    case_sources, start = closed_line_start(TWO_COILS, 0.95, 1.01)
    line = followed(case_sources, start, np.append(toroidal_angle, half_period))
    assert_allclose(np.hypot(position[:, 0], position[:, 1]), line[0, :-1], rtol=0, atol=1e-8)
    assert_allclose(position[:, 2], line[1, :-1], rtol=0, atol=1e-8)
    length = length_of(line_element, TWO_COILS.field_periods)
    assert_allclose(length, 2.0 * TWO_COILS.field_periods * line[2, -1], rtol=1e-8)
    # The centre line, a circle of radius 1 m, is 3.2% longer: it is no axis.
    assert length < 0.97 * 2.0 * np.pi


@pytest.mark.parametrize(
    ("case", "bracket", "tolerance", "has_axis"),
    [
        (TWO_COILS, (0.95, 1.01), 1e-5, True),
        (HYPERBOLIC_COILS, (0.95, 1.01), 1e-5, False),
        # On both sides of the upper end of 1, and further beyond it.
        (leaning_coils(0.18), (1.0, 1.075), 1e-5, True),
        (leaning_coils(0.185), (1.0, 1.075), 1e-5, False),
        (leaning_coils(0.2), (1.0, 1.075), 1e-5, False),
        # On both sides of the margin of 2.5e-7 on the residue, 1e-6 on the trace.
        (wound_circles(0.02), (0.95, 1.01), 1e-4, False),
        (wound_circles(0.03), (0.95, 1.01), 1e-4, True),
    ],
    ids=[
        "an axis",
        "hyperbolic",
        "just below 1",
        "just above 1",
        "above 1",
        "within the margin",
        "beyond the margin",
    ],
)
def test_residue_tells_an_axis_from_other_closed_lines(
    case: CoilCase, bracket: tuple[float, float], tolerance: float, has_axis: bool
) -> None:
    axis = axis_of_case(case)

    expected = residue_by_scipy(case, *bracket)
    assert_allclose(axis.residue, expected, rtol=tolerance)
    assert (2.5e-7 < expected < 1.0) == has_axis
    assert is_axis(axis) == has_axis


def test_residue_of_a_hyperbolic_line_has_a_closed_form() -> None:
    # Two loops of radius 1 m about the z axis at the heights 0.8 m and -0.8 m have no field
    # on one circle in the plane between them, and beside it the field `b dZ` along R and
    # `b dR` along Z, as its curl is zero. With the field `B` around the z axis of circular
    # coils about that circle, a line beside it obeys `dR' = k dZ` and `dZ' = k dR` with
    # `k = R b / B`, so that a turn has the trace `2 cosh(2 pi k)` and the residue
    # `-sinh(pi k)^2`.
    loop_current, circle_current, count = 2.0e5, 1.0e5, 30

    def vertical_field(distance: float) -> float:
        square = (1.0 + distance) ** 2 + LOOP_HEIGHT**2
        parameter = 4.0 * distance / square
        excess = (1.0 - distance**2 - LOOP_HEIGHT**2) / ((1.0 - distance) ** 2 + LOOP_HEIGHT**2)
        integrals = ellipk(parameter) + excess * ellipe(parameter)
        return float(MU_0 * loop_current / (np.pi * np.sqrt(square)) * integrals)

    null = brentq(vertical_field, 0.8, 2.0, xtol=1e-15)
    gradient = (vertical_field(null + 1e-5) - vertical_field(null - 1e-5)) / 2e-5
    toroidal_field = MU_0 * 2 * count * circle_current / (2.0 * np.pi * null)
    expected = -(np.sinh(np.pi * null * gradient / toroidal_field) ** 2)
    assert_allclose(expected, -0.0491740987, rtol=1e-8)

    case = CoilCase(
        np.concatenate([even_circles(count, 1, 0.4, null), LOOP[None]]),
        np.append(np.full(count, circle_current), loop_current),
        1,
    )
    axis = axis_of_case(case, np.array([[null, 0.0]]))
    assert_allclose(axis.residue, expected, rtol=1e-8)
    assert not is_axis(axis)


def test_even_circles_have_no_axis() -> None:
    # Each coil is its own mirror image in its plane, and so is the set: every line that
    # starts in the plane of a coil closes, and the residue is zero. With 36 of them the
    # field about the z axis has a ripple of 1.5e-5 along the circle R = 1 m: its amplitude
    # over its mean, from the sum of Biot and Savart.
    case = CoilCase(even_circles(6, 3, 0.4), np.full(6, 1.0e5), 3)
    position, flow = sources(case.coils(), case.currents())
    strength = []
    for angle in (0.0, np.pi / 36.0):
        radial, toroidal, _ = directions(angle)
        separation = radial - position
        cube = np.linalg.norm(separation, axis=1)[:, None] ** 3
        strength.append(toroidal @ np.sum(np.cross(flow, separation) / cube, axis=0))
    ripple = abs(strength[0] - strength[1]) / abs(strength[0] + strength[1])
    assert_allclose(ripple, 1.5e-5, rtol=0.02)

    for distance in (1.0, 1.05):
        axis = axis_of_case(case, np.array([[distance, 0.0]]))
        assert_allclose(axis.residue, 0.0, atol=1e-12)
        assert not is_axis(axis)


def test_lines_that_all_climb_have_no_closed_line_among_them() -> None:
    # Between two loops of radius 1 m about the z axis the vertical field has one sign from
    # that axis out to more than 0.8 m, so that no line of circles about R = 0.6 m comes
    # back to its height. The minor radius of 5 m leaves the search all the room it wants.
    case = CoilCase(
        np.concatenate([even_circles(30, 1, 0.25, 0.6), LOOP[None]]),
        np.append(np.full(30, 1.0e5), 5.0e4),
        1,
    )
    axis = axis_of_case(case, np.array([[0.6, 0.0]]), 5.0)

    assert np.isnan(axis.residue)
    assert not is_axis(axis)


def test_lines_that_nearly_close_have_no_closed_line_among_them() -> None:
    # Half a field period on, every line that starts within the minor radius of 0.3 m is
    # above its height: by 0.4 mm where it is the least. The search has nowhere to settle.
    case_sources = sources(NEARLY_CLOSING_COILS.coils(), NEARLY_CLOSING_COILS.currents())
    height = [
        followed(case_sources, distance, np.array([np.pi / 2.0]))[1, -1]
        for distance in np.linspace(0.7, 1.3, 13)
    ]
    assert 0.0 < min(height) < 1e-3

    axis = axis_of_case(NEARLY_CLOSING_COILS, minor_radius=0.3)
    assert np.isnan(axis.residue)
    assert not is_axis(axis)


def test_axis_further_from_the_centre_line_than_the_minor_radius_is_none() -> None:
    case_sources, start = closed_line_start(TWO_COILS, 0.95, 1.01)
    line = followed(case_sources, start, np.linspace(0.0, np.pi / 2.0, 65))
    farthest = float(np.max(np.hypot(line[0] - 1.0, line[1])))
    assert_allclose(farthest, 0.04266, rtol=1e-3)

    beyond, within = (axis_of_case(TWO_COILS, minor_radius=radius) for radius in (0.04, 0.045))
    assert np.isnan(beyond.residue)
    assert not is_axis(beyond)
    assert np.isfinite(within.residue)
    assert is_axis(within)


def test_line_too_close_to_a_coil_for_its_points_is_none() -> None:
    # The closed line is hyperbolic, and the solver says neither that nor anything else.
    residue = residue_by_scipy(CLOSE_COILS, 0.889, 0.89)
    assert_allclose(residue, -0.50820, rtol=1e-4)

    axis = axis_of_case(CLOSE_COILS, CLOSE_CENTRE_LINE, 0.15)
    assert np.isnan(axis.residue)
    assert not is_axis(axis)


def test_line_on_too_few_points_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    # On 20 points in half a field period the field along the axis of the two coils is not
    # resolved. On 24 it is, by little, and the residue is that of the 96 of the solver.
    residue = axis_of_case(TWO_COILS).residue
    monkeypatch.setattr(_axis, "_LEAST_POINTS", 1)

    monkeypatch.setattr(_axis, "_HALF_TURN_POINTS", 40)
    assert np.isnan(axis_of_case(TWO_COILS).residue)
    monkeypatch.setattr(_axis, "_HALF_TURN_POINTS", 48)
    assert_allclose(axis_of_case(TWO_COILS).residue, residue, rtol=1e-8, equal_nan=False)


def test_line_whose_points_do_not_resolve_a_ripple_is_none() -> None:
    # Between 84 even circles every line closes, and the derivatives of its slopes are the
    # ripple of the coils alone, which goes as sin(84 phi). Over half a turn that is
    # sin(42 pi x), with x from -1 to 1, whose Legendre coefficient of the odd order n is
    # (2 n + 1) j_n(42 pi) but for its sign, by the imaginary part of DLMF Eq. 10.60.7. The
    # last quarter of the orders of 192 points has 7.3e-3 of the largest coefficient. That is
    # above the 1e-3 that a line may have, however small the ripple is: 1e-10 here.
    order = np.arange(1, 192, 2)
    size = np.abs((2 * order + 1) * spherical_jn(order, 42.0 * np.pi))
    assert_allclose(np.max(size[order >= 144]) / np.max(size), 7.3e-3, rtol=0.01)

    axis = axis_of_case(CoilCase(even_circles(42, 1, 0.4), np.full(42, 1.0e5), 1))
    assert np.isnan(axis.residue)
    assert not is_axis(axis)


# ----------------------------------------------------------------------------------
# Where the search starts, how far it goes, and the sums over the points.
# ----------------------------------------------------------------------------------


def test_axis_takes_a_centre_line_of_any_order() -> None:
    # A centre line of twenty toroidal orders, and one with the same curve split between the
    # orders n and -n, start the solve of the same closed line.
    many = np.zeros((41, 2))
    many[20] = [1.0, 0.0]
    many[21] = [0.005, -0.01]
    many[19] = [0.005, 0.01]
    many[0] = [1e-4, 1e-4]
    split = np.array([[0.0, 0.02], [1.0, 0.0], [0.01, 0.0]])
    expected = axis_of_case(TWO_COILS).position

    for centre_line in (many, split):
        position = axis_of_case(TWO_COILS, centre_line).position
        assert_allclose(position, expected, rtol=0, atol=1e-12, equal_nan=False)


def test_search_starts_on_the_centre_line_of_the_boundary() -> None:
    # The points of a boundary that has the poloidal order 0 alone, and is that line. They
    # are at the middles of seven parts of half a field period. The terms of the orders n
    # and -n are all different.
    centre_line = np.array([[0.02, -0.01], [0.03, 0.04], [1.0, 0.0], [0.05, -0.06], [0.07, 0.08]])
    position = np.asarray(surface_position(centre_line[None], 2, 1, 7))

    place = _axis._centre_line_places(jnp.asarray(centre_line), (jnp.arange(7) + 0.5) / 7.0)

    assert_allclose(place[:, 0], np.hypot(position[:, 0], position[:, 1]), rtol=1e-13)
    assert_allclose(place[:, 1], position[:, 2], rtol=1e-12)


def test_search_reaches_an_axis_that_whole_steps_of_newton_run_away_from() -> None:
    # The axis of circles that wind about the circle R = 1 m by 0.2 m, from that circle and
    # from one of 1.06 m, from which the lines of whole steps leave the coils.
    case = wound_circles(0.2)
    position = axis_of_case(case).position

    from_further_out = axis_of_case(case, np.array([[1.06, 0.0]])).position
    assert_allclose(from_further_out, position, rtol=0, atol=1e-11, equal_nan=False)


def test_sums_over_the_points_integrate_a_polynomial_and_give_its_series() -> None:
    # Over half of one of three field periods, with x from -1 to 1: the integrals of x^5
    # from the start to each point and over the whole, and x^3 = (3 P_1 + 2 P_3) / 5.
    half_period = _axis._half_period(3)
    place = 2.0 * np.asarray(half_period.fraction) - 1.0
    half_span = np.pi / 6.0

    assert place.size == 64
    assert_allclose(
        half_period.integral @ place**5, half_span * (place**6 - 1.0) / 6.0, rtol=0, atol=1e-14
    )
    assert_allclose(half_period.weight @ place**4, half_span * 2.0 / 5.0, rtol=1e-13)
    series = np.zeros(64)
    series[[1, 3]] = [0.6, 0.4]
    assert_allclose(half_period.legendre @ place**3, series, rtol=0, atol=1e-12)
    # Never fewer than 48 points, however many field periods share the half turn.
    assert _axis._half_period(12).weight.size == 48


@pytest.mark.parametrize("sense", [1.0, -1.0], ids=["turning", "running away"])
def test_one_pass_solves_slopes_that_are_linear(sense: float) -> None:
    # With dR/dphi = -s k Z and dZ/dphi = k (R - 1 m) the closed line is R = 1 m, Z = 0.
    # The lines beside it turn about it by the angle k phi for s = 1, and run away from it as
    # cosh(k phi) for s = -1, so that half of one of two field periods, the angle pi / 2, has
    # the residue sin(k pi / 2)^2 or -sinh(k pi / 2)^2. The pass starts from another line.
    rate = 0.7
    half_period = _axis._half_period(2)
    count = half_period.weight.size
    matrix = rate * jnp.array([[0.0, -sense], [1.0, 0.0]])

    def slopes(place: jax.Array) -> tuple[jax.Array, jax.Array]:
        offset = place - jnp.array([1.0, 0.0])
        return offset @ matrix.T, jnp.broadcast_to(matrix, (count, 2, 2))

    line = jnp.tile(jnp.array([1.1, 0.0]), (count + 1, 1))
    improved = _axis._newton_pass(slopes, half_period, jnp.asarray(1.0), line)

    angle = 0.5 * np.pi * rate
    residue = np.sin(angle) ** 2 if sense > 0.0 else -(np.sinh(angle) ** 2)
    assert_allclose(improved.residue, residue, rtol=1e-12)
    expected = np.tile([1.0, 0.0], (count + 1, 1))
    assert_allclose(improved.line, expected, rtol=0, atol=1e-13)
    assert_allclose(improved.move, 0.1, rtol=1e-12)
    # With a largest move of 0.02 m every point goes a fifth of the way.
    shortened = _axis._newton_pass(slopes, half_period, jnp.asarray(0.02), line)
    assert_allclose(shortened.line, line + 0.2 * (expected - line), rtol=0, atol=1e-13)


@pytest.mark.parametrize(("end_height", "closes"), [(5e-7, True), (2e-6, False)])
def test_line_closes_if_it_ends_within_a_millionth_of_its_distance_from_its_height(
    monkeypatch: pytest.MonkeyPatch, end_height: float, closes: bool
) -> None:
    # Slopes made up so that every line climbs by the same height in half a field period, from
    # any start: dR/dphi = 0.1 (R - 1 m) and dZ/dphi constant. No start closes better than
    # another, so the search stays on the line from the centre line, at 1 m from the z axis.
    def slopes(
        _coils: jax.Array,
        _point_count: int,
        _currents: jax.Array,
        half_period: _axis._HalfPeriod,
        place: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        climb = end_height / jnp.sum(half_period.weight)
        slope = jnp.stack([0.1 * (place[:, 0] - 1.0), jnp.full(place.shape[0], climb)], axis=1)
        return slope, jnp.tile(jnp.array([[0.1, 0.0], [0.0, 0.0]]), (place.shape[0], 1, 1))

    monkeypatch.setattr(_axis, "_line_slopes", slopes)
    axis = axis_of_case(TWO_COILS)

    assert_allclose(axis.residue, 0.0 if closes else np.nan, rtol=0, atol=1e-15)
    assert not is_axis(axis)


def test_passes_and_points_of_the_line_leave_room(monkeypatch: pytest.MonkeyPatch) -> None:
    # The line that ten passes find is the one of the 43 that are allowed, and that on half
    # as many points again is the same line, 1e-11 of the radius.
    _, line_element, residue = axis_of_case(TWO_COILS)
    length = length_of(line_element, TWO_COILS.field_periods)

    monkeypatch.setattr(_axis, "_SEARCH_PASSES", 7)
    _, in_ten_passes, same_residue = axis_of_case(TWO_COILS)
    assert_allclose(in_ten_passes, line_element, rtol=0, atol=1e-14, equal_nan=False)
    assert_allclose(same_residue, residue, rtol=1e-11, equal_nan=False)

    monkeypatch.setattr(_axis, "_HALF_TURN_POINTS", 288)
    _, on_more_points, same_residue = axis_of_case(TWO_COILS)
    assert on_more_points.shape == (144, 3)
    assert_allclose(
        length_of(on_more_points, TWO_COILS.field_periods), length, rtol=1e-11, equal_nan=False
    )
    assert_allclose(same_residue, residue, rtol=1e-9, equal_nan=False)


def test_axis_of_a_resized_coil_set_is_resized_whatever_the_currents() -> None:
    position, line_element, residue = axis_of_case(TWO_COILS)

    resized = axis_of(
        7.0 * TWO_COILS.coils(),
        -40.0 * TWO_COILS.currents(),
        TWO_COILS.field_periods,
        7.0 * CIRCLE,
        7.0 * MINOR_RADIUS,
    )
    assert_allclose(resized.position, 7.0 * position, rtol=1e-12, atol=1e-12, equal_nan=False)
    assert_allclose(
        resized.line_element, 7.0 * line_element, rtol=1e-12, atol=1e-12, equal_nan=False
    )
    assert_allclose(resized.residue, residue, rtol=1e-10, equal_nan=False)


# ----------------------------------------------------------------------------------
# Derivatives.
# ----------------------------------------------------------------------------------


def length_and_residue(case: CoilCase) -> Callable[[jax.Array], jax.Array]:
    """The length of the axis, in m, and the residue, along a change of the coils in m."""
    direction = np.random.default_rng(3).normal(size=case.base_coils.shape)
    direction /= np.linalg.norm(direction)
    currents = case.currents()

    def results(step: jax.Array) -> jax.Array:
        coils = symmetric_coil_set(
            jnp.asarray(case.base_coils) + step * direction, case.field_periods
        )
        _, line_element, residue = axis_of(coils, currents, case.field_periods)
        length = 2.0 * case.field_periods * jnp.sum(jnp.linalg.norm(line_element, axis=1))
        return jnp.stack([length, residue])

    return jax.jit(results)


def test_derivatives_of_the_axis_are_those_of_the_closed_line() -> None:
    # The first and the second derivative of the length and of the residue, against
    # differences: the solve is differentiated through its last passes.
    results = length_and_residue(TWO_COILS)
    slope = jax.jit(jax.jacfwd(results))
    step_size = 3e-5
    ahead, behind, middle = (jnp.asarray(step) for step in (step_size, -step_size, 0.0))

    first, second = slope(middle), jax.jacfwd(slope)(middle)
    assert np.all(np.isfinite(jnp.stack([first, second])))
    assert_allclose(first, (results(ahead) - results(behind)) / (2.0 * step_size), rtol=1e-5)
    assert_allclose(second, (slope(ahead) - slope(behind)) / (2.0 * step_size), rtol=1e-5)


def test_result_that_is_nan_passes_no_derivative_to_one_that_is_not() -> None:
    # The hyperbolic line has a residue, with its derivative, and no axis, so that the
    # length is nan. In reverse mode the residue passes a zero back to the length, and
    # its derivative is that of forward mode and of the differences all the same.
    results = length_and_residue(HYPERBOLIC_COILS)
    assert np.isnan(results(jnp.asarray(0.0))[0])
    step_size = 1e-4
    ahead, behind = results(jnp.asarray(step_size)), results(jnp.asarray(-step_size))
    difference = (ahead[1] - behind[1]) / (2.0 * step_size)
    for mode in (jax.jacfwd, jax.jacrev):
        _, residue_slope = mode(results)(jnp.asarray(0.0))
        assert_allclose(residue_slope, difference, rtol=1e-5, equal_nan=False)


def test_derivatives_of_a_result_that_is_nan_are_zero() -> None:
    # An axis outside the minor radius has neither a place nor a residue. Each is nan by
    # a choice between two values, whose derivative is zero, forward and in reverse.
    coils, currents = TWO_COILS.coils(), TWO_COILS.currents()

    def results_of(scale: jax.Array) -> jax.Array:
        axis = axis_of(coils * scale, currents, TWO_COILS.field_periods, CIRCLE, 0.02)
        return jnp.concatenate(
            [jnp.ravel(axis.position), jnp.ravel(axis.line_element), axis.residue[None]]
        )

    assert np.all(np.isnan(results_of(jnp.asarray(1.0))))
    for mode in (jax.jacfwd, jax.jacrev):
        assert_allclose(mode(results_of)(jnp.asarray(1.0)), 0.0, atol=0.0)


def test_axis_does_not_change_with_where_it_is_looked_for() -> None:
    # The centre line and the minor radius have no part in the derivatives.
    def length(distance: jax.Array, minor_radius: jax.Array) -> jax.Array:
        axis = axis_of_case(TWO_COILS, jnp.stack([distance, 0.0])[None], minor_radius)
        return jnp.sum(jnp.linalg.norm(axis.line_element, axis=1))

    value, slopes = jax.value_and_grad(length, argnums=(0, 1))(jnp.asarray(1.0), jnp.asarray(0.2))
    assert np.isfinite(value)
    assert_allclose(slopes, np.zeros(2), atol=0.0)


def test_coils_without_a_toroidal_field_have_no_axis() -> None:
    # A loop about the z axis has no toroidal field, and no line of it goes around.
    axis = axis_of_case(CoilCase(LOOP[None], np.array([1.0e5]), 1))

    assert np.isnan(axis.residue)
    assert not is_axis(axis)
