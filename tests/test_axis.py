"""Tests of the magnetic axis of the coils of a stellarator.

The axis is found by `bforge._axis`, which `stellarator_coils` takes the field strength
from. Section 20.1 of ``docs/validation.md`` has the cases and the tolerances, which were
committed before the module was written. Expected values come from three places, and none
from the module:

- a field line that SciPy follows through a Biot-Savart sum written out here: by the
  symmetry of a stellarator a line that crosses the half line ``phi = 0``, ``Z = 0`` and
  comes to ``Z = 0`` again half a field period later is closed (S. R. Hudson, thesis
  (1997), section 3.1);
- Ampere's law, ``B l = mu_0 N I`` for the mean field along a closed field line of the
  length ``l`` through ``N`` coils;
- for a field without rotational transform, a closed line through any point near the
  centre of the coils.

The line that the solve starts from is compared with the centre line of a boundary, with
its points and order by order with its coefficients.

Of the invariants CLAUDE.md lists, two apply and are tested: the axis does not depend on
the size of the currents and scales with the coils, and it has the symmetry of a
stellarator by construction, which the first test checks against the line of SciPy.
Divergence and the far field do not apply to a line.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from bforge import (
    MU_0,
    _axis,
    surface_position,
    symmetric_coil_currents,
    symmetric_coil_set,
)

FloatArray = NDArray[np.float64]

FIELD_PERIODS = 2
POINT_COUNT = 64


def base_coil(
    toroidal_angle: float, sine_two: FloatArray, cosine_two: FloatArray, radius: float = 0.5
) -> FloatArray:
    """A coil around the circle R = 1 m, z = 0, as ``base_coil`` of ``tests/test_coils.py``."""
    radial = np.array([np.cos(toroidal_angle), np.sin(toroidal_angle), 0.0])
    toroidal = np.array([-np.sin(toroidal_angle), np.cos(toroidal_angle), 0.0])
    vertical = np.array([0.0, 0.0, 1.0])
    frame = np.stack([radial, toroidal, vertical])
    return np.stack(
        [radial, -radius * vertical, radius * radial, sine_two @ frame, cosine_two @ frame]
    )


# The two coils of section 18.1, whose currents differ, as all eight of the torus.
BASE_COILS: FloatArray = np.stack(
    [
        base_coil(np.pi / 8.0, np.array([0.0, 0.05, 0.0]), np.array([0.03, 0.0, 0.0])),
        base_coil(3.0 * np.pi / 8.0, np.array([0.0, -0.03, 0.02]), np.array([0.0, 0.04, 0.0])),
    ]
)
BASE_CURRENTS: FloatArray = np.array([1.0e5, 1.3e5])
ALL_COILS: FloatArray = np.asarray(symmetric_coil_set(BASE_COILS, FIELD_PERIODS))
ALL_CURRENTS: FloatArray = np.asarray(symmetric_coil_currents(BASE_CURRENTS, FIELD_PERIODS))
# The centre line R = 1 m, Z = 0 of the boundary of that section, as the terms of the
# poloidal order 0 of `plasma_surface_coefficients`: one toroidal order, R and Z.
CIRCLE: FloatArray = np.array([[1.0, 0.0]])


def sources(coils: FloatArray, currents: FloatArray) -> tuple[FloatArray, FloatArray]:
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


SOURCE_POSITION, SOURCE_FLOW = sources(ALL_COILS, ALL_CURRENTS)


def line_rate(angle: float, state: FloatArray) -> FloatArray:
    """Rates of R, Z and the length of a field line with the toroidal angle, in m per rad."""
    radial = np.array([np.cos(angle), np.sin(angle), 0.0])
    separation = state[0] * radial + np.array([0.0, 0.0, state[1]]) - SOURCE_POSITION
    kernel = np.cross(SOURCE_FLOW, separation) / np.sum(separation**2, axis=1)[:, None] ** 1.5
    field = MU_0 / (2.0 * POINT_COUNT) * np.sum(kernel, axis=0)
    toroidal_field = field @ np.array([-np.sin(angle), np.cos(angle), 0.0])
    radius_rate = state[0] * (field @ radial) / toroidal_field
    height_rate = state[0] * field[2] / toroidal_field
    return np.array(
        [radius_rate, height_rate, np.sqrt(state[0] ** 2 + radius_rate**2 + height_rate**2)]
    )


def followed(start_radius: float, angles: FloatArray) -> FloatArray:
    """R, Z and the length at the given angles of the line through R, Z = 0 at phi = 0."""
    line = solve_ivp(
        line_rate,
        (0.0, float(angles[-1])),
        [start_radius, 0.0, 0.0],
        method="DOP853",
        t_eval=angles,
        rtol=1e-12,
        atol=1e-13,
    )
    return np.asarray(line.y)


@pytest.fixture(scope="module")
def closed_line() -> FloatArray:
    """R, Z and the length of the closed line at 17 angles of half a field period."""
    half_period = np.pi / FIELD_PERIODS
    start_radius = brentq(
        lambda radius: followed(radius, np.array([half_period]))[1, -1], 0.95, 1.01, xtol=1e-13
    )
    return followed(start_radius, np.linspace(0.0, half_period, 17))


def axis_of(
    coils: ArrayLike, currents: ArrayLike, field_period_count: int, centre_line: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    """Points of the axis of every coil of a torus, and its derivative there."""
    return _axis.magnetic_axis(
        jnp.asarray(coils),
        POINT_COUNT,
        jnp.asarray(currents),
        field_period_count,
        jnp.asarray(centre_line),
    )


def length_of(tangent: jax.Array) -> float:
    """Length of a closed line from its derivative at even angles of a field period, in m."""
    return float(2.0 * np.pi * np.mean(np.linalg.norm(np.asarray(tangent), axis=1)))


def test_axis_is_the_closed_line_that_scipy_follows(closed_line: FloatArray) -> None:
    position, tangent = axis_of(ALL_COILS, ALL_CURRENTS, FIELD_PERIODS, CIRCLE)

    # The points of the axis are at even angles of a field period. Its series is taken
    # from them, and evaluated where the line of SciPy was kept.
    count = position.shape[0]
    radius = np.hypot(position[:, 0], position[:, 1])
    angle = 2.0 * np.pi * np.arange(count) / count
    assert_allclose(
        np.arctan2(position[:, 1], position[:, 0]) % (2.0 * np.pi),
        angle / FIELD_PERIODS,
        rtol=1e-12,
        atol=1e-12,
    )
    kept = FIELD_PERIODS * np.linspace(0.0, np.pi / FIELD_PERIODS, 17)
    order = np.arange(1, count // 2 + 1)
    cosine = 2.0 / count * np.cos(np.outer(order, angle)) @ radius
    sine = 2.0 / count * np.sin(np.outer(order, angle)) @ np.asarray(position[:, 2])
    assert_allclose(
        np.mean(radius) + np.cos(np.outer(kept, order)) @ cosine, closed_line[0], rtol=0, atol=1e-8
    )
    assert_allclose(np.sin(np.outer(kept, order)) @ sine, closed_line[1], rtol=0, atol=1e-8)
    assert_allclose(length_of(tangent), 2 * FIELD_PERIODS * closed_line[2, -1], rtol=1e-8)
    # The centre line it starts from is 3.7% longer, so the solve has moved it.
    assert length_of(tangent) < 0.97 * 2.0 * np.pi


def test_newton_steps_and_orders_of_the_axis_leave_room(monkeypatch: pytest.MonkeyPatch) -> None:
    # Eight steps are taken where five reach rounding from a centre line 4% of the radius
    # away, and with half as many orders again the same line is found: 1e-11 of the radius.
    position, _ = axis_of(ALL_COILS, ALL_CURRENTS, FIELD_PERIODS, CIRCLE)

    monkeypatch.setattr(_axis, "_NEWTON_STEPS", 3)
    in_five_steps, _ = axis_of(ALL_COILS, ALL_CURRENTS, FIELD_PERIODS, CIRCLE)
    assert_allclose(in_five_steps, position, rtol=0, atol=1e-13)

    monkeypatch.setattr(_axis, "_AXIS_ORDER", 37)
    # 75 angles hold 25 of the 49: every third of the one and no other of them but zero.
    with_more_orders, tangent = axis_of(ALL_COILS, ALL_CURRENTS, FIELD_PERIODS, CIRCLE)
    assert_allclose(with_more_orders[0], position[0], rtol=0, atol=1e-11)
    assert tangent.shape == (75, 3)


def test_axis_of_a_resized_coil_set_is_resized_whatever_the_currents() -> None:
    position, tangent = axis_of(ALL_COILS, ALL_CURRENTS, FIELD_PERIODS, CIRCLE)

    resized = axis_of(7.0 * ALL_COILS, -40.0 * ALL_CURRENTS, FIELD_PERIODS, 7.0 * CIRCLE)
    assert_allclose(resized[0], 7.0 * position, rtol=1e-12, atol=1e-12)
    assert_allclose(resized[1], 7.0 * tangent, rtol=1e-12, atol=1e-12)


def test_axis_without_rotational_transform_is_the_closed_line_next_to_the_centre_line() -> None:
    # Circular coils in poloidal planes: by their mirror symmetry every line that starts in
    # the plane of a coil closes. With 36 of them the lines are circles to the ripple of
    # the field, (0.4 + 1)^-36 = 5e-6 of the radius, so the axis stays on the centre line it
    # is given, wherever that is.
    half_period_coils = np.stack(
        [
            base_coil((index + 0.5) * np.pi / 18.0, np.zeros(3), np.zeros(3), 0.4)
            for index in range(6)
        ]
    )
    coils = symmetric_coil_set(half_period_coils, 3)
    currents = symmetric_coil_currents(np.full(6, 1.0e5), 3)

    for radius in (1.0, 1.05):
        position, tangent = axis_of(coils, currents, 3, np.array([[radius, 0.0]]))
        assert_allclose(np.hypot(position[:, 0], position[:, 1]), radius, rtol=2e-5)
        assert_allclose(length_of(tangent), 2.0 * np.pi * radius, rtol=1e-8)


def test_axis_takes_a_centre_line_of_any_order() -> None:
    # A centre line of twenty toroidal orders, and one with the same curve split between the
    # orders n and -n, start the solve of the same closed line.
    many = np.zeros((41, 2))
    many[20] = [1.0, 0.0]
    many[21] = [0.005, -0.01]
    many[19] = [0.005, 0.01]
    many[0] = [1e-4, 1e-4]
    split = np.array([[0.0, 0.02], [1.0, 0.0], [0.01, 0.0]])
    expected, _ = axis_of(ALL_COILS, ALL_CURRENTS, FIELD_PERIODS, CIRCLE)

    for centre_line in (many, split):
        position, _ = axis_of(ALL_COILS, ALL_CURRENTS, FIELD_PERIODS, centre_line)
        assert_allclose(position, expected, rtol=0, atol=1e-12)


def test_orders_of_the_centre_line_above_those_of_the_axis_are_left_out() -> None:
    # A centre line of the toroidal orders up to 26, where the axis has 24. Its distance from
    # the z axis is the sum of R_n cos(n N_p phi) over the orders of either sign, and its
    # height that of -Z_n sin(n N_p phi), so an order of the axis has R_n + R_-n and
    # Z_-n - Z_n. Every coefficient is different.
    order = np.arange(-26, 27)
    centre_line = np.stack([1.0 / (30.0 + order), 1.0 / (40.5 + order)], axis=1)
    centre_line[26] = [1.0, 0.0]

    series = _axis._axis_series(jnp.asarray(centre_line))

    kept = np.arange(1, 25)
    distance = 1.0 / (30.0 + kept) + 1.0 / (30.0 - kept)
    height = 1.0 / (40.5 - kept) - 1.0 / (40.5 + kept)
    assert_allclose(series, np.concatenate([[1.0], distance, height]), rtol=1e-13)


def test_solve_starts_on_the_centre_line_of_the_boundary() -> None:
    # The two series of the axis, summed at toroidal angles of half a field period, are the
    # points of a boundary that has the poloidal order 0 alone, and is that line. The terms
    # of the orders n and -n are all different.
    centre_line = np.array([[0.02, -0.01], [0.03, 0.04], [1.0, 0.0], [0.05, -0.06], [0.07, 0.08]])
    series = np.asarray(_axis._axis_series(jnp.asarray(centre_line)))

    position = np.asarray(surface_position(centre_line[None], FIELD_PERIODS, 1, 7))
    angle = np.arctan2(position[:, 1], position[:, 0])
    distance_series, height_series = np.split(series, [series.size // 2 + 1])
    phase = FIELD_PERIODS * np.outer(angle, np.arange(distance_series.size))
    assert_allclose(
        np.cos(phase) @ distance_series, np.hypot(position[:, 0], position[:, 1]), rtol=1e-13
    )
    assert_allclose(np.sin(phase[:, 1:]) @ height_series, position[:, 2], rtol=1e-12)


def test_derivatives_of_the_axis_are_those_of_the_closed_line() -> None:
    # The first and the second derivative of the length of the axis along a change of the
    # coils, against differences: the solve is differentiated through its last steps.
    direction = np.random.default_rng(3).normal(size=BASE_COILS.shape)
    direction /= np.linalg.norm(direction)

    def length(step: jax.Array) -> jax.Array:
        coils = symmetric_coil_set(jnp.asarray(BASE_COILS) + step * direction, FIELD_PERIODS)
        _, tangent = axis_of(coils, ALL_CURRENTS, FIELD_PERIODS, CIRCLE)
        return 2.0 * jnp.pi * jnp.mean(jnp.linalg.norm(tangent, axis=1))

    slope = jax.jit(jax.grad(length))
    step_size = 1e-4
    ahead, behind = jnp.asarray(step_size), jnp.asarray(-step_size)
    assert_allclose(
        slope(jnp.asarray(0.0)), (length(ahead) - length(behind)) / (2.0 * step_size), rtol=1e-5
    )
    assert_allclose(
        jax.jacfwd(slope)(jnp.asarray(0.0)),
        (slope(ahead) - slope(behind)) / (2.0 * step_size),
        rtol=1e-5,
    )


def test_coils_without_a_toroidal_field_have_no_axis() -> None:
    # A loop about the z axis has no toroidal field, and no line of it goes around.
    loop = np.array([[[0.0, 0.0, 0.8], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]])
    position, _ = axis_of(loop, np.array([1.0e5]), 1, CIRCLE)

    assert not np.any(np.isfinite(position[:, :2]))
