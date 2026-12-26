"""Tests of field-line tracing and Poincaré sections.

Expected values come from closed-form field lines, each derived beside its test. The
functions return paths, not fields, so two invariants CLAUDE.md lists do not apply:
zero divergence and the far-field limit. Linearity in ``coil_current`` becomes the
statement that a path does not depend on the size of the current, only on its sign.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import (
    MU_0,
    loop_magnetic_field,
    loop_vector_potential,
    poincare_section,
    trace_field_line,
)


def uniform_field(position: jax.Array, field_vector: tuple[float, float, float]) -> jax.Array:
    """The same field at every point."""
    return jnp.broadcast_to(jnp.asarray(field_vector, dtype=jnp.float64), position.shape)


def wire_field(position: jax.Array, coil_current: float | jax.Array) -> jax.Array:
    """Field of an infinite straight wire along the z axis carrying current along +z.

    Griffiths Eq. 5.38: magnitude MU_0 I / (2 pi rho), circling the wire by the
    right-hand rule, so B = MU_0 I / (2 pi rho**2) * (-y, x, 0).
    """
    radial_distance_squared = position[:, 0] ** 2 + position[:, 1] ** 2
    azimuthal = jnp.stack(
        [-position[:, 1], position[:, 0], jnp.zeros_like(position[:, 0])], axis=-1
    )
    return MU_0 * coil_current / (2.0 * jnp.pi) * azimuthal / radial_distance_squared[:, None]


def wire_and_vertical_field(
    position: jax.Array, coil_current: float | jax.Array, vertical_field: float
) -> jax.Array:
    """An infinite wire along z plus a uniform field along z."""
    return wire_field(position, coil_current) + uniform_field(position, (0.0, 0.0, vertical_field))


def rising_field(position: jax.Array, pitch: float | jax.Array) -> jax.Array:
    """The field (-y, x, p), whose lines circle the z axis and rise by ``pitch`` per radian.

    A line keeps its radius R, because the field has no radial component, and Frerichs,
    arXiv:2402.05225, Eq. (13) gives dz/dphi = R B_z / B_phi = p: after k turns the line
    is 2 pi k p above its start.
    """
    return jnp.stack(
        [-position[:, 1], position[:, 0], pitch * jnp.ones_like(position[:, 0])], axis=-1
    )


def helix_rise_per_turn(radius: float, coil_current: float, vertical_field: float) -> float:
    """Rise in z per turn about the wire of a field line of `wire_and_vertical_field`.

    The line stays at its radius R, because B has no radial component. Frerichs,
    arXiv:2402.05225, Eq. (13) gives dz/dphi = R B_z / B_phi, which is constant here,
    with B_phi = MU_0 I / (2 pi R). Over one turn the rise is
    2 pi R B_z / B_phi = 4 pi**2 R**2 B_z / (MU_0 I).
    """
    return 4.0 * np.pi**2 * radius**2 * vertical_field / (MU_0 * coil_current)


def poloidal_flux(position: jax.Array, coil_radius: float, coil_current: float) -> jax.Array:
    """The flux function rho * A_phi of a circular loop, in T·m^2, at each point."""
    vector_potential = loop_vector_potential(position, coil_radius, coil_current)
    return position[:, 0] * vector_potential[:, 1] - position[:, 1] * vector_potential[:, 0]


def test_line_of_a_uniform_field_is_straight() -> None:
    # dx/ds = B / |B| is constant, so x(s) = x_0 + s B / |B| exactly. The field (0, 3, 4)
    # has the unit direction (0, 0.6, 0.8).
    start_position = np.array([[1.0, 2.0, 3.0], [-0.5, 0.0, 0.25]])

    traced = trace_field_line(
        partial(uniform_field, field_vector=(0.0, 3.0, 4.0)), start_position, 0.1, 20
    )

    arc_length = 0.1 * np.arange(21)
    expected = start_position[None, :, :] + arc_length[:, None, None] * np.array([0.0, 0.6, 0.8])
    assert traced.shape == (21, 2, 3)
    assert_allclose(traced, expected, rtol=1e-13)


def test_negative_step_traces_backwards() -> None:
    field_function = partial(uniform_field, field_vector=(0.0, 3.0, 4.0))

    traced = trace_field_line(field_function, [[1.0, 2.0, 3.0]], -0.1, 5)

    assert_allclose(traced[-1], [[1.0, 2.0 - 0.3, 3.0 - 0.4]], rtol=1e-13)


def test_line_of_the_weakest_field_in_the_supported_range_is_traced() -> None:
    # A loop of radius 1e-30 m carrying 1e-30 A, seen from 1e30 m along its axis, has a
    # field of MU_0 I R**2 / (2 z**3) = 6e-187 T (Griffiths Eq. 5.41), whose square is
    # below the smallest float64. The field there is along +z, so the line is straight.
    field_function = partial(loop_magnetic_field, coil_radius=1.0e-30, coil_current=1.0e-30)

    traced = trace_field_line(field_function, [[0.0, 0.0, 1.0e30]], 1.0e29, 3)
    section_field = poincare_section(
        lambda position: field_function(position) + wire_field(position, 1.0e-30),
        [[1.0e30, 0.0, 0.0]],
        1,
        8,
    )

    assert_allclose(traced[:, 0, 2], 1.0e30 + 1.0e29 * np.arange(4), rtol=1e-13)
    assert not np.any(traced[:, 0, :2])
    assert np.all(np.isfinite(section_field))


def test_line_around_a_wire_is_a_circle() -> None:
    # The line through (rho, 0, z) follows B around the wire: after an arc length s it
    # is at the angle s / rho, at the same radius and height.
    radius, height, steps_per_circle = 0.5, 0.3, 256
    step_length = 2.0 * np.pi * radius / steps_per_circle

    traced = trace_field_line(
        partial(wire_field, coil_current=1.0e3),
        [[radius, 0.0, height]],
        step_length,
        steps_per_circle,
    )

    angle = 2.0 * np.pi * np.arange(steps_per_circle + 1) / steps_per_circle
    expected = np.column_stack(
        [radius * np.cos(angle), radius * np.sin(angle), np.full_like(angle, height)]
    )
    assert_allclose(traced[:, 0, :], expected, rtol=1e-8, atol=1e-8 * radius)


def test_tracing_error_falls_at_fourth_order() -> None:
    # The classical Runge-Kutta method has a global error of fourth order in the step,
    # so halving the step divides the error after one circle by sixteen once the step
    # is small. The radius error falls faster, at fifth order, and still contributes at
    # coarse steps, so the ratio approaches 16 from below: it is 8.5 between 32 and 64
    # steps per circle and within 10% of 16 from 256 steps.
    radius = 0.5

    def closure_error(steps_per_circle: int) -> float:
        traced = trace_field_line(
            partial(wire_field, coil_current=1.0e3),
            [[radius, 0.0, 0.0]],
            2.0 * np.pi * radius / steps_per_circle,
            steps_per_circle,
        )
        return float(np.linalg.norm(np.asarray(traced[-1, 0]) - np.array([radius, 0.0, 0.0])))

    assert_allclose(closure_error(256) / closure_error(512), 16.0, rtol=0.1)


def test_line_of_a_loop_stays_on_a_flux_surface() -> None:
    # For an axisymmetric field with A = A_phi(rho, z) phi_hat, B = curl A gives
    # B_rho = -(1 / rho) d(psi)/dz and B_z = (1 / rho) d(psi)/drho with psi = rho A_phi,
    # so B . grad(psi) = 0: psi is constant along a field line.
    coil_radius, coil_current = 1.0, 1.0e3
    field_function = partial(
        loop_magnetic_field, coil_radius=coil_radius, coil_current=coil_current
    )

    traced = trace_field_line(field_function, [[0.5, 0.0, 0.1], [0.3, 0.3, -0.2]], 0.01, 300)

    for line_index in range(2):
        flux = np.asarray(poloidal_flux(traced[:, line_index, :], coil_radius, coil_current))
        assert_allclose(flux, flux[0], rtol=1e-9)
    assert float(np.linalg.norm(np.asarray(traced[-1, 0] - traced[0, 0]))) > 1.0


def test_path_depends_on_the_sign_of_the_current_only() -> None:
    start_position = [[0.5, 0.0, 0.1]]
    reference = np.asarray(
        trace_field_line(
            partial(loop_magnetic_field, coil_radius=1.0, coil_current=1.0),
            start_position,
            0.01,
            50,
        )
    )

    stronger = trace_field_line(
        partial(loop_magnetic_field, coil_radius=1.0, coil_current=1.0e6), start_position, 0.01, 50
    )
    reversed_current = trace_field_line(
        partial(loop_magnetic_field, coil_radius=1.0, coil_current=-1.0), start_position, -0.01, 50
    )

    assert_allclose(stronger, reference, rtol=1e-12)
    assert_allclose(reversed_current, reference, rtol=1e-12)


def test_zero_steps_returns_the_start_and_zero_field_gives_nan() -> None:
    start_position = np.array([[1.0, 2.0, 3.0]])
    zero_field = partial(uniform_field, field_vector=(0.0, 0.0, 0.0))

    assert_allclose(
        trace_field_line(zero_field, start_position, 0.1, 0), start_position[None], rtol=1e-14
    )
    traced = np.asarray(trace_field_line(zero_field, start_position, 0.1, 3))
    assert_allclose(traced[0], start_position, rtol=1e-14)
    assert np.all(np.isnan(traced[1:]))


@pytest.mark.parametrize("coil_current", [2.0e3, -2.0e3])
def test_section_of_a_helical_line_matches_closed_form(coil_current: float) -> None:
    # Each return to the starting toroidal angle is at the same radius, one helix rise
    # higher. With a negative wire current the toroidal field is reversed, the line is
    # followed against the field, and the rise changes sign.
    radius, vertical_field, turn_count = 0.7, 1.0e-4, 5
    start_position = np.array([[radius * np.cos(0.4), radius * np.sin(0.4), 0.2]])
    field_function = partial(
        wire_and_vertical_field, coil_current=coil_current, vertical_field=vertical_field
    )

    section = poincare_section(field_function, start_position, turn_count, 16)

    rise = helix_rise_per_turn(radius, coil_current, vertical_field)
    expected = np.repeat(start_position[None, :, :], turn_count + 1, axis=0)
    expected[:, 0, 2] += rise * np.arange(turn_count + 1)
    assert section.shape == (turn_count + 1, 1, 3)
    assert_allclose(section, expected, rtol=1e-12)


def test_lines_that_start_in_every_quadrant_return_above_their_start() -> None:
    # The helix of the closed form above, from a start in each quadrant. The point opposite
    # a start, half a turn away, has the same ratio of y to x and is not on its section.
    radius, coil_current, vertical_field = 0.7, 2.0e3, 1.0e-4
    start_angle = np.array([0.4, 2.7, -2.7, -0.4])
    start_position = np.column_stack(
        [radius * np.cos(start_angle), radius * np.sin(start_angle), np.full(4, 0.2)]
    )
    field_function = partial(
        wire_and_vertical_field, coil_current=coil_current, vertical_field=vertical_field
    )

    section = jax.jit(lambda start: poincare_section(field_function, start, 1, 16))(start_position)

    rise = helix_rise_per_turn(radius, coil_current, vertical_field)
    expected = np.stack([start_position, start_position + np.array([0.0, 0.0, rise])])
    assert_allclose(section, expected, rtol=1e-12)


def test_section_of_a_helix_about_an_off_axis_wire_matches_closed_form() -> None:
    # A field that is not symmetric about the z axis, so that the result depends on the
    # toroidal angle at every stage of every step. The wire is parallel to z through
    # (0.2, -0.1). The line is a helix about the wire at its starting distance r_0 from
    # it, and it encloses the z axis, so one turn about the z axis is one turn about the
    # wire: the line returns to the same (x, y), higher by 4 pi**2 r_0**2 B_z / (MU_0 I),
    # the rise derived in `helix_rise_per_turn` with the wire as the axis.
    wire_offset = np.array([0.2, -0.1, 0.0])
    coil_current, vertical_field, turn_count = 2.0e3, 1.0e-4, 3
    start_position = np.array([[0.9 * np.cos(0.4), 0.9 * np.sin(0.4), 0.2]])
    distance_from_wire = float(np.linalg.norm((start_position[0] - wire_offset)[:2]))

    def field_function(position: jax.Array) -> jax.Array:
        return wire_and_vertical_field(position - wire_offset, coil_current, vertical_field)

    section = poincare_section(field_function, start_position, turn_count, 256)

    rise = helix_rise_per_turn(distance_from_wire, coil_current, vertical_field)
    expected = np.repeat(start_position[None, :, :], turn_count + 1, axis=0)
    expected[:, 0, 2] += rise * np.arange(turn_count + 1)
    assert_allclose(section, expected, rtol=1e-8)


def test_section_points_of_an_axisymmetric_field_share_one_flux_surface() -> None:
    # A wire along the axis adds a toroidal field to the poloidal field of a loop. The
    # toroidal field does not change psi = rho A_phi of the loop, so every return of a
    # line to the section plane has the same psi, and lies in the half-plane it started in.
    coil_radius, coil_current = 1.0, 1.0e3

    def field_function(position: jax.Array) -> jax.Array:
        return loop_magnetic_field(position, coil_radius, coil_current) + wire_field(
            position, 5.0e3
        )

    start_position = np.array([[0.6 * np.cos(1.1), 0.6 * np.sin(1.1), 0.05]])

    section = np.asarray(poincare_section(field_function, start_position, 12, 200))

    flux = np.asarray(poloidal_flux(jnp.asarray(section[:, 0, :]), coil_radius, coil_current))
    assert_allclose(flux, flux[0], rtol=1e-8)
    assert_allclose(np.arctan2(section[:, 0, 1], section[:, 0, 0]), 1.1, rtol=1e-12)
    assert np.ptp(section[:, 0, 2]) > 0.01


def test_section_agrees_with_tracing_by_arc_length() -> None:
    # One turn of the helix has the arc length sqrt((2 pi R)**2 + rise**2).
    radius, coil_current, vertical_field = 0.7, 2.0e3, 1.0e-4
    start_position = np.array([[radius, 0.0, 0.2]])
    field_function = partial(
        wire_and_vertical_field, coil_current=coil_current, vertical_field=vertical_field
    )
    turn_length = np.hypot(
        2.0 * np.pi * radius, helix_rise_per_turn(radius, coil_current, vertical_field)
    )

    traced = trace_field_line(field_function, start_position, turn_length / 400, 400)
    section = poincare_section(field_function, start_position, 1, 400)

    assert_allclose(traced[-1], np.asarray(section[-1]), rtol=1e-8, atol=1e-8 * radius)


def test_section_of_a_line_starting_on_the_axis_is_nan() -> None:
    # A point on the z axis has no toroidal angle, so it is outside the domain. In a
    # uniform field nothing diverges there, so the nan comes from that rule alone.
    uniform = partial(uniform_field, field_vector=(0.0, 1.0, 0.0))
    helical = partial(wire_and_vertical_field, coil_current=2.0e3, vertical_field=1.0e-4)

    on_axis = np.asarray(poincare_section(uniform, [[0.0, 0.0, 0.3]], 2, 8))
    mixed = np.asarray(poincare_section(helical, [[0.0, 0.0, 0.3], [1.0, 0.0, 0.3]], 2, 8))

    assert np.all(np.isnan(on_axis))
    assert np.all(np.isnan(mixed[:, 0, :]))
    assert np.all(np.isfinite(mixed[:, 1, :]))


def test_no_turns_returns_the_start() -> None:
    start_position = np.array([[0.7, 0.1, 0.2]])
    field_function = partial(wire_and_vertical_field, coil_current=2.0e3, vertical_field=1.0e-4)

    assert_allclose(
        poincare_section(field_function, start_position, 0, 16), start_position[None], rtol=1e-14
    )


def test_gradient_of_a_section_with_respect_to_the_current() -> None:
    # The helix rise is proportional to 1 / I, so d(z_n)/dI = -n * rise / I.
    radius, coil_current, vertical_field, turn_count = 0.7, 2.0e3, 1.0e-4, 3

    def final_height(traced_current: jax.Array) -> jax.Array:
        field_function = partial(
            wire_and_vertical_field, coil_current=traced_current, vertical_field=vertical_field
        )
        return poincare_section(field_function, [[radius, 0.0, 0.2]], turn_count, 16)[-1, 0, 2]

    expected = (
        -turn_count * helix_rise_per_turn(radius, coil_current, vertical_field) / coil_current
    )

    assert_allclose(jax.grad(final_height)(jnp.asarray(coil_current)), expected, rtol=1e-11)


def test_gradient_of_a_traced_line_with_respect_to_its_start() -> None:
    # In a uniform field the whole line moves with its start: d(x_end)/d(x_start) = 1.
    field_function = partial(uniform_field, field_vector=(0.0, 3.0, 4.0))

    def end_point(single_start: jax.Array) -> jax.Array:
        return trace_field_line(field_function, single_start[None, :], 0.1, 10)[-1, 0]

    jacobian = jax.jacfwd(end_point)(jnp.asarray([1.0, 2.0, 3.0]))

    assert_allclose(jacobian, np.eye(3), rtol=0.0, atol=1e-13)


def test_line_that_ends_leaves_the_derivatives_of_the_other_lines() -> None:
    # In a uniform field along z a line is at its start plus k steps along z after k
    # steps, so that point changes with the step length by k along z and with its own
    # start by one. The field is not known above z = 1 m, where it is nan: the second
    # line is at z = 0.9 m after two steps and ends in its third. Reverse mode passes a
    # zero back through the points after its end, which must leave the other derivatives
    # as they are.
    def field_function(position: jax.Array) -> jax.Array:
        return jnp.where(position[:, 2:] > 1.0, jnp.nan, uniform_field(position, (0.0, 0.0, 1.0)))

    def traced(step_length: jax.Array, start_position: jax.Array) -> jax.Array:
        return trace_field_line(field_function, start_position, step_length, 4)

    arguments = (jnp.asarray(0.25), jnp.asarray([[0.0, 0.0, -3.0], [1.0, 0.0, 0.4]]))
    points = np.asarray(traced(*arguments))
    by_step, by_start = (
        np.asarray(part) for part in jax.jacrev(traced, argnums=(0, 1))(*arguments)
    )

    assert np.all(np.isfinite(points[:, 0]))
    assert np.all(np.isfinite(points[:3, 1]))
    assert np.all(np.isnan(points[3:, 1]))
    steps_along_z = np.arange(5)[:, None] * np.array([0.0, 0.0, 1.0])
    assert_allclose(by_step[:, 0], steps_along_z, rtol=1e-13, atol=1e-13)
    assert_allclose(by_step[:3, 1], steps_along_z[:3], rtol=1e-13, atol=1e-13)
    assert_allclose(by_start[:, 0, :, 0, :], np.tile(np.eye(3), (5, 1, 1)), rtol=0.0, atol=1e-13)
    assert_allclose(by_start[:, 0, :, 1, :], np.zeros((5, 3, 3)), atol=0.0)


def test_section_of_a_line_that_ends_leaves_the_derivatives_of_the_other_lines() -> None:
    # A line of `rising_field` is 2 pi k p above its start after k turns. So its points
    # change with its own start by one, and with p by 2 pi k along z. Above z = 2.5 m
    # the field is along z and has no toroidal part. The first line stays below, the
    # second meets that part in its first turn and ends, and the third starts on the z
    # axis. Reverse mode passes a zero back through the points of the last two.
    def section(start_position: jax.Array, pitch: jax.Array) -> jax.Array:
        def field_function(position: jax.Array) -> jax.Array:
            return jnp.where(
                position[:, 2:] > 2.5,
                uniform_field(position, (0.0, 0.0, 1.0)),
                rising_field(position, pitch),
            )

        return poincare_section(field_function, start_position, 3, 8)

    arguments = (jnp.asarray([[0.6, 0.8, 0.0], [1.0, 0.0, 2.2], [0.0, 0.0, 0.3]]), jnp.asarray(0.1))
    points = np.asarray(section(*arguments))
    by_start, by_pitch = (
        np.asarray(part) for part in jax.jacrev(section, argnums=(0, 1))(*arguments)
    )

    assert np.all(np.isfinite(points[:, 0]))
    assert np.all(np.isfinite(points[0, 1]))
    assert not np.any(np.isfinite(points[1:, 1, [0, 2]]))
    assert np.all(np.isnan(points[:, 2]))
    turns_along_z = 2.0 * np.pi * np.arange(4)[:, None] * np.array([0.0, 0.0, 1.0])
    assert_allclose(by_pitch[:, 0], turns_along_z, rtol=1e-12, atol=1e-12)
    assert_allclose(by_start[:, 0, :, 0, :], np.tile(np.eye(3), (4, 1, 1)), rtol=0.0, atol=1e-12)
    assert_allclose(by_start[:, 0, :, 1:, :], np.zeros((4, 3, 2, 3)), atol=0.0)
    # The start of the second line is a point of its section too.
    assert_allclose(by_start[0, 1, :, 1, :], np.eye(3), rtol=0.0, atol=1e-13)


def test_start_that_is_not_finite_leaves_the_derivatives_of_the_other_lines() -> None:
    # A start that another function hands over can be nan, as a point of a line that has
    # ended is. The line beside it keeps its derivatives: in `rising_field` it is
    # 2 pi k p above its start after k turns, and in a uniform field along z it is k steps
    # along z from its start after k steps.
    start_position = jnp.asarray([[0.6, 0.8, 0.0], [np.nan, 0.3, 0.1]])

    def heights(pitch: jax.Array) -> jax.Array:
        return poincare_section(partial(rising_field, pitch=pitch), start_position, 3, 8)[:, :, 2]

    def traced(step_length: jax.Array) -> jax.Array:
        return trace_field_line(
            partial(uniform_field, field_vector=(0.0, 0.0, 1.0)), start_position, step_length, 3
        )

    by_pitch = np.asarray(jax.jacrev(heights)(jnp.asarray(0.1)))
    by_step = np.asarray(jax.jacrev(traced)(jnp.asarray(0.25)))

    assert_allclose(by_pitch[:, 0], 2.0 * np.pi * np.arange(4), rtol=1e-12, atol=1e-12)
    steps_along_z = np.arange(4)[:, None] * np.array([0.0, 0.0, 1.0])
    assert_allclose(by_step[:, 0], steps_along_z, rtol=1e-13, atol=1e-13)


def test_compiled_functions_match_the_interpreted_ones() -> None:
    field_function = partial(loop_magnetic_field, coil_radius=1.0, coil_current=1.0e3)
    wire_function = partial(wire_and_vertical_field, coil_current=2.0e3, vertical_field=1.0e-4)
    start_position = jnp.asarray([[0.5, 0.0, 0.1]])

    compiled_trace = jax.jit(lambda start: trace_field_line(field_function, start, 0.01, 20))
    compiled_section = jax.jit(lambda start: poincare_section(wire_function, start, 2, 16))

    assert_allclose(
        compiled_trace(start_position),
        np.asarray(trace_field_line(field_function, start_position, 0.01, 20)),
        rtol=1e-13,
    )
    assert_allclose(
        compiled_section(start_position),
        np.asarray(poincare_section(wire_function, start_position, 2, 16)),
        rtol=1e-13,
    )


def test_results_are_float64_jax_arrays_and_start_position_is_validated() -> None:
    field_function = partial(uniform_field, field_vector=(0.0, 3.0, 4.0))

    traced = trace_field_line(field_function, [[1, 2, 3]], 1, 2)
    section = poincare_section(partial(wire_field, coil_current=1), [[1, 2, 3]], 1, 4)

    for result in (traced, section):
        assert isinstance(result, jax.Array)
        assert result.dtype == jnp.float64
    with pytest.raises(ValueError, match="start_position"):
        trace_field_line(field_function, [1.0, 2.0, 3.0], 0.1, 2)
    with pytest.raises(ValueError, match="start_position"):
        poincare_section(field_function, [1.0, 2.0, 3.0], 1, 4)
