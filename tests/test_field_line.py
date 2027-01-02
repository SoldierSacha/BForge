"""Tests of field-line tracing and Poincaré sections.

Expected values come from closed-form field lines, each derived beside its test. The
functions return paths, not fields, so two invariants CLAUDE.md lists do not apply:
zero divergence and the far-field limit. Linearity in ``coil_current`` becomes the
statement that a path does not depend on the size of the current, only on its sign.
"""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.special import lambertw

import bforge.field_line as field_line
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


def wire_and_field_across(
    position: jax.Array, scale: float | jax.Array, along: float = 0.0
) -> jax.Array:
    """A wire on the z axis and a uniform field along x, in units of the uniform field.

    With the current I of the wire and the strength B of the uniform field, `scale` is
    a = MU_0 I / (2 pi B) in m, which has the sign of the current: the field of the wire,
    Griffiths Eq. 5.38, is then a (-y, x, 0) / rho**2 in units of B. A uniform part of
    `along` times B along z is added. It is in neither of the two parts below, so the
    radius of a line at each toroidal angle is the same with it as without it.

    In cylindrical coordinates B_R = B cos(phi) and B_phi = B (a / R - sin(phi)), so a
    line in a plane of constant z obeys dR / dphi = R**2 cos(phi) / (a - R sin(phi)),
    Frerichs, arXiv:2402.05225, Eq. (13). Then ln(R) - (R / a) sin(phi) is constant along
    it: its derivative is R' (a - R sin(phi)) / (a R) - (R / a) cos(phi), which is zero.
    With S the radius of the line at phi = 0:

    - A line with S < |a| / e comes round to S after every turn. Its radius at the angle
      phi is -a W(-S sin(phi) / a) / sin(phi) with the principal branch W of the Lambert
      function, which `radius_of_the_line_that_comes_round` gives.
    - A line with S > |a| / e turns back in its toroidal angle where B_phi is zero, at
      R sin(phi) = a, where the invariant gives R = e S. Followed from the angle zero,
      it has no next point in the half-plane of its start.
    """
    squared_radius = position[:, 0] ** 2 + position[:, 1] ** 2
    return jnp.stack(
        [
            1.0 - scale * position[:, 1] / squared_radius,
            scale * position[:, 0] / squared_radius,
            jnp.full_like(squared_radius, along),
        ],
        axis=-1,
    )


def radius_of_the_line_that_comes_round(
    radius_at_angle_zero: float, toroidal_angle: float, scale: float
) -> float:
    """Radius at an angle of the line of `wire_and_field_across` that is S at angle zero."""
    sine = np.sin(toroidal_angle)
    if sine == 0.0:
        return radius_at_angle_zero
    return float(-scale * np.real(lambertw(-radius_at_angle_zero * sine / scale)) / sine)


def turning_field(position: jax.Array, largest_angle: float, swing_count: int) -> jax.Array:
    """A field whose direction swings in the plane of the toroidal and the z direction.

    Its parts along R, phi and z are (0, cos(theta), sin(theta)) with
    theta = A sin(m phi), where A is `largest_angle` in rad and m is `swing_count`, 2 or
    4. Below 90 degrees the toroidal part stays positive. A line keeps its radius, and
    dz / dphi = R tan(A sin(m phi)), Frerichs, arXiv:2402.05225, Eq. (13), is odd about
    every multiple of pi / m, so the line is back at its start after a turn.
    """
    radius = jnp.hypot(position[:, 0], position[:, 1])
    cosine, sine = position[:, 0] / radius, position[:, 1] / radius
    # sin(2 phi) and sin(4 phi) from the cosine and the sine of phi, by the double angle.
    sine_of_twice = 2.0 * sine * cosine
    cosine_of_twice = cosine**2 - sine**2
    swing = largest_angle * (
        sine_of_twice if swing_count == 2 else 2.0 * sine_of_twice * cosine_of_twice
    )
    toroidal = jnp.cos(swing)
    return jnp.stack([-toroidal * sine, toroidal * cosine, jnp.sin(swing)], axis=-1)


def radially_turning_field(position: jax.Array, largest_angle: float) -> jax.Array:
    """A field whose direction swings in the plane of the radial and the toroidal direction.

    Its parts along R, phi and z are (sin(theta), cos(theta), 0) with
    theta = A sin(4 phi), where A is `largest_angle` in rad. Below 90 degrees the
    toroidal part stays positive. A line keeps its height, and
    dR / dphi = R tan(A sin(4 phi)), Frerichs, arXiv:2402.05225, Eq. (13).
    """
    radius = jnp.hypot(position[:, 0], position[:, 1])
    cosine, sine = position[:, 0] / radius, position[:, 1] / radius
    # sin(4 phi) from the cosine and the sine of phi, by the double angle.
    swing = largest_angle * 4.0 * sine * cosine * (cosine**2 - sine**2)
    radial, toroidal = jnp.sin(swing), jnp.cos(swing)
    return jnp.stack(
        [
            radial * cosine - toroidal * sine,
            radial * sine + toroidal * cosine,
            jnp.zeros_like(radius),
        ],
        axis=-1,
    )


def tilted_turning_field(position: jax.Array, largest_angle: float, sine_sign: float) -> jax.Array:
    """A field whose direction swings about a tilt from the toroidal direction.

    Its parts along R, phi and z are (0, cos(theta), sin(theta)) with
    theta = A (0.75 - 0.25 cos(4 phi) + 0.75 s sin(4 phi)), where A is `largest_angle`
    in rad and s is `sine_sign`, 1 or -1. The angle theta is between -0.05 A and 1.55 A,
    so that with A below 58 degrees the toroidal part stays positive. A line keeps its
    radius, and dz / dphi = R tan(theta), Frerichs, arXiv:2402.05225, Eq. (13).
    """
    radius = jnp.hypot(position[:, 0], position[:, 1])
    cosine, sine = position[:, 0] / radius, position[:, 1] / radius
    # cos(4 phi) and sin(4 phi) from the cosine and the sine of phi, by the double angle.
    sine_of_twice = 2.0 * sine * cosine
    cosine_of_twice = cosine**2 - sine**2
    cosine_of_four = cosine_of_twice**2 - sine_of_twice**2
    sine_of_four = 2.0 * sine_of_twice * cosine_of_twice
    tilt = largest_angle * (0.75 - 0.25 * cosine_of_four + 0.75 * sine_sign * sine_of_four)
    toroidal = jnp.cos(tilt)
    return jnp.stack([-toroidal * sine, toroidal * cosine, jnp.sin(tilt)], axis=-1)


def swaying_field(position: jax.Array, half_angle: float, height: float) -> jax.Array:
    """A field whose direction depends on the height as well as on the toroidal angle.

    Its parts along R, phi and z are (0, cos(theta), sin(theta)) with
    theta = a sin(4 phi) cos(pi (z - z_0) / D), where a is `half_angle` in rad, z_0 is
    `height` in m and D = (pi / 8) R tan(a). The toroidal part is positive for a below
    90 degrees. A line keeps its radius, and dz / dphi = R tan(theta), Frerichs,
    arXiv:2402.05225, Eq. (13).
    """
    radius = jnp.hypot(position[:, 0], position[:, 1])
    cosine, sine = position[:, 0] / radius, position[:, 1] / radius
    # sin(4 phi) from the cosine and the sine of phi, by the double angle.
    sine_of_four = 4.0 * sine * cosine * (cosine**2 - sine**2)
    spacing = (np.pi / 8.0) * radius * np.tan(half_angle)
    sway = half_angle * sine_of_four * jnp.cos(np.pi * (position[:, 2] - height) / spacing)
    toroidal = jnp.cos(sway)
    return jnp.stack([-toroidal * sine, toroidal * cosine, jnp.sin(sway)], axis=-1)


def spiral_field(position: jax.Array, pitch_angle: float) -> jax.Array:
    """A field in the planes of constant z at a fixed angle to the toroidal direction.

    Its parts along R, phi and z are (sin(alpha), cos(alpha), 0) with `pitch_angle`
    alpha in rad. Frerichs, arXiv:2402.05225, Eq. (13), gives dR / dphi = R tan(alpha),
    so a line is the logarithmic spiral R = R_0 exp(phi tan(alpha)).
    """
    radius = jnp.hypot(position[:, 0], position[:, 1])
    cosine, sine = position[:, 0] / radius, position[:, 1] / radius
    radial, toroidal = np.sin(pitch_angle), np.cos(pitch_angle)
    return jnp.stack(
        [
            radial * cosine - toroidal * sine,
            radial * sine + toroidal * cosine,
            jnp.zeros_like(radius),
        ],
        axis=-1,
    )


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
    assert np.all(np.isnan(points[1:, 1]))
    assert np.all(np.isnan(points[:, 2]))
    turns_along_z = 2.0 * np.pi * np.arange(4)[:, None] * np.array([0.0, 0.0, 1.0])
    assert_allclose(by_pitch[:, 0], turns_along_z, rtol=1e-12, atol=1e-12)
    assert_allclose(by_start[:, 0, :, 0, :], np.tile(np.eye(3), (4, 1, 1)), rtol=0.0, atol=1e-12)
    assert_allclose(by_start[:, 0, :, 1:, :], np.zeros((4, 3, 2, 3)), atol=0.0)
    # The start of the second line is a point of its section too.
    assert_allclose(by_start[0, 1, :, 1, :], np.eye(3), rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("scale", [1.0, -1.0])
def test_invariant_of_the_wire_and_the_field_across_holds_along_a_traced_line(scale: float) -> None:
    # The closed form that the next tests take their expected values from, held against
    # the other tracer: along a line that is followed by its arc length,
    # ln(R) - (R / a) sin(phi) keeps the value ln(S) that it has at the start, for a line
    # that comes round and for one that turns back.
    start_position = np.array([[0.25, 0.0, 0.1], [1.0, 0.0, -0.2]])

    traced = np.asarray(
        trace_field_line(partial(wire_and_field_across, scale=scale), start_position, 2.0e-3, 2000)
    )

    radius = np.hypot(traced[:, :, 0], traced[:, :, 1])
    invariant = np.log(radius) - traced[:, :, 1] / scale
    expected = np.broadcast_to(np.log([0.25, 1.0]), invariant.shape)
    assert_allclose(invariant, expected, rtol=0.0, atol=1e-9)
    assert_allclose(traced[:, :, 2], np.broadcast_to([0.1, -0.2], invariant.shape), rtol=0.0)
    # The second line does turn back, and where the closed form says: its toroidal angle
    # grows to asin(|a| / (e S)), on the side that the toroidal field at its start points
    # to, at the radius e S, and falls from there. The angle is flat where it turns, so
    # the point of the largest angle is the place to some steps, of 2 mm each.
    angle = np.arctan2(traced[:, 1, 1], traced[:, 1, 0])
    turning = int(np.argmax(np.abs(angle)))
    assert 0 < turning < traced.shape[0] - 1
    assert_allclose(angle[turning], np.sign(scale) * np.arcsin(1.0 / np.e), rtol=1e-8)
    assert_allclose(radius[turning, 1], np.e, rtol=2e-3)


@pytest.mark.parametrize("scale", [1.0, -1.0])
def test_section_of_a_line_that_comes_round_returns_to_its_start(scale: float) -> None:
    # With S below |a| / e, which is 0.3679 m here, the line of `wire_and_field_across`
    # is closed: every return is at the start. The starts are on the lines with S of
    # 0.1, 0.25 and 0.33 m, at the toroidal angles 0, 2 and -1 rad, where the closed form
    # gives their radii. The method is of fourth order, and with 256 steps a turn the
    # largest error of these lines over the three turns, that of the one nearest to
    # |a| / e, is 7e-10 m. The test holds that these lines go on and close. It does not
    # hold the sign or a factor of the slope: this field is the same on both sides of the
    # angles pi / 2 and -pi / 2, so that a line closes with either wrong. The test of the
    # spiral holds those.
    toroidal_angle = np.array([0.0, 2.0, -1.0])
    radius = np.array(
        [
            radius_of_the_line_that_comes_round(start, angle, scale)
            for start, angle in zip((0.1, 0.25, 0.33), toroidal_angle, strict=True)
        ]
    )
    start_position = np.column_stack(
        [radius * np.cos(toroidal_angle), radius * np.sin(toroidal_angle), [0.4, 0.0, -0.3]]
    )

    section = poincare_section(partial(wire_and_field_across, scale=scale), start_position, 3, 256)

    assert_allclose(section, np.tile(start_position, (4, 1, 1)), rtol=0.0, atol=5e-9)


@pytest.mark.parametrize("scale", [1.0, -1.0])
@pytest.mark.parametrize("steps_per_turn", [16, 32, 64, 256])
def test_section_of_a_line_that_turns_back_ends(scale: float, steps_per_turn: int) -> None:
    # With S above |a| / e the line of `wire_and_field_across` turns back at R = e S and
    # never returns to the half-plane of its start: every point after the start is nan,
    # at each of these numbers of steps. Without the conditions of the Notes the step
    # jumps over the place and every one of these lines returns a finite point.
    #
    # The first start is 1e-6 of |a| / e above it: with 16 and with 32 steps that line
    # passes the place where it turns between two of the four places of a step, the
    # toroidal field has its sign at all four, and the directions of the field end it.
    # The two tests below hold lines that the sign of the toroidal field alone ends, and
    # lines that the radius alone ends.
    starts = np.array([(1.0 + 1.0e-6) / np.e, 0.4, 1.0, 3.0])
    start_position = np.column_stack([starts, np.zeros(4), [0.0, 0.1, -0.2, 0.3]])

    section = np.asarray(
        poincare_section(
            partial(wire_and_field_across, scale=scale), start_position, 2, steps_per_turn
        )
    )

    assert_allclose(section[0], start_position, rtol=0.0)
    assert np.all(np.isnan(section[1:]))


@pytest.mark.parametrize("scale", [1.0, -1.0])
@pytest.mark.parametrize(("start_radius", "steps_per_turn"), [(1.25, 16), (0.54, 32), (0.3763, 64)])
def test_section_of_a_line_that_the_sign_of_the_toroidal_field_alone_ends(
    scale: float, start_radius: float, steps_per_turn: int
) -> None:
    # These lines of `wire_and_field_across` turn back, since S is above |a| / e, here
    # with a part along z of three times the field across. Along each, at its number of
    # steps, the directions of the field at the four places of every step are within 45
    # degrees in the plane of R and phi and in that of z and phi, and the radius stays
    # positive: with those two conditions of the Notes alone the line returns a finite
    # point, between 0.02 and 0.35 m from the axis. At one place the toroidal field has
    # the other sign than at the start, and that ends the line. Without the part along
    # z the directions end these lines as well: in the plane of z and phi the field is
    # then along phi or against it, which is 180 degrees apart.
    start_position = np.array([[start_radius, 0.0, 0.0]])

    section = np.asarray(
        poincare_section(
            partial(wire_and_field_across, scale=scale, along=3.0),
            start_position,
            2,
            steps_per_turn,
        )
    )

    assert_allclose(section[0], start_position, rtol=0.0)
    assert np.all(np.isnan(section[1:]))


@pytest.mark.parametrize(
    ("start_radius", "steps_per_turn"),
    [(34.0, 12), (69.797706615, 16), (1592.439708346, 50), (33424.55197295, 140)],
)
def test_section_of_a_line_from_far_out_ends_where_its_radius_is_not_positive(
    start_radius: float, steps_per_turn: int
) -> None:
    # With a of -1 m these lines of `wire_and_field_across` turn back, since S is far above
    # |a| / e. The steps are much too coarse for them: a step takes the line across the z
    # axis, to a radius that is not positive, and from there the method goes on along
    # lines near the wire, where the toroidal field has the sign of the start and the
    # field turns little in a step. With the first two conditions of the Notes alone each
    # of these lines returns a finite point, 0.31, 0.15, 0.22 and 0.022 m from the axis.
    # The condition on the radius ends them.
    start_position = np.array([[start_radius, 0.0, 0.0]])

    section = np.asarray(
        poincare_section(
            partial(wire_and_field_across, scale=-1.0), start_position, 2, steps_per_turn
        )
    )

    assert_allclose(section[0], start_position, rtol=0.0)
    assert np.all(np.isnan(section[1:]))


def test_line_near_a_point_without_field_ends_while_the_steps_are_too_coarse() -> None:
    # The field of `wire_and_field_across` is zero at (0, a, z). The line with S of
    # 0.3678 m, below a / e, passes it at 2 cm, where the invariant gives R = 0.9794 m at
    # the angle pi / 2, and comes round. With 96 steps a turn the field turns by more
    # than 45 degrees within one step there and the line is ended. With 256 steps it goes
    # on and returns to its start after a turn, to the 2.1e-6 m that the method leaves at
    # that step so close to the point.
    start_position = np.array([[0.3678, 0.0, 0.0]])
    field_function = partial(wire_and_field_across, scale=1.0)

    coarse = np.asarray(poincare_section(field_function, start_position, 1, 96))
    fine = np.asarray(poincare_section(field_function, start_position, 1, 256))

    assert np.all(np.isnan(coarse[1]))
    assert_allclose(fine[1], start_position, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("swing_count", [4, 2])
@pytest.mark.parametrize(("largest_angle_in_degrees", "goes_on"), [(44.0, True), (46.0, False)])
def test_line_ends_where_the_field_turns_by_more_than_45_degrees_in_a_step(
    largest_angle_in_degrees: float, goes_on: bool, swing_count: int
) -> None:
    # The line starts at the toroidal angle zero, and there are 8 steps a turn. A step
    # takes the field at phi = k pi / 4, twice at the angle pi / 8 further and at
    # (k + 1) pi / 4. In the parts along R, phi and z the direction of `turning_field` is
    # there at these angles from the toroidal direction, on one side of it or on the
    # other:
    #
    # - with four swings a turn at 0, A, A and 0, or backwards, so that the two places in
    #   the middle are A from the two at the ends;
    # - with two swings a turn at 0, A / sqrt(2), A / sqrt(2) and A, or backwards, so
    #   that the first and the last place alone are A apart, and no two neighbours are.
    #
    # The largest angle between two of the four is A either way, on either side of 45
    # degrees here. In Cartesian parts the directions would be further apart, by the
    # toroidal angle between the places: pi / 8 from an end to the middle and pi / 4 from
    # end to end. The line that goes on is back at its start: the slopes of the steps of
    # a turn cancel.
    start_position = np.array([[0.9, 0.0, 0.2]])
    field_function = partial(
        turning_field,
        largest_angle=np.deg2rad(largest_angle_in_degrees),
        swing_count=swing_count,
    )

    section = np.asarray(poincare_section(field_function, start_position, 2, 8))

    if goes_on:
        assert_allclose(section, np.tile(start_position, (3, 1, 1)), rtol=0.0, atol=1e-14)
    else:
        assert np.all(np.isnan(section[1:]))


@pytest.mark.parametrize("sine_sign", [-1.0, 1.0])
@pytest.mark.parametrize(("largest_angle_in_degrees", "goes_on"), [(44.0, True), (46.0, False)])
def test_line_ends_where_the_field_turns_by_more_than_45_degrees_from_the_middle_to_an_end(
    largest_angle_in_degrees: float, goes_on: bool, sine_sign: float
) -> None:
    # The line starts at the toroidal angle zero, and there are 8 steps a turn. At the
    # four places of a step the direction of `tilted_turning_field` is at these angles
    # from the toroidal direction, in two steps that follow each other in turn:
    #
    # - with the sine taken off, at 0.5 A, 0, 0 and A, and then at A, 1.5 A, 1.5 A and
    #   0.5 A: the first place is 0.5 A from each of the others, and the two in the
    #   middle are A from the last;
    # - with the sine added, at 0.5 A, 1.5 A, 1.5 A and A, and then at A, 0, 0 and 0.5 A:
    #   the last place is 0.5 A from each of the others, and the two in the middle are A
    #   from the first.
    #
    # So the largest angle, A, is between the two places in the middle and one end, with
    # the other end no more than 0.5 A from any place, on either side of 45 degrees here.
    #
    # The slope of the height depends on the toroidal angle alone, so that the method is
    # Simpson's rule: with the step h = pi / 4 a step adds
    # h R (tan(theta_1) + 4 tan(theta_2) + tan(theta_4)) / 6 to the height. Four steps of
    # a turn add h R (tan(0.5 A) + tan(A)) / 6 each and the other four
    # h R (tan(A) + 4 tan(1.5 A) + tan(0.5 A)) / 6, which is
    # R (pi / 12) (4 tan(0.5 A) + 4 tan(A) + 8 tan(1.5 A)) in a turn, for either sign.
    largest_angle = float(np.deg2rad(largest_angle_in_degrees))
    start_position = np.array([[0.9, 0.0, 0.2]])
    field_function = partial(tilted_turning_field, largest_angle=largest_angle, sine_sign=sine_sign)

    section = np.asarray(poincare_section(field_function, start_position, 2, 8))

    if goes_on:
        rise = (
            0.9
            * (np.pi / 12.0)
            * (
                4.0 * np.tan(0.5 * largest_angle)
                + 4.0 * np.tan(largest_angle)
                + 8.0 * np.tan(1.5 * largest_angle)
            )
        )
        expected = np.tile(start_position, (3, 1, 1))
        expected[:, 0, 2] += rise * np.arange(3)
        assert_allclose(section, expected, rtol=1e-12, atol=1e-14)
    else:
        assert np.all(np.isnan(section[1:]))


@pytest.mark.parametrize(("half_angle_in_degrees", "goes_on"), [(22.0, True), (23.0, False)])
def test_line_ends_where_the_field_turns_by_more_than_45_degrees_between_the_middle_places(
    half_angle_in_degrees: float, goes_on: bool
) -> None:
    # The line starts at the toroidal angle zero and at the height z_0 of `swaying_field`,
    # and there are 8 steps a turn, of h = pi / 4. The two places in the middle of a step
    # are at the same toroidal angle, so in a field whose lines keep their radius, as
    # this one, only a dependence on the height gives them other directions. Here the
    # first place has the direction along phi
    # and the slope zero, so that the second is at z_0 too, with the direction at a from
    # it and the slope R tan(a), up or down. The third is then (h / 2) R tan(a) from
    # z_0, which is the D of the field: the direction there is at a on the other side,
    # and the slope the opposite. The fourth has the direction along phi again, and the
    # step ends at z_0. So the two places in the middle are 2 a apart, and every other
    # two are a apart or less: with a of 22 and of 23 degrees the largest angle is on
    # either side of 45 degrees, and it is between the two places that no end is one of.
    half_angle = float(np.deg2rad(half_angle_in_degrees))
    start_position = np.array([[0.9, 0.0, 0.2]])
    field_function = partial(swaying_field, half_angle=half_angle, height=0.2)

    section = np.asarray(poincare_section(field_function, start_position, 2, 8))

    if goes_on:
        assert_allclose(section, np.tile(start_position, (3, 1, 1)), rtol=0.0, atol=1e-14)
    else:
        assert np.all(np.isnan(section[1:]))


@pytest.mark.parametrize(
    ("largest_angle_in_degrees", "goes_on"), [(31.0, True), (32.5, False), (60.0, False)]
)
def test_line_ends_where_the_field_turns_from_one_side_of_the_toroidal_direction_to_the_other(
    largest_angle_in_degrees: float, goes_on: bool
) -> None:
    # The line starts at the toroidal angle -pi / 16, and there are 8 steps a turn, of
    # h = pi / 4. The four places of a step are then at 4 phi = -pi / 4, pi / 4, pi / 4
    # and 3 pi / 4, and half a turn of 4 phi on in the next step, so that the direction of
    # `radially_turning_field` is at A / sqrt(2) from the toroidal direction at all four:
    # towards the axis at the first and away from it at the three others, or the other
    # way round. Two places of different sides are sqrt(2) A apart in the plane of R and
    # phi, which is 43.8, 46.0 and 84.9 degrees here. The toroidal part is positive and
    # the radius stays positive, so nothing else ends the line. A direction taken
    # without the side of its radial part would be the same at the four places.
    #
    # The slope is R tan(theta), which is linear in R, so a step of the method, Press et
    # al., Eq. (17.1.3), multiplies the radius by a number that the tangents at its
    # places give. With t = tan(A / sqrt(2)) the tangents are -t, t, t, t in one step
    # and t, -t, -t, -t in the next.
    largest_angle = float(np.deg2rad(largest_angle_in_degrees))
    start_angle = -np.pi / 16.0
    start_position = np.array([[0.9 * np.cos(start_angle), 0.9 * np.sin(start_angle), 0.2]])
    field_function = partial(radially_turning_field, largest_angle=largest_angle)

    section = np.asarray(poincare_section(field_function, start_position, 2, 8))

    def growth(first: float, middle: float, last: float) -> float:
        """Factor of the radius in a step whose slopes over the radius are these."""
        step = np.pi / 4.0
        second = middle * (1.0 + 0.5 * step * first)
        third = middle * (1.0 + 0.5 * step * second)
        fourth = last * (1.0 + step * third)
        return float(1.0 + step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth))

    if goes_on:
        tangent = float(np.tan(largest_angle / np.sqrt(2.0)))
        in_a_turn = (growth(-tangent, tangent, tangent) * growth(tangent, -tangent, -tangent)) ** 4
        expected = np.tile(start_position, (3, 1, 1))
        expected[:, 0, :2] *= (in_a_turn ** np.arange(3))[:, None]
        assert_allclose(section, expected, rtol=1e-12)
    else:
        assert np.all(np.isnan(section[1:]))


@pytest.mark.parametrize(
    ("first_place", "second_place"), [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
)
@pytest.mark.parametrize("across_part", [0, 2])
@pytest.mark.parametrize(("angle_in_degrees", "expected"), [(44.0, True), (46.0, False)])
def test_directions_are_compared_at_each_two_of_the_four_places(
    first_place: int, second_place: int, across_part: int, angle_in_degrees: float, expected: bool
) -> None:
    # `poincare_section` asks with `_turns_little` whether the directions at every two
    # of the four places of a step are no more than 45 degrees apart, in the plane of R
    # and phi and in the plane of z and phi. The directions of the first line here are
    # in one of those planes, with the part `across_part` along R or along z: along phi
    # at one place of the pair, at the angle A from phi at the other, and at A / 2 at
    # the two places that are left. So the two places of the pair are A apart in that
    # plane, each of them is A / 2 from each of the other two, and those two have one
    # direction: with A of 46 degrees the pair alone is more than 45 degrees apart, and
    # with 44 degrees no two places are. In the other plane the four directions are all
    # along phi. The second line has the direction along phi at the four places.
    angle = np.deg2rad(angle_in_degrees)
    tilt = np.full(4, 0.5 * angle)
    tilt[first_place] = 0.0
    tilt[second_place] = angle
    turning = np.zeros((4, 3))
    turning[:, 1] = np.cos(tilt)
    turning[:, across_part] = np.sin(tilt)
    steady = np.tile([0.0, 1.0, 0.0], (4, 1))

    directions = jnp.asarray(np.stack([turning, steady], axis=1))

    goes_on = np.asarray(field_line._turns_little(directions))

    assert goes_on.tolist() == [[expected], [True]]


@pytest.mark.parametrize("across_part", [0, 2])
@pytest.mark.parametrize(
    ("half_angle_in_degrees", "expected"), [(22.0, True), (23.0, False), (70.0, False)]
)
def test_directions_on_two_sides_of_the_toroidal_direction_are_their_sum_apart(
    across_part: int, half_angle_in_degrees: float, expected: bool
) -> None:
    # The directions are in one of the two planes, with the part `across_part` along R or
    # along z: at the angle a from phi on one side at the first two places, and at a on
    # the other side at the last two. Two places of different sides are 2 a apart, so the
    # line goes on with a of 22 degrees and ends with 23. A rule that took the angle from
    # phi without its side would find all four alike. With a of 70 degrees the two sides
    # are 140 degrees apart, where the cosine of the angle is below minus that of 45
    # degrees: a rule that took the size of the cosine would let the line go on.
    half_angle = np.deg2rad(half_angle_in_degrees)
    directions = np.zeros((4, 1, 3))
    directions[:, 0, 1] = np.cos(half_angle)
    directions[:, 0, across_part] = np.sin(half_angle) * np.array([1.0, 1.0, -1.0, -1.0])

    goes_on = np.asarray(field_line._turns_little(jnp.asarray(directions)))

    assert goes_on.tolist() == [[expected]]


@pytest.mark.parametrize("across_part", [0, 2])
def test_directions_are_compared_in_two_planes_and_not_in_space(across_part: int) -> None:
    # Two lines that each have one direction at the first three places of a step and
    # another at the last.
    # The parts of a direction are written along phi, along `across_part`, which is R or
    # z, and along the third, and the angles follow from the tangents.
    #
    # - The first line has (1, 0, 0) and (1, tan(40 deg), tan(40 deg)), made unit
    #   vectors. With either part beside phi left out the two are 40 degrees apart, so
    #   the line goes on. In space they are further apart: the cosine of their angle is
    #   1 / sqrt(1 + 2 tan(40 deg)**2), which is that of 49.9 degrees.
    # - The second line has (1, 0, 10) and (1, tan(50 deg), 10). With the third part left
    #   out the two are 50 degrees apart, so the line ends. In space they are nearer:
    #   the cosine of their angle is 101 / sqrt(101 (101 + tan(50 deg)**2)), which is
    #   that of 6.8 degrees.
    #
    # A rule that asked the 45 degrees in space would end the first and keep the second.
    third_part = 2 - across_part
    forty, fifty = np.tan(np.deg2rad(40.0)), np.tan(np.deg2rad(50.0))
    ends = np.zeros((2, 2, 3))
    ends[:, :, 1] = 1.0
    ends[1, 0, across_part], ends[1, 0, third_part] = forty, forty
    ends[:, 1, third_part] = 10.0
    ends[1, 1, across_part] = fifty
    ends /= np.linalg.norm(ends, axis=-1, keepdims=True)
    directions = np.stack([ends[0], ends[0], ends[0], ends[1]])
    in_space = np.rad2deg(np.arccos(np.sum(ends[0] * ends[1], axis=-1)))
    assert_allclose(in_space, [49.9, 6.8], rtol=0.0, atol=0.05)

    goes_on = np.asarray(field_line._turns_little(jnp.asarray(directions)))

    assert goes_on.tolist() == [[True], [False]]


@pytest.mark.parametrize("scale", [1.0, -1.0])
@pytest.mark.parametrize("along", [0.3, 1.0, 10.0])
@pytest.mark.parametrize("steps_per_turn", [16, 32])
def test_part_of_the_field_along_the_wire_keeps_no_line_that_turns_back(
    scale: float, along: float, steps_per_turn: int
) -> None:
    # A uniform part of the field along z changes neither the radius nor the toroidal
    # angle of a line of `wire_and_field_across`, so the same lines turn back with it and
    # have no next point, and a line that comes round returns to the same radius.
    #
    # The second start is 1e-6 of |a| / e above it. With 16 and with 32 steps that line
    # passes the place where it turns between two of the four places of a step, with the
    # toroidal field of one sign at all four. The field turns there by more than 45
    # degrees in the plane of R and phi, which holds no part along z, and that ends the
    # line whatever the part along z. In space, a part along z of the strength of the
    # field across or more leaves the directions within 45 degrees of each other there.
    #
    # The first start comes round. Its height rises by the integral over a turn of
    # dz / dphi = R B_z / B_phi = along R**2 / (a - R sin(phi)), with the radius that
    # `radius_of_the_line_that_comes_round` gives, to the 1e-5 of it that the method
    # leaves at 16 steps.
    starts = np.array([0.2, (1.0 + 1.0e-6) / np.e, 0.4, 1.0])
    start_position = np.column_stack([starts, np.zeros(4), [0.3, 0.0, 0.1, -0.2]])

    section = np.asarray(
        poincare_section(
            partial(wire_and_field_across, scale=scale, along=along),
            start_position,
            1,
            steps_per_turn,
        )
    )
    without = np.asarray(
        poincare_section(
            partial(wire_and_field_across, scale=scale), start_position, 1, steps_per_turn
        )
    )

    def rise_in_an_angle(toroidal_angle: float) -> float:
        radius = radius_of_the_line_that_comes_round(0.2, toroidal_angle, scale)
        return float(along * radius**2 / (scale - radius * np.sin(toroidal_angle)))

    rise, _ = quad(rise_in_an_angle, 0.0, 2.0 * np.pi, epsabs=1e-12, epsrel=1e-12)
    assert np.all(np.isnan(section[1, 1:]))
    assert_allclose(section[1, 0, :2], without[1, 0, :2], rtol=1e-12)
    assert_allclose(section[1, 0, 2] - 0.3, rise, rtol=1e-4)


@pytest.mark.parametrize("pitch_tangent", [0.05, float(np.tan(np.deg2rad(40.0)))])
def test_section_of_a_spiral_matches_closed_form_whatever_its_direction_in_space(
    pitch_tangent: float,
) -> None:
    # The direction of `spiral_field` turns once in space with every turn of the line,
    # and with 8 steps a turn by pi / 4 from the first to the last place of a step. In
    # its parts along R, phi and z it does not turn at all, so the line goes on, at a
    # pitch of 3 degrees and at one of 40 degrees, where a radial part with a wrong sign
    # would turn by more than 45 degrees within a step.
    #
    # The slope is R tan(alpha), which is linear in R. One step of the method then
    # multiplies the radius by the first five terms of the series of exp(x), with
    # x = tan(alpha) pi / 4, Press et al., Eq. (17.1.3). At the pitch of 3 degrees that
    # is the logarithmic spiral itself to x**5 / 120 a step, 1.8e-8 of the radius after
    # the 24 steps of three turns. The expected radii hold the sign and the factor of the
    # slope.
    turn_count, steps_per_turn = 3, 8
    start_position = np.array([[0.6 * np.cos(0.7), 0.6 * np.sin(0.7), -0.1]])
    field_function = partial(spiral_field, pitch_angle=float(np.arctan(pitch_tangent)))

    section = np.asarray(
        poincare_section(field_function, start_position, turn_count, steps_per_turn)
    )

    step = pitch_tangent * 2.0 * np.pi / steps_per_turn
    growth_in_a_step = 1.0 + step + step**2 / 2.0 + step**3 / 6.0 + step**4 / 24.0
    growth = growth_in_a_step ** (steps_per_turn * np.arange(turn_count + 1))
    expected = start_position * np.column_stack([growth, growth, np.ones(turn_count + 1)])[:, None]
    assert_allclose(section, expected, rtol=1e-12)
    if pitch_tangent == 0.05:
        spiral = np.exp(2.0 * np.pi * pitch_tangent * np.arange(turn_count + 1))
        assert_allclose(growth, spiral, rtol=1e-7)


def test_section_of_a_line_that_starts_where_the_toroidal_field_is_zero_ends_at_once() -> None:
    # In a uniform field along z the two slopes are not finite anywhere: the line has no
    # next point in its half-plane, whatever sign its toroidal field has at the start,
    # which here is none. The start itself is returned.
    start_position = np.array([[0.8, 0.3, 0.1]])
    along_z = partial(uniform_field, field_vector=(0.0, 0.0, 1.0))

    section = np.asarray(poincare_section(along_z, start_position, 2, 8))

    assert_allclose(section[0], start_position, rtol=1e-15)
    assert np.all(np.isnan(section[1:]))


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_line_that_turns_back_leaves_the_line_beside_it_and_its_derivatives(
    differentiate: Callable[..., Callable[..., tuple[jax.Array, ...]]],
) -> None:
    # The first line of `wire_and_field_across` comes round and the second turns back.
    # The first is at its start after every turn whatever a is, so its points change with
    # its own start by one in x and in z and not at all with a, and they are those of the
    # line followed alone. The second passes a zero back.
    def section(start_position: jax.Array, scale: jax.Array) -> jax.Array:
        return poincare_section(partial(wire_and_field_across, scale=scale), start_position, 2, 256)

    arguments = (jnp.asarray([[0.25, 0.0, 0.1], [1.0, 0.0, -0.2]]), jnp.asarray(1.0))
    points = np.asarray(section(*arguments))
    alone = np.asarray(section(arguments[0][:1], arguments[1]))
    by_start, by_scale = (
        np.asarray(part) for part in differentiate(section, argnums=(0, 1))(*arguments)
    )

    assert_allclose(points[:, 0], alone[:, 0], rtol=1e-12, atol=1e-12)
    assert np.all(np.isnan(points[1:, 1]))
    assert_allclose(by_scale[:, 0], np.zeros((3, 3)), atol=1e-7)
    by_own_start = by_start[:, 0, [0, 2], 0, :][:, :, [0, 2]]
    assert_allclose(by_own_start, np.tile(np.eye(2), (3, 1, 1)), rtol=0.0, atol=1e-6)
    assert_allclose(by_start[:, 0, :, 1, :], np.zeros((3, 3, 3)), atol=0.0)
    assert_allclose(by_start[1:, 1], np.zeros((2, 3, 2, 3)), atol=0.0)
    assert_allclose(by_scale[1:, 1], np.zeros((2, 3)), atol=0.0)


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


def wire_and_rising_field(position: jax.Array, coil_current: float | jax.Array) -> jax.Array:
    """The field of a wire on the z axis plus a uniform part along z, both with the current.

    The field is MU_0 I / (2 pi) ((-y, x, 0) / rho**2 + (0, 0, 0.2)), with rho the
    distance from the z axis. Its direction does not depend on the current. On the z
    axis it is not finite, and neither is its derivative in the current.
    """
    radial_distance_squared = position[:, 0] ** 2 + position[:, 1] ** 2
    parts = (
        jnp.stack(
            [-position[:, 1], position[:, 0], 0.2 * radial_distance_squared],
            axis=-1,
        )
        / radial_distance_squared[:, None]
    )
    return MU_0 * coil_current / (2.0 * jnp.pi) * parts


def rising_field_without_a_derivative_in_a_region(
    position: jax.Array,
    strength: float | jax.Array,
    region: tuple[float, float, float, float],
    drift: float,
) -> jax.Array:
    """The field (d x - y, d y + x, 0.1), without a derivative in ``strength`` in a region.

    With the drift d, its radial part is d R and its toroidal part R, so Frerichs,
    arXiv:2402.05225, Eq. (13) gives dR/dphi = d R and dz/dphi = 0.1 m: a line from the
    distance R_0 from the z axis is at R_0 exp(d phi) and rises by 0.1 m per radian.

    The region is given by the bounds between which its x and its z lie, in m:
    ``(x_low, x_high, z_low, z_high)``. There the part along z has the root of zero times
    the strength added to it, which is zero and whose derivative in the strength is
    infinity times zero, nan. Elsewhere the field does not depend on the strength.
    """
    x_low, x_high, z_low, z_high = region
    in_region = (
        (position[:, 0] > x_low)
        & (position[:, 0] < x_high)
        & (position[:, 2] > z_low)
        & (position[:, 2] < z_high)
    )
    under_the_root = jnp.where(in_region, 0.0 * strength, 1.0)
    added = jnp.where(in_region, jnp.sqrt(under_the_root), 0.0)
    return jnp.stack(
        [
            drift * position[:, 0] - position[:, 1],
            drift * position[:, 1] + position[:, 0],
            0.1 + added,
        ],
        axis=-1,
    )


@pytest.mark.parametrize("first_coordinate", [0.0, np.nan, np.inf])
@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_line_that_cannot_be_followed_leaves_the_derivatives_in_a_parameter_of_the_field(
    differentiate: Callable[..., Callable[..., jax.Array]], first_coordinate: float
) -> None:
    # Point 13 of issue 134. The first line starts on the z axis, or at a distance from
    # it that is not finite, where `wire_and_rising_field` has a derivative in the
    # current that is not finite. Up to that issue reverse mode multiplied it by the zero
    # that the points of that line pass back, and the derivative of the second line in
    # the current was nan. The second line starts at a distance of 1 m from the axis,
    # where dz/dphi = R B_z / B_phi = 0.2 m: after a turn it is 0.4 pi m above its start,
    # whatever the current is, so its derivative in the current is zero.
    start_position = jnp.asarray([[first_coordinate, 0.0, 0.1], [1.0, 0.0, -0.2]])

    def section(coil_current: jax.Array) -> jax.Array:
        return poincare_section(
            partial(wire_and_rising_field, coil_current=coil_current), start_position, 1, 16
        )

    points = np.asarray(section(jnp.asarray(2000.0)))
    by_current = np.asarray(differentiate(section)(jnp.asarray(2000.0)))

    assert_allclose(points[1, 1], [1.0, 0.0, -0.2 + 0.4 * np.pi], rtol=1e-13, atol=1e-13)
    assert np.all(np.isnan(points[1, 0]))
    assert_allclose(by_current[:, 1], np.zeros((2, 3)), atol=1e-15)


@pytest.mark.parametrize("first_height", [np.nan, np.inf])
@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_line_without_a_field_at_its_start_leaves_the_derivatives_in_a_parameter_of_the_field(
    differentiate: Callable[..., Callable[..., jax.Array]], first_height: float
) -> None:
    # The field (-y, x, 0.1 I z) reads the height, and is not finite at the start of the
    # first line, whose height alone is not finite: that line ends in its first step,
    # and the field has no derivative in I there. The second line keeps its radius R,
    # and dz/dphi = R B_z / B_phi = 0.1 I z, so after a turn it is at z_0 exp(0.2 pi I),
    # which changes with I by 0.2 pi z_0 exp(0.2 pi I): -0.2356 m for z_0 = -0.2 m and
    # I = 1. The sixteen steps of the fourth order leave 1e-8 of the height and 1e-7 of
    # that derivative. Up to issue 134 reverse mode gave nan for the derivative.
    start_position = jnp.asarray([[0.5, 0.0, first_height], [1.0, 0.0, -0.2]])

    def section(coil_current: jax.Array) -> jax.Array:
        def field_function(position: jax.Array) -> jax.Array:
            return jnp.stack(
                [-position[:, 1], position[:, 0], 0.1 * coil_current * position[:, 2]], axis=-1
            )

        return poincare_section(field_function, start_position, 1, 16)

    points = np.asarray(section(jnp.asarray(1.0)))
    by_current = np.asarray(differentiate(section)(jnp.asarray(1.0)))

    growth = np.exp(0.2 * np.pi)
    assert_allclose(points[1, 1], [1.0, 0.0, -0.2 * growth], rtol=1e-6, atol=1e-13)
    assert_allclose(points[0, 0, :2], [0.5, 0.0], rtol=0.0, atol=0.0)
    assert np.all(np.isnan(points[1, 0]))
    assert_allclose(by_current[1, 1], [0.0, 0.0, -0.04 * np.pi * growth], rtol=1e-6, atol=1e-15)
    assert_allclose(by_current[0, 1], np.zeros(3), atol=0.0)
    assert_allclose(-0.04 * np.pi * growth, -0.2356, rtol=1e-3)


@pytest.mark.parametrize("first_coordinate", [0.0, np.nan, np.inf])
@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
@pytest.mark.parametrize(
    ("region", "drift"),
    [
        ((-np.inf, -0.5, -np.inf, -0.1), 0.0),
        ((0.99, np.inf, -0.19, 0.0), 0.0),
        ((1.005, 1.05, -0.21, -0.19), 0.1),
    ],
    ids=["on the circle through the start", "above the start", "outward from the start"],
)
def test_line_that_cannot_be_followed_asks_the_field_at_no_place_of_its_own(
    region: tuple[float, float, float, float],
    drift: float,
    differentiate: Callable[..., Callable[..., jax.Array]],
    first_coordinate: float,
) -> None:
    # The second line starts at (1, 0, -0.2) m and rises by 0.1 m per radian, at its
    # radius of 1 m where the field has no drift.
    # `rising_field_without_a_derivative_in_a_region` has no derivative in
    # the strength in a region at none of whose places the steps ask the field for that
    # line, so its derivative in the strength is zero. The first line cannot be followed,
    # and every step asks the field for it at the start of the second. Where the field is
    # asked for it in the region, reverse mode multiplies the derivative there by the zero
    # that the first line passes back, and the derivative of the second line is nan.
    #
    # The first region is x below -0.5 m with z below -0.1 m. The second line has an x
    # below -0.5 m from a third of a turn to two thirds, where it is 0.009 m to 0.22 m
    # high. A line that begins every step at the radius and the height of that start, at
    # the angle of the step, is asked on the circle about the z axis through that start,
    # in the region.
    #
    # The second region is x above 0.99 m with z between -0.19 m and 0. The second line
    # has an x above 0.99 m within 0.14 rad of a whole turn, and half a step is 0.196
    # rad: there the field is asked for it only at its start, at z = -0.2 m, and at the
    # end of the turn, at 0.43 m. A line that is held at the angle of that start and is
    # asked at the four places of a step from it is asked at (1, 0, -0.180) m and at
    # (1, 0, -0.161) m, in the region.
    #
    # The third region is x between 1.005 m and 1.05 m with z between -0.21 m and -0.19 m,
    # in the field with a drift of 0.1: the second line goes outward as exp(0.1 phi) and
    # ends the turn at exp(0.2 pi) = 1.874 m from the axis, which sixteen steps of the
    # fourth order give to 1.2e-8 of it. The field is asked for it within 0.01 m of the
    # height of its start only at its start, where its x is 1 m. A line that is held at
    # the angle and the height of that start, and not at its radius, is asked at
    # (1.0196, 0, -0.2) m, (1.0200, 0, -0.2) m and (1.0401, 0, -0.2) m, in the region.
    start_position = jnp.asarray([[first_coordinate, 0.0, 0.1], [1.0, 0.0, -0.2]])

    def section(strength: jax.Array) -> jax.Array:
        return poincare_section(
            partial(
                rising_field_without_a_derivative_in_a_region,
                strength=strength,
                region=region,
                drift=drift,
            ),
            start_position,
            1,
            16,
        )

    points = np.asarray(section(jnp.asarray(1.0)))
    by_strength = np.asarray(differentiate(section)(jnp.asarray(1.0)))

    end_of_the_turn = [np.exp(2.0 * np.pi * drift), 0.0, -0.2 + 0.2 * np.pi]
    assert_allclose(points[1, 1], end_of_the_turn, rtol=1e-13 if drift == 0.0 else 1e-7, atol=1e-13)
    assert np.all(np.isnan(points[1, 0]))
    assert_allclose(by_strength[:, 1], np.zeros((2, 3)), atol=1e-15)


def test_line_that_cannot_be_followed_has_the_points_of_its_own_start() -> None:
    # The steps ask the field for such a line at the start of the first line that can be
    # followed from a finite place, and what is returned for it is what its own start
    # gives: nan throughout on the z axis, and from its first step at a distance from
    # the axis that is not finite. Where no step is taken, every recorded point repeats
    # the start, for a line at a distance that is not finite too, and the line on the
    # axis is nan as it is with steps. A line whose height alone is not finite is not
    # such a line here: `rising_field` does not read the height, and follows it at its
    # radius. Each line has the same points beside the others and alone.
    start_position = np.array(
        [
            [np.inf, 0.0, 0.1],
            [0.0, 0.0, 0.3],
            [0.6, 0.8, 0.0],
            [1.0, 0.0, np.nan],
            [0.0, 2.0, np.inf],
        ]
    )
    field_function = partial(rising_field, pitch=0.1)

    stepped = np.asarray(poincare_section(field_function, start_position, 2, 8))
    held = np.asarray(poincare_section(field_function, start_position, 2, 0))

    assert_allclose(stepped[0, 0], [np.inf, np.nan, 0.1], rtol=0.0)
    assert np.all(np.isnan(stepped[1:, 0]))
    assert np.all(np.isnan(stepped[:, 1]))
    assert_allclose(stepped[:, 2, :2], np.tile([0.6, 0.8], (3, 1)), rtol=1e-13)
    assert_allclose(stepped[:, 2, 2], 0.2 * np.pi * np.arange(3), rtol=1e-13, atol=1e-13)
    assert_allclose(stepped[:, 3], np.tile([1.0, 0.0, np.nan], (3, 1)), rtol=1e-13, atol=1e-13)
    assert_allclose(stepped[:, 4], np.tile([0.0, 2.0, np.inf], (3, 1)), rtol=1e-13, atol=1e-13)
    assert_allclose(held[:, 0], np.tile([np.inf, np.nan, 0.1], (3, 1)), rtol=0.0)
    assert np.all(np.isnan(held[:, 1]))
    assert_allclose(held[:, 2], np.tile([0.6, 0.8, 0.0], (3, 1)), rtol=1e-15, atol=0.0)
    for line in range(5):
        alone = np.asarray(poincare_section(field_function, start_position[line : line + 1], 2, 8))
        assert_array_equal(alone[:, 0], stepped[:, line])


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
