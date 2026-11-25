"""Tracing of magnetic field lines and Poincaré sections."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._validation import as_vectors

FieldFunction = Callable[[Array], Array]
"""A magnetic field: maps positions of shape ``(N, 3)`` in m to fields ``(N, 3)`` in T."""


def trace_field_line(
    field_function: FieldFunction,
    start_position: ArrayLike,
    step_length: ArrayLike,
    step_count: int,
) -> Array:
    r"""Trace magnetic field lines in steps of arc length.

    Parameters
    ----------
    field_function : FieldFunction
        The magnetic field: a function from positions of shape ``(N, 3)``, in m, to
        fields of shape ``(N, 3)``, in T. Only its direction matters.
    start_position : ArrayLike
        Starting point of each line, in m, of shape ``(N, 3)``.
    step_length : ArrayLike
        Arc length of one step, in m, a scalar. A negative value traces against the
        field. Zero leaves every line at its start.
    step_count : int
        Number of steps. A value below 1 returns only the starting points.

    Returns
    -------
    Array
        The points of each line, in m, of shape ``(step_count + 1, N, 3)``. The first
        entry is ``start_position``. From the step at which a line meets a point
        where the field is zero or not finite, the rest of that line is ``nan``.

    Raises
    ------
    ValueError
        If ``start_position`` does not have shape ``(N, 3)``.

    Notes
    -----
    A field line is a curve that is tangent to the field everywhere. Parametrized by
    its arc length :math:`s`, that definition reads

    .. math::

        \frac{d\mathbf{x}}{ds} = \frac{\mathbf{B}(\mathbf{x})}{|\mathbf{B}(\mathbf{x})|}.

    The same curve with the toroidal angle as the independent variable is Eq. (13)
    of [1]_, which `poincare_section` uses. The equation is integrated with the
    classical fourth-order Runge-Kutta method [2]_ at a fixed step, so the error after
    a given arc length falls as the fourth power of ``step_length``.

    References
    ----------
    .. [1] H. Frerichs, "FLARE: field line analysis and reconstruction for 3D plasma
       boundary modeling", Nucl. Fusion 64, 106034 (2024), arXiv:2402.05225,
       Eq. (13).
    .. [2] W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery,
       Numerical Recipes, 3rd edition, Cambridge University Press (2007),
       Eq. (17.1.3).

    Examples
    --------
    A line of a uniform field along z:

    >>> import jax.numpy as jnp
    >>> import bforge
    >>> def uniform(position):
    ...     return jnp.zeros_like(position).at[:, 2].set(1.0)
    >>> line = bforge.trace_field_line(uniform, [[0.0, 0.0, 0.0]], 0.5, 4)
    >>> float(line[-1, 0, 2])
    2.0
    """
    start = as_vectors(start_position, "start_position")
    step = jnp.asarray(step_length, dtype=jnp.float64)

    def _unit_tangent(_: Array, points: Array) -> Array:
        """Return the direction of the field at each point; the arc length does not enter."""
        field = field_function(points)
        # Dividing by the largest component first keeps the squares in the norm from
        # underflowing for a weak field or overflowing for a strong one.
        scaled_field = field / jnp.max(jnp.abs(field), axis=-1, keepdims=True)
        magnitude: Array = jnp.linalg.norm(scaled_field, axis=-1, keepdims=True)
        return scaled_field / magnitude

    def _advance(points: Array, _: None) -> tuple[Array, Array]:
        """Move every line one step and record where it is."""
        next_points = _runge_kutta_step(_unit_tangent, jnp.zeros(()), points, step)
        return next_points, next_points

    _, traced = jax.lax.scan(_advance, start, None, length=max(step_count, 0))
    return jnp.concatenate([start[None, :, :], traced])


def poincare_section(
    field_function: FieldFunction,
    start_position: ArrayLike,
    turn_count: int,
    steps_per_turn: int,
) -> Array:
    r"""Find where field lines return to their starting toroidal angle.

    Each line is followed around the z axis in the direction of increasing toroidal
    angle, and its position is recorded after every full turn. The recorded points of
    one line all lie in the half-plane through the z axis that contains its start,
    which is its Poincaré section.

    Parameters
    ----------
    field_function : FieldFunction
        The magnetic field: a function from positions of shape ``(N, 3)``, in m, to
        fields of shape ``(N, 3)``, in T. Only its direction matters.
    start_position : ArrayLike
        Starting point of each line, in m, of shape ``(N, 3)``.
    turn_count : int
        Number of turns about the z axis. A value below 1 returns only the starting
        points.
    steps_per_turn : int
        Number of integration steps in one turn. A value below 1 does no
        integration, and every recorded point repeats the start.

    Returns
    -------
    Array
        The position of each line after each turn, in m, of shape
        ``(turn_count + 1, N, 3)``. The first entry is ``start_position``. A line
        that starts on the z axis, where the toroidal angle is undefined, is ``nan``
        throughout. From the turn in which a line meets a point where the toroidal
        field is zero or the field is not finite, the rest of that line is ``nan``
        or ``inf``.

    Raises
    ------
    ValueError
        If ``start_position`` does not have shape ``(N, 3)``.

    Notes
    -----
    In cylindrical coordinates :math:`(R, \varphi, Z)` a field line obeys [1]_

    .. math::

        \frac{dR}{d\varphi} = \frac{R\, B_R}{B_\varphi}, \qquad
        \frac{dZ}{d\varphi} = \frac{R\, B_Z}{B_\varphi}.

    These are integrated in :math:`\varphi` with the classical fourth-order
    Runge-Kutta method [2]_ at a fixed step of :math:`2\pi` over ``steps_per_turn``,
    so every recorded point is at the starting angle exactly. Where the toroidal field
    is against the direction of increasing angle, the line is followed against the
    field.

    References
    ----------
    .. [1] H. Frerichs, "FLARE: field line analysis and reconstruction for 3D plasma
       boundary modeling", Nucl. Fusion 64, 106034 (2024), arXiv:2402.05225,
       Eq. (13).
    .. [2] W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery,
       Numerical Recipes, 3rd edition, Cambridge University Press (2007),
       Eq. (17.1.3).

    Examples
    --------
    A line of a field that circles the z axis and rises by 0.1 m per radian returns
    one turn later, :math:`0.2\pi` m higher:

    >>> import jax.numpy as jnp
    >>> import bforge
    >>> def helical(position):
    ...     x, y = position[:, 0], position[:, 1]
    ...     return jnp.stack([-y, x, 0.1 * jnp.ones_like(x)], axis=-1)
    >>> section = bforge.poincare_section(helical, [[1.0, 0.0, 0.0]], 1, 8)
    >>> float(section[-1, 0, 2])
    0.62832
    """
    start = as_vectors(start_position, "start_position")
    start_radius = jnp.hypot(start[:, 0], start[:, 1])
    start_angle = jnp.arctan2(start[:, 1], start[:, 0])
    angle_step = 2.0 * jnp.pi / jnp.maximum(steps_per_turn, 1)

    def _cylindrical_slope(angle_offset: Array, radius_and_height: Array) -> Array:
        """Return the derivative of each line's radius and height in toroidal angle."""
        radius, height = radius_and_height[:, 0], radius_and_height[:, 1]
        cosine = jnp.cos(start_angle + angle_offset)
        sine = jnp.sin(start_angle + angle_offset)
        field = field_function(jnp.stack([radius * cosine, radius * sine, height], axis=-1))
        radial_field = field[:, 0] * cosine + field[:, 1] * sine
        toroidal_field = field[:, 1] * cosine - field[:, 0] * sine
        slope_ratio = jnp.stack([radial_field, field[:, 2]], axis=-1) / toroidal_field[:, None]
        return radius[:, None] * slope_ratio

    def _advance_one_step(radius_and_height: Array, step_index: Array) -> tuple[Array, None]:
        """Move every line one step in toroidal angle."""
        next_state = _runge_kutta_step(
            _cylindrical_slope, step_index * angle_step, radius_and_height, angle_step
        )
        return next_state, None

    def _advance_one_turn(radius_and_height: Array, _: None) -> tuple[Array, Array]:
        """Move every line one full turn and record where it is."""
        next_state, _ = jax.lax.scan(
            _advance_one_step, radius_and_height, jnp.arange(max(steps_per_turn, 0))
        )
        return next_state, next_state

    start_state = jnp.stack([start_radius, start[:, 2]], axis=-1)
    _, turn_states = jax.lax.scan(_advance_one_turn, start_state, None, length=max(turn_count, 0))
    states = jnp.concatenate([start_state[None, :, :], turn_states])
    section = jnp.stack(
        [
            states[:, :, 0] * jnp.cos(start_angle),
            states[:, :, 0] * jnp.sin(start_angle),
            states[:, :, 1],
        ],
        axis=-1,
    )
    return jnp.where((start_radius == 0.0)[None, :, None], jnp.nan, section)


def _runge_kutta_step(
    slope: Callable[[Array, Array], Array], parameter: Array, state: Array, step: Array
) -> Array:
    """Advance an ordinary differential equation by one classical Runge-Kutta step.

    Parameters
    ----------
    slope : Callable[[Array, Array], Array]
        The derivative of the state with respect to the independent parameter, as a
        function of the parameter and the state.
    parameter : Array
        The independent parameter at the start of the step, a scalar in its own
        units.
    state : Array
        The state at the start of the step, in its own units, of any shape.
    step : Array
        The step in the independent parameter, a scalar in the parameter's units.

    Returns
    -------
    Array
        The state after the step, in the units and shape of ``state``.
    """
    first = slope(parameter, state)
    second = slope(parameter + 0.5 * step, state + 0.5 * step * first)
    third = slope(parameter + 0.5 * step, state + 0.5 * step * second)
    fourth = slope(parameter + step, state + step * third)
    return state + step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth)
