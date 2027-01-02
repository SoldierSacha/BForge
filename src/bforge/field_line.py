"""Tracing of magnetic field lines and Poincaré sections."""

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array
from jax.lax import stop_gradient
from numpy.typing import ArrayLike

from bforge._guard import guarded
from bforge._validation import as_vectors

FieldFunction = Callable[[Array], Array]
"""A magnetic field: maps positions of shape ``(N, 3)`` in m to fields ``(N, 3)`` in T."""

# Cosine of the largest angle, 45 degrees, between the directions of the field at two of
# the four places at which a step of `poincare_section` takes it, in the plane of R and
# phi and in that of Z and phi. A line ends in a step over which the field turns further
# in one of the two. The angle is this package's choice: the Notes of `poincare_section`
# say what it is for, and docs/validation.md from which trials it comes.
_LARGEST_TURN_COSINE = math.sqrt(0.5)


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
        where the field is zero or not finite, the rest of that line is ``nan``. Such
        a line leaves the derivatives of the other lines finite, unless
        ``field_function`` itself returns a derivative that is not finite for the
        point at which it has no field.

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

    def _direction(field: Array) -> Array:
        """Return each field over its strength."""
        # Dividing by the largest component first keeps the squares in the norm from
        # underflowing for a weak field or overflowing for a strong one.
        scaled_field = field / jnp.max(jnp.abs(field), axis=-1, keepdims=True)
        magnitude: Array = jnp.linalg.norm(scaled_field, axis=-1, keepdims=True)
        return scaled_field / magnitude

    def _unit_tangent(_: Array, points: Array) -> tuple[Array, Array]:
        """Return the direction of the field at each point; the arc length does not enter."""
        return _finite_slope(_direction, field_function(points))

    def _advance(lines: tuple[Array, Array], _: None) -> tuple[tuple[Array, Array], Array]:
        """Move every line one step and record where it is."""
        points, is_traced = _advance_lines(
            _unit_tangent, _is_finite_at_every_place, jnp.zeros(()), lines, step
        )
        return (points, is_traced), jnp.where(is_traced, points, jnp.nan)

    every_line = jnp.ones((start.shape[0], 1), dtype=bool)
    _, traced = jax.lax.scan(
        _advance, (_held_where_not_finite(start), every_line), None, length=max(step_count, 0)
    )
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
        throughout. From the turn in which a line ends, the rest of that line is
        ``nan``. A line ends in a step in which, at one of the four places at which
        the step takes the field, the field is not finite, its toroidal part is zero
        or has not the sign that it has at the start of the line, or the distance of
        the line from the z axis is not positive, and in a step in which the
        directions of the field at two of those places are more than 45 degrees
        apart in the plane of R and phi or in that of Z and phi. The Notes say what
        that is for. Such a line leaves the
        derivatives of the other lines finite, unless ``field_function`` itself
        returns a derivative that is not finite for the point at which it has no
        field. A line that starts on the z axis, at a distance from it that is not
        finite, or where the field is not finite, is known not to be followed before
        its first step: the field is asked at the starts once, for its value alone.
        Where ``steps_per_turn`` is 1 or more and another line starts at a finite
        place and can be followed, every step asks the field for it at the start of
        the first such line and at no place of its own, and it leaves the derivatives
        of the other lines finite whatever derivative ``field_function`` returns at
        its start.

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

    A line that turns back in its toroidal angle cannot be followed in that angle past
    the place where it turns: there the toroidal field is zero and the slope of the
    radius or of the height is infinite. A fixed step can jump over the place and go
    on with finite positions that are not on the line. Three conditions on the four
    places at which a step takes the field are there to end such a line. The toroidal
    field has the sign there that it has at the start of the line. The directions of
    the field at any two of the places are no more than 45 degrees apart in the plane
    of :math:`R` and :math:`\varphi` and in the plane of :math:`Z` and
    :math:`\varphi`, each for itself: the angle in a plane is the one between the two
    directions with their part across it left out, so that the part of a field along
    :math:`Z` does not enter the angle of the first plane. And the radius
    :math:`R` of the line is positive at each. No one of them is enough alone, and
    the three together end many such lines and not all:
    :ref:`the validation record <validation-field-lines-that-turn-back>` counts what
    they end and what they miss in a field whose lines have a closed form. There they
    end every line that was tried, turns back and starts on one half-axis, with 3
    steps in a turn or more, and every such line that was tried with a uniform part of
    the field along z added. They miss some of the lines that start beside the point
    without field of that case. The condition on the directions also ends a line that
    passes close to a point without field, or winds closely about a conductor that runs
    around the axis, while the steps are too coarse for it, although that line returns:
    with enough steps in a turn it goes on. The 45 degrees are this
    package's choice and come from no source: the record has the trials that they
    come from. A line that goes on is not shown to be right by the conditions: its
    error is that of the method at its step.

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
    given_start = _held_where_not_finite(as_vectors(start_position, "start_position"))
    # A line that starts on the z axis has no toroidal angle. One that starts at a
    # distance from the axis that is not finite has a slope that is not finite, and one
    # at whose start the field is not finite has no sense of the toroidal field for its
    # steps to keep: each ends in its first step. None of them can be followed, which
    # is known before the first step: from the start, and from the field there, which
    # is asked once for its value alone. Where `steps_per_turn` is 1 or more and a line
    # that can be followed starts at a finite place, the steps ask the field for such a
    # line at the start of the first line that does, at every place of every step, so
    # that such a line brings to the other lines no derivative of the field from its own
    # start, or from a place at which no line that is followed asks the field. Its points
    # are those of its own start, as they were: nan from its first step, and throughout
    # on the z axis.
    given_angle, given_state, off_axis = _cylindrical_start(given_start)
    field_at_start = stop_gradient(field_function(given_start))
    has_field = jnp.all(jnp.isfinite(field_at_start), axis=-1, keepdims=True)
    is_followed = off_axis & jnp.isfinite(given_state[:, :1]) & has_field
    can_stand_in = is_followed & jnp.isfinite(given_start[:, 2:])
    is_stand_in = can_stand_in & (jnp.cumsum(can_stand_in, axis=0) == 1)
    stand_in = jnp.sum(jnp.where(is_stand_in, stop_gradient(given_start), 0.0), axis=0)
    has_a_stand_in = jnp.any(can_stand_in) & (steps_per_turn >= 1)
    asks_on_its_way = is_followed | ~has_a_stand_in
    start = jnp.where(asks_on_its_way, given_start, stand_in)
    start_angle, start_state, _ = _cylindrical_start(start)
    goes_on_at_first = jnp.where(has_a_stand_in, is_followed, off_axis)
    angle_step = 2.0 * jnp.pi / jnp.maximum(steps_per_turn, 1)

    def _field_on_lines(angle_offset: Array, radius_and_height: Array) -> tuple[Array, ...]:
        """Return each line's radius, the field on it, and the cosine and sine of its angle."""
        # A line that has another's start for its own stays there, in its angle too.
        angle = start_angle + jnp.where(asks_on_its_way, angle_offset, 0.0)
        radius_and_height = jnp.where(asks_on_its_way, radius_and_height, start_state)
        radius, height = radius_and_height[:, :1], radius_and_height[:, 1:]
        cosine = jnp.cos(angle)
        sine = jnp.sin(angle)
        field = field_function(jnp.concatenate([radius * cosine, radius * sine, height], axis=-1))
        return radius, field, cosine, sine

    def _slope(radius: Array, field: Array, cosine: Array, sine: Array) -> Array:
        """Return the derivative of each line's radius and height in toroidal angle."""
        radial_field = field[:, :1] * cosine + field[:, 1:2] * sine
        toroidal_field = field[:, 1:2] * cosine - field[:, :1] * sine
        slope_ratio = jnp.concatenate([radial_field, field[:, 2:]], axis=-1) / toroidal_field
        return radius * slope_ratio

    def _cylindrical_direction(field: Array, cosine: Array, sine: Array) -> Array:
        """Return the direction of each field, in its parts along R, phi and z."""
        # Dividing by the largest component first keeps the squares in the norm from
        # underflowing for a weak field or overflowing for a strong one.
        scaled_field = field / jnp.max(jnp.abs(field), axis=-1, keepdims=True)
        unit_field = scaled_field / jnp.linalg.norm(scaled_field, axis=-1, keepdims=True)
        return jnp.concatenate(
            [
                unit_field[:, :1] * cosine + unit_field[:, 1:2] * sine,
                unit_field[:, 1:2] * cosine - unit_field[:, :1] * sine,
                unit_field[:, 2:],
            ],
            axis=-1,
        )

    # Whether the toroidal field at the start of each line is along the increasing
    # angle, against it, or neither: 1, -1, and 0 or nan. A line of neither ends in its
    # first step, where its slope is not finite.
    start_direction = _cylindrical_direction(
        field_at_start, jnp.cos(given_angle), jnp.sin(given_angle)
    )
    start_sign = jnp.sign(start_direction[:, 1:2])

    def _slope_and_direction(angle_offset: Array, radius_and_height: Array) -> tuple[Array, Array]:
        """Return the slope of each line, and the direction of the field where it goes on.

        The slope is zero where it is not finite. The direction is nan there, where the
        toroidal field has not the sign that it has at the start of the line, and where
        the radius of the line is not positive.
        """
        radius, field, cosine, sine = _field_on_lines(angle_offset, radius_and_height)
        slope, is_finite = _finite_slope(_slope, radius, field, cosine, sine)
        direction = _cylindrical_direction(field, cosine, sine)
        is_forward = jnp.sign(direction[:, 1:2]) == start_sign
        is_off_axis = radius > 0.0
        return slope, jnp.where(is_finite & is_forward & is_off_axis, direction, jnp.nan)

    def _advance_one_step(
        lines: tuple[Array, Array], step_index: Array
    ) -> tuple[tuple[Array, Array], None]:
        """Move every line one step in toroidal angle."""
        angle_offset = step_index * angle_step
        return (
            _advance_lines(_slope_and_direction, _turns_little, angle_offset, lines, angle_step),
            None,
        )

    def _advance_one_turn(
        lines: tuple[Array, Array], _: None
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        """Move every line one full turn and record where it is."""
        lines, _ = jax.lax.scan(_advance_one_step, lines, jnp.arange(max(steps_per_turn, 0)))
        return lines, lines

    _, (turn_states, turn_is_traced) = jax.lax.scan(
        _advance_one_turn, (start_state, goes_on_at_first), None, length=max(turn_count, 0)
    )
    states = jnp.concatenate([given_state[None, :, :], turn_states])
    is_traced = jnp.concatenate([off_axis[None, :, :], turn_is_traced])
    return guarded(
        lambda radius, height, cosine, sine: jnp.concatenate(
            [radius * cosine, radius * sine, height], axis=-1
        ),
        is_traced,
        states[:, :, :1],
        states[:, :, 1:],
        jnp.cos(given_angle),
        jnp.sin(given_angle),
        otherwise=jnp.nan,
    )


def _cylindrical_start(start: Array) -> tuple[Array, Array, Array]:
    """Toroidal angle, radius and height of the starting points of field lines.

    Parameters
    ----------
    start : Array
        Starting point of each line, in m, of shape ``(N, 3)``.

    Returns
    -------
    tuple[Array, Array, Array]
        The toroidal angle of each start, in rad and of shape ``(N, 1)``; its distance
        from the z axis and its height, in m and of shape ``(N, 2)``; and whether it is
        off the z axis, of shape ``(N, 1)``. A start on the z axis has no angle: its
        angle and its distance are zero, with derivatives of zero.
    """
    off_axis = ((start[:, 0] != 0.0) | (start[:, 1] != 0.0))[:, None]
    radius = guarded(jnp.hypot, off_axis, start[:, :1], start[:, 1:2], otherwise=0.0)
    angle = guarded(jnp.arctan2, off_axis, start[:, 1:2], start[:, :1], otherwise=0.0)
    return angle, jnp.concatenate([radius, start[:, 2:]], axis=-1), off_axis


def _held_where_not_finite(start: Array) -> Array:
    """Cut the derivatives with respect to the starting points that are not finite.

    Parameters
    ----------
    start : Array
        Starting point of each line, in m, of shape ``(N, 3)``.

    Returns
    -------
    Array
        The same points. No derivative passes to a start that has a coordinate that
        is ``nan`` or infinite: the field at such a place has none.
    """
    is_finite = jnp.all(jnp.isfinite(start), axis=-1, keepdims=True)
    return jnp.where(is_finite, start, stop_gradient(start))


def _finite_slope(operation: Callable[..., Array], *arguments: Array) -> tuple[Array, Array]:
    """Slope of each line, with zero in the place of one that is not finite.

    Parameters
    ----------
    operation : Callable[..., Array]
        The slope of the lines, of shape ``(N, K)``, as a function of ``arguments``.
    *arguments : Array
        Arguments of the operation, each with ``N`` rows.

    Returns
    -------
    tuple[Array, Array]
        The slope of each line, of shape ``(N, K)``, and whether every component of it
        is finite, of shape ``(N, 1)``. Where one is not, the slope is zero and has
        derivatives of zero.
    """
    is_finite = jnp.all(jnp.isfinite(operation(*arguments)), axis=-1, keepdims=True)
    return guarded(operation, is_finite, *arguments, otherwise=0.0), is_finite


def _is_finite_at_every_place(is_finite: Array) -> Array:
    """Whether the slope of each line is finite at every place of a step.

    Parameters
    ----------
    is_finite : Array
        Whether the slope of each line is finite at each of the four places at which
        a step takes it, of shape ``(4, N, 1)``.

    Returns
    -------
    Array
        Whether it is finite at all four, of shape ``(N, 1)``.
    """
    return jnp.all(is_finite, axis=0)


def _turns_little(directions: Array) -> Array:
    """Whether the field keeps its direction over the places of a step.

    Parameters
    ----------
    directions : Array
        The direction of the field on each line at each of the four places at which a
        step takes it, as unit vectors in their parts along R, phi and Z, of shape
        ``(4, N, 3)``. An entry that is ``nan`` stands for a place from which the line
        cannot go on.

    Returns
    -------
    Array
        Whether the directions at every two of the four places are no more than 45
        degrees apart in the plane of R and phi and in the plane of Z and phi, each
        for itself, of shape ``(N, 1)``. The angle in a plane is the one between the
        two directions with their part across that plane left out. False where one of
        the directions is ``nan``.
    """
    in_planes = jnp.stack([directions[..., :2], directions[..., 1:]])
    lengths = jnp.linalg.norm(in_planes, axis=-1)
    products = jnp.einsum("pinc,pjnc->pijn", in_planes, in_planes)
    is_within = products >= _LARGEST_TURN_COSINE * lengths[:, :, None] * lengths[:, None]
    return jnp.all(is_within, axis=(0, 1, 2))[:, None]


def _advance_lines(
    slope: Callable[[Array, Array], tuple[Array, Array]],
    goes_on: Callable[[Array], Array],
    parameter: Array,
    lines: tuple[Array, Array],
    step: Array,
) -> tuple[Array, Array]:
    """Advance every line that has not ended by one step, and hold the others.

    Parameters
    ----------
    slope : Callable[[Array, Array], tuple[Array, Array]]
        The derivative of the state of each line with respect to the independent
        parameter, and what `goes_on` judges the place by, as `_runge_kutta_step`
        takes it.
    goes_on : Callable[[Array], Array]
        Whether each line goes on beyond a step, of shape ``(N, 1)``, as a function of
        what ``slope`` gave beside the slope at the four places of the step, stacked
        along a first axis of length 4.
    parameter : Array
        The independent parameter at the start of the step, a scalar in its own
        units.
    lines : tuple[Array, Array]
        The state of each line at the start of the step, in its own units and of shape
        ``(N, K)``, and whether the line has not ended, of shape ``(N, 1)``.
    step : Array
        The step in the independent parameter, a scalar in the parameter's units.

    Returns
    -------
    tuple[Array, Array]
        The state of each line after the step and whether the line has not ended. A
        line ends in the first step beyond which it does not go on. From then on its
        state is the last one before that step, which stands in for it and is finite.
    """
    state, is_traced = lines
    next_state, places = _runge_kutta_step(slope, parameter, state, step)
    is_traced = is_traced & goes_on(places)
    return jnp.where(is_traced, next_state, state), is_traced


def _runge_kutta_step(
    slope: Callable[[Array, Array], tuple[Array, Array]],
    parameter: Array,
    state: Array,
    step: Array,
) -> tuple[Array, Array]:
    """Advance an ordinary differential equation by one classical Runge-Kutta step.

    Parameters
    ----------
    slope : Callable[[Array, Array], tuple[Array, Array]]
        The derivative of the state with respect to the independent parameter, which
        must be finite, and an array of ``N`` rows that says of each line what its
        caller wants to know of the place, as a function of the parameter and the
        state.
    parameter : Array
        The independent parameter at the start of the step, a scalar in its own
        units.
    state : Array
        The state at the start of the step, in its own units, of shape ``(N, K)``.
    step : Array
        The step in the independent parameter, a scalar in the parameter's units.

    Returns
    -------
    tuple[Array, Array]
        The state after the step, in the units and shape of ``state``, and what
        ``slope`` gave beside the slope at each of the four places at which the step
        takes it, stacked along a first axis of length 4.
    """
    first, first_place = slope(parameter, state)
    second, second_place = slope(parameter + 0.5 * step, state + 0.5 * step * first)
    third, third_place = slope(parameter + 0.5 * step, state + 0.5 * step * second)
    fourth, fourth_place = slope(parameter + step, state + step * third)
    next_state = state + step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth)
    return next_state, jnp.stack([first_place, second_place, third_place, fourth_place])
