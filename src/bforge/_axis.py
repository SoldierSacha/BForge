"""The magnetic axis of the coils of a stellarator: the closed line of their field."""

import jax
import jax.numpy as jnp
from jax import Array

from bforge.coil_set import curve_set_magnetic_field

# Highest order of the two Fourier series of the axis, in the toroidal angle times the
# number of field periods. The series fall the faster the more field periods there are and
# the wider the coils are for their major radius, and the terms left out depend on the shape
# of the coils too. For the coils of the tests, with two field periods, they are below 1e-11
# of the major radius. With one field period they have been found as large as 1e-2 of it.
_AXIS_ORDER = 24
# Newton steps that bring the line to rounding, from a centre line some hundredths of the
# radius away. Five do, as a test checks.
_NEWTON_STEPS = 6
# Further steps, which the derivatives are taken through: one gives the first derivatives
# of the closed line, and two its second derivatives.
_DIFFERENTIATED_STEPS = 2
# Damping of a Newton step over the size of its matrix. It leaves a line where it is along
# a direction in which every line closes, and slows no other.
_DAMPING = 1.0e-7
_VERTICAL = jnp.asarray([0.0, 0.0, 1.0])


def magnetic_axis(
    coil_set_coefficients: Array,
    point_count: int,
    coil_currents: Array,
    field_period_count: int,
    centre_line: Array,
) -> tuple[Array, Array]:
    r"""Find points of the magnetic axis of a set of coils, and its derivative there.

    Parameters
    ----------
    coil_set_coefficients : Array
        Fourier coefficients of the centre lines of every coil of the torus, in m, of
        shape ``(C, M, 3)``. The coils have the symmetry of a stellarator, as those of
        `symmetric_coil_set` do.
    point_count : int
        Number of points on each coil, over which its field is summed.
    coil_currents : Array
        Current in each of those coils, in A, of shape ``(C,)``.
    field_period_count : int
        Number :math:`N_p` of field periods.
    centre_line : Array
        A closed line near the axis, in m, of shape ``(2 N + 1, 2)``: the terms of the
        poloidal order 0 of ``plasma_surface_coefficients``, of which row ``n + N`` has
        the cosine coefficient of the distance from the ``z`` axis and the sine
        coefficient of the height for the toroidal order ``n``.

    Returns
    -------
    tuple[Array, Array]
        The position at evenly spaced toroidal angles of one field period, from zero on,
        in m, and its derivative with respect to the toroidal angle, in m, both of shape
        ``(K, 3)``. They are not finite where the coils have no toroidal field on the
        way to the axis.

    Notes
    -----
    A field line obeys, in cylindrical coordinates, Eq. (13) of [1]_,

    .. math::

        \frac{dR}{d\varphi} = \frac{R B_R}{B_\varphi}, \qquad
        \frac{dZ}{d\varphi} = \frac{R B_Z}{B_\varphi},

    and the magnetic axis is the closed one that the magnetic surfaces are nested about
    (Sec. 6.3 of [2]_). The field of a stellarator takes a line :math:`(R(\varphi),
    Z(\varphi))` to another of its lines, :math:`(R(-\varphi), -Z(-\varphi))` (Sec. 3.1
    of [3]_), so the axis is its own image:

    .. math::

        R = \sum_{n=0}^{24} R_n \cos(n N_p \varphi), \qquad
        Z = \sum_{n=1}^{24} Z_n \sin(n N_p \varphi).

    The two equations are set at 49 even angles of a field period and projected on the
    sines and the cosines, and the coefficients are found by Newton's method from the
    line given. Where the field has no rotational transform every line near the axis
    closes. The damping of a step then keeps the line nearest to the one given, and
    the derivatives are those of the axis held in that direction.

    The derivatives of the result are taken through the last two steps alone. A Newton
    step from a root has the first derivatives of the root, and a second step its second
    derivatives.

    References
    ----------
    .. [1] H. Frerichs, "FLARE: field line analysis and reconstruction for 3D plasma
       boundary modeling", Nucl. Fusion 64, 106034 (2024), arXiv:2402.05225, Eq. (13).
    .. [2] L.-M. Imbert-Gérard, E. J. Paul and A. M. Wright, "An introduction to
       stellarators: from magnetic fields to symmetries and optimization",
       arXiv:1908.05360 (2020), Sec. 6.3.
    .. [3] S. R. Hudson, thesis, Australian National University (1997), Sec. 3.1.
    """
    order = jnp.arange(_AXIS_ORDER + 1, dtype=jnp.float64)
    angle_count = 2 * _AXIS_ORDER + 1
    period_angle = 2.0 * jnp.pi * jnp.arange(angle_count) / angle_count
    cosine = jnp.cos(period_angle[:, None] * order)
    sine = jnp.sin(period_angle[:, None] * order[1:])
    rate = jnp.asarray(field_period_count, dtype=jnp.float64) * order
    toroidal_angle = period_angle / field_period_count
    zero = jnp.zeros_like(toroidal_angle)
    radial = jnp.stack([jnp.cos(toroidal_angle), jnp.sin(toroidal_angle), zero], axis=1)
    toroidal = jnp.stack([-radial[:, 1], radial[:, 0], zero], axis=1)
    # The derivatives of the two series are matrices too, and so are the projections.
    cosine_rate = -jnp.pad(sine, ((0, 0), (1, 0))) * rate
    sine_rate = cosine[:, 1:] * rate[1:]

    def line_slope(place: Array, radial_direction: Array, toroidal_direction: Array) -> Array:
        """Compute the rates of the distance and the height of a field line with the angle.

        Parameters
        ----------
        place : Array
            Distance from the ``z`` axis and height, in m, of shape ``(2,)``.
        radial_direction : Array
            Unit vector away from the ``z`` axis at the place, of shape ``(3,)``.
        toroidal_direction : Array
            Unit vector around the ``z`` axis at the place, of shape ``(3,)``.

        Returns
        -------
        Array
            The two derivatives with respect to the toroidal angle, in m, of shape
            ``(2,)``.
        """
        position = place[0] * radial_direction + place[1] * _VERTICAL
        field = curve_set_magnetic_field(
            coil_set_coefficients, point_count, coil_currents, position[None, :]
        )[0]
        across = jnp.stack([field @ radial_direction, field[2]])
        return place[0] * across / (field @ toroidal_direction)

    def newton_step(_: int, series: Array) -> Array:
        """Improve the coefficients of the line by one damped Newton step.

        Parameters
        ----------
        _ : int
            The number of the step, which does not matter.
        series : Array
            The cosine coefficients of the distance and then the sine coefficients of the
            height, in m, of shape ``(K,)``.

        Returns
        -------
        Array
            The coefficients after the step.
        """
        distance_series, height_series = series[: _AXIS_ORDER + 1], series[_AXIS_ORDER + 1 :]
        place = jnp.stack([cosine @ distance_series, sine @ height_series], axis=1)
        slope = jax.vmap(line_slope)(place, radial, toroidal)
        change = jax.vmap(jax.jacfwd(line_slope))(place, radial, toroidal)
        distance_miss = cosine_rate @ distance_series - slope[:, 0]
        height_miss = sine_rate @ height_series - slope[:, 1]
        # The rate of the distance is odd in the angle and that of the height even.
        miss = jnp.concatenate([sine.T @ distance_miss, cosine.T @ height_miss])
        matrix = jnp.block(
            [
                [
                    sine.T @ (cosine_rate - change[:, 0, 0, None] * cosine),
                    sine.T @ (-change[:, 0, 1, None] * sine),
                ],
                [
                    cosine.T @ (-change[:, 1, 0, None] * cosine),
                    cosine.T @ (sine_rate - change[:, 1, 1, None] * sine),
                ],
            ]
        )
        damping = _DAMPING**2 * jnp.sum(matrix**2) * jnp.eye(series.size)
        step: Array = jnp.linalg.solve(matrix.T @ matrix + damping, matrix.T @ miss)
        return series - step

    series = jax.lax.stop_gradient(
        jax.lax.fori_loop(0, _NEWTON_STEPS, newton_step, _axis_series(centre_line))
    )
    for step in range(_DIFFERENTIATED_STEPS):
        series = newton_step(step, series)

    distance_series, height_series = series[: _AXIS_ORDER + 1], series[_AXIS_ORDER + 1 :]
    distance = (cosine @ distance_series)[:, None]
    position = distance * radial + (sine @ height_series)[:, None] * _VERTICAL
    tangent = (
        (cosine_rate @ distance_series)[:, None] * radial
        + distance * toroidal
        + (sine_rate @ height_series)[:, None] * _VERTICAL
    )
    return position, tangent


def _axis_series(centre_line: Array) -> Array:
    """Write the centre line of a boundary as the two series of the axis.

    Parameters
    ----------
    centre_line : Array
        The terms of the poloidal order 0 of ``plasma_surface_coefficients``, in m, of
        shape ``(2 N + 1, 2)``.

    Returns
    -------
    Array
        The cosine coefficients of the distance for the orders from 0 on and then the sine
        coefficients of the height for the orders from 1 on, in m, of shape ``(K,)``.
        Orders that the axis does not have are left out.
    """
    terms = jnp.asarray(centre_line, dtype=jnp.float64)
    highest = terms.shape[0] // 2
    # The height of the order n is a sine of minus n times the angle: an order and its
    # negative have the same cosine and opposite sines.
    after, before = terms[highest + 1 :], terms[:highest][::-1]
    distance = jnp.concatenate([terms[highest, :1], after[:, 0] + before[:, 0]])
    height = before[:, 1] - after[:, 1]
    return jnp.concatenate([_resized(distance, _AXIS_ORDER + 1), _resized(height, _AXIS_ORDER)])


def _resized(series: Array, count: int) -> Array:
    """Cut a series to a number of terms, or add terms of zero to it.

    Parameters
    ----------
    series : Array
        The coefficients, in any units, of shape ``(M,)``.
    count : int
        The number of coefficients to return.

    Returns
    -------
    Array
        The first coefficients, with zeros after them, of shape ``(count,)``.
    """
    return jnp.pad(series[:count], (0, max(count - series.shape[0], 0)))
