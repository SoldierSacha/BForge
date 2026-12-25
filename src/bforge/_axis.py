"""The closed field line of the coils of a stellarator, and whether it is a magnetic axis."""

import math
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from bforge._guard import guarded
from bforge.coil_set import curve_set_magnetic_field

# Points of a line along half a turn about the z axis, which its field periods share, and
# the fewest in half a field period.
_HALF_TURN_POINTS = 192
_LEAST_POINTS = 48
# Passes within which a line has to settle. Four are usual.
_SEARCH_PASSES = 40
# Further passes, which the derivatives are taken through: two give the line its first and
# its second derivatives, and the third takes the map of the lines beside it along that line.
_DIFFERENTIATED_PASSES = 3
# Points whose slopes are taken at once, which limits the memory of second derivatives.
_POINT_BATCH = 8
# Farthest that a pass may move a point of the line, over the minor radius of the plasma.
_LARGEST_MOVE = 0.5
# A line closes where a pass moves no point of it, and leaves the height at its end, by no
# more than this part of its distance from the z axis.
_SETTLED_MOVE = 1.0e-6
# Change of the height at the end with the distance at the start, dimensionless, below which
# every line closes as well as its neighbour, and the start stays where it is.
_LEVEL_HEIGHT = 1.0e-9
# Least residue of a magnetic axis: a margin of 1e-6 on the trace of the map of a field period.
_RESIDUE_MARGIN = 2.5e-7
# Largest part that the last quarter of a Legendre series may have for the points to resolve
# the field along the line.
_LARGEST_TAIL = 1.0e-3
_VERTICAL = jnp.asarray([0.0, 0.0, 1.0])


class _HalfPeriod(NamedTuple):
    """The points of half a field period at which a line is held, and the sums over them."""

    fraction: Array
    """How far along the half period each point is, from 0 to 1, of shape ``(K,)``."""
    radial: Array
    """Unit vector away from the ``z`` axis at each point, of shape ``(K, 3)``."""
    toroidal: Array
    """Unit vector around the ``z`` axis at each point, of shape ``(K, 3)``."""
    weight: Array
    """Weights of an integral over the half period, in rad, of shape ``(K,)``."""
    integral: Array
    """Weights of the integrals from its start to each point, in rad, of shape ``(K, K)``."""
    legendre: Array
    """Weights of the coefficients of a Legendre series over it, of shape ``(K, K)``."""


class _Pass(NamedTuple):
    """A line after one pass of Newton's method, and what the pass found about it."""

    line: Array
    """Distance from the ``z`` axis and height, in m, of shape ``(K + 1, 2)``: at the start
    of the half period and at each of its points."""
    move: Array
    """How far a whole step moves a point of the line at the most, or how far from the height
    zero it leaves the end of the line if that is more, in m, a scalar."""
    residue: Array
    """Residue of the line before the pass, dimensionless, a scalar."""
    slope: Array
    """Derivatives of the distance and the height of the field lines with respect to the
    toroidal angle, along the line before the pass, in m, of shape ``(K, 2)``."""
    slope_change: Array
    """Derivatives of these with respect to the distance and the height, of shape
    ``(K, 2, 2)``."""


def magnetic_axis(
    coil_set_coefficients: Array,
    point_count: int,
    coil_currents: Array,
    field_period_count: int,
    centre_line: Array,
    minor_radius: Array,
) -> tuple[Array, Array, Array]:
    r"""Find the magnetic axis of a set of coils, and the residue of the closed line there.

    Newton's method goes from the line given to a closed field line near it. That line is
    the magnetic axis if the lines beside it turn about it. It is none if they run away
    from it. A residue of zero does not tell, and no axis is given then.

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
        The line that the search starts from, in m, of shape ``(2 N + 1, 2)``: the terms of
        the poloidal order 0 of ``plasma_surface_coefficients``, of which row ``n + N`` has
        the cosine coefficient of the distance from the ``z`` axis and the sine coefficient
        of the height for the toroidal order ``n``.
    minor_radius : Array
        Average minor radius of the plasma, in m, a scalar. A closed line that is further
        than this from the centre line anywhere, at the same toroidal angle, is not taken.

    Returns
    -------
    tuple[Array, Array, Array]
        The position at points of half a field period, in m, and the piece of the axis that
        each of them stands for, a vector along it in m, both of shape ``(K, 3)`` and
        ``nan`` where the closed line is no axis. And the residue of the closed line,
        dimensionless, a scalar. It is ``nan`` where no closed line is found within the
        minor radius, or where the points do not resolve the field along it, as close to a
        coil. Where a result is ``nan``, its derivatives are zero.

    Notes
    -----
    A field line obeys, in cylindrical coordinates, Eq. (13) of [1]_,

    .. math::

        \frac{dR}{d\varphi} = \frac{R B_R}{B_\varphi}, \qquad
        \frac{dZ}{d\varphi} = \frac{R B_Z}{B_\varphi},

    and the magnetic axis is the closed one that the magnetic surfaces are nested about
    (Sec. 6.3 of [2]_). The field of a stellarator takes a line :math:`(R(\varphi),
    Z(\varphi))` to another of its lines, :math:`(R(-\varphi), -Z(-\varphi))` (Sec. 3.1
    of [3]_). A line at the height zero at :math:`\varphi = 0` is therefore its own image,
    and it closes after one field period if it is at the height zero at :math:`\varphi =
    \pi / N_p` too. Two closed lines that are the image of each other are not looked for.

    A pass linearizes the two equations about the last line and integrates them over the
    Gauss-Legendre points of half a field period, for the line at the height zero at both
    ends and for the map

    .. math::

        H = \begin{pmatrix} p & q \\ r & s \end{pmatrix}

    that takes the distance and the height of a line beside it, less its own, from
    :math:`\varphi = 0` to :math:`\varphi = \pi / N_p`. By the symmetry the map of a whole
    field period is :math:`M = S H^{-1} S H` with :math:`S = \mathrm{diag}(1, -1)`, and the
    residue, Eq. (1.29) of [3]_, is

    .. math::

        \frac{2 - \mathrm{Tr}\, M}{4} = -\frac{q r}{p s - q r}.

    The lines beside the closed line turn about it where the residue is between 0 and 1,
    by the angle :math:`2 \pi \iota / N_p` in a field period with the rotational transform
    :math:`\iota`, so that the residue is :math:`\sin^2(\pi \iota / N_p)`. They run away
    from it below 0 and above 1. Without rotational transform it is 0. An axis has a residue
    above 2.5e-7, which is a margin of 1e-6 on the trace. The residue is that of lines
    infinitely close to the closed line. Section 20.1 of ``docs/validation.md`` has the
    derivation and the misprint of [3]_ in the range of the unstable lines, and section 20.8
    what the search misses.

    The derivatives of the results are taken through the last three passes alone, from a
    line that closes. The centre line and the minor radius have no part in them: they say
    where a closed line is looked for, and not where it is.

    References
    ----------
    .. [1] H. Frerichs, "FLARE: field line analysis and reconstruction for 3D plasma
       boundary modeling", Nucl. Fusion 64, 106034 (2024), arXiv:2402.05225, Eq. (13).
    .. [2] L.-M. Imbert-Gérard, E. J. Paul and A. M. Wright, "An introduction to
       stellarators: from magnetic fields to symmetries and optimization",
       arXiv:1908.05360 (2020), Sec. 6.3.
    .. [3] S. R. Hudson, thesis, Australian National University (1997), Sec. 3.1 and
       Eqs. (1.28) and (1.29).
    """
    half_period = _half_period(field_period_count)
    fraction = jnp.concatenate([jnp.zeros(1), half_period.fraction])
    # Nothing that enters the search has derivatives. The passes after it carry them.
    centre = jax.lax.stop_gradient(_centre_line_places(centre_line, fraction))
    farthest = jax.lax.stop_gradient(minor_radius)
    held_coils = jax.lax.stop_gradient((coil_set_coefficients, coil_currents))
    settled_move = _SETTLED_MOVE * jnp.abs(centre[0, 0])

    def _improved(coefficients: Array, currents: Array, line: Array) -> _Pass:
        """Improve a line by one pass in the field of a set of coils."""
        slopes = partial(_line_slopes, coefficients, point_count, currents, half_period)
        return _newton_pass(slopes, half_period, _LARGEST_MOVE * farthest, line)

    def _is_moving(state: tuple[Array, Array, Array]) -> Array:
        """Tell whether the search has to go on, from its passes, its line and its last move."""
        pass_count, _, move = state
        return (pass_count < _SEARCH_PASSES) & (move > settled_move)

    def _search(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        """Make one pass of the search, and count it."""
        pass_count, line, _ = state
        improved = _improved(*held_coils, line)
        return pass_count + 1, improved.line, improved.move

    start = (jnp.asarray(0), centre, jnp.asarray(jnp.inf))
    _, line, _ = jax.lax.while_loop(_is_moving, _search, start)
    for _ in range(_DIFFERENTIATED_PASSES):
        last = _improved(coil_set_coefficients, coil_currents, line)
        line = last.line

    is_found = (
        (last.move <= settled_move)
        & (jnp.max(jnp.hypot(*(line - centre).T)) <= farthest)
        & (_tail(half_period.legendre, last.slope_change) <= _LARGEST_TAIL)
    )
    is_axis = is_found & (last.residue > _RESIDUE_MARGIN) & (last.residue < 1.0)
    position = line[1:, :1] * half_period.radial + line[1:, 1:] * _VERTICAL
    tangent = (
        last.slope[:, :1] * half_period.radial
        + line[1:, :1] * half_period.toroidal
        + last.slope[:, 1:] * _VERTICAL
    )
    # A choice between two values, and no product with nan: the derivatives of a result
    # that is nan are then zero, and it passes none to the results that are not.
    return (
        jnp.where(is_axis, position, jnp.nan),
        jnp.where(is_axis, tangent * half_period.weight[:, None], jnp.nan),
        jnp.where(is_found, last.residue, jnp.nan),
    )


def _half_period(field_period_count: int) -> _HalfPeriod:
    r"""Lay out the Gauss-Legendre points of half a field period.

    Parameters
    ----------
    field_period_count : int
        Number of field periods.

    Returns
    -------
    _HalfPeriod
        The points and the weights of the sums over them, from the toroidal angle zero on.
        Without a field period the angles are not finite.

    Notes
    -----
    A function of the angle is taken for its series of Legendre polynomials :math:`P_n` up
    to the order :math:`K - 1`, whose coefficients are sums over the :math:`K` points. The
    series is integrated term by term: with :math:`x` from -1 to 1 along the half period,

    .. math::

        \int_{-1}^{x} P_n(t) \, dt = \frac{P_{n + 1}(x) - P_{n - 1}(x)}{2 n + 1}

    for :math:`n \ge 1`, and :math:`x + 1` for :math:`n = 0`.
    """
    count = max(math.ceil(_HALF_TURN_POINTS / max(field_period_count, 1)), _LEAST_POINTS)
    place, weight = np.polynomial.legendre.leggauss(count)
    order = np.arange(count)
    polynomials = np.polynomial.legendre.legvander(place, count)
    legendre = (order + 0.5)[:, None] * polynomials[:, :count].T * weight
    term_integrals = np.column_stack(
        [place + 1.0, (polynomials[:, 2:] - polynomials[:, :-2]) / (2.0 * order[1:] + 1.0)]
    )
    half_span = 0.5 * jnp.pi / jnp.asarray(field_period_count, dtype=jnp.float64)
    fraction = jnp.asarray(0.5 * (place + 1.0))
    angle = 2.0 * half_span * fraction
    zero = jnp.zeros(count)
    radial = jnp.stack([jnp.cos(angle), jnp.sin(angle), zero], axis=1)
    return _HalfPeriod(
        fraction=fraction,
        radial=radial,
        toroidal=jnp.stack([-radial[:, 1], radial[:, 0], zero], axis=1),
        weight=half_span * weight,
        integral=half_span * (term_integrals @ legendre),
        legendre=jnp.asarray(legendre),
    )


def _centre_line_places(centre_line: Array, fraction: Array) -> Array:
    """Give the places of the centre line of a boundary along half a field period.

    Parameters
    ----------
    centre_line : Array
        The terms of the poloidal order 0 of ``plasma_surface_coefficients``, in m, of
        shape ``(2 N + 1, 2)``.
    fraction : Array
        How far along the half period each place is, from 0 to 1, of shape ``(K,)``.

    Returns
    -------
    Array
        The distance from the ``z`` axis and the height at each place, in m, of shape
        ``(K, 2)``: the series of `surface_position` with the poloidal order 0 alone.
    """
    order = jnp.arange(centre_line.shape[0]) - centre_line.shape[0] // 2
    phase = -jnp.pi * fraction[:, None] * order
    return jnp.stack(
        [jnp.cos(phase) @ centre_line[:, 0], jnp.sin(phase) @ centre_line[:, 1]], axis=1
    )


def _line_slopes(
    coil_set_coefficients: Array,
    point_count: int,
    coil_currents: Array,
    half_period: _HalfPeriod,
    place: Array,
) -> tuple[Array, Array]:
    """Slopes of the field lines through a place at each point of half a field period.

    Parameters
    ----------
    coil_set_coefficients : Array
        Fourier coefficients of every coil, in m, of shape ``(C, M, 3)``.
    point_count : int
        Number of points on each coil.
    coil_currents : Array
        Current in each coil, in A, of shape ``(C,)``.
    half_period : _HalfPeriod
        The points.
    place : Array
        Distance from the ``z`` axis and height at each point, in m, of shape ``(K, 2)``.

    Returns
    -------
    tuple[Array, Array]
        The derivatives of the distance and the height of the line through each place with
        respect to the toroidal angle, in m, of shape ``(K, 2)``, and the derivatives of
        these with respect to the distance and the height, of shape ``(K, 2, 2)``.
    """

    def _slope(one_place: Array, radial: Array, toroidal: Array) -> tuple[Array, Array]:
        """Give the slope at one place twice, as a function of the place and as it is."""
        position = one_place[0] * radial + one_place[1] * _VERTICAL
        field = curve_set_magnetic_field(
            coil_set_coefficients, point_count, coil_currents, position[None, :]
        )[0]
        toroidal_field = field @ toroidal
        # Where the field is not finite or has no toroidal part, the slope is not finite
        # and passes no derivative on.
        slope = guarded(
            lambda distance, across, along: distance * across / along,
            jnp.all(jnp.isfinite(field)) & (toroidal_field != 0.0),
            one_place[0],
            jnp.stack([field @ radial, field[2]]),
            toroidal_field,
        )
        return slope, slope

    slope_change, slope = jax.lax.map(
        lambda point: jax.jacfwd(_slope, has_aux=True)(*point),
        (place, half_period.radial, half_period.toroidal),
        batch_size=_POINT_BATCH,
    )
    return slope, slope_change


def _newton_pass(
    slopes: Callable[[Array], tuple[Array, Array]],
    half_period: _HalfPeriod,
    largest_move: Array,
    line: Array,
) -> _Pass:
    """Improve a line towards the closed field line by one pass of Newton's method.

    The field line equation, linearized about the line, is integrated over the points of
    half a field period, from the start of the line and from a unit of distance and of
    height beside it. The three solutions give the line whose height at the end is zero,
    and the map of the lines beside it.

    Parameters
    ----------
    slopes : Callable[[Array], tuple[Array, Array]]
        The slopes of the field lines at given places, and their derivatives, as
        `_line_slopes` gives them.
    half_period : _HalfPeriod
        The points.
    largest_move : Array
        Farthest that the pass may move a point of the line, in m, a scalar. A longer move
        is shortened, for every point in the same proportion.
    line : Array
        The line before the pass, in m, of shape ``(K + 1, 2)``: at the start of the half
        period, where its height is zero, and at each point.

    Returns
    -------
    _Pass
        The line after the pass.
    """
    count = line.shape[0] - 1
    slope, slope_change = slopes(line[1:])
    # A pass from a line, or with slopes, that are not finite gives nan. It is worked out
    # from zeros, so that a product with what is not finite passes no derivative on, and
    # the nan is put in at its end.
    is_defined = (
        jnp.all(jnp.isfinite(line))
        & jnp.all(jnp.isfinite(slope))
        & jnp.all(jnp.isfinite(slope_change))
    )
    line = jnp.where(is_defined, line, 0.0)
    place = line[1:]
    slope_or_nan, slope_change_or_nan = slope, slope_change
    slope = jnp.where(is_defined, slope, 0.0)
    slope_change = jnp.where(is_defined, slope_change, 0.0)
    # In turn: the line from the same start, and what a unit of distance and of height at the
    # start adds to it. Linearized, the slope at a place is `level + slope_change @ place`.
    level = slope - jnp.einsum("nij,nj->ni", slope_change, place)
    starts = jnp.concatenate([line[0][:, None], jnp.eye(2)], axis=1)
    levels = jnp.concatenate([level[:, :, None], jnp.zeros((count, 2, 2))], axis=2)
    known = starts + jnp.einsum("nm,mik->nik", half_period.integral, levels)
    coupling = jnp.einsum("nm,mij->nimj", half_period.integral, slope_change)
    solutions = jnp.linalg.solve(
        jnp.eye(2 * count) - coupling.reshape(2 * count, 2 * count), known.reshape(2 * count, 3)
    ).reshape(count, 2, 3)
    end = starts + jnp.einsum("n,nik->ik", half_period.weight, levels + slope_change @ solutions)
    distance_by_distance, distance_by_height = end[0, 1:]
    end_height, height_by_distance, height_by_height = end[1]

    # Where every start closes as well as the next, the start stays where it is.
    is_level = jnp.abs(height_by_distance) < _LEVEL_HEIGHT
    shift = jnp.where(is_level, 0.0, -end_height / jnp.where(is_level, 1.0, height_by_distance))
    step = jnp.concatenate(
        [
            jnp.stack([shift, 0.0])[None],
            solutions[:, :, 0] + shift * solutions[:, :, 1] - place,
        ]
    )
    # The length of a step has no part in the derivatives: that of zero has none.
    length = jax.lax.stop_gradient(jnp.max(jnp.hypot(*step.T)))
    share = jnp.minimum(1.0, largest_move / jnp.where(length > 0.0, length, 1.0))
    turning = distance_by_height * height_by_distance
    return _Pass(
        line=jnp.where(is_defined, line + share * step, jnp.nan),
        move=jnp.where(
            is_defined,
            jnp.maximum(length, jnp.abs(end_height + shift * height_by_distance)),
            jnp.nan,
        ),
        residue=jnp.where(
            is_defined, -turning / (distance_by_distance * height_by_height - turning), jnp.nan
        ),
        slope=slope_or_nan,
        slope_change=slope_change_or_nan,
    )


def _tail(legendre: Array, slope_change: Array) -> Array:
    """Measure how much of the field along a line its points do not resolve.

    Parameters
    ----------
    legendre : Array
        Weights of the coefficients of a Legendre series, of shape ``(K, K)``.
    slope_change : Array
        Derivatives of the slope of the field lines along the line, of shape ``(K, 2, 2)``.

    Returns
    -------
    Array
        The largest coefficient of their series in the last quarter of its orders over the
        largest of all, dimensionless, a scalar.
    """
    size = jnp.max(jnp.abs(jnp.einsum("kn,nij->kij", legendre, slope_change)), axis=(1, 2))
    return jnp.max(size[-(size.shape[0] // 4) :]) / jnp.max(size)
