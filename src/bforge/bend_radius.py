"""The smallest bend radius of a coil and of the turns of its winding pack."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.lax import stop_gradient
from numpy.typing import ArrayLike

from bforge._guard import guarded
from bforge._smooth import smooth_minimum
from bforge._validation import as_vectors
from bforge.curve import _curve_derivative
from bforge.tape import _periodic_derivative, _rotation_and_rate
from bforge.winding_pack import (
    _across_rounding,
    _frame_at_points,
    _from_centroid,
    _is_finite_vector,
)

# The four corners of a cross-section, as the signs of their offsets along the normal
# and the binormal of the winding pack. The axes are the corner, the point and the
# Cartesian component.
_CORNER_NORMAL_SIGN = np.array([-1.0, -1.0, 1.0, 1.0])[:, None, None]
_CORNER_BINORMAL_SIGN = np.array([-1.0, 1.0, -1.0, 1.0])[:, None, None]


def curve_bend_radius(
    curve_coefficients: ArrayLike, point_count: int, smoothing_length: ArrayLike
) -> Array:
    r"""Smallest radius of curvature of a closed curve, smoothed.

    The result is the ``bend_radius`` of a coil whose centre line is the curve: a
    smooth minimum, which an optimizer can differentiate, of the radius of curvature
    at the points of the curve.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``, in the row
        order of `curve_position`.
    point_count : int
        Number ``N`` of points of `curve_position` at which the radius of curvature is
        taken. A value below 1 gives ``inf``. It must be a Python integer and not a
        traced value when the function is compiled.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar: the radii that are
        within a few :math:`\ell` of the smallest share its weight. Zero gives ``nan``,
        and a negative value has no meaning.

    Returns
    -------
    Array
        The smooth minimum of the radii of curvature at the points, in m, a scalar. It
        is at most the smallest of them and below it by at most :math:`\ell \ln N`. A
        point at which the curve is straight has an infinite radius and no weight. A
        point at which the derivative of the position is zero gives ``nan``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    The radius of curvature is the inverse of the curvature of `curve_curvature`,
    Eq. (3a) of [1]_, with primes for derivatives with respect to the curve parameter:

    .. math::

        r = \frac{1}{\kappa} = \frac{|\mathbf{r}'|^3}{|\mathbf{r}' \times \mathbf{r}''|}.

    The radii :math:`r_k` at the ``N`` points enter the smooth minimum of Eq. (3) of
    [2]_, which Eq. (6) of [2]_ bounds:

    .. math::

        r_\mathrm{bend} = r_\mathrm{min} - \ell \ln \sum_{k=1}^{N}
            e^{-(r_k - r_\mathrm{min}) / \ell}, \qquad
        r_\mathrm{min} - \ell \ln N \le r_\mathrm{bend} \le r_\mathrm{min}.

    The offset :math:`\ell \ln N` grows with the number of points, and is reached on a
    circle, where every radius is the same. The result is a lower bound of the
    smallest radius at the points, and not of the smallest radius of the curve, which
    can lie between two points: a larger ``point_count`` brings the two together. The
    largest curvature of the coils of a set is the :math:`\kappa_\mathrm{max}` of
    Eq. (47) of [3]_, and the smallest radius of curvature its inverse.

    A conductor that bends alike in every direction, as a cable does, has a smallest
    radius to which it may be bent, and a design asks for at least that. A tape wound
    flat on the winding pack is strained by bending in its own plane alone, by
    `tape_bending_strain`: half its width times the part of the curvature along the
    binormal of the winding pack, Eq. (1) of [4]_, which is at most the curvature. So
    where the result is at least ``tape_width`` over twice a strain, that strain is not
    exceeded at any point, whatever the rotation of the winding pack: 0.5 m for a tape
    of 4 mm and a strain of 0.4%. The condition is sufficient and not necessary, and
    it says nothing of `tape_torsional_strain`.

    Section 12 of ``docs/validation.md`` compares the result with closed forms and with
    the exact minimum on the same samples.

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eq. (3a).
    .. [2] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3) and (6), https://ntrs.nasa.gov/citations/19890007408.
    .. [3] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (47).
    .. [4] C. Paz-Soldan, "Non-planar coil winding angle optimization for
       compatibility with non-insulated high-temperature superconducting magnets",
       J. Plasma Phys. 86, 815860501 (2020), DOI 10.1017/S0022377820001208,
       arXiv:2003.02154, Eq. (1).

    Examples
    --------
    A circle of radius 2 m:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> print(f"{float(bforge.curve_bend_radius(circle, 64, 1.0e-6)):.4f}")
    2.0000
    """
    coefficients = as_vectors(curve_coefficients, "curve_coefficients")
    radius = _radius_of_curvature(
        _curve_derivative(coefficients, point_count, 1),
        _curve_derivative(coefficients, point_count, 2),
    )
    return smooth_minimum(radius, smoothing_length)


def winding_pack_bend_radius(
    curve_coefficients: ArrayLike,
    point_count: int,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
    smoothing_length: ArrayLike,
) -> Array:
    r"""Smallest radius of curvature of the turns at the corners of a winding pack, smoothed.

    The coil has a rectangular winding pack in the frame of `winding_pack_normal` and
    `winding_pack_binormal`, in which every turn keeps its place. A turn on the inside
    of a bend is bent more sharply than the centre line. The result is the
    ``bend_radius`` of the four turns at the corners of the winding pack: a smooth
    minimum, which an optimizer can differentiate, of their radii of curvature at the
    cross-sections of the coil.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points of `curve_position`, each the centre of one
        cross-section, at which the radii of curvature are taken. A value below 1
        gives ``inf``. It must be a Python integer and not a traced value when the
        function is compiled.
    winding_pack_width : ArrayLike
        Length of the side of the cross-section along `winding_pack_normal`, in m, a
        scalar. Zero gives `curve_bend_radius` less :math:`\ell \ln 4`. A side that
        reaches the centre of curvature of the centre line gives ``nan`` or, by
        rounding, the smooth minimum of radii of about zero. One that reaches past it,
        or a negative value, has no meaning.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the side along
        `winding_pack_binormal`, dimensionless, a scalar. Zero, for which that side
        has no end, and a negative value have no meaning. At zero the derivatives of
        the result are returned as zero.
    winding_pack_rotation : ArrayLike
        Angle by which the winding pack is turned about the tangent from the
        centroid frame, in rad, a scalar or one value for each point, of shape
        ``(N,)``. Values for each point are the samples of a smooth periodic function,
        which ``N`` points must resolve.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar: the radii that are
        within a few :math:`\ell` of the smallest share its weight. Zero gives ``nan``,
        and a negative value has no meaning.

    Returns
    -------
    Array
        The smooth minimum of the radii of curvature of the four corner turns at the
        cross-sections, in m, a scalar. It is at most the smallest of them and below it
        by at most :math:`\ell \ln(4 N)`. A cross-section at which a corner turn is
        straight has no weight for that turn. A cross-section at which
        `winding_pack_normal` is ``nan`` gives ``nan``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if
        ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``.

    Notes
    -----
    The turn at a corner of the winding pack follows the curve, Eq. (6) of [1]_,

    .. math::

        \mathbf{R} = \mathbf{r}_c \pm \frac{a}{2} \, \mathbf{p}
            \pm \frac{b}{2} \, \mathbf{q},

    with :math:`\mathbf{r}_c` the centre line, :math:`\mathbf{p}` and
    :math:`\mathbf{q}` the normal and the binormal of the winding pack and :math:`a`
    and :math:`b` its sides. Its radius of curvature is the inverse of the curvature
    of that curve, Eq. (3a) of [2]_, with primes for derivatives with respect to the
    curve parameter:

    .. math::

        r = \frac{|\mathbf{R}'|^3}{|\mathbf{R}' \times \mathbf{R}''|}.

    The frame is differentiated twice along the coil by JAX, and a rotation given at
    each point as the trigonometric polynomial through its samples, as
    `tape_torsional_strain` does. The radii :math:`r_k` of the four turns at the ``N``
    cross-sections enter the smooth minimum of Eq. (3) of [3]_, which Eq. (6) of [3]_
    bounds:

    .. math::

        r_\mathrm{bend} = r_\mathrm{min} - \ell \ln \sum_{k=1}^{4 N}
            e^{-(r_k - r_\mathrm{min}) / \ell}, \qquad
        r_\mathrm{min} - \ell \ln(4 N) \le r_\mathrm{bend} \le r_\mathrm{min}.

    The offset :math:`\ell \ln(4 N)` grows with the number of points. The result is a
    lower bound of the smallest radius at the cross-sections, and not of the smallest
    radius of the turns, which can lie between two cross-sections: a larger
    ``point_count`` brings the two together.

    A turn at the place :math:`(u, v)` of a cross-section, in units of half its sides,
    is longer than the centre line by the factor
    :math:`1 - \kappa_1 a u / 2 - \kappa_2 b v / 2` of Eq. (9) of [1]_, with
    :math:`\kappa_1` and :math:`\kappa_2` the parts of the curvature along
    :math:`\mathbf{p}` and :math:`\mathbf{q}`. Where the frame does not turn about the
    tangent and the curvature is uniform, as on a circle, its radius of curvature is
    that of the centre line times that factor, which is smallest at a corner. The four
    corners therefore bound the turns between them to first order in the sides over the
    radius of curvature. Eq. (46) of [4]_ estimates the same effect for a winding pack
    as one factor for a whole coil.

    What `curve_bend_radius` says of a cable and of the strain of a tape holds here,
    for a tape on the centre line.

    Section 12 of ``docs/validation.md`` compares the result with closed forms, with
    differences of the positions of the corners and with the exact minimum on the same
    samples.

    References
    ----------
    .. [1] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (6) and
       (9).
    .. [2] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eq. (3a).
    .. [3] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3) and (6), https://ntrs.nasa.gov/citations/19890007408.
    .. [4] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (46).

    Examples
    --------
    A circular coil of radius 2 m with a winding pack of 0.1 m along the normal, which
    points away from the axis, by 0.2 m. Its innermost turns have a radius of 1.95 m:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> radius = bforge.winding_pack_bend_radius(circle, 64, 0.1, 0.5, 0.0, 1.0e-6)
    >>> print(f"{float(radius):.4f}")
    1.9500
    """
    coefficients = as_vectors(curve_coefficients, "curve_coefficients")
    rotation, rotation_rate = _rotation_and_rate(winding_pack_rotation, point_count)
    width = jnp.asarray(winding_pack_width, dtype=jnp.float64)
    ratio = jnp.asarray(winding_pack_ratio, dtype=jnp.float64)
    # A ratio of zero gives a side that is not finite. The radius is then given as it
    # comes out, and passes no derivative on.
    return guarded(
        partial(_smallest_turn_radius, point_count=point_count),
        jnp.isfinite(stop_gradient(width) / stop_gradient(ratio)),
        coefficients,
        width,
        ratio,
        rotation,
        rotation_rate,
        smoothing_length,
        hold=True,
    )


def _smallest_turn_radius(
    coefficients: Array,
    winding_pack_width: Array,
    winding_pack_ratio: Array,
    rotation: Array,
    rotation_rate: Array,
    smoothing_length: Array,
    point_count: int,
) -> Array:
    """Evaluate `winding_pack_bend_radius` for sides that are finite.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    winding_pack_width : Array
        Width of the winding pack, in m, a scalar.
    winding_pack_ratio : Array
        The width over the other side, dimensionless, a scalar.
    rotation : Array
        Rotation of the winding pack at each point, in rad, of shape ``(N,)``.
    rotation_rate : Array
        Its derivative with respect to the curve parameter, in rad per rad, of shape
        ``(N,)``.
    smoothing_length : Array
        Length of the smooth minimum, in m, a scalar.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.

    Returns
    -------
    Array
        The smooth minimum of the radii of curvature of the corner turn, in m, a
        scalar.
    """
    velocity = _curve_derivative(coefficients, point_count, 1)
    acceleration = _curve_derivative(coefficients, point_count, 2)
    # The frame at a point is a function of the vector from the centroid, of the
    # velocity and of the rotation there, and its rate along the curve a function of
    # these and of their rates. Differentiating that function along the curve once
    # more gives the second rate of the frame.
    from_centroid = _from_centroid(coefficients, point_count)
    across_rounding = _across_rounding(coefficients, point_count)
    (_, normal_rate, binormal_rate), (_, normal_second_rate, binormal_second_rate) = jax.jvp(
        _frame_rate,
        (
            from_centroid,
            velocity,
            acceleration,
            rotation,
            rotation_rate,
            across_rounding,
        ),
        (
            velocity,
            acceleration,
            _curve_derivative(coefficients, point_count, 3),
            rotation_rate,
            _periodic_derivative(rotation_rate),
            jnp.zeros_like(across_rounding),
        ),
    )
    half_width = 0.5 * winding_pack_width
    half_height = half_width / winding_pack_ratio
    radius = _radius_of_curvature(
        velocity
        + half_width * _CORNER_NORMAL_SIGN * normal_rate
        + half_height * _CORNER_BINORMAL_SIGN * binormal_rate,
        acceleration
        + half_width * _CORNER_NORMAL_SIGN * normal_second_rate
        + half_height * _CORNER_BINORMAL_SIGN * binormal_second_rate,
    )
    # The rates of a frame that is nan are zero, because a point without a frame passes
    # no derivative on: the cross-section is given its nan here.
    _, normal, _ = _frame_at_points(from_centroid, velocity, rotation, across_rounding)
    radius = jnp.where(_is_finite_vector(normal)[:, 0], radius, jnp.nan)
    return smooth_minimum(radius, smoothing_length)


def _frame_rate(
    from_centroid: Array,
    velocity: Array,
    acceleration: Array,
    rotation: Array,
    rotation_rate: Array,
    across_rounding: Array,
) -> tuple[Array, Array, Array]:
    """Differentiate the frame of a winding pack with respect to the curve parameter.

    Parameters
    ----------
    from_centroid : Array
        Vector from the centroid of the curve to each point, in m, of shape ``(N, 3)``.
    velocity : Array
        Derivative of the position with respect to the curve parameter, which is also
        the rate of ``from_centroid``, in m, of shape ``(N, 3)``.
    acceleration : Array
        Second derivative of the position, the rate of ``velocity``, in m, of shape
        ``(N, 3)``.
    rotation : Array
        Angle of the winding pack from the centroid frame, in rad, of shape ``(N,)``.
    rotation_rate : Array
        Derivative of the rotation with respect to the curve parameter, in rad per
        rad, of shape ``(N,)``.
    across_rounding : Array
        Bound of the rounding error of the part of ``from_centroid`` across the
        tangent, in m, of shape ``(N, 1)``, as `_across_rounding` gives it. It is
        taken as constant along the curve.

    Returns
    -------
    tuple[Array, Array, Array]
        The derivatives of the tangent, of the normal and of the binormal, each per
        rad of the curve parameter and of shape ``(N, 3)``.
    """
    rate: tuple[Array, Array, Array] = jax.jvp(
        _frame_at_points,
        (from_centroid, velocity, rotation, across_rounding),
        (velocity, acceleration, rotation_rate, jnp.zeros_like(across_rounding)),
    )[1]
    return rate


def _radius_of_curvature(velocity: Array, acceleration: Array) -> Array:
    """Radius of curvature of a curve from its first two derivatives.

    Parameters
    ----------
    velocity : Array
        Derivative of the position with respect to the curve parameter, in m, of shape
        ``(..., 3)``.
    acceleration : Array
        Second derivative of the position, in m, of shape ``(..., 3)``.

    Returns
    -------
    Array
        The radius of curvature at each point, in m, of shape ``(...)``. A point at
        which the curve is straight gets ``inf``, with a derivative of zero, and a
        point at which the velocity is zero gets ``nan``.
    """
    turning = jnp.cross(velocity, acceleration)
    squared_turning = jnp.sum(turning**2, axis=-1)
    squared_speed = jnp.sum(velocity**2, axis=-1)
    is_bent = squared_turning > 0.0
    is_straight = (squared_turning == 0.0) & (squared_speed > 0.0)
    radius = squared_speed**1.5 / jnp.sqrt(jnp.where(is_bent, squared_turning, 1.0))
    return jnp.where(is_bent, radius, jnp.where(is_straight, jnp.inf, jnp.nan))
