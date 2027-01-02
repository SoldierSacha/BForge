"""Toroidal surfaces given by Fourier coefficients, such as the boundary of a plasma."""

import jax.numpy as jnp
from jax import Array
from jax.lax import stop_gradient
from numpy.typing import ArrayLike

from bforge._guard import guarded
from bforge._validation import as_surface_coefficients
from bforge.curve import _ROUNDING_UNIT, _cross_product_rounding, _norm, _unit_vectors


def surface_position(
    plasma_surface_coefficients: ArrayLike,
    field_period_count: int,
    poloidal_point_count: int,
    toroidal_point_count: int,
) -> Array:
    r"""Position on a toroidal surface given by Fourier coefficients, over half a field period.

    The surface has the symmetry of a stellarator, as the boundary of a plasma that a
    coil set is to produce. The result is the ``plasma_surface_position`` that
    `curve_set_plasma_distance` and `winding_pack_set_plasma_clearance` take.

    Parameters
    ----------
    plasma_surface_coefficients : ArrayLike
        Fourier coefficients of the surface, in m, of shape ``(M + 1, 2N + 1, 2)``. For
        the poloidal order ``m`` from 0 to ``M`` and the toroidal order ``n`` from
        ``-N`` to ``N``, entry ``[m, n + N, 0]`` is the coefficient :math:`R_{m,n}` of
        the distance from the ``z`` axis and entry ``[m, n + N, 1]`` the coefficient
        :math:`Z_{m,n}` of the height. For the poloidal order 0 the term of the toroidal
        order ``-n`` is the same function of the angles as that of the order ``n``, with
        the sign of the height reversed, and both are summed. No poloidal orders give
        the single point at the origin.
    field_period_count : int
        Number :math:`N_p` of field periods: the surface is the same after a turn of
        :math:`2 \pi / N_p` about the ``z`` axis. Zero leaves the toroidal angle of
        every point undefined and gives ``nan`` for its ``x`` and ``y``, and a negative
        value has no meaning.
    poloidal_point_count : int
        Number :math:`N_\theta` of poloidal angles, which go once around the surface
        the short way. A value below 1 gives no points. It sets the shape of the
        result, so it must be a Python integer and not a traced value when the function
        is compiled.
    toroidal_point_count : int
        Number :math:`N_\varphi` of toroidal angles, which cover half a field period. A
        value below 1 gives no points. It must be a Python integer and not a traced
        value when the function is compiled.

    Returns
    -------
    Array
        The points, in m, of shape ``(P, 3)`` with :math:`P = N_\theta N_\varphi`.
        Point :math:`j N_\varphi + k` is at the poloidal angle :math:`\theta_j` and the
        toroidal angle :math:`\varphi_k` of the Notes.

    Raises
    ------
    ValueError
        If ``plasma_surface_coefficients`` does not have shape ``(M + 1, 2N + 1, 2)``.
        Its second axis must have an odd length.

    Notes
    -----
    In cylindrical coordinates :math:`(R, \varphi, Z)` the surface is, Eqs. (1) and (2)
    of [1]_,

    .. math::

        R(\theta, \varphi) = \sum_{m=0}^{M} \sum_{n=-N}^{N}
            R_{m,n} \cos(m \theta - N_p n \varphi), \qquad
        Z(\theta, \varphi) = \sum_{m=0}^{M} \sum_{n=-N}^{N}
            Z_{m,n} \sin(m \theta - N_p n \varphi),

    with :math:`\theta` a poloidal angle and :math:`\varphi` the toroidal angle about
    the ``z`` axis, and the point is
    :math:`(R \cos\varphi, R \sin\varphi, Z)`. The series has the symmetry of a
    stellarator, :math:`R(-\theta, -\varphi) = R(\theta, \varphi)` and
    :math:`Z(-\theta, -\varphi) = -Z(\theta, \varphi)`: the half turn about the ``x``
    axis maps the surface on itself. A surface without that symmetry cannot be given.

    The points are at

    .. math::

        \theta_j = \frac{2 \pi j}{N_\theta}, \qquad
        \varphi_k = \frac{(k + 1/2) \, \pi}{N_p N_\varphi},

    for ``j`` from 0 to :math:`N_\theta - 1` and ``k`` from 0 to
    :math:`N_\varphi - 1`: every poloidal angle, and the middles of
    :math:`N_\varphi` equal parts of half a field period. The two symmetries of the
    surface give the rest of it. `surface_element_area` says what a sum over these
    points stands for.

    The coefficients are those of the arrays ``rc`` and ``zs`` of the
    ``SurfaceRZFourier`` of SIMSOPT [2]_, and :math:`R_{m,n}` and :math:`Z_{m,n}` are
    ``RBC(n, m)`` and ``ZBS(n, m)`` of an input file of VMEC, in which the toroidal
    order comes first. The points are those of SIMSOPT for its range ``"half period"``,
    which has the toroidal angle as the first axis of its grid.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (1) and (2).
    .. [2] M. Landreman et al., "SIMSOPT: A flexible framework for stellarator
       optimization", J. Open Source Softw. 6, 3525 (2021), DOI 10.21105/joss.03525,
       class ``SurfaceRZFourier`` in ``src/simsopt/geo/surfacerzfourier.py`` and, for
       the range ``"half period"``, ``src/simsopt/geo/surface.py``,
       https://github.com/hiddenSymmetries/simsopt.

    Examples
    --------
    A torus of major radius 3 m and minor radius 1 m, with two field periods, at two
    poloidal angles and one toroidal angle, which is an eighth of a turn:

    >>> import bforge
    >>> torus = [[[3, 0]], [[1, 1]]]
    >>> position = bforge.surface_position(torus, 2, 2, 1)
    >>> [round(float(coordinate), 4) for coordinate in position[0]]
    [2.8284, 2.8284, 0.0]
    """
    position, _, _, has_periods, _ = _surface_tangents(
        plasma_surface_coefficients, field_period_count, poloidal_point_count, toroidal_point_count
    )
    # Without field periods a point has a height and no toroidal angle.
    return jnp.where(has_periods | jnp.array([False, False, True]), position, jnp.nan)


def surface_normal(
    plasma_surface_coefficients: ArrayLike,
    field_period_count: int,
    poloidal_point_count: int,
    toroidal_point_count: int,
) -> Array:
    r"""Direction of the normal of a toroidal surface given by Fourier coefficients.

    The result is the ``plasma_surface_normal`` that `squared_flux` and
    `relative_squared_flux` take.

    Parameters
    ----------
    plasma_surface_coefficients : ArrayLike
        Fourier coefficients of the surface, in m, of shape ``(M + 1, 2N + 1, 2)``, as
        `surface_position` takes them.
    field_period_count : int
        Number :math:`N_p` of field periods. Zero gives ``nan``, and a negative value
        has no meaning.
    poloidal_point_count : int
        Number :math:`N_\theta` of poloidal angles. A value below 1 gives no points. It
        must be a Python integer and not a traced value when the function is compiled.
    toroidal_point_count : int
        Number :math:`N_\varphi` of toroidal angles in half a field period. A value
        below 1 gives no points. It must be a Python integer and not a traced value
        when the function is compiled.

    Returns
    -------
    Array
        The unit normal at each point of `surface_position`, dimensionless, of shape
        ``(P, 3)``. A point at which the two derivatives of the Notes are parallel, or
        one of them is zero, gets ``nan``. They count as parallel where their cross
        product is no longer than the rounding error of the terms it comes from, which
        the Notes bound.

    Raises
    ------
    ValueError
        If ``plasma_surface_coefficients`` does not have shape ``(M + 1, 2N + 1, 2)``.

    Notes
    -----
    With :math:`\mathbf{r}(\theta, \varphi)` the point of `surface_position`, the
    normal is along, Eq. (16) of [1]_,

    .. math::

        \mathbf{N} = \frac{\partial \mathbf{r}}{\partial \varphi}
            \times \frac{\partial \mathbf{r}}{\partial \theta},
        \qquad \mathbf{n} = \frac{\mathbf{N}}{|\mathbf{N}|},

    whose components along the unit vectors of the cylindrical coordinates are,
    Eq. (C1) of [1]_,

    .. math::

        \mathbf{N} = R \frac{\partial Z}{\partial \theta} \, \mathbf{e}_R
        + \left( \frac{\partial R}{\partial \theta} \frac{\partial Z}{\partial \varphi}
        - \frac{\partial R}{\partial \varphi} \frac{\partial Z}{\partial \theta} \right)
        \mathbf{e}_\varphi
        - R \frac{\partial R}{\partial \theta} \, \mathbf{e}_Z.

    The derivatives are those of the series, term by term. The normal points out of
    the surface where the poloidal angle turns counter-clockwise in the plane of
    :math:`R` and :math:`Z`, with :math:`R` to the right and :math:`Z` upward, as on a
    torus whose :math:`R_{1,0}` and :math:`Z_{1,0}` are both positive. Where the angle
    turns clockwise the normal points into the surface. The unit normal of the
    ``SurfaceRZFourier`` of SIMSOPT has the same sense.

    Each derivative is a sum of the :math:`T = (M + 1)(2N + 1)` terms of a series, and
    is rounded. With :math:`\epsilon` the machine epsilon, 2.2e-16, the term of the
    orders :math:`m` and :math:`n` is right to :math:`w\, \epsilon / 2` of its
    amplitude, to first order, with
    :math:`w = 5\, (m\, \theta + |n|\, N_p\, \varphi) + 4 + T`: five half-epsilons of
    the two products of its phase, four for its cosine or sine and its two products,
    and :math:`T` for the sum. The amplitude of a term is the size of its coefficient
    times the order that the derivative multiplies it by, :math:`m` or
    :math:`|n|\, N_p`, and not its value at the point: an error of the phase moves a
    term that is zero there as much as any other. The cosine and the sine of the
    toroidal angle add :math:`(4 \varphi + 3)\, \epsilon / 2` of a radial component,
    and one half-epsilon more where two of them are added. An error of a radial
    component is in two coordinates and counts 1.5 times. With :math:`e_\theta` and
    :math:`e_\varphi` the sums of these errors over the terms of the two derivatives,
    of which the toroidal one also has the terms of :math:`R` itself, the normal is
    ``nan`` where

    .. math::

        |\mathbf{N}| \le e_\varphi \left| \frac{\partial \mathbf{r}}{\partial \theta}
        \right| + \left| \frac{\partial \mathbf{r}}{\partial \varphi} \right| e_\theta
        + \tfrac{3}{2} \epsilon \left| \frac{\partial \mathbf{r}}{\partial \varphi}
        \right| \left| \frac{\partial \mathbf{r}}{\partial \theta} \right|,

    whose last term is the rounding of the cross product itself. The inner edge of a
    flat ring is an example: its poloidal derivative is the sine of an angle that is
    :math:`\pi` to rounding, and not zero.

    References
    ----------
    .. [1] M. Landreman and E. Paul, "Computing local sensitivity and tolerances for
       stellarator physics properties using shape gradients", arXiv:1803.03187 (2018),
       Eqs. (16) and (C1).

    Examples
    --------
    On the outside of a torus, where the poloidal angle is zero, the normal points away
    from the axis:

    >>> import bforge
    >>> torus = [[[3, 0]], [[1, 1]]]
    >>> normal = bforge.surface_normal(torus, 2, 2, 1)
    >>> [round(float(component), 4) for component in normal[0]]
    [0.7071, 0.7071, 0.0]
    """
    area_vector, has_periods, rounding = _surface_area_vector(
        plasma_surface_coefficients, field_period_count, poloidal_point_count, toroidal_point_count
    )
    # A vector that is no longer than its rounding error has no direction.
    has_direction = (stop_gradient(_norm(area_vector)) > rounding)[:, None]
    normal = guarded(_unit_vectors, has_direction, area_vector, otherwise=jnp.nan)
    return jnp.where(has_periods, normal, jnp.nan)


def surface_element_area(
    plasma_surface_coefficients: ArrayLike,
    field_period_count: int,
    poloidal_point_count: int,
    toroidal_point_count: int,
) -> Array:
    r"""Area that each point of a toroidal surface given by Fourier coefficients stands for.

    The points are those of `surface_position`, on half a field period, and the areas
    are the weights of a sum over them: the ``surface_element_area`` that
    `squared_flux` and `relative_squared_flux` take.

    Parameters
    ----------
    plasma_surface_coefficients : ArrayLike
        Fourier coefficients of the surface, in m, of shape ``(M + 1, 2N + 1, 2)``, as
        `surface_position` takes them.
    field_period_count : int
        Number :math:`N_p` of field periods. Zero gives ``nan``, and a negative value
        gives areas of the wrong sign.
    poloidal_point_count : int
        Number :math:`N_\theta` of poloidal angles. A value below 1 gives no points. It
        must be a Python integer and not a traced value when the function is compiled.
    toroidal_point_count : int
        Number :math:`N_\varphi` of toroidal angles in half a field period. A value
        below 1 gives no points. It must be a Python integer and not a traced value
        when the function is compiled.

    Returns
    -------
    Array
        The area of the element of each point, in m^2, of shape ``(P,)``. Where the
        two derivatives of the surface are parallel or one of them is zero the area is
        zero, and it is not differentiable. As it is computed there, it is zero or a
        rounding error, no larger than the bound of the Notes of `surface_normal` times
        the two steps of the grid, as at the inner edge of the flat ring of those
        Notes. Where it is computed as zero, its derivatives with respect to the
        coefficients are returned as zero. Where it is computed as a rounding error,
        they are those of the length of a vector whose direction is rounding: finite,
        and without meaning.

    Raises
    ------
    ValueError
        If ``plasma_surface_coefficients`` does not have shape ``(M + 1, 2N + 1, 2)``.

    Notes
    -----
    With :math:`\mathbf{N}` the product of the two derivatives of the surface that
    `surface_normal` gives, the element of area is
    :math:`dS = |\mathbf{N}| \, d\theta \, d\varphi`, Eq. (15) of [1]_, and the area of
    the element of a point is that at the point times the two steps of the grid,

    .. math::

        \Delta S_{jk} = |\mathbf{N}(\theta_j, \varphi_k)| \,
            \frac{2 \pi}{N_\theta} \, \frac{\pi}{N_p N_\varphi}.

    The sum of a quantity times :math:`\Delta S` over the points is its integral over
    half a field period, to the error of the sum. For a quantity that has the two
    symmetries of the surface, as the square of the normal component of a field with
    those symmetries has, the integral over the whole surface is :math:`2 N_p` times
    that sum. The sum is then half of a sum over evenly spaced points of a whole field
    period, whose error falls geometrically with the number of points for a smooth
    surface [2]_. It is exact where the quantity times :math:`|\mathbf{N}|`, which is
    what is summed, is a trigonometric polynomial of an order below
    :math:`N_\theta` in the poloidal angle and below :math:`2 N_\varphi` in
    :math:`N_p \varphi`. The area of a torus is, and that of a surface whose
    :math:`|\mathbf{N}|` is no polynomial is not.

    References
    ----------
    .. [1] M. Landreman and E. Paul, "Computing local sensitivity and tolerances for
       stellarator physics properties using shape gradients", arXiv:1803.03187 (2018),
       Eqs. (15) and (16).
    .. [2] L. N. Trefethen and J. A. C. Weideman, "The exponentially convergent
       trapezoidal rule", SIAM Rev. 56, 385 (2014), DOI 10.1137/130932132,
       Theorem 4.2 in the numbering of its preprint.

    Examples
    --------
    The area of a torus of major radius 3 m and minor radius 1 m is
    :math:`4 \pi^2 \cdot 3 = 118.4353` m^2, and the points of half of one of its two
    field periods stand for a quarter of it:

    >>> import bforge
    >>> torus = [[[3, 0]], [[1, 1]]]
    >>> element_area = bforge.surface_element_area(torus, 2, 8, 4)
    >>> print(f"{4 * float(element_area.sum()):.4f}")
    118.4353
    """
    area_vector, has_periods, _ = _surface_area_vector(
        plasma_surface_coefficients, field_period_count, poloidal_point_count, toroidal_point_count
    )
    poloidal_step = 2.0 * jnp.pi / max(poloidal_point_count, 1)
    toroidal_step = guarded(
        lambda period_count: jnp.pi / (period_count * max(toroidal_point_count, 1)),
        has_periods,
        field_period_count,
        otherwise=1.0,
    )
    return jnp.where(has_periods, _norm(area_vector) * poloidal_step * toroidal_step, jnp.nan)


def _average_radii(
    plasma_surface_coefficients: ArrayLike, field_period_count: int
) -> tuple[Array, Array]:
    r"""Average major and minor radius of the plasma that a surface encloses.

    Parameters
    ----------
    plasma_surface_coefficients : ArrayLike
        Fourier coefficients of the surface, in m, of shape ``(M + 1, 2N + 1, 2)``.
    field_period_count : int
        Number of field periods, which the two radii do not depend on. Zero gives ``nan``.

    Returns
    -------
    tuple[Array, Array]
        The major radius :math:`R` and the minor radius :math:`a`, in m, scalars. A
        surface whose mean cross-section has no area gives a minor radius of zero, at
        which its slope is infinite and its derivative is returned as zero, and a major
        radius that is ``inf`` or ``nan``.

    Raises
    ------
    ValueError
        If ``plasma_surface_coefficients`` does not have shape ``(M + 1, 2N + 1, 2)``.

    Notes
    -----
    With :math:`\bar{A}` the mean over the toroidal angle of the area of the cross-section at
    that angle, and :math:`V` the enclosed volume, the radii are those of the circular torus
    with the same two, as VMEC and SIMSOPT [1]_ have them:

    .. math::

        a = \sqrt{\bar{A} / \pi}, \qquad R = \frac{V}{2 \pi^2 a^2}, \qquad
        \bar{A} = \frac{1}{2 \pi} \oint d\varphi \oint R' \,
        \frac{\partial Z}{\partial \theta} \, d\theta, \qquad
        V = \frac{1}{2} \oint d\varphi \oint R'^2 \,
        \frac{\partial Z}{\partial \theta} \, d\theta,

    with :math:`R'(\theta, \varphi)` the distance of the surface from the ``z`` axis. The
    integrands are polynomials of third degree in the series of the surface, which the sums
    over the points taken here integrate exactly.

    References
    ----------
    .. [1] M. Landreman et al., "SIMSOPT: A flexible framework for stellarator
       optimization", J. Open Source Softw. 6, 3525 (2021), DOI 10.21105/joss.03525,
       ``Surface.minor_radius`` and ``Surface.major_radius`` in
       ``src/simsopt/geo/surface.py``, https://github.com/hiddenSymmetries/simsopt.
    """
    coefficients = as_surface_coefficients(
        plasma_surface_coefficients, "plasma_surface_coefficients"
    )
    position, poloidal_tangent, _, has_periods, _ = _surface_tangents(
        coefficients, field_period_count, 3 * coefficients.shape[0], 3 * coefficients.shape[1]
    )
    distance = _norm(position[:, :2])
    area_density = distance * poloidal_tangent[:, 2]
    mean_area_density = jnp.mean(area_density)
    has_area = mean_area_density != 0.0
    minor_radius = guarded(
        lambda mean_density: jnp.sqrt(2.0 * jnp.abs(mean_density)), has_area, mean_area_density
    )
    major_radius = guarded(
        lambda moment, mean_density: moment / (2.0 * mean_density),
        has_area,
        jnp.mean(distance * area_density),
        mean_area_density,
    )
    return (
        jnp.where(has_periods, major_radius, jnp.nan),
        jnp.where(has_periods, minor_radius, jnp.nan),
    )


def _surface_area_vector(
    plasma_surface_coefficients: ArrayLike,
    field_period_count: int,
    poloidal_point_count: int,
    toroidal_point_count: int,
) -> tuple[Array, Array, Array]:
    """Cross product of the two derivatives of a surface, along its normal.

    Parameters
    ----------
    plasma_surface_coefficients : ArrayLike
        Fourier coefficients of the surface, in m, of shape ``(M + 1, 2N + 1, 2)``.
    field_period_count : int
        Number of field periods.
    poloidal_point_count : int
        Number of poloidal angles.
    toroidal_point_count : int
        Number of toroidal angles in half a field period.

    Returns
    -------
    tuple[Array, Array, Array]
        The derivative of the position with respect to the toroidal angle, crossed with
        that with respect to the poloidal angle, at each point, in m^2, of shape
        ``(P, 3)``. Whether the number of field periods is not zero, a scalar: where it
        is zero the product means nothing, as `_surface_tangents` says. And a bound of
        the length of the rounding error of the product, in m^2 and of shape ``(P,)``,
        with a derivative of zero: `_cross_product_rounding` of the two derivatives.

    Raises
    ------
    ValueError
        If ``plasma_surface_coefficients`` does not have shape ``(M + 1, 2N + 1, 2)``.
    """
    _, poloidal_tangent, toroidal_tangent, has_periods, rounding = _surface_tangents(
        plasma_surface_coefficients, field_period_count, poloidal_point_count, toroidal_point_count
    )
    poloidal_rounding, toroidal_rounding = rounding
    area_rounding = _cross_product_rounding(
        stop_gradient(_norm(toroidal_tangent)),
        toroidal_rounding,
        stop_gradient(_norm(poloidal_tangent)),
        poloidal_rounding,
    )
    return jnp.cross(toroidal_tangent, poloidal_tangent), has_periods, area_rounding


def _surface_tangents(
    plasma_surface_coefficients: ArrayLike,
    field_period_count: int,
    poloidal_point_count: int,
    toroidal_point_count: int,
) -> tuple[Array, Array, Array, Array, tuple[Array, Array]]:
    """Points of a surface and its derivatives with respect to its two angles.

    Parameters
    ----------
    plasma_surface_coefficients : ArrayLike
        Fourier coefficients of the surface, in m, of shape ``(M + 1, 2N + 1, 2)``.
    field_period_count : int
        Number of field periods.
    poloidal_point_count : int
        Number of poloidal angles.
    toroidal_point_count : int
        Number of toroidal angles in half a field period.

    Returns
    -------
    tuple[Array, Array, Array, Array, tuple[Array, Array]]
        The position, its derivative with respect to the poloidal angle and its
        derivative with respect to the toroidal angle, at each point, in m and each of
        shape ``(P, 3)``, the toroidal angle changing fastest. Whether the number
        of field periods is not zero, a scalar. Where it is zero no point has a
        toroidal angle: the three are then taken at the angle zero, so that they and
        their derivatives are finite, and the caller sets what depends on the angle to
        ``nan``. And bounds of the lengths of the rounding errors of the two
        derivatives, the poloidal one first, each in m and of shape ``(P,)``, to first
        order in the unit of rounding and with a derivative of zero: the bounds of the
        Notes of `surface_normal`.

    Raises
    ------
    ValueError
        If ``plasma_surface_coefficients`` does not have shape ``(M + 1, 2N + 1, 2)``.
    """
    coefficients = as_surface_coefficients(
        plasma_surface_coefficients, "plasma_surface_coefficients"
    )
    period_count = jnp.asarray(field_period_count, dtype=jnp.float64)
    poloidal_order = jnp.arange(coefficients.shape[0], dtype=jnp.float64)
    toroidal_order = jnp.arange(coefficients.shape[1], dtype=jnp.float64) - (
        coefficients.shape[1] // 2
    )
    poloidal_count = max(poloidal_point_count, 0)
    toroidal_count = max(toroidal_point_count, 0)
    poloidal_index = jnp.repeat(jnp.arange(poloidal_count), toroidal_count)
    toroidal_index = jnp.tile(jnp.arange(toroidal_count), poloidal_count)
    poloidal_angle = 2.0 * jnp.pi * poloidal_index / max(poloidal_point_count, 1)
    # The toroidal angle times the number of field periods, which is what the series
    # takes, does not depend on that number.
    period_angle = jnp.pi * (toroidal_index + 0.5) / max(toroidal_point_count, 1)
    has_periods = period_count != 0.0
    toroidal_angle = guarded(jnp.divide, has_periods, period_angle, period_count, otherwise=0.0)

    # The axes are the point, the poloidal order and the toroidal order.
    phase = (
        poloidal_order[None, :, None] * poloidal_angle[:, None, None]
        - toroidal_order[None, None, :] * period_angle[:, None, None]
    )
    radius_cosine = coefficients[None, :, :, 0] * jnp.cos(phase)
    radius_sine = coefficients[None, :, :, 0] * jnp.sin(phase)
    height_cosine = coefficients[None, :, :, 1] * jnp.cos(phase)
    height_sine = coefficients[None, :, :, 1] * jnp.sin(phase)
    # The phase has the derivative `poloidal_order` with respect to the poloidal angle
    # and minus `toroidal_rate` with respect to the toroidal angle.
    toroidal_rate = period_count * toroidal_order
    radius = jnp.sum(radius_cosine, axis=(1, 2))
    height = jnp.sum(height_sine, axis=(1, 2))
    radius_poloidal = -jnp.sum(poloidal_order[None, :, None] * radius_sine, axis=(1, 2))
    height_poloidal = jnp.sum(poloidal_order[None, :, None] * height_cosine, axis=(1, 2))
    radius_toroidal = jnp.sum(toroidal_rate[None, None, :] * radius_sine, axis=(1, 2))
    height_toroidal = -jnp.sum(toroidal_rate[None, None, :] * height_cosine, axis=(1, 2))

    cosine, sine = jnp.cos(toroidal_angle), jnp.sin(toroidal_angle)
    position = jnp.stack([radius * cosine, radius * sine, height], axis=1)
    poloidal_tangent = jnp.stack(
        [radius_poloidal * cosine, radius_poloidal * sine, height_poloidal], axis=1
    )
    toroidal_tangent = jnp.stack(
        [
            radius_toroidal * cosine - radius * sine,
            radius_toroidal * sine + radius * cosine,
            height_toroidal,
        ],
        axis=1,
    )
    # The rounding error of each sum of the series, in units of rounding. A phase is
    # right to 5 units of the sizes of the two products that it is the difference of, its
    # cosine or its sine to 2 more, the two products of a term to 2, and a sum to as
    # many units as it has terms.
    term_count = coefficients.shape[0] * coefficients.shape[1]
    poloidal_weight = poloidal_order[None, :, None]
    toroidal_weight = jnp.abs(toroidal_rate)[None, None, :]
    phase_size = (
        poloidal_weight * poloidal_angle[:, None, None]
        + jnp.abs(toroidal_order)[None, None, :] * period_angle[:, None, None]
    )
    unit_count = _ROUNDING_UNIT * (5.0 * phase_size + 4.0 + term_count)
    coefficient_size = jnp.abs(stop_gradient(coefficients))
    radius_size = unit_count * coefficient_size[None, :, :, 0]
    height_size = unit_count * coefficient_size[None, :, :, 1]
    # The cosine and the sine of the toroidal angle are right to 4 units of the angle
    # and 2 more, and the product with one of them to 1.
    turn = _ROUNDING_UNIT * (4.0 * jnp.abs(toroidal_angle) + 3.0)
    radius_poloidal_size = jnp.abs(stop_gradient(radius_poloidal))
    radius_toroidal_size = jnp.abs(stop_gradient(radius_toroidal)) + jnp.abs(stop_gradient(radius))
    # An error in the radial direction is in two coordinates: 1.5 is above sqrt(2).
    poloidal_rounding = 1.5 * (
        jnp.sum(poloidal_weight * radius_size, axis=(1, 2)) + turn * radius_poloidal_size
    ) + jnp.sum(poloidal_weight * height_size, axis=(1, 2))
    toroidal_rounding = 1.5 * (
        jnp.sum((toroidal_weight + 1.0) * radius_size, axis=(1, 2))
        + (turn + _ROUNDING_UNIT) * radius_toroidal_size
    ) + jnp.sum(toroidal_weight * height_size, axis=(1, 2))
    return (
        position,
        poloidal_tangent,
        toroidal_tangent,
        has_periods,
        (poloidal_rounding, toroidal_rounding),
    )
