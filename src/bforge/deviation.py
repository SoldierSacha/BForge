"""The sensitivity of the squared flux of a coil set to deviations of its coils."""

import jax
import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._guard import guarded
from bforge.coil_set import _coil_set, curve_set_magnetic_field
from bforge.flux import relative_squared_flux
from bforge.surface import surface_element_area, surface_normal, surface_position
from bforge.symmetry import _symmetric_images, symmetric_coil_currents, symmetric_coil_set


def curve_set_deviation_sensitivity(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    coil_currents: ArrayLike,
    field_period_count: int,
    plasma_surface_coefficients: ArrayLike,
    poloidal_point_count: int,
    toroidal_point_count: int,
    correlation_angle: ArrayLike,
) -> Array:
    r"""Sensitivity of the relative squared flux of a coil set to deviations of its coils.

    Coils are not built as they are designed. With deviations of the standard deviation
    :math:`\sigma` the expected relative squared flux is :math:`f + \sigma^2 S`, and the
    result is :math:`S`. Where it is positive, the tolerance to which the coils must be
    built for the flux to grow by no more than :math:`\Delta f` on average is
    :math:`\sigma = \sqrt{\Delta f / S}`.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``, as `symmetric_coil_set` takes them. Rows of zeros
        pad a coil of lower order. No coils give zero.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, over which the integral
        along it is summed. It also sets the highest order of a deviation,
        ``(N - 1) // 2``. A value below 1 leaves no deviation and gives zero. It must be
        a Python integer and not a traced value when the function is compiled.
    coil_currents : ArrayLike
        Current in each coil of half a field period, in A, of shape ``(C,)``. The result
        does not change when every current is multiplied by the same number. Currents
        that are all zero give ``nan``.
    field_period_count : int
        Number :math:`N_p` of field periods. A value below 1 leaves no coil and no point
        of the boundary, and gives zero. It must be a Python integer and not a traced
        value when the function is compiled.
    plasma_surface_coefficients : ArrayLike
        Fourier coefficients of the boundary of the plasma, in m, of shape
        ``(M + 1, 2N + 1, 2)``, as `surface_position` takes them.
    poloidal_point_count : int
        Number of poloidal angles of the boundary. A value below 1 gives no points and a
        result of zero. It must be a Python integer and not a traced value when the
        function is compiled.
    toroidal_point_count : int
        Number of toroidal angles of the boundary in half a field period. A value below
        1 gives no points and a result of zero. It must be a Python integer and not a
        traced value when the function is compiled.
    correlation_angle : ArrayLike
        Angle :math:`l` of the curve parameter over which the deviation of a coil stays
        correlated, in rad, a scalar. An infinite angle is a rigid shift of each coil,
        and the derivative of the result with respect to it is zero there, the limit of
        the slope at large angles. Zero gives every order from 1 the weight 2 of the
        Notes, and a negative angle the result of its magnitude.

    Returns
    -------
    Array
        The sensitivity :math:`S`, dimensionless, a scalar. With :math:`f` the relative
        squared flux of the whole boundary for the coils as designed, in m^2, and
        :math:`\sigma` the standard deviation of each Cartesian component of the
        deviation of a point of a coil, in m, the expected flux of the coils as built is
        :math:`f + \sigma^2 S` to second order in :math:`\sigma`. The result is negative
        where the field crosses much of the boundary nearly along its normal, and the
        flux is then near its largest value. A negative result means that the coils are
        not at a minimum of the flux with respect to such deviations, so that random
        errors lower it on average: at an optimized coil set it should be positive. A
        point of the boundary that is also a point of the grid of a coil, where the
        field of `curve_set_magnetic_field` is not finite, gives ``nan``. Where the
        fields of the coils cancel at a point of the boundary, exactly or to rounding,
        as those of two coils on one centre line with opposite currents do, the result
        has no meaning: it is ``nan`` or a number of any size, because the second
        derivatives of `relative_squared_flux` grow as the inverse square of the field
        strength.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``,
        ``coil_currents`` does not have shape ``(C,)`` for the same number of coils
        ``C``, or ``plasma_surface_coefficients`` does not have shape
        ``(M + 1, 2N + 1, 2)``.

    Notes
    -----
    Each of the :math:`2 N_p C` coils that `symmetric_coil_set` gives is built as
    :math:`\mathbf{r}(\varphi) + \boldsymbol{\Xi}(\varphi)`. Each Cartesian component of
    the deviation :math:`\boldsymbol{\Xi}` is a Gaussian process in the curve parameter,
    with the mean zero and the covariance :math:`\sigma^2 \rho(\varphi - \varphi')`, and
    the components and the coils are independent of one another. The deviations have
    neither symmetry of the coil set, so the flux is `relative_squared_flux` over the
    points of the whole boundary. For the coils as designed that is :math:`2 N_p` times
    what the points of half a field period give.

    The expected value of a function of quantities :math:`X_i` with the covariances
    :math:`u(X_i, X_j)` is, to second order, Eq. (H.10) of [2]_,

    .. math::

        \mathrm{E}[f] = f + \frac{1}{2} \sum_i \sum_j
            \frac{\partial^2 f}{\partial X_i \, \partial X_j} \, u(X_i, X_j).

    The correlation :math:`\rho` is the periodic kernel of Eqs. (2) and (3) of [1]_,
    :math:`\sum_j \exp(-(d + 2 \pi j)^2 / (2 l^2))`, over its value at :math:`d = 0`.
    That sum is a Fourier series, Eq. 1.8.16 of [3]_, which is cut at the order
    :math:`K = (N - 1) / 2`, rounded down, the highest that the points of a coil tell
    apart:

    .. math::

        \rho(d) = \frac{\sum_{n=0}^{K} w_n \cos(n d)}{\sum_{n=0}^{K} w_n},
        \qquad w_0 = 1, \quad w_n = 2 \exp(-n^2 l^2 / 2).

    A deviation with that correlation is a Fourier series of the row order of
    `curve_position` whose coefficients are independent, with the variance
    :math:`\sigma^2 v_n`, :math:`v_n = w_n / \sum_k w_k`, for the sine and for the
    cosine of the order :math:`n` of each component. The covariance is then diagonal,
    and

    .. math::

        S = \frac{1}{2} \sum_{\text{coils}} \sum_{n=0}^{K} v_n \sum_{X}
            \frac{\partial^2 f}{\partial X^2},

    the last sum being over the coefficients :math:`X` of the order :math:`n` of the
    deviation of a coil, three for the constant and six for another order. JAX takes
    the second derivatives. The images of a coil under the symmetries give the same
    terms as the coil, so the sum over the coils of the torus is :math:`2 N_p` times
    that over the coils given.

    The division by the value at zero is not in [1]_. It makes :math:`\sigma` the
    standard deviation at every point of a coil, whatever the angle. With the kernel as
    [1]_ prints it, that variance is :math:`\sigma^2 c(l)` with
    :math:`c(l) = \sum_j \exp(-2 \pi^2 j^2 / l^2)`, which is :math:`1 + 7.5 \cdot
    10^{-6}` at the angle :math:`0.4 \pi` of [1]_ and 1.27 at :math:`\pi`, and the
    expected flux is :math:`f + \sigma^2 c(l) S`.

    The expansion holds where :math:`\sigma` is small beside the distance from the coils
    to the boundary: the terms that it leaves out are of the fourth order in
    :math:`\sigma`. Of the variance at a point, the cut leaves out the share of the
    weights :math:`w_n` of the orders beyond :math:`K`. Section 17 of
    ``docs/validation.md`` compares the result with a closed form, with the covariance
    as [1]_ prints it and with the mean over sampled coil sets, and reports the size of
    both for one coil set.

    The flux of one coil set as built differs from :math:`f` at first order in its
    deviations as well, by a term whose mean is zero and whose standard deviation
    follows :math:`\sigma`. That term vanishes only where the flux is stationary in
    every deviation, which it is not at a minimum that constraints hold. The result
    does not give it.

    The second derivatives are taken one coefficient at a time,
    :math:`3 (2 K + 1)` for each coil given, each at the cost of a few evaluations of
    the field of one coil at every point of the boundary.

    References
    ----------
    .. [1] F. Wechsung, A. Giuliani, M. Landreman, A. Cerfon and G. Stadler,
       "Single-stage gradient-based stellarator coil design: stochastic optimization",
       Nucl. Fusion 62, 076034 (2022), DOI 10.1088/1741-4326/ac45f3, arXiv:2106.12137,
       Eqs. (2) and (3) in the numbering of its preprint.
    .. [2] Joint Committee for Guides in Metrology, "Evaluation of measurement data:
       Guide to the expression of uncertainty in measurement", JCGM 100:2008,
       Eq. (H.10).
    .. [3] NIST Digital Library of Mathematical Functions, https://dlmf.nist.gov/1.8.E16,
       release 1.2.8 of 2026-09-15, Eq. 1.8.16.

    Examples
    --------
    Two coaxial circular coils of radius 1 m in the planes ``z = 0.8`` m and
    ``z = -0.8`` m, around a torus of major radius 1 m and minor radius 0.3 m, with
    rigid shifts of the coils:

    >>> import bforge
    >>> coil = [[[0, 0, 0.8], [0, 1, 0], [1, 0, 0]]]
    >>> torus = [[[1, 0]], [[0.3, 0.3]]]
    >>> sensitivity = bforge.curve_set_deviation_sensitivity(
    ...     coil, 32, [1.0e5], 1, torus, 12, 8, float("inf")
    ... )
    >>> print(f"{float(sensitivity):.2f}")
    35.68
    """
    coefficients, currents = _coil_set(coil_set_coefficients, coil_currents)
    boundary = _whole_surface(
        plasma_surface_coefficients, field_period_count, poloidal_point_count, toroidal_point_count
    )
    field = curve_set_magnetic_field(
        symmetric_coil_set(coefficients, field_period_count),
        point_count,
        symmetric_coil_currents(currents, field_period_count),
        boundary[0],
    )
    row_count = max(2 * ((point_count - 1) // 2) + 1, 0)
    padding_row_count = max(row_count - coefficients.shape[1], 0)
    padded_coefficients = jnp.pad(coefficients, ((0, 0), (0, padding_row_count), (0, 0)))

    def coil_curvature(coil: tuple[Array, Array]) -> tuple[Array, Array]:
        """Second derivatives of the flux in the coefficients of the deviation of one coil.

        Parameters
        ----------
        coil : tuple[Array, Array]
            The Fourier coefficients of the centre line, in m and of shape ``(M, 3)``,
            and the current, in A.

        Returns
        -------
        tuple[Array, Array]
            The second derivative with respect to each coefficient, dimensionless, and
            whether the flux that it is taken of is finite, both of shape
            ``(3 (2 K + 1),)``.
        """
        curve, current = coil
        own_field = curve_set_magnetic_field(curve[None], point_count, current[None], boundary[0])
        other_field = field - own_field
        return _flux_curvature(curve, current, point_count, row_count, other_field, boundary)

    curvature, has_flux = jax.lax.map(coil_curvature, (padded_coefficients, currents))
    variance = _deviation_variance(row_count, correlation_angle)
    # Half the sum over the 2 Np images of each coil, which give equal terms.
    sensitivity = field_period_count * jnp.sum(curvature * jnp.repeat(variance, 3))
    # `relative_squared_flux` passes no derivative on where it is not finite, so its
    # second derivatives say nothing there, and the result is set to nan.
    return jnp.where(jnp.all(has_flux), sensitivity, jnp.nan)


def _deviation_variance(row_count: int, correlation_angle: ArrayLike) -> Array:
    r"""Variance of each Fourier coefficient of a component of the deviation of a coil.

    Parameters
    ----------
    row_count : int
        Number of coefficients, in the row order of `curve_position`: the constant, then
        the sine and the cosine of each order in turn. It is odd or zero.
    correlation_angle : ArrayLike
        Angle :math:`l` of the curve parameter over which the deviation stays
        correlated, in rad, a scalar.

    Returns
    -------
    Array
        The variance of each coefficient over that of the deviation at a point,
        dimensionless, of shape ``(row_count,)``: :math:`w_n / \sum_k w_k` for the sine
        and for the cosine of the order :math:`n`, with :math:`w_0 = 1` and
        :math:`w_n = 2 \exp(-n^2 l^2 / 2)`.
    """
    angle = jnp.asarray(correlation_angle, dtype=jnp.float64)
    harmonic = (jnp.arange(row_count) + 1) // 2
    # At an infinite angle the weights of the orders from 1 are zero and no longer change
    # with the angle, but the derivative of the expression is the product of zero and inf.
    decaying_weight = guarded(
        lambda finite_angle: 2.0 * jnp.exp(-0.5 * (harmonic * finite_angle) ** 2),
        jnp.isfinite(angle),
        angle,
    )
    weight = jnp.where(harmonic == 0, 1.0, decaying_weight)
    # An order counts once in the variance at a point, where the squares of its sine and
    # of its cosine add to one: the sum is over the constant and the cosines.
    return weight / jnp.sum(weight[::2])


def _flux_curvature(
    curve: Array,
    coil_current: Array,
    point_count: int,
    row_count: int,
    other_field: Array,
    boundary: tuple[Array, Array, Array],
) -> tuple[Array, Array]:
    """Second derivatives of the flux in the coefficients of the deviation of one coil.

    Parameters
    ----------
    curve : Array
        Fourier coefficients of the centre line of the coil, in m, of shape ``(M, 3)``
        with at least ``row_count`` rows.
    coil_current : Array
        Current in the coil, in A, a scalar.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of the coil.
    row_count : int
        Number of rows of the Fourier series of a deviation.
    other_field : Array
        Field of every other coil of the torus at the points of the boundary, in T, of
        shape ``(P, 3)``.
    boundary : tuple[Array, Array, Array]
        The points of the whole boundary, in m, its unit normals, dimensionless, both of
        shape ``(P, 3)``, and the areas of its elements, in m^2 and of shape ``(P,)``.

    Returns
    -------
    tuple[Array, Array]
        The second derivative of the relative squared flux with respect to each
        coefficient of a deviation, dimensionless, of shape ``(3 row_count,)``: the
        three components of each row in turn. And whether the flux without a deviation
        is finite, of the same shape.
    """
    position, normal, area = boundary

    def deviated_flux(deviation: Array) -> Array:
        """Relative squared flux with the coil displaced by a Fourier series.

        Parameters
        ----------
        deviation : Array
            Fourier coefficients of the deviation, in m, of the shape of ``curve``.

        Returns
        -------
        Array
            The relative squared flux of the whole boundary, in m^2, a scalar.
        """
        own_field = curve_set_magnetic_field(
            (curve + deviation)[None], point_count, coil_current[None], position
        )
        return relative_squared_flux(other_field + own_field, normal, area)

    def second_derivative(direction: Array) -> tuple[Array, Array]:
        """Second derivative of the flux along one direction of the deviation.

        Parameters
        ----------
        direction : Array
            The direction, dimensionless, of the shape of ``curve``.

        Returns
        -------
        tuple[Array, Array]
            The second derivative at no deviation, dimensionless, and whether the flux
            there is finite, both scalars.
        """
        _, slope, flux = jax.jvp(
            lambda deviation: jax.jvp(deviated_flux, (deviation,), (direction,))[::-1],
            (jnp.zeros_like(curve),),
            (direction,),
            has_aux=True,
        )
        return slope, jnp.isfinite(flux)

    # One direction for each component of each row of a deviation: the rows of an
    # identity, which a coil of a higher order pads with zeros.
    directions = jnp.eye(3 * row_count, curve.size).reshape((3 * row_count, *curve.shape))
    curvature, has_flux = jax.lax.map(second_derivative, directions)
    return curvature, has_flux


def _whole_surface(
    plasma_surface_coefficients: ArrayLike,
    field_period_count: int,
    poloidal_point_count: int,
    toroidal_point_count: int,
) -> tuple[Array, Array, Array]:
    """Points, normals and element areas of a whole toroidal surface.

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
        The points of `surface_position` and their images under the symmetries of a
        stellarator, in m, the unit normals there, dimensionless, both of shape
        ``(P, 3)``, and the area of the element of each point, in m^2 and of shape
        ``(P,)``, with ``P`` the number of points of half a field period times twice the
        number of field periods.

    Raises
    ------
    ValueError
        If ``plasma_surface_coefficients`` does not have shape ``(M + 1, 2N + 1, 2)``.
    """
    grid = (
        plasma_surface_coefficients,
        field_period_count,
        poloidal_point_count,
        toroidal_point_count,
    )
    # A turn maps a normal as it maps a point, and the surface maps on itself, so the
    # images of the points and of the normals are those of sets of one vector each.
    position = _symmetric_images(surface_position(*grid)[:, None, :], field_period_count)
    normal = _symmetric_images(surface_normal(*grid)[:, None, :], field_period_count)
    area = jnp.tile(surface_element_area(*grid), 2 * max(field_period_count, 0))
    return position[:, 0, :], normal[:, 0, :], area
