"""Closed curves given by Fourier coefficients, such as the centre line of a coil."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.lax import stop_gradient
from numpy.typing import ArrayLike

from bforge._guard import guarded
from bforge._validation import as_vectors

# Half the machine epsilon: the largest relative error of one rounded operation.
_ROUNDING_UNIT = 0.5 * float(np.finfo(np.float64).eps)
# Rounding errors of a term of `_harmonic_basis`, in units of `_ROUNDING_UNIT`: three of
# its angle, two of the cosine or the sine and one of the product with the order.
_BASIS_ROUNDING = 6
# Rounding errors of a cross product beyond those of its factors, in the same units and
# times the lengths of the factors. A coordinate is a difference of two products, right
# to two units of the sum of their magnitudes, and the vector of those sums is no longer
# than sqrt(2) times the product of the lengths: 3 is above 2 sqrt(2).
_CROSS_PRODUCT_ROUNDING = 3.0
# How many results `_harmonic_basis` keeps. Beyond that the one that was used longest
# ago is dropped, and is computed again when it is next asked for.
_KEPT_BASIS_COUNT = 32


def curve_position(curve_coefficients: ArrayLike, point_count: int) -> Array:
    r"""Position along a closed curve given by Fourier coefficients.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``, with one column
        for each of ``x``, ``y`` and ``z``. Row 0 is the constant term, row
        ``2n - 1`` the coefficient of :math:`\sin(n \varphi)` and row ``2n`` that of
        :math:`\cos(n \varphi)`. An even number of rows leaves out the cosine of the
        highest order. No rows give a curve that is the single point at the origin.
    point_count : int
        Number ``N`` of points, at the curve parameters
        :math:`\varphi_j = 2 \pi j / N` for ``j`` from 0 to ``N - 1``. A value below
        1 gives no points. It sets the shape of the result, so it must be a Python
        integer and not a traced value when the function is compiled.

    Returns
    -------
    Array
        The points of the curve, in m, of shape ``(N, 3)``. The first point is not
        repeated at the end.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    Each Cartesian coordinate of the curve is a Fourier series in the curve parameter
    :math:`\varphi`, which runs from 0 to :math:`2 \pi` [1]_:

    .. math::

        \mathbf{r}(\varphi) = \mathbf{X}_{c,0} + \sum_{n=1}^{N_F} \left[
            \mathbf{X}_{c,n} \cos(n \varphi) + \mathbf{X}_{s,n} \sin(n \varphi) \right].

    The rows are in the order :math:`\mathbf{X}_{c,0}, \mathbf{X}_{s,1},
    \mathbf{X}_{c,1}, \mathbf{X}_{s,2}, \mathbf{X}_{c,2}, \ldots`, which is the order
    in which SIMSOPT stores the degrees of freedom of each coordinate of its
    ``CurveXYZFourier`` [2]_: the transpose of those degrees of freedom, reshaped to
    three rows, is this array.

    The curve parameter is not the arc length, so the points are not evenly spaced
    along the curve.

    References
    ----------
    .. [1] C. Zhu, S. R. Hudson, Y. Song and Y. Wan, "New method to design
       stellarator coils without the winding surface", Nucl. Fusion 58, 016008
       (2018), DOI 10.1088/1741-4326/aa8e0a, arXiv:1705.02333, Eq. (2).
    .. [2] M. Landreman et al., "SIMSOPT: A flexible framework for stellarator
       optimization", J. Open Source Softw. 6, 3525 (2021), DOI 10.21105/joss.03525,
       class ``CurveXYZFourier`` in ``src/simsopt/geo/curvexyzfourier.py``,
       https://github.com/hiddenSymmetries/simsopt.

    Examples
    --------
    A circle of radius 2 m in the plane ``z = 0``, centred on the origin:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> position = bforge.curve_position(circle, 4)
    >>> [float(coordinate) for coordinate in position[1]]
    [0.0, 2.0, 0.0]
    """
    return _curve_derivative(curve_coefficients, point_count, 0)


def curve_filament_vertices(curve_coefficients: ArrayLike, point_count: int) -> Array:
    r"""Polyline of filament vertices through the points of a closed curve.

    The result is the ``filament_vertices`` argument of `filament_magnetic_field` and
    `filament_vector_potential` for a coil whose centre line is the curve. The
    current flows in the direction of increasing curve parameter.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``, in the row
        order of `curve_position`.
    point_count : int
        Number ``N`` of segments of the polyline. Its vertices are the points of
        `curve_position`. A value below 1 gives no vertices. It must be a Python
        integer and not a traced value when the function is compiled.

    Returns
    -------
    Array
        The vertices, in m, of shape ``(N + 1, 3)``. The last vertex repeats the
        first, which closes the polyline.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    The vertices are :math:`\mathbf{r}(2 \pi j / N)` for ``j`` from 0 to ``N``, with
    :math:`\mathbf{r}` the Fourier series of [1]_. The field of the polyline
    approaches that of the curve with an error of second order in ``N`` [2]_.

    References
    ----------
    .. [1] C. Zhu, S. R. Hudson, Y. Song and Y. Wan, "New method to design
       stellarator coils without the winding surface", Nucl. Fusion 58, 016008
       (2018), DOI 10.1088/1741-4326/aa8e0a, arXiv:1705.02333, Eq. (2).
    .. [2] N. McGreivy, C. Zhu, L. Gunderson and S. Hudson, "Computation of the
       Biot-Savart line integral with higher-order convergence using straight
       segments", arXiv:2105.12522 (2021).

    Examples
    --------
    The field at the centre of a circular coil of radius 2 m with 1 A, close to
    :math:`\mu_0 I / (2 R)`:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> vertices = bforge.curve_filament_vertices(circle, 200)
    >>> magnetic_field = bforge.filament_magnetic_field([[0, 0, 0]], vertices, 1.0)
    >>> float(magnetic_field[0, 2])
    3.1419e-07
    """
    position = curve_position(curve_coefficients, point_count)
    return jnp.concatenate([position, position[:1]])


def filament_curve_coefficients(filament_vertices: ArrayLike, curve_order: int) -> Array:
    r"""Fourier coefficients of the closed curve through the vertices of a closed polyline.

    The result is the ``curve_coefficients`` argument of `curve_position` and of the
    other functions of a curve, for a coil that is given by points, such as a coil of
    `read_makegrid_coils`. It undoes `curve_filament_vertices` for a curve whose
    highest order is below half the number of segments of the polyline.

    Parameters
    ----------
    filament_vertices : ArrayLike
        Vertices of the closed polyline, in m, of shape ``(N + 1, 3)``. The last
        vertex is taken to repeat the first, as that of `curve_filament_vertices`
        does, and is left out whatever it is: a polyline that is not closed loses
        its last vertex. Fewer than two vertices leave no point and give ``nan``.
    curve_order : int
        Highest order ``K`` of the Fourier series. An order above ``N / 2`` adds rows
        of zeros, and a negative order gives no rows. It sets the shape of the
        result, so it must be a Python integer and not a traced value when the
        function is compiled.

    Returns
    -------
    Array
        The Fourier coefficients, in m, of shape ``(2 K + 1, 3)``, in the row order
        of `curve_position`.

    Raises
    ------
    ValueError
        If ``filament_vertices`` does not have shape ``(M, 3)``.

    Notes
    -----
    The ``N`` vertices :math:`\mathbf{r}_j` that are kept are taken as the points of
    the curve at the parameters :math:`\varphi_j = 2 \pi j / N`, whatever the
    distances between them. The series of ``N`` terms through such points that
    oscillates least between them [1]_ has the constant
    :math:`\mathbf{X}_{c,0} = \frac{1}{N} \sum_j \mathbf{r}_j` and, for the orders
    :math:`0 < k < N / 2`,

    .. math::

        \mathbf{X}_{c,k} = \frac{2}{N} \sum_{j=0}^{N-1} \mathbf{r}_j \cos(k \varphi_j),
        \qquad
        \mathbf{X}_{s,k} = \frac{2}{N} \sum_{j=0}^{N-1} \mathbf{r}_j \sin(k \varphi_j).

    For an even ``N`` it ends with the cosine of the order :math:`N / 2` alone, with
    :math:`\mathbf{X}_{c,N/2} = \frac{1}{N} \sum_j (-1)^j \mathbf{r}_j`: the sine of
    that order is zero at every point. The result is this series cut at
    ``curve_order``. It passes through the vertices where it has at least as many
    rows as there are vertices, :math:`2 K + 1 \ge N`. With fewer rows it need not:
    it is then the curve of that order for which the sum of the squared distances to
    the vertices, each at its own parameter, is smallest.

    The parameter of a vertex is its index, so vertices that are unevenly spaced
    along the coil make a curve whose speed varies as their spacing does.
    Section 15 of ``docs/validation.md`` compares the result with closed forms and
    with the loader of SIMSOPT.

    References
    ----------
    .. [1] S. G. Johnson, "Notes on FFT-based differentiation", MIT Applied
       Mathematics (2011), section 2, https://math.mit.edu/~stevenj/fft-deriv.pdf.

    Examples
    --------
    A square of side 2 m in the plane ``z = 0``: its curve of order 1 is the circle
    through its corners.

    >>> import bforge
    >>> square = [[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0], [1, 1, 0]]
    >>> coefficients = bforge.filament_curve_coefficients(square, 1)
    >>> [[float(entry) for entry in row] for row in coefficients]
    [[0.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    """
    vertices = as_vectors(filament_vertices, "filament_vertices")
    point_count = max(vertices.shape[0] - 1, 0)
    row_count = max(2 * curve_order + 1, 0)
    twice_order = 2 * ((jnp.arange(row_count) + 1) // 2)
    # The constant and the cosine of the order N / 2 are sums over the points, and the
    # orders between them twice that. An order above N / 2 is not in the series.
    is_single = (twice_order == 0) | (twice_order == point_count)
    weight = jnp.select([is_single, twice_order < point_count], [1.0, 2.0], 0.0)
    basis = _harmonic_basis(row_count, point_count, 0)
    return (weight[:, None] * basis.T) @ vertices[:point_count] / point_count


def curve_tangent(curve_coefficients: ArrayLike, point_count: int) -> Array:
    r"""Tangent unit vector of a closed curve given by Fourier coefficients.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``, in the row
        order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. A value below 1
        gives no points. It must be a Python integer and not a traced value when the
        function is compiled.

    Returns
    -------
    Array
        The unit vector along the direction of increasing curve parameter at each
        point, dimensionless, of shape ``(N, 3)``. A point at which the derivative of
        the position is zero, where the curve stops or has a cusp, gets ``nan``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    With a prime for the derivative with respect to the curve parameter, the tangent
    is [1]_

    .. math::

        \mathbf{e}_1 = \frac{\mathbf{r}'}{|\mathbf{r}'|}.

    The derivative is that of the Fourier series, term by term, so it is exact.

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eq. (1a).

    Examples
    --------
    A circle that is traced counter-clockwise starts along ``+y``:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> tangent = bforge.curve_tangent(circle, 4)
    >>> [float(component) for component in tangent[0]]
    [0.0, 1.0, 0.0]
    """
    return _unit_vectors(_curve_derivative(curve_coefficients, point_count, 1))


def curve_curvature(curve_coefficients: ArrayLike, point_count: int) -> Array:
    r"""Curvature of a closed curve given by Fourier coefficients.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``, in the row
        order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. A value below 1
        gives no points. It must be a Python integer and not a traced value when the
        function is compiled.

    Returns
    -------
    Array
        The curvature at each point, in 1/m, of shape ``(N,)``: the inverse of the
        radius of the circle that fits the curve there. It is never negative, and
        zero where the curve is straight. A point at which the derivative of the
        position is zero gets ``nan``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    With primes for derivatives with respect to the curve parameter, the curvature
    is [1]_

    .. math::

        \kappa = \frac{|\mathbf{r}' \times \mathbf{r}''|}{|\mathbf{r}'|^3}.

    The derivatives are those of the Fourier series, term by term, so they are
    exact. The curvature is zero at a straight point and is not differentiable
    there: its derivative with respect to the coefficients is returned as zero.

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eq. (3a).

    Examples
    --------
    A circle of radius 2 m:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> float(bforge.curve_curvature(circle, 4)[0])
    0.5
    """
    velocity = _curve_derivative(curve_coefficients, point_count, 1)
    acceleration = _curve_derivative(curve_coefficients, point_count, 2)
    speed = _norm(velocity)
    return guarded(
        lambda turning, moving_speed: turning / moving_speed**3,
        speed > 0.0,
        _norm(jnp.cross(velocity, acceleration)),
        speed,
        otherwise=jnp.nan,
    )


def curve_torsion(curve_coefficients: ArrayLike, point_count: int) -> Array:
    r"""Torsion of a closed curve given by Fourier coefficients.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``, in the row
        order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. A value below 1
        gives no points. It must be a Python integer and not a traced value when the
        function is compiled.

    Returns
    -------
    Array
        The torsion at each point, in 1/m, of shape ``(N,)``: the rate, per arc
        length, at which the plane of the curve turns about its tangent. It is zero
        for a curve that lies in a plane, positive where the curve turns like a
        right-handed screw, and changes sign when the curve is mirrored. A point at
        which the curvature is zero, where no plane of the curve is defined, gets
        ``nan``, and so does a point at which the derivative of the position is
        zero. The curvature counts as zero where the cross product of the Notes is no
        longer than the rounding error of the terms it comes from, which the Notes
        bound.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    With primes for derivatives with respect to the curve parameter, the torsion is
    [1]_

    .. math::

        \tau = \frac{(\mathbf{r}' \times \mathbf{r}'') \cdot \mathbf{r}'''}
                    {|\mathbf{r}' \times \mathbf{r}''|^2}.

    The derivatives are those of the Fourier series, term by term, so they are
    exact.

    Each coordinate of a derivative is a sum of the ``M`` terms of its series, and is
    rounded. With :math:`\epsilon` the machine epsilon, 2.2e-16, and
    :math:`\sigma_k` the length of the vector whose coordinates are the sums of the
    magnitudes of the terms of the :math:`k`-th derivative, the error of that
    derivative is at most :math:`e_k = (M + 6)\, \epsilon\, \sigma_k / 2` to first
    order: half an epsilon for each term of the sum, and six for a term itself. The
    cross product is taken as zero, and the torsion is ``nan``, where

    .. math::

        |\mathbf{r}' \times \mathbf{r}''| \le e_1 |\mathbf{r}''|
            + |\mathbf{r}'|\, e_2 + \tfrac{3}{2} \epsilon\, |\mathbf{r}'|\, |\mathbf{r}''|,

    whose last term is the rounding of the cross product itself. A straight line that
    is traced to and fro is an example: its two derivatives are parallel, and their
    cross product is made of rounding alone.

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eq. (3b).

    Examples
    --------
    The curve :math:`(\cos \varphi, \sin \varphi, 0.5 \cos 2 \varphi)` at
    :math:`\varphi = \pi / 4`:

    >>> import bforge
    >>> saddle = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0.5]]
    >>> float(bforge.curve_torsion(saddle, 8)[1])
    1.5
    """
    coefficients = as_vectors(curve_coefficients, "curve_coefficients")
    velocity = _curve_derivative(coefficients, point_count, 1)
    acceleration = _curve_derivative(coefficients, point_count, 2)
    jerk = _curve_derivative(coefficients, point_count, 3)
    binormal_direction = jnp.cross(velocity, acceleration)
    triple_product = jnp.sum(binormal_direction * jerk, axis=-1)
    binormal_squared_norm = jnp.sum(binormal_direction * binormal_direction, axis=-1)
    rounding = _cross_product_rounding(
        stop_gradient(_norm(velocity)),
        _curve_derivative_rounding(coefficients, point_count, 1),
        stop_gradient(_norm(acceleration)),
        _curve_derivative_rounding(coefficients, point_count, 2),
    )
    # A cross product that is no longer than its rounding error is taken as zero.
    return guarded(
        jnp.divide,
        binormal_squared_norm > rounding * rounding,
        triple_product,
        binormal_squared_norm,
        otherwise=jnp.nan,
    )


def curve_length(curve_coefficients: ArrayLike, point_count: int) -> Array:
    r"""Length of a closed curve given by Fourier coefficients.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``, in the row
        order of `curve_position`.
    point_count : int
        Number ``N`` of points of `curve_position` over which the length is summed.
        A few times the highest order of the coefficients is enough for a smooth
        curve. A value below 1 gives ``nan``. It must be a Python integer and not a
        traced value when the function is compiled.

    Returns
    -------
    Array
        The length of the curve, in m, a scalar.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    The length is the integral of the speed over the curve parameter [1]_, summed
    over the uniform grid:

    .. math::

        L = \int_0^{2 \pi} |\mathbf{r}'| \, d\varphi
          \approx \frac{2 \pi}{N} \sum_{j=0}^{N-1} |\mathbf{r}'(2 \pi j / N)|.

    For a periodic integrand that is analytic, as the speed is wherever it is not
    zero, the error of this sum falls geometrically with ``N`` [2]_. A curve on
    which the speed reaches zero is not analytic there and the sum converges slowly.
    The speed is not differentiable where it is zero: at a point of the grid at which
    it is, its derivative is taken as zero, and the derivative of the length is that
    of the rest of the sum. This is the length of the curve, which is longer than the
    polyline of `curve_filament_vertices` through the same points.

    References
    ----------
    .. [1] C. Zhu, S. R. Hudson, Y. Song and Y. Wan, "New method to design
       stellarator coils without the winding surface", Nucl. Fusion 58, 016008
       (2018), DOI 10.1088/1741-4326/aa8e0a, arXiv:1705.02333, Eq. (14).
    .. [2] L. N. Trefethen and J. A. C. Weideman, "The exponentially convergent
       trapezoidal rule", SIAM Rev. 56, 385 (2014), DOI 10.1137/130932132.

    Examples
    --------
    The circumference of a circle of radius 2 m:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> float(bforge.curve_length(circle, 8))
    12.566371
    """
    speed = _norm(_curve_derivative(curve_coefficients, point_count, 1))
    return 2.0 * jnp.pi * jnp.mean(speed)


def curve_speed_variance(curve_coefficients: ArrayLike, point_count: int) -> Array:
    r"""Variance of the speed along a closed curve, over the square of its mean speed.

    The speed is the magnitude of the derivative of the position with respect to the
    curve parameter. The result says how unevenly the parameter runs along the curve.
    It belongs to the coefficients and not to the curve alone: the same curve with
    another parameter has another value.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``, in the row
        order of `curve_position`.
    point_count : int
        Number ``N`` of points of `curve_position` over which the speed is averaged.
        A few times the highest order of the coefficients is enough for a smooth
        curve. A value below 1 gives ``nan``. It must be a Python integer and not a
        traced value when the function is compiled.

    Returns
    -------
    Array
        The variance of the speed over the square of its mean, dimensionless, a
        scalar. It is never negative, and zero where the speed is the same at every
        point, so that the parameter is the arc length times a constant. A curve
        whose speed is zero at every point, which is a single point, gives ``nan``.
        The speed is not differentiable where it is zero: at a point of the grid at
        which it is, its derivative is taken as zero.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    With :math:`v = |\mathbf{r}'|` the speed, a prime for the derivative with respect
    to the curve parameter :math:`\varphi`, and :math:`\bar v` the mean of the speed
    over the parameter, the result is

    .. math::

        \sigma^2 = \frac{1}{\bar v^2} \, \frac{1}{2 \pi} \int_0^{2 \pi}
            (v - \bar v)^2 \, d\varphi
        \approx \frac{1}{\bar v^2} \, \frac{1}{N} \sum_{j=0}^{N-1} (v_j - \bar v)^2,
        \qquad \bar v \approx \frac{1}{N} \sum_{j=0}^{N-1} v_j,

    with :math:`v_j` the speed at the point :math:`2 \pi j / N`. The mean speed is
    `curve_length` over :math:`2 \pi`, and both sums converge as that of
    `curve_length` does.

    A curve keeps its shape when its parameter is replaced by a function of itself,
    so that an optimization of the coefficients has directions along which the curve
    does not change. The variance of the incremental arc length :math:`|\Gamma'|`,
    which is the speed, is what [1]_ names to take them away. The result here is that
    variance over the square of the mean speed, so that it does not change with the
    size of the curve. Section 9.10 of ``docs/validation.md`` says how it compares
    with what [1]_ and SIMSOPT then take.

    References
    ----------
    .. [1] F. Wechsung, M. Landreman, A. Giuliani, A. Cerfon and G. Stadler, "Precise
       stellarator quasi-symmetry can be achieved with electromagnetic coils", PNAS
       119, e2202084119 (2022), DOI 10.1073/pnas.2202084119, Supporting Information,
       the paragraph before Eq. [4].

    Examples
    --------
    A circle traced at a constant speed, and an ellipse of semi-axes 2 m and 1 m,
    whose parameter runs faster along its long sides:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> print(f"{float(bforge.curve_speed_variance(circle, 8)):.4f}")
    0.0000
    >>> ellipse = [[0, 0, 0], [0, 1, 0], [2, 0, 0]]
    >>> print(f"{float(bforge.curve_speed_variance(ellipse, 64)):.4f}")
    0.0515
    """
    speed = _norm(_curve_derivative(curve_coefficients, point_count, 1))
    mean_speed = jnp.mean(speed)
    return guarded(
        lambda speeds, mean: jnp.mean((speeds - mean) ** 2) / mean**2,
        mean_speed > 0.0,
        speed,
        mean_speed,
        otherwise=jnp.nan,
    )


def _curve_derivative(
    curve_coefficients: ArrayLike, point_count: int, derivative_order: int
) -> Array:
    """Differentiate the Fourier series of a curve with respect to its parameter.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``, in the row
        order of `curve_position`.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.
    derivative_order : int
        How many times to differentiate. Zero gives the position.

    Returns
    -------
    Array
        The derivative at each point, in m, of shape ``(N, 3)``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.
    """
    coefficients = as_vectors(curve_coefficients, "curve_coefficients")
    return _harmonic_basis(coefficients.shape[0], point_count, derivative_order) @ coefficients


def _curve_derivative_rounding(
    coefficients: Array, point_count: int, derivative_order: int
) -> Array:
    """Bound of the rounding error of a derivative of the Fourier series of a curve.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.
    derivative_order : int
        How many times the series is differentiated. Zero is the position.

    Returns
    -------
    Array
        A bound of the length of the error of `_curve_derivative` at each point, in m
        and of shape ``(N,)``, to first order in the unit of rounding, with a
        derivative of zero. A coordinate is a sum of ``M`` products of a term of the
        basis, which is right to `_BASIS_ROUNDING` units, with a coefficient, and a sum
        of ``M`` products to ``M`` units of the sum of their magnitudes. The bound is
        ``M + 6`` units of the length of the vector of those sums.
    """
    basis = _harmonic_basis(coefficients.shape[0], point_count, derivative_order)
    magnitude = jnp.abs(basis) @ jnp.abs(stop_gradient(coefficients))
    unit_count = coefficients.shape[0] + _BASIS_ROUNDING
    bound: Array = unit_count * _ROUNDING_UNIT * jnp.linalg.norm(magnitude, axis=-1)
    return bound


def _cross_product_rounding(
    first_length: Array, first_rounding: Array, second_length: Array, second_rounding: Array
) -> Array:
    """Bound of the rounding error of the cross product of two vectors.

    Parameters
    ----------
    first_length : Array
        Length of the first vector, in its units, of any shape.
    first_rounding : Array
        Bound of the length of the error of the first vector, in its units.
    second_length : Array
        Length of the second vector, in its units.
    second_rounding : Array
        Bound of the length of the error of the second vector, in its units.

    Returns
    -------
    Array
        A bound of the length of the error of the cross product, in the product of the
        two units and with the broadcast shape of the arguments, to first order: the
        error of each vector times the length of the other, and
        `_CROSS_PRODUCT_ROUNDING` units of rounding of the product of the two lengths.
    """
    return (
        first_rounding * second_length
        + first_length * second_rounding
        + _CROSS_PRODUCT_ROUNDING * _ROUNDING_UNIT * first_length * second_length
    )


def _harmonic_basis(row_count: int, point_count: int, derivative_order: int) -> Array:
    """Evaluate a derivative of each term of a Fourier series on the uniform grid.

    The result depends on three numbers and on the precision that JAX computes in. It
    is computed once for each of these, outside any program that JAX traces, and kept: a
    traced program takes it as a constant, and does not hold the steps that make it.

    Parameters
    ----------
    row_count : int
        Number ``M`` of terms, in the row order of `curve_position`: the constant,
        then the sine and the cosine of each order in turn.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.
    derivative_order : int
        How many times to differentiate. Zero gives the terms themselves.

    Returns
    -------
    Array
        The derivative of each term at each point, dimensionless, of shape ``(N, M)``.
    """
    # `bforge` turns 64 bits on, and a caller can turn them off again for a while. A
    # result that was built then must not be the one that is kept for 64 bits.
    return _kept_harmonic_basis(
        _plain_number(row_count),
        _plain_number(point_count),
        _plain_number(derivative_order),
        jax.dtypes.canonicalize_dtype(jnp.float64),
    )


def _plain_number(number: int) -> int:
    """Take a number out of an array without dimensions, which cannot be looked up.

    Parameters
    ----------
    number : int
        A number, as it stands or as an array without dimensions of NumPy or of JAX.

    Returns
    -------
    int
        The number as Python has it. Anything else is returned as it is.
    """
    return np.asarray(number).item() if np.ndim(number) == 0 else number


# A number is looked up with its type, so that `True` is not taken for 1.
@functools.lru_cache(maxsize=_KEPT_BASIS_COUNT, typed=True)
def _kept_harmonic_basis(
    row_count: int, point_count: int, derivative_order: int, float_type: np.dtype[np.floating]
) -> Array:
    """Build the result of `_harmonic_basis`, once for each of its arguments.

    Parameters
    ----------
    row_count : int
        Number ``M`` of terms of the series.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.
    derivative_order : int
        How many times each term is differentiated.
    float_type : numpy.dtype
        The type of the result: that of 64 bits, or of 32 where JAX computes in those.

    Returns
    -------
    Array
        The derivative of each term at each point, dimensionless, of shape ``(N, M)``.
    """
    with jax.ensure_compile_time_eval():
        row = jnp.arange(row_count)
        harmonic = (row + 1) // 2
        grid_size = max(point_count, 1)
        point = jnp.arange(max(point_count, 0))
        # The phase of each harmonic at each point is counted in whole numbers, as
        # `phase_count` quarter turns over `grid_size`, and split into the nearest
        # whole quarter turn and a remainder of at most an eighth of a turn. Only the
        # remainder becomes an angle, so a high order loses no accuracy and a harmonic
        # is exactly zero where it should be.
        phase_count = (4 * harmonic[None, :] * point[:, None]) % (4 * grid_size)
        nearest_quarter_turn = (2 * phase_count + grid_size) // (2 * grid_size)
        remainder_angle = (
            0.5 * jnp.pi * (phase_count - nearest_quarter_turn * grid_size) / grid_size
        )
        # A sine is a cosine a quarter turn behind, and each differentiation multiplies
        # a harmonic by its order and advances it by a quarter turn.
        quarter_turns = (nearest_quarter_turn + derivative_order - row[None, :] % 2) % 4
        magnitude = jnp.where(
            quarter_turns % 2 == 0, jnp.cos(remainder_angle), jnp.sin(remainder_angle)
        )
        shifted_cosine = jnp.where(
            (quarter_turns == 1) | (quarter_turns == 2), -magnitude, magnitude
        )
        amplitude = jnp.asarray(harmonic, dtype=float_type) ** derivative_order
        return amplitude[None, :] * shifted_cosine


def _norm(vectors: Array) -> Array:
    """Euclidean norm of each vector.

    Parameters
    ----------
    vectors : Array
        Vectors of shape ``(..., 3)``, in any units.

    Returns
    -------
    Array
        The norm of each vector, in the units of ``vectors``, of shape ``(...)``. The
        norm of a zero vector is not differentiable, and its derivative is zero.
    """
    is_regular = jnp.any(vectors != 0.0, axis=-1, keepdims=True) & jnp.all(
        jnp.isfinite(vectors), axis=-1, keepdims=True
    )
    # Elsewhere the norm is zero, inf or nan, and so is the sum of the magnitudes.
    norm = guarded(
        lambda regular: jnp.linalg.norm(regular, axis=-1, keepdims=True),
        is_regular,
        vectors,
        otherwise=jnp.sum(jnp.abs(stop_gradient(vectors)), axis=-1, keepdims=True),
    )
    return norm[..., 0]


def _unit_vectors(vectors: Array) -> Array:
    """Each vector over its norm.

    Parameters
    ----------
    vectors : Array
        Vectors of shape ``(..., 3)``, in any units.

    Returns
    -------
    Array
        The unit vector along each vector, dimensionless, of shape ``(..., 3)``. A
        zero vector gives ``nan`` with a derivative of zero.
    """
    norm = _norm(vectors)[..., None]
    return guarded(jnp.divide, norm > 0.0, vectors, norm, otherwise=jnp.nan)
