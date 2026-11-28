"""Inductance matrix of a set of coils, and the magnetic energy that the set stores."""

import math

import jax
import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._elliptic import bulirsch_cel_tail
from bforge._validation import as_scalar_set, as_square_matrix, as_vector_sets
from bforge.coil_force import _CIRCULAR_REGULARIZATION
from bforge.constants import MU_0
from bforge.curve import _curve_derivative
from bforge.winding_pack import _regularization_length


def curve_inductance_matrix(
    coil_set_coefficients: ArrayLike, point_count: int, conductor_radius: ArrayLike
) -> Array:
    r"""Inductance matrix of a set of coils with circular cross-sections.

    Each coil carries a uniform current density over a circular cross-section, along
    a centre line given by Fourier coefficients. The diagonal of the matrix holds the
    self-inductance of each coil, and the rest of it the mutual inductance of each
    pair of coils.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, over which every
        integral along a coil is summed. A value below 1 gives ``nan``. It must be a
        Python integer and not a traced value when the function is compiled.
    conductor_radius : ArrayLike
        Radius of the circular cross-section of every conductor, in m, a scalar. The
        model holds where it is small compared with the radius of curvature of the
        centre lines. Zero or a negative value gives ``nan`` on the diagonal.

    Returns
    -------
    Array
        The inductance matrix, in H, of shape ``(C, C)``. It is symmetric. A mutual
        inductance is positive where the current of one coil, flowing in the
        direction of increasing curve parameter, sends through the other coil a flux
        of the sense of that coil's own. Two coils whose centre lines meet at a point
        of the grid have ``inf`` or ``nan`` as their mutual inductance.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``.

    Notes
    -----
    The mutual inductance of two thin coils is the double integral along their
    centre lines :math:`\mathbf{r}_i` and :math:`\mathbf{r}_j`, Eq. (5) of [2]_,

    .. math::

        M_{ij} = \frac{\mu_0}{4 \pi} \int_0^{2 \pi} \int_0^{2 \pi}
        \frac{\mathbf{r}_i'(\varphi) \cdot \mathbf{r}_j'(\tilde\varphi)}
        {|\mathbf{r}_i(\varphi) - \mathbf{r}_j(\tilde\varphi)|}
        \, d\varphi \, d\tilde\varphi,

    with a prime for the derivative with respect to the curve parameter. It does not
    depend on the cross-sections, to first order in their size over the distance
    between the coils. The same integral over one coil diverges. For a conductor of
    radius :math:`a` with a uniform current density, the self-inductance is, to first
    order in :math:`a` over the scale of the centre line, Eq. (10) of [1]_,

    .. math::

        L = \frac{\mu_0}{4 \pi} \int_0^{2 \pi} \int_0^{2 \pi}
        \frac{\mathbf{r}' \cdot \tilde{\mathbf{r}}'}
        {\sqrt{|\mathbf{r} - \tilde{\mathbf{r}}|^2 + a^2 / \sqrt{e}}}
        \, d\varphi \, d\tilde\varphi,

    with a tilde for the centre line at :math:`\tilde\varphi`. It includes the energy
    of the field inside the conductor. On a circle of radius :math:`R` it is
    :math:`\mu_0 R \, (\ln(8 R / a) - 7/4)` for a thin conductor, Eq. (14) of [1]_.

    The integrand of the self-inductance has a peak of width :math:`a / |\mathbf{r}'|`
    around :math:`\tilde\varphi = \varphi`. As in Eq. (27) of [1]_, a term with the
    same peak is subtracted from it, whose integral over :math:`\tilde\varphi` is
    known, Eq. (63) of [2]_:

    .. math::

        \int_0^{2 \pi} \frac{|\mathbf{r}'|^2 \, d\tilde\varphi}
        {\sqrt{(2 - 2 \cos(\tilde\varphi - \varphi)) \, |\mathbf{r}'|^2 + \lambda^2}}
        = \frac{4 |\mathbf{r}'|^2}{\sqrt{4 |\mathbf{r}'|^2 + \lambda^2}} \,
        K\!\left( \frac{4 |\mathbf{r}'|^2}{4 |\mathbf{r}'|^2 + \lambda^2} \right),
        \qquad \lambda^2 = \frac{a^2}{\sqrt{e}},

    with :math:`K` the complete elliptic integral of the first kind, of the
    parameter. Eq. (27) of [1]_ adds back the limit of this integral for a thin
    conductor, :math:`2 |\mathbf{r}'| \ln(8 |\mathbf{r}'| / \lambda)`. This function
    adds back the integral itself, so its result converges to the double integral
    above as ``point_count`` grows, and not to a value that differs from it by the
    order of :math:`(a / |\mathbf{r}'|)^2`.

    Every integral is summed over the uniform grid. What is left of the integrand of
    the self-inductance after the subtraction has a corner at
    :math:`\tilde\varphi = \varphi`, rounded over the width of the peak. Until the
    grid resolves that width the error of the sum falls as :math:`N^{-2}`, and
    geometrically after that. With :math:`a / |\mathbf{r}'|` near 0.03 it is about
    1e-4 of the self-inductance with 64 points and about 1e-5 with 128.

    The sum for a mutual inductance converges geometrically, at a rate set by the
    smallest distance between the two coils. With points whose spacing along the
    coils equals that distance its error is of the order of 1e-3 of the mutual
    inductance, and of 1e-6 with half that spacing. Coils that are close, as the
    turns of a solenoid are, therefore need more points than the same coils apart.

    A coil is one conductor here. For a coil wound of :math:`n` turns in series, the
    matrix relates the flux through the coil to the current summed over its turns.
    The inductance that its circuit sees is :math:`n^2` times the entry.

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eqs. (10), (14) and (27).
    .. [2] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (5) and
       (63).

    Examples
    --------
    Two coaxial circular coils of radius 2 m, 1 m apart, with conductors of radius
    0.1 m:

    >>> import bforge
    >>> coil_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 1], [0, 2, 0], [2, 0, 0]]]
    >>> inductance_matrix = bforge.curve_inductance_matrix(coil_set, 64, 0.1)
    >>> print(f"{float(inductance_matrix[0, 0]):.3e} {float(inductance_matrix[0, 1]):.3e}")
    8.361e-06 2.225e-06
    """
    regularization_length = math.sqrt(_CIRCULAR_REGULARIZATION) * jnp.asarray(
        conductor_radius, dtype=jnp.float64
    )
    return _regularized_inductance_matrix(coil_set_coefficients, point_count, regularization_length)


def winding_pack_inductance_matrix(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
) -> Array:
    r"""Inductance matrix of a set of coils with rectangular cross-sections.

    Each coil carries a uniform current density over a rectangular cross-section,
    along a centre line given by Fourier coefficients. The diagonal of the matrix
    holds the self-inductance of each coil, and the rest of it the mutual inductance
    of each pair of coils.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, over which every
        integral along a coil is summed. A value below 1 gives ``nan``. It must be a
        Python integer and not a traced value when the function is compiled.
    winding_pack_width : ArrayLike
        Length of one side of the rectangular cross-section of every conductor, in m,
        a scalar. The model holds where both sides are small compared with the radius
        of curvature of the centre lines. Zero or a negative value gives ``nan`` on
        the diagonal.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the other side, dimensionless, a
        scalar. Zero or a negative value gives ``nan`` on the diagonal.

    Returns
    -------
    Array
        The inductance matrix, in H, of shape ``(C, C)``, with the signs and the
        singular cases of `curve_inductance_matrix`.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``.

    Notes
    -----
    For a conductor with sides :math:`a` and :math:`b` and a uniform current density,
    the self-inductance is, to first order in the sides over the scale of the centre
    line, Eq. (11) of [1]_,

    .. math::

        L = \frac{\mu_0}{4 \pi} \int_0^{2 \pi} \int_0^{2 \pi}
        \frac{\mathbf{r}' \cdot \tilde{\mathbf{r}}'}
        {\sqrt{|\mathbf{r} - \tilde{\mathbf{r}}|^2 + \delta a b}}
        \, d\varphi \, d\tilde\varphi,

    with :math:`\delta` of Eqs. (12) and (13) of [1]_, which
    `winding_pack_self_magnetic_field` gives. It is the expression of
    `curve_inductance_matrix` with :math:`\delta a b` in the place of
    :math:`a^2 / \sqrt{e}`, and is evaluated in the same way. What is said there of
    the mutual inductances, of the sums over the uniform grid and of a coil wound of
    several turns holds here.

    The inductance does not depend on the orientation of the rectangle about the
    tangent, and is the same when the two sides are exchanged. On a circle of radius
    :math:`R` it is :math:`\mu_0 R \, (\ln(8 R / \sqrt{a b}) + 1/12 - k/2)` for a
    small cross-section, Eq. (92) of [1]_, with :math:`k` of its Eq. (13).

    References
    ----------
    .. [1] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (5),
       (11) to (13), (63) and (92).

    Examples
    --------
    Two coaxial circular coils of radius 2 m, 1 m apart, with square winding packs of
    side 0.1 m:

    >>> import bforge
    >>> coil_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 1], [0, 2, 0], [2, 0, 0]]]
    >>> inductance_matrix = bforge.winding_pack_inductance_matrix(coil_set, 64, 0.1, 1.0)
    >>> print(f"{float(inductance_matrix[0, 0]):.3e} {float(inductance_matrix[0, 1]):.3e}")
    9.754e-06 2.225e-06
    """
    regularization_length = _regularization_length(winding_pack_width, winding_pack_ratio)
    return _regularized_inductance_matrix(coil_set_coefficients, point_count, regularization_length)


def coil_set_magnetic_energy(inductance_matrix: ArrayLike, coil_currents: ArrayLike) -> Array:
    r"""Magnetic energy stored in a set of coils that carry given currents.

    Parameters
    ----------
    inductance_matrix : ArrayLike
        Inductance matrix of the coil set, in H, of shape ``(C, C)``, such as
        `curve_inductance_matrix` gives.
    coil_currents : ArrayLike
        Current in each coil, in A, of shape ``(C,)``, each flowing in the direction
        of increasing curve parameter of its coil where it is positive.

    Returns
    -------
    Array
        The energy of the magnetic field of the coil set, in J, a scalar. It is
        positive for the inductance matrix of a coil set, whatever the signs of the
        currents, and zero for no coils.

    Raises
    ------
    ValueError
        If ``inductance_matrix`` does not have shape ``(C, C)``, or ``coil_currents``
        does not have shape ``(C,)`` for the same number of coils ``C``. One current
        is not repeated for every coil.

    Notes
    -----
    With :math:`L_{ij}` the inductance matrix, whose diagonal holds the
    self-inductances :math:`L_i` and whose other entries the mutual inductances
    :math:`M_{ij}`, the energy is [1]_

    .. math::

        W = \frac{1}{2} \sum_i \sum_j L_{ij} I_i I_j
          = \frac{1}{2} \sum_i L_i I_i^2 + \sum_i \sum_{j > i} M_{ij} I_i I_j.

    With the same current :math:`I` in every coil this is :math:`L I^2 / 2`, with
    :math:`L` the sum of all entries of the matrix, which is the
    ``coil_set_inductance`` of `stored_magnetic_energy`.

    The derivative of the energy with respect to the current of a coil is the flux
    through that coil.

    References
    ----------
    .. [1] J. D. Jackson, "Classical Electrodynamics", 3rd ed., Wiley (1999),
       Eq. (5.152).

    Examples
    --------
    Two coils of 2 H and 3 H with a mutual inductance of 0.5 H, with 10 A and -4 A:

    >>> import bforge
    >>> float(bforge.coil_set_magnetic_energy([[2.0, 0.5], [0.5, 3.0]], [10.0, -4.0]))
    104.0
    """
    matrix = as_square_matrix(inductance_matrix, "inductance_matrix")
    currents = as_scalar_set(coil_currents, matrix.shape[0], "coil_currents")
    return 0.5 * jnp.einsum("i,ij,j->", currents, matrix, currents)


def _regularized_inductance_matrix(
    coil_set_coefficients: ArrayLike, point_count: int, regularization_length: Array
) -> Array:
    r"""Inductance matrix of a coil set whose self-inductances are regularized.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each
        coil.
    regularization_length : Array
        Length :math:`\lambda` whose square is added to the squared distance between
        two points of the same centre line, in m, a scalar. It is :math:`a e^{-1/4}`
        for a circular cross-section of radius :math:`a` and
        :math:`\sqrt{\delta a b}` for a rectangular one of sides :math:`a` and
        :math:`b`. Zero or a negative value gives ``nan`` on the diagonal.

    Returns
    -------
    Array
        The inductance matrix, in H, of shape ``(C, C)``.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``.

    Notes
    -----
    Each double integral over the curve parameters is :math:`4 \pi^2` times the mean
    of its integrand over the grid. On the diagonal the integrand is that of
    Eq. (10) of arXiv:2310.09313 less the term with the same peak, and the integral
    of that term, Eq. (63) of arXiv:2310.12087, is added back.
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    position: Array = jax.vmap(lambda curve: _curve_derivative(curve, point_count, 0))(coefficients)
    velocity: Array = jax.vmap(lambda curve: _curve_derivative(curve, point_count, 1))(coefficients)
    squared_speed = jnp.sum(velocity**2, axis=-1)
    regularization = regularization_length**2
    coil = jnp.arange(coefficients.shape[0])

    grid_size = max(point_count, 1)
    point = jnp.arange(max(point_count, 0))
    same_point = point[:, None] == point[None, :]
    squared_chord = 4.0 * jnp.sin(jnp.pi * (point[:, None] - point[None, :]) / grid_size) ** 2

    def integrand_means(row: tuple[Array, Array, Array, Array]) -> Array:
        """Average the integrands of one row of the matrix over the grid.

        Parameters
        ----------
        row : tuple[Array, Array, Array, Array]
            The index of the coil of the row, the position and the velocity of its
            points, in m and of shape ``(N, 3)``, and their squared speed, in m^2 and
            of shape ``(N,)``.

        Returns
        -------
        Array
            The mean over the grid of the integrand of each entry of the row, in m,
            of shape ``(C,)``.
        """
        row_coil, row_position, row_velocity, row_squared_speed = row
        # The axes are the coil of the column, the point of the row and the point of
        # the column.
        same_coil = (coil == row_coil)[:, None, None]
        separation = row_position[None, :, None, :] - position[:, None, :, :]
        squared_distance = jnp.sum(separation**2, axis=-1) + jnp.where(
            same_coil, regularization, 0.0
        )
        alignment = jnp.sum(row_velocity[None, :, None, :] * velocity[:, None, :, :], axis=-1)
        integrand = alignment / jnp.sqrt(squared_distance)
        peak = row_squared_speed[:, None] / jnp.sqrt(
            squared_chord * row_squared_speed[:, None] + regularization
        )
        # Where the two points are one, the integrand and the peak are the same number,
        # which is large for a thin conductor. Their difference is set to zero there,
        # where rounding would leave a part of that number.
        smooth_integrand = jnp.where(
            same_coil, jnp.where(same_point, 0.0, integrand - peak), integrand
        )
        return jnp.mean(smooth_integrand, axis=(1, 2))

    # One row at a time, so that the memory needed grows as the number of coils and
    # not as its square.
    integral_mean: Array = jax.lax.map(integrand_means, (coil, position, velocity, squared_speed))

    # The integral of the peak over one curve parameter is 4 s^2 K(m) / d, with s the
    # speed, d^2 = 4 s^2 + lambda^2 and the complementary modulus lambda / d.
    far_distance = jnp.sqrt(4.0 * squared_speed + regularization)
    distance_sum = far_distance + regularization_length
    peak_integral = (
        4.0
        * squared_speed
        * bulirsch_cel_tail(
            distance_sum, far_distance * regularization_length, 2.0, 2.0 * distance_sum
        )
    )
    self_inductance_term = jnp.where(
        regularization_length > 0.0, 0.5 * MU_0 * jnp.mean(peak_integral, axis=1), jnp.nan
    )
    return MU_0 * jnp.pi * integral_mean + jnp.diag(self_inductance_term)
