"""Magnetic field of a coil on its own centre line, and the force per length on a coil."""

import math
from functools import partial

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._guard import all_positive, guarded
from bforge._validation import as_counted_or_uniform_vectors, as_vectors
from bforge.constants import MU_0
from bforge.curve import _curve_derivative, _norm, curve_tangent

# The squared distance between two points of the centre line of a conductor with a
# circular cross-section is regularized by this number times its squared radius.
_CIRCULAR_REGULARIZATION = math.exp(-0.5)


def curve_self_magnetic_field(
    curve_coefficients: ArrayLike,
    point_count: int,
    coil_current: ArrayLike,
    conductor_radius: ArrayLike,
) -> Array:
    r"""Magnetic field of a coil with a circular cross-section on its own centre line.

    The coil carries a uniform current density over a circular cross-section, along
    a centre line given by Fourier coefficients. The result is the part of its own
    field that exerts a net force on each cross-section.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. They are both
        the points at which the field is given and the points over which the
        integral along the coil is summed. A value below 1 gives no points. It must
        be a Python integer and not a traced value when the function is compiled.
    coil_current : ArrayLike
        Current in the coil, in A, a scalar, flowing in the direction of increasing
        curve parameter. A negative value reverses the field.
    conductor_radius : ArrayLike
        Radius of the circular cross-section of the conductor, in m, a scalar. The
        model holds where it is small compared with the radius of curvature of the
        centre line. Zero or a negative value gives ``nan``.

    Returns
    -------
    Array
        The regularized magnetic field at each point, in T, of shape ``(N, 3)``. If
        the derivative of the position is zero at a point, the field is ``nan``
        there.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    The field of a filament diverges on the filament. For a conductor of radius
    :math:`a` with a uniform current density, the average over the cross-section
    that enters the force is, to first order in :math:`a` over the scale of the
    centre line, the regularized Biot-Savart integral [1]_

    .. math::

        \mathbf{B}_\mathrm{reg}(\varphi) = \frac{\mu_0 I}{4 \pi} \int_0^{2 \pi}
        \frac{\tilde{\mathbf{r}}' \times (\mathbf{r} - \tilde{\mathbf{r}})}
        {\left( |\mathbf{r} - \tilde{\mathbf{r}}|^2 + a^2 / \sqrt{e} \right)^{3/2}}
        \, d\tilde\varphi,

    with :math:`\mathbf{r}` the centre line at the parameter :math:`\varphi`, a
    tilde for the same at :math:`\tilde\varphi`, and a prime for the derivative
    with respect to the parameter. Its integrand has a peak of width
    :math:`a / |\mathbf{r}'|` around :math:`\tilde\varphi = \varphi`. A term with
    the same peak, whose integral is known, is therefore subtracted from the
    integrand and its integral added back, which is Eq. (26) of [1]_:

    .. math::

        \mathbf{B}_\mathrm{reg} = \frac{\mu_0 I}{4 \pi} \left[ \int_0^{2 \pi} \left(
        \frac{\tilde{\mathbf{r}}' \times (\mathbf{r} - \tilde{\mathbf{r}})}
        {\left( |\mathbf{r} - \tilde{\mathbf{r}}|^2 + a^2 / \sqrt{e} \right)^{3/2}}
        - \frac{\kappa \mathbf{e}_3 \, (1 - \cos \Delta\varphi)}
        {2^{3/2} \left( 1 - \cos \Delta\varphi
        + a^2 / (2 |\mathbf{r}'|^2 \sqrt{e}) \right)^{3/2}} \right) d\tilde\varphi
        + \kappa \mathbf{e}_3 \left( \ln \frac{8 |\mathbf{r}'|}{a} - \frac{3}{4}
        \right) \right],

    with :math:`\Delta\varphi = \varphi - \tilde\varphi`, :math:`\kappa` the
    curvature and :math:`\mathbf{e}_3` the binormal at :math:`\varphi`. Their
    product is computed as :math:`\kappa \mathbf{e}_3 = \mathbf{r}' \times
    \mathbf{r}'' / |\mathbf{r}'|^3`, from Eqs. (1) and (3a) of [1]_, which is zero
    and differentiable where the curve is straight and the binormal undefined.

    The integral is summed over the uniform grid. What is left of the integrand
    after the subtraction still varies over the width of the peak, with a small
    amplitude. Until the grid resolves that width, the error of the sum falls about
    as :math:`N^{-2}`, and geometrically after that. Section 9.7 of
    ``docs/validation.md`` gives its size.

    With respect to the curve, reverse-mode differentiation of the result loses digits
    where the conductor is thin against the coil, and forward mode does not.
    :ref:`The validation record <validation-reverse-mode-of-a-thin-conductor>` has the
    sizes.

    The last term is the integral of the subtracted term in the limit of a small
    conductor, Eq. (25) of [1]_, so this result differs from the first integral by
    the order of :math:`(a / |\mathbf{r}'|)^2 \ln(|\mathbf{r}'| / a)`, which the model
    neglects in any case. On a circle of radius :math:`R` the integrand vanishes and the
    field is :math:`\mu_0 I / (4 \pi R) \, (\ln(8 R / a) - 3/4)` along the axis of the
    circle.

    The current density of a superconducting coil is not uniform, which changes the
    constant beside the logarithm.

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eqs. (17) and (24) to (26).

    Examples
    --------
    A circular coil of radius 2 m and conductor radius 0.1 m with 1 MA:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> magnetic_field = bforge.curve_self_magnetic_field(circle, 8, 1.0e6, 0.1)
    >>> print(f"{float(magnetic_field[0, 2]):.4f}")
    0.2163
    """
    regularization_length = math.sqrt(_CIRCULAR_REGULARIZATION) * jnp.asarray(
        conductor_radius, dtype=jnp.float64
    )
    return _regularized_magnetic_field(
        curve_coefficients, point_count, coil_current, regularization_length
    )


def _regularized_magnetic_field(
    curve_coefficients: ArrayLike,
    point_count: int,
    coil_current: ArrayLike,
    regularization_length: Array,
) -> Array:
    r"""Regularized Biot-Savart integral of a coil on its own centre line.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`.
    coil_current : ArrayLike
        Current in the coil, in A, a scalar.
    regularization_length : Array
        Length :math:`\lambda` whose square is added to the squared distance between
        two points of the centre line, in m, a scalar. It is
        :math:`a e^{-1/4}` for a circular cross-section of radius :math:`a` [1]_ and
        :math:`\sqrt{\delta a b}` for a rectangular one of sides :math:`a` and
        :math:`b` [2]_. Zero or a negative value gives ``nan``.

    Returns
    -------
    Array
        The regularized magnetic field at each point, in T, of shape ``(N, 3)``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    Eq. (26) of [1]_ and Eq. (23) of [2]_ are the same expression in
    :math:`\lambda`:

    .. math::

        \mathbf{B}_\mathrm{reg} = \frac{\mu_0 I}{4 \pi} \left[ \int_0^{2 \pi} \left(
        \frac{\tilde{\mathbf{r}}' \times (\mathbf{r} - \tilde{\mathbf{r}})}
        {\left( |\mathbf{r} - \tilde{\mathbf{r}}|^2 + \lambda^2 \right)^{3/2}}
        - \frac{\kappa \mathbf{e}_3 \, (1 - \cos \Delta\varphi)}
        {2^{3/2} \left( 1 - \cos \Delta\varphi
        + \lambda^2 / (2 |\mathbf{r}'|^2) \right)^{3/2}} \right) d\tilde\varphi
        + \kappa \mathbf{e}_3 \left( \ln \frac{8 |\mathbf{r}'|}{\lambda} - 1
        \right) \right].

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eq. (26).
    .. [2] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eq. (23).
    """
    # A length that is not above zero gives nan, through a logarithm and quotients whose
    # derivatives are not finite. The field is then given as it comes out, and passes no
    # derivative on to the curve, the current or the length.
    return guarded(
        partial(_regularized_field_of_a_length, point_count=point_count),
        all_positive(regularization_length),
        as_vectors(curve_coefficients, "curve_coefficients"),
        coil_current,
        regularization_length,
        hold=True,
    )


def _regularized_field_of_a_length(
    coefficients: Array, current: Array, regularization_length: Array, point_count: int
) -> Array:
    """Evaluate `_regularized_magnetic_field` for a regularization length above zero.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    current : Array
        Current in the coil, in A, a scalar.
    regularization_length : Array
        The length of `_regularized_magnetic_field`, in m, a scalar.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`.

    Returns
    -------
    Array
        The regularized magnetic field at each point, in T, of shape ``(N, 3)``. A
        length of zero or below gives ``nan`` with derivatives that are not finite.
    """
    position = _curve_derivative(coefficients, point_count, 0)
    velocity = _curve_derivative(coefficients, point_count, 1)
    acceleration = _curve_derivative(coefficients, point_count, 2)
    regularization = regularization_length**2
    speed = _norm(velocity)[:, None]

    # The first axis runs over the field points and the second over the source points.
    separation = position[:, None, :] - position[None, :, :]
    squared_distance = jnp.sum(separation**2, axis=-1) + regularization
    kernel = jnp.cross(velocity[None, :, :], separation) / squared_distance[:, :, None] ** 1.5

    grid_size = max(point_count, 1)
    point = jnp.arange(max(point_count, 0))
    one_minus_cosine = 2.0 * jnp.sin(jnp.pi * (point[:, None] - point[None, :]) / grid_size) ** 2

    def _field_where_the_curve_moves(moving_speed: Array, turning: Array) -> Array:
        """Regularized field at the points whose speed is not zero, in T."""
        curvature_binormal = turning / moving_speed**3
        peak_width_squared = regularization / (2.0 * moving_speed**2)
        peak = one_minus_cosine / (2.0**1.5 * (one_minus_cosine + peak_width_squared) ** 1.5)
        subtracted_kernel = curvature_binormal[:, None, :] * peak[:, :, None]
        smooth_integral = 2.0 * jnp.pi / grid_size * jnp.sum(kernel - subtracted_kernel, axis=1)
        peak_integral = curvature_binormal * (
            jnp.log(8.0 * moving_speed / regularization_length) - 1.0
        )
        return MU_0 * current / (4.0 * jnp.pi) * (smooth_integral + peak_integral)

    # At a point where the speed is zero the terms of that point divide by it.
    return guarded(
        _field_where_the_curve_moves,
        speed > 0.0,
        speed,
        jnp.cross(velocity, acceleration),
        otherwise=jnp.nan,
    )


def curve_force_per_length(
    curve_coefficients: ArrayLike,
    point_count: int,
    coil_current: ArrayLike,
    magnetic_field: ArrayLike,
) -> Array:
    r"""Force per length on a coil in a magnetic field given on its centre line.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. A value below 1
        gives no points. It must be a Python integer and not a traced value when the
        function is compiled.
    coil_current : ArrayLike
        Current in the coil, in A, a scalar, flowing in the direction of increasing
        curve parameter. A negative value reverses the force.
    magnetic_field : ArrayLike
        Magnetic field at each of the points, in T, of shape ``(N, 3)``. One vector,
        of shape ``(1, 3)``, is a uniform field.

    Returns
    -------
    Array
        The force per length of coil at each point, in N/m, of shape ``(N, 3)``. A
        point at which the field is ``nan``, or at which the derivative of the
        position is zero, gets ``nan``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if
        ``magnetic_field`` has neither the shape ``(N, 3)`` nor the shape ``(1, 3)``.

    Notes
    -----
    The force per length on a thin conductor that carries the current :math:`I`
    along the tangent :math:`\mathbf{e}_1` is [1]_

    .. math::

        \frac{d\mathbf{F}}{d\ell} = I \, \mathbf{e}_1 \times \mathbf{B}.

    For the force that other coils exert, the field is theirs at the points of this
    coil: `filament_magnetic_field` at `curve_position`, from the
    `curve_filament_vertices` of each of them. Their field varies little across the
    conductor, so its value on the centre line is enough. For the force that the
    coil exerts on itself, the field is `curve_self_magnetic_field`, and
    `curve_self_force_per_length` is the result. The fields add, and so do the
    forces.

    This is a force per length of coil. Its integral along the coil weights each
    point by the derivative of the arc length with respect to the curve parameter.

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eqs. (7) and (21).

    Examples
    --------
    A counter-clockwise circular coil with 1 kA in a field of 2 T along its axis is
    pushed outward:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> force = bforge.curve_force_per_length(circle, 4, 1.0e3, [[0, 0, 2]])
    >>> [float(component) for component in force[0]]
    [2000.0, 0.0, 0.0]
    """
    field = as_counted_or_uniform_vectors(magnetic_field, max(point_count, 0), "magnetic_field")
    tangent = curve_tangent(curve_coefficients, point_count)
    current = jnp.asarray(coil_current, dtype=jnp.float64)
    # A product with a tangent or a field that is not finite has a derivative that is not.
    is_finite = jnp.all(jnp.isfinite(tangent) & jnp.isfinite(field), axis=-1, keepdims=True)
    return guarded(
        lambda direction, field_at_point: current * jnp.cross(direction, field_at_point),
        is_finite,
        tangent,
        field,
    )


def curve_self_force_per_length(
    curve_coefficients: ArrayLike,
    point_count: int,
    coil_current: ArrayLike,
    conductor_radius: ArrayLike,
) -> Array:
    r"""Force per length that a coil with a circular cross-section exerts on itself.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. They are both
        the points at which the force is given and the points over which the
        integral along the coil is summed. A value below 1 gives no points. It must
        be a Python integer and not a traced value when the function is compiled.
    coil_current : ArrayLike
        Current in the coil, in A, a scalar. The force is the same for either
        direction of the current.
    conductor_radius : ArrayLike
        Radius of the circular cross-section of the conductor, in m, a scalar. The
        model holds where it is small compared with the radius of curvature of the
        centre line. Zero or a negative value gives ``nan``.

    Returns
    -------
    Array
        The force per length of coil at each point, in N/m, of shape ``(N, 3)``. If
        the derivative of the position is zero at a point, the force is ``nan``
        there.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``.

    Notes
    -----
    The force per length is that of a filament in the regularized field
    :math:`\mathbf{B}_\mathrm{reg}` of `curve_self_magnetic_field` [1]_:

    .. math::

        \frac{d\mathbf{F}}{d\ell} = I \, \mathbf{e}_1 \times \mathbf{B}_\mathrm{reg},

    with :math:`\mathbf{e}_1` the tangent. It holds to first order in the conductor
    radius over the scale of the centre line. On a circle of radius :math:`R` it is
    the hoop force :math:`\mu_0 I^2 / (4 \pi R) \, (\ln(8 R / a) - 3/4)`, directed
    outward, Eq. (9) of [1]_.

    A coil exerts no net force on itself. The sum of this result along the coil is
    zero only to the order of :math:`(a / |\mathbf{r}'|)^2 \ln(|\mathbf{r}'| / a)`, for
    the reason given in `curve_self_magnetic_field`. As for that field, reverse-mode
    differentiation with respect to the curve loses digits where the conductor is thin
    against the coil, by what
    :ref:`the validation record <validation-reverse-mode-of-a-thin-conductor>` has.

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eqs. (9) and (21).

    Examples
    --------
    The hoop force on a circular coil of radius 2 m and conductor radius 0.1 m with
    1 MA, which points outward:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> force = bforge.curve_self_force_per_length(circle, 8, 1.0e6, 0.1)
    >>> print(f"{float(force[0, 0]):.0f}")
    216259
    """
    self_field = curve_self_magnetic_field(
        curve_coefficients, point_count, coil_current, conductor_radius
    )
    return curve_force_per_length(curve_coefficients, point_count, coil_current, self_field)
