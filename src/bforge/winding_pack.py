"""Winding packs with a rectangular cross-section: their frame, field and self-force."""

from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.lax import stop_gradient
from numpy.typing import ArrayLike

from bforge._guard import all_positive, guarded, guarded_formula
from bforge._validation import (
    as_counted_or_uniform_vectors,
    as_scalar_or_scalar_set,
    as_vectors,
)
from bforge.coil_force import _regularized_magnetic_field, curve_force_per_length
from bforge.constants import MU_0
from bforge.curve import (
    _ROUNDING_UNIT,
    _curve_derivative,
    _curve_derivative_rounding,
    _norm,
    _unit_vectors,
)

# Largest offset over half its side that is on the surface of the conductor. An offset
# computed from the sides, such as half the width over the ratio, can round to one unit
# above 1; the margin of four units also takes the rounding of the caller's arithmetic.
_SURFACE_FRACTION = 1.0 + 4.0 * float(np.finfo(np.float64).eps)


def winding_pack_normal(
    curve_coefficients: ArrayLike, point_count: int, winding_pack_rotation: ArrayLike
) -> Array:
    r"""Direction of the width of a winding pack, in the centroid frame.

    The winding pack is a rectangle in the plane perpendicular to the centre line of
    the coil. This is the direction of the side whose length is
    ``winding_pack_width``. With no rotation it points away from the centroid of the
    coil, which for a coil around a plasma is away from the plasma.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. A value below 1
        gives no points. It must be a Python integer and not a traced value when the
        function is compiled.
    winding_pack_rotation : ArrayLike
        Angle by which the winding pack is turned about the tangent from the
        centroid frame, in rad, a scalar or one value for each point, of shape
        ``(N,)``. A positive angle turns the normal towards minus the binormal.

    Returns
    -------
    Array
        The unit vector at each point, dimensionless, of shape ``(N, 3)``. It is
        perpendicular to the tangent. A point at which the tangent points straight
        at the centroid or away from it, or lies on it, gets ``nan``, and so does a
        point at which the derivative of the position is zero. The tangent counts as
        pointing straight at the centroid where the numerator of the normal of the
        Notes is no longer than the rounding error of the terms it comes from, which
        the Notes bound.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if
        ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``.

    Notes
    -----
    With :math:`\mathbf{t}` the tangent and :math:`\boldsymbol{\delta}` the vector
    from the centroid of the coil to the point, the centroid frame has the normal and
    the binormal of Eqs. (3.3) and (3.4) of [1]_,

    .. math::

        \mathbf{n} = \frac{\boldsymbol{\delta} - (\boldsymbol{\delta} \cdot
        \mathbf{t}) \, \mathbf{t}}{|\boldsymbol{\delta} - (\boldsymbol{\delta} \cdot
        \mathbf{t}) \, \mathbf{t}|}, \qquad \mathbf{b} = \mathbf{t} \times \mathbf{n},

    and the winding pack turned by the angle :math:`\alpha` has, Eq. (9) of [2]_,

    .. math::

        \mathbf{p} = \cos\alpha \, \mathbf{n} - \sin\alpha \, \mathbf{b}, \qquad
        \mathbf{q} = \sin\alpha \, \mathbf{n} + \cos\alpha \, \mathbf{b}.

    This function returns :math:`\mathbf{p}` and `winding_pack_binormal` returns
    :math:`\mathbf{q}`, so that :math:`\mathbf{t}, \mathbf{p}, \mathbf{q}` is
    right-handed. The centroid is the average of the position over the curve
    parameter, which is the constant term of the Fourier series, Eq. (3.1) of [1]_.

    The frame does not use the curvature of the centre line. Unlike the Frenet
    frame, whose normal is undefined where the centre line is straight and turns
    abruptly near such a point, it is defined and differentiable there. It is
    undefined where the tangent lies along the line from the centroid, which [1]_
    avoids in its calculations. Near such a point the frame turns fast along the
    coil, the faster the nearer the tangent comes to that line. Section 10 of
    ``docs/validation.md`` gives measured rates, and section 5.1 compares the frame
    with that of SIMSOPT.

    The numerator :math:`\boldsymbol{\delta} - (\boldsymbol{\delta} \cdot \mathbf{t})
    \, \mathbf{t}` is the difference of two vectors of the length of
    :math:`\boldsymbol{\delta}`, each rounded. With :math:`\epsilon` the machine
    epsilon, 2.2e-16, and :math:`\sigma_0` and :math:`\sigma_1` the lengths of the
    vectors whose coordinates are the sums of the magnitudes of the ``M`` terms of the
    series of the position and of its derivative, the frame is ``nan`` where

    .. math::

        |\boldsymbol{\delta} - (\boldsymbol{\delta} \cdot \mathbf{t}) \, \mathbf{t}|
        \le (M + 6)\, \epsilon \left( \sigma_0 + |\boldsymbol{\delta}|
        \frac{\sigma_1}{|\mathbf{r}'|} \right) + 8\, \epsilon\, |\boldsymbol{\delta}|.

    To first order that is the rounding error of the numerator: twice the error of
    :math:`\boldsymbol{\delta}`, which is :math:`(M + 6)\, \epsilon\, \sigma_0 / 2`
    for the sum of the series and half an epsilon of :math:`|\boldsymbol{\delta}|` for
    the difference from the centroid; :math:`2 |\boldsymbol{\delta}|` times the error
    of the tangent, which is that of the derivative over the speed and two epsilons
    for the norm and the division; and three epsilons of :math:`|\boldsymbol{\delta}|`
    for the scalar product, the product and the difference. A direction that is
    returned is therefore not made of rounding alone. A coil whose centre is far from
    the origin has a larger :math:`\sigma_0`, and loses its frame a little farther
    from the line.

    References
    ----------
    .. [1] L. Singh, T. G. Kruger, A. Bader, C. Zhu, S. R. Hudson and D. T. Anderson,
       "Optimization of finite-build stellarator coils", J. Plasma Phys. 86,
       905860404 (2020), DOI 10.1017/S0022377820000756, Eqs. (3.1) to (3.4).
    .. [2] N. McGreivy, S. R. Hudson and C. Zhu, "Optimized finite-build stellarator
       coils using automatic differentiation", arXiv:2009.00196 (2020), Eq. (9).

    Examples
    --------
    On a circle about the origin the normal points away from the axis:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> normal = bforge.winding_pack_normal(circle, 4, 0.0)
    >>> [float(component) for component in normal[0]]
    [1.0, 0.0, 0.0]
    """
    return _frame(curve_coefficients, point_count, winding_pack_rotation)[1]


def winding_pack_binormal(
    curve_coefficients: ArrayLike, point_count: int, winding_pack_rotation: ArrayLike
) -> Array:
    r"""Direction of the height of a winding pack, in the centroid frame.

    This is the direction of the side of the winding pack whose length is
    ``winding_pack_width / winding_pack_ratio``: the tangent of the centre line
    crossed with `winding_pack_normal`.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. A value below 1
        gives no points. It must be a Python integer and not a traced value when the
        function is compiled.
    winding_pack_rotation : ArrayLike
        Angle by which the winding pack is turned about the tangent from the
        centroid frame, in rad, a scalar or one value for each point, of shape
        ``(N,)``. A positive angle turns the binormal towards the normal.

    Returns
    -------
    Array
        The unit vector at each point, dimensionless, of shape ``(N, 3)``. It is
        perpendicular to the tangent and to `winding_pack_normal`. A point at which
        `winding_pack_normal` is ``nan`` gets ``nan``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if
        ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``.

    Notes
    -----
    With :math:`\mathbf{n}` and :math:`\mathbf{b} = \mathbf{t} \times \mathbf{n}`
    the normal and the binormal of the centroid frame, Eqs. (3.3) and (3.4) of [1]_,
    which `winding_pack_normal` defines, and :math:`\alpha` the rotation, this is,
    Eq. (9) of [2]_,

    .. math::

        \mathbf{q} = \sin\alpha \, \mathbf{n} + \cos\alpha \, \mathbf{b}.

    It is defined wherever `winding_pack_normal` is, and near a point where that
    function is undefined it turns fast along the coil, as the normal does. Section 10
    of ``docs/validation.md`` gives measured rates.

    References
    ----------
    .. [1] L. Singh, T. G. Kruger, A. Bader, C. Zhu, S. R. Hudson and D. T. Anderson,
       "Optimization of finite-build stellarator coils", J. Plasma Phys. 86,
       905860404 (2020), DOI 10.1017/S0022377820000756, Eqs. (3.3) and (3.4).
    .. [2] N. McGreivy, S. R. Hudson and C. Zhu, "Optimized finite-build stellarator
       coils using automatic differentiation", arXiv:2009.00196 (2020), Eq. (9).

    Examples
    --------
    On a circle that is traced counter-clockwise seen from ``+z``, the tangent
    crossed with the outward normal is ``-z``:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> binormal = bforge.winding_pack_binormal(circle, 4, 0.0)
    >>> [float(component) for component in binormal[0]]
    [0.0, 0.0, -1.0]
    """
    return _frame(curve_coefficients, point_count, winding_pack_rotation)[2]


def winding_pack_self_magnetic_field(
    curve_coefficients: ArrayLike,
    point_count: int,
    coil_current: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
) -> Array:
    r"""Magnetic field of a coil with a rectangular cross-section on its own centre line.

    The coil carries a uniform current density over a rectangular cross-section,
    along a centre line given by Fourier coefficients. The result is the part of its
    own field that exerts a net force on each cross-section. It is not the field at
    a point of the conductor, which is `winding_pack_magnetic_field`.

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
    winding_pack_width : ArrayLike
        Length of one side of the rectangular cross-section, in m, a scalar. The
        model holds where both sides are small compared with the radius of curvature
        of the centre line. Zero or a negative value gives ``nan``.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the other side, dimensionless, a
        scalar. Zero or a negative value gives ``nan``.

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
    For a conductor with sides :math:`a` and :math:`b` and a uniform current
    density, the average of the field over the cross-section that enters the force
    is, to first order in the sides over the scale of the centre line, the
    regularized Biot-Savart integral, Eq. (15) of [1]_,

    .. math::

        \mathbf{B}_\mathrm{reg}(\varphi) = \frac{\mu_0 I}{4 \pi} \int_0^{2 \pi}
        \frac{\tilde{\mathbf{r}}' \times (\mathbf{r} - \tilde{\mathbf{r}})}
        {\left( |\mathbf{r} - \tilde{\mathbf{r}}|^2 + \delta a b \right)^{3/2}}
        \, d\tilde\varphi,

    with :math:`\mathbf{r}` the centre line at the parameter :math:`\varphi`, a
    tilde for the same at :math:`\tilde\varphi`, and a prime for the derivative
    with respect to the parameter. The number :math:`\delta` depends on the ratio
    of the sides alone, Eqs. (12) and (13) of [1]_:

    .. math::

        \delta = \exp\left( -\frac{25}{6} + k \right), \qquad
        k = \frac{4 b}{3 a} \tan^{-1}\frac{a}{b} + \frac{4 a}{3 b} \tan^{-1}\frac{b}{a}
        + \frac{b^2}{6 a^2} \ln\frac{b}{a} + \frac{a^2}{6 b^2} \ln\frac{a}{b}
        - \frac{a^4 - 6 a^2 b^2 + b^4}{6 a^2 b^2} \ln\left( \frac{a}{b} + \frac{b}{a}
        \right).

    The length :math:`\sqrt{\delta a b}` is the geometric mean distance of the
    rectangle from itself [2]_: 0.44705 times the side of a square. The integral is
    evaluated as Eq. (23) of [1]_, in which a term with the same peak around
    :math:`\tilde\varphi = \varphi` is subtracted from the integrand and its
    integral, in its limit for a small conductor, added back. It is the expression
    of `curve_self_magnetic_field` with :math:`\delta a b` in the place of
    :math:`a^2 / \sqrt{e}`, and what is said there of the sum over the uniform grid
    holds here.

    The field does not depend on the orientation of the rectangle about the
    tangent, and is the same when the two sides are exchanged. On a circle of
    radius :math:`R` it is :math:`\mu_0 I / (4 \pi R) \, (\ln(8 R / \sqrt{a b}) +
    13/12 - k/2)` along the axis of the circle.

    References
    ----------
    .. [1] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (12),
       (13), (15) and (23).
    .. [2] J. C. Maxwell, "A Treatise on Electricity and Magnetism", vol. 2,
       Clarendon Press (1873), Art. 692.

    Examples
    --------
    A circular coil of radius 2 m with 1 MA in a square winding pack of side 0.1 m:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> magnetic_field = bforge.winding_pack_self_magnetic_field(circle, 8, 1.0e6, 0.1, 1.0)
    >>> print(f"{float(magnetic_field[0, 2]):.4f}")
    0.2440
    """
    regularization_length = _regularization_length(winding_pack_width, winding_pack_ratio)
    return _regularized_magnetic_field(
        curve_coefficients, point_count, coil_current, regularization_length
    )


def winding_pack_self_force_per_length(
    curve_coefficients: ArrayLike,
    point_count: int,
    coil_current: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
) -> Array:
    r"""Force per length that a coil with a rectangular cross-section exerts on itself.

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
    winding_pack_width : ArrayLike
        Length of one side of the rectangular cross-section, in m, a scalar. The
        model holds where both sides are small compared with the radius of curvature
        of the centre line. Zero or a negative value gives ``nan``.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the other side, dimensionless, a
        scalar. Zero or a negative value gives ``nan``.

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
    :math:`\mathbf{B}_\mathrm{reg}` of `winding_pack_self_magnetic_field`, Eq. (14)
    of [1]_:

    .. math::

        \frac{d\mathbf{F}}{d\ell} = I \, \mathbf{t} \times \mathbf{B}_\mathrm{reg},

    with :math:`\mathbf{t}` the tangent. It holds to first order in the sides of the
    cross-section over the scale of the centre line, and does not depend on the
    orientation of the rectangle about the tangent. On a circle of radius :math:`R`
    it is the hoop force :math:`\mu_0 I^2 / (4 \pi R) \, (\ln(8 R / D) - 1)`,
    directed outward, with :math:`D = \sqrt{\delta a b}` the geometric mean distance
    of the rectangle from itself.

    As for a circular cross-section, the sum of this result along the coil is zero
    only to the order of the squared ratio of the sides to the scale of the centre
    line, times the logarithm of that ratio.

    References
    ----------
    .. [1] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (14)
       and (15).

    Examples
    --------
    The hoop force on a circular coil of radius 2 m with 1 MA in a square winding
    pack of side 0.1 m, which points outward:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> force = bforge.winding_pack_self_force_per_length(circle, 8, 1.0e6, 0.1, 1.0)
    >>> print(f"{float(force[0, 0]):.0f}")
    244013
    """
    self_field = winding_pack_self_magnetic_field(
        curve_coefficients, point_count, coil_current, winding_pack_width, winding_pack_ratio
    )
    return curve_force_per_length(curve_coefficients, point_count, coil_current, self_field)


def winding_pack_magnetic_field(
    curve_coefficients: ArrayLike,
    point_count: int,
    coil_current: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
    normal_offset: ArrayLike,
    binormal_offset: ArrayLike,
) -> Array:
    r"""Magnetic field of a coil inside its own rectangular conductor.

    The coil carries a uniform current density over a rectangular cross-section,
    along a centre line given by Fourier coefficients. The field is given in each
    of ``N`` cross-sections, at the place that is ``normal_offset`` along
    `winding_pack_normal` and ``binormal_offset`` along `winding_pack_binormal` from
    the centre line. It is the field of this coil alone.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points of `curve_position`, each the centre of one
        cross-section. They are also the points over which the integral along the
        coil is summed. A value below 1 gives no points. It must be a Python integer
        and not a traced value when the function is compiled.
    coil_current : ArrayLike
        Current in the coil, in A, a scalar, flowing in the direction of increasing
        curve parameter. A negative value reverses the field.
    winding_pack_width : ArrayLike
        Length of the side of the cross-section along `winding_pack_normal`, in m,
        a scalar. The model holds where both sides are small compared with the
        radius of curvature of the centre line. Zero or a negative value gives
        ``nan``.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the side along
        `winding_pack_binormal`, dimensionless, a scalar. Zero or a negative value
        gives ``nan``.
    winding_pack_rotation : ArrayLike
        Angle by which the winding pack is turned about the tangent from the
        centroid frame, in rad, a scalar or of shape ``(N,)``.
    normal_offset : ArrayLike
        Distance from the centre line along `winding_pack_normal`, in m, a scalar or
        of shape ``(N,)``, from minus half the width to half the width.
    binormal_offset : ArrayLike
        Distance from the centre line along `winding_pack_binormal`, in m, a scalar
        or of shape ``(N,)``, from minus half the other side to half of it.

    Returns
    -------
    Array
        The magnetic field in each cross-section, in T, of shape ``(N, 3)``. A place
        outside the conductor, for which the model is not derived, gets ``nan``; a
        place on its surface gets the field, also where an offset over half its side
        rounds to above 1 by up to four times the machine epsilon of ``float64``. The
        derivative of the field at a place on a face of the conductor is the slope from
        inside, also for a place that rounding has put past the face. A cross-section
        at which `winding_pack_normal` is ``nan`` gets ``nan``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if
        ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``.

    Notes
    -----
    To first order in the sides :math:`a` and :math:`b` of the cross-section over
    the scale of the centre line, the field at :math:`\mathbf{r}_c + \tfrac{1}{2} u
    a \, \mathbf{p} + \tfrac{1}{2} v b \, \mathbf{q}`, with :math:`\mathbf{p}` and
    :math:`\mathbf{q}` the normal and the binormal of the winding pack and
    :math:`u` and :math:`v` between -1 and 1, is, Eq. (16) of [1]_,

    .. math::

        \mathbf{B} = \mathbf{B}_\mathrm{reg} + \mathbf{B}_0 + \mathbf{B}_\kappa
        + \mathbf{B}_b.

    :math:`\mathbf{B}_\mathrm{reg}` is `winding_pack_self_magnetic_field`, which is
    the same everywhere in a cross-section. :math:`\mathbf{B}_0` is the field of a
    straight bar with the same cross-section, Eqs. (17) and (18) of [1]_, with sums
    over :math:`s_u = \pm 1` and :math:`s_v = \pm 1`:

    .. math::

        \mathbf{B}_0 = \frac{\mu_0 I}{4 \pi a b} \sum_{s_u, s_v} s_u s_v \left[
        G(b (v - s_v), a (u - s_u)) \, \mathbf{q}
        - G(a (u - s_u), b (v - s_v)) \, \mathbf{p} \right], \qquad
        G(x, y) = y \tan^{-1}\frac{x}{y} + \frac{x}{2} \ln\left( 1 + \frac{y^2}{x^2}
        \right).

    It is of the order of :math:`\mu_0 I / a` and zero at the centre. The other two
    terms are of the order of :math:`\mu_0 I \kappa`, with :math:`\kappa` the
    curvature of the centre line, Eqs. (19) to (21) of [1]_:

    .. math::

        \mathbf{B}_\kappa = \frac{\mu_0 I}{64 \pi} \sum_{s_u, s_v} s_u s_v \,
        \mathbf{K}(u - s_u, v - s_v), \qquad
        \mathbf{B}_b = \frac{\mu_0 I}{8 \pi} (\kappa_1 \mathbf{q} - \kappa_2
        \mathbf{p}) (4 + 2 \ln 2 + \ln\delta),

    .. math::

        \mathbf{K}(U, V) = \left[ -2 U V (\kappa_1 \mathbf{q} - \kappa_2 \mathbf{p})
        + (\kappa_2 \mathbf{q} - \kappa_1 \mathbf{p}) \, w \right] \ln w
        + \frac{4 a U^2 \kappa_2 \mathbf{p}}{b} \tan^{-1}\frac{b V}{a U}
        - \frac{4 b V^2 \kappa_1 \mathbf{q}}{a} \tan^{-1}\frac{a U}{b V}, \qquad
        w = \frac{a U^2}{b} + \frac{b V^2}{a}.

    Here :math:`\kappa_1` and :math:`\kappa_2` are the components along
    :math:`\mathbf{p}` and :math:`\mathbf{q}` of the derivative of the tangent with
    respect to the arc length, and :math:`\delta` is that of
    `winding_pack_self_magnetic_field`. They are computed from the derivatives of
    the centre line and not from its Frenet frame, so the field is finite and
    differentiable where the centre line is straight.

    In :math:`G`, the term :math:`-x \ln x`, whose slope is infinite on the surface
    of the conductor, cancels in the sums and is left out. The field is finite at
    the corners of the cross-section, where its derivatives with respect to the
    offsets are not: the number that is returned for one of them there is finite and
    is no slope. The derivative at a place that moves with a corner, as where both
    offsets are half the sides and the sides change, is the slope from inside. Where
    :math:`a` is much shorter than :math:`b` the terms of
    :math:`\mathbf{B}_0` nearly cancel, and rounding leaves an error of the order of
    :math:`\epsilon b / a` times the field at the middle of the wide face, with
    :math:`\epsilon` the machine epsilon.

    The current of the model flows along the tangent :math:`\mathbf{t}` of the centre
    line everywhere in the cross-section, Eq. (10) of [1]_. The turns of a wound
    conductor keep their place in the winding pack instead, and where the frame of
    the winding pack twists about the tangent they wind around the centre line. That
    adds a field along the tangent, which this model does not have. On the axis of a
    straight bar that twists uniformly it is :math:`\mu_0 I / (2 \pi)` times the rate at
    which the normal turns towards the binormal. It differs over the cross-section, and
    on the surface, where the field strength is largest, it can have either sign: section
    19.4 of ``docs/validation.md`` has its size there. It exerts no net force on a
    cross-section at the order of the model.

    Of the four terms, :math:`\mathbf{B}_\mathrm{reg}` alone has a component along
    the tangent, and only where the centre line does not lie in a plane. With
    :math:`\beta \, \mathbf{t}` a field that is left out along the tangent, the field
    strength changes by :math:`\beta \, \mathbf{t} \cdot \mathbf{B} / |\mathbf{B}|`
    to first order in :math:`\beta`, with either sign. Where the centre line lies in a
    plane that term is zero, and the change is :math:`\beta^2 / (2 |\mathbf{B}|)` to
    leading order. Sections 5.2 and 19.4 of ``docs/validation.md`` compare the field
    along the tangent with that of a bundle of filaments that fills the conductor.

    References
    ----------
    .. [1] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (10)
       and (16) to (21).

    Examples
    --------
    A circular coil of radius 2 m with 1 MA in a winding pack of 0.05 m along the
    normal by 0.1 m along the binormal. At the middle of the wide face nearer the
    axis a straight bar has 4.53 T, and the curvature of the coil adds to it:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> magnetic_field = bforge.winding_pack_magnetic_field(
    ...     circle, 8, 1.0e6, 0.05, 0.5, 0.0, -0.025, 0.0
    ... )
    >>> print(f"{float(magnetic_field[0, 2]):.2f}")
    4.81
    """
    width = jnp.asarray(winding_pack_width, dtype=jnp.float64)
    ratio = jnp.asarray(winding_pack_ratio, dtype=jnp.float64)
    # A width of zero has no fractions. They are then given as they come out, and pass
    # no derivative on.
    has_width = all_positive(width)
    normal_fraction = guarded(
        lambda offset, side: 2.0 * offset / side, has_width, normal_offset, width
    )
    binormal_fraction = guarded(
        lambda offset, side, sides_ratio: 2.0 * offset * sides_ratio / side,
        has_width,
        binormal_offset,
        width,
        ratio,
    )
    field = _conductor_magnetic_field(
        curve_coefficients,
        point_count,
        coil_current,
        (width, ratio, winding_pack_rotation),
        _on_or_inside_face(normal_fraction),
        _on_or_inside_face(binormal_fraction),
    )
    in_conductor = (jnp.abs(normal_fraction) <= _SURFACE_FRACTION) & (
        jnp.abs(binormal_fraction) <= _SURFACE_FRACTION
    )
    return jnp.where(in_conductor[..., None], field, jnp.nan)


def winding_pack_peak_field(
    curve_coefficients: ArrayLike,
    point_count: int,
    coil_current: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
    side_point_count: int,
    magnetic_field: ArrayLike | None = None,
) -> Array:
    r"""Largest magnetic field strength on each cross-section of a rectangular conductor.

    The field is that of the coil in its own conductor, `winding_pack_magnetic_field`,
    to which the field of other coils can be added. The largest value of the result
    along the coil is the ``peak_coil_field`` of the coil.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points of `curve_position`, each the centre of one
        cross-section. They are also the points over which the integral along the
        coil is summed. A value below 1 gives no points. It must be a Python integer
        and not a traced value when the function is compiled.
    coil_current : ArrayLike
        Current in the coil, in A, a scalar, flowing in the direction of increasing
        curve parameter.
    winding_pack_width : ArrayLike
        Length of the side of the cross-section along `winding_pack_normal`, in m,
        a scalar. The model holds where both sides are small compared with the
        radius of curvature of the centre line. Zero or a negative value gives
        ``nan``.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the side along
        `winding_pack_binormal`, dimensionless, a scalar. Zero or a negative value
        gives ``nan``.
    winding_pack_rotation : ArrayLike
        Angle by which the winding pack is turned about the tangent from the
        centroid frame, in rad, a scalar or of shape ``(N,)``.
    side_point_count : int
        Number of places on each of the four sides of the cross-section at which the
        field is sampled, evenly spaced from corner to corner. A value below 2
        samples the four corners, each once. It must be a Python integer and not a
        traced value when the function is compiled.
    magnetic_field : ArrayLike or None, optional
        Magnetic field of everything but this coil at each point of the centre line,
        in T, of shape ``(N, 3)``, such as `filament_magnetic_field` of the other
        coils at `curve_position`. One vector, of shape ``(1, 3)``, is a uniform
        field. It is taken to be the same over a cross-section. The default is no
        other field.

    Returns
    -------
    Array
        The largest field strength among the sampled places of each cross-section,
        in T, of shape ``(N,)``. A cross-section at which
        `winding_pack_magnetic_field` is ``nan`` gets ``nan``. Where the field is zero
        at a place, as without a current, its strength is not differentiable, and its
        derivative is returned as zero.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, if
        ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``, or if
        ``magnetic_field`` has neither the shape ``(N, 3)`` nor the shape ``(1, 3)``.

    Notes
    -----
    In a straight bar with a uniform current density each Cartesian component of the
    field is a harmonic function, so the field strength has no maximum inside the
    conductor [1]_. The curvature of the coil changes that only at the next order,
    and the field of the model, Eq. (16) of [2]_, is therefore sampled on the
    surface alone. In a bar without other fields the maximum is at the middle of the
    narrow faces, as the field of a thin strip is strongest at its edges.

    The result is the largest of the samples and not the maximum over the surface,
    which it approaches from below as ``side_point_count`` grows. The field varies
    smoothly along a side, so the difference falls with the square of the spacing
    of the samples.

    The field of the other coils changes across a winding pack by about its value
    times the width of the pack over the distance to those coils, which taking it
    from the centre line leaves out. The field of the coil in its own conductor lacks
    the field along the tangent that `winding_pack_magnetic_field` describes. What is
    said there of the field strength holds here with ``magnetic_field`` added to
    :math:`\mathbf{B}`: it has a component along the tangent in general, so that a
    field left out along the tangent changes the result at first order, with either
    sign, also where the centre line lies in a plane.

    References
    ----------
    .. [1] D. J. Griffiths, "Introduction to Electrodynamics", 4th ed., Pearson
       (2013), section 3.1.4: a harmonic function has no local maximum or minimum,
       and its extreme values are on the boundary of its domain.
    .. [2] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eq. (16).

    Examples
    --------
    A circular coil of radius 2 m with 1 MA in a winding pack of 0.05 m along the
    normal by 0.1 m along the binormal, sampled at 9 places on each side:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> peak_field = bforge.winding_pack_peak_field(circle, 8, 1.0e6, 0.05, 0.5, 0.0, 9)
    >>> print(f"{float(peak_field[0]):.2f}")
    4.83
    """
    normal_fraction, binormal_fraction = _surface_fractions(side_point_count)
    width = jnp.asarray(winding_pack_width, dtype=jnp.float64)
    ratio = jnp.asarray(winding_pack_ratio, dtype=jnp.float64)
    field = _conductor_magnetic_field(
        curve_coefficients,
        point_count,
        coil_current,
        (width, ratio, winding_pack_rotation),
        normal_fraction,
        binormal_fraction,
    )
    other_field = (
        jnp.zeros((1, 3))
        if magnetic_field is None
        else as_counted_or_uniform_vectors(magnetic_field, max(point_count, 0), "magnetic_field")
    )
    return _peak_over_places(_norm(field + other_field), 0)


def _peak_over_places(field_strength: Array, place_axis: int) -> Array:
    """Largest field strength among the places of each cross-section.

    Parameters
    ----------
    field_strength : Array
        Field strength at each place of each cross-section, in T.
    place_axis : int
        Axis of ``field_strength`` that runs over the places of a cross-section.

    Returns
    -------
    Array
        The largest value along ``place_axis``, in T, of the shape of
        ``field_strength`` without that axis. A cross-section with a place at which
        the field strength is ``nan`` gets ``nan`` with a derivative of zero.
    """
    by_section = jnp.moveaxis(field_strength, place_axis, -1)
    peak = guarded(
        lambda strength: jnp.max(strength, axis=-1, keepdims=True),
        ~jnp.any(jnp.isnan(by_section), axis=-1, keepdims=True),
        by_section,
        otherwise=jnp.nan,
    )
    return peak[..., 0]


def _on_or_inside_face(fraction: Array) -> Array:
    """Put an offset that lies past a face of the conductor on that face.

    Parameters
    ----------
    fraction : Array
        Offset over half its side, dimensionless.

    Returns
    -------
    Array
        The fraction, or the nearer of -1 and 1 where it lies outside them, with the
        derivative of the fraction in either case, so that a place which rounding has
        put past a face has the field of the face and its slope from inside.
    """
    return fraction + stop_gradient(jnp.clip(fraction, -1.0, 1.0) - fraction)


def _frame(
    curve_coefficients: ArrayLike, point_count: int, winding_pack_rotation: ArrayLike
) -> tuple[Array, Array, Array]:
    """Tangent of a curve with the normal and the binormal of its winding pack.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.
    winding_pack_rotation : ArrayLike
        Angle of the winding pack from the centroid frame, in rad, a scalar or of
        shape ``(N,)``.

    Returns
    -------
    tuple[Array, Array, Array]
        The tangent, the normal and the binormal, each dimensionless and of shape
        ``(N, 3)``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if
        ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``.
    """
    coefficients = as_vectors(curve_coefficients, "curve_coefficients")
    return _frame_at_points(
        _from_centroid(coefficients, point_count),
        _curve_derivative(coefficients, point_count, 1),
        as_scalar_or_scalar_set(
            winding_pack_rotation, max(point_count, 0), "winding_pack_rotation"
        ),
        _across_rounding(coefficients, point_count),
    )


def _from_centroid(coefficients: Array, point_count: int) -> Array:
    """Vector from the centroid of a curve to each of its points.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.

    Returns
    -------
    Array
        The vectors, in m, of shape ``(N, 3)``.
    """
    # The centroid is the constant term of the series, and the origin if there is none.
    centroid = jnp.sum(coefficients[:1], axis=0)
    return _curve_derivative(coefficients, point_count, 0) - centroid


def _across_rounding(coefficients: Array, point_count: int) -> Array:
    """Bound of the rounding error of the vector that gives a winding pack its normal.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the curve, in m, of shape ``(M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.

    Returns
    -------
    Array
        The bound of the Notes of `winding_pack_normal` on the length of the error of
        the part of the vector from the centroid across the tangent, at each point, in
        m and of shape ``(N, 1)``, with a derivative of zero. It is infinite where the
        speed is zero.
    """
    from_centroid = stop_gradient(_norm(_from_centroid(coefficients, point_count)))
    speed = stop_gradient(_norm(_curve_derivative(coefficients, point_count, 1)))
    has_speed = speed > 0.0
    # The vector from the centroid has the error of the position and that of one
    # difference. The tangent has that of the velocity over the speed and four units
    # for the norm and the division.
    of_from_centroid = (
        _curve_derivative_rounding(coefficients, point_count, 0) + _ROUNDING_UNIT * from_centroid
    )
    of_tangent = (
        _curve_derivative_rounding(coefficients, point_count, 1) / jnp.where(has_speed, speed, 1.0)
        + 4.0 * _ROUNDING_UNIT
    )
    # Each of the two enters twice, and the scalar product, the product and the
    # difference add six units.
    bound = 2.0 * of_from_centroid + from_centroid * (2.0 * of_tangent + 6.0 * _ROUNDING_UNIT)
    return jnp.where(has_speed, bound, jnp.inf)[:, None]


def _frame_at_points(
    from_centroid: Array, velocity: Array, rotation: Array, across_rounding: Array
) -> tuple[Array, Array, Array]:
    """Tangent, normal and binormal of a winding pack at points of its centre line.

    The frame is a function of the point alone, so that it can be differentiated along
    the curve.

    Parameters
    ----------
    from_centroid : Array
        Vector from the centroid of the curve to each point, in m, of shape ``(N, 3)``.
    velocity : Array
        Derivative of the position with respect to the curve parameter at each point,
        in m, of shape ``(N, 3)``.
    rotation : Array
        Angle of the winding pack from the centroid frame, in rad, a scalar or of
        shape ``(N,)``.
    across_rounding : Array
        Bound of the rounding error of the part of ``from_centroid`` across the
        tangent, in m, of shape ``(N, 1)``, as `_across_rounding` gives it.

    Returns
    -------
    tuple[Array, Array, Array]
        The tangent, the normal and the binormal, each dimensionless and of shape
        ``(N, 3)``. Where the part of ``from_centroid`` across the tangent is no longer
        than ``across_rounding``, the normal and the binormal are ``nan``.
    """
    # Each step is guarded where the one before it is undefined, so that a point without
    # a frame gets nan with derivatives of zero, and passes none to the other points.
    tangent = _unit_vectors(velocity)
    across = guarded(
        lambda outward, along: outward - jnp.sum(outward * along, axis=-1, keepdims=True) * along,
        _is_finite_vector(tangent),
        from_centroid,
        tangent,
        otherwise=jnp.nan,
    )
    # A vector that is no longer than its rounding error has no direction.
    is_across = _norm(stop_gradient(across))[..., None] > across_rounding
    centroid_normal = guarded(_unit_vectors, is_across, across, otherwise=jnp.nan)

    def _turned(along: Array, outward: Array, angle: Array) -> Array:
        """Turn the centroid frame into the normal and the binormal of the winding pack."""
        centroid_binormal = jnp.cross(along, outward)
        normal = jnp.cos(angle) * outward - jnp.sin(angle) * centroid_binormal
        binormal = jnp.sin(angle) * outward + jnp.cos(angle) * centroid_binormal
        return jnp.stack([normal, binormal])

    normal, binormal = guarded(
        _turned,
        _is_finite_vector(centroid_normal),
        tangent,
        centroid_normal,
        rotation[..., None],
        otherwise=jnp.nan,
    )
    return tangent, normal, binormal


def _is_finite_vector(vectors: Array) -> Array:
    """Whether every component of each vector is finite.

    Parameters
    ----------
    vectors : Array
        Vectors of shape ``(..., 3)``, in any units.

    Returns
    -------
    Array
        True where no component of a vector is ``nan`` or infinite, of shape
        ``(..., 1)``.
    """
    return jnp.all(jnp.isfinite(vectors), axis=-1, keepdims=True)


def _curvature_in_frame(
    velocity: Array, acceleration: Array, normal: Array, binormal: Array
) -> tuple[Array, Array]:
    r"""Parts of the curvature of a centre line along the normal and the binormal of a pack.

    Parameters
    ----------
    velocity : Array
        Derivative of the position with respect to the curve parameter at each point,
        in m, of shape ``(..., 3)``.
    acceleration : Array
        Second derivative of the position with respect to the curve parameter, in m, of
        shape ``(..., 3)``.
    normal : Array
        Normal of the winding pack at each point, dimensionless, of shape ``(..., 3)``.
    binormal : Array
        Binormal of the winding pack at each point, dimensionless, of shape
        ``(..., 3)``.

    Returns
    -------
    tuple[Array, Array]
        The components along the normal and along the binormal of the derivative of
        the tangent with respect to the arc length, :math:`\kappa_1` and
        :math:`\kappa_2` of arXiv:2310.12087, each in 1/m and of shape ``(...)``.
    """
    squared_speed = jnp.sum(velocity**2, axis=-1, keepdims=True)
    along = jnp.sum(acceleration * velocity, axis=-1, keepdims=True) / squared_speed
    curvature_vector = (acceleration - along * velocity) / squared_speed
    return (
        jnp.sum(curvature_vector * normal, axis=-1),
        jnp.sum(curvature_vector * binormal, axis=-1),
    )


def _surface_places(
    curve_coefficients: ArrayLike,
    point_count: int,
    winding_pack: tuple[Array, Array, ArrayLike],
    normal_fraction: Array,
    binormal_fraction: Array,
) -> Array:
    """Places in every cross-section of a winding pack, at fractions of its half sides.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.
    winding_pack : tuple[Array, Array, ArrayLike]
        The width of the winding pack in m, its ratio to the other side, and the
        rotation of the pack in rad.
    normal_fraction : Array
        Offset of each place along the normal over half the width, dimensionless, of
        shape ``(F, 1)``.
    binormal_fraction : Array
        Offset of each place along the binormal over half the other side,
        dimensionless, of shape ``(F, 1)``.

    Returns
    -------
    Array
        The position of each place in each cross-section, in m, of shape
        ``(F, N, 3)``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if the rotation of
        ``winding_pack`` is neither a scalar nor of shape ``(N,)``.
    """
    width, ratio, rotation = winding_pack
    # A ratio of zero gives a side that is not finite, and no places. They are then
    # given as they come out, and pass no derivative on. A width of zero has places, at
    # the centre of each cross-section.
    return guarded(
        partial(_places_of_sides, point_count=point_count),
        jnp.isfinite(stop_gradient(width) / stop_gradient(ratio)),
        as_vectors(curve_coefficients, "curve_coefficients"),
        width,
        ratio,
        rotation,
        normal_fraction,
        binormal_fraction,
        hold=True,
    )


def _places_of_sides(
    coefficients: Array,
    width: Array,
    ratio: Array,
    rotation: Array,
    normal_fraction: Array,
    binormal_fraction: Array,
    point_count: int,
) -> Array:
    """Evaluate `_surface_places` for sides that are finite.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    width : Array
        Width of the winding pack, in m, a scalar.
    ratio : Array
        The width over the other side, dimensionless, a scalar.
    rotation : Array
        Rotation of the winding pack, in rad, a scalar or of shape ``(N,)``.
    normal_fraction : Array
        Offset of each place along the normal over half the width, dimensionless, of
        shape ``(F, 1)``.
    binormal_fraction : Array
        Offset of each place along the binormal over half the other side,
        dimensionless, of shape ``(F, 1)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.

    Returns
    -------
    Array
        The position of each place in each cross-section, in m, of shape
        ``(F, N, 3)``.
    """
    _, normal, binormal = _frame(coefficients, point_count, rotation)
    # A product with a frame that is nan has a derivative that is.
    offset = guarded(
        lambda along_width, along_height: (
            (0.5 * width)
            * (
                normal_fraction[:, :, None] * along_width
                + (binormal_fraction / ratio)[:, :, None] * along_height
            )
        ),
        _is_finite_vector(normal),
        normal,
        binormal,
        otherwise=jnp.nan,
    )
    return _curve_derivative(coefficients, point_count, 0) + offset


def _surface_fractions(side_point_count: int) -> tuple[Array, Array]:
    """Places on the four sides of a cross-section at which a field is sampled.

    Parameters
    ----------
    side_point_count : int
        Number ``S`` of places on each side, evenly spaced from corner to corner. A
        value below 2 gives the four corners, each once.

    Returns
    -------
    tuple[Array, Array]
        The offset of each place along the normal over half the width, and along the
        binormal over half the other side, dimensionless, each of shape ``(4 S, 1)``,
        and of shape ``(4, 1)`` for a value below 2. From 2 upwards a corner is a place
        of each of the two sides that meet in it.
    """
    if side_point_count < 2:
        corners = jnp.array([[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
        return corners[:, :1], corners[:, 1:]
    side = jnp.linspace(-1.0, 1.0, side_point_count)
    edge = jnp.ones_like(side)
    normal_fraction = jnp.concatenate([side, side, edge, -edge])[:, None]
    binormal_fraction = jnp.concatenate([edge, -edge, side, side])[:, None]
    return normal_fraction, binormal_fraction


def _regularization_length(winding_pack_width: ArrayLike, winding_pack_ratio: ArrayLike) -> Array:
    r"""Length whose square regularizes the integrals along a rectangular conductor.

    Parameters
    ----------
    winding_pack_width : ArrayLike
        Length of one side of the rectangular cross-section, in m, a scalar.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the other side, dimensionless, a
        scalar.

    Returns
    -------
    Array
        :math:`\sqrt{\delta a b}` of Eqs. (11) to (13) of arXiv:2310.12087, in m, a
        scalar: the geometric mean distance of the rectangle from itself. A width
        that is zero or negative gives a length that is, and a ratio that is zero or
        negative gives ``nan``.
    """
    # A ratio that is not above zero gives nan, through a root and a quotient whose
    # derivatives are not finite: the length then passes no derivative on.
    return guarded_formula(
        lambda width, ratio: jnp.sqrt(jnp.exp(_log_regularization(ratio)) / ratio) * width,
        winding_pack_width,
        winding_pack_ratio,
    )


def _log_regularization(winding_pack_ratio: Array) -> Array:
    r"""Logarithm of the number that regularizes the field of a rectangular conductor.

    Parameters
    ----------
    winding_pack_ratio : Array
        One side of the rectangle over the other, dimensionless.

    Returns
    -------
    Array
        :math:`\ln\delta = k - 25/6` of Eqs. (12) and (13) of arXiv:2310.12087,
        dimensionless. Zero or a negative ratio gives ``nan``.

    Notes
    -----
    With :math:`\rho = a / b`, the logarithms of Eq. (13) are grouped as
    :math:`\ln(\rho + 1/\rho) - (\rho^2 / 6) \ln(1 + \rho^{-2})
    - \ln(1 + \rho^2) / (6 \rho^2)`, which does not subtract large numbers when the
    ratio is far from 1.
    """
    ratio = winding_pack_ratio
    shape_term = (
        4.0 / (3.0 * ratio) * jnp.arctan(ratio)
        + 4.0 * ratio / 3.0 * jnp.arctan(1.0 / ratio)
        + jnp.log(ratio + 1.0 / ratio)
        - ratio**2 / 6.0 * jnp.log1p(ratio**-2)
        - jnp.log1p(ratio**2) / (6.0 * ratio**2)
    )
    return shape_term - 25.0 / 6.0


def _conductor_magnetic_field(
    curve_coefficients: ArrayLike,
    point_count: int,
    coil_current: ArrayLike,
    winding_pack: tuple[Array, Array, ArrayLike],
    normal_fraction: Array,
    binormal_fraction: Array,
) -> Array:
    """Field of a coil in its rectangular conductor, at fractions of its half sides.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.
    coil_current : ArrayLike
        Current in the coil, in A, a scalar.
    winding_pack : tuple[Array, Array, ArrayLike]
        The width of the winding pack in m, its ratio to the other side, and the
        rotation of the pack in rad.
    normal_fraction : Array
        Offset along the normal over half the width, :math:`u` of arXiv:2310.12087,
        dimensionless, of a shape that broadcasts against ``(N,)``.
    binormal_fraction : Array
        Offset along the binormal over half the other side, :math:`v`,
        dimensionless, of a shape that broadcasts against ``(N,)``.

    Returns
    -------
    Array
        The magnetic field, in T, of the broadcast shape followed by 3. Fractions
        outside the conductor are not turned into ``nan`` here.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if the rotation of
        ``winding_pack`` is neither a scalar nor of shape ``(N,)``.
    """
    width, ratio, rotation = winding_pack
    # Sides that are not above zero give nan, through quotients and logarithms whose
    # derivatives are not finite. The field is then given as it comes out, and passes no
    # derivative on.
    return guarded(
        partial(_conductor_field_of_sides, point_count=point_count),
        all_positive(width, ratio),
        as_vectors(curve_coefficients, "curve_coefficients"),
        coil_current,
        width,
        ratio,
        rotation,
        normal_fraction,
        binormal_fraction,
        hold=True,
    )


def _conductor_field_of_sides(
    coefficients: Array,
    current: Array,
    width: Array,
    ratio: Array,
    rotation: Array,
    normal_fraction: Array,
    binormal_fraction: Array,
    point_count: int,
) -> Array:
    """Evaluate `_conductor_magnetic_field` for sides above zero.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    current : Array
        Current in the coil, in A, a scalar.
    width : Array
        Width of the winding pack, in m, a scalar.
    ratio : Array
        The width over the other side, dimensionless, a scalar.
    rotation : Array
        Rotation of the winding pack, in rad, a scalar or of shape ``(N,)``.
    normal_fraction : Array
        Offset along the normal over half the width, dimensionless, of a shape that
        broadcasts against ``(N,)``.
    binormal_fraction : Array
        Offset along the binormal over half the other side, dimensionless, of a shape
        that broadcasts against ``(N,)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.

    Returns
    -------
    Array
        The magnetic field, in T, of the broadcast shape followed by 3.
    """
    _, normal, binormal = _frame(coefficients, point_count, rotation)
    bar_normal, bar_binormal = _straight_bar_terms(ratio, normal_fraction, binormal_fraction)
    uniform = 0.5 * (4.0 + 2.0 * jnp.log(2.0) + _log_regularization(ratio))

    def _field_in_the_frame(
        along_width: Array, along_height: Array, velocity: Array, acceleration: Array
    ) -> Array:
        """Field of the straight bar and of the curvature at a cross-section with a frame, in T."""
        normal_curvature, binormal_curvature = _curvature_in_frame(
            velocity, acceleration, along_width, along_height
        )
        curved_normal, curved_binormal = _curvature_terms(
            ratio, normal_fraction, binormal_fraction, normal_curvature, binormal_curvature
        )
        along_normal = (
            ratio / width * bar_normal + curved_normal / 16.0 - uniform * binormal_curvature
        )
        along_binormal = (
            ratio / width * bar_binormal + curved_binormal / 16.0 + uniform * normal_curvature
        )
        return (
            MU_0
            * current
            / (4.0 * jnp.pi)
            * (along_normal[..., None] * along_width + along_binormal[..., None] * along_height)
        )

    # A cross-section without a frame gets nan: the terms above are products with it.
    local_field = guarded(
        _field_in_the_frame,
        _is_finite_vector(normal),
        normal,
        binormal,
        _curve_derivative(coefficients, point_count, 1),
        _curve_derivative(coefficients, point_count, 2),
        otherwise=jnp.nan,
    )
    self_field = winding_pack_self_magnetic_field(coefficients, point_count, current, width, ratio)
    return self_field + local_field


def _straight_bar_terms(
    ratio: Array, normal_fraction: Array, binormal_fraction: Array
) -> tuple[Array, Array]:
    r"""Sum Eq. (17) of arXiv:2310.12087 for the field of a straight bar.

    Parameters
    ----------
    ratio : Array
        The side :math:`a` along the normal over the side :math:`b` along the
        binormal, dimensionless.
    normal_fraction : Array
        Offset along the normal over half of :math:`a`, dimensionless.
    binormal_fraction : Array
        Offset along the binormal over half of :math:`b`, dimensionless.

    Returns
    -------
    tuple[Array, Array]
        The components along the normal and the binormal of the field of the bar,
        in units of :math:`\mu_0 I / (4 \pi b)`, each of the broadcast shape of the
        fractions.

    Notes
    -----
    Lengths are in units of :math:`a`, in which Eq. (17) is unchanged but for its
    prefactor. :math:`G` is evaluated as :math:`y \tan^{-1}(x / y) + (x / 2)
    \ln(x^2 + y^2)`: the term :math:`-x \ln x` of Eq. (18) depends on one sign only
    and cancels in the sum over the other.
    """
    along_normal = jnp.zeros(())
    along_binormal = jnp.zeros(())
    for normal_sign in (-1.0, 1.0):
        for binormal_sign in (-1.0, 1.0):
            normal_distance = normal_fraction - normal_sign
            binormal_distance = (binormal_fraction - binormal_sign) / ratio
            squared_distance = normal_distance**2 + binormal_distance**2
            half_logarithm = 0.5 * _log_or_zero(squared_distance)
            sign = normal_sign * binormal_sign
            along_normal = along_normal - sign * (
                binormal_distance
                * _arctan_of_ratio(normal_distance, binormal_distance, -binormal_sign)
                + normal_distance * half_logarithm
            )
            along_binormal = along_binormal + sign * (
                normal_distance * _arctan_of_ratio(binormal_distance, normal_distance, -normal_sign)
                + binormal_distance * half_logarithm
            )
    return along_normal, along_binormal


def _curvature_terms(
    ratio: Array,
    normal_fraction: Array,
    binormal_fraction: Array,
    normal_curvature: Array,
    binormal_curvature: Array,
) -> tuple[Array, Array]:
    r"""Sum Eqs. (19) and (20) of arXiv:2310.12087 for the field of the curvature.

    Parameters
    ----------
    ratio : Array
        The side :math:`a` along the normal over the side :math:`b` along the
        binormal, dimensionless.
    normal_fraction : Array
        Offset along the normal over half of :math:`a`, dimensionless.
    binormal_fraction : Array
        Offset along the binormal over half of :math:`b`, dimensionless.
    normal_curvature : Array
        Component :math:`\kappa_1` of the curvature vector along the normal, in 1/m,
        of shape ``(N,)``.
    binormal_curvature : Array
        Component :math:`\kappa_2` of the curvature vector along the binormal, in
        1/m, of shape ``(N,)``.

    Returns
    -------
    tuple[Array, Array]
        The components along the normal and the binormal of the sum of
        :math:`s_u s_v \mathbf{K}`, in 1/m, each of the broadcast shape of the
        fractions and the curvatures.
    """
    along_normal = jnp.zeros(())
    along_binormal = jnp.zeros(())
    for normal_sign in (-1.0, 1.0):
        for binormal_sign in (-1.0, 1.0):
            normal_distance = normal_fraction - normal_sign
            binormal_distance = binormal_fraction - binormal_sign
            weight = ratio * normal_distance**2 + binormal_distance**2 / ratio
            logarithm = _log_or_zero(weight)
            product = 2.0 * normal_distance * binormal_distance * logarithm
            sign = normal_sign * binormal_sign
            along_normal = along_normal + sign * (
                product * binormal_curvature
                - weight * logarithm * normal_curvature
                + 4.0
                * ratio
                * normal_distance**2
                * _arctan_of_ratio(binormal_distance, ratio * normal_distance, -normal_sign)
                * binormal_curvature
            )
            along_binormal = along_binormal + sign * (
                -product * normal_curvature
                + weight * logarithm * binormal_curvature
                - 4.0
                / ratio
                * binormal_distance**2
                * _arctan_of_ratio(ratio * normal_distance, binormal_distance, -binormal_sign)
                * normal_curvature
            )
    return along_normal, along_binormal


def _log_or_zero(argument: Array) -> Array:
    """Logarithm that is zero, with a zero derivative, where its argument is not positive.

    Parameters
    ----------
    argument : Array
        Argument of the logarithm, dimensionless.

    Returns
    -------
    Array
        The natural logarithm, or zero where the argument is zero or negative. Every
        use multiplies it by a factor that vanishes with the argument.
    """
    positive = argument > 0.0
    return jnp.where(positive, jnp.log(jnp.where(positive, argument, 1.0)), 0.0)


def _arctan_of_ratio(numerator: Array, denominator: Array, inside_sign: float) -> Array:
    r"""Arctangent of a ratio, with its limit from inside where the denominator is zero.

    Parameters
    ----------
    numerator : Array
        Numerator of the ratio, in any units.
    denominator : Array
        Denominator of the ratio, in the units of the numerator: a distance from a
        face of the conductor, which is zero on that face.
    inside_sign : float
        Sign of the denominator inside the conductor, 1 or -1.

    Returns
    -------
    Array
        The principal value of the arctangent, in rad. Where the denominator is zero
        it is the limit as the denominator goes to zero from inside the conductor,
        :math:`\pi / 2` with the sign of the numerator times ``inside_sign``, or zero
        where the numerator is zero as well, each with a zero derivative.

    Notes
    -----
    Every use multiplies the arctangent by a factor that vanishes with the
    denominator, so the limit does not change a value. It is the derivative of that
    product with respect to the denominator on the face, taken from inside.
    """
    limit = (0.5 * jnp.pi * inside_sign) * jnp.sign(stop_gradient(numerator))
    return guarded(
        lambda top, bottom: jnp.arctan(top / bottom),
        denominator != 0.0,
        numerator,
        denominator,
        otherwise=limit,
    )
