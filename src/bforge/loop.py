"""Magnetic field and vector potential of a circular current loop."""

from collections.abc import Callable
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import ArrayLike

from bforge._elliptic import bulirsch_cel_tail
from bforge._guard import guarded
from bforge._validation import as_vectors
from bforge.constants import MU_0

# A point counts as lying on the loop when its distance from the conductor is at most
# this many machine epsilons of the loop radius, which is the rounding error this
# module makes in that distance.
_ON_CONDUCTOR_TOLERANCE = 4.0 * float(np.finfo(np.float64).eps)

# Within half a radius of the axis, the geometry is computed from the squared radial
# distance alone. See `_loop_geometry`.
_NEAR_AXIS_RADIAL_DISTANCE_SQUARED = 0.25


def loop_magnetic_field(
    position: ArrayLike, coil_radius: ArrayLike, coil_current: ArrayLike
) -> Array:
    r"""Magnetic field of a circular current loop.

    The loop lies in the plane :math:`z = 0`, centred on the origin, and its current
    flows counter-clockwise seen from :math:`+z`.

    Parameters
    ----------
    position : ArrayLike
        Points at which to evaluate the field, in m, of shape ``(N, 3)``.
    coil_radius : ArrayLike
        Radius of the loop, in m, a scalar. A negative value is treated as its
        absolute value. Zero gives ``nan``.
    coil_current : ArrayLike
        Current in the loop, in A, a scalar. A negative value reverses the field.

    Returns
    -------
    Array
        The magnetic field at each point, in T, of shape ``(N, 3)``. A point within
        a few rounding errors of the conductor, where the field diverges, gets
        ``nan``.

    Raises
    ------
    ValueError
        If ``position`` does not have shape ``(N, 3)``.

    Notes
    -----
    In cylindrical coordinates :math:`(\rho, \varphi, z)`, with lengths in units of
    the loop radius :math:`a` (:math:`\bar\rho = \rho / a`, :math:`\bar z = z / a`),

    .. math::

        k^2 = \frac{4 \bar\rho}{\bar z^2 + (1 + \bar\rho)^2}, \qquad
        q^2 = \frac{\bar z^2 + (1 - \bar\rho)^2}{\bar z^2 + (1 + \bar\rho)^2},

    the field is, with :math:`B_0 = \mu_0 I / (8 \pi a)` [1]_,

    .. math::

        B_\rho = B_0 \frac{\bar z\, k}{\bar\rho\, q^2 \sqrt{\bar\rho}}\,
        \mathrm{cel}\!\left(q, 1, k^2, -k^2 q^2\right), \qquad
        B_z = -B_0 \frac{k}{q^2 \sqrt{\bar\rho}}\,
        \mathrm{cel}\!\left(q, 1, k^2 (1 - 1/\bar\rho),
        -k^2 q^2 (1 + 1/\bar\rho)\right),

    where :math:`\mathrm{cel}` is Bulirsch's complete elliptic integral. These are
    the usual expressions in the complete elliptic integrals :math:`K` and
    :math:`E`, rearranged so that they keep full precision on the axis and far from
    the loop, where the usual form subtracts nearly equal numbers. Close to the
    conductor, at a distance :math:`d` from it, the relative error grows as
    :math:`\epsilon a / d`, with :math:`\epsilon` the machine epsilon. That is the
    error of the field as a vector. Where :math:`B_z` is small against
    :math:`B_\rho`, as it is around its change of sign, :math:`B_z` alone loses
    significant digits, as it does in the algorithm of [1]_, which estimates the loss
    as :math:`\log_{10} |B_\rho / 2 B_z|` digits (its Eq. (19)). Section 10 of
    ``docs/validation.md`` gives the errors measured there.

    The expressions are evaluated in the distances :math:`d_1` and :math:`d_2` from
    the field point to the nearest and the farthest point of the loop, for which
    :math:`q = d_1 / d_2`. Only their product and their sum enter, and both are
    smooth functions of :math:`\rho^2`, so the result has correct derivatives of
    every order on the axis, where :math:`\rho` itself has none.

    The integral in :math:`B_z` is that of Eq. (16) of [1]_, which has the sign
    opposite to the integral of its Eqs. (5b) and (18), with which its Eq. (17b)
    holds. The minus sign corrects for it, and gives :math:`B_z = +\mu_0 I / (2a)`
    at the centre of a counter-clockwise loop. Section 10 of ``docs/validation.md``
    compares the two signs. [1]_ gives the algorithm of its Appendix A.4 and A.5 for
    :math:`0 < k^2 < 1`, which leaves out the axis and the conductor; on the axis this
    function gives the limit of the expressions.

    References
    ----------
    .. [1] M. Ortner, P. Leitner and F. Slanovc, "Numerically Stable and
       Computationally Efficient Expression for the Magnetic Field of a Current
       Loop", Magnetism 3, 11 (2023), DOI 10.3390/magnetism3010002, Eqs. (5) and
       (14) to (19) and Appendix A.4 and A.5.

    Examples
    --------
    The field at the centre of a loop of radius 1 m carrying 1 A is
    :math:`\mu_0 I / (2 a)`:

    >>> import bforge
    >>> magnetic_field = bforge.loop_magnetic_field([[0, 0, 0]], 1.0, 1.0)
    >>> float(magnetic_field[0, 2])
    6.2832e-07
    """
    return _of_finite_current(_magnetic_field, position, coil_radius, coil_current)


def _of_finite_current(
    result: Callable[[Array, Array, Array], Array],
    position: ArrayLike,
    coil_radius: ArrayLike,
    coil_current: ArrayLike,
) -> Array:
    """Evaluate the field or the potential of a loop, and hold it where the current is not finite.

    Parameters
    ----------
    result : Callable[[Array, Array, Array], Array]
        The field or the potential at each point, of shape ``(N, 3)``, as a function
        of the three arguments that follow.
    position : ArrayLike
        Field points, in m, of shape ``(N, 3)``.
    coil_radius : ArrayLike
        Radius of the loop, in m, a scalar.
    coil_current : ArrayLike
        Current in the loop, in A, a scalar.

    Returns
    -------
    Array
        The result, of shape ``(N, 3)``. With a current that is not finite it is not
        finite either, and passes no derivative on: a product with such a current has
        it as its derivative.

    Raises
    ------
    ValueError
        If ``position`` does not have shape ``(N, 3)``.
    """
    is_finite_current = jnp.isfinite(jnp.asarray(coil_current, dtype=jnp.float64))
    return guarded(result, is_finite_current, position, coil_radius, coil_current, hold=True)


def _magnetic_field(position: Array, coil_radius: Array, coil_current: Array) -> Array:
    """Magnetic field of a circular current loop, as `loop_magnetic_field` gives it.

    Parameters
    ----------
    position : Array
        Field points, in m, of shape ``(N, 3)``.
    coil_radius : Array
        Radius of the loop, in m, a scalar.
    coil_current : Array
        Current in the loop, in A, a scalar.

    Returns
    -------
    Array
        The magnetic field at each point, in T, of shape ``(N, 3)``.

    Raises
    ------
    ValueError
        If ``position`` does not have shape ``(N, 3)``.
    """
    geometry = _loop_geometry(position, coil_radius)
    field_scale = MU_0 * coil_current / (8.0 * jnp.pi * geometry.radius)

    radial_integral = bulirsch_cel_tail(
        geometry.distance_sum,
        geometry.distance_product,
        1.0,
        2.0 * geometry.distance_product / geometry.distance_sum,
    )
    radial_field_over_radial_distance = (
        field_scale * geometry.height * 32.0 / geometry.distance_product**2 * radial_integral
    )

    axial_integral = bulirsch_cel_tail(
        geometry.distance_sum,
        geometry.distance_product,
        16.0 * geometry.radial_distance_squared - 8.0 * geometry.half_squared_distance_sum,
        8.0
        * geometry.distance_product
        * (4.0 * geometry.radial_distance_squared / geometry.distance_sum - geometry.distance_sum),
    )
    axial_field = -field_scale * 2.0 / geometry.distance_product**2 * axial_integral

    magnetic_field = jnp.stack(
        [
            radial_field_over_radial_distance * geometry.scaled_position[:, 0],
            radial_field_over_radial_distance * geometry.scaled_position[:, 1],
            axial_field,
        ],
        axis=-1,
    )
    return jnp.where(geometry.on_conductor[:, None], jnp.nan, magnetic_field)


def loop_vector_potential(
    position: ArrayLike, coil_radius: ArrayLike, coil_current: ArrayLike
) -> Array:
    r"""Magnetic vector potential of a circular current loop.

    The loop lies in the plane :math:`z = 0`, centred on the origin, and its current
    flows counter-clockwise seen from :math:`+z`.

    Parameters
    ----------
    position : ArrayLike
        Points at which to evaluate the potential, in m, of shape ``(N, 3)``.
    coil_radius : ArrayLike
        Radius of the loop, in m, a scalar. A negative value is treated as its
        absolute value. Zero gives ``nan``.
    coil_current : ArrayLike
        Current in the loop, in A, a scalar. A negative value reverses the potential.

    Returns
    -------
    Array
        The vector potential at each point, in T·m, of shape ``(N, 3)``, in the
        Coulomb gauge. A point within a few rounding errors of the conductor, where
        the potential diverges, gets ``nan``.

    Raises
    ------
    ValueError
        If ``position`` does not have shape ``(N, 3)``.

    Notes
    -----
    The potential has only an azimuthal component [1]_,

    .. math::

        A_\varphi = \frac{\mu_0 I a}{\pi \sqrt{a^2 + \rho^2 + z^2 + 2 a \rho}}\,
        \frac{(2 - k^2) K(k) - 2 E(k)}{k^2}, \qquad
        k^2 = \frac{4 a \rho}{(a + \rho)^2 + z^2},

    with :math:`K` and :math:`E` the complete elliptic integrals. The bracket loses
    all precision where :math:`k` is small, on the axis and far from the loop. It
    equals Bulirsch's integral :math:`\mathrm{cel}(q, 1, -1, 1)` with
    :math:`q^2 = 1 - k^2`, by the identity :math:`\lambda K + \mu E =
    \mathrm{cel}(q, 1, \lambda + \mu, \lambda + \mu q^2)` [2]_, and is evaluated in
    that form, with the first step of the algorithm taken in closed form as [2]_
    does for the field.

    References
    ----------
    .. [1] J. D. Jackson, Classical Electrodynamics, 3rd edition, Wiley (1999),
       Eq. (5.37).
    .. [2] M. Ortner, P. Leitner and F. Slanovc, "Numerically Stable and
       Computationally Efficient Expression for the Magnetic Field of a Current
       Loop", Magnetism 3, 11 (2023), DOI 10.3390/magnetism3010002, Eq. (14) and
       Appendix A.4.

    Examples
    --------
    The potential circles the axis in the direction of the current:

    >>> import bforge
    >>> vector_potential = bforge.loop_vector_potential([[0.5, 0, 0]], 1.0, 1.0)
    >>> float(vector_potential[0, 1])
    1.7463e-07
    """
    return _of_finite_current(_vector_potential, position, coil_radius, coil_current)


def _vector_potential(position: Array, coil_radius: Array, coil_current: Array) -> Array:
    """Vector potential of a circular current loop, as `loop_vector_potential` gives it.

    Parameters
    ----------
    position : Array
        Field points, in m, of shape ``(N, 3)``.
    coil_radius : Array
        Radius of the loop, in m, a scalar.
    coil_current : Array
        Current in the loop, in A, a scalar.

    Returns
    -------
    Array
        The vector potential at each point, in T·m, of shape ``(N, 3)``.

    Raises
    ------
    ValueError
        If ``position`` does not have shape ``(N, 3)``.
    """
    geometry = _loop_geometry(position, coil_radius)
    azimuthal_integral = bulirsch_cel_tail(
        geometry.distance_sum, geometry.distance_product, 0.0, 2.0 / geometry.distance_sum
    )
    azimuthal_potential_over_radial_distance = (
        MU_0 * coil_current / (2.0 * jnp.pi) * 8.0 * azimuthal_integral
    )
    vector_potential = jnp.stack(
        [
            -azimuthal_potential_over_radial_distance * geometry.scaled_position[:, 1],
            azimuthal_potential_over_radial_distance * geometry.scaled_position[:, 0],
            jnp.zeros_like(geometry.height),
        ],
        axis=-1,
    )
    return jnp.where(geometry.on_conductor[:, None], jnp.nan, vector_potential)


class _LoopGeometry(NamedTuple):
    """Geometry of ``N`` field points relative to a loop, in units of its radius.

    Each point has a nearest and a farthest point on the loop, at the distances
    ``d_1`` and ``d_2``. Every quantity here is unchanged when the two are exchanged,
    which makes it a smooth function of the Cartesian coordinates on the axis too.
    """

    radius: Array
    """Radius of the loop, in m, a scalar."""
    scaled_position: Array
    """Field points in units of the loop radius, of shape ``(N, 3)``."""
    height: Array
    """Height above the plane of the loop, in units of its radius, of shape ``(N,)``."""
    radial_distance_squared: Array
    """Squared distance from the axis, in units of the radius squared, of shape ``(N,)``."""
    half_squared_distance_sum: Array
    """``(d_1**2 + d_2**2) / 2``, in units of the radius squared, of shape ``(N,)``."""
    distance_product: Array
    """``d_1 * d_2``, in units of the radius squared, of shape ``(N,)``."""
    distance_sum: Array
    """``d_1 + d_2``, in units of the radius, of shape ``(N,)``."""
    on_conductor: Array
    """Whether each field point lies on the loop, to rounding, of shape ``(N,)``.

    Also true where the geometry is not finite or the radius is zero, so that a zero
    radius or a ``nan`` position gives ``nan`` in every component. The field and the
    potential are evaluated there too, with finite derivatives, before ``nan`` replaces
    them: the radius is 1 where it is zero, a point that is not finite is taken at the
    centre, and ``distance_product`` is 1 on the loop.
    """


def _loop_geometry(position: ArrayLike, coil_radius: ArrayLike) -> _LoopGeometry:
    """Compute what the field and the potential of a loop both need.

    Parameters
    ----------
    position : ArrayLike
        Field points, in m, of shape ``(N, 3)``.
    coil_radius : ArrayLike
        Radius of the loop, in m, a scalar.

    Returns
    -------
    _LoopGeometry
        The geometry of each field point relative to the loop.

    Raises
    ------
    ValueError
        If ``position`` does not have shape ``(N, 3)``.
    """
    radius = jnp.abs(jnp.asarray(coil_radius, dtype=jnp.float64))
    # A loop of zero radius has no geometry. It is given a radius of 1, which keeps what
    # follows and its derivatives finite, and counts every point as on the conductor.
    is_loop = radius > 0.0
    radius = jnp.where(is_loop, radius, 1.0)
    field_points = as_vectors(position, "position")
    is_point = jnp.all(jnp.isfinite(field_points), axis=-1)
    scaled_position = jnp.where(is_point[:, None], field_points, 0.0) / radius
    height = scaled_position[:, 2]
    radial_distance_squared = scaled_position[:, 0] ** 2 + scaled_position[:, 1] ** 2
    half_squared_distance_sum = height**2 + 1.0 + radial_distance_squared

    # The product d_1 d_2 has two forms. The first uses the radial distance itself and
    # stays accurate close to the conductor, but the square root has no derivative on
    # the axis. The second uses only the squared radial distance, so it is smooth on
    # the axis, but subtracts nearly equal numbers close to the conductor. Each is used
    # where it is good; the stand-in keeps the unused square root away from zero.
    near_axis = radial_distance_squared < _NEAR_AXIS_RADIAL_DISTANCE_SQUARED
    radial_distance = jnp.sqrt(jnp.where(near_axis, 1.0, radial_distance_squared))
    near_distance_squared = height**2 + (1.0 - radial_distance) ** 2
    far_distance_squared = height**2 + (1.0 + radial_distance) ** 2
    off_conductor = near_axis | (near_distance_squared > _ON_CONDUCTOR_TOLERANCE**2)
    is_regular = jnp.isfinite(half_squared_distance_sum) & is_loop & is_point
    on_conductor = ~(off_conductor & is_regular)
    distance_product = guarded(
        jnp.sqrt,
        ~on_conductor,
        jnp.where(
            near_axis,
            half_squared_distance_sum**2 - 4.0 * radial_distance_squared,
            near_distance_squared * far_distance_squared,
        ),
        otherwise=1.0,
    )
    return _LoopGeometry(
        radius=radius,
        scaled_position=scaled_position,
        height=height,
        radial_distance_squared=radial_distance_squared,
        half_squared_distance_sum=half_squared_distance_sum,
        distance_product=distance_product,
        distance_sum=jnp.sqrt(2.0 * half_squared_distance_sum + 2.0 * distance_product),
        on_conductor=on_conductor,
    )
