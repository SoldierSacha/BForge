"""Magnetic field and vector potential of a circular current loop."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import ArrayLike

from bforge._elliptic import bulirsch_cel_tail
from bforge._validation import as_vectors
from bforge.constants import MU_0

# A point counts as lying on the loop when its distance from the conductor is below
# this many machine epsilons of the loop radius, which is the rounding error this
# module makes in that distance.
_ON_CONDUCTOR_TOLERANCE = 4.0 * float(np.finfo(np.float64).eps)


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
    :math:`\epsilon a / d`, with :math:`\epsilon` the machine epsilon. The factors of
    :math:`\bar\rho` that vanish on the axis are cancelled analytically here, so the
    axis needs no special case.

    The minus sign of :math:`B_z` is absent from Eq. (17b) of [1]_ as printed. It
    follows from Eqs. (5b) and (14) of the same paper, and it is the sign that gives
    :math:`B_z = +\mu_0 I / (2a)` at the centre of a counter-clockwise loop.

    References
    ----------
    .. [1] M. Ortner, P. Leitner and F. Slanovc, "Numerically Stable and
       Computationally Efficient Expression for the Magnetic Field of a Current
       Loop", Magnetism 3, 11 (2023), DOI 10.3390/magnetism3010002, Eqs. (15) to
       (17).

    Examples
    --------
    The field at the centre of a loop of radius 1 m carrying 1 A is
    :math:`\mu_0 I / (2 a)`:

    >>> import bforge
    >>> magnetic_field = bforge.loop_magnetic_field([[0, 0, 0]], 1.0, 1.0)
    >>> float(magnetic_field[0, 2])
    6.2832e-07
    """
    geometry = _loop_geometry(position, coil_radius)
    field_scale = MU_0 * jnp.asarray(coil_current) / (8.0 * jnp.pi * geometry.radius)
    root_modulus_ratio = jnp.sqrt(geometry.modulus_ratio)

    radial_integral = bulirsch_cel_tail(
        geometry.complementary_modulus,
        1.0,
        2.0 * geometry.complementary_modulus / (1.0 + geometry.complementary_modulus),
    )
    radial_field_over_radial_distance = (
        field_scale
        * geometry.height
        * root_modulus_ratio
        * geometry.modulus_ratio**2
        / geometry.complementary_modulus_squared
        * radial_integral
    )

    axial_integral = bulirsch_cel_tail(
        geometry.complementary_modulus,
        geometry.modulus_squared**2
        - geometry.modulus_ratio * (geometry.complementary_modulus_squared + 1.0),
        2.0
        * geometry.complementary_modulus
        * (
            geometry.modulus_squared**2 / (1.0 + geometry.complementary_modulus)
            - geometry.modulus_ratio * (geometry.complementary_modulus + 1.0)
        ),
    )
    axial_field = (
        -field_scale * root_modulus_ratio / geometry.complementary_modulus_squared * axial_integral
    )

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
    geometry = _loop_geometry(position, coil_radius)
    azimuthal_integral = bulirsch_cel_tail(
        geometry.complementary_modulus, 0.0, 2.0 / (1.0 + geometry.complementary_modulus)
    )
    azimuthal_potential_over_radial_distance = (
        MU_0
        * jnp.asarray(coil_current)
        / (2.0 * jnp.pi)
        * jnp.sqrt(geometry.modulus_ratio)
        * geometry.modulus_ratio
        * azimuthal_integral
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
    """Dimensionless geometry of ``N`` field points relative to a loop."""

    radius: Array
    """Radius of the loop, in m, a scalar."""
    scaled_position: Array
    """Field points in units of the loop radius, of shape ``(N, 3)``."""
    height: Array
    """Height above the plane of the loop, in units of its radius, of shape ``(N,)``."""
    modulus_squared: Array
    """The squared modulus ``k**2``, of shape ``(N,)``."""
    modulus_ratio: Array
    """``k**2`` divided by the radial distance in units of the radius, of shape ``(N,)``."""
    complementary_modulus_squared: Array
    """The squared complementary modulus ``q**2 = 1 - k**2``, of shape ``(N,)``."""
    complementary_modulus: Array
    """The complementary modulus ``q``, of shape ``(N,)``."""
    on_conductor: Array
    """Whether each field point lies on the loop, to rounding, of shape ``(N,)``.

    Also true where the geometry is not finite, so that a zero radius or a ``nan``
    position gives ``nan`` in every component.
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
        The dimensionless geometry of each field point relative to the loop.

    Raises
    ------
    ValueError
        If ``position`` does not have shape ``(N, 3)``.
    """
    radius = jnp.abs(jnp.asarray(coil_radius, dtype=jnp.float64))
    scaled_position = as_vectors(position, "position") / radius
    height = scaled_position[:, 2]

    # On the axis the square root has no derivative. The field is smooth there, and
    # every use of the radial distance below is even in it or multiplied by it, so the
    # stand-in gives the correct value and a zero, correct, first derivative.
    radial_distance_squared = scaled_position[:, 0] ** 2 + scaled_position[:, 1] ** 2
    on_axis = radial_distance_squared == 0.0
    radial_distance = jnp.where(
        on_axis, 0.0, jnp.sqrt(jnp.where(on_axis, 1.0, radial_distance_squared))
    )

    far_distance_squared = height**2 + (1.0 + radial_distance) ** 2
    near_distance_squared = height**2 + (1.0 - radial_distance) ** 2
    modulus_ratio = 4.0 / far_distance_squared
    complementary_modulus_squared = near_distance_squared / far_distance_squared
    return _LoopGeometry(
        radius=radius,
        scaled_position=scaled_position,
        height=height,
        modulus_squared=modulus_ratio * radial_distance,
        modulus_ratio=modulus_ratio,
        complementary_modulus_squared=complementary_modulus_squared,
        complementary_modulus=jnp.sqrt(complementary_modulus_squared),
        on_conductor=~(
            jnp.isfinite(near_distance_squared)
            & (near_distance_squared > _ON_CONDUCTOR_TOLERANCE**2)
        ),
    )
