"""Geometry of a toroidal plasma."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike


def torus_volume(major_radius: ArrayLike, minor_radius: ArrayLike) -> Array:
    r"""Volume of a torus with a circular cross-section.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the torus, in m.
    minor_radius : ArrayLike
        Minor radius of the torus, in m. For a stellarator, the average minor radius of
        the plasma.

    Returns
    -------
    Array
        The volume, in m^3, with the broadcast shape of the arguments. A negative major
        radius gives a negative volume. A minor radius larger than the major radius
        gives a number that is not the volume of a solid, because the disc then
        crosses the axis.

    Notes
    -----
    A disc of area :math:`\pi a^2` whose centre travels around a circle of length
    :math:`2 \pi R` sweeps the volume

    .. math::

        V = 2 \pi^2 R\, a^2

    (Pappus's centroid theorem). The plasma of a stellarator is not a circular torus;
    its average minor radius is the :math:`a` for which this expression gives its
    volume. The volume of a given configuration scales as :math:`R a^2` with its size
    [1]_.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (5).

    Examples
    --------
    >>> import bforge
    >>> float(bforge.torus_volume(12.74, 1.3))
    424.997
    """
    plasma_major_radius = jnp.asarray(major_radius, dtype=jnp.float64)
    plasma_minor_radius = jnp.asarray(minor_radius, dtype=jnp.float64)
    return 2.0 * jnp.pi**2 * plasma_major_radius * plasma_minor_radius * plasma_minor_radius
