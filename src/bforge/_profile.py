"""Integrals over the radial profiles of a plasma."""

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
from jax import Array

# Gauss-Legendre points of the integrals over the profiles.
_QUADRATURE_ORDER = 64
_QUADRATURE_NODES, _QUADRATURE_WEIGHTS = np.polynomial.legendre.leggauss(_QUADRATURE_ORDER)


def profile_integral(exponent: Array, integrand: Callable[[Array], Array]) -> Array:
    r"""Integral over a profile of a power of its shape times a function of it.

    Parameters
    ----------
    exponent : Array
        Exponent :math:`a` of the shape, dimensionless, of any shape that broadcasts
        with the batch shape of ``integrand``.
    integrand : Callable[[Array], Array]
        Function :math:`f` of the shape :math:`u`. It is given an array of shape
        ``(64,)`` and returns an array whose last axis is that of :math:`u`, in its own
        units.

    Returns
    -------
    Array
        The integral, in the units of ``integrand``, with the broadcast shape of
        ``exponent`` and of the batch shape of ``integrand``.

    Notes
    -----
    The integral is

    .. math::

        \int_0^1 u^a f(u)\, du,

    with :math:`u = 1 - \rho^2` for the normalized minor radius :math:`\rho`, so that
    it is the volume average of :math:`(1 - \rho^2)^a f`. It is evaluated with 64
    Gauss-Legendre points after the substitution :math:`u = s^4`, which smooths the
    integrand where :math:`u` is small, at the plasma edge.
    """
    # u = s**4 with s between 0 and 1, so du = 4 s**3 ds.
    edge_coordinate = 0.5 * (_QUADRATURE_NODES + 1.0)
    edge_distance = jnp.asarray(edge_coordinate**4)
    return jnp.sum(
        0.5
        * _QUADRATURE_WEIGHTS
        * 4.0
        * edge_coordinate**3
        * edge_distance ** exponent[..., None]
        * integrand(edge_distance),
        axis=-1,
    )


def is_in_profile_domain(density_exponent: Array, temperature_exponent: Array) -> Array:
    """Find where neither profile of a plasma is infinite at its edge.

    Parameters
    ----------
    density_exponent : Array
        Exponent of the density profile, dimensionless.
    temperature_exponent : Array
        Exponent of the temperature profile, dimensionless.

    Returns
    -------
    Array
        Whether both exponents are zero or positive, with their broadcast shape. A
        negative exponent is a profile that is infinite at the plasma edge. The fixed
        points of `profile_integral` never reach the edge, so its sum over such a
        profile is finite and has no meaning.
    """
    return (density_exponent >= 0.0) & (temperature_exponent >= 0.0)
