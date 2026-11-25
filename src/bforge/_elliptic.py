"""Bulirsch's algorithm for complete elliptic integrals."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

# The iteration converges quadratically. Eight passes reach 1e-15 for a complementary
# modulus as small as 1e-15, so ten leave a margin without a data-dependent stopping
# test, which automatic differentiation could not follow.
_ITERATION_COUNT = 10


def bulirsch_cel_tail(
    complementary_modulus: ArrayLike, sum_term: ArrayLike, cross_term: ArrayLike
) -> Array:
    r"""Finish Bulirsch's algorithm for the complete elliptic integral ``cel``.

    The integral is

    .. math::

        \mathrm{cel}(k_c, 1, c, s) = \int_0^{\pi/2}
        \frac{c \cos^2\varphi + s \sin^2\varphi}
        {\sqrt{\cos^2\varphi + k_c^2 \sin^2\varphi}}\, d\varphi .

    The first step of the algorithm forms :math:`c + s` and :math:`2 (s + c k_c)`.
    Either can subtract nearly equal numbers, so the caller supplies both, in a form
    free of that cancellation, and this function runs the rest. The result is linear
    in the pair.

    Parameters
    ----------
    complementary_modulus : ArrayLike
        The complementary modulus :math:`k_c`, dimensionless, between 0 and 1. Zero
        gives a result that is not the integral, which diverges there unless
        :math:`s = 0`.
    sum_term : ArrayLike
        The sum :math:`c + s`, in the units of the integral.
    cross_term : ArrayLike
        The term :math:`2 (s + c k_c)`, in the units of the integral.

    Returns
    -------
    Array
        The integral, in the units of ``sum_term``, with the broadcast shape of the
        three arguments.

    References
    ----------
    .. [1] M. Ortner, P. Leitner and F. Slanovc, "Numerically Stable and
       Computationally Efficient Expression for the Magnetic Field of a Current
       Loop", Magnetism 3, 11 (2023), DOI 10.3390/magnetism3010002, Eq. (13) and
       Appendix A.3 to A.5.
    """
    modulus_iterate = jnp.asarray(complementary_modulus, dtype=jnp.float64)
    sum_iterate = jnp.asarray(sum_term, dtype=jnp.float64)
    cross_iterate = jnp.asarray(cross_term, dtype=jnp.float64)
    denominator = 1.0 + modulus_iterate
    mean = denominator
    product = modulus_iterate
    for _ in range(_ITERATION_COUNT):
        modulus_iterate = 2.0 * jnp.sqrt(product)
        product = modulus_iterate * mean
        previous_sum = sum_iterate
        sum_iterate = sum_iterate + cross_iterate / denominator
        ratio = product / denominator
        cross_iterate = 2.0 * (cross_iterate + previous_sum * ratio)
        denominator = denominator + ratio
        mean = mean + modulus_iterate
    return 0.5 * jnp.pi * (cross_iterate + sum_iterate * mean) / (mean * (mean + denominator))
