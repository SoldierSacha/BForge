"""Bulirsch's algorithm for complete elliptic integrals."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

# The iteration converges quadratically. Eight passes reach 1e-15 for a complementary
# modulus as small as 1e-15, so ten leave a margin without a data-dependent stopping
# test, which automatic differentiation could not follow.
_ITERATION_COUNT = 10


def bulirsch_cel_tail(
    mean: ArrayLike, product: ArrayLike, sum_term: ArrayLike, cross_term: ArrayLike
) -> Array:
    r"""Finish Bulirsch's algorithm for the complete elliptic integral ``cel``.

    The integral is

    .. math::

        \mathrm{cel}(k_c, 1, c, s) = \int_0^{\pi/2}
        \frac{c \cos^2\varphi + s \sin^2\varphi}
        {\sqrt{\cos^2\varphi + k_c^2 \sin^2\varphi}}\, d\varphi .

    The first step of the algorithm forms :math:`1 + k_c`, :math:`k_c`,
    :math:`c + s` and :math:`2 (s + c k_c)`. The last two can subtract nearly equal
    numbers, so the caller supplies all four, in a form free of that cancellation,
    and this function runs the rest.

    The listings of [1]_ repeat the pass until a stopping test is met. This function
    makes ten passes whatever its arguments are, and has no stopping test. Section 10
    of ``docs/validation.md`` gives the error that a fixed number of passes leaves.

    Every pass keeps the degree of each quantity in a common scale
    :math:`\lambda`, so the caller may supply :math:`\lambda (1 + k_c)`,
    :math:`\lambda^2 k_c`, :math:`c + s` and :math:`2 \lambda (s + c k_c)`, and
    then receives the integral divided by :math:`\lambda`. This lets a caller whose
    modulus is a ratio of two lengths pass expressions that are symmetric in them.

    Parameters
    ----------
    mean : ArrayLike
        The scaled sum :math:`\lambda (1 + k_c)`, in the units of :math:`\lambda`.
    product : ArrayLike
        The scaled modulus :math:`\lambda^2 k_c`, in the units of :math:`\lambda^2`.
        Zero gives a result that is not the integral, which diverges there unless
        :math:`s = 0`.
    sum_term : ArrayLike
        The sum :math:`c + s`, in the units of the integral.
    cross_term : ArrayLike
        The scaled term :math:`2 \lambda (s + c k_c)`, in the units of the integral
        times those of :math:`\lambda`.

    Returns
    -------
    Array
        The integral divided by :math:`\lambda`, with the broadcast shape of the four
        arguments.

    References
    ----------
    .. [1] M. Ortner, P. Leitner and F. Slanovc, "Numerically Stable and
       Computationally Efficient Expression for the Magnetic Field of a Current
       Loop", Magnetism 3, 11 (2023), DOI 10.3390/magnetism3010002, Eq. (13) and
       Appendix A.3 to A.5.
    """
    mean_iterate = jnp.asarray(mean, dtype=jnp.float64)
    product_iterate = jnp.asarray(product, dtype=jnp.float64)
    sum_iterate = jnp.asarray(sum_term, dtype=jnp.float64)
    cross_iterate = jnp.asarray(cross_term, dtype=jnp.float64)
    denominator = mean_iterate
    for _ in range(_ITERATION_COUNT):
        modulus_iterate = 2.0 * jnp.sqrt(product_iterate)
        product_iterate = modulus_iterate * mean_iterate
        previous_sum = sum_iterate
        sum_iterate = sum_iterate + cross_iterate / denominator
        ratio = product_iterate / denominator
        cross_iterate = 2.0 * (cross_iterate + previous_sum * ratio)
        denominator = denominator + ratio
        mean_iterate = mean_iterate + modulus_iterate
    return (
        0.5
        * jnp.pi
        * (cross_iterate + sum_iterate * mean_iterate)
        / (mean_iterate * (mean_iterate + denominator))
    )
