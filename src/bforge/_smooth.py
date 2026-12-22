"""A smooth minimum and a smooth maximum, shared by the models of a coil set."""

import jax.numpy as jnp
from jax import Array
from jax.scipy.special import logsumexp
from numpy.typing import ArrayLike


def smooth_minimum(values: ArrayLike, smoothing_length: ArrayLike) -> Array:
    r"""Smooth minimum of a set of values, which an optimizer can differentiate.

    Parameters
    ----------
    values : ArrayLike
        The values, of any shape and in any units. A value of ``inf`` has no weight.
    smoothing_length : ArrayLike
        Length :math:`\ell` over which the values near the smallest share its weight,
        in the units of ``values``, a scalar. Zero gives ``nan``, and a negative value
        has no meaning.

    Returns
    -------
    Array
        The smooth minimum, in the units of ``values``, a scalar. It is at most the
        smallest value and below it by at most :math:`\ell \ln K` for ``K`` values. No
        value, or values that are all ``inf``, give ``inf``, and a value of ``nan``
        gives ``nan``.

    Notes
    -----
    With :math:`g_k` the values and :math:`g_\mathrm{min}` the smallest of them, the
    result is the Kreisselmeier-Steinhauser function of the values :math:`-g_k` with
    the multiplier :math:`1 / \ell`, Eq. (3) of [1]_, with its sign reversed:

    .. math::

        g_\mathrm{smooth} = -\ell \ln \sum_{k=1}^{K} e^{-g_k / \ell}
        = g_\mathrm{min} - \ell \ln \sum_{k=1}^{K} e^{-(g_k - g_\mathrm{min}) / \ell}.

    The second form, which is the one evaluated, takes no exponential of a large
    number. [1]_ prints that form as its Eq. (4), without the multiplier on the
    largest value in the exponent, and says that it gives the same results as Eq. (3).
    By Eq. (6) of [1]_,

    .. math::

        g_\mathrm{min} - \ell \ln K \le g_\mathrm{smooth} \le g_\mathrm{min},

    with the lower end reached where all the values are equal. The derivative with
    respect to a value is its exponential over the sum of the exponentials, Eq. (5) of
    [1]_, so the result follows the smallest value alone where the others are many
    lengths :math:`\ell` above it. [1]_ attributes the function to G. Kreisselmeier and
    R. Steinhauser (IFAC Symposium on Computer-Aided Design of Control Systems,
    Zurich, 1979).

    References
    ----------
    .. [1] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3) to (6), https://ntrs.nasa.gov/citations/19890007408.
    """
    length = jnp.asarray(smoothing_length, dtype=jnp.float64)
    exponent = -jnp.ravel(jnp.asarray(values, dtype=jnp.float64)) / length
    smooth: Array = -length * logsumexp(exponent)
    return smooth


def smooth_maximum(values: ArrayLike, smoothing_scale: ArrayLike) -> Array:
    r"""Smooth maximum of a set of values, which an optimizer can differentiate.

    Parameters
    ----------
    values : ArrayLike
        The values, of any shape and in any units. A value of ``-inf`` has no weight.
    smoothing_scale : ArrayLike
        Scale :math:`s` over which the values near the largest share its weight, in
        the units of ``values``, a scalar. Zero gives ``nan``, and a negative value
        has no meaning.

    Returns
    -------
    Array
        The smooth maximum, in the units of ``values``, a scalar. It is at least the
        largest value and above it by at most :math:`s \ln K` for ``K`` values. No
        value, or values that are all ``-inf``, give ``-inf``, and a value of ``nan``
        gives ``nan``.

    Notes
    -----
    With :math:`g_k` the values and :math:`g_\mathrm{max}` the largest of them, the
    result is the Kreisselmeier-Steinhauser function of the values with the
    multiplier :math:`1 / s`, Eq. (3) of [1]_:

    .. math::

        g_\mathrm{smooth} = s \ln \sum_{k=1}^{K} e^{g_k / s}
        = g_\mathrm{max} + s \ln \sum_{k=1}^{K} e^{(g_k - g_\mathrm{max}) / s}.

    By Eq. (6) of [1]_,

    .. math::

        g_\mathrm{max} \le g_\mathrm{smooth} \le g_\mathrm{max} + s \ln K,

    with the upper end reached where all the values are equal. It is minus the
    `smooth_minimum` of the negated values, which is how it is evaluated, and what is
    said there of its derivative holds here.

    References
    ----------
    .. [1] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3) and (6), https://ntrs.nasa.gov/citations/19890007408.
    """
    return -smooth_minimum(-jnp.asarray(values, dtype=jnp.float64), smoothing_scale)
