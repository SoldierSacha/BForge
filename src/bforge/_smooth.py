"""A smooth minimum and a smooth maximum, shared by the models of a coil set."""

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import logsumexp
from numpy.typing import ArrayLike

from bforge._guard import guarded


@jax.custom_jvp
def _exponents(values: Array, length: Array) -> Array:
    r"""Exponents of the smooth minimum: minus the values over its length.

    Parameters
    ----------
    values : Array
        The values :math:`g_k`, in any units, of shape ``(K,)``.
    length : Array
        The smoothing length :math:`\ell`, in the units of ``values``, a scalar.

    Returns
    -------
    Array
        The exponents :math:`-g_k / \ell`, dimensionless, of shape ``(K,)``. Their
        derivative with respect to the length is given by `_exponents_derivative`.
    """
    return -values / length


@_exponents.defjvp
def _exponents_derivative(
    primals: tuple[Array, Array], tangents: tuple[Array, Array]
) -> tuple[Array, Array]:
    r"""Exponents of the smooth minimum and their change, for JAX to differentiate them.

    The change of an exponent is :math:`-\dot g_k / \ell + g_k \dot\ell / \ell^2`. For
    a value of ``inf`` the second term is taken as zero. In the derivative of the
    smooth minimum it is multiplied by the weight of the value, which is zero, and
    the product is zero in the limit of a large value: left as ``inf``, it would make
    the derivative with respect to the length ``nan``.

    Parameters
    ----------
    primals : tuple[Array, Array]
        The values, in any units and of shape ``(K,)``, and the smoothing length, in
        the units of the values, a scalar.
    tangents : tuple[Array, Array]
        The rates of change :math:`\dot g_k` of the values and :math:`\dot\ell` of the
        length, of the shapes and in the units of ``primals``.

    Returns
    -------
    tuple[Array, Array]
        The exponents and their rates of change, dimensionless, each of shape ``(K,)``.
    """
    values, length = primals
    values_rate, length_rate = tangents
    finite_values = jnp.where(values == jnp.inf, 0.0, values)
    change = -values_rate / length + finite_values / length**2 * length_rate
    return _exponents(values, length), change


def smooth_minimum(values: ArrayLike, smoothing_length: ArrayLike) -> Array:
    r"""Smooth minimum of a set of values, which an optimizer can differentiate.

    Parameters
    ----------
    values : ArrayLike
        The values, of any shape and in any units. A value of ``inf`` beside a finite
        one has no weight, in the result and in its derivatives.
    smoothing_length : ArrayLike
        Length :math:`\ell` over which the values near the smallest share its weight,
        in the units of ``values``, a scalar. Zero gives ``nan``, and a negative value
        has no meaning.

    Returns
    -------
    Array
        The smooth minimum, in the units of ``values``, a scalar. It is at most the
        smallest value and below it by at most :math:`\ell \ln K` for ``K`` values. No
        value, or values that are all ``inf``, give ``inf``, whose derivatives are
        ``inf`` or ``nan``, and a value of ``nan`` gives ``nan``.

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
    respect to a value is its weight :math:`w_k`, its exponential over the sum of the
    exponentials, Eq. (5) of [1]_, so the result follows the smallest value alone
    where the others are many lengths :math:`\ell` above it. The derivative of the
    first form with respect to the length is

    .. math::

        \frac{\partial g_\mathrm{smooth}}{\partial \ell}
        = \frac{1}{\ell} \left( g_\mathrm{smooth} - \sum_{k=1}^{K} w_k g_k \right),

    in which a value of ``inf`` has the weight zero and adds nothing. [1]_ attributes
    the function to G. Kreisselmeier and R. Steinhauser (IFAC Symposium on
    Computer-Aided Design of Control Systems, Zurich, 1979).

    References
    ----------
    .. [1] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3) to (6), https://ntrs.nasa.gov/citations/19890007408.
    """
    length = jnp.asarray(smoothing_length, dtype=jnp.float64)
    flat_values = jnp.ravel(jnp.asarray(values, dtype=jnp.float64))
    # A value of nan and a length of zero make the result nan, which then has no
    # derivative to pass on.
    return guarded(
        lambda defined_values, scale: -scale * logsumexp(_exponents(defined_values, scale)),
        ~jnp.any(jnp.isnan(flat_values)) & (length != 0.0),
        flat_values,
        length,
        hold=True,
    )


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
