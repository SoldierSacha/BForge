"""The coils and currents of a whole stellarator from those of half a field period."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._validation import as_scalars, as_vector_sets
from bforge.curve import _curve_derivative

# A circle of radius 1 about the z axis, as the coefficients of a curve: its points are
# the cosine and the sine of evenly spaced angles.
_UNIT_CIRCLE = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
# The half turn about the x axis, which takes (x, y, z) to (x, -y, -z).
_HALF_TURN = jnp.asarray([1.0, -1.0, -1.0])


def symmetric_coil_set(coil_set_coefficients: ArrayLike, field_period_count: int) -> Array:
    r"""Every coil of a stellarator, from the coils of half a field period.

    A stellarator of :math:`N_p` field periods with the symmetry of a stellarator has
    :math:`2 N_p` copies of each coil of half a field period. The result is a
    ``coil_set_coefficients`` with all of them, to be used with the currents of
    `symmetric_coil_currents`.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``: for each of the ``C`` coils, the
        ``curve_coefficients`` of `curve_position`.
    field_period_count : int
        Number :math:`N_p` of field periods. A value below 1 gives no coils. It sets
        the shape of the result, so it must be a Python integer and not a traced value
        when the function is compiled.

    Returns
    -------
    Array
        The coefficients of every coil, in m, of shape ``(2 N_p C, M, 3)``. Coil
        ``2 C k + C f + i`` is the image of coil ``i`` in the field period ``k``, turned
        about the ``z`` axis alone for ``f = 0`` and then by half a turn about the ``x``
        axis for ``f = 1``. The first ``C`` coils are those given.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``.

    Notes
    -----
    With :math:`\mathsf{R}_k` the turn by :math:`2 \pi k / N_p` about the ``z`` axis
    and :math:`\mathsf{Q} = \mathrm{diag}(1, -1, -1)` the half turn about the ``x``
    axis, a coil with the centre line :math:`\mathbf{r}(\varphi)` and the current
    :math:`I` has the images

    .. math::

        \mathsf{R}_k \, \mathbf{r}(\varphi) \ \text{with the current} \ I, \qquad
        \mathsf{Q} \, \mathsf{R}_k \, \mathbf{r}(\varphi) \ \text{with the current} \ -I,

    for ``k`` from 0 to :math:`N_p - 1`. A map of the position that is linear acts on
    each row of coefficients as on a point, and the images keep the curve parameter of
    their coil.

    The field of all of them is the same after a turn of :math:`2 \pi / N_p` about the
    ``z`` axis and has the symmetry of a stellarator, Eqs. (332) to (334) of [1]_: in
    cylindrical coordinates,

    .. math::

        (B_R, B_\varphi, B_Z)(R, -\varphi, -Z) = (-B_R, B_\varphi, B_Z)(R, \varphi, Z).

    That is :math:`\mathbf{B}(\mathsf{Q} \mathbf{x}) = -\mathsf{Q} \, \mathbf{B}(\mathbf{x})`.
    Where a coil has the field :math:`\mathbf{B}_1(\mathbf{x})`, the same coil turned by
    :math:`\mathsf{Q}` with its current kept has the turned field
    :math:`\mathsf{Q} \, \mathbf{B}_1(\mathsf{Q} \mathbf{x})`, by the Biot-Savart law. With
    the current of the image reversed, the two together have the field
    :math:`\mathbf{B}_1(\mathbf{x}) - \mathsf{Q} \, \mathbf{B}_1(\mathsf{Q} \mathbf{x})`,
    which obeys that relation because :math:`\mathsf{Q}` is its own inverse.

    A turn by a whole number of quarter turns is exact: its cosine and sine are 0, 1 or
    -1 and not rounded values near them. The order of the coils is that of
    ``coils_via_symmetries`` of SIMSOPT [2]_.

    References
    ----------
    .. [1] L.-M. Imbert-Gérard, E. J. Paul and A. M. Wright, "An introduction to
       stellarators: from magnetic fields to symmetries and optimization",
       arXiv:1908.05360 (2020), Eqs. (332) to (334).
    .. [2] M. Landreman et al., "SIMSOPT: A flexible framework for stellarator
       optimization", J. Open Source Softw. 6, 3525 (2021), DOI 10.21105/joss.03525,
       function ``coils_via_symmetries`` in ``src/simsopt/field/coil.py``,
       https://github.com/hiddenSymmetries/simsopt.

    Examples
    --------
    One coil whose centre is at ``(1, 2, 3)`` m, with two field periods. The centres of
    its four images:

    >>> import bforge
    >>> coil = [[[1, 2, 3], [0, 0, 0.5], [0.5, 0, 0]]]
    >>> coil_set = bforge.symmetric_coil_set(coil, 2)
    >>> [[float(coordinate) for coordinate in centre] for centre in coil_set[:, 0]]
    [[1.0, 2.0, 3.0], [1.0, -2.0, -3.0], [-1.0, -2.0, 3.0], [-1.0, 2.0, -3.0]]
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    return _symmetric_images(coefficients, field_period_count)


def _symmetric_images(vector_sets: Array, field_period_count: int) -> Array:
    """Images of sets of vectors under the symmetries of a stellarator.

    Parameters
    ----------
    vector_sets : Array
        Sets of Cartesian vectors, of shape ``(C, M, 3)``, in any units: the rows of
        coefficients of each coil, or points, each as a set of one vector.
    field_period_count : int
        Number of field periods. A value below 1 gives no images.

    Returns
    -------
    Array
        The images, in the units of ``vector_sets``, of shape ``(2 N_p C, M, 3)``. Set
        ``2 C k + C f + i`` is the image of set ``i`` in the field period ``k``, turned
        about the ``z`` axis alone for ``f = 0`` and then by half a turn about the ``x``
        axis for ``f = 1``.
    """
    # The point k of the unit circle is (cos, sin, 0) of the angle of the field period
    # k, with a whole quarter turn exact.
    direction = _curve_derivative(_UNIT_CIRCLE, field_period_count, 0)
    cosine = direction[:, None, None, 0]
    sine = direction[:, None, None, 1]
    turned = jnp.stack(
        [
            cosine * vector_sets[None, :, :, 0] - sine * vector_sets[None, :, :, 1],
            sine * vector_sets[None, :, :, 0] + cosine * vector_sets[None, :, :, 1],
            jnp.broadcast_to(vector_sets[None, :, :, 2], cosine.shape[:1] + vector_sets.shape[:2]),
        ],
        axis=-1,
    )
    # The axes are the field period, whether the half turn is applied, the set, the
    # vector of the set and the coordinate.
    images = jnp.stack([turned, turned * _HALF_TURN], axis=1)
    image_count = 2 * direction.shape[0] * vector_sets.shape[0]
    return images.reshape((image_count, *vector_sets.shape[1:]))


def symmetric_coil_currents(coil_currents: ArrayLike, field_period_count: int) -> Array:
    r"""Electric current of every coil of a stellarator, from those of half a field period.

    The result is the ``coil_currents`` of the coils that `symmetric_coil_set` gives,
    in the same order.

    Parameters
    ----------
    coil_currents : ArrayLike
        Current in each coil of half a field period, in A, of shape ``(C,)``, each
        flowing in the direction of increasing curve parameter of its coil where it is
        positive.
    field_period_count : int
        Number :math:`N_p` of field periods. A value below 1 gives no currents. It
        sets the shape of the result, so it must be a Python integer and not a traced
        value when the function is compiled.

    Returns
    -------
    Array
        The current of every coil, in A, of shape ``(2 N_p C,)``: in each field period
        the ``C`` currents as given and then the same with their signs reversed.

    Raises
    ------
    ValueError
        If ``coil_currents`` does not have shape ``(C,)``.

    Notes
    -----
    An image of a coil under a turn about the ``z`` axis carries the current
    :math:`I` of its coil, and an image under that turn and the half turn about the
    ``x`` axis carries :math:`-I`, in the direction of increasing curve parameter.
    `symmetric_coil_set` says why: the field of the whole set then has the symmetry of
    a stellarator, Eqs. (332) to (334) of [1]_.

    References
    ----------
    .. [1] L.-M. Imbert-Gérard, E. J. Paul and A. M. Wright, "An introduction to
       stellarators: from magnetic fields to symmetries and optimization",
       arXiv:1908.05360 (2020), Eqs. (332) to (334).

    Examples
    --------
    Two coils in half a field period, with two field periods:

    >>> import bforge
    >>> currents = bforge.symmetric_coil_currents([3.0, -5.0], 2)
    >>> [float(current) for current in currents]
    [3.0, -5.0, -3.0, 5.0, 3.0, -5.0, -3.0, 5.0]
    """
    currents = as_scalars(coil_currents, "coil_currents")
    return jnp.tile(jnp.concatenate([currents, -currents]), max(field_period_count, 0))
