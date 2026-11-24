"""Magnetic field of a circular current loop."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from bforge._validation import validate_vector_array
from bforge.constants import MU_0


def circular_loop_on_axis_field(
    position: ArrayLike, coil_radius: float, coil_current: float
) -> NDArray[np.float64]:
    r"""Magnetic field on the axis of a circular current loop.

    The loop is centred on the origin in the ``z = 0`` plane, so its axis is the
    z-axis. A positive ``coil_current`` flows counter-clockwise when seen from
    ``+z`` and gives a field along ``+z``.

    Parameters
    ----------
    position : array_like
        Field points in m, of shape ``(N, 3)``. The closed form holds only on the
        axis, where ``x`` and ``y`` are exactly zero.
    coil_radius : float
        Radius of the loop in m. Only its magnitude matters: the value is not
        validated, and a negative radius gives the same field as its absolute
        value.
    coil_current : float
        Current in the loop in A.

    Returns
    -------
    numpy.ndarray
        Magnetic field in T, of shape ``(N, 3)`` and dtype ``float64``. A point
        that is off the axis, where this closed form does not apply, gives a row
        of ``nan``. So does the origin when ``coil_radius`` is zero, because the
        field point is then on the conductor.

    Notes
    -----
    At the point ``(0, 0, z)`` on the axis of a loop of radius :math:`R` carrying
    a current :math:`I`, equation (5.41) of [1]_ gives

    .. math:: \mathbf{B} = \frac{\mu_0 I R^2}{2 (R^2 + z^2)^{3/2}} \, \hat{\mathbf{z}}.

    It is evaluated in the equivalent form :math:`\mu_0 I (R / d)^2 / (2 d)`,
    where :math:`d = \sqrt{R^2 + z^2}` is the distance from the field point to
    the conductor. This form never computes :math:`R^2` or :math:`d^3`, which
    overflow or underflow for very large or very small lengths. It is still
    inexact at some extremes: :math:`(R / d)^2` underflows when :math:`R / d` is
    below about 1e-154, and :math:`\mu_0 I / (2 d)` can overflow before it is
    multiplied by that factor.

    References
    ----------
    .. [1] D. J. Griffiths, "Introduction to Electrodynamics", 4th ed., Pearson
       (2013), Example 5.6, equation (5.41).

    Examples
    --------
    The field at the centre of a loop of radius 0.5 m carrying 1 kA, and one
    radius away from it along the axis:

    >>> import numpy as np
    >>> from bforge import circular_loop_on_axis_field
    >>> position = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]])
    >>> circular_loop_on_axis_field(position, coil_radius=0.5, coil_current=1.0e3)
    array([[0.        , 0.        , 0.00125664],
           [0.        , 0.        , 0.00044429]])
    """
    position = validate_vector_array(position, "position")
    conductor_distance = np.hypot(coil_radius, position[:, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        axial_field = (
            MU_0
            * coil_current
            / (2.0 * conductor_distance)
            * (coil_radius / conductor_distance) ** 2
        )
    is_off_axis = (position[:, 0] != 0.0) | (position[:, 1] != 0.0)
    magnetic_field = np.zeros_like(position)
    magnetic_field[:, 2] = axial_field
    magnetic_field[is_off_axis | np.isnan(axial_field)] = np.nan
    return magnetic_field
