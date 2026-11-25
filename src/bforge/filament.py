"""Magnetic field of filamentary coils made of straight segments."""

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.lax import stop_gradient
from numpy.typing import ArrayLike

from bforge._validation import as_vectors
from bforge.constants import MU_0

# A point counts as lying on a segment when the sum of its two unit vectors is below
# this many times the bound on the rounding error this module makes in that sum. It
# covers a point that is exactly on a segment. A point that the caller computed to lie
# on a segment also carries the caller's rounding error and can fall outside it.
_ON_CONDUCTOR_TOLERANCE = 2.0
_FLOAT64_EPSILON = float(np.finfo(np.float64).eps)


def filament_magnetic_field(
    position: ArrayLike, filament_vertices: ArrayLike, coil_current: ArrayLike
) -> Array:
    r"""Magnetic field of a filamentary coil made of straight segments.

    The coil is the polyline that joins consecutive vertices, and the current flows
    from the first vertex to the last. To close the coil, repeat the first vertex at
    the end.

    Parameters
    ----------
    position : ArrayLike
        Points at which to evaluate the field, in m, of shape ``(N, 3)``.
    filament_vertices : ArrayLike
        Vertices of the polyline, in m, of shape ``(M, 3)``. A single vertex is a
        coil with no segments and gives zero field. A vertex repeated consecutively
        makes a segment of zero length, which contributes nothing.
    coil_current : ArrayLike
        Current in the coil, in A, a scalar. A negative value reverses the field.

    Returns
    -------
    Array
        The magnetic field at each point, in T, of shape ``(N, 3)``. A point that
        lies on a segment or on a vertex, where the field diverges, gets ``nan``.
        So does a point within a few rounding errors of the coordinates from a
        segment, which cannot be told from a point on it. A point that was computed
        to lie on a segment may be farther from it than that, and then gets the
        large finite field at its actual position.

    Raises
    ------
    ValueError
        If ``position`` or ``filament_vertices`` does not have shape ``(N, 3)``.

    Notes
    -----
    The field is the Biot-Savart integral [1]_ along the polyline,

    .. math::

        \mathbf{B}(\mathbf{r}) = \frac{\mu_0 I}{4 \pi}
        \int \frac{d\mathbf{r}' \times (\mathbf{r} - \mathbf{r}')}
        {|\mathbf{r} - \mathbf{r}'|^3},

    which has a closed form for each straight segment [2]_. With
    :math:`\mathbf{R}_i` and :math:`\mathbf{R}_f` the vectors from the start and the
    end of a segment to the field point, :math:`\hat{\mathbf{u}}_i` and
    :math:`\hat{\mathbf{u}}_f` their directions, and :math:`\mathbf{L}` the vector
    from the start of the segment to its end, one segment gives

    .. math::

        \mathbf{B} = \frac{\mu_0 I}{4 \pi}
        \frac{2\, \mathbf{L} \times \hat{\mathbf{u}}_i}
        {R_f\, |\hat{\mathbf{u}}_i + \hat{\mathbf{u}}_f|^2}
        \left( \frac{1}{R_i} + \frac{1}{R_f} \right).

    This is the expression of [2]_ rewritten in two places so that no step subtracts
    nearly equal numbers. Its numerator uses
    :math:`\mathbf{R}_i \times \mathbf{R}_f = \mathbf{L} \times \mathbf{R}_i`, which
    stays accurate far from the segment. Its denominator uses
    :math:`1 + \hat{\mathbf{u}}_i \cdot \hat{\mathbf{u}}_f
    = |\hat{\mathbf{u}}_i + \hat{\mathbf{u}}_f|^2 / 2`, which limits the relative
    error at a perpendicular distance :math:`s` beside a segment of length :math:`L`
    to the order of :math:`\epsilon L / s`, where :math:`\epsilon` is the machine
    epsilon.

    Far from a closed coil the fields of its segments nearly cancel, so the relative
    error of their sum grows as :math:`\epsilon r / a` at a distance :math:`r` from a
    coil of size :math:`a`.

    A polyline whose vertices lie on a smooth curve approximates the field of that
    curve with an error of second order in the number of segments [1]_.

    References
    ----------
    .. [1] N. McGreivy, C. Zhu, L. Gunderson and S. Hudson, "Computation of the
       Biot-Savart line integral with higher-order convergence using straight
       segments", arXiv:2105.12522 (2021), Eq. (1).
    .. [2] J. D. Hanson and S. P. Hirshman, "Compact expressions for the Biot-Savart
       fields of a filamentary segment", Phys. Plasmas 9, 4410 (2002),
       DOI 10.1063/1.1507589.

    Examples
    --------
    The field at the centre of a square loop of side 2 m carrying 1 A,
    :math:`\sqrt{2} \mu_0 I / \pi` along the loop normal:

    >>> import bforge
    >>> square = [[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0], [1, 1, 0]]
    >>> magnetic_field = bforge.filament_magnetic_field([[0, 0, 0]], square, 1.0)
    >>> float(magnetic_field[0, 2])
    5.6569e-07
    """
    field_points = as_vectors(position, "position")
    vertices = as_vectors(filament_vertices, "filament_vertices")

    to_field_point = field_points[:, None, :] - vertices[None, :, :]
    distance: Array = jnp.linalg.norm(to_field_point, axis=-1, keepdims=True)
    direction = to_field_point / distance
    start_direction, end_direction = direction[:, :-1], direction[:, 1:]
    start_distance, end_distance = distance[:, :-1], distance[:, 1:]

    direction_sum_squared = jnp.sum((start_direction + end_direction) ** 2, axis=-1, keepdims=True)
    segment_vector = vertices[1:] - vertices[:-1]
    segment_field = (
        2.0
        * jnp.cross(segment_vector[None, :, :], start_direction)
        / end_distance
        * (1.0 / start_distance + 1.0 / end_distance)
        / direction_sum_squared
    )

    rounding_error = _direction_rounding_error(field_points, vertices, distance)
    segment_rounding_error = rounding_error[:, :-1] + rounding_error[:, 1:]
    on_conductor = direction_sum_squared <= (_ON_CONDUCTOR_TOLERANCE * segment_rounding_error) ** 2
    segment_field = jnp.where(on_conductor, jnp.nan, segment_field)
    return MU_0 * jnp.asarray(coil_current) / (4.0 * jnp.pi) * jnp.sum(segment_field, axis=1)


def _direction_rounding_error(field_points: Array, vertices: Array, distance: Array) -> Array:
    """Bound the rounding error of each unit vector from a vertex to a field point.

    Subtracting two positions loses an absolute error of the machine epsilon times
    their magnitudes, which the division by their distance turns into a relative one.

    Parameters
    ----------
    field_points : Array
        Field points, in m, of shape ``(N, 3)``.
    vertices : Array
        Vertices, in m, of shape ``(M, 3)``.
    distance : Array
        Distance from each vertex to each field point, in m, of shape ``(N, M, 1)``.

    Returns
    -------
    Array
        The dimensionless error bound, of shape ``(N, M, 1)``. It carries no gradient.
    """
    coordinate_scale: Array = (
        jnp.linalg.norm(stop_gradient(field_points), axis=-1)[:, None, None]
        + jnp.linalg.norm(stop_gradient(vertices), axis=-1)[None, :, None]
    )
    return _FLOAT64_EPSILON * (1.0 + coordinate_scale / stop_gradient(distance))
