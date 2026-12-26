"""Magnetic field and vector potential of filamentary coils made of straight segments."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.lax import stop_gradient
from numpy.typing import ArrayLike

from bforge._guard import guarded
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
        makes a segment of zero length, which contributes nothing. The derivatives
        with respect to its two ends are the limits for a short segment.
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

    This is equivalent to Eq. (8) of [2]_, which holds at every point off the segment.
    Its numerator :math:`\mathbf{L} \times \mathbf{R}_i` stays accurate far from the
    segment. Its denominator :math:`(R_i + R_f)^2 - L^2` is rewritten as
    :math:`R_i R_f\, |\hat{\mathbf{u}}_i + \hat{\mathbf{u}}_f|^2`, which limits the
    relative error at a perpendicular distance :math:`s` beside a segment of length
    :math:`L` to the order of :math:`\epsilon L / s`, where :math:`\epsilon` is the
    machine epsilon.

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
       DOI 10.1063/1.1507589, Eq. (8).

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
    return _sum_over_segments(_segment_field, position, filament_vertices, coil_current)


def filament_vector_potential(
    position: ArrayLike, filament_vertices: ArrayLike, coil_current: ArrayLike
) -> Array:
    r"""Magnetic vector potential of a filamentary coil made of straight segments.

    The coil is the polyline that joins consecutive vertices, and the current flows
    from the first vertex to the last. To close the coil, repeat the first vertex at
    the end.

    Parameters
    ----------
    position : ArrayLike
        Points at which to evaluate the potential, in m, of shape ``(N, 3)``.
    filament_vertices : ArrayLike
        Vertices of the polyline, in m, of shape ``(M, 3)``. A single vertex is a
        coil with no segments and gives zero potential. A vertex repeated
        consecutively makes a segment of zero length, which contributes nothing. The
        derivatives with respect to its two ends are the limits for a short segment.
    coil_current : ArrayLike
        Current in the coil, in A, a scalar. A negative value reverses the potential.

    Returns
    -------
    Array
        The vector potential at each point, in T·m, of shape ``(N, 3)``. A point on
        the conductor, where the potential diverges, gets ``nan``, by the same rule
        as in `filament_magnetic_field`.

    Raises
    ------
    ValueError
        If ``position`` or ``filament_vertices`` does not have shape ``(N, 3)``.

    Notes
    -----
    The potential is the integral

    .. math::

        \mathbf{A}(\mathbf{r}) = \frac{\mu_0 I}{4 \pi}
        \int \frac{d\mathbf{r}'}{|\mathbf{r} - \mathbf{r}'|}

    along the polyline, whose curl is the Biot-Savart field. It has a closed form for
    each straight segment, Eq. (7) of [1]_, which holds at every point off the
    segment. With :math:`R_i` and :math:`R_f` the distances from
    the start and the end of a segment to the field point, and :math:`\mathbf{L}` the
    vector from its start to its end, of length :math:`L`, one segment gives

    .. math::

        \mathbf{A} = \frac{\mu_0 I}{4 \pi} \frac{\mathbf{L}}{L}
        \ln \frac{R_i + R_f + L}{R_i + R_f - L}.

    Two steps of this expression subtract nearly equal numbers, and are rewritten.
    The difference in the denominator is computed as

    .. math::

        R_i + R_f - L = \frac{R_i R_f\, |\hat{\mathbf{u}}_i + \hat{\mathbf{u}}_f|^2}
        {R_i + R_f + L},

    with :math:`\hat{\mathbf{u}}_i` and :math:`\hat{\mathbf{u}}_f` the unit vectors
    from the two ends to the field point, and the logarithm as
    :math:`\ln(1 + 2L / (R_i + R_f - L))`, which stays accurate far from the segment.

    The potential of an open polyline is not divergence-free; that of a closed coil
    is, which is the Coulomb gauge.

    References
    ----------
    .. [1] J. D. Hanson and S. P. Hirshman, "Compact expressions for the Biot-Savart
       fields of a filamentary segment", Phys. Plasmas 9, 4410 (2002),
       DOI 10.1063/1.1507589, Eq. (7).

    Examples
    --------
    The potential beside the middle of a straight wire points along its current:

    >>> import bforge
    >>> wire = [[0, 0, -1], [0, 0, 1]]
    >>> vector_potential = bforge.filament_vector_potential([[1, 0, 0]], wire, 1.0)
    >>> float(vector_potential[0, 2])
    1.7627e-07
    """
    return _sum_over_segments(_segment_potential, position, filament_vertices, coil_current)


def _sum_over_segments(
    segment_terms: Callable[["_SegmentGeometry"], Array],
    position: ArrayLike,
    filament_vertices: ArrayLike,
    coil_current: ArrayLike,
) -> Array:
    r"""Add up what the segments of a coil give at each field point.

    Parameters
    ----------
    segment_terms : Callable[[_SegmentGeometry], Array]
        Field or potential of each segment at each field point for a current of
        :math:`4 \pi / \mu_0`, of shape ``(N, M - 1, 3)``, as a function of the geometry.
        It must be finite where the geometry says that a point is on the conductor.
    position : ArrayLike
        Field points, in m, of shape ``(N, 3)``.
    filament_vertices : ArrayLike
        Vertices of the polyline, in m, of shape ``(M, 3)``.
    coil_current : ArrayLike
        Current in the coil, in A, a scalar.

    Returns
    -------
    Array
        The sum over the segments times :math:`\mu_0 I / (4 \pi)`, of shape ``(N, 3)``.
        A point on a segment and a point that is not finite get ``nan`` with
        derivatives of zero. With vertices or a current that are not finite the result
        is given as it comes out, and passes no derivative on: a product with such a
        quantity has it as its derivative.

    Raises
    ------
    ValueError
        If ``position`` or ``filament_vertices`` does not have shape ``(N, 3)``.
    """
    field_points = as_vectors(position, "position")
    vertices = as_vectors(filament_vertices, "filament_vertices")
    current = jnp.asarray(coil_current, dtype=jnp.float64)

    def _sum(held_points: Array, held_vertices: Array, held_current: Array) -> Array:
        """Return the sum over the segments, with nan for a point on the conductor."""
        # A point that is not finite is taken at the origin, where the sum and its
        # derivatives are finite, and gets nan as one on the conductor does. A coil
        # without segments has no field at such a point either.
        is_point = jnp.all(jnp.isfinite(held_points), axis=-1, keepdims=True)
        geometry = _segment_geometry(jnp.where(is_point, held_points, 0.0), held_vertices)
        total = MU_0 * held_current / (4.0 * jnp.pi) * jnp.sum(segment_terms(geometry), axis=1)
        has_no_result = jnp.any(geometry.on_conductor, axis=1) | (
            ~is_point & (held_vertices.shape[0] > 1)
        )
        return jnp.where(has_no_result, jnp.nan, total)

    is_finite_coil = jnp.all(jnp.isfinite(vertices)) & jnp.isfinite(current)
    return guarded(_sum, is_finite_coil, field_points, vertices, current, hold=True)


def _segment_field(geometry: "_SegmentGeometry") -> Array:
    r"""Magnetic field of each segment at each field point, without its prefactor.

    Parameters
    ----------
    geometry : _SegmentGeometry
        The geometry of each field point relative to each segment.

    Returns
    -------
    Array
        The field of `filament_magnetic_field` of each segment over
        :math:`\mu_0 I / (4 \pi)`, in m^-1, of shape ``(N, M - 1, 3)``.
    """
    segment_field: Array = (
        2.0
        * jnp.cross(geometry.segment_vector[None, :, :], geometry.start_direction)
        / geometry.end_distance
        * (1.0 / geometry.start_distance + 1.0 / geometry.end_distance)
        / geometry.direction_sum_squared
    )
    return segment_field


def _segment_potential(geometry: "_SegmentGeometry") -> Array:
    r"""Vector potential of each segment at each field point, without its prefactor.

    Parameters
    ----------
    geometry : _SegmentGeometry
        The geometry of each field point relative to each segment.

    Returns
    -------
    Array
        The potential of `filament_vector_potential` of each segment over
        :math:`\mu_0 I / (4 \pi)`, dimensionless, of shape ``(N, M - 1, 3)``.
    """
    # A segment of zero length is given a harmless stand-in before each operation whose
    # derivative is undefined at zero, so that gradients stay finite.
    length_squared = jnp.sum(geometry.segment_vector**2, axis=-1, keepdims=True)
    is_zero_length = length_squared == 0.0
    segment_length = jnp.where(
        is_zero_length, 0.0, jnp.sqrt(jnp.where(is_zero_length, 1.0, length_squared))
    )
    distance_excess = (
        geometry.start_distance
        * geometry.end_distance
        * geometry.direction_sum_squared
        / (geometry.start_distance + geometry.end_distance + segment_length)
    )
    logarithm_argument = jnp.where(is_zero_length, 1.0, 2.0 * segment_length / distance_excess)
    logarithm_over_argument = jnp.where(
        is_zero_length, 1.0, jnp.log1p(logarithm_argument) / logarithm_argument
    )
    segment_potential: Array = (
        geometry.segment_vector[None, :, :] * 2.0 / distance_excess * logarithm_over_argument
    )
    return segment_potential


class _SegmentGeometry(NamedTuple):
    """Geometry of every field point relative to every segment of a polyline.

    The first axis runs over the ``N`` field points and the second over the ``M - 1``
    segments. Where a field point lies on a segment, the directions, the distances and
    the squared sum are finite stand-ins that mean nothing: one is added to a squared
    distance of zero and to the squared sum. The field and the potential can then be
    evaluated there with finite derivatives before ``nan`` replaces them. A select in
    the place of each sum would do the same, and takes longer in reverse mode.
    """

    segment_vector: Array
    """Vector from the start of each segment to its end, in m, of shape ``(M - 1, 3)``."""
    start_direction: Array
    """Unit vector from the start of each segment to each field point, ``(N, M - 1, 3)``."""
    start_distance: Array
    """Distance from the start of each segment to each field point, in m, ``(N, M - 1, 1)``."""
    end_distance: Array
    """Distance from the end of each segment to each field point, in m, ``(N, M - 1, 1)``."""
    direction_sum_squared: Array
    """Squared norm of the sum of the two unit vectors of a segment, ``(N, M - 1, 1)``."""
    on_conductor: Array
    """Whether each field point lies on each segment or on an end of it, to rounding.

    Of shape ``(N, M - 1, 1)``.
    """


def _segment_geometry(position: Array, vertices: Array) -> _SegmentGeometry:
    """Compute what the field and the potential of a polyline both need.

    Parameters
    ----------
    position : Array
        Field points, in m, of shape ``(N, 3)``, each of them finite.
    vertices : Array
        Vertices of the polyline, in m, of shape ``(M, 3)``.

    Returns
    -------
    _SegmentGeometry
        The geometry of each field point relative to each segment.
    """
    to_field_point = position[:, None, :] - vertices[None, :, :]
    squared_distance: Array = _squared_norm(to_field_point)
    # A field point on a vertex has no direction from it. One is added to the squared
    # distance there, which makes the distance 1 and the direction zero, with finite
    # derivatives. Elsewhere zero is added, which changes nothing.
    on_vertex = squared_distance == 0.0
    distance = jnp.sqrt(squared_distance + jnp.where(on_vertex, 1.0, 0.0))
    direction = to_field_point / distance
    start_direction, end_direction = direction[:, :-1], direction[:, 1:]
    direction_sum_squared = jnp.sum((start_direction + end_direction) ** 2, axis=-1, keepdims=True)

    rounding_error = _direction_rounding_error(position, vertices, distance)
    segment_rounding_error = rounding_error[:, :-1] + rounding_error[:, 1:]
    on_segment = direction_sum_squared <= (_ON_CONDUCTOR_TOLERANCE * segment_rounding_error) ** 2
    on_conductor = on_segment | on_vertex[:, :-1] | on_vertex[:, 1:]
    return _SegmentGeometry(
        segment_vector=vertices[1:] - vertices[:-1],
        start_direction=start_direction,
        start_distance=distance[:, :-1],
        end_distance=distance[:, 1:],
        direction_sum_squared=direction_sum_squared + jnp.where(on_conductor, 1.0, 0.0),
        on_conductor=on_conductor,
    )


@jax.jit
def _squared_norm(vectors: Array) -> Array:
    """Squared norm of each vector.

    A sum of products that is compiled rounds differently from one whose steps are
    taken one by one. This one is compiled, as the same sum is inside
    ``jnp.linalg.norm``, so that a distance has the same last bit whether the caller is
    compiled or not. That bit decides whether a point within rounding of a segment
    counts as on it.

    Parameters
    ----------
    vectors : Array
        Vectors of shape ``(..., 3)``, in any units.

    Returns
    -------
    Array
        The squared norm of each vector, in the square of the units of ``vectors``, of
        shape ``(..., 1)``.
    """
    return jnp.sum(vectors * vectors, axis=-1, keepdims=True)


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
