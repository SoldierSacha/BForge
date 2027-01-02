"""The field of a coil set, the forces on its coils, their peak field and their stress."""

import math

import jax
import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._guard import guarded
from bforge._validation import as_scalar_grid, as_scalar_set, as_vector_sets, as_vectors
from bforge.coil_force import (
    _CIRCULAR_REGULARIZATION,
    _regularized_magnetic_field,
    curve_force_per_length,
)
from bforge.constants import MU_0
from bforge.curve import _curve_derivative, _norm
from bforge.winding_pack import (
    _conductor_magnetic_field,
    _peak_over_places,
    _regularization_length,
    _surface_fractions,
    _surface_places,
)

# An index that no coil of a set has, for the field of all of them.
_NO_COIL = -1


def curve_set_magnetic_field(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    coil_currents: ArrayLike,
    position: ArrayLike,
) -> Array:
    r"""Magnetic field of a set of coils at given points.

    Each coil is a filament on its centre line, which is given by Fourier coefficients.
    With the coils of `symmetric_coil_set` and the points of `surface_position`, the
    result is the field that `squared_flux` takes.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, over which the
        integral along it is summed. A value below 1 gives a field of zero. It must be
        a Python integer and not a traced value when the function is compiled.
    coil_currents : ArrayLike
        Current in each coil, in A, of shape ``(C,)``, each flowing in the direction
        of increasing curve parameter of its coil where it is positive.
    position : ArrayLike
        Points at which to evaluate the field, in m, of shape ``(P, 3)``.

    Returns
    -------
    Array
        The magnetic field at each point, in T, of shape ``(P, 3)``. A point that is
        also a point of the grid of a coil gets ``inf`` or ``nan``. A point of a
        centre line between two points of its grid, where the field of a filament
        is infinite, gets a finite value that is no field: it grows with the
        logarithm of ``point_count``. Near a centre line the result is no field
        either, as the Notes say. No coils give a field of zero.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``,
        ``coil_currents`` does not have shape ``(C,)`` for the same number of coils
        ``C``, or ``position`` does not have shape ``(P, 3)``. One current is not
        repeated for every coil.

    Notes
    -----
    The field is the sum over the coils of the Biot-Savart integral along the centre
    line :math:`\mathbf{r}_j` of each, Eq. (8) of [1]_,

    .. math::

        \mathbf{B}(\mathbf{x}) = \sum_{j=1}^{C} \frac{\mu_0 I_j}{4 \pi} \int_0^{2 \pi}
        \frac{\mathbf{r}_j' \times (\mathbf{x} - \mathbf{r}_j)}
        {|\mathbf{x} - \mathbf{r}_j|^3} \, d\varphi,

    with a prime for the derivative with respect to the curve parameter
    :math:`\varphi`. The cross-section of a conductor changes its field at a point by
    the order of the squared ratio of its size to the distance of the point from the
    centre line, which is left out: the result holds outside the conductors and not
    inside one or at its surface.

    Near a centre line the sum is not a field. Within a few spacings of the points
    of a coil it has not converged, and its value depends on where the point falls
    between two of them. Within the cross-section of a conductor the field of a
    filament is not that of the conductor, however many points are taken. For a
    point near or inside a conductor, `winding_pack_magnetic_field` is the field of
    a coil inside its own rectangular conductor, and `winding_pack_set_peak_field`
    the largest field strength at the surface of each conductor of a set, in the
    field of all its coils.

    Each integral is summed over the uniform grid of its coil, as in
    `curve_set_force_per_length`. The sum converges geometrically with the number of
    points, at a rate set by the distance of the point from the coil, so a point that
    is near a coil needs more points than one far from it. Section 14.3 of
    ``docs/validation.md`` gives the size of its error. The sum has no divergence, to
    rounding, and no curl off the coils, to the error of the sum.

    The kernels of every coil at every point are held at once, so the memory needed
    grows as the product of the numbers of points, of coils and of points on a coil.

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eq. (8).

    Examples
    --------
    Two coaxial circular coils of radius 2 m, 2 m apart, with 1 MA each. At the middle
    of their axis each has the field
    :math:`\mu_0 I R^2 / (2 (R^2 + z^2)^{3/2}) = 0.2248` T along the axis:

    >>> import bforge
    >>> coil_set = [[[0, 0, -1], [0, 2, 0], [2, 0, 0]], [[0, 0, 1], [0, 2, 0], [2, 0, 0]]]
    >>> field = bforge.curve_set_magnetic_field(coil_set, 16, [1.0e6, 1.0e6], [[0, 0, 0]])
    >>> print(f"{float(field[0, 2]):.4f}")
    0.4496
    """
    coefficients, currents = _coil_set(coil_set_coefficients, coil_currents)
    field_points = as_vectors(position, "position")
    # One group of points, beside a coil that the set does not have: none is left out.
    field = _other_coils_magnetic_field(
        coefficients, point_count, currents, jnp.asarray([_NO_COIL]), field_points[None, :, :]
    )
    return field[0]


def curve_set_force_per_length(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    coil_currents: ArrayLike,
    conductor_radius: ArrayLike,
) -> Array:
    r"""Force per length on every coil of a set of coils with circular cross-sections.

    Each coil carries a uniform current density over a circular cross-section, along
    a centre line given by Fourier coefficients. The force on a coil is that of its
    own field and of the field of every other coil of the set.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil. They are both the
        points at which the force is given and the points over which every integral
        along a coil is summed. A value below 1 gives no points. It must be a Python
        integer and not a traced value when the function is compiled.
    coil_currents : ArrayLike
        Current in each coil, in A, of shape ``(C,)``, each flowing in the direction
        of increasing curve parameter of its coil where it is positive.
    conductor_radius : ArrayLike
        Radius of the circular cross-section of every conductor, in m, a scalar. The
        model holds where it is small compared with the radius of curvature of the
        centre lines and with the distance between two coils. Zero or a negative
        value gives ``nan``.

    Returns
    -------
    Array
        The force per length of coil at each point of each coil, in N/m, of shape
        ``(C, N, 3)``. It is perpendicular to the coil. A point of a coil that is also
        a point of the grid of another coil gets ``inf`` or ``nan``, and so does a
        point at which the derivative of the position is zero.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, or
        ``coil_currents`` does not have shape ``(C,)`` for the same number of coils
        ``C``. One current is not repeated for every coil.

    Notes
    -----
    The force per length on coil :math:`i`, with the current :math:`I_i` along its
    tangent :math:`\mathbf{t}_i`, is that of a filament, Eqs. (7) and (21) of [1]_,

    .. math::

        \frac{d\mathbf{F}_i}{d\ell} = I_i \, \mathbf{t}_i \times \Bigl(
        \mathbf{B}_{\mathrm{reg},i} + \sum_{j \ne i} \mathbf{B}_j(\mathbf{r}_i) \Bigr),

    in the regularized field :math:`\mathbf{B}_{\mathrm{reg},i}` of the coil itself,
    which is `curve_self_magnetic_field`, and in the field of every other coil on the
    centre line :math:`\mathbf{r}_i`. The field of another coil is that of a filament
    on its centre line :math:`\mathbf{r}_j`, Eq. (8) of [1]_,

    .. math::

        \mathbf{B}_j(\mathbf{x}) = \frac{\mu_0 I_j}{4 \pi} \int_0^{2 \pi}
        \frac{\mathbf{r}_j' \times (\mathbf{x} - \mathbf{r}_j)}
        {|\mathbf{x} - \mathbf{r}_j|^3} \, d\varphi,

    with a prime for the derivative with respect to the curve parameter
    :math:`\varphi`. The cross-section of the other coil changes its field at this
    coil by the order of the squared ratio of its size to the distance between the
    two, and the field varies across this conductor by its value times the size of
    the conductor over that distance. Both are left out.

    The integral is summed over the uniform grid of the other coil. The sum converges
    geometrically, at a rate set by the distance between the two coils, so coils that
    are close need more points than the same coils apart. Section 9.7 of
    ``docs/validation.md`` gives the size of its error. What `curve_self_magnetic_field`
    says of the sum for the field of the coil itself holds here.

    The forces that the coils exert on each other add up to zero, and the net force
    on a coil is the gradient of `coil_set_magnetic_energy` of the matrix of
    `curve_inductance_matrix` with respect to a displacement of that coil at constant
    currents, both to the error of the sums. The net force of a coil on itself is
    zero only to the order that `curve_self_force_per_length` states.

    References
    ----------
    .. [1] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eqs. (7), (8) and (21).

    Examples
    --------
    Two coaxial circular coils of radius 2 m, 1 m apart, with conductors of radius
    0.1 m and 1 MA each. Each is pushed outward, and they attract each other:

    >>> import bforge
    >>> coil_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 1], [0, 2, 0], [2, 0, 0]]]
    >>> force = bforge.curve_set_force_per_length(coil_set, 64, [1.0e6, 1.0e6], 0.1)
    >>> print(f"{float(force[0, 0, 0]):.0f} {float(force[0, 0, 2]):.0f}")
    301697 164676
    """
    regularization_length = math.sqrt(_CIRCULAR_REGULARIZATION) * jnp.asarray(
        conductor_radius, dtype=jnp.float64
    )
    return _set_force_per_length(
        coil_set_coefficients, point_count, coil_currents, regularization_length
    )


def winding_pack_set_force_per_length(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    coil_currents: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
) -> Array:
    r"""Force per length on every coil of a set of coils with rectangular cross-sections.

    Each coil carries a uniform current density over a rectangular cross-section,
    along a centre line given by Fourier coefficients. The force on a coil is that of
    its own field and of the field of every other coil of the set.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil. They are both the
        points at which the force is given and the points over which every integral
        along a coil is summed. A value below 1 gives no points. It must be a Python
        integer and not a traced value when the function is compiled.
    coil_currents : ArrayLike
        Current in each coil, in A, of shape ``(C,)``, each flowing in the direction
        of increasing curve parameter of its coil where it is positive.
    winding_pack_width : ArrayLike
        Length of one side of the rectangular cross-section of every conductor, in m,
        a scalar. The model holds where both sides are small compared with the radius
        of curvature of the centre lines and with the distance between two coils.
        Zero or a negative value gives ``nan``.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the other side, dimensionless, a
        scalar. Zero or a negative value gives ``nan``.

    Returns
    -------
    Array
        The force per length of coil at each point of each coil, in N/m, of shape
        ``(C, N, 3)``, with the singular cases of `curve_set_force_per_length`.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, or
        ``coil_currents`` does not have shape ``(C,)`` for the same number of coils
        ``C``.

    Notes
    -----
    The force per length on coil :math:`i` is, Eq. (14) of [1]_,

    .. math::

        \frac{d\mathbf{F}_i}{d\ell} = I_i \, \mathbf{t}_i \times \Bigl(
        \mathbf{B}_{\mathrm{reg},i} + \sum_{j \ne i} \mathbf{B}_j(\mathbf{r}_i) \Bigr),

    with :math:`\mathbf{B}_{\mathrm{reg},i}` the regularized field of the coil
    itself, which is `winding_pack_self_magnetic_field`. It is the expression of
    `curve_set_force_per_length` with that field in the place of
    `curve_self_magnetic_field`, and what is said there of the field of the other
    coils, of the sums over the uniform grid and of the net forces holds here.

    The force does not depend on the orientation of the rectangles about their
    tangents, and is the same when the two sides are exchanged.

    References
    ----------
    .. [1] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (14)
       and (15).

    Examples
    --------
    Two coaxial circular coils of radius 2 m, 1 m apart, with square winding packs of
    side 0.1 m and 1 MA each:

    >>> import bforge
    >>> coil_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 1], [0, 2, 0], [2, 0, 0]]]
    >>> force = bforge.winding_pack_set_force_per_length(coil_set, 64, [1.0e6, 1.0e6], 0.1, 1.0)
    >>> print(f"{float(force[0, 0, 0]):.0f} {float(force[0, 0, 2]):.0f}")
    329451 164676
    """
    regularization_length = _regularization_length(winding_pack_width, winding_pack_ratio)
    return _set_force_per_length(
        coil_set_coefficients, point_count, coil_currents, regularization_length
    )


def winding_pack_set_peak_field(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    coil_currents: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
    side_point_count: int,
) -> Array:
    r"""Largest magnetic field strength on each cross-section of every coil of a set.

    The coils have rectangular cross-sections. The field at a place on the surface of
    a conductor is that of its own coil there, `winding_pack_magnetic_field`, plus
    that of every other coil of the set at the same place. The largest value of the
    result is the ``peak_coil_field`` of the coil set.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, each the centre of
        one cross-section. They are also the points over which every integral along a
        coil is summed. A value below 1 gives no points. It must be a Python integer
        and not a traced value when the function is compiled.
    coil_currents : ArrayLike
        Current in each coil, in A, of shape ``(C,)``, each flowing in the direction
        of increasing curve parameter of its coil where it is positive.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along `winding_pack_normal`, in m,
        a scalar. The model holds where both sides are small compared with the radius
        of curvature of the centre lines and with the distance between two coils.
        Zero or a negative value gives ``nan``.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the side along
        `winding_pack_binormal`, dimensionless, a scalar. Zero or a negative value
        gives ``nan``.
    winding_pack_rotation : ArrayLike
        Angle by which each winding pack is turned about the tangent from the
        centroid frame of its coil, in rad, a scalar or one value for each point of
        each coil, of shape ``(C, N)``.
    side_point_count : int
        Number of places on each of the four sides of a cross-section at which the
        field is sampled, evenly spaced from corner to corner. A value below 2
        samples the four corners, each once. It must be a Python integer and not a traced
        value when the function is compiled.

    Returns
    -------
    Array
        The largest field strength among the sampled places of each cross-section of
        each coil, in T, of shape ``(C, N)``. A cross-section at which
        `winding_pack_magnetic_field` is ``nan`` gets ``nan``, and one with a sampled
        place on a point of the grid of another coil gets ``inf`` or ``nan``. Where the
        field is zero at a place, as without a current in any coil, its strength is not
        differentiable, and its derivative is returned as zero.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, if
        ``coil_currents`` does not have shape ``(C,)`` for the same number of coils
        ``C``, or if ``winding_pack_rotation`` is neither a scalar nor of a shape that
        broadcasts to ``(C, N)``.

    Notes
    -----
    At the place :math:`\mathbf{x}` on the surface of the conductor of coil
    :math:`i` the field is

    .. math::

        \mathbf{B}(\mathbf{x}) = \mathbf{B}_i(\mathbf{x})
        + \sum_{j \ne i} \mathbf{B}_j(\mathbf{x}),

    with :math:`\mathbf{B}_i` the field of the coil in its own conductor, Eq. (16) of
    [1]_, and :math:`\mathbf{B}_j` the field of a filament on the centre line of
    another coil, Eq. (8) of [2]_, summed over the uniform grid as in
    `curve_set_force_per_length`. The field strength is sampled on the surface alone,
    at the places of `winding_pack_peak_field`, for the reason given there, and the
    result approaches the maximum over the surface from below as
    ``side_point_count`` grows.

    `winding_pack_peak_field` takes the field of the other coils on the centre line
    and holds it uniform over a cross-section. Here it is evaluated at each place,
    which matters where the coils are closer than a few times the size of a winding
    pack. The cross-section of another coil changes its field by the order of the
    squared ratio of its size to the distance from its centre line, which is left
    out, so the result is not to be trusted where two conductors nearly touch.

    :math:`\mathbf{B}_i` is the field of a current along the tangent of the centre
    line. It lacks the field along the tangent, described in
    `winding_pack_magnetic_field`, that the turns of a wound conductor add where the
    frame of the winding pack twists. What is said there of the field strength holds
    here with the whole field for :math:`\mathbf{B}`. With
    :math:`b \, \mathbf{t}_i` a field that is left out, along the tangent
    :math:`\mathbf{t}_i` of the coil, the field strength changes by
    :math:`b \, \mathbf{t}_i \cdot \mathbf{B} / |\mathbf{B}|` to first order in
    :math:`b`, with either sign: :math:`\mathbf{B}` has a component along
    :math:`\mathbf{t}_i`, that of the field of the other coils and that which
    :math:`\mathbf{B}_i` has where the centre line does not lie in a plane. Section
    19.4 of ``docs/validation.md`` measures, on the coils of an optimized set, the
    field along the tangent of a bundle of filaments that fills the conductor and
    that of :math:`\mathbf{B}_i`, and what their difference changes of the field
    strength.

    References
    ----------
    .. [1] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eq. (16).
    .. [2] S. Hurwitz, M. Landreman and T. M. Antonsen, "Efficient calculation of the
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils", arXiv:2310.09313 (2023), Eq. (8).

    Examples
    --------
    Two coaxial circular coils of radius 2 m, 0.5 m apart, with 1 MA each in winding
    packs of 0.05 m along the normal by 0.1 m along the binormal, sampled at 9
    places on each side. One coil alone has 4.83 T:

    >>> import bforge
    >>> coil_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 0.5], [0, 2, 0], [2, 0, 0]]]
    >>> peak_field = bforge.winding_pack_set_peak_field(
    ...     coil_set, 64, [1.0e6, 1.0e6], 0.05, 0.5, 0.0, 9
    ... )
    >>> print(f"{float(peak_field[0, 0]):.2f}")
    5.18
    """
    coefficients, currents = _coil_set(coil_set_coefficients, coil_currents)
    rotation = as_scalar_grid(
        winding_pack_rotation, (coefficients.shape[0], max(point_count, 0)), "winding_pack_rotation"
    )
    winding_pack = (
        jnp.asarray(winding_pack_width, dtype=jnp.float64),
        jnp.asarray(winding_pack_ratio, dtype=jnp.float64),
        rotation,
    )
    field_strength = _first_coils_field_strength(
        coefficients, point_count, currents, winding_pack, side_point_count
    )
    return _peak_over_places(field_strength, 1)


def _first_coils_field_strength(
    coefficients: Array,
    point_count: int,
    coil_currents: Array,
    winding_pack: tuple[Array, Array, Array],
    side_point_count: int,
) -> Array:
    """Field strength at the sampled places of the conductors of the first coils of a set.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre lines of every coil, in m, of shape
        ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each
        coil.
    coil_currents : Array
        Current in each coil, in A, of shape ``(C,)``.
    winding_pack : tuple[Array, Array, Array]
        The width of the winding packs in m and its ratio to the other side, scalars,
        and the rotation of the pack at each point of each of the first ``F`` coils,
        in rad and of shape ``(F, N)``. The field is given on those coils.
    side_point_count : int
        Number ``S`` of places on each of the four sides of a cross-section.

    Returns
    -------
    Array
        The strength of the field of all ``C`` coils at each sampled place of each
        cross-section of the first ``F`` coils, in T, of shape ``(F, 4 S, N)``.
    """
    width, ratio, rotation = winding_pack
    first_coil_count = rotation.shape[0]
    grid_point_count = max(point_count, 0)
    normal_fraction, binormal_fraction = _surface_fractions(side_point_count)
    place_count = normal_fraction.shape[0]

    def field_and_places(curve: Array, current: Array, coil_rotation: Array) -> tuple[Array, Array]:
        """Field of one coil at the sampled places of its own conductor, and the places.

        Parameters
        ----------
        curve : Array
            Fourier coefficients of the centre line of the coil, in m, of shape
            ``(M, 3)``.
        current : Array
            Current in the coil, in A, a scalar.
        coil_rotation : Array
            Angle of its winding pack from the centroid frame, in rad, of shape
            ``(N,)``.

        Returns
        -------
        tuple[Array, Array]
            The field of the coil at each sampled place of each of its
            cross-sections, in T, and the position of each place, in m, both of shape
            ``(4 S, N, 3)`` for ``S`` places on a side.
        """
        own_field = _conductor_magnetic_field(
            curve,
            point_count,
            current,
            (width, ratio, coil_rotation),
            normal_fraction,
            binormal_fraction,
        )
        place = _surface_places(
            curve, point_count, (width, ratio, coil_rotation), normal_fraction, binormal_fraction
        )
        return own_field, place

    own_field, place = jax.vmap(field_and_places)(
        coefficients[:first_coil_count], coil_currents[:first_coil_count], rotation
    )
    other_field = _other_coils_magnetic_field(
        coefficients,
        point_count,
        coil_currents,
        jnp.repeat(jnp.arange(first_coil_count), place_count),
        place.reshape(first_coil_count * place_count, grid_point_count, 3),
    )
    return _norm(own_field + other_field.reshape(own_field.shape))


def winding_pack_set_stress(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    coil_currents: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
) -> Array:
    r"""Stress with which the force on each coil of a set presses on its insulation.

    The coils have rectangular winding packs. The force on a winding pack, from its
    own field and from that of every other coil of the set, is carried to the case of
    the coil through the ground insulation of the winding pack. The result is that
    force over the area of the insulation that bears it, in a simple model of a
    systems code.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, each the centre of
        one cross-section. They are also the points over which every integral along a
        coil is summed. A value below 1 gives no points. It must be a Python integer
        and not a traced value when the function is compiled.
    coil_currents : ArrayLike
        Current in each coil, in A, of shape ``(C,)``, each flowing in the direction
        of increasing curve parameter of its coil where it is positive.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along `winding_pack_normal`, in m,
        a scalar. The model holds where both sides are small compared with the radius
        of curvature of the centre lines and with the distance between two coils.
        Zero or a negative value gives ``nan``.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the side along
        `winding_pack_binormal`, dimensionless, a scalar. Zero or a negative value
        gives ``nan``.

    Returns
    -------
    Array
        The stress at each cross-section of each coil, in Pa, of shape ``(C, N)``. It
        is zero or positive, and ``inf`` or ``nan`` where
        `winding_pack_set_force_per_length` is. It is not differentiable where the
        force is zero, and its derivative is returned as zero there.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, or
        ``coil_currents`` does not have shape ``(C,)`` for the same number of coils
        ``C``.

    Notes
    -----
    With :math:`d\mathbf{F} / d\ell` the force per length of
    `winding_pack_set_force_per_length`, and :math:`b` the side of the winding pack
    along its binormal, the stress is, Eq. (44) of [1]_,

    .. math::

        \sigma = \frac{1}{b} \left| \frac{d\mathbf{F}}{d\ell} \right|.

    The force is taken to point towards the face of the winding pack that is away
    from the centroid of the coil, whose width is :math:`b`, and to press the whole
    winding pack on the insulation of that face, which the case holds in place. It is
    the largest value of a compressive stress that grows through the winding pack
    from nothing at the opposite face. With :math:`a` the other side, the same
    stress is the force per volume, averaged over the cross-section, times
    :math:`a`, which is how Eq. (45) of [1]_ and the plant's
    `peak_winding_pack_stress` write it.

    A force along the binormal bears on a face of width :math:`a` instead, so for it
    the result is off by the ratio of the sides. The stress in the case and in the
    structure that holds the coils against each other is not modelled: it needs the
    design of that structure [1]_.

    For a stack of circular turns that touch, as in a thin solenoid of field
    :math:`B_0`, the result is the magnetic pressure :math:`B_0^2 / (2 \mu_0)` on the
    winding. Were each turn to hold itself, without a case, its hoop stress would be
    that pressure times the radius of the turn over :math:`a`, Eqs. (16) and (17) of
    [2]_.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (44) and (45).
    .. [2] F. Toral, "Mechanical design of superconducting accelerator magnets", in
       Proceedings of the CAS-CERN Accelerator School: Superconductivity for
       Accelerators, CERN-2014-005, p. 293 (2014), DOI 10.5170/CERN-2014-005.293,
       arXiv:1501.02932, Eqs. (16) and (17).

    Examples
    --------
    Two coaxial circular coils of radius 2 m, 1 m apart, with square winding packs of
    side 0.1 m and 1 MA each:

    >>> import bforge
    >>> coil_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 1], [0, 2, 0], [2, 0, 0]]]
    >>> stress = bforge.winding_pack_set_stress(coil_set, 64, [1.0e6, 1.0e6], 0.1, 1.0)
    >>> print(f"{float(stress[0, 0]):.3e}")
    3.683e+06
    """
    force_per_length = winding_pack_set_force_per_length(
        coil_set_coefficients, point_count, coil_currents, winding_pack_width, winding_pack_ratio
    )
    force_strength = _norm(force_per_length)
    # A quotient of a force that is nan has a derivative with respect to the side that is.
    # The force is nan wherever a side is not above zero, so that such a side is covered.
    return guarded(
        lambda force, width, ratio: force / (width / ratio),
        ~jnp.isnan(force_strength),
        force_strength,
        winding_pack_width,
        winding_pack_ratio,
        otherwise=jnp.nan,
    )


def _coil_set(coil_set_coefficients: ArrayLike, coil_currents: ArrayLike) -> tuple[Array, Array]:
    """Validate the centre lines and the currents of a coil set.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``.
    coil_currents : ArrayLike
        Current in each coil, in A, of shape ``(C,)``.

    Returns
    -------
    tuple[Array, Array]
        The coefficients, in m and of shape ``(C, M, 3)``, and the currents, in A and
        of shape ``(C,)``, as ``float64`` arrays.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, or
        ``coil_currents`` does not have shape ``(C,)`` for the same ``C``.
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    currents = as_scalar_set(coil_currents, coefficients.shape[0], "coil_currents")
    return coefficients, currents


def _coil_set_derivative(coefficients: Array, point_count: int, derivative_order: int) -> Array:
    """Differentiate the Fourier series of every centre line of a coil set.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each
        coil.
    derivative_order : int
        How many times to differentiate. Zero gives the positions.

    Returns
    -------
    Array
        The derivative at each point of each coil, in m, of shape ``(C, N, 3)``.
    """
    derivative: Array = jax.vmap(
        lambda curve: _curve_derivative(curve, point_count, derivative_order)
    )(coefficients)
    return derivative


def _set_force_per_length(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    coil_currents: ArrayLike,
    regularization_length: Array,
) -> Array:
    r"""Force per length on every coil of a set whose self-fields are regularized.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each
        coil.
    coil_currents : ArrayLike
        Current in each coil, in A, of shape ``(C,)``.
    regularization_length : Array
        Length :math:`\lambda` whose square is added to the squared distance between
        two points of the same centre line, in m, a scalar. It is :math:`a e^{-1/4}`
        for a circular cross-section of radius :math:`a` and
        :math:`\sqrt{\delta a b}` for a rectangular one of sides :math:`a` and
        :math:`b`. Zero or a negative value gives ``nan``.

    Returns
    -------
    Array
        The force per length at each point of each coil, in N/m, of shape
        ``(C, N, 3)``.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, or
        ``coil_currents`` does not have shape ``(C,)`` for the same ``C``.
    """
    coefficients, currents = _coil_set(coil_set_coefficients, coil_currents)
    return _first_coils_force_per_length(
        coefficients, point_count, currents, regularization_length, coefficients.shape[0]
    )


def _first_coils_force_per_length(
    coefficients: Array,
    point_count: int,
    coil_currents: Array,
    regularization_length: Array,
    first_coil_count: int,
) -> Array:
    """Force per length on the first coils of a set, in the field of all its coils.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre lines of every coil, in m, of shape
        ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each
        coil.
    coil_currents : Array
        Current in each coil, in A, of shape ``(C,)``.
    regularization_length : Array
        Length whose square is added to the squared distance between two points of
        the same centre line, in m, a scalar, as for `_set_force_per_length`.
    first_coil_count : int
        Number ``F`` of coils, the first of the set, on which the force is given.

    Returns
    -------
    Array
        The force per length at each point of each of the first ``F`` coils, from its
        own field and from that of every other coil of the set, in N/m, of shape
        ``(F, N, 3)``.
    """
    first_coefficients = coefficients[:first_coil_count]
    first_currents = coil_currents[:first_coil_count]
    self_field: Array = jax.vmap(
        lambda curve, current: _regularized_magnetic_field(
            curve, point_count, current, regularization_length
        )
    )(first_coefficients, first_currents)
    other_field = _other_coils_magnetic_field(
        coefficients,
        point_count,
        coil_currents,
        jnp.arange(first_coil_count),
        _coil_set_derivative(first_coefficients, point_count, 0),
    )
    force_per_length: Array = jax.vmap(
        lambda curve, current, field: curve_force_per_length(curve, point_count, current, field)
    )(first_coefficients, first_currents, self_field + other_field)
    return force_per_length


def _other_coils_magnetic_field(
    coefficients: Array,
    point_count: int,
    coil_currents: Array,
    left_out_coil: Array,
    position: Array,
) -> Array:
    """Magnetic field of every coil of a set but one, at points beside that one.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each
        coil, over which the Biot-Savart integral along it is summed.
    coil_currents : Array
        Current in each coil, in A, of shape ``(C,)``.
    left_out_coil : Array
        For each of ``G`` groups of field points, the index of the coil whose field
        is left out, of shape ``(G,)``. An index that no coil has leaves out none.
    position : Array
        Field points of each group, in m, of shape ``(G, P, 3)``.

    Returns
    -------
    Array
        The field of the other coils at each field point, in T, of shape
        ``(G, P, 3)``. A field point on a point of the grid of one of those coils
        gets ``inf`` or ``nan``.
    """
    source_position = _coil_set_derivative(coefficients, point_count, 0)
    source_velocity = _coil_set_derivative(coefficients, point_count, 1)
    coil = jnp.arange(coefficients.shape[0])

    def kernel_sum(group: tuple[Array, Array]) -> Array:
        """Sum the Biot-Savart kernels of the other coils at the points of one group.

        Parameters
        ----------
        group : tuple[Array, Array]
            The index of the coil that is left out, and the field points, in m and of
            shape ``(P, 3)``.

        Returns
        -------
        Array
            The sum over the points of the other coils of the current times the
            kernel, in A/m, of shape ``(P, 3)``.
        """
        group_coil, group_position = group
        # The axes are the field point, the coil and the point of the coil.
        is_other = (coil != group_coil)[None, :, None]
        # A field point that is not finite is put at the origin, and its field replaced
        # by nan below: a product with it would pass a derivative of nan to the others.
        is_a_place = jnp.all(jnp.isfinite(group_position), axis=-1)
        place = jnp.where(is_a_place[:, None], group_position, 0.0)
        separation = place[:, None, None, :] - source_position[None, :, :, :]
        squared_separation = jnp.sum(separation**2, axis=-1)
        # The coil that is left out is given a distance of one, so that a field point
        # on it does not divide by zero, and no current. A field point on a point of
        # another coil is given that distance too, and its field replaced by nan below,
        # so that the division passes no derivative to the other field points.
        is_apart = is_other & (squared_separation > 0.0)
        kernel = (
            jnp.cross(source_velocity[None, :, :, :], separation)
            / jnp.where(is_apart, squared_separation, 1.0)[..., None] ** 1.5
        )
        weight = jnp.where(is_other, coil_currents[None, :, None], 0.0)
        field = jnp.sum(weight[..., None] * kernel, axis=(1, 2))
        is_on_a_coil = jnp.any(is_other & ~is_apart, axis=(1, 2))
        return jnp.where((is_a_place & ~is_on_a_coil)[:, None], field, jnp.nan)

    # One group at a time, so that the memory needed grows as the number of coils and
    # not as its square.
    weighted_kernel_sum: Array = jax.lax.map(kernel_sum, (left_out_coil, position))
    # The integral over a curve parameter is 2 pi times the mean over the grid.
    return MU_0 / (2.0 * max(point_count, 1)) * weighted_kernel_sum
