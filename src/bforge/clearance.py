"""Clearances between the coils of a set and from the coils to the plasma."""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._smooth import smooth_minimum
from bforge._validation import as_vector_sets, as_vectors
from bforge.coil_set import _coil_set_derivative
from bforge.curve import _norm
from bforge.winding_pack import _curvature_in_frame, _frame, _surface_fractions, _surface_places

# The gaps from points of shape ``(Q, 3)`` to the ``N`` boxes of one coil, of shape
# ``(Q, N)``, given the arrays that describe those boxes.
_GapFunction = Callable[[Array, tuple[Array, ...]], Array]


def curve_set_coil_distance(
    coil_set_coefficients: ArrayLike, point_count: int, smoothing_length: ArrayLike
) -> Array:
    r"""Smallest distance between the centre lines of two coils of a set, smoothed.

    The result is the ``coil_coil_distance`` of the coil set: a smooth minimum, which
    an optimizer can differentiate, of the distances from the centre line of each coil
    to that of every other coil.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil. The distances are
        taken from these points, and each centre line stands as ``N`` segments about
        them. A value below 1 gives ``inf``. It must be a Python integer and not a
        traced value when the function is compiled.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar: the distances that
        are within a few :math:`\ell` of the smallest share its weight. Zero gives
        ``nan``, and a negative value has no meaning.

    Returns
    -------
    Array
        The smooth minimum of the sampled distances, in m, a scalar. It is at most the
        smallest of them and below it by at most :math:`\ell \ln K`. A set of fewer
        than two coils gives ``inf``. A coil with a point at which the derivative of
        the position is zero gives ``nan``. Where two centre lines touch, the distance
        is zero and its derivative is returned as zero.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``.

    Notes
    -----
    A centre line stands as its tangent segments. The point of a coil at
    :math:`\mathbf{c}`, with the tangent :math:`\mathbf{t}`, carries the segment of
    half-length :math:`h = \Delta s / 2` along :math:`\mathbf{t}`, where
    :math:`\Delta s = 2 \pi |\mathbf{r}'| / N` is the spacing of the points along the
    coil. The distance from a point :math:`\mathbf{x}` to that segment is

    .. math::

        g = \sqrt{|\boldsymbol{\Delta} - w \, \mathbf{t}|^2 + \max(|w| - h, 0)^2},
        \qquad \boldsymbol{\Delta} = \mathbf{x} - \mathbf{c}, \quad
        w = \boldsymbol{\Delta} \cdot \mathbf{t}.

    The :math:`K = C (C - 1) N^2` distances :math:`g_k` from every point of each coil
    to every segment of every other coil enter the smooth minimum of Eqs. (3) and (4)
    of [1]_, which Eq. (6) of [1]_ bounds:

    .. math::

        d = g_\mathrm{min} - \ell \ln \sum_{k=1}^{K}
            e^{-(g_k - g_\mathrm{min}) / \ell}, \qquad
        g_\mathrm{min} - \ell \ln K \le d \le g_\mathrm{min}.

    The offset :math:`\ell \ln K` grows with the number of coils and of points, so a
    finer grid needs a shorter :math:`\ell` to keep it.

    The result is a lower bound of the smallest sampled distance, and not of the
    distance between the centre lines themselves. A tangent segment lies outside its
    curve, by up to :math:`\Delta s^2 \kappa / 8` at its ends, with :math:`\kappa` the
    curvature: the distance to a coil on the inside of the bend is too large by up to
    that, and the distance to one on the outside too small. The points of a coil also
    miss its nearest place, which makes the result too large: by up to
    :math:`\Delta s^2 / (8 g)` where the coil is straight and the distance is
    :math:`g`, and by up to :math:`\Delta s^2 \kappa / 8` more where it curves away
    from the other coil. A larger ``point_count`` reduces both, with its square.

    Section 12 of ``docs/validation.md`` compares the result with closed forms and with
    the exact minimum on the same samples.

    References
    ----------
    .. [1] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3), (4) and (6), https://ntrs.nasa.gov/citations/19890007408.

    Examples
    --------
    Two coaxial circular coils of radius 2 m, 0.5 m apart:

    >>> import bforge
    >>> coil_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 0.5], [0, 2, 0], [2, 0, 0]]]
    >>> print(f"{float(bforge.curve_set_coil_distance(coil_set, 64, 1.0e-6)):.4f}")
    0.5000
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    return _first_coils_distance(coefficients, point_count, smoothing_length, coefficients.shape[0])


def curve_set_plasma_distance(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    plasma_surface_position: ArrayLike,
    smoothing_length: ArrayLike,
) -> Array:
    r"""Smallest distance from the plasma to the centre line of a coil of a set, smoothed.

    The result is the ``coil_plasma_distance`` of a coil set, which the plant scales
    from a reference size: a smooth minimum, which an optimizer can differentiate, of
    the distances from points of the plasma surface to the centre line of every coil.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, about which each
        centre line stands as ``N`` segments. A value below 1 gives ``inf``. It must be
        a Python integer and not a traced value when the function is compiled.
    plasma_surface_position : ArrayLike
        Points of the last closed flux surface, in m, of shape ``(P, 3)``. The result
        knows the plasma at these points alone. No point gives ``inf``.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar: the distances that
        are within a few :math:`\ell` of the smallest share its weight. Zero gives
        ``nan``, and a negative value has no meaning.

    Returns
    -------
    Array
        The smooth minimum of the sampled distances, in m, a scalar. It is at most the
        smallest of them and below it by at most :math:`\ell \ln K`. No coil gives
        ``inf``. A coil with a point at which the derivative of the position is zero
        gives ``nan``. A point of the plasma on a centre line is at the distance zero,
        and the derivative of that distance is returned as zero.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, or
        ``plasma_surface_position`` does not have shape ``(P, 3)``.

    Notes
    -----
    The distance from a point of the plasma to a centre line is that of
    `curve_set_coil_distance`: the centre line stands as its ``N`` tangent segments.
    The :math:`K = P \, C \, N` distances :math:`g_k` from every point of the plasma to
    every segment of every coil enter the smooth minimum of Eqs. (3) and (4) of [1]_,
    which Eq. (6) of [1]_ bounds:

    .. math::

        d = g_\mathrm{min} - \ell \ln \sum_{k=1}^{K}
            e^{-(g_k - g_\mathrm{min}) / \ell}, \qquad
        g_\mathrm{min} - \ell \ln K \le d \le g_\mathrm{min}.

    The offset :math:`\ell \ln K` grows with the number of coils, of points of a coil
    and of points of the plasma, so finer grids need a shorter :math:`\ell` to keep it.

    The result is a lower bound of the smallest sampled distance, and not of the
    distance between the plasma and the centre lines themselves. A tangent segment lies
    outside its curve, by up to :math:`\Delta s^2 \kappa / 8` at its ends, with
    :math:`\Delta s = 2 \pi |\mathbf{r}'| / N` the spacing of the points of the coil
    and :math:`\kappa` its curvature. A coil around the plasma has the plasma on the
    inside of its bend, so the distance is too large by up to that. A larger
    ``point_count`` reduces it, with its square. The points of the plasma also miss its
    nearest place, which makes the result too large: by up to :math:`s^2 / (4 g)`
    where they are :math:`s` apart on a flat part of the surface at the distance
    :math:`g`, and by more where the surface curves away from the coil.

    Section 12 of ``docs/validation.md`` compares the result with a torus in closed
    form and with the exact minimum on the same samples.

    References
    ----------
    .. [1] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3), (4) and (6), https://ntrs.nasa.gov/citations/19890007408.

    Examples
    --------
    A circular coil of radius 2 m about two points that are 1 m from its axis:

    >>> import bforge
    >>> coil_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]]]
    >>> plasma = [[1, 0, 0], [0, 1, 0]]
    >>> print(f"{float(bforge.curve_set_plasma_distance(coil_set, 64, plasma, 1.0e-6)):.4f}")
    1.0000
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    plasma = as_vectors(plasma_surface_position, "plasma_surface_position")
    segments = _tangent_segments(coefficients, point_count)
    return _smallest_gap_to_points(plasma, segments, _segment_gaps, smoothing_length)


def winding_pack_set_coil_clearance(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
    side_point_count: int,
    smoothing_length: ArrayLike,
) -> Array:
    r"""Smallest gap between the winding packs of two coils of a set, smoothed.

    The coils have rectangular winding packs, each in the frame of `winding_pack_normal`
    and `winding_pack_binormal`. The result is the ``coil_coil_clearance`` of the coil
    set: a smooth minimum, which an optimizer can differentiate, of the gaps from the
    surface of each winding pack to every other winding pack. It is negative where two
    winding packs overlap.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, each the centre of
        one cross-section. The gaps are taken from places on these cross-sections, and
        each winding pack stands as ``N`` boxes about them. A value below 1 gives
        ``inf``. It must be a Python integer and not a traced value when the function
        is compiled.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along `winding_pack_normal`, in m, a
        scalar. The boxes stand for the winding pack where both sides are small
        compared with the radius of curvature of the centre line. Zero gives
        `curve_set_coil_distance` less :math:`\ell \ln(4 S)`, and a negative value has
        no meaning.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the side along
        `winding_pack_binormal`, dimensionless, a scalar. Zero, for which that side
        has no end, and a negative value have no meaning.
    winding_pack_rotation : ArrayLike
        Angle by which each winding pack is turned about the tangent from the
        centroid frame of its coil, in rad, a scalar or one value for each point of
        each coil, of shape ``(C, N)``.
    side_point_count : int
        Number ``S`` of places on each of the four sides of a cross-section from which
        the gaps are taken, evenly spaced from corner to corner. A value below 2 takes
        the four corners, each once. It must be a Python integer and not a traced value
        when the function is compiled.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar: the gaps that are
        within a few :math:`\ell` of the smallest share its weight. Zero gives ``nan``,
        and a negative value has no meaning.

    Returns
    -------
    Array
        The smooth minimum of the sampled gaps, in m, a scalar. It is at most the
        smallest of them and below it by at most :math:`\ell \ln K`. A set of fewer
        than two coils gives ``inf``. A coil with a cross-section at which
        `winding_pack_normal` is ``nan`` gives ``nan``.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, or
        ``winding_pack_rotation`` is neither a scalar nor of a shape that broadcasts
        to ``(C, N)``.

    Notes
    -----
    Each of the ``N`` cross-sections of a coil stands for the part of its winding pack
    that is nearer to it than to its neighbours: a straight box about the centre
    :math:`\mathbf{c}` of the cross-section, with the tangent :math:`\mathbf{t}`, the
    normal :math:`\mathbf{p}` and the binormal :math:`\mathbf{q}` of the winding pack
    there, the sides :math:`a` and :math:`b` of the cross-section, Eq. (6) of [2]_,
    and the half-length

    .. math::

        h = \frac{\Delta s}{2} \left( 1 + \frac{a}{2} |\kappa_1|
            + \frac{b}{2} |\kappa_2| \right), \qquad
        \Delta s = \frac{2 \pi |\mathbf{r}'|}{N},

    where :math:`\Delta s` is the spacing of the cross-sections along the centre line
    and :math:`\kappa_1` and :math:`\kappa_2` are the parts of its curvature along
    :math:`\mathbf{p}` and :math:`\mathbf{q}`. The factor is that of Eq. (9) of [2]_
    at the corner on the outside of the bend, where the cross-sections are farthest
    apart, so that neighbouring boxes meet there. With
    :math:`\boldsymbol{\Delta} = \mathbf{x} - \mathbf{c}` the vector to a point
    :math:`\mathbf{x}`, the gap from the point to the box is

    .. math::

        g = \sqrt{\max(e_u, 0)^2 + \max(e_v, 0)^2 + e_w^2}
            + \min(\max(e_u, e_v), 0) \, \max(1 - e_w / h, 0),

    .. math::

        e_w = \max(|\boldsymbol{\Delta} \cdot \mathbf{t}| - h, 0), \qquad
        e_u = |\boldsymbol{\Delta} \cdot \mathbf{p}| - \frac{a}{2}, \qquad
        e_v = |\boldsymbol{\Delta} \cdot \mathbf{q}| - \frac{b}{2}.

    The first term is the distance to the box. The second makes the gap of a point
    inside the box negative, by its depth below the nearest side, and fades beyond the
    ends of the box, so that the gap is continuous and a constraint on the result has a
    gradient where two winding packs overlap. The boxes and the sign inside them are a
    choice of this function and have no source.

    The gaps :math:`g_k` are taken from the :math:`4 S` places on every cross-section
    of each coil to every box of every other coil, :math:`K = 4 S \, C (C - 1) N^2` in
    all. They enter the smooth minimum of Eqs. (3) and (4) of [1]_, which Eq. (6) of
    [1]_ bounds:

    .. math::

        d = g_\mathrm{min} - \ell \ln \sum_{k=1}^{K}
            e^{-(g_k - g_\mathrm{min}) / \ell}, \qquad
        g_\mathrm{min} - \ell \ln K \le d \le g_\mathrm{min}.

    The offset :math:`\ell \ln K` grows with the number of coils, of points and of
    places on a side, so finer grids need a shorter :math:`\ell` to keep it.

    The result is a lower bound of the smallest sampled gap, and not of the gap
    between the winding packs themselves, which a box leaves between two
    cross-sections. Where the centre line bends, with the curvature :math:`\kappa`, the
    winding pack reaches beyond the boxes on the inside of the bend by up to
    :math:`\Delta s^2 \kappa / 8`, so a gap there is too large by up to that, and the
    boxes reach beyond the winding pack on the outside by up to
    :math:`(\Delta s^2 \kappa / 8) (1 + \kappa D)^2`, with :math:`D` half the diagonal
    of the cross-section, so a gap there is too small. Where the frame turns about the
    tangent at the rate :math:`\omega` per length, a corner of the winding pack reaches
    beyond the boxes by up to :math:`|\omega| \Delta s / 4` times the shorter side, and
    the corners of the boxes beyond the winding pack by that times the longer side. The
    sampled places also miss the nearest place of a surface, which makes the result too
    large: by up to about the square of their spacing over eight times the gap, along
    the coil and across a side, where one winding pack crosses the other, and by less
    where two faces run side by side. A larger ``point_count`` reduces all of these,
    and a larger ``side_point_count`` the last.

    The gap is that between winding packs. The insulation and the case of the plant's
    `coil_thickness` are not in it: a design asks for a clearance that leaves room for
    them. A coil is not compared with itself.

    Section 12 of ``docs/validation.md`` compares the result with closed forms, the
    boxes with the winding pack, and the result with the exact minimum on the same
    samples.

    References
    ----------
    .. [1] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3), (4) and (6), https://ntrs.nasa.gov/citations/19890007408.
    .. [2] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (6) and
       (9).

    Examples
    --------
    Two coaxial circular coils of radius 2 m, 0.5 m apart, with winding packs of 0.1 m
    along the normal by 0.2 m along the binormal, which is along the axis:

    >>> import bforge
    >>> coil_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 0.5], [0, 2, 0], [2, 0, 0]]]
    >>> clearance = bforge.winding_pack_set_coil_clearance(coil_set, 64, 0.1, 0.5, 0.0, 3, 1.0e-6)
    >>> print(f"{float(clearance):.4f}")
    0.3000
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    coil_count = coefficients.shape[0]
    winding_pack = _winding_pack(
        coil_count, point_count, winding_pack_width, winding_pack_ratio, winding_pack_rotation
    )
    return _first_coils_clearance(
        coefficients, point_count, winding_pack, side_point_count, smoothing_length, coil_count
    )


def winding_pack_set_plasma_clearance(
    coil_set_coefficients: ArrayLike,
    point_count: int,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
    plasma_surface_position: ArrayLike,
    smoothing_length: ArrayLike,
) -> Array:
    r"""Smallest gap between the plasma and the winding pack of a coil of a set, smoothed.

    The coils have rectangular winding packs, each in the frame of `winding_pack_normal`
    and `winding_pack_binormal`. The result is the ``coil_plasma_clearance`` of the
    coil set: a smooth minimum, which an optimizer can differentiate, of the gaps from
    points of the plasma surface to every winding pack. It is negative where a point of
    the plasma is inside a winding pack.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, each the centre of
        one cross-section, about which each winding pack stands as ``N`` boxes. A value
        below 1 gives ``inf``. It must be a Python integer and not a traced value when
        the function is compiled.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along `winding_pack_normal`, in m, a
        scalar. The boxes stand for the winding pack where both sides are small
        compared with the radius of curvature of the centre line. Zero gives
        `curve_set_plasma_distance`, and a negative value has no meaning.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the side along
        `winding_pack_binormal`, dimensionless, a scalar. Zero, for which that side
        has no end, and a negative value have no meaning.
    winding_pack_rotation : ArrayLike
        Angle by which each winding pack is turned about the tangent from the
        centroid frame of its coil, in rad, a scalar or one value for each point of
        each coil, of shape ``(C, N)``.
    plasma_surface_position : ArrayLike
        Points of the last closed flux surface, in m, of shape ``(P, 3)``. The result
        knows the plasma at these points alone. No point gives ``inf``.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar: the gaps that are
        within a few :math:`\ell` of the smallest share its weight. Zero gives ``nan``,
        and a negative value has no meaning.

    Returns
    -------
    Array
        The smooth minimum of the sampled gaps, in m, a scalar. It is at most the
        smallest of them and below it by at most :math:`\ell \ln K`. No coil gives
        ``inf``. A coil with a cross-section at which `winding_pack_normal` is ``nan``
        gives ``nan``.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, if
        ``plasma_surface_position`` does not have shape ``(P, 3)``, or if
        ``winding_pack_rotation`` is neither a scalar nor of a shape that broadcasts
        to ``(C, N)``.

    Notes
    -----
    The gap from a point to a winding pack is that of `winding_pack_set_coil_clearance`:
    each cross-section of a coil stands as a straight box with the sides of the winding
    pack, Eqs. (6) and (9) of [2]_, and the gap is the distance to the box, or minus
    the depth inside it. The :math:`K = P \, C \, N` gaps :math:`g_k` from every point
    of the plasma to every box of every coil enter the smooth minimum of Eqs. (3) and
    (4) of [1]_, which Eq. (6) of [1]_ bounds:

    .. math::

        d = g_\mathrm{min} - \ell \ln \sum_{k=1}^{K}
            e^{-(g_k - g_\mathrm{min}) / \ell}, \qquad
        g_\mathrm{min} - \ell \ln K \le d \le g_\mathrm{min}.

    The offset :math:`\ell \ln K` grows with the number of coils, of points of a coil
    and of points of the plasma, so finer grids need a shorter :math:`\ell` to keep it.

    The result is a lower bound of the smallest sampled gap, and not of the gap between
    the plasma and the winding packs themselves, which a box leaves between two
    cross-sections. A coil around the plasma has it on the inside of its bend, where
    the winding pack reaches beyond the boxes by up to :math:`\Delta s^2 \kappa / 8`,
    with :math:`\Delta s = 2 \pi |\mathbf{r}'| / N` the spacing of the cross-sections
    and :math:`\kappa` the curvature of the centre line: the gap is too large by up to
    that. Where the frame turns about the tangent at the rate :math:`\omega` per
    length, a corner of the winding pack reaches beyond the boxes by up to
    :math:`|\omega| \Delta s / 4` times the shorter side of the cross-section. On the
    outside of a bend, and at the corners of the boxes, the gap is too small, as
    `winding_pack_set_coil_clearance` states. A larger ``point_count`` reduces all of
    these. The points of the plasma also miss its nearest place, which makes the
    result too large: by up to :math:`s^2 / (4 g)` where they are :math:`s` apart on a
    flat part of the surface at the gap :math:`g`, and by more where the surface
    curves away from the coil.

    The gap is that to the winding pack. The layers of `required_coil_distance` between
    the plasma and the winding pack are not in it: a design asks for a clearance that
    leaves room for them.

    Section 12 of ``docs/validation.md`` compares the result with a torus in closed
    form, the boxes with the winding pack, and the result with the exact minimum on the
    same samples.

    References
    ----------
    .. [1] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3), (4) and (6), https://ntrs.nasa.gov/citations/19890007408.
    .. [2] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (6) and
       (9).

    Examples
    --------
    A circular coil of radius 2 m, with a winding pack of 0.1 m along the normal by
    0.2 m, about two points that are 1 m from its axis:

    >>> import bforge
    >>> coil_set = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]]]
    >>> plasma = [[1, 0, 0], [0, 1, 0]]
    >>> clearance = bforge.winding_pack_set_plasma_clearance(
    ...     coil_set, 64, 0.1, 0.5, 0.0, plasma, 1.0e-6
    ... )
    >>> print(f"{float(clearance):.4f}")
    0.9500
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    plasma = as_vectors(plasma_surface_position, "plasma_surface_position")
    width, ratio, rotation = _winding_pack(
        coefficients.shape[0],
        point_count,
        winding_pack_width,
        winding_pack_ratio,
        winding_pack_rotation,
    )
    half_sides = (0.5 * width, 0.5 * width / ratio)
    return _smallest_gap_to_points(
        plasma,
        _winding_pack_boxes(coefficients, point_count, half_sides, rotation),
        partial(_box_gaps, half_sides=half_sides),
        smoothing_length,
    )


def _first_coils_distance(
    coefficients: Array, point_count: int, smoothing_length: ArrayLike, first_coil_count: int
) -> Array:
    """Smooth minimum of the distances from the first centre lines of a set to the others.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre lines of every coil, in m, of shape
        ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each coil.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.
    first_coil_count : int
        Number ``F`` of coils, the first of the set, from whose points the distances
        are taken.

    Returns
    -------
    Array
        The smooth minimum of the distances from every point of each of the first
        ``F`` coils to every tangent segment of every other coil of the set, in m, a
        scalar. With ``F = C`` it is `curve_set_coil_distance`.
    """
    segments = _tangent_segments(coefficients, point_count)
    return _smallest_gap_between_coils(
        segments[0][:first_coil_count], segments, _segment_gaps, smoothing_length
    )


def _first_coils_clearance(
    coefficients: Array,
    point_count: int,
    winding_pack: tuple[Array, Array, Array],
    side_point_count: int,
    smoothing_length: ArrayLike,
    first_coil_count: int,
) -> Array:
    """Smooth minimum of the gaps from the first winding packs of a set to the others.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre lines of every coil, in m, of shape
        ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each coil.
    winding_pack : tuple[Array, Array, Array]
        The width of the winding packs in m and its ratio to the other side, scalars,
        and the rotation of the pack at each point of each coil, in rad and of shape
        ``(C, N)``.
    side_point_count : int
        Number ``S`` of places on each of the four sides of a cross-section.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.
    first_coil_count : int
        Number ``F`` of coils, the first of the set, from the surface of whose winding
        packs the gaps are taken.

    Returns
    -------
    Array
        The smooth minimum of the gaps from every sampled place of each of the first
        ``F`` winding packs to every box of every other coil of the set, in m, a
        scalar. With ``F = C`` it is `winding_pack_set_coil_clearance`.
    """
    width, ratio, rotation = winding_pack
    normal_fraction, binormal_fraction = _surface_fractions(side_point_count)
    place: Array = jax.vmap(
        lambda curve, coil_rotation: _surface_places(
            curve, point_count, (width, ratio, coil_rotation), normal_fraction, binormal_fraction
        )
    )(coefficients[:first_coil_count], rotation[:first_coil_count])
    place_count = normal_fraction.shape[0] * max(point_count, 0)
    half_sides = (0.5 * width, 0.5 * width / ratio)
    return _smallest_gap_between_coils(
        place.reshape(first_coil_count, place_count, 3),
        _winding_pack_boxes(coefficients, point_count, half_sides, rotation),
        partial(_box_gaps, half_sides=half_sides),
        smoothing_length,
    )


def _winding_pack(
    coil_count: int,
    point_count: int,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
) -> tuple[Array, Array, Array]:
    """Width, ratio and rotation of the winding packs of a coil set, as arrays.

    Parameters
    ----------
    coil_count : int
        Number ``C`` of coils.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each coil.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along its normal, in m, a scalar.
    winding_pack_ratio : ArrayLike
        The width over the length of the other side, dimensionless, a scalar.
    winding_pack_rotation : ArrayLike
        Angle of each winding pack from the centroid frame of its coil, in rad, a
        scalar or of shape ``(C, N)``.

    Returns
    -------
    tuple[Array, Array, Array]
        The width in m and the ratio, both scalars, and the rotation in rad, of shape
        ``(C, N)``.

    Raises
    ------
    ValueError
        If ``winding_pack_rotation`` does not broadcast to the shape ``(C, N)``.
    """
    rotation = jnp.broadcast_to(
        jnp.asarray(winding_pack_rotation, dtype=jnp.float64), (coil_count, max(point_count, 0))
    )
    return (
        jnp.asarray(winding_pack_width, dtype=jnp.float64),
        jnp.asarray(winding_pack_ratio, dtype=jnp.float64),
        rotation,
    )


def _tangent_segments(coefficients: Array, point_count: int) -> tuple[Array, Array, Array]:
    """Segments of the tangents of the centre lines of a coil set, one about each point.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each coil.

    Returns
    -------
    tuple[Array, Array, Array]
        The centre of each segment, in m and of shape ``(C, N, 3)``, its unit tangent,
        of shape ``(C, N, 3)``, and its half-length, half the spacing of the points
        along the coil, in m and of shape ``(C, N)``.
    """
    velocity = _coil_set_derivative(coefficients, point_count, 1)
    speed = _norm(velocity)
    return (
        _coil_set_derivative(coefficients, point_count, 0),
        velocity / speed[..., None],
        jnp.pi * speed / max(point_count, 1),
    )


def _winding_pack_boxes(
    coefficients: Array, point_count: int, half_sides: tuple[Array, Array], rotation: Array
) -> tuple[Array, Array, Array, Array, Array]:
    """Boxes that stand for the winding packs of a coil set, one about each cross-section.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each coil.
    half_sides : tuple[Array, Array]
        Half the side of a cross-section along its normal and half the side along its
        binormal, in m, scalars.
    rotation : Array
        Angle of each winding pack from the centroid frame of its coil, in rad, of
        shape ``(C, N)``.

    Returns
    -------
    tuple[Array, Array, Array, Array, Array]
        The centre of each box, in m, its unit tangent, normal and binormal, each of
        shape ``(C, N, 3)``, and its half-length along the tangent, in m and of shape
        ``(C, N)``: half the spacing of the cross-sections at the corner where they
        are farthest apart, Eq. (9) of arXiv:2310.12087.
    """
    half_width, half_height = half_sides
    centre, tangent, half_spacing = _tangent_segments(coefficients, point_count)
    _, normal, binormal = jax.vmap(
        lambda curve, coil_rotation: _frame(curve, point_count, coil_rotation)
    )(coefficients, rotation)
    normal_curvature, binormal_curvature = _curvature_in_frame(
        _coil_set_derivative(coefficients, point_count, 1),
        _coil_set_derivative(coefficients, point_count, 2),
        normal,
        binormal,
    )
    stretch = (
        1.0 + half_width * jnp.abs(normal_curvature) + half_height * jnp.abs(binormal_curvature)
    )
    return centre, tangent, normal, binormal, half_spacing * stretch


def _segment_gaps(position: Array, segments: tuple[Array, ...]) -> Array:
    """Distance from points to the tangent segments of one centre line.

    Parameters
    ----------
    position : Array
        The points, in m, of shape ``(Q, 3)``.
    segments : tuple[Array, ...]
        The centre of each segment, in m and of shape ``(N, 3)``, its unit tangent, of
        shape ``(N, 3)``, and its half-length, in m and of shape ``(N,)``.

    Returns
    -------
    Array
        The distance from each point to each segment, in m, of shape ``(Q, N)``. Its
        derivative is returned as zero where the distance is zero.
    """
    centre, tangent, half_length = segments
    separation = position[:, None, :] - centre[None, :, :]
    along = jnp.sum(separation * tangent, axis=-1)
    across = separation - along[..., None] * tangent
    beyond_the_end = jnp.maximum(jnp.abs(along) - half_length, 0.0)
    return _root(jnp.sum(across**2, axis=-1) + beyond_the_end**2)


def _box_gaps(position: Array, boxes: tuple[Array, ...], half_sides: tuple[Array, Array]) -> Array:
    """Gap from points to the boxes of one winding pack, negative inside a box.

    Parameters
    ----------
    position : Array
        The points, in m, of shape ``(Q, 3)``.
    boxes : tuple[Array, ...]
        The centre of each box, in m, its unit tangent, normal and binormal, each of
        shape ``(N, 3)``, and its half-length along the tangent, in m and of shape
        ``(N,)``.
    half_sides : tuple[Array, Array]
        Half the side of a box along its normal and half the side along its binormal,
        in m, scalars.

    Returns
    -------
    Array
        The gap from each point to each box, in m, of shape ``(Q, N)``: the distance to
        the box for a point outside it, and minus the depth below its nearest side for
        a point inside, fading beyond the ends of the box.
    """
    centre, tangent, normal, binormal, half_length = boxes
    half_width, half_height = half_sides
    separation = position[:, None, :] - centre[None, :, :]
    beyond_the_end = jnp.maximum(jnp.abs(jnp.sum(separation * tangent, axis=-1)) - half_length, 0.0)
    beyond_the_normal_side = jnp.abs(jnp.sum(separation * normal, axis=-1)) - half_width
    beyond_the_binormal_side = jnp.abs(jnp.sum(separation * binormal, axis=-1)) - half_height
    outside = _root(
        jnp.maximum(beyond_the_normal_side, 0.0) ** 2
        + jnp.maximum(beyond_the_binormal_side, 0.0) ** 2
        + beyond_the_end**2
    )
    depth = jnp.minimum(jnp.maximum(beyond_the_normal_side, beyond_the_binormal_side), 0.0)
    return outside + depth * jnp.maximum(1.0 - beyond_the_end / half_length, 0.0)


def _root(squared_distance: Array) -> Array:
    """Square root whose derivative at zero is zero.

    Parameters
    ----------
    squared_distance : Array
        Squares of distances, in m^2, of any shape. None is negative.

    Returns
    -------
    Array
        The distances, in m, of the same shape. A ``nan`` stays ``nan``.
    """
    is_positive = squared_distance > 0.0
    return jnp.where(
        is_positive, jnp.sqrt(jnp.where(is_positive, squared_distance, 1.0)), squared_distance
    )


def _smallest_gap_between_coils(
    position: Array, boxes: tuple[Array, ...], gaps: _GapFunction, smoothing_length: ArrayLike
) -> Array:
    """Smooth minimum of the gaps from points of each coil to the boxes of the other coils.

    Parameters
    ----------
    position : Array
        Points of each of the first ``F`` coils, in m, of shape ``(F, Q, 3)``.
    boxes : tuple[Array, ...]
        Arrays that describe the boxes of all ``C`` coils, each with the coils along
        its first axis.
    gaps : _GapFunction
        Function that gives the gaps from points to the boxes of one coil, in m.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.

    Returns
    -------
    Array
        The smooth minimum over every point of each of the first ``F`` coils and every
        box of every other coil, in m, a scalar. Fewer than two coils give ``inf``.
    """
    first_coils = jnp.arange(position.shape[0])
    coil = jnp.arange(boxes[0].shape[0])

    def gap_of_coil(first: tuple[Array, Array]) -> Array:
        """Smooth minimum of the gaps from the points of one coil to the other coils.

        Parameters
        ----------
        first : tuple[Array, Array]
            The index of the coil, and its points, in m and of shape ``(Q, 3)``.

        Returns
        -------
        Array
            The smooth minimum, in m, a scalar.
        """
        first_coil, first_position = first

        def gap_to_coil(second: tuple[Array, tuple[Array, ...]]) -> Array:
            """Smooth minimum of the gaps from those points to the boxes of one coil.

            Parameters
            ----------
            second : tuple[Array, tuple[Array, ...]]
                The index of the coil, and the arrays that describe its boxes.

            Returns
            -------
            Array
                The smooth minimum, in m, a scalar, and ``inf`` for the coil that the
                points are on.
            """
            second_coil, second_boxes = second
            gap = smooth_minimum(gaps(first_position, second_boxes), smoothing_length)
            return jnp.where(first_coil == second_coil, jnp.inf, gap)

        # One coil at a time, so that the memory needed does not grow with the number
        # of coils.
        gap_to_each_coil: Array = jax.lax.map(gap_to_coil, (coil, boxes))
        return smooth_minimum(gap_to_each_coil, smoothing_length)

    gap_of_each_coil: Array = jax.lax.map(gap_of_coil, (first_coils, position))
    return smooth_minimum(gap_of_each_coil, smoothing_length)


def _smallest_gap_to_points(
    position: Array, boxes: tuple[Array, ...], gaps: _GapFunction, smoothing_length: ArrayLike
) -> Array:
    """Smooth minimum of the gaps from given points to the boxes of every coil.

    Parameters
    ----------
    position : Array
        The points, in m, of shape ``(P, 3)``.
    boxes : tuple[Array, ...]
        Arrays that describe the boxes of the coils, each with the coils along its
        first axis.
    gaps : _GapFunction
        Function that gives the gaps from points to the boxes of one coil, in m.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.

    Returns
    -------
    Array
        The smooth minimum over every point and every box of every coil, in m, a
        scalar. No point, and no coil, give ``inf``.
    """
    # One coil at a time, so that the memory needed does not grow with the number of
    # coils.
    gap_to_each_coil: Array = jax.lax.map(
        lambda coil_boxes: smooth_minimum(gaps(position, coil_boxes), smoothing_length), boxes
    )
    return smooth_minimum(gap_to_each_coil, smoothing_length)
