"""Clearances between the coils of a set and from the coils to the plasma."""

from collections.abc import Callable
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.lax import stop_gradient
from jax.scipy.special import logsumexp
from numpy.typing import ArrayLike

from bforge._guard import every_entry_is_finite, guarded
from bforge._smooth import smooth_minimum
from bforge._validation import as_scalar_grid, as_vector_sets, as_vectors
from bforge.coil_set import _coil_set_derivative
from bforge.curve import _ROUNDING_UNIT, _norm, _unit_vectors
from bforge.winding_pack import _frame, _surface_fractions, _surface_places

# The smooth minimum of the gaps from points of one coil, or of the plasma, to one
# coil, a scalar in m, given those points and the arrays that describe the tangent
# segments or the pieces of that coil.
_SmallestGap = Callable[[Array, tuple[Array, ...]], Array]

# Number of rounding errors of the terms of the difference by which a straight line
# goes beyond the plane of an end of a piece, from one of its ends to the other, up to
# which `_part_between_ends` takes the line as one that keeps its distance from the
# plane. The number is this package's choice.
_IN_PLANE_ROUNDINGS = 64.0

# Half a side, in m, that the two clearances of winding packs give a piece whose side is
# zero, so that their derivative in the width at a width of zero is the slope from above.
# It is below the rounding of the coordinates of any coil set larger than 1e-14 m.
_SIDE_ABOVE_ZERO = 1.0e-30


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
        taken from these points and from the straight lines between them, and each
        centre line stands as ``N`` segments about them. A value below 1 gives ``inf``.
        It must be a Python integer and not a traced value when the function is
        compiled.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar: the distances that
        are within a few :math:`\ell` of the smallest share its weight. Zero gives
        ``nan``, and a negative value has no meaning.

    Returns
    -------
    Array
        The smooth minimum of the sampled distances, in m, a scalar. It is at most the
        smallest distance of a point, and at most :math:`g^* + \ell \ln(4 / 3)` for
        the lowest gap :math:`g^*` of a line between two points. It is below the
        smallest of the distances of the points and of the lowest gaps of the lines by
        at most :math:`\ell \ln(K + C (C - 1) N)`. A set of fewer than two coils
        gives ``inf``. A coil with a point at which the derivative of the position is
        zero gives ``nan``. Where a point or a line of one centre line touches a
        segment of another, that distance is zero and its derivative is returned as
        zero.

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
    to every segment of every other coil enter the smooth minimum of Eq. (3) of [1]_,
    which Eq. (6) of [1]_ bounds. Of the points alone it is

    .. math::

        d_\mathrm{p} = g_\mathrm{min} - \ell \ln \sum_{k=1}^{K}
            e^{-(g_k - g_\mathrm{min}) / \ell}, \qquad
        g_\mathrm{min} - \ell \ln K \le d_\mathrm{p} \le g_\mathrm{min}.

    The offset :math:`\ell \ln K` grows with the number of coils and of points, so a
    finer grid needs a shorter :math:`\ell` to keep it.

    The points of a coil miss the place where it is nearest to another, so the
    straight line from each point to the next is counted too. With :math:`g^*` the
    lowest gap of a line to the segments of another coil, which is the closest
    approach of two straight segments [2]_, :math:`X = e^{-g^* / \ell}` and :math:`E`
    the sum of :math:`e^{-g / \ell}` over the distances :math:`g` from its two ends to
    those segments, the line adds :math:`\max(X - E, 0)^2 / X` to the sum, and the
    result is

    .. math::

        d = -\ell \ln \left( \sum_{k=1}^{K} e^{-g_k / \ell}
            + \sum_\mathrm{lines} \frac{\max(X - E, 0)^2}{X} \right).

    A line counts only where it is lower than its two ends, and its share rises from
    zero without a jump of the derivative. Its lowest gap is that to the nearest of the
    segments, so the derivative of the result jumps where two segments are equally near
    a line that counts, and is that through one of them there. A line and its two ends
    add :math:`3 X / 4` at the least, which gives :math:`d \le g^* + \ell \ln(4 / 3)`,
    and the line alone adds :math:`X` at the most, which gives the lower bound of the
    Returns. Since :math:`E` is at least twice the exponential of the mean of the
    smallest distances of its two ends, a line counts only where :math:`g^*` is more
    than :math:`\ell \ln 2` below that mean. Where two coils pass each other at the
    distance :math:`g`, halfway between two points, the ends are about
    :math:`\Delta s^2 / (8 g)` farther than the line, so that needs :math:`\ell` below
    about :math:`\Delta s^2 / (8 g \ln 2)`, and a shorter :math:`\ell` still where an
    end is as near to two segments as to one. With a longer :math:`\ell` the result
    there is that of the points.

    The result is not above the smallest distance of a point, and it is no bound of
    the distance between the centre lines themselves. A tangent segment lies outside
    its curve, by up to :math:`\Delta s^2 \kappa / 8` at its ends, with :math:`\kappa`
    the curvature: the distance to a coil on the inside of the bend is too large by up
    to that, and the distance to one on the outside too small. The straight line
    between two points lies inside its curve by as much, in its middle: the distance
    from it to a coil on the inside of the bend is too small by up to that. A larger
    ``point_count`` reduces both, with its square.

    Section 12 of ``docs/validation.md`` compares the result with closed forms and with
    the exact minimum on the same samples, and
    :ref:`the validation record <validation-lines-between-the-points-of-a-centre-line>`
    has the closed forms in which a line holds the result.

    References
    ----------
    .. [1] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3) and (6), https://ntrs.nasa.gov/citations/19890007408.
    .. [2] V. J. Lumelsky, "On fast computation of distance between line segments",
       Information Processing Letters 21, 55 (1985),
       DOI 10.1016/0020-0190(85)90032-8.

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
    every segment of every coil enter the smooth minimum of Eq. (3) of [1]_, which
    Eq. (6) of [1]_ bounds:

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
       Eqs. (3) and (6), https://ntrs.nasa.gov/citations/19890007408.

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

    def _distance(centre_lines: Array, points: Array, length: Array) -> Array:
        """Smallest gap from the points to the tangent segments of the coils, in m."""
        return _smallest_gap_to_points(
            points,
            _tangent_segments(centre_lines, point_count),
            partial(_smallest_segment_gap, smoothing_length=length),
            length,
        )

    is_defined = _has_a_result(
        smoothing_length, plasma, *_tangent_segments(stop_gradient(coefficients), point_count)
    )
    return guarded(_distance, is_defined, coefficients, plasma, smoothing_length, hold=True)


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
    winding packs overlap, within the limits that the Notes state.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``: for
        each of the ``C`` coils, the ``curve_coefficients`` of `curve_position`. Rows
        of zeros pad a coil of lower order.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, each the centre of
        one cross-section. The gaps are taken from places on these cross-sections and
        from the lines between them, and each winding pack stands as ``N`` pieces
        about them. A value below 1 gives ``inf``, and 1 or 2 give ``nan`` in a set of
        two coils or more: so few cross-sections bound no pieces that stand for a
        closed coil. It must be a Python integer and not a traced value when the
        function is compiled.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along `winding_pack_normal`, in m, a
        scalar. The pieces stand for the winding pack where both sides are small
        compared with the radius of curvature of the centre line. Zero puts every
        place at the centre of its cross-section, and the result is then near
        `curve_set_coil_distance` less :math:`\ell \ln(4 S)`, as the Notes say. The
        derivative at zero is the slope from above: a piece is given sides of 2e-30 m
        there. A negative value has no meaning.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the side along
        `winding_pack_binormal`, dimensionless, a scalar. Zero, for which that side
        has no end, and a negative value have no meaning. At zero the derivatives of
        the result are returned as zero.
    winding_pack_rotation : ArrayLike
        Angle by which each winding pack is turned about the tangent from the
        centroid frame of its coil, in rad, a scalar or one value for each point of
        each coil, of shape ``(C, N)``.
    side_point_count : int
        Number ``S`` of places on each of the four sides of a cross-section from which
        the gaps are taken, evenly spaced from corner to corner. A value below 2, zero
        and a negative value included, takes the four corners, each once, which is
        :math:`S = 1` in the count :math:`K` of the Notes. The depth of an overlap
        needs 3, and an overlap of winding packs that are turned against each other
        needs 1 plus the longer side over the shorter, as the Notes say. It must be a
        Python integer and not a traced value when the function is compiled.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar: the gaps that are
        within a few :math:`\ell` of the smallest share its weight. Zero gives ``nan``,
        and a negative value has no meaning.

    Returns
    -------
    Array
        The smooth minimum of the sampled gaps, in m, a scalar. It is at most the
        smallest gap of a sampled place, above the gap of the place that is found on
        a line by at most :math:`\ell \ln(4 / 3)`, and below the smallest of them all
        by at most :math:`\ell \ln K`. A set of fewer than two coils gives ``inf``, whose
        derivatives are zero in the coils and in the winding packs and ``nan`` or
        ``inf`` in ``smoothing_length``. A coil with a cross-section at which
        `winding_pack_normal` is ``nan`` gives ``nan``, and so does a coil whose
        tangent turns by a right angle or more within half a step of the curve
        parameter.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, or
        ``winding_pack_rotation`` is neither a scalar nor of a shape that broadcasts
        to ``(C, N)``.

    Notes
    -----
    Each of the ``N`` cross-sections of a coil stands for the part of its winding pack
    that is nearer to it than to its neighbours, as a piece with a straight axis that
    turns about it with the winding pack. With the centre
    :math:`\mathbf{c}` of the cross-section, the tangent :math:`\mathbf{t}`, and the
    normal :math:`\mathbf{p}` and the binormal :math:`\mathbf{q}` of the winding pack
    there, Eq. (6) of [2]_, a point :math:`\mathbf{x}` has the offsets

    .. math::

        w = \boldsymbol{\Delta} \cdot \mathbf{t}, \qquad
        u = \boldsymbol{\Delta} \cdot \mathbf{p}, \qquad
        v = \boldsymbol{\Delta} \cdot \mathbf{q}, \qquad
        \boldsymbol{\Delta} = \mathbf{x} - \mathbf{c}.

    The piece is the bar :math:`|u| \le a / 2`, :math:`|v| \le b / 2`, with the sides
    :math:`a` and :math:`b` of the cross-section, between the planes of the
    cross-sections half a step of the curve parameter after and before its own. With
    :math:`\mathbf{m}_\pm` the point of the centre line there and
    :math:`\mathbf{n}_\pm` its unit tangent, the bar ends at :math:`w = \pm h_\pm`,

    .. math::

        h_\pm(u, v) = \pm \frac{(\mathbf{m}_\pm - \mathbf{c} - u \, \mathbf{p}
            - v \, \mathbf{q}) \cdot \mathbf{n}_\pm}{\mathbf{t} \cdot \mathbf{n}_\pm},

    so that neighbouring pieces end in the same plane, and on a circle meet there
    edge to edge.

    Along its length the piece turns about its tangent. From a cross-section to the
    next the frame turns by the angle :math:`\Theta`, measured to the next normal
    :math:`\mathbf{p}'` from the normal carried over by the least rotation that takes
    the tangent to the next tangent :math:`\mathbf{t}'`:

    .. math::

        \Theta = \operatorname{atan2}\bigl(-\tilde{\mathbf{p}} \cdot \mathbf{q}', \;
            \tilde{\mathbf{p}} \cdot \mathbf{p}'\bigr), \qquad
        \tilde{\mathbf{p}} = \mathbf{p} - \frac{\mathbf{t}' \cdot \mathbf{p}}
            {1 + \mathbf{t} \cdot \mathbf{t}'} \, (\mathbf{t} + \mathbf{t}').

    The angle :math:`\alpha(s)` of the piece at the place :math:`s` along it is the
    parabola that is zero at its cross-section, half the turn to the next
    cross-section at :math:`s = h_+(0, 0)` and minus half the turn from the one before
    at :math:`s = -h_-(0, 0)`, so that the two pieces that end in a plane are turned
    alike there. The point lies at the place

    .. math::

        s = \frac{w}{\mu}, \qquad \mu = \frac{1}{2} \Bigl(
            \frac{h_+(u, v)}{h_+(0, 0)} + \frac{h_-(u, v)}{h_-(0, 0)} \Bigr),

    with :math:`\mu` taken as :math:`\mu^2 + 1 / 4` below one half, and has the
    offsets across the piece in the frame as it is turned there,

    .. math::

        u' = u \cos\alpha + v \sin\alpha, \qquad
        v' = v \cos\alpha - u \sin\alpha,

    with the cosine :math:`(1 - \tau^2) / (1 + \tau^2)` and the sine
    :math:`2 \tau / (1 + \tau^2)` of :math:`\tau = \alpha / 2`, which are those of an
    angle that differs from :math:`\alpha` by :math:`\alpha^3 / 12`. The gap from the
    point to the piece is

    .. math::

        g = \begin{cases}
            \sqrt{\max(e_u, 0)^2 + \max(e_v, 0)^2 + e_w^2}, & e_s > 0, \\
            e_w + e_s \max(1 - e_w / h, 0), & e_s \le 0,
        \end{cases}
        \qquad e_s = \max(e_u, e_v),

    .. math::

        e_u = |u'| - \frac{a}{2}, \qquad e_v = |v'| - \frac{b}{2}, \qquad
        e_w = \max\bigl(w - h_+(\bar{u}, \bar{v}), \;
            -w - h_-(\bar{u}, \bar{v}), \; 0\bigr),

    where :math:`\bar{u}` and :math:`\bar{v}` are :math:`u'` and :math:`v'` held
    within the sides and turned back, so that beside the piece its ends are taken as
    they are at its nearest edge, and :math:`h = h_\pm(0, 0)` for the end that the
    point is beyond. Beside the
    piece the gap is the distance to it, with the part beyond an end taken along the
    tangent. Between its sides the gap is minus the depth below the nearest side,
    which fades beyond the ends of the piece, so that the gap is continuous. Across a
    side the gap has the slope one on both sides of it and on the side itself, so that
    a constraint on the result has its whole gradient where two winding packs touch
    or overlap.

    The gaps are taken from the :math:`4 S` places on every cross-section of each coil
    to every piece of every other coil. Each place is also joined to the same place of
    the next cross-section of its coil by a straight line, which stands for the
    surface of the winding pack between the two. To a piece, a line has the gap of
    one of its places: of the part of the line between the two planes in which the
    piece ends, the place that is deepest below the sides of the piece, where the line
    passes between them, and otherwise the place that is nearest to them. The place
    is searched in the frame of the piece as it is turned in the middle of that part
    of the line. The frame turns along the line, so the line also moves about the
    axis of the piece in it: it is taken as the straight line that touches its path
    in the middle of the part. The gap of the place is taken with the piece turned as
    it is at the place. With
    :math:`g^*` the smallest of these gaps over the pieces of one other coil,
    :math:`X = e^{-g^* / \ell}`, and :math:`E` the sum of :math:`e^{-g / \ell}` over
    the gaps :math:`g` to those pieces from the two places at which the line starts
    and ends, the line adds

    .. math::

        \frac{\max(X - E, \; 0)^2}{X}

    to the sum of the smooth minimum. A line counts where it is lower than its two
    ends, and adds nothing where its lowest place is one of them. Its share rises
    from zero with a slope of zero, so that the derivative of the result does not
    jump where a line begins to count. With its two ends a line adds
    :math:`X (1 - r + r^2)`, :math:`r = E / X`, which is :math:`3 X / 4` at the least.

    The :math:`4 S \, C (C - 1) N^2` gaps :math:`g_k` of the places and the
    :math:`4 S \, C (C - 1) N` gaps :math:`g^*_i` of the lines, :math:`K = 4 S \,
    C (C - 1) N (N + 1)` in all, enter the smooth minimum of Eq. (3) of [1]_, which
    Eq. (6) of [1]_ bounds for the gaps of the places:

    .. math::

        d = -\ell \ln \Bigl( \sum_k e^{-g_k / \ell} + \sum_i
            \frac{\max(X_i - E_i, \; 0)^2}{X_i} \Bigr), \qquad
        g_\mathrm{min} - \ell \ln K \le d \le
            \min\bigl(\min_k g_k, \; \min_i g^*_i + \ell \ln(4 / 3)\bigr),

    with :math:`g_\mathrm{min}` the smallest of the :math:`g_k` and the
    :math:`g^*_i`. The offset :math:`\ell \ln K` grows with the number of coils, of
    points and of places on a side, so finer grids need a shorter :math:`\ell` to keep
    it. The pieces, their turn, the sign between their sides and the lines are choices
    of this function and have no source.

    Winding packs that overlap do not have a positive result where a sampled place
    of one lies inside a piece of the other, or a line of one passes through a piece
    of the other deeper than :math:`\ell \ln(4 / 3)` at the place that the search
    finds, however far apart the cross-sections are. Three overlaps can still have
    one. The first is shallower than the distances, below, by which the pieces and
    the lines stand off the winding pack. The second is that of a winding pack that
    only a line passes through, less deep than :math:`\ell \ln(4 / 3)`, or, where
    the winding pack twists, less deep than the search of a line leaves: the path of
    the line in the frame that turns with a piece leaves the straight line of the
    search, and the place that is found can be less deep below the sides of that
    piece than the deepest place of the line by up to
    :math:`(L^2 / 4) \, (|\omega| + (\omega^2 + |\mathrm{d}\omega / \mathrm{d}s|) \, \rho)`
    to the leading order, with :math:`L` the length of the part of the line between
    the ends of the piece, :math:`\rho` its largest distance from the centre line and
    :math:`\omega` the rate of twist defined below. The third is that of two winding
    packs that run side by side and are
    turned against each other, which overlap like a plus sign, with no corner of one
    inside the other: the lines run along the coils and do not pass through the other
    winding pack, and a place of a longer side is inside it for certain only where
    the places are no farther apart than the shorter side, for which
    ``side_point_count`` is at least 1 plus the longer side over the shorter. Two
    winding packs of the same sides and the same orientation that overlap have their
    corners on the sides of each other: the result is minus the depth of the overlap
    from 3 places on a side, and can be nearer to zero with fewer.

    The result is no larger than the smallest gap of the sampled places to the
    pieces, and above the gap of the place that the search finds on a line by
    :math:`\ell \ln(4 / 3)` at the most. It is no bound of the gap between the
    winding packs themselves. Where the
    centre line bends, with the curvature :math:`\kappa` and the spacing
    :math:`\Delta s = 2 \pi |\mathbf{r}'| / N` of the cross-sections, the winding pack
    reaches beyond the pieces on the inside of the bend by up to
    :math:`\Delta s^2 \kappa / 8`, so a gap there is too large by up to that, and the
    pieces reach beyond the winding pack on the outside by up to
    :math:`(1 / \kappa + D) (\sec(\Delta s \, \kappa / 2) - 1)`, which is
    :math:`(\Delta s^2 \kappa / 8) (1 + \kappa D)` to the leading order of the
    spacing, with :math:`D` half the diagonal of the cross-section, so a gap there is
    too small. Where the frame turns about the tangent by the angle
    :math:`\vartheta` along the coil, at the rate :math:`\omega` per length, the
    pieces follow it to the second order of the spacing: a corner of the winding pack
    reaches beyond the pieces, and a corner of a piece beyond the winding pack, by up
    to :math:`|\mathrm{d}^2 \vartheta / \mathrm{d} \varphi^2| \, (2 \pi / N)^2 / 16`
    times the longer side, with :math:`\varphi` the curve parameter, which is
    :math:`|\mathrm{d} \omega / \mathrm{d} s| \, \Delta s^2 / 16` times that side
    on a coil of even speed. A line is a chord of the path of its place and stands
    off the surface by up to :math:`(\Delta s^2 / 8) \, \bigl(\kappa (1 + \kappa D)
    + (|\mathrm{d} \omega / \mathrm{d} s| + \omega^2) D\bigr)`. The search of a
    line looks across the piece, and beside a piece the gap of a place also has the
    part by which the place is beyond the end of the piece, as that end is at the
    edge nearest to the place. A place between the two planes can have such a part
    where the planes lean away from the cross-section beside the piece, as on the
    outside of a bend. Where the winding pack does not twist, the gap that is found
    for a line beside a piece is therefore above the lowest gap of the line in that
    piece by up to :math:`\eta \, (\sec \beta - 1)`, with :math:`\eta` the distance of
    the place that is found from the piece across it and :math:`\beta` the angle by
    which the plane of an end leans against the cross-section: that is
    :math:`\eta \, (\kappa \Delta s)^2 / 8` to the leading order, and a line that runs
    along a piece can have all of it. Where the winding pack twists, what the search
    leaves, above, comes on top of it. The gap to a piece
    is taken in the plane of the cross-section through the point, and beside a
    winding pack that twists the nearest place of the pack can lie in another
    cross-section: a gap there is too large by up to the factor
    :math:`\sqrt{1 + (\omega D / (1 - \kappa D))^2}`, at every gap, however small.
    Across a side the sampled places miss the nearest place of a surface, which makes
    the result too large: by up to about the square of their spacing over eight times
    the gap, where an edge of one winding pack crosses the other, and by less where
    two faces run side by side. A larger ``point_count`` reduces all but the last
    two, of which a larger ``side_point_count`` reduces the last.

    The derivative of the result jumps as a place on a side of a piece, or between
    its sides, passes the plane in which that piece ends: on one side of the plane
    the gap to the piece is minus the depth of the place, and on the other the depth
    fades. Such a place is on or inside the winding pack of the piece, or outside it
    by no more than the pieces reach beyond it. Where the place is as deep in the
    next piece, as in a winding pack on a circle, whose pieces are turned alike in
    the plane in which they meet, the result is also lower by :math:`\ell \ln 2` in
    the plane, and by less within about :math:`\ell` of it.

    For winding packs that overlap, the derivative also jumps where a place of one
    is equally deep below two sides of a piece of the other, because the side that is
    nearest to it changes there: midway between the longer sides, at a depth of half
    the shorter side, and on the diagonals from the corners, at every smaller depth.

    With sides of zero the pieces are parts of the tangents, which end in those planes
    and not, as the tangent segments of `curve_set_coil_distance`, half the spacing of
    the points from them: the two lengths differ in the second order of the step where
    the speed along the centre line changes, and in the third where it is even, as on a
    circle. Each
    place and each line of `curve_set_coil_distance` is then counted :math:`4 S` times,
    and the result is near that distance less :math:`\ell \ln(4 S)`.

    The gap is that between winding packs. The insulation and the case of the plant's
    `coil_thickness` are not in it: a design asks for a clearance that leaves room for
    them. A coil is not compared with itself.

    Section 12 of ``docs/validation.md`` compares the result with closed forms, the
    pieces with the winding pack, the result with the exact minimum on the same
    samples, the lines with dense samplings of them and the result with the swept
    winding packs of published coils, and has the size of the jump of the derivative
    and the cost of a call and of a gradient.

    References
    ----------
    .. [1] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3) and (6), https://ntrs.nasa.gov/citations/19890007408.
    .. [2] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eq. (6).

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
        one cross-section, about which each winding pack stands as ``N`` pieces. A
        value below 1 gives ``inf``, and 1 or 2 give ``nan`` where there is a coil and
        a point of the plasma: so few cross-sections bound no pieces that stand for a
        closed coil. It must be a Python integer and not a traced value when the
        function is compiled.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along `winding_pack_normal`, in m, a
        scalar. The pieces stand for the winding pack where both sides are small
        compared with the radius of curvature of the centre line. Zero gives
        `curve_set_plasma_distance` to the second order of the step along a coil, as
        the Notes say. The derivative at zero is the slope from above: a piece is
        given sides of 2e-30 m there. A negative value has no meaning.
    winding_pack_ratio : ArrayLike
        ``winding_pack_width`` over the length of the side along
        `winding_pack_binormal`, dimensionless, a scalar. Zero, for which that side
        has no end, and a negative value have no meaning. At zero, for a width above
        zero, the result is its limit as the ratio goes to zero from above, and so are
        its derivatives. A ratio of minus zero gives ``nan`` or ``inf`` for a width of
        zero or above, and so does a ratio of zero for a width of zero or below.
    winding_pack_rotation : ArrayLike
        Angle by which each winding pack is turned about the tangent from the
        centroid frame of its coil, in rad, a scalar or one value for each point of
        each coil, of shape ``(C, N)``.
    plasma_surface_position : ArrayLike
        Points of the last closed flux surface, in m, of shape ``(P, 3)``. The result
        knows the plasma at these points alone. No point gives ``inf``.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar: the gaps that are
        within a few :math:`\ell` of the smallest share its weight. Zero gives ``nan``
        where there is a gap to take, and a negative value has no meaning.

    Returns
    -------
    Array
        The smooth minimum of the sampled gaps, in m, a scalar. It is at most the
        smallest of them and below it by at most :math:`\ell \ln K`. No coil gives
        ``inf``. Without a coil, without a point on the coils or without a point of
        the plasma there is no gap, which is known from the shapes of the arguments
        and from ``point_count``: the result is then a constant ``inf``, whatever
        ``smoothing_length`` is, and its derivatives are zero in every argument.
        Otherwise a coil with a cross-section at which
        `winding_pack_normal` is ``nan`` gives ``nan``, and so does a coil whose
        tangent turns by a right angle or more within half a step of the curve
        parameter.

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
    each cross-section of a coil stands as a piece with the sides of the winding
    pack, Eq. (6) of [2]_, which ends in the planes of the cross-sections half a step
    of the curve parameter before and after it and turns about its tangent with the
    winding pack, and the gap is the distance to the piece, or minus the depth
    between its sides. The :math:`K = P \, C \, N` gaps
    :math:`g_k` from every point of the plasma to every piece of every coil enter the
    smooth minimum of Eq. (3) of [1]_, which Eq. (6) of [1]_ bounds:

    .. math::

        d = g_\mathrm{min} - \ell \ln \sum_{k=1}^{K}
            e^{-(g_k - g_\mathrm{min}) / \ell}, \qquad
        g_\mathrm{min} - \ell \ln K \le d \le g_\mathrm{min}.

    The offset :math:`\ell \ln K` grows with the number of coils, of points of a coil
    and of points of the plasma, so finer grids need a shorter :math:`\ell` to keep it.
    The plasma is known at its points alone, so no lines are drawn between them as
    `winding_pack_set_coil_clearance` draws them between the places of a winding pack.

    The result is a lower bound of the smallest sampled gap, and not of the gap between
    the plasma and the winding packs themselves, which a piece leaves between two
    cross-sections. A coil around the plasma has it on the inside of its bend, where
    the winding pack reaches beyond the pieces by up to :math:`\Delta s^2 \kappa / 8`,
    with :math:`\Delta s = 2 \pi |\mathbf{r}'| / N` the spacing of the cross-sections
    and :math:`\kappa` the curvature of the centre line: the gap is too large by up to
    that. Where the frame turns about the tangent by the angle :math:`\vartheta`
    along the coil, a corner of the winding pack reaches beyond the pieces by up to
    :math:`|\mathrm{d}^2 \vartheta / \mathrm{d} \varphi^2| \, (2 \pi / N)^2 / 16`
    times the longer side of the cross-section, with :math:`\varphi` the curve
    parameter. On the outside of a bend, and at the corners of the pieces, the gap is
    too small, as `winding_pack_set_coil_clearance` states. A larger ``point_count``
    reduces all of these. Beside a winding pack that twists at the rate
    :math:`\omega` per length the gap, which is taken in the plane of a
    cross-section, is too large by up to the factor
    :math:`\sqrt{1 + (\omega D / (1 - \kappa D))^2}`, with :math:`D` half the
    diagonal of the cross-section, which no ``point_count`` reduces. The points of
    the plasma also miss its nearest place, which makes the result too large: by up to
    :math:`s^2 / (4 g)` where they are :math:`s` apart on a flat part of the surface
    at the gap :math:`g`, and by more where the surface curves away from the coil.

    For a point of the plasma on a side of a piece or between its sides, the
    derivative of the result jumps as the point passes the plane in which that piece
    ends: on one side of the plane the gap to the piece is minus the depth of the
    point, and on the other the depth fades. Such a point is on or inside the winding
    pack, or outside it by no more than the pieces reach beyond it. Where the point
    is as deep in the next piece, as in a winding pack on a circle, whose pieces are
    turned alike in the plane in which they meet, the result is also lower by
    :math:`\ell \ln 2` in the plane, and by less within about :math:`\ell` of it.

    For a point of the plasma inside a winding pack, the derivative also jumps where
    the point is equally deep below two sides of a piece, because the side that is
    nearest to it changes there: midway between the longer sides, at a depth of half
    the shorter side, and on the diagonals from the corners, at every smaller depth.

    With sides of zero the pieces are parts of the tangents, which end in those planes
    and not, as the tangent segments of `curve_set_plasma_distance`, half the spacing
    of the points from them. The two lengths differ in the second order of the step
    where the speed along the centre line changes, and in the third where it is even, as
    on a circle, and the result is `curve_set_plasma_distance` to that difference.

    The gap is that to the winding pack. The layers of `required_coil_distance` between
    the plasma and the winding pack are not in it: a design asks for a clearance that
    leaves room for them.

    Section 12 of ``docs/validation.md`` compares the result with a torus in closed
    form, the pieces with the winding pack, and the result with the exact minimum on
    the same samples.

    References
    ----------
    .. [1] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3) and (6), https://ntrs.nasa.gov/citations/19890007408.
    .. [2] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eq. (6).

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
    # There is no gap without a coil, without a point on the coils or without a point of
    # the plasma. The shapes and the number of points say so, and the result is a
    # constant: as the smooth minimum of no gaps it would take its sign, and derivatives
    # that are not finite, from the smoothing length.
    if coefficients.shape[0] == 0 or point_count < 1 or plasma.shape[0] == 0:
        return jnp.asarray(jnp.inf, dtype=jnp.float64)

    def _clearance(
        centre_lines: Array,
        pack_width: Array,
        pack_ratio: Array,
        pack_rotation: Array,
        points: Array,
        length: Array,
    ) -> Array:
        """Smallest gap from the points to the pieces of the winding packs, in m."""
        # At a ratio of zero the second side has no end. The gaps are then their limits
        # as the ratio goes to zero from above, and do not change with that side: it is
        # given as it comes out, without a derivative.
        half_sides = (
            _side_from_above(0.5 * pack_width),
            _side_from_above(guarded(jnp.divide, pack_ratio != 0.0, 0.5 * pack_width, pack_ratio)),
        )
        # The gaps to one coil are worked out again where a gradient needs them, so that
        # they are not kept for every coil.
        smallest_gap = jax.checkpoint(
            partial(_smallest_piece_gap, half_sides=half_sides, smoothing_length=length)
        )
        return _smallest_gap_to_points(
            points,
            _winding_pack_pieces(centre_lines, point_count, pack_rotation),
            smallest_gap,
            length,
        )

    # The second side is the width over the ratio. A side that is plus infinity, which a
    # ratio of zero gives a width above zero, has no end and has a result. One that is
    # no number or that is minus infinity has none: the result is then given as it comes
    # out, and passes no derivative on.
    second_side = stop_gradient(width) / stop_gradient(ratio)
    has_sides = jnp.isfinite(second_side) | (
        (second_side == jnp.inf) & jnp.isfinite(stop_gradient(width))
    )
    is_defined = has_sides & _has_a_result(
        smoothing_length,
        plasma,
        *_winding_pack_pieces(stop_gradient(coefficients), point_count, stop_gradient(rotation)),
    )
    return guarded(
        _clearance,
        is_defined,
        coefficients,
        width,
        ratio,
        rotation,
        plasma,
        smoothing_length,
        hold=True,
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
        ``F`` coils to every tangent segment of every other coil of the set, and of
        the lines between those points as `_smallest_centre_line_gap` counts them, in
        m, a scalar. With ``F = C`` it is `curve_set_coil_distance`.
    """

    def _distance(centre_lines: Array, length: Array) -> Array:
        """Smallest gap from the points and lines of a coil to the segments of another, in m."""
        segments = _tangent_segments(centre_lines, point_count)
        return _smallest_gap_between_coils(
            segments[0][:first_coil_count],
            segments,
            partial(_smallest_centre_line_gap, smoothing_length=length),
            length,
        )

    is_defined = _has_a_result(
        smoothing_length, *_tangent_segments(stop_gradient(coefficients), point_count)
    )
    return guarded(_distance, is_defined, coefficients, smoothing_length, hold=True)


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
        ``F`` winding packs, and from the line that joins it to the same place of the
        next cross-section, to the pieces of every other coil of the set, in m, a
        scalar. With ``F = C`` it is `winding_pack_set_coil_clearance`.
    """
    width, ratio, rotation = winding_pack
    normal_fraction, binormal_fraction = _surface_fractions(side_point_count)

    def _clearance(
        centre_lines: Array,
        pack_width: Array,
        pack_ratio: Array,
        pack_rotation: Array,
        length: Array,
    ) -> Array:
        """Smallest gap between the winding packs of two coils, in m."""
        place: Array = jax.vmap(
            lambda curve, coil_rotation: _surface_places(
                curve,
                point_count,
                (pack_width, pack_ratio, coil_rotation),
                normal_fraction,
                binormal_fraction,
            )
        )(centre_lines[:first_coil_count], pack_rotation[:first_coil_count])
        half_sides = (
            _side_from_above(0.5 * pack_width),
            _side_from_above(0.5 * pack_width / pack_ratio),
        )
        # The gaps between two coils are worked out again where a gradient needs them, so
        # that they are not kept for every pair of coils.
        smallest_gap = jax.checkpoint(
            partial(_smallest_pack_gap, half_sides=half_sides, smoothing_length=length)
        )
        return _smallest_gap_between_coils(
            place,
            _winding_pack_pieces(centre_lines, point_count, pack_rotation),
            smallest_gap,
            length,
        )

    # A ratio of zero gives sides that are not finite.
    is_defined = _has_a_result(
        smoothing_length,
        stop_gradient(width) / stop_gradient(ratio),
        *_winding_pack_pieces(stop_gradient(coefficients), point_count, stop_gradient(rotation)),
    )
    return guarded(
        _clearance, is_defined, coefficients, width, ratio, rotation, smoothing_length, hold=True
    )


def _side_from_above(half_side: Array) -> Array:
    """Half a side of a cross-section, with a side of zero taken as one just above zero.

    A side of zero holds a place of a piece between two bounds that are equal, and the
    derivative that JAX gives for that is the mean of the slopes on the two sides of
    zero. A negative side has no meaning, so the slope at zero is the one from above.

    Parameters
    ----------
    half_side : Array
        Half the length of a side of a cross-section, in m, a scalar.

    Returns
    -------
    Array
        The same, in m, with a derivative of one everywhere, and `_SIDE_ABOVE_ZERO`
        where it is zero. Half a side that is ``nan`` or infinite is left as it is.
    """
    return half_side + jnp.where(half_side == 0.0, _SIDE_ABOVE_ZERO, 0.0)


def _has_a_result(smoothing_length: ArrayLike, *arrays: Array) -> Array:
    """Whether a distance or a clearance of a coil set is a number.

    They are ``nan`` for a smoothing length of zero, and for a coil set with a point at
    which a tangent or a frame is undefined, through many products with it. Such a set
    is found here from the segments or the pieces that stand for it, so that the result
    can be given without a derivative.

    Parameters
    ----------
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.
    *arrays : Array
        The segments or the pieces of the coils, and the points of the plasma, in any
        units and of any shapes.

    Returns
    -------
    Array
        True where the smoothing length is not zero and no entry of any array is ``nan``
        or infinite, a scalar.
    """
    is_smoothed = jnp.asarray(smoothing_length, dtype=jnp.float64) != 0.0
    return is_smoothed & every_entry_is_finite(*arrays)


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
    rotation = as_scalar_grid(
        winding_pack_rotation, (coil_count, max(point_count, 0)), "winding_pack_rotation"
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
    return (
        _coil_set_derivative(coefficients, point_count, 0),
        _unit_vectors(velocity),
        jnp.pi * _norm(velocity) / max(point_count, 1),
    )


def _dot(first: Array, second: Array) -> Array:
    """Scalar product of vectors.

    Parameters
    ----------
    first : Array
        Vectors, in any units, of shape ``(..., 3)``.
    second : Array
        Vectors, in any units, of a shape that broadcasts with that of ``first``.

    Returns
    -------
    Array
        The scalar products, in the product of the two units, of the broadcast shape
        without its last axis.
    """
    return jnp.sum(first * second, axis=-1)


def _winding_pack_pieces(
    coefficients: Array, point_count: int, rotation: Array
) -> tuple[Array, ...]:
    """Pieces that stand for the winding packs of a coil set, one about each cross-section.

    A piece is the part of the bar about the tangent at its cross-section, with the
    cross-section of the winding pack there, that lies between the planes of the
    cross-sections half a step of the curve parameter before and after it. Along its
    length it turns about the tangent with the frame of the winding pack, by the angle
    that `_turn` gives.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter of each coil.
    rotation : Array
        Angle of each winding pack from the centroid frame of its coil, in rad, of
        shape ``(C, N)``.

    Returns
    -------
    tuple[Array, ...]
        Fourteen arrays: the centre of each piece, in m, its unit tangent, normal and
        binormal, each of shape ``(C, N, 3)``, then the three numbers of the plane in
        which it ends after its cross-section and the three of the plane in which it
        ends before it, as `_end_planes` gives them, and the four numbers of its turn,
        as `_turn_along` gives them, each of shape ``(C, N)``.
    """
    centre, tangent, _ = _tangent_segments(coefficients, point_count)
    _, normal, binormal = jax.vmap(
        lambda curve, coil_rotation: _frame(curve, point_count, coil_rotation)
    )(coefficients, rotation)
    frame = (centre, tangent, normal, binormal)
    # The points of a grid twice as fine that lie between those of the coil.
    fine_centre, fine_tangent, _ = _tangent_segments(coefficients, 2 * point_count)
    cross_section_after = (fine_centre[:, 1::2], fine_tangent[:, 1::2])
    cross_section_before = (
        jnp.roll(cross_section_after[0], 1, axis=1),
        jnp.roll(cross_section_after[1], 1, axis=1),
    )
    # The numbers of a piece are separate arrays: taken out of one array for every
    # pair of coils, they made a call slower by a third.
    after = _end_planes(frame, cross_section_after, 1.0, point_count)
    before = _end_planes(frame, cross_section_before, -1.0, point_count)
    turn = _turn_along(after, before, _turn_to_next(tangent, normal, binormal))
    return (*frame, *after, *before, *turn)


def _turn_to_next(tangent: Array, normal: Array, binormal: Array) -> Array:
    r"""Angle by which the frame of a winding pack turns from each cross-section to the next.

    The normal :math:`\mathbf{p}` of a cross-section is carried to the next one by
    the least rotation that takes its tangent :math:`\mathbf{t}` to the next tangent
    :math:`\mathbf{t}'`, which for a vector at a right angle to :math:`\mathbf{t}` is

    .. math::

        \tilde{\mathbf{p}} = \mathbf{p} - \frac{\mathbf{t}' \cdot \mathbf{p}}
            {1 + \mathbf{t} \cdot \mathbf{t}'} \, (\mathbf{t} + \mathbf{t}'),

    and the angle is that from the carried normal to the normal :math:`\mathbf{p}'`
    of the next cross-section, about its tangent, with its binormal
    :math:`\mathbf{q}' = \mathbf{t}' \times \mathbf{p}'`:

    .. math::

        \Theta = \operatorname{atan2}\bigl(-\tilde{\mathbf{p}} \cdot \mathbf{q}', \;
            \tilde{\mathbf{p}} \cdot \mathbf{p}'\bigr).

    Parameters
    ----------
    tangent : Array
        The unit tangent of each cross-section, of shape ``(C, N, 3)``.
    normal : Array
        The unit normal of the winding pack at each cross-section, of shape
        ``(C, N, 3)``.
    binormal : Array
        The unit binormal of the winding pack there, the tangent crossed with the
        normal, of shape ``(C, N, 3)``.

    Returns
    -------
    Array
        The angle from each cross-section to the next of its coil, the first after the
        last, in rad, of shape ``(C, N)`` and from :math:`-\pi` to :math:`\pi`. It is
        ``nan`` where the two tangents are opposite.
    """
    next_tangent = jnp.roll(tangent, -1, axis=1)
    carried = normal - (_dot(next_tangent, normal) / (1.0 + _dot(tangent, next_tangent)))[
        ..., None
    ] * (tangent + next_tangent)
    return jnp.arctan2(
        -_dot(carried, jnp.roll(binormal, -1, axis=1)), _dot(carried, jnp.roll(normal, -1, axis=1))
    )


def _turn_along(
    after: tuple[Array, Array, Array], before: tuple[Array, Array, Array], turn_to_next: Array
) -> tuple[Array, Array, Array, Array]:
    r"""Numbers that give the angle by which each piece is turned at a place along it.

    Half the angle is the parabola :math:`\tau(s) = s \, (A + B s)` in the place
    :math:`s` along the piece that is zero at its cross-section, a quarter of the
    turn :math:`\Theta_+` to the next cross-section at the end after it,
    :math:`s = h_+`, and minus a quarter of the turn :math:`\Theta_-` from the one
    before at the end before it, :math:`s = -h_-`:

    .. math::

        A = \frac{\Theta_+ h_- / h_+ + \Theta_- h_+ / h_-}{4 (h_+ + h_-)}, \qquad
        B = \frac{\Theta_+ / h_+ - \Theta_- / h_-}{4 (h_+ + h_-)}.

    Parameters
    ----------
    after : tuple[Array, Array, Array]
        The three numbers :math:`h_+`, :math:`k_{u+}` and :math:`k_{v+}` of the plane
        in which each piece ends after its cross-section, as `_end_planes` gives them,
        each of shape ``(C, N)``.
    before : tuple[Array, Array, Array]
        The three numbers :math:`h_-`, :math:`k_{u-}` and :math:`k_{v-}` of the plane
        in which it ends before its cross-section.
    turn_to_next : Array
        The angle by which the frame turns about the tangent from each cross-section
        to the next, as `_turn_to_next` gives it, in rad, of shape ``(C, N)``.

    Returns
    -------
    tuple[Array, Array, Array, Array]
        Four arrays of shape ``(C, N)``. The first two are the rates
        :math:`(k_{u+} / h_+ + k_{u-} / h_-) / 2` and
        :math:`(k_{v+} / h_+ + k_{v-} / h_-) / 2`, in 1/m, at which the piece grows
        longer with the offsets :math:`u` and :math:`v` from its centre line, as a
        share of its length there and in the mean of its two ends. The last two are
        :math:`A`, in rad/m, and :math:`B`, in rad/m^2.
    """
    turn_from_last = jnp.roll(turn_to_next, 1, axis=1)
    quarter = 0.25 / (after[0] + before[0])
    return (
        0.5 * (after[1] / after[0] + before[1] / before[0]),
        0.5 * (after[2] / after[0] + before[2] / before[0]),
        quarter * (turn_to_next * before[0] / after[0] + turn_from_last * after[0] / before[0]),
        quarter * (turn_to_next / after[0] - turn_from_last / before[0]),
    )


def _end_planes(
    frame: tuple[Array, Array, Array, Array],
    cross_section: tuple[Array, Array],
    side: float,
    point_count: int,
) -> tuple[Array, Array, Array]:
    r"""Planes in which the pieces of winding packs end, in the frame of each piece.

    Parameters
    ----------
    frame : tuple[Array, Array, Array, Array]
        The centre :math:`\mathbf{c}` of each piece, in m, and its unit tangent
        :math:`\mathbf{t}`, normal :math:`\mathbf{p}` and binormal :math:`\mathbf{q}`,
        each of shape ``(C, N, 3)``.
    cross_section : tuple[Array, Array]
        The point :math:`\mathbf{m}` of the centre line at which each piece ends, in m,
        and the unit tangent :math:`\mathbf{n}` there, each of shape ``(C, N, 3)``.
    side : float
        ``1.0`` for the end after the cross-section of the piece, along its tangent,
        and ``-1.0`` for the end before it.
    point_count : int
        Number ``N`` of points on each coil.

    Returns
    -------
    tuple[Array, Array, Array]
        For each piece the three numbers :math:`h_0`, :math:`k_u` and :math:`k_v`,
        each of shape ``(C, N)``: the piece ends at the distance
        :math:`h_0 + k_u u + k_v v` from its cross-section, in m, where :math:`u` and
        :math:`v` are the offsets from its centre along the normal and the binormal.
        :math:`h_0` is in m, and :math:`k_u` and :math:`k_v` are dimensionless. All
        three are ``nan`` where the tangents :math:`\mathbf{t}` and :math:`\mathbf{n}`
        are at a right angle or more, and for fewer than three points on a coil, whose
        planes bound no pieces that stand for a closed coil.
    """
    centre, tangent, normal, binormal = frame
    point, direction = cross_section
    facing = _dot(tangent, direction)
    bounds_a_piece = (facing > 0.0) & (point_count > 2)
    scale = side / jnp.where(bounds_a_piece, facing, jnp.nan)
    return (
        scale * _dot(point - centre, direction),
        -scale * _dot(normal, direction),
        -scale * _dot(binormal, direction),
    )


def _in_frames(position: Array, pieces: tuple[Array, ...]) -> tuple[Array, Array, Array]:
    """Coordinates of points in the frame of each piece of one winding pack.

    Parameters
    ----------
    position : Array
        The points, in m, of shape ``(..., 3)``.
    pieces : tuple[Array, ...]
        The pieces of one coil, as `_winding_pack_pieces` gives them for ``N`` pieces.

    Returns
    -------
    tuple[Array, Array, Array]
        The offset of each point from the centre of each piece along its tangent, its
        normal and its binormal, in m, each of shape ``(..., N)``.
    """
    centre, tangent, normal, binormal = pieces[:4]
    separation = position[..., None, :] - centre
    return _dot(separation, tangent), _dot(separation, normal), _dot(separation, binormal)


def _beyond_end(
    coordinates: tuple[Array, Array, Array], plane: tuple[Array, ...], side: float
) -> Array:
    """Distance by which points lie beyond the plane of one end of each piece.

    Parameters
    ----------
    coordinates : tuple[Array, Array, Array]
        The offset of each point from the centre of each piece along its tangent, its
        normal and its binormal, in m, each of shape ``(..., N)``.
    plane : tuple[Array, ...]
        The three numbers of the plane of that end of each piece, as `_end_planes`
        gives them, each of shape ``(N,)``.
    side : float
        ``1.0`` for the end after the cross-section of the piece and ``-1.0`` for the
        end before it.

    Returns
    -------
    Array
        The distance along the tangent from the plane to each point, in m, of shape
        ``(..., N)``: positive beyond the end and negative on the side of the piece.
    """
    along, across_normal, across_binormal = coordinates
    length, normal_slope, binormal_slope = plane
    return side * along - (length + normal_slope * across_normal + binormal_slope * across_binormal)


def _half_turn(coordinates: tuple[Array, Array, Array], numbers: tuple[Array, ...]) -> Array:
    r"""Half the angle of the parabola of each piece at the place of each point.

    A point with the offsets :math:`w`, :math:`u` and :math:`v` from the centre of a
    piece lies at the place :math:`s = w / \mu` along it, where
    :math:`\mu = 1 + m_u u + m_v v` is the factor by which the piece is longer at
    those offsets than on its centre line, with the rates :math:`m_u` and :math:`m_v`
    of `_turn_along`. Below one half, :math:`\mu` is taken as :math:`\mu^2 + 1 / 4`,
    which joins it there with its slope and stays above one quarter, so that the place
    is finite at the line on which the planes of the two ends meet and beyond it. Half
    the angle is :math:`\tau = s \, (A + B s)`, with :math:`A` and :math:`B` of
    `_turn_along`.

    Parameters
    ----------
    coordinates : tuple[Array, Array, Array]
        The offset of each point from the centre of each piece along its tangent, its
        normal and its binormal, in m, each of shape ``(..., N)``.
    numbers : tuple[Array, ...]
        The ten numbers of the ends and of the turn of each piece, which
        `_winding_pack_pieces` gives after its frame, each of shape ``(N,)``.

    Returns
    -------
    Array
        Half the angle :math:`\tau`, in rad, of shape ``(..., N)``.
    """
    along, across_normal, across_binormal = coordinates
    normal_rate, binormal_rate, turn_rate, turn_change = numbers[6:10]
    longer = 1.0 + normal_rate * across_normal + binormal_rate * across_binormal
    place = along / (longer + jnp.maximum(0.5 - longer, 0.0) ** 2)
    return place * (turn_rate + turn_change * place)


def _cosine_and_sine(half_angle: Array) -> tuple[Array, Array]:
    r"""Cosine and sine of the angle by which a piece is turned, from half its angle.

    With half the angle :math:`\tau` of `_half_turn`, they are

    .. math::

        \frac{1 - \tau^2}{1 + \tau^2}, \qquad \frac{2 \tau}{1 + \tau^2},

    which are those of the angle :math:`2 \arctan \tau`. It differs from the angle
    :math:`\alpha = 2 \tau` of the parabola by :math:`\alpha^3 / 12` to the leading
    order.

    Parameters
    ----------
    half_angle : Array
        Half the angle :math:`\tau` of the parabola, in rad, of any shape.

    Returns
    -------
    tuple[Array, Array]
        The cosine and the sine, dimensionless, each of the same shape.
    """
    scale = 1.0 / (1.0 + half_angle**2)
    return 2.0 * scale - 1.0, 2.0 * half_angle * scale


def _turn(
    coordinates: tuple[Array, Array, Array], numbers: tuple[Array, ...]
) -> tuple[Array, Array]:
    """Cosine and sine of the angle by which each piece is turned at the place of each point.

    Parameters
    ----------
    coordinates : tuple[Array, Array, Array]
        The offset of each point from the centre of each piece along its tangent, its
        normal and its binormal, in m, each of shape ``(..., N)``.
    numbers : tuple[Array, ...]
        The ten numbers of the ends and of the turn of each piece, which
        `_winding_pack_pieces` gives after its frame, each of shape ``(N,)``.

    Returns
    -------
    tuple[Array, Array]
        The cosine and the sine of `_cosine_and_sine` for half the angle of
        `_half_turn`, dimensionless, each of shape ``(..., N)``.
    """
    return _cosine_and_sine(_half_turn(coordinates, numbers))


def _turned(across: tuple[Array, Array], turn: tuple[Array, Array]) -> tuple[Array, Array]:
    """Offsets across a piece in its frame as it is turned about the tangent.

    Parameters
    ----------
    across : tuple[Array, Array]
        Offsets along the normal and along the binormal of each piece, in m, of any
        shape.
    turn : tuple[Array, Array]
        The cosine and the sine of the angle by which the frame is turned about the
        tangent, from the normal towards the binormal, dimensionless, of a shape that
        broadcasts with the offsets.

    Returns
    -------
    tuple[Array, Array]
        The offsets along the turned normal and along the turned binormal, in m.
    """
    cosine, sine = turn
    return cosine * across[0] + sine * across[1], cosine * across[1] - sine * across[0]


def _piece_gaps(
    coordinates: tuple[Array, Array, Array],
    numbers: tuple[Array, ...],
    half_sides: tuple[Array, Array],
) -> Array:
    """Gap from points to the pieces of one winding pack, negative inside a piece.

    Parameters
    ----------
    coordinates : tuple[Array, Array, Array]
        The offset of each point from the centre of each piece along its tangent, its
        normal and its binormal, in m, each of shape ``(..., N)``.
    numbers : tuple[Array, ...]
        The ten numbers of the ends and of the turn of each piece, which
        `_winding_pack_pieces` gives after its frame, each of shape ``(N,)``.
    half_sides : tuple[Array, Array]
        Half the side of a cross-section along its normal and half the side along its
        binormal, in m, scalars.

    Returns
    -------
    Array
        The gap from each point to each piece, in m, of shape ``(..., N)``, with the
        piece turned as `_turn` gives it at the place of the point: the distance to
        the piece for a point beside it, and minus the depth below its nearest side
        for a point between its sides, fading beyond its ends. Beside the piece, its
        ends are taken as they are at the nearest edge.
    """
    along = coordinates[0]
    half_width, half_height = half_sides
    after, before = numbers[0:3], numbers[3:6]
    cosine, sine = _turn(coordinates, numbers)
    across_normal, across_binormal = _turned(coordinates[1:], (cosine, sine))
    # The nearest place of the turned cross-section, in the frame that is not turned,
    # in which the planes of the ends are given.
    at_the_piece = (
        along,
        *_turned(
            (
                jnp.clip(across_normal, -half_width, half_width),
                jnp.clip(across_binormal, -half_height, half_height),
            ),
            (cosine, -sine),
        ),
    )
    beyond_after = _beyond_end(at_the_piece, after, 1.0)
    beyond_before = _beyond_end(at_the_piece, before, -1.0)
    beyond_the_end = jnp.maximum(jnp.maximum(beyond_after, beyond_before), 0.0)
    half_length = jnp.where(beyond_after > beyond_before, after[0], before[0])
    beyond_the_normal_side = jnp.abs(across_normal) - half_width
    beyond_the_binormal_side = jnp.abs(across_binormal) - half_height
    beyond_a_side = jnp.maximum(beyond_the_normal_side, beyond_the_binormal_side)
    beside = _root(
        jnp.maximum(beyond_the_normal_side, 0.0) ** 2
        + jnp.maximum(beyond_the_binormal_side, 0.0) ** 2
        + beyond_the_end**2
    )
    between = beyond_the_end + beyond_a_side * jnp.maximum(1.0 - beyond_the_end / half_length, 0.0)
    return jnp.where(beyond_a_side > 0.0, beside, between)


def _ratio(numerator: Array, denominator: Array) -> Array:
    """Quotient that is zero, with a derivative of zero, where the denominator is zero.

    Parameters
    ----------
    numerator : Array
        Values in any units, of any shape.
    denominator : Array
        Values in any units, of a shape that broadcasts with that of ``numerator``.

    Returns
    -------
    Array
        The quotient, in the units of ``numerator`` over those of ``denominator``, of
        the broadcast shape.
    """
    is_defined = denominator != 0.0
    return jnp.where(is_defined, numerator / jnp.where(is_defined, denominator, 1.0), 0.0)


def _part_between_ends(
    start: tuple[Array, Array, Array], end: tuple[Array, Array, Array], numbers: tuple[Array, ...]
) -> tuple[Array, Array]:
    r"""Part of each straight line that lies between the planes of the two ends of each piece.

    Parameters
    ----------
    start : tuple[Array, Array, Array]
        The offset of the first end of each line from the centre of each piece along
        its tangent, its normal and its binormal, in m, each of shape ``(..., N)``.
    end : tuple[Array, Array, Array]
        The same for the other end of each line.
    numbers : tuple[Array, ...]
        The ten numbers of the ends and of the turn of each piece, which
        `_winding_pack_pieces` gives after its frame, each of shape ``(N,)``.

    Returns
    -------
    tuple[Array, Array]
        The fractions of the way from the first end of each line to the other between
        which it lies between the two planes of each piece, dimensionless, each of
        shape ``(..., N)`` and from 0 to 1: the last at which it enters the side of a
        plane on which the piece lies and the first at which it leaves one, held
        within the line and in rising order. A line that leaves the side of one plane
        before it enters that of the other has the part between the two crossings. A
        line whose two ends are equally far beyond a plane, to the rounding of the
        Notes, is not cut by that plane.

    Notes
    -----
    A line crosses a plane at the distance of its first end beyond the plane over the
    change of that distance to its other end. For a line that lies in the plane both
    are rounding errors, and their quotient is a place that means nothing. The
    distance beyond a plane is :math:`\pm w - h_0 - k_u u - k_v v`, with the numbers
    :math:`h_0`, :math:`k_u` and :math:`k_v` of the plane as `_end_planes` gives them
    and the offsets :math:`w`, :math:`u` and :math:`v` of the place. The change counts
    as zero where it is no larger than `_IN_PLANE_ROUNDINGS` rounding errors, each
    half the machine epsilon, of

    .. math::

        |h_0| + \sum_\mathrm{ends} \bigl( |w| + |k_u u| + |k_v v| \bigr),

    the sum of the sizes of its terms, with the terms of both ends of the line. The
    rounding of the offsets themselves, which are differences of positions, is not
    in that sum. :ref:`The validation record <validation-a-line-in-the-plane-of-an-end>`
    has the cases that it was tried on.
    """
    first = jnp.full_like(start[0], -jnp.inf)
    last = jnp.full_like(start[0], jnp.inf)
    for plane, side in ((numbers[0:3], 1.0), (numbers[3:6], -1.0)):
        beyond_at_start = _beyond_end(start, plane, side)
        change = _beyond_end(end, plane, side) - beyond_at_start
        size_of_terms = jnp.abs(plane[0])
        for place in (start, end):
            size_of_terms = (
                size_of_terms
                + jnp.abs(place[0])
                + jnp.abs(plane[1] * place[1])
                + jnp.abs(plane[2] * place[2])
            )
        keeps_its_distance = jnp.abs(change) <= _IN_PLANE_ROUNDINGS * _ROUNDING_UNIT * size_of_terms
        change = jnp.where(keeps_its_distance, 0.0, change)
        crossing = -_ratio(beyond_at_start, change)
        first = jnp.where(change < 0.0, jnp.maximum(first, crossing), first)
        last = jnp.where(change > 0.0, jnp.minimum(last, crossing), last)
    first, last = jnp.clip(first, 0.0, 1.0), jnp.clip(last, 0.0, 1.0)
    return jnp.minimum(first, last), jnp.maximum(first, last)


def _nearest_to_cross_section(
    start: tuple[Array, Array], step: tuple[Array, Array], half_sides: tuple[Array, Array]
) -> Array:
    """Place on each straight line that is nearest to a rectangle, or deepest inside it.

    The lines and the rectangle lie in one plane. The rectangle is centred on the origin
    with its sides along the two axes.

    Parameters
    ----------
    start : tuple[Array, Array]
        The two coordinates of a point of each line, in m, each of any shape.
    step : tuple[Array, Array]
        The two components of a vector along each line, in m, each of the same shape.
    half_sides : tuple[Array, Array]
        Half the side of the rectangle along the first axis and half the side along
        the second, in m, scalars.

    Returns
    -------
    Array
        The multiple of ``step`` from ``start`` at which the line is deepest below the
        nearest side of the rectangle, where it passes through the rectangle, and at
        which it is nearest to the rectangle, where it does not, dimensionless and of
        the same shape. A line of no length gives zero.
    """
    (start_normal, start_binormal), (step_normal, step_binormal) = start, step
    half_width, half_height = half_sides
    # Where the line passes the rectangle, the nearest point of the rectangle is the
    # corner on the side of the line on which the centre lies.
    centre_side = jnp.sign(start_binormal * step_normal - start_normal * step_binormal)
    corner_normal = -centre_side * jnp.sign(step_binormal) * half_width
    corner_binormal = centre_side * jnp.sign(step_normal) * half_height
    nearest = _ratio(
        (corner_normal - start_normal) * step_normal
        + (corner_binormal - start_binormal) * step_binormal,
        step_normal**2 + step_binormal**2,
    )
    # Along a line that runs towards larger coordinates on both axes, the depth below
    # the nearest side is lowest where the line crosses an axis, or where the side that
    # it is leaving and the side that it is nearing are equally far.
    mirror_normal = jnp.where(step_normal < 0.0, -1.0, 1.0)
    mirror_binormal = jnp.where(step_binormal < 0.0, -1.0, 1.0)
    from_normal_axis = mirror_normal * start_normal
    from_binormal_axis = mirror_binormal * start_binormal
    rate = jnp.abs(step_normal) + jnp.abs(step_binormal)
    candidates = (
        -_ratio(start_normal, step_normal),
        -_ratio(start_binormal, step_binormal),
        _ratio(half_width - half_height - from_normal_axis - from_binormal_axis, rate),
        _ratio(half_height - half_width - from_normal_axis - from_binormal_axis, rate),
    )
    deepest = candidates[0]
    lowest_depth = jnp.full_like(deepest, jnp.inf)
    for candidate in candidates:
        depth = jnp.maximum(
            jnp.abs(start_normal + step_normal * candidate) - half_width,
            jnp.abs(start_binormal + step_binormal * candidate) - half_height,
        )
        is_lower = depth < lowest_depth
        deepest = jnp.where(is_lower, candidate, deepest)
        lowest_depth = jnp.where(is_lower, depth, lowest_depth)
    return jnp.where(lowest_depth <= 0.0, deepest, nearest)


def _lowest_gaps_of_lines(
    start: tuple[Array, Array, Array],
    end: tuple[Array, Array, Array],
    numbers: tuple[Array, ...],
    half_sides: tuple[Array, Array],
) -> Array:
    """Gap from each straight line to each piece of one winding pack at its lowest place.

    Parameters
    ----------
    start : tuple[Array, Array, Array]
        The offset of the first end of each line from the centre of each piece along
        its tangent, its normal and its binormal, in m, each of shape ``(..., N)``.
    end : tuple[Array, Array, Array]
        The same for the other end of each line.
    numbers : tuple[Array, ...]
        The ten numbers of the ends and of the turn of each piece, which
        `_winding_pack_pieces` gives after its frame, each of shape ``(N,)``.
    half_sides : tuple[Array, Array]
        Half the side of a cross-section along its normal and half the side along its
        binormal, in m, scalars.

    Returns
    -------
    Array
        The gap of `_piece_gaps` from one place of each line to each piece, in m, of
        shape ``(..., N)``: the place between the planes of the two ends of the piece
        that is deepest below the sides of the piece or, where the line does not pass
        between its sides, nearest to them. The place is searched in the frame of the
        piece as `_turn` gives it in the middle of the part of the line between the two
        planes. The frame turns along the line, so the line is not straight in it: it
        is taken as the straight line that touches its path there, which has the
        velocity of the line across the piece and that of a turn about the axis against
        the turn of the piece. Where the place is an end of the line, the gap is that
        of the end.
    """
    step = (end[0] - start[0], end[1] - start[1], end[2] - start[2])
    first, last = _part_between_ends(start, end, numbers)
    middle = 0.5 * (first + last)
    half_angle, half_angle_rate = jax.jvp(
        lambda *coordinates: _half_turn(coordinates, numbers),
        (start[0] + middle * step[0], start[1] + middle * step[1], start[2] + middle * step[2]),
        step,
    )
    turn = _cosine_and_sine(half_angle)
    # The angle 2 atan(tau) grows by 2 / (1 + tau^2) times the growth of tau.
    angle_rate = 2.0 * half_angle_rate / (1.0 + half_angle**2)
    across_normal, across_binormal = _turned(
        (start[1] + middle * step[1], start[2] + middle * step[2]), turn
    )
    step_normal, step_binormal = _turned(step[1:], turn)
    step_normal = step_normal + angle_rate * across_binormal
    step_binormal = step_binormal - angle_rate * across_normal
    fraction = jnp.clip(
        _nearest_to_cross_section(
            (across_normal - middle * step_normal, across_binormal - middle * step_binormal),
            (step_normal, step_binormal),
            half_sides,
        ),
        first,
        last,
    )
    # The other end itself, and not a sum that is rounded, so that a line whose lowest
    # place is an end has exactly the gap of that end.
    place = (
        jnp.where(fraction == 1.0, end[0], start[0] + fraction * step[0]),
        jnp.where(fraction == 1.0, end[1], start[1] + fraction * step[1]),
        jnp.where(fraction == 1.0, end[2], start[2] + fraction * step[2]),
    )
    return _piece_gaps(place, numbers, half_sides)


@jax.custom_jvp
def _lowest_gap_of_lines(
    start: tuple[Array, Array, Array],
    end: tuple[Array, Array, Array],
    numbers: tuple[Array, ...],
    half_sides: tuple[Array, Array],
) -> Array:
    """Smallest gap from each straight line to the pieces of one winding pack.

    Parameters
    ----------
    start : tuple[Array, Array, Array]
        The offset of the first end of each line from the centre of each piece along
        its tangent, its normal and its binormal, in m, each of shape ``(..., N)``.
    end : tuple[Array, Array, Array]
        The same for the other end of each line.
    numbers : tuple[Array, ...]
        The ten numbers of the ends and of the turn of each piece, which
        `_winding_pack_pieces` gives after its frame, each of shape ``(N,)``.
    half_sides : tuple[Array, Array]
        Half the side of a cross-section along its normal and half the side along its
        binormal, in m, scalars.

    Returns
    -------
    Array
        The smallest of the gaps of `_lowest_gaps_of_lines` over the pieces, in m, of
        shape ``(...,)``, and ``inf`` for no pieces.
    """
    lowest = _lowest_gaps_of_lines(start, end, numbers, half_sides)
    return jnp.min(lowest, axis=-1, initial=jnp.inf)


@_lowest_gap_of_lines.defjvp
def _lowest_gap_of_lines_derivative(
    primals: tuple[Any, ...], tangents: tuple[Any, ...]
) -> tuple[Array, Array]:
    """Smallest gap of each line to the pieces and its change, for JAX to differentiate it.

    The smallest of the gaps changes as the gap to the piece that holds it, so the
    change is taken through that one piece for each line, and not through all of
    them: a gradient then costs a share of ``1 / N`` of what it costs through every
    piece. Where several pieces hold the smallest gap, the last of them is taken.

    Parameters
    ----------
    primals : tuple[Any, ...]
        The arguments of `_lowest_gap_of_lines`.
    tangents : tuple[Any, ...]
        Their rates of change, of the shapes and in the units of ``primals``.

    Returns
    -------
    tuple[Array, Array]
        The smallest gap of each line and its rate of change, in m, each of shape
        ``(...,)``.
    """
    piece = _last_holder(_lowest_gaps_of_lines(*stop_gradient(primals)))

    def in_one_piece(
        start: tuple[Array, Array, Array],
        end: tuple[Array, Array, Array],
        numbers: tuple[Array, ...],
        half_sides: tuple[Array, Array],
    ) -> Array:
        """Return the gap from each line to the piece that holds its smallest gap.

        Parameters
        ----------
        start : tuple[Array, Array, Array]
            The offset of the first end of each line from the centre of each piece
            along its tangent, its normal and its binormal, in m, each of shape
            ``(..., N)``.
        end : tuple[Array, Array, Array]
            The same for the other end of each line.
        numbers : tuple[Array, ...]
            The ten numbers of the ends and of the turn of each piece, each of shape
            ``(N,)``.
        half_sides : tuple[Array, Array]
            Half the two sides of a cross-section, in m, scalars.

        Returns
        -------
        Array
            The gap of `_lowest_gaps_of_lines` to that one piece, in m, of shape
            ``(...,)``.
        """

        def of_piece(coordinate: Array) -> Array:
            """Return the offsets from the piece that holds the smallest gap.

            Parameters
            ----------
            coordinate : Array
                An offset from every piece, in m, of shape ``(..., N)``.

            Returns
            -------
            Array
                The offset from that piece, in m, of shape ``(...,)``.
            """
            return jnp.take_along_axis(coordinate, piece[..., None], axis=-1)[..., 0]

        return _lowest_gaps_of_lines(
            (of_piece(start[0]), of_piece(start[1]), of_piece(start[2])),
            (of_piece(end[0]), of_piece(end[1]), of_piece(end[2])),
            tuple(number[piece] for number in numbers),
            half_sides,
        )

    gap, gap_rate = jax.jvp(in_one_piece, primals, tangents)
    return gap, gap_rate


def _last_holder(lowest: Array) -> Array:
    """Index of the last entry along the last axis that holds the smallest of them.

    Parameters
    ----------
    lowest : Array
        Values in any units, of shape ``(..., N)``.

    Returns
    -------
    Array
        The index, of shape ``(...,)``, and 0 for no entries.
    """
    smallest = jnp.min(lowest, axis=-1, initial=jnp.inf, keepdims=True)
    return jnp.max(
        jnp.where(lowest == smallest, jnp.arange(lowest.shape[-1]), 0), axis=-1, initial=0
    )


def _values_of_lines(line_exponent: Array, start_exponent: Array, length: Array) -> Array:
    r"""Value that each line between two samples adds to a smooth minimum.

    Parameters
    ----------
    line_exponent : Array
        Minus the lowest gap :math:`g^*` of each line over the smoothing length,
        dimensionless, of shape ``(..., N)`` for the ``N`` lines of a closed row of
        samples: line ``i`` runs from sample ``i`` to the next, and the last to the
        first.
    start_exponent : Array
        The logarithm of the sum of :math:`e^{-g / \ell}` over the gaps :math:`g` of
        each sample, dimensionless, of shape ``(..., N)``.
    length : Array
        The smoothing length :math:`\ell`, in m, a scalar.

    Returns
    -------
    Array
        For each line the value :math:`v` for which :math:`e^{-v / \ell}` is its
        share of the sum, in m, of shape ``(..., N)``. With
        :math:`X = e^{-g^* / \ell}` and :math:`E` the sum of the exponentials of its
        two ends, the share is :math:`\max(X - E, 0)^2 / X`, and the value is ``inf``
        where the share is zero.
    """
    ends_exponent = jnp.logaddexp(start_exponent, jnp.roll(start_exponent, -1, axis=-1))
    share = -jnp.expm1(jnp.minimum(ends_exponent - line_exponent, 0.0))
    is_lower = share > 0.0
    return jnp.where(
        is_lower,
        -length * (line_exponent + 2.0 * jnp.log(jnp.where(is_lower, share, 1.0))),
        jnp.inf,
    )


def _smallest_pack_gap(
    place: Array,
    pieces: tuple[Array, ...],
    half_sides: tuple[Array, Array],
    smoothing_length: ArrayLike,
) -> Array:
    r"""Smooth minimum of the gaps from the surface of one winding pack to another.

    Parameters
    ----------
    place : Array
        The sampled places on every cross-section of the first winding pack, in m, of
        shape ``(R, N, 3)`` for ``R`` places on each of ``N`` cross-sections.
    pieces : tuple[Array, ...]
        The pieces of the other coil, as `_winding_pack_pieces` gives them.
    half_sides : tuple[Array, Array]
        Half the side of a cross-section along its normal and half the side along its
        binormal, in m, scalars.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar.

    Returns
    -------
    Array
        The smooth minimum, in m, a scalar, of the gaps from every place to every piece
        and of one value for each straight line from a place to the same place of the
        next cross-section. With :math:`g^*` the lowest gap of the line to a piece, as
        `_lowest_gap_of_lines` gives it, :math:`X = e^{-g^* / \ell}` and :math:`E`
        the sum of :math:`e^{-g / \ell}` over the gaps :math:`g` from its two ends to
        the pieces, the line adds :math:`\max(X - E, 0)^2 / X` to the sum of the
        smooth minimum. With its two ends it adds :math:`3 X / 4` at the least, so
        that the result is at most :math:`g^* + \ell \ln(4 / 3)`, and its share rises
        from zero without a jump of the derivative.
    """
    length = jnp.asarray(smoothing_length, dtype=jnp.float64)
    start = _in_frames(place, pieces)
    end = (
        jnp.roll(start[0], -1, axis=1),
        jnp.roll(start[1], -1, axis=1),
        jnp.roll(start[2], -1, axis=1),
    )
    numbers = pieces[4:]
    gap = _piece_gaps(start, numbers, half_sides)
    line_exponent = -_lowest_gap_of_lines(start, end, numbers, half_sides) / length
    start_exponent = logsumexp(-gap / length, axis=-1)
    of_line = _values_of_lines(line_exponent, start_exponent, length)
    # The smooth minimum of the gaps from one place to the pieces, for every place: the
    # smooth minimum of these is that of all the gaps, with their exponentials taken once.
    of_place = -length * start_exponent
    return smooth_minimum(jnp.concatenate([jnp.ravel(of_place), jnp.ravel(of_line)]), length)


def _smallest_piece_gap(
    position: Array,
    pieces: tuple[Array, ...],
    half_sides: tuple[Array, Array],
    smoothing_length: ArrayLike,
) -> Array:
    """Smooth minimum of the gaps from points to the pieces of one winding pack.

    Parameters
    ----------
    position : Array
        The points, in m, of shape ``(P, 3)``.
    pieces : tuple[Array, ...]
        The pieces of one coil, as `_winding_pack_pieces` gives them.
    half_sides : tuple[Array, Array]
        Half the side of a cross-section along its normal and half the side along its
        binormal, in m, scalars.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.

    Returns
    -------
    Array
        The smooth minimum of the gaps from every point to every piece, in m, a scalar.
    """
    gap = _piece_gaps(_in_frames(position, pieces), pieces[4:], half_sides)
    return smooth_minimum(gap, smoothing_length)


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


def _smallest_segment_gap(
    position: Array, segments: tuple[Array, ...], smoothing_length: ArrayLike
) -> Array:
    """Smooth minimum of the distances from points to the tangent segments of one coil.

    Parameters
    ----------
    position : Array
        The points, in m, of shape ``(Q, 3)``.
    segments : tuple[Array, ...]
        The tangent segments of one coil, as `_segment_gaps` takes them.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.

    Returns
    -------
    Array
        The smooth minimum of the distances from every point to every segment, in m, a
        scalar.
    """
    return smooth_minimum(_segment_gaps(position, segments), smoothing_length)


def _line_segment_gaps(
    start: Array, step: Array, centre: Array, tangent: Array, half_length: Array
) -> Array:
    r"""Closest approach of straight lines to tangent segments, away from the ends of the lines.

    With :math:`\mathbf{P}(s) = \mathbf{x} + s \, \mathbf{d}`, :math:`0 \le s \le 1`,
    a line and :math:`\mathbf{Q}(u) = \mathbf{c} + u \, \mathbf{t}`,
    :math:`|u| \le h`, a segment, the squared distance
    :math:`|\mathbf{P}(s) - \mathbf{Q}(u)|^2` is a convex quadratic of :math:`(s, u)`
    on a rectangle. It is smallest where both of its derivatives vanish,

    .. math::

        s_0 = \frac{b f - c}{a - b^2}, \qquad u_0 = \frac{a f - b c}{a - b^2},
        \qquad a = \mathbf{d} \cdot \mathbf{d}, \quad
        b = \mathbf{d} \cdot \mathbf{t}, \quad
        c = \mathbf{d} \cdot \mathbf{r}, \quad f = \mathbf{t} \cdot \mathbf{r},
        \quad \mathbf{r} = \mathbf{x} - \mathbf{c},

    if that place is in the rectangle, and on an edge of the rectangle if not, where it
    is the distance from an end of the one to the other [1]_. The derivation is that of
    two linear equations, and needs the reference for nothing else.

    Parameters
    ----------
    start : Array
        The first end :math:`\mathbf{x}` of each line, in m, of shape ``(..., 3)``.
    step : Array
        The vector :math:`\mathbf{d}` from the first end of each line to the other, in
        m, of shape ``(..., 3)``.
    centre : Array
        The centre :math:`\mathbf{c}` of each segment, in m, of shape ``(..., 3)``.
    tangent : Array
        The unit vector :math:`\mathbf{t}` along each segment, of shape ``(..., 3)``.
    half_length : Array
        Half the length :math:`h` of each segment, in m, of shape ``(...,)``.

    Returns
    -------
    Array
        For each line and segment the smallest of three distances, in m, of the
        broadcast shape ``(...,)``: that at :math:`(s_0, u_0)` where the place is in
        the rectangle, and those from the two ends of the segment to the line. It is
        the closest approach of the two unless that is at an end of the line, and then
        it is not below the distance from that end to the segment, which
        `_segment_gaps` gives. For parallel lines the two equations have no single
        solution, and the ends cover them. Its derivative is returned as zero where it
        is zero.

    References
    ----------
    .. [1] V. J. Lumelsky, "On fast computation of distance between line segments",
       Information Processing Letters 21, 55 (1985),
       DOI 10.1016/0020-0190(85)90032-8.
    """
    separation = start - centre
    squared_step = _dot(step, step)
    along = _dot(step, tangent)
    step_offset = _dot(step, separation)
    tangent_offset = _dot(tangent, separation)
    determinant = squared_step - along**2
    fraction = _ratio(along * tangent_offset - step_offset, determinant)
    place = _ratio(squared_step * tangent_offset - along * step_offset, determinant)
    is_inside = (
        (determinant > 0.0)
        & (fraction >= 0.0)
        & (fraction <= 1.0)
        & (jnp.abs(place) <= half_length)
    )
    between = separation + fraction[..., None] * step - place[..., None] * tangent
    lowest = jnp.where(is_inside, _root(_dot(between, between)), jnp.inf)
    for end_place in (-half_length, half_length):
        # The place on the line that is nearest to this end of the segment.
        from_end = separation - end_place[..., None] * tangent
        nearest = jnp.clip(_ratio(-_dot(step, from_end), squared_step), 0.0, 1.0)
        across = from_end + nearest[..., None] * step
        lowest = jnp.minimum(lowest, _root(_dot(across, across)))
    return lowest


@jax.custom_jvp
def _lowest_segment_gap_of_lines(start: Array, end: Array, segments: tuple[Array, ...]) -> Array:
    """Smallest gap from each straight line to the tangent segments of one centre line.

    Parameters
    ----------
    start : Array
        The first end of each line, in m, of shape ``(Q, 3)``.
    end : Array
        The other end of each line, in m, of shape ``(Q, 3)``.
    segments : tuple[Array, ...]
        The tangent segments of one coil, as `_segment_gaps` takes them.

    Returns
    -------
    Array
        The smallest of the gaps of `_line_segment_gaps` over the segments, in m, of
        shape ``(Q,)``, and ``inf`` for no segments.
    """
    lowest = _line_segment_gaps(start[:, None, :], (end - start)[:, None, :], *segments)
    return jnp.min(lowest, axis=-1, initial=jnp.inf)


@_lowest_segment_gap_of_lines.defjvp
def _lowest_segment_gap_of_lines_derivative(
    primals: tuple[Any, ...], tangents: tuple[Any, ...]
) -> tuple[Array, Array]:
    """Smallest gap of each line to the segments and its change, for JAX to differentiate it.

    As for `_lowest_gap_of_lines`, the change is taken through the one segment that
    holds the smallest gap of each line, and the last of them where several do.

    Parameters
    ----------
    primals : tuple[Any, ...]
        The arguments of `_lowest_segment_gap_of_lines`.
    tangents : tuple[Any, ...]
        Their rates of change, of the shapes and in the units of ``primals``.

    Returns
    -------
    tuple[Array, Array]
        The smallest gap of each line and its rate of change, in m, each of shape
        ``(Q,)``.
    """
    start, end, segments = stop_gradient(primals)
    segment = _last_holder(
        _line_segment_gaps(start[:, None, :], (end - start)[:, None, :], *segments)
    )

    def in_one_segment(start: Array, end: Array, segments: tuple[Array, ...]) -> Array:
        """Return the gap from each line to the segment that holds its smallest gap.

        Parameters
        ----------
        start : Array
            The first end of each line, in m, of shape ``(Q, 3)``.
        end : Array
            The other end of each line, in m, of shape ``(Q, 3)``.
        segments : tuple[Array, ...]
            The tangent segments of one coil, as `_segment_gaps` takes them.

        Returns
        -------
        Array
            The gap of `_line_segment_gaps` to that one segment, in m, of shape
            ``(Q,)``.
        """
        return _line_segment_gaps(start, end - start, *(part[segment] for part in segments))

    gap, gap_rate = jax.jvp(in_one_segment, primals, tangents)
    return gap, gap_rate


def _smallest_centre_line_gap(
    position: Array, segments: tuple[Array, ...], smoothing_length: ArrayLike
) -> Array:
    r"""Smooth minimum of the distances from one centre line to the tangent segments of another.

    Parameters
    ----------
    position : Array
        The points of the first centre line in their order around it, in m, of shape
        ``(N, 3)``.
    segments : tuple[Array, ...]
        The tangent segments of the other coil, as `_segment_gaps` takes them.
    smoothing_length : ArrayLike
        Length :math:`\ell` of the smooth minimum, in m, a scalar.

    Returns
    -------
    Array
        The smooth minimum, in m, a scalar, of the distances from every point to every
        segment and of one value for the straight line from each point to the next, and
        from the last to the first: the value of `_values_of_lines` for the lowest gap
        :math:`g^*` of that line, as `_lowest_segment_gap_of_lines` gives it. With its
        two ends a line adds :math:`3 X / 4` at the least to the sum, with
        :math:`X = e^{-g^* / \ell}`, so that the result is at most
        :math:`g^* + \ell \ln(4 / 3)`. The result is the smooth minimum of the
        distances of the points alone, less what the lines lower it by, and it is
        that smooth minimum in every bit where the lines lower it by less than
        rounding: where none counts, and where those that do lie many lengths
        :math:`\ell` above the smallest distance.
    """
    length = jnp.asarray(smoothing_length, dtype=jnp.float64)
    gap = _segment_gaps(position, segments)
    of_points = smooth_minimum(gap, length)
    lowest = _lowest_segment_gap_of_lines(position, jnp.roll(position, -1, axis=0), segments)
    of_line = _values_of_lines(-lowest / length, logsumexp(-gap / length, axis=-1), length)
    # The smooth minimum of zero and of the heights of the lines above that of the
    # points is what the lines take off it: exactly zero where they add nothing.
    return of_points + smooth_minimum(jnp.concatenate([jnp.zeros(1), of_line - of_points]), length)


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
    position: Array,
    coils: tuple[Array, ...],
    smallest_gap: _SmallestGap,
    smoothing_length: ArrayLike,
) -> Array:
    """Smooth minimum of the gaps from points of each coil to the other coils.

    Parameters
    ----------
    position : Array
        Points of each of the first ``F`` coils, in m, with the coils along its first
        axis and of the shape that ``smallest_gap`` takes for each coil.
    coils : tuple[Array, ...]
        Arrays that describe the tangent segments or the pieces of all ``C`` coils,
        each with the coils along its first axis.
    smallest_gap : _SmallestGap
        Function that gives the smooth minimum of the gaps from the points of one coil
        to another coil, in m.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.

    Returns
    -------
    Array
        The smooth minimum over each of the first ``F`` coils and every other coil, in
        m, a scalar. Fewer than two coils give ``inf``.
    """
    first_coils = jnp.arange(position.shape[0])
    coil = jnp.arange(coils[0].shape[0])

    def gap_of_coil(first: tuple[Array, Array]) -> Array:
        """Smooth minimum of the gaps from the points of one coil to the other coils.

        Parameters
        ----------
        first : tuple[Array, Array]
            The index of the coil, and its points, in m.

        Returns
        -------
        Array
            The smooth minimum, in m, a scalar.
        """
        first_coil, first_position = first

        def gap_to_coil(second: tuple[Array, tuple[Array, ...]]) -> Array:
            """Smooth minimum of the gaps from those points to one coil.

            Parameters
            ----------
            second : tuple[Array, tuple[Array, ...]]
                The index of the coil, and the arrays that describe it.

            Returns
            -------
            Array
                The smooth minimum, in m, a scalar, and ``inf`` for the coil that the
                points are on.
            """
            second_coil, second_arrays = second
            gap = smallest_gap(first_position, second_arrays)
            return jnp.where(first_coil == second_coil, jnp.inf, gap)

        # One coil at a time, so that the memory needed does not grow with the number
        # of coils.
        gap_to_each_coil: Array = jax.lax.map(gap_to_coil, (coil, coils))
        return smooth_minimum(gap_to_each_coil, smoothing_length)

    gap_of_each_coil: Array = jax.lax.map(gap_of_coil, (first_coils, position))
    return smooth_minimum(gap_of_each_coil, smoothing_length)


def _smallest_gap_to_points(
    position: Array,
    coils: tuple[Array, ...],
    smallest_gap: _SmallestGap,
    smoothing_length: ArrayLike,
) -> Array:
    """Smooth minimum of the gaps from given points to every coil.

    Parameters
    ----------
    position : Array
        The points, in m, of shape ``(P, 3)``.
    coils : tuple[Array, ...]
        Arrays that describe the tangent segments or the pieces of the coils, each with
        the coils along its first axis.
    smallest_gap : _SmallestGap
        Function that gives the smooth minimum of the gaps from points to one coil, in
        m.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.

    Returns
    -------
    Array
        The smooth minimum over every point and every coil, in m, a scalar. No point,
        and no coil, give ``inf``.
    """
    # One coil at a time, so that the memory needed does not grow with the number of
    # coils.
    gap_to_each_coil: Array = jax.lax.map(
        lambda coil_arrays: smallest_gap(position, coil_arrays), coils
    )
    return smooth_minimum(gap_to_each_coil, smoothing_length)
