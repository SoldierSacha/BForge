"""The squared flux of a magnetic field through a surface, which coils are to make small."""

from functools import reduce

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._guard import guarded
from bforge._validation import as_counted_vectors, as_scalar_set, as_vectors


def squared_flux(
    magnetic_field: ArrayLike,
    plasma_surface_normal: ArrayLike,
    surface_element_area: ArrayLike,
    target_normal_field: ArrayLike | None = None,
) -> Array:
    r"""Half the integral over a surface of the squared normal component of a field.

    A magnetic surface has no field across it, so coils that are to produce a plasma
    of a given boundary are sought by making this small on that boundary.

    Parameters
    ----------
    magnetic_field : ArrayLike
        Magnetic field at each point of the surface, in T, of shape ``(P, 3)``, such as
        `curve_set_magnetic_field` at the points of `surface_position`.
    plasma_surface_normal : ArrayLike
        Unit normal of the surface at each point, dimensionless, of shape ``(P, 3)``,
        such as `surface_normal`. A normal that is not of unit length multiplies the
        normal field of its point by its length.
    surface_element_area : ArrayLike
        Area that each point stands for, in m^2, of shape ``(P,)``, such as
        `surface_element_area`.
    target_normal_field : ArrayLike | None, optional
        Normal component that the field is to have at each point, in T, of shape
        ``(P,)``. Without it the target is zero. Where the plasma carries a current,
        the field of the coils and that of the current together are to have no normal
        component, so the target is minus the normal component of the field of that
        current.

    Returns
    -------
    Array
        The squared flux, in T^2 m^2, a scalar. It is zero where the normal field
        meets its target at every point. No points give zero. A point at which the
        field, the normal, the area or the target is not finite gives ``inf`` or
        ``nan``.

    Raises
    ------
    ValueError
        If ``magnetic_field`` does not have shape ``(P, 3)``, ``plasma_surface_normal``
        does not have shape ``(P, 3)`` for the same number of points ``P``, or
        ``surface_element_area`` or ``target_normal_field`` does not have shape
        ``(P,)``. One normal, area or target is not repeated for every point.

    Notes
    -----
    With :math:`\mathbf{B}_p` the field, :math:`\mathbf{n}_p` the normal,
    :math:`\Delta S_p` the area and :math:`B_{T,p}` the target at the point :math:`p`,

    .. math::

        f = \frac{1}{2} \sum_p \left( \mathbf{B}_p \cdot \mathbf{n}_p - B_{T,p} \right)^2
            \Delta S_p,

    which is the integral
    :math:`\frac{1}{2} \int (\mathbf{B} \cdot \mathbf{n} - B_T)^2 \, dS` over the part of
    the surface that the points stand for, to the error of the sum. It is Eq. (4) of
    [1]_ without the division by the field strength, which `relative_squared_flux`
    has, and with the target of the ``SquaredFlux`` of SIMSOPT [2]_.

    The sum is over the points given. With the points of half a field period, from
    `surface_position`, and a field that has the symmetry of a stellarator and the
    field periods of the surface, the squared flux of the whole surface is
    :math:`2 N_p` times the result, which is what ``SquaredFlux`` returns.

    The result follows the square of the field: it does not tell a small normal field
    from a small field.

    References
    ----------
    .. [1] C. Zhu, S. R. Hudson, Y. Song and Y. Wan, "New method to design
       stellarator coils without the winding surface", Nucl. Fusion 58, 016008
       (2018), DOI 10.1088/1741-4326/aa8e0a, arXiv:1705.02333, Eq. (4).
    .. [2] M. Landreman et al., "SIMSOPT: A flexible framework for stellarator
       optimization", J. Open Source Softw. 6, 3525 (2021), DOI 10.21105/joss.03525,
       class ``SquaredFlux`` in ``src/simsopt/objectives/fluxobjective.py``,
       https://github.com/hiddenSymmetries/simsopt.

    Examples
    --------
    Two points with the normal fields 3 T and -1 T, which stand for 0.5 m^2 and 2 m^2:

    >>> import bforge
    >>> field = [[1, 2, 3], [0, -1, 2]]
    >>> normal = [[0, 0, 1], [0, 1, 0]]
    >>> float(bforge.squared_flux(field, normal, [0.5, 2.0]))
    3.25
    """
    field = as_vectors(magnetic_field, "magnetic_field")
    normal, area = _normal_and_area(field, plasma_surface_normal, surface_element_area)
    target = (
        jnp.zeros_like(area)
        if target_normal_field is None
        else as_scalar_set(target_normal_field, field.shape[0], "target_normal_field")
    )
    # A product with a quantity that is not finite has it as its derivative. The flux
    # is then given as it comes out, and passes no derivative on.
    return guarded(
        lambda held_field, held_normal, held_area, held_target: (
            0.5
            * jnp.sum((jnp.sum(held_field * held_normal, axis=1) - held_target) ** 2 * held_area)
        ),
        _is_finite(field, normal, area, target),
        field,
        normal,
        area,
        target,
        hold=True,
    )


def relative_squared_flux(
    magnetic_field: ArrayLike,
    plasma_surface_normal: ArrayLike,
    surface_element_area: ArrayLike,
) -> Array:
    r"""Half the integral over a surface of the squared normal field over the field strength.

    The integrand is the squared sine of the angle at which the field crosses the
    surface, so the result does not change with the size of the field.

    Parameters
    ----------
    magnetic_field : ArrayLike
        Magnetic field at each point of the surface, in T, of shape ``(P, 3)``, such as
        `curve_set_magnetic_field` at the points of `surface_position`.
    plasma_surface_normal : ArrayLike
        Unit normal of the surface at each point, dimensionless, of shape ``(P, 3)``,
        such as `surface_normal`. A normal that is not of unit length multiplies the
        normal field of its point by its length.
    surface_element_area : ArrayLike
        Area that each point stands for, in m^2, of shape ``(P,)``, such as
        `surface_element_area`.

    Returns
    -------
    Array
        The relative squared flux, in m^2, a scalar. It is between zero, for a field
        that lies in the surface everywhere, and half the sum of the areas, for one
        that is along the normal everywhere. A point at which the field is exactly
        zero gives ``nan``, and one at which the field, the normal or the area is not
        finite gives ``inf`` or ``nan``. What rounding leaves of sources that cancel is
        in general not zero, and then gives a number: the notes say which. No points
        give zero.

    Raises
    ------
    ValueError
        If ``magnetic_field`` does not have shape ``(P, 3)``, ``plasma_surface_normal``
        does not have shape ``(P, 3)`` for the same number of points ``P``, or
        ``surface_element_area`` does not have shape ``(P,)``. One normal or area is
        not repeated for every point.

    Notes
    -----
    With :math:`\mathbf{B}_p` the field, :math:`\mathbf{n}_p` the normal and
    :math:`\Delta S_p` the area at the point :math:`p`, the result is the sum for the
    integral of Eq. (4) of [1]_,

    .. math::

        f_B = \int \frac{1}{2} \left( \frac{\mathbf{B} \cdot \mathbf{n}}{|\mathbf{B}|}
            \right)^2 dS \approx \frac{1}{2} \sum_p
            \frac{(\mathbf{B}_p \cdot \mathbf{n}_p)^2}{|\mathbf{B}_p|^2} \, \Delta S_p.

    The sum is over the points given, as in `squared_flux`: with the points of half a
    field period and a field that has the symmetries of the surface, the value for the
    whole surface is :math:`2 N_p` times the result. That is what the ``SquaredFlux`` of
    SIMSOPT returns with its definition ``"local"`` and no target. Eq. [1] of [2]_ is
    the same integral without the factor of one half.

    The result does not change with the size of the field, however small the field is,
    and the function is given the field and not its sources. It therefore cannot tell a
    small field from one that is what rounding leaves where the fields of several
    sources cancel: for such a field it returns the relative flux of that rounding, a
    number between zero and half the sum of the areas that says nothing of the sources,
    or ``nan`` where the rounding is exactly zero at a point.
    The second derivatives of the result with respect to the field grow as the inverse
    square of the field strength, so that a quantity which is taken from them, such as
    `curve_set_deviation_sensitivity`, has no bound there.

    References
    ----------
    .. [1] C. Zhu, S. R. Hudson, Y. Song and Y. Wan, "New method to design
       stellarator coils without the winding surface", Nucl. Fusion 58, 016008
       (2018), DOI 10.1088/1741-4326/aa8e0a, arXiv:1705.02333, Eq. (4).
    .. [2] F. Wechsung, M. Landreman, A. Giuliani, A. Cerfon and G. Stadler, "Precise
       stellarator quasi-symmetry can be achieved with electromagnetic coils", PNAS
       119, e2202084119 (2022), DOI 10.1073/pnas.2202084119, Eq. [1].

    Examples
    --------
    Two points with the normal fields 3 T and -1 T in fields of the squared strengths
    14 T^2 and 5 T^2, which stand for 0.5 m^2 and 2 m^2:

    >>> import bforge
    >>> field = [[1, 2, 3], [0, -1, 2]]
    >>> normal = [[0, 0, 1], [0, 1, 0]]
    >>> print(f"{float(bforge.relative_squared_flux(field, normal, [0.5, 2.0])):.4f}")
    0.3607
    """
    field = as_vectors(magnetic_field, "magnetic_field")
    normal, area = _normal_and_area(field, plasma_surface_normal, surface_element_area)
    has_field = jnp.all(jnp.sum(field**2, axis=1) > 0.0)
    # Where a point has no field or a quantity is not finite, the flux is given as it
    # comes out, and passes no derivative on.
    return guarded(
        lambda held_field, held_normal, held_area: (
            0.5
            * jnp.sum(
                jnp.sum(held_field * held_normal, axis=1) ** 2
                / jnp.sum(held_field**2, axis=1)
                * held_area
            )
        ),
        has_field & _is_finite(field, normal, area),
        field,
        normal,
        area,
        hold=True,
    )


def _normal_and_area(
    field: Array, plasma_surface_normal: ArrayLike, surface_element_area: ArrayLike
) -> tuple[Array, Array]:
    """Validate the normal of a surface and the area of its elements at the points of a field.

    Parameters
    ----------
    field : Array
        Magnetic field at each point, in T, of shape ``(P, 3)``.
    plasma_surface_normal : ArrayLike
        Unit normal of the surface at each point, dimensionless, of shape ``(P, 3)``.
    surface_element_area : ArrayLike
        Area that each point stands for, in m^2, of shape ``(P,)``.

    Returns
    -------
    tuple[Array, Array]
        The normal at each point, dimensionless and of shape ``(P, 3)``, and the area of
        each point, in m^2 and of shape ``(P,)``, both as ``float64`` arrays.

    Raises
    ------
    ValueError
        If ``plasma_surface_normal`` does not have shape ``(P, 3)`` or
        ``surface_element_area`` does not have shape ``(P,)``.
    """
    point_count = field.shape[0]
    normal = as_counted_vectors(plasma_surface_normal, point_count, "plasma_surface_normal")
    area = as_scalar_set(surface_element_area, point_count, "surface_element_area")
    return normal, area


def _is_finite(*quantities: Array) -> Array:
    """Find whether every entry of some quantities is finite.

    Parameters
    ----------
    *quantities : Array
        The quantities, in any units and of any shapes.

    Returns
    -------
    Array
        True where no entry of a quantity is ``nan`` or infinite, a scalar.
    """
    return reduce(jnp.logical_and, (jnp.all(jnp.isfinite(quantity)) for quantity in quantities))
