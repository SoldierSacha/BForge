"""Geometry of a toroidal plasma and of the components around it."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._guard import guarded_formula

# Generic reactor model of Sheffield and Spong: the factor by which the modular coils
# of a stellarator are longer than a circle of their average radius, and the peak
# field in T at which the structure of a coil takes the volume of its winding pack.
_COIL_LENGTH_FACTOR = 1.6
_COIL_STRUCTURE_FIELD = 12.0
_COIL_STRUCTURE_EXPONENT = 1.5


def torus_volume(major_radius: ArrayLike, minor_radius: ArrayLike) -> Array:
    r"""Volume of a torus with a circular cross-section.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the torus, in m.
    minor_radius : ArrayLike
        Minor radius of the torus, in m. For a stellarator, the average minor radius of
        the plasma.

    Returns
    -------
    Array
        The volume, in m^3, with the broadcast shape of the arguments. A negative major
        radius gives a negative volume. A minor radius larger than the major radius
        gives a number that is not the volume of a solid, because the disc then
        crosses the axis.

    Notes
    -----
    A disc of area :math:`\pi a^2` whose centre travels around a circle of length
    :math:`2 \pi R` sweeps the volume

    .. math::

        V = 2 \pi^2 R\, a^2

    (Pappus's centroid theorem). The plasma of a stellarator is not a circular torus;
    its average minor radius is the :math:`a` for which this expression gives its
    volume. The volume of a given configuration scales as :math:`R a^2` with its size
    [1]_.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (5).

    Examples
    --------
    >>> import bforge
    >>> float(bforge.torus_volume(12.74, 1.3))
    424.997
    """
    return guarded_formula(_torus_volume, major_radius, minor_radius)


def plasma_surface_area(
    major_radius: ArrayLike,
    minor_radius: ArrayLike,
    reference_major_radius: ArrayLike,
    reference_minor_radius: ArrayLike,
    reference_plasma_surface_area: ArrayLike,
) -> Array:
    r"""Surface area of a stellarator plasma, scaled from a reference size.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m.
    reference_major_radius : ArrayLike
        Major radius at which the reference area was computed, in m. Zero gives
        ``inf`` or ``nan``.
    reference_minor_radius : ArrayLike
        Average minor radius at which the reference area was computed, in m. Zero
        gives ``inf`` or ``nan``.
    reference_plasma_surface_area : ArrayLike
        Area of the last closed flux surface of the configuration at the reference
        size, in m^2.

    Returns
    -------
    Array
        The area of the last closed flux surface, in m^2, with the broadcast shape of
        the arguments. The arguments are not checked: the area has the sign of their
        product.

    Notes
    -----
    The surface of a stellarator plasma is larger than that of the circular torus
    with the same radii, :math:`4 \pi^2 R a`, by a factor that belongs to the
    configuration. The area :math:`\hat S` is therefore computed once from the shape
    of the plasma, at the radii :math:`\hat R` and :math:`\hat a`, and scaled as the
    area of a torus is [1]_:

    .. math::

        S = \hat S\, \frac{R}{\hat R}\, \frac{a}{\hat a}.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (5).

    Examples
    --------
    A plasma with 1960 m^2 at a major radius of 22 m, built at half the size:

    >>> import bforge
    >>> float(bforge.plasma_surface_area(11.0, 0.9, 22.0, 1.8, 1960.0))
    490.0
    """
    return guarded_formula(
        lambda area, major, major_reference, minor, minor_reference: (
            area * (major / major_reference) * (minor / minor_reference)
        ),
        reference_plasma_surface_area,
        major_radius,
        reference_major_radius,
        minor_radius,
        reference_minor_radius,
    )


def first_wall_area(
    plasma_surface_area: ArrayLike, minor_radius: ArrayLike, scrape_off_thickness: ArrayLike
) -> Array:
    r"""Area of a first wall that follows the plasma surface at a distance.

    Parameters
    ----------
    plasma_surface_area : ArrayLike
        Area of the last closed flux surface, in m^2.
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m. Zero gives ``inf`` or ``nan``.
    scrape_off_thickness : ArrayLike
        Average distance between the last closed flux surface and the first wall, in
        m.

    Returns
    -------
    Array
        The area of the first wall, in m^2, with the broadcast shape of the arguments.
        Openings for ports and divertors are not subtracted. A thickness below minus
        the minor radius gives a negative area.

    Notes
    -----
    The area of a torus is proportional to its minor radius, so a wall at the average
    minor radius :math:`a + \Delta` has the area [1]_

    .. math::

        A = S\, \frac{a + \Delta}{a}.

    References
    ----------
    .. [1] UKAEA, PROCESS systems code, documentation of the stellarator model,
       "Machine build", and ``st_build`` in ``process/models/stellarator/build.py``,
       https://github.com/ukaea/PROCESS at commit ``ab6f6ab7``. It follows from the
       scaling of [2]_ with the minor radius.
    .. [2] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (5).

    Examples
    --------
    A wall 0.3 m outside a plasma of 1960 m^2 and 1.8 m minor radius:

    >>> import bforge
    >>> float(bforge.first_wall_area(1960.0, 1.8, 0.3))
    2286.67
    """
    return guarded_formula(
        lambda area, radius, thickness: area * (radius + thickness) / radius,
        plasma_surface_area,
        minor_radius,
        scrape_off_thickness,
    )


def blanket_volume(
    major_radius: ArrayLike,
    minor_radius: ArrayLike,
    scrape_off_thickness: ArrayLike,
    first_wall_thickness: ArrayLike,
    blanket_thickness: ArrayLike,
) -> Array:
    r"""Volume of the first wall and the blanket around a plasma.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m.
    scrape_off_thickness : ArrayLike
        Average distance between the last closed flux surface and the first wall, in
        m.
    first_wall_thickness : ArrayLike
        Thickness of the first wall, in m.
    blanket_thickness : ArrayLike
        Thickness of the breeding blanket, in m.

    Returns
    -------
    Array
        The volume of the first wall and the blanket together, in m^3, with the
        broadcast shape of the arguments. Openings for ports and divertors are not
        subtracted. The arguments are not checked: the volume is negative where the two
        thicknesses add up to less than zero, and positive again where they add up to
        less than minus twice the minor radius of the first wall.

    Notes
    -----
    The blanket fills the space between two tori around the magnetic axis: the first
    wall at the minor radius :math:`a_w = a + \Delta` and the outer surface of the
    blanket at :math:`a_w + t`, where :math:`t` is the thickness of the first wall and
    the blanket together [1]_:

    .. math::

        V_\mathrm{blanket} = 2 \pi^2 R \left( (a_w + t)^2 - a_w^2 \right)
            = 2 \pi^2 R \, t \, (2 a_w + t).

    The product is what is evaluated: the difference of the two tori loses the digits
    of a thin layer. The source writes each torus with an ellipticity. Here both are
    circular, with the average minor radius, as in `torus_volume`.

    References
    ----------
    .. [1] J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion
       Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, Eq. (A.7).

    Examples
    --------
    >>> import bforge
    >>> float(bforge.blanket_volume(22.0, 1.8, 0.2, 0.05, 0.7))
    1547.06
    """

    def _volume(
        major: Array, minor: Array, scrape_off: Array, first_wall: Array, blanket: Array
    ) -> Array:
        """Volume between the torus of the first wall and that of the blanket, in m^3."""
        wall_minor_radius = minor + scrape_off
        thickness = first_wall + blanket
        # The difference of the two squares as a product, which keeps the digits of a
        # thin layer.
        return 2.0 * jnp.pi**2 * major * thickness * (2.0 * wall_minor_radius + thickness)

    return guarded_formula(
        _volume,
        major_radius,
        minor_radius,
        scrape_off_thickness,
        first_wall_thickness,
        blanket_thickness,
    )


def shield_volume(
    major_radius: ArrayLike,
    minor_radius: ArrayLike,
    scrape_off_thickness: ArrayLike,
    coil_major_radius: ArrayLike,
    coil_minor_radius: ArrayLike,
    winding_pack_width: ArrayLike,
    blanket_volume: ArrayLike,
) -> Array:
    r"""Volume between the blanket and the coils: shield, vacuum vessel and gaps.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m.
    scrape_off_thickness : ArrayLike
        Average distance between the last closed flux surface and the first wall, in
        m.
    coil_major_radius : ArrayLike
        Average major radius of the coils, in m.
    coil_minor_radius : ArrayLike
        Average minor radius of the coils, to the centre of their winding packs, in
        m.
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m.
    blanket_volume : ArrayLike
        Volume of the first wall and the blanket, in m^3.

    Returns
    -------
    Array
        The volume of the shield and the gaps, in m^3, with the broadcast shape of
        the arguments. It is negative where the coils are too small to hold the
        blanket.

    Notes
    -----
    It is the volume inside the inner edge of the coils, a torus of minor radius
    :math:`a_c - w / 2` around the major radius :math:`R_c` of the coils, less the
    chamber inside the first wall and the blanket [1]_:

    .. math::

        V_\mathrm{shield} = 2 \pi^2 R_c \left( a_c - \tfrac{1}{2} w \right)^2
            - 2 \pi^2 R\, a_w^2 - V_\mathrm{blanket}.

    The source writes each torus with an ellipticity. Here both are circular. All of
    this volume is counted as shield, whatever the thicknesses of the shield and the
    vessel of the radial build: the coils of a stellarator are further from the
    plasma almost everywhere than at their closest point.

    References
    ----------
    .. [1] J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion
       Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, Eqs. (A.6) and (A.8).

    Examples
    --------
    >>> import bforge
    >>> float(bforge.shield_volume(22.0, 1.8, 0.2, 22.1, 4.7, 0.6, 1547.06))
    5161.43
    """

    def _volume(
        major: Array,
        minor: Array,
        scrape_off: Array,
        coil_major: Array,
        coil_minor: Array,
        width: Array,
        blanket: Array,
    ) -> Array:
        """Volume inside the coils less the chamber and the blanket, in m^3."""
        wall_minor_radius = minor + scrape_off
        coil_inner_radius = coil_minor - 0.5 * width
        return (
            _torus_volume(coil_major, coil_inner_radius)
            - _torus_volume(major, wall_minor_radius)
            - blanket
        )

    return guarded_formula(
        _volume,
        major_radius,
        minor_radius,
        scrape_off_thickness,
        coil_major_radius,
        coil_minor_radius,
        winding_pack_width,
        blanket_volume,
    )


def coil_volume(
    coil_count: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    coil_minor_radius: ArrayLike,
    peak_coil_field: ArrayLike,
) -> Array:
    r"""Volume of the coils of a stellarator with the structure that belongs to them.

    Parameters
    ----------
    coil_count : ArrayLike
        Number of coils, dimensionless.
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m.
    winding_pack_ratio : ArrayLike
        Radial width of the winding pack over its toroidal width, dimensionless. Zero
        gives ``inf`` or ``nan``.
    coil_minor_radius : ArrayLike
        Average minor radius of the coils, in m.
    peak_coil_field : ArrayLike
        Largest magnetic field strength on the conductor, in T. A negative value
        gives ``nan``. The derivative at zero is the slope from the positive side.

    Returns
    -------
    Array
        The volume of the winding packs and of their local structure, in m^3, with
        the broadcast shape of the arguments.

    Notes
    -----
    The winding packs have the area :math:`A = N w^2 / r` in all. The structure that
    holds each against its own forces is costed with it and takes the volume of the
    winding pack times :math:`(B_\mathrm{max} / 12\,\mathrm{T})^{1.5}`. A modular
    coil is longer than the circle of its average radius, by a factor of 1.6 [1]_:

    .. math::

        V_\mathrm{coil} = 1.6\, A \left( 1
            + \left( \frac{B_\mathrm{max}}{12} \right)^{1.5} \right) 2 \pi a_c.

    The source sizes the winding pack from a current density that it assumes. Here
    the winding pack is that of the design. Section 9.3 of
    ``docs/validation.md`` says where the source takes the factor 1.6 from.

    References
    ----------
    .. [1] J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion
       Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, Eqs. (27), (A.4) and
       (A.5), and Section III.B.1 for the factor 1.6.

    Examples
    --------
    Fifty coils with winding packs of 0.6 m by 0.5 m:

    >>> import bforge
    >>> float(bforge.coil_volume(50.0, 0.6, 1.2, 4.7, 12.8))
    1489.5
    """
    return guarded_formula(
        lambda count, width, ratio, minor_radius, field: (
            _COIL_LENGTH_FACTOR
            * (count * width * width / ratio)
            * (1.0 + (field / _COIL_STRUCTURE_FIELD) ** _COIL_STRUCTURE_EXPONENT)
            * (2.0 * jnp.pi * minor_radius)
        ),
        coil_count,
        winding_pack_width,
        winding_pack_ratio,
        coil_minor_radius,
        peak_coil_field,
    )


def structure_volume(
    coil_major_radius: ArrayLike,
    coil_minor_radius: ArrayLike,
    winding_pack_width: ArrayLike,
    coil_volume: ArrayLike,
) -> Array:
    r"""Volume of the structure that supports the coils of a stellarator.

    Parameters
    ----------
    coil_major_radius : ArrayLike
        Average major radius of the coils, in m.
    coil_minor_radius : ArrayLike
        Average minor radius of the coils, in m.
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m.
    coil_volume : ArrayLike
        Volume of the coils with their local structure, as `coil_volume` gives it,
        in m^3.

    Returns
    -------
    Array
        The volume of the support structure, in m^3, with the broadcast shape of the
        arguments. It is negative where the coils are so many or so thick that they
        would fill more than the shell.

    Notes
    -----
    The structure is taken to be a toroidal shell at the radius of the coils and
    twice as thick as their winding packs, less the coils and their local structure,
    which are costed separately [1]_:

    .. math::

        V_\mathrm{structure} = 2 \pi^2 R_c \left( (a_c + w)^2 - (a_c - w)^2 \right)
            - \frac{V_\mathrm{coil}}{1.6}
            = 8 \pi^2 R_c \, a_c \, w - \frac{V_\mathrm{coil}}{1.6}.

    The product is what is evaluated: the difference of the two tori loses the digits
    of a thin winding pack. The factor 1.6 that `coil_volume` applies to the length of
    a coil is not in the volume the source subtracts. The source writes the shell with
    an ellipticity; here it is circular.

    References
    ----------
    .. [1] J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion
       Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, Eq. (A.9).

    Examples
    --------
    >>> import bforge
    >>> float(bforge.structure_volume(22.1, 4.7, 0.6, 1489.5))
    3989.81
    """

    def _volume(major: Array, minor: Array, width: Array, coils: Array) -> Array:
        """Volume of the shell around the coils less that of the coils, in m^3."""
        # The difference of the two squares as a product, which keeps the digits of a
        # thin winding pack.
        shell_volume = 8.0 * jnp.pi**2 * major * minor * width
        return shell_volume - coils / _COIL_LENGTH_FACTOR

    return guarded_formula(
        _volume, coil_major_radius, coil_minor_radius, winding_pack_width, coil_volume
    )


def fusion_island_volume(
    coil_major_radius: ArrayLike, coil_minor_radius: ArrayLike, winding_pack_width: ArrayLike
) -> Array:
    r"""Volume of the cylinder that encloses the coils of a plant.

    Parameters
    ----------
    coil_major_radius : ArrayLike
        Average major radius of the coils, in m.
    coil_minor_radius : ArrayLike
        Average minor radius of the coils, in m.
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m.

    Returns
    -------
    Array
        The volume of the fusion island, in m^3, with the broadcast shape of the
        arguments. The cost of the reactor building is scaled with it.

    Notes
    -----
    The cylinder reaches the outer side of the winding packs of the outer legs of the
    coils, at the radius :math:`R_c + a_c + w / 2`, and that far above and below the
    midplane [1]_:

    .. math::

        V_\mathrm{island} = \pi \left( R_c + a_c + \tfrac{1}{2} w \right)^2
            \cdot 2 \left( a_c + \tfrac{1}{2} w \right).

    The source has the larger vertical radius of an elliptical coil in the height.
    Here the coil is circular, with its average radius.

    References
    ----------
    .. [1] J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion
       Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, Eq. (A.13).

    Examples
    --------
    >>> import bforge
    >>> float(bforge.fusion_island_volume(22.1, 4.7, 0.6))
    23072.2
    """

    def _volume(major: Array, minor: Array, width: Array) -> Array:
        """Volume of the cylinder that reaches the outer side of the coils, in m^3."""
        outer_extent = minor + 0.5 * width
        cylinder_radius = major + outer_extent
        return jnp.pi * cylinder_radius * cylinder_radius * 2.0 * outer_extent

    return guarded_formula(_volume, coil_major_radius, coil_minor_radius, winding_pack_width)


def _torus_volume(major_radius: Array, minor_radius: Array) -> Array:
    """Volume of a torus with a circular cross-section, without a guard.

    Parameters
    ----------
    major_radius : Array
        Major radius of the torus, in m.
    minor_radius : Array
        Minor radius of the torus, in m.

    Returns
    -------
    Array
        The volume, in m^3, as `torus_volume` describes it. A radius that is ``nan``
        makes the derivative with respect to the other ``nan``.
    """
    return 2.0 * jnp.pi**2 * major_radius * minor_radius * minor_radius
