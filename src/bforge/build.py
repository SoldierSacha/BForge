"""Radial build of a stellarator between its plasma and its coils."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike


def coil_plasma_distance(
    major_radius: ArrayLike,
    minor_radius: ArrayLike,
    reference_major_radius: ArrayLike,
    reference_minor_radius: ArrayLike,
    reference_coil_plasma_distance: ArrayLike,
    coil_plasma_distance_slope: ArrayLike,
) -> Array:
    r"""Smallest distance between the plasma and the coils, scaled from a reference size.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the plasma, in m. The coils are scaled with it.
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m.
    reference_major_radius : ArrayLike
        Major radius at which the reference distance was computed, in m. Zero gives
        ``inf`` or ``nan``.
    reference_minor_radius : ArrayLike
        Average minor radius at which the reference distance was computed, in m.
    reference_coil_plasma_distance : ArrayLike
        Smallest distance between the last closed flux surface and the centre line of
        a coil at the reference size, in m.
    coil_plasma_distance_slope : ArrayLike
        Derivative of the distance with respect to the minor radius at a fixed major
        radius, dimensionless. It is -1 where the plasma edge moves out by what the
        average minor radius grows, and below -1 where the plasma bulges towards the
        coil. PROCESS stores this number plus one as
        ``derivative_min_LCFS_coils_dist``.

    Returns
    -------
    Array
        The distance from the last closed flux surface to the centre line of the
        nearest coil, in m, with the broadcast shape of the arguments. It is negative
        where the plasma would reach past the coil.

    Notes
    -----
    The shape of the coils is fixed and their size follows the major radius, so a
    device enlarged as a whole has its reference distance :math:`\hat d` enlarged by
    :math:`R / \hat R`. A plasma whose minor radius :math:`a` is not the enlarged
    reference :math:`\hat a R / \hat R` changes the distance to first order, at the
    rate :math:`f = \partial d / \partial a` [1]_:

    .. math::

        d = \frac{R}{\hat R}\, \hat d
            + f \left( a - \frac{R}{\hat R}\, \hat a \right).

    The distance is measured at the one place where the coils come closest, so it
    says nothing about the room elsewhere around the plasma.

    The PROCESS code writes the same expression as
    :math:`(R / \hat R)(\hat d + \hat a) - a + f_P\,(a - \hat a R / \hat R)`, so its
    parameter is :math:`f_P = f + 1`.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (58), where it is written with the aspect ratios :math:`A = R / a`.

    Examples
    --------
    A configuration with 1.9 m between plasma and coils at a major radius of 22 m,
    built at half the size:

    >>> import bforge
    >>> float(bforge.coil_plasma_distance(11.0, 0.9, 22.0, 1.8, 1.9, -1.6))
    0.95
    """
    size_ratio = jnp.asarray(major_radius, dtype=jnp.float64) / jnp.asarray(
        reference_major_radius, dtype=jnp.float64
    )
    scaled_reference_minor_radius = size_ratio * jnp.asarray(
        reference_minor_radius, dtype=jnp.float64
    )
    minor_radius_excess = (
        jnp.asarray(minor_radius, dtype=jnp.float64) - scaled_reference_minor_radius
    )
    return (
        size_ratio * jnp.asarray(reference_coil_plasma_distance, dtype=jnp.float64)
        + jnp.asarray(coil_plasma_distance_slope, dtype=jnp.float64) * minor_radius_excess
    )


def coil_thickness(
    winding_pack_width: ArrayLike,
    coil_case_thickness: ArrayLike,
    winding_pack_insulation_thickness: ArrayLike,
) -> Array:
    r"""Radial thickness of a coil: its winding pack inside insulation and a case.

    Parameters
    ----------
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m.
    coil_case_thickness : ArrayLike
        Thickness of the structural case on one side of the winding pack, in m. The
        side facing the plasma and the far side are taken to be equal.
    winding_pack_insulation_thickness : ArrayLike
        Thickness of the ground insulation on one side of the winding pack, in m.

    Returns
    -------
    Array
        The radial thickness of the coil, in m, with the broadcast shape of the
        arguments. The arguments are not checked: a negative thickness is subtracted.

    Notes
    -----
    Along the radial direction a coil is its case, the insulation, the winding pack,
    the insulation and the case again [1]_:

    .. math::

        t_\mathrm{coil} = w + 2\, t_\mathrm{insulation} + 2\, t_\mathrm{case}.

    The case thickness is an input. `peak_force_per_length` is the force that the
    case has to hold, but sizing the case needs a model of the stress in it, which the
    plant does not have.

    References
    ----------
    .. [1] UKAEA, PROCESS systems code, ``calculate_coil_radial_thickness`` in
       ``process/models/stellarator/coils/calculate.py``,
       https://github.com/ukaea/PROCESS.

    Examples
    --------
    >>> import bforge
    >>> float(bforge.coil_thickness(0.8, 0.06, 0.01))
    0.94
    """
    return (
        jnp.asarray(winding_pack_width, dtype=jnp.float64)
        + 2.0 * jnp.asarray(winding_pack_insulation_thickness, dtype=jnp.float64)
        + 2.0 * jnp.asarray(coil_case_thickness, dtype=jnp.float64)
    )


def required_coil_distance(
    scrape_off_thickness: ArrayLike,
    first_wall_thickness: ArrayLike,
    blanket_thickness: ArrayLike,
    shield_thickness: ArrayLike,
    vessel_thickness: ArrayLike,
    vessel_coil_gap: ArrayLike,
    coil_thickness: ArrayLike,
) -> Array:
    r"""Distance between plasma and coil centre line that the radial build takes up.

    Parameters
    ----------
    scrape_off_thickness : ArrayLike
        Distance between the last closed flux surface and the first wall, in m.
    first_wall_thickness : ArrayLike
        Thickness of the first wall, in m.
    blanket_thickness : ArrayLike
        Thickness of the breeding blanket, in m.
    shield_thickness : ArrayLike
        Thickness of the neutron shield, in m.
    vessel_thickness : ArrayLike
        Thickness of the vacuum vessel, in m.
    vessel_coil_gap : ArrayLike
        Gap between the vacuum vessel and the coil, in m.
    coil_thickness : ArrayLike
        Radial thickness of the coil, case included, in m.

    Returns
    -------
    Array
        The distance from the last closed flux surface to the centre line of the coil
        that these layers need, in m, with the broadcast shape of the arguments. The
        arguments are not checked: a negative thickness is subtracted.

    Notes
    -----
    From the plasma outwards the layers are the scrape-off layer, the first wall, the
    blanket, the shield, the vacuum vessel and a gap, and the centre line of the coil
    lies half a coil thickness further [1]_:

    .. math::

        d_\mathrm{required} = \Delta_\mathrm{SOL} + t_\mathrm{wall}
            + t_\mathrm{blanket} + t_\mathrm{shield} + t_\mathrm{vessel}
            + \Delta_\mathrm{gap} + \tfrac{1}{2}\, t_\mathrm{coil}.

    A design fits where `coil_plasma_distance` is at least this distance.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (59).

    Examples
    --------
    >>> import bforge
    >>> float(bforge.required_coil_distance(0.3, 0.05, 0.41, 0.3, 0.6, 0.25, 0.94))
    2.38
    """
    return (
        jnp.asarray(scrape_off_thickness, dtype=jnp.float64)
        + jnp.asarray(first_wall_thickness, dtype=jnp.float64)
        + jnp.asarray(blanket_thickness, dtype=jnp.float64)
        + jnp.asarray(shield_thickness, dtype=jnp.float64)
        + jnp.asarray(vessel_thickness, dtype=jnp.float64)
        + jnp.asarray(vessel_coil_gap, dtype=jnp.float64)
        + 0.5 * jnp.asarray(coil_thickness, dtype=jnp.float64)
    )
