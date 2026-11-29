"""Coil current, peak field, superconductor limit, stored energy and stress of a stellarator."""

import math

import jax
import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge.constants import MU_0

# ITER-2008 parameterization of the critical surface of Nb3Sn, with the parameters of
# the ITER reference strand for toroidal field conductors: scaling constant in A T for
# the current of one strand, upper critical field in T, critical temperature in K, the
# two exponents of the pinning force and the three constants of the strain function.
_NB3SN_SCALING_CONSTANT = 16500.0
_NB3SN_UPPER_CRITICAL_FIELD = 32.97
_NB3SN_CRITICAL_TEMPERATURE = 16.06
_NB3SN_LOW_FIELD_EXPONENT = 0.63
_NB3SN_HIGH_FIELD_EXPONENT = 2.1
_NB3SN_STRAIN_CONSTANT_1 = 44.0
_NB3SN_STRAIN_CONSTANT_2 = 4.0
_NB3SN_RESIDUAL_STRAIN = 0.00256
_NB3SN_TEMPERATURE_EXPONENT = 1.52

# The reference strand is 0.82 mm in diameter and half of its cross-section is copper.
_NB3SN_STRAND_DIAMETER = 0.82e-3
_NB3SN_STRAND_COPPER_FRACTION = 0.5
_NB3SN_STRAND_SUPERCONDUCTOR_AREA = (
    jnp.pi * (0.5 * _NB3SN_STRAND_DIAMETER) ** 2 * (1.0 - _NB3SN_STRAND_COPPER_FRACTION)
)

# Fit of the critical surface of a tape of REBCO in a field perpendicular to it, by
# P. V. Gade (2019), Table 5.2: scaling constant in A T^(1 - beta) / m^2 of REBCO, field
# at which the fit vanishes at zero temperature in T, critical temperature in K, the two
# exponents of the pinning force, and the exponents of the temperature and of the field.
_REBCO_SCALING_CONSTANT = 1.82962e8
_REBCO_IRREVERSIBILITY_FIELD = 132.5
_REBCO_CRITICAL_TEMPERATURE = 90.0
_REBCO_LOW_FIELD_EXPONENT = 0.5875
_REBCO_HIGH_FIELD_EXPONENT = 1.7
_REBCO_TEMPERATURE_EXPONENT = 1.54121
_REBCO_FIELD_EXPONENT = 1.96679

# Newton steps that find the temperature at which a tape reaches its critical current.
# Over the range of the fit four of them bring the root to rounding, as a test checks,
# so eight leave room.
_REBCO_NEWTON_STEPS = 8


def coil_current(
    magnetic_field_strength: ArrayLike,
    major_radius: ArrayLike,
    reference_coil_current: ArrayLike,
    reference_magnetic_field_strength: ArrayLike,
    reference_major_radius: ArrayLike,
) -> Array:
    r"""Coil current of a coil set, scaled from a reference size and field strength.

    Parameters
    ----------
    magnetic_field_strength : ArrayLike
        Magnetic field strength on the magnetic axis, in T.
    major_radius : ArrayLike
        Major radius of the plasma, in m. The coils are scaled with it.
    reference_coil_current : ArrayLike
        Current in each coil, summed over its turns, that gives the reference field
        strength at the reference size, in A.
    reference_magnetic_field_strength : ArrayLike
        Field strength on the magnetic axis at the reference point, in T. Zero gives
        ``inf`` or ``nan``.
    reference_major_radius : ArrayLike
        Major radius at the reference point, in m. Zero gives ``inf`` or ``nan``.

    Returns
    -------
    Array
        The current in each coil, summed over its turns, in A, with the broadcast
        shape of the arguments.

    Notes
    -----
    By the Biot-Savart law the field of a coil set of fixed shape is proportional to
    its current and inversely proportional to its size. The current
    :math:`\hat I` that gives the field strength :math:`\hat B` at the major radius
    :math:`\hat R` is found once, from the coil shapes, and then [1]_

    .. math::

        I = \hat I\, \frac{B}{\hat B}\, \frac{R}{\hat R}.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (36).

    Examples
    --------
    Coils that need 13 MA for 5.6 T at a major radius of 22 m, built at half the size
    for 9 T:

    >>> import bforge
    >>> float(bforge.coil_current(9.0, 11.0, 13e6, 5.6, 22.0))
    1.04464e+07
    """
    field_ratio = jnp.asarray(magnetic_field_strength, dtype=jnp.float64) / jnp.asarray(
        reference_magnetic_field_strength, dtype=jnp.float64
    )
    size_ratio = jnp.asarray(major_radius, dtype=jnp.float64) / jnp.asarray(
        reference_major_radius, dtype=jnp.float64
    )
    return jnp.asarray(reference_coil_current, dtype=jnp.float64) * field_ratio * size_ratio


def peak_coil_field(
    coil_current: ArrayLike,
    coil_count: ArrayLike,
    major_radius: ArrayLike,
    winding_pack_width: ArrayLike,
    reference_major_radius: ArrayLike,
    reference_coil_major_radius: ArrayLike,
    reference_coil_minor_radius: ArrayLike,
    peak_field_offset: ArrayLike,
    peak_field_slope: ArrayLike,
) -> Array:
    r"""Largest magnetic field strength on the winding packs of a coil set.

    Parameters
    ----------
    coil_current : ArrayLike
        Current in each coil, summed over its turns, in A.
    coil_count : ArrayLike
        Number of coils, dimensionless.
    major_radius : ArrayLike
        Major radius of the plasma, in m. The coils are scaled with it.
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m. Zero gives ``inf`` or ``nan``.
    reference_major_radius : ArrayLike
        Major radius of the plasma at the reference point, in m. Zero gives ``inf`` or
        ``nan``.
    reference_coil_major_radius : ArrayLike
        Average major radius of the coils at the reference point, in m.
    reference_coil_minor_radius : ArrayLike
        Average minor radius of the coils at the reference point, in m. A value equal
        to the major radius of the coils gives ``inf`` or ``nan``.
    peak_field_offset : ArrayLike
        Fit parameter :math:`a_1` of the configuration, dimensionless.
    peak_field_slope : ArrayLike
        Fit parameter :math:`a_2` of the configuration, dimensionless.

    Returns
    -------
    Array
        The peak field strength on the conductor, in T, with the broadcast shape of
        the arguments. It has the sign of the current.

    Notes
    -----
    With the coil radii :math:`R_c` and :math:`a_c` scaled from their reference values
    by :math:`R / \hat R`, and the radial width :math:`w` of the winding pack,

    .. math::

        B_\mathrm{max} = \frac{\mu_0 N I}{2 \pi (R_c - a_c)}
                         \left( a_1 + a_2 \frac{R_c}{w} \right).

    The factor in front is the field of an ideal toroid at the inboard side of the
    coils, by Ampère's law. The two parameters are fitted, for one configuration and
    one ratio of the sides of the winding pack, to the peak field computed from the
    coil shapes for several winding pack sizes: a narrower winding pack carries the
    same current closer to its own surface [1]_.

    Eq. (39) of [1]_ prints the expression without the :math:`2 \pi` and with the
    square root of the winding pack area in place of :math:`w`. The form here is the
    one the PROCESS code evaluates [2]_, for which the parameters distributed with
    that code are fitted.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (37) to (39).
    .. [2] UKAEA, PROCESS systems code, ``bmax_from_awp`` in
       ``process/models/stellarator/coils/coils.py``, https://github.com/ukaea/PROCESS.

    Examples
    --------
    Fifty coils of 13 MA with a winding pack 0.8 m wide:

    >>> import bforge
    >>> peak_field = bforge.peak_coil_field(
    ...     13e6, 50, 22.2, 0.8, 22.2, 22.2, 4.7, 0.0254, 0.0561
    ... )
    >>> float(peak_field)
    11.7533
    """
    size_ratio = jnp.asarray(major_radius, dtype=jnp.float64) / jnp.asarray(
        reference_major_radius, dtype=jnp.float64
    )
    coil_major_radius = size_ratio * jnp.asarray(reference_coil_major_radius, dtype=jnp.float64)
    coil_minor_radius = size_ratio * jnp.asarray(reference_coil_minor_radius, dtype=jnp.float64)
    total_current = jnp.asarray(coil_count, dtype=jnp.float64) * jnp.asarray(
        coil_current, dtype=jnp.float64
    )
    ideal_toroid_field = (
        MU_0 * total_current / (2.0 * jnp.pi * (coil_major_radius - coil_minor_radius))
    )
    winding_pack_factor = jnp.asarray(peak_field_offset, dtype=jnp.float64) + jnp.asarray(
        peak_field_slope, dtype=jnp.float64
    ) * coil_major_radius / jnp.asarray(winding_pack_width, dtype=jnp.float64)
    return ideal_toroid_field * winding_pack_factor


def superconductor_current_density(
    coil_current: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    superconductor_fraction: ArrayLike,
) -> Array:
    r"""Superconductor current density of a rectangular winding pack.

    Parameters
    ----------
    coil_current : ArrayLike
        Current in the coil, summed over its turns, in A.
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m. Zero gives ``inf`` or ``nan``.
    winding_pack_ratio : ArrayLike
        Radial width of the winding pack over its toroidal width, dimensionless.
    superconductor_fraction : ArrayLike
        Fraction of the winding pack cross-section that is superconductor,
        dimensionless: what is left after the conduits, the insulation, the coolant
        and the copper. Zero gives ``inf`` or ``nan``.

    Returns
    -------
    Array
        The current density in the superconductor, in A/m^2, with the broadcast shape
        of the arguments. It has the sign of the current.

    Notes
    -----
    A winding pack of radial width :math:`w` and toroidal width :math:`w / r` has the
    area :math:`A = w^2 / r`, of which the fraction :math:`f` carries the current
    [1]_:

    .. math::

        J = \frac{I}{A\, f} = \frac{I\, r}{w^2 f}.

    The coil works only where this is below the critical current density of the
    superconductor, with a margin. The stress in the winding pack,
    `peak_winding_pack_stress`, limits the current density further, where a design
    constrains it. Protection against a quench is not computed yet and would limit it
    further still. Until it is, also constrain this quantity to at most a value known
    to be buildable.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (48) and (49).

    Examples
    --------
    A winding pack of 0.8 m by 0.5 m, a quarter of it superconductor, with 12 MA:

    >>> import bforge
    >>> float(bforge.superconductor_current_density(12e6, 0.8, 1.6, 0.25))
    1.2e+08
    """
    radial_width = jnp.asarray(winding_pack_width, dtype=jnp.float64)
    superconductor_area = (
        radial_width
        * radial_width
        / jnp.asarray(winding_pack_ratio, dtype=jnp.float64)
        * jnp.asarray(superconductor_fraction, dtype=jnp.float64)
    )
    return jnp.asarray(coil_current, dtype=jnp.float64) / superconductor_area


def coil_set_inductance(
    major_radius: ArrayLike,
    coil_minor_radius: ArrayLike,
    reference_major_radius: ArrayLike,
    reference_coil_minor_radius: ArrayLike,
    reference_coil_set_inductance: ArrayLike,
) -> Array:
    r"""Inductance of a coil set, scaled from a reference size.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the plasma, in m. Zero gives ``inf`` or ``nan``.
    coil_minor_radius : ArrayLike
        Average minor radius of the coils, in m.
    reference_major_radius : ArrayLike
        Major radius of the plasma at the reference point, in m.
    reference_coil_minor_radius : ArrayLike
        Average minor radius of the coils at the reference point, in m. Zero gives
        ``inf`` or ``nan``.
    reference_coil_set_inductance : ArrayLike
        Inductance of the coil set at the reference point, in H: the energy that the
        set stores is half of it times the square of the current of one coil, summed
        over its turns. It is the sum of all entries of the inductance matrix of the
        coils, such as `winding_pack_inductance_matrix` gives.

    Returns
    -------
    Array
        The inductance of the coil set, in H, with the broadcast shape of the
        arguments.

    Notes
    -----
    The inductance :math:`\hat L` is found once, from the coil shapes at the major
    radius :math:`\hat R` and the coil minor radius :math:`\hat a_c`, and then [1]_

    .. math::

        L = \hat L\, \frac{a_c^2}{\hat a_c^2}\, \frac{\hat R}{R}.

    This is how the inductance of an ideal toroid changes with its two radii: its
    turns hold a field that goes as :math:`1 / R` over a cross-section that goes as
    :math:`a_c^2`. Where the coils keep their shape, so that :math:`a_c` goes as
    :math:`R`, the inductance grows as the size, as that of any coil set does.

    Eq. (51) of [1]_ is this expression. The PROCESS code multiplies it by the
    square of the ratio of the number of coils to that of the reference [2]_, which
    is left out here: PROCESS sets that ratio to one.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (51).
    .. [2] UKAEA, PROCESS systems code, ``calculate_inductance`` in
       ``process/models/stellarator/coils/calculate.py``,
       https://github.com/ukaea/PROCESS.

    Examples
    --------
    A coil set of 1.66 mH at a major radius of 22.2 m, built at half the size:

    >>> import bforge
    >>> float(bforge.coil_set_inductance(11.1, 2.38, 22.2, 4.76, 1.66e-3))
    0.00083
    """
    minor_radius_ratio = jnp.asarray(coil_minor_radius, dtype=jnp.float64) / jnp.asarray(
        reference_coil_minor_radius, dtype=jnp.float64
    )
    inverse_size_ratio = jnp.asarray(reference_major_radius, dtype=jnp.float64) / jnp.asarray(
        major_radius, dtype=jnp.float64
    )
    return (
        jnp.asarray(reference_coil_set_inductance, dtype=jnp.float64)
        * minor_radius_ratio
        * minor_radius_ratio
        * inverse_size_ratio
    )


def stored_magnetic_energy(coil_current: ArrayLike, coil_set_inductance: ArrayLike) -> Array:
    r"""Magnetic energy stored in a coil set whose coils carry the same current.

    Parameters
    ----------
    coil_current : ArrayLike
        Current in each coil, summed over its turns, in A.
    coil_set_inductance : ArrayLike
        Inductance of the coil set, in H: the sum of all entries of the inductance
        matrix of the coils.

    Returns
    -------
    Array
        The energy of the magnetic field of the coil set, in J, with the broadcast
        shape of the arguments. It is the same for either direction of the current.

    Notes
    -----
    With the same current :math:`I` in every coil, the energy
    :math:`\tfrac{1}{2} \sum_i \sum_j L_{ij} I_i I_j` of a coil set with the
    inductance matrix :math:`L_{ij}` is

    .. math::

        W = \frac{1}{2} L I^2, \qquad L = \sum_i \sum_j L_{ij}.

    Eq. (50) of [1]_ has this energy divided by the number of coils, as the energy of
    one coil, and the PROCESS code evaluates the expression above [2]_. For currents
    that differ from coil to coil the energy is `coil_set_magnetic_energy`.

    The energy has to be removed from the coils when one of them quenches, which is
    what limits the current density of a large coil.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (50).
    .. [2] UKAEA, PROCESS systems code, ``calculate_stored_magnetic_energy`` in
       ``process/models/stellarator/coils/calculate.py``,
       https://github.com/ukaea/PROCESS.

    Examples
    --------
    Coils of 12.5 MA each in a set of 1.6 mH store 125 GJ:

    >>> import bforge
    >>> float(bforge.stored_magnetic_energy(12.5e6, 1.6e-3))
    1.25e+11
    """
    current = jnp.asarray(coil_current, dtype=jnp.float64)
    return 0.5 * jnp.asarray(coil_set_inductance, dtype=jnp.float64) * current * current


def peak_force_per_length(
    coil_current: ArrayLike,
    peak_coil_field: ArrayLike,
    reference_coil_current: ArrayLike,
    reference_peak_coil_field: ArrayLike,
    reference_peak_force_per_length: ArrayLike,
) -> Array:
    r"""Largest force per length on the coils of a coil set, scaled from a reference.

    Parameters
    ----------
    coil_current : ArrayLike
        Current in each coil, summed over its turns, in A.
    peak_coil_field : ArrayLike
        Largest magnetic field strength on the conductor, in T, with the sign of the
        current as `peak_coil_field` gives it.
    reference_coil_current : ArrayLike
        Current in each coil at the reference point, in A. Zero gives ``inf`` or
        ``nan``.
    reference_peak_coil_field : ArrayLike
        Largest magnetic field strength on the conductor at the reference point, in
        T. Zero gives ``inf`` or ``nan``.
    reference_peak_force_per_length : ArrayLike
        Largest force per length of coil at the reference point, in N/m: the largest
        magnitude, over all coils, of what `winding_pack_set_force_per_length` gives
        for the coil set there.

    Returns
    -------
    Array
        The largest force per length of coil, in N/m, with the broadcast shape of the
        arguments. It is the same for either direction of the current, whose sign the
        peak field has.

    Notes
    -----
    The force per length on a conductor is its current times the field across it,
    averaged over its cross-section. That average is taken to stay in the same ratio
    to the peak field on the conductor, so the force :math:`\hat{\bar f}` found once,
    from the coil shapes with the current :math:`\hat I` and the peak field
    :math:`\hat B_\mathrm{max}`, becomes [1]_

    .. math::

        \bar f = \hat{\bar f}\, \frac{I}{\hat I}\,
                 \frac{B_\mathrm{max}}{\hat B_\mathrm{max}}.

    This is exact where the coil set is resized as a whole, with its winding packs,
    and where its currents change together: every field of the set then follows the
    current over the size. It does not hold where the winding pack alone is resized.
    The peak field of a narrower winding pack is higher, about as the inverse of its
    width, while the average of the field over its cross-section changes only by a
    term in the logarithm of its size, that of the force of the coil on itself. For a
    winding pack narrower than that of the reference point the result is therefore
    too large, and for a wider one too small. `winding_pack_set_force_per_length`
    gives the force on a coil set without this assumption.

    The PROCESS code stores the force per volume of winding pack and the area of the
    winding pack at the reference point, and uses them only as their product, which
    is :math:`\hat{\bar f}` [2]_. It also divides the ratio of the currents by the
    ratio of the number of coils to that of the reference point, which it sets to
    one.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (42).
    .. [2] UKAEA, PROCESS systems code, ``calculate_max_force_density`` in
       ``process/models/stellarator/coils/forces.py``,
       https://github.com/ukaea/PROCESS.

    Examples
    --------
    Coils with at most 57.6 MN/m at 13.06 MA and 11.44 T, at 12 MA and 12.5 T:

    >>> import bforge
    >>> float(bforge.peak_force_per_length(12.0e6, 12.5, 13.06e6, 11.44, 57.6e6))
    5.78288e+07
    """
    current_ratio = jnp.asarray(coil_current, dtype=jnp.float64) / jnp.asarray(
        reference_coil_current, dtype=jnp.float64
    )
    field_ratio = jnp.asarray(peak_coil_field, dtype=jnp.float64) / jnp.asarray(
        reference_peak_coil_field, dtype=jnp.float64
    )
    return (
        jnp.asarray(reference_peak_force_per_length, dtype=jnp.float64)
        * current_ratio
        * field_ratio
    )


def peak_winding_pack_stress(
    peak_force_per_length: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
) -> Array:
    r"""Largest stress with which a winding pack of a coil set presses on its insulation.

    Parameters
    ----------
    peak_force_per_length : ArrayLike
        Largest force per length of coil, in N/m.
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m. Zero gives ``inf`` or ``nan``.
    winding_pack_ratio : ArrayLike
        Radial width of the winding pack over its toroidal width, dimensionless.

    Returns
    -------
    Array
        The largest stress on the ground insulation of the winding packs, in Pa, with
        the broadcast shape of the arguments.

    Notes
    -----
    A winding pack of radial width :math:`w` and toroidal width :math:`w / r` has the
    area :math:`A = w^2 / r`. The force per length :math:`\bar f` over that area is
    the force per volume, averaged over the cross-section. It is taken to press the
    winding pack on the insulation of its outer face, which the case holds in place,
    so that the stress there is the force per volume times the radial width [1]_:

    .. math::

        \sigma = \frac{\bar f}{A}\, w = \frac{\bar f\, r}{w},

    the force per length over the toroidal width. It is `winding_pack_set_stress` of
    a coil set at the place where the force per length is largest. The PROCESS code
    evaluates the same expression [2]_. With the force of `peak_force_per_length` it
    carries the assumption of that model, and is too large for a winding pack
    narrower than that of the reference point and too small for a wider one.

    The ground insulation withstands a stress of the order of 100 MPa [1]_. A design
    states its limit as a constraint: nothing here enforces it. The stress in the
    case of the coil and in the structure between the coils is not modelled.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (41), (44) and (45).
    .. [2] UKAEA, PROCESS systems code, ``calculate_maximum_stress`` in
       ``process/models/stellarator/coils/forces.py``,
       https://github.com/ukaea/PROCESS.

    Examples
    --------
    A winding pack of 0.6 m by 0.5 m that bears 57.8 MN/m:

    >>> import bforge
    >>> float(bforge.peak_winding_pack_stress(57.8e6, 0.6, 1.2))
    1.156e+08
    """
    return (
        jnp.asarray(peak_force_per_length, dtype=jnp.float64)
        * jnp.asarray(winding_pack_ratio, dtype=jnp.float64)
        / jnp.asarray(winding_pack_width, dtype=jnp.float64)
    )


def nb3sn_critical_current_density(
    peak_coil_field: ArrayLike, conductor_temperature: ArrayLike, conductor_strain: ArrayLike
) -> Array:
    r"""Critical current density of the Nb3Sn strand of the ITER toroidal field coils.

    Parameters
    ----------
    peak_coil_field : ArrayLike
        Magnetic field strength at the superconductor, in T. Zero gives ``inf``,
        because the fit diverges there, and a negative value gives ``nan``.
    conductor_temperature : ArrayLike
        Temperature of the superconductor, in K. Unlike a plasma temperature it is not
        given as an energy. A negative value gives ``nan``. Adding a margin to the
        operating temperature gives the critical current density with that margin.
    conductor_strain : ArrayLike
        Intrinsic longitudinal strain of the superconductor, dimensionless: the
        applied strain less the strain at which the critical current is largest.
        Negative in compression.

    Returns
    -------
    Array
        The critical current density in the superconductor itself, without the copper
        of the strand, in A/m^2, with the broadcast shape of the arguments. It is zero
        at and beyond the critical surface, where the field strength reaches the
        upper critical field or the temperature the critical temperature.

    Notes
    -----
    The ITER-2008 parameterization [1]_ gives the critical current of one strand as

    .. math::

        I_c = \frac{C}{B}\, s(\varepsilon)\, (1 - t^{1.52})\, (1 - t^2)\,
              b^p\, (1 - b)^q,

    with the reduced temperature :math:`t = T / T_c^*(0, \varepsilon)`, the reduced
    field :math:`b = B / B_{c2}^*(T, \varepsilon)`, and

    .. math::

        B_{c2}^*(T, \varepsilon) &= B_{c20\mathrm{max}}^*\, s(\varepsilon)\,
                                    (1 - t^{1.52}), \\
        T_c^*(0, \varepsilon) &= T_{c0\mathrm{max}}^*\, s(\varepsilon)^{1/3}, \\
        s(\varepsilon) &= 1 + \frac{C_{a1} \left(
            \sqrt{\varepsilon_{sh}^2 + \varepsilon_{0,a}^2}
            - \sqrt{(\varepsilon - \varepsilon_{sh})^2 + \varepsilon_{0,a}^2} \right)
            - C_{a2}\, \varepsilon}{1 - C_{a1}\, \varepsilon_{0,a}}, \\
        \varepsilon_{sh} &= \frac{C_{a2}\, \varepsilon_{0,a}}
                                 {\sqrt{C_{a1}^2 - C_{a2}^2}}.

    The parameters are those of the ITER reference strand for toroidal field
    conductors [2]_: :math:`C` = 16500 A T, :math:`B_{c20\mathrm{max}}^*` = 32.97 T,
    :math:`T_{c0\mathrm{max}}^*` = 16.06 K, :math:`p` = 0.63, :math:`q` = 2.1,
    :math:`C_{a1}` = 44, :math:`C_{a2}` = 4 and :math:`\varepsilon_{0,a}` = 0.00256.
    That strand is 0.82 mm in diameter and half copper, and the current density is
    the strand current over the other half of its cross-section.

    The fit was made to measurements between 2.35 and 16 K, 0.5 and 19 T and
    intrinsic strains of -1.5% to 0.4%, and its strain function holds down to about
    -0.8% [1]_. A strain far outside that range, for which :math:`s` is negative,
    gives ``nan``. The PROCESS code now evaluates the same expression with the
    parameters of another strand (:math:`C` = 19922 A T, :math:`C_{a1}` = 44.48,
    :math:`C_{a2}` = 0), so its values are about a fifth higher.

    References
    ----------
    .. [1] L. Bottura and B. Bordini, ":math:`J_C(B, T, \varepsilon)`
       parameterization for the ITER Nb3Sn production", IEEE Trans. Appl. Supercond.
       19, 1521 (2009), DOI 10.1109/TASC.2009.2018278, Eqs. (2) to (6).
    .. [2] M. Kovari et al., "PROCESS: a systems code for fusion power plants -
       Part 2: Engineering", Fusion Eng. Des. 104, 9 (2016),
       DOI 10.1016/j.fusengdes.2016.01.007, Eqs. (10) to (17) and Table 1.

    Examples
    --------
    At 12 T and 4.2 K with a compressive strain of 0.25%:

    >>> import bforge
    >>> float(bforge.nb3sn_critical_current_density(12.0, 4.2, -0.0025))
    7.04028e+08
    """
    field_strength = jnp.asarray(peak_coil_field, dtype=jnp.float64)
    strain_factor = _nb3sn_strain_factor(jnp.asarray(conductor_strain, dtype=jnp.float64))
    reduced_temperature = jnp.asarray(conductor_temperature, dtype=jnp.float64) / (
        _NB3SN_CRITICAL_TEMPERATURE * jnp.cbrt(strain_factor)
    )
    temperature_factor = 1.0 - reduced_temperature**_NB3SN_TEMPERATURE_EXPONENT
    upper_critical_field = _NB3SN_UPPER_CRITICAL_FIELD * strain_factor * temperature_factor

    # Beyond the critical surface the expression below has no meaning. It is evaluated
    # there with a stand-in for the critical field, so that neither the value nor its
    # derivatives are nan, and then replaced by zero.
    is_normal = (temperature_factor <= 0.0) | (field_strength >= upper_critical_field)
    finite_critical_field = jnp.where(is_normal, 2.0 * field_strength + 1.0, upper_critical_field)
    reduced_field = field_strength / finite_critical_field
    # C / B * b**p is written as B**(p - 1) / B_c2**p, which is infinite at zero field
    # as the fit is, where the product would be infinity times zero.
    strand_current = (
        _NB3SN_SCALING_CONSTANT
        * strain_factor
        * temperature_factor
        * (1.0 - reduced_temperature * reduced_temperature)
        * field_strength ** (_NB3SN_LOW_FIELD_EXPONENT - 1.0)
        / finite_critical_field**_NB3SN_LOW_FIELD_EXPONENT
        * (1.0 - reduced_field) ** _NB3SN_HIGH_FIELD_EXPONENT
    )
    return jnp.where(is_normal, 0.0, strand_current / _NB3SN_STRAND_SUPERCONDUCTOR_AREA)


def rebco_critical_current_density(
    peak_coil_field: ArrayLike, conductor_temperature: ArrayLike
) -> Array:
    r"""Critical current density of a tape of REBCO in a field perpendicular to it.

    This is a fit to a tape of 2011 or earlier. Beyond its measurements it is an
    extrapolation: they stop at 15 T at 22 and 33 K and nowhere go above 20 T, and
    the coils of the Stellaris design are at 24.9 T. The fit is unverified above
    20 T. It understates the tapes made since: see the notes.

    Parameters
    ----------
    peak_coil_field : ArrayLike
        Magnetic field strength at the superconductor, in T, taken to be perpendicular
        to the tape. Zero gives ``inf``, because the fit diverges there. A negative
        value gives ``nan`` below the critical temperature.
    conductor_temperature : ArrayLike
        Temperature of the superconductor, in K. Unlike a plasma temperature it is not
        given as an energy. A negative value continues the fit. Adding a margin to the
        operating temperature gives the critical current density with that margin.

    Returns
    -------
    Array
        The critical current density in the layer of REBCO itself, without the
        substrate, the silver and the copper of the tape, in A/m^2, with the broadcast
        shape of the arguments. It is zero at and beyond the critical surface, where
        the temperature reaches the critical temperature or the field strength the
        field at which the fit vanishes.

    Notes
    -----
    With the reduced field :math:`b = B / B_\mathrm{irr}(T)`, the fit is [1]_

    .. math::

        J_c = \frac{A}{B}\, B_\mathrm{irr}(T)^\beta\, b^p\, (1 - b)^q, \qquad
        B_\mathrm{irr}(T) = B_\mathrm{irr,0} \left( 1 - \frac{T}{T_{c0}}
                            \right)^\alpha,

    with :math:`A` = 1.82962e8 for a field in T and a current density in A/m^2,
    :math:`B_\mathrm{irr,0}` = 132.5 T, :math:`T_{c0}` = 90 K, :math:`p` = 0.5875,
    :math:`q` = 1.7, :math:`\alpha` = 1.54121 and :math:`\beta` = 1.96679. The pinning
    force :math:`J_c B` is largest at :math:`b = p / (p + q)`. The PROCESS code
    evaluates the same expression with the same constants [2]_.

    The current density is that in the layer of REBCO, which [1]_ does not say. Its
    conductor carries 50 kA at 13.27 T and 4.5 K. That is 0.70 of the critical current
    of this fit in the 1.826e-6 m^2 of REBCO of its Table 5.3, and 0.87 in the
    1.46e-6 m^2 of its Table 3.2, where [1]_ gives 0.7, from a plot and not from its
    fit. Were
    the current density that of the whole tape, whose substrate alone has some fifty
    times the area of its REBCO, the conductor would be at less than a fiftieth of
    that. In
    `superconductor_current_density` the ``superconductor_fraction`` of such a
    conductor is the fraction of the winding pack that is REBCO, which is 9e-4 in the
    coil of [1]_.

    **Range.** The fit was made to measurements of SuperPower tape, which the thesis
    [1]_ attributes to a talk of 2011 [3]_, in a field along the c axis of the REBCO,
    which is perpendicular to the tape. The measurements stop at 20 T at 4.2, 14 and
    50 K, at 15 T at 22 and 33 K, and at 14.4, 11.5 and 7.5 T at 65, 72 and 77 K
    (Fig. 5.9 of [1]_), and PROCESS takes the fit to hold from 4.2 to 72 K, up to 15 T
    below 65 K and up to 11.5 T from there on [2]_. Beyond the measurements this
    function extrapolates the fit. That is where the coils of the Stellaris design
    work, at 24.9 T [4]_. A result there is an estimate without a measurement behind
    it.

    **The critical temperature.** Table 5.2 of [1]_ prints 90 K, which is used here,
    as in PROCESS. The lines of the fit that Fig. 5.9 of [1]_ plots are not those of
    90 K. They are those of 92 K: at 77 K the plotted line runs to its last
    measurement, at 7.5 T, where this function vanishes above 6.7 T. With 90 K the
    critical current density is lower than with 92 K by 0.3% at 4.2 K and 15 T, by
    1.6% at 20 K and 15 T, by 1.9% at 20 K and 24.9 T and by 8% at 50 K and 10 T, and
    by far more near the critical surface above 65 K.

    The fit also understates the tapes made since, mostly because their layers of
    REBCO are thicker. At 19 T, tapes of 2019 to 2021 with layers of 2.5 to 3.1 µm
    carry 960 to 1220 A per cm of width at 4.2 K and 360 to 590 A per cm at 20 K
    [5]_. In those layers that is 3.2e10 to 4.9e10 A/m^2 and 1.2e10 to 2.2e10 A/m^2,
    where this fit gives 3.1e10 and 1.8e10 A/m^2.

    In a field that is not perpendicular to the tape the critical current differs, and
    is mostly higher at these temperatures [5]_. The strain of the tape does not enter:
    a design limits it, as `tape_strain` describes.

    References
    ----------
    .. [1] P. V. Gade, "Conceptual design of high temperature superconducting toroidal
       field coils for future fusion power plants", dissertation, Karlsruhe Institute
       of Technology (2019), DOI 10.5445/IR/1000098163, Eq. (5.18), Fig. 5.9 and
       Tables 3.2, 3.3, 5.2 and 5.3.
    .. [2] UKAEA, PROCESS systems code, ``jcrit_rebco`` in
       ``process/models/superconductors.py``, https://github.com/ukaea/PROCESS.
    .. [3] D. W. Hazelton, "Application of SuperPower 2G HTS wire to high field
       devices", 22nd International Conference on Magnet Technology, Marseille (2011).
    .. [4] J. Lion et al., "Stellaris: A high-field quasi-isodynamic stellarator for a
       prototypical fusion power plant", Fusion Eng. Des. 214, 114868 (2025),
       DOI 10.1016/j.fusengdes.2025.114868.
    .. [5] C. Senatore, M. Bonura and T. Bagni, "REBCO tapes for applications in
       ultra-high fields: critical current surface and scaling relations", Supercond.
       Sci. Technol. 37, 115013 (2024), DOI 10.1088/1361-6668/ad7f95, Table 1 and
       Sec. 4.1.

    Examples
    --------
    At 13.27 T and 4.5 K:

    >>> import bforge
    >>> float(bforge.rebco_critical_current_density(13.27, 4.5))
    3.9289e+10
    """
    field_strength = jnp.asarray(peak_coil_field, dtype=jnp.float64)
    temperature_factor = (
        1.0 - jnp.asarray(conductor_temperature, dtype=jnp.float64) / _REBCO_CRITICAL_TEMPERATURE
    )
    # Beyond the critical surface the expression below has no meaning. It is evaluated
    # there with stand-ins for the temperature factor and for the field at which the fit
    # vanishes, so that neither the value nor its derivatives are nan, and then replaced
    # by zero.
    is_above_critical_temperature = temperature_factor <= 0.0
    irreversibility_field = (
        _REBCO_IRREVERSIBILITY_FIELD
        * jnp.where(is_above_critical_temperature, 1.0, temperature_factor)
        ** _REBCO_TEMPERATURE_EXPONENT
    )
    is_normal = is_above_critical_temperature | (field_strength >= irreversibility_field)
    finite_field = jnp.where(is_normal, 2.0 * field_strength + 1.0, irreversibility_field)
    # A / B * b**p is written as B**(p - 1) / B_irr**p, which is infinite at zero field
    # as the fit is, where the product would be infinity times zero.
    critical_current_density = (
        _REBCO_SCALING_CONSTANT
        * field_strength ** (_REBCO_LOW_FIELD_EXPONENT - 1.0)
        * finite_field ** (_REBCO_FIELD_EXPONENT - _REBCO_LOW_FIELD_EXPONENT)
        * (1.0 - field_strength / finite_field) ** _REBCO_HIGH_FIELD_EXPONENT
    )
    return jnp.where(is_normal, 0.0, critical_current_density)


def rebco_temperature_margin(
    peak_coil_field: ArrayLike,
    conductor_temperature: ArrayLike,
    superconductor_current_density: ArrayLike,
) -> Array:
    r"""Temperature rise that brings a tape of REBCO to its critical current.

    The margin is that of the fit of `rebco_critical_current_density`, of a tape of
    2011 or earlier. Beyond the measurements of that fit it rests on an
    extrapolation: they stop at 15 T at 22 and 33 K and nowhere go above 20 T, and
    the coils of the Stellaris design are at 24.9 T. The fit is unverified above
    20 T, and so is this margin. It understates the tapes made since: see the notes.

    Parameters
    ----------
    peak_coil_field : ArrayLike
        Magnetic field strength at the superconductor, in T, taken to be perpendicular
        to the tape. Zero gives the margin to the critical temperature, 90 K. A
        negative value gives ``nan``.
    conductor_temperature : ArrayLike
        Temperature of the superconductor, in K.
    superconductor_current_density : ArrayLike
        Current density in the layer of REBCO, in A/m^2. Zero gives the margin to the
        temperature at which the fit vanishes at the field. A negative value gives
        ``nan``.

    Returns
    -------
    Array
        The current sharing temperature less the conductor temperature, in K, with the
        broadcast shape of the arguments. It is zero where the current density is the
        critical one and negative where it is above it.

    Notes
    -----
    The current sharing temperature :math:`T_{cs}` is that at which the critical
    current density has fallen to the current density :math:`J` of the tape, and above
    which the current moves into the copper [1]_:

    .. math::

        J_c(B, T_{cs}) = J, \qquad \Delta T = T_{cs} - T.

    With the fit of `rebco_critical_current_density` and the reduced field
    :math:`x = B / B_\mathrm{irr}(T_{cs})`, that equation is

    .. math::

        x^{p - \beta}\, (1 - x)^q = \frac{J\, B^{1 - \beta}}{A}, \qquad
        T_{cs} = T_{c0} \left[ 1 - \left( \frac{B}{x\, B_\mathrm{irr,0}}
                 \right)^{1 / \alpha} \right].

    It has one root for every positive :math:`J` and :math:`B`, because the fit falls
    with the temperature. The root is found by Newton's method in
    :math:`\ln(x / (1 - x))`, in which the logarithm of the left side is concave with a
    slope between :math:`-q` and :math:`-(\beta - p)`, so that the method converges
    from any start. Eight steps are taken, where four reach the root to rounding over
    the range of the fit. The derivatives of the margin are those of the root, by the
    implicit function theorem, and not those of the steps.

    Where the current density is above what the fit gives at zero temperature, the root
    is at a negative temperature: the fit is continued there, so that the margin stays
    a smooth function that a design can constrain. The estimate of [1]_, Eq. (5.12),
    takes the critical current to fall linearly with the temperature, and is not used.

    **Range.** The fit is of a tape of 2011 or earlier, and PROCESS takes it to hold
    from 4.2 to 72 K and up to 15 T [2]_. Its measurements stop at 20 T at 4.2, 14
    and 50 K, at 15 T at 22 and 33 K, and at lower fields from 65 K on. Beyond them,
    where the coils of the Stellaris design work, at 24.9 T [3]_, the margin rests on
    an extrapolation of the fit. A tape made since carries more current and has a
    larger margin: `rebco_critical_current_density` gives the numbers.

    The margin is also that of the critical temperature that [1]_ prints, 90 K. The
    fit that [1]_ plots is that of 92 K, as `rebco_critical_current_density` says,
    and with it the margin is larger: by 0.4 K in the example below, and by 0.6 K at
    24.9 T and 20 K with 1e10 A/m^2.

    References
    ----------
    .. [1] P. V. Gade, "Conceptual design of high temperature superconducting toroidal
       field coils for future fusion power plants", dissertation, Karlsruhe Institute
       of Technology (2019), DOI 10.5445/IR/1000098163, Sec. 5.3.4.1, Eqs. (5.12) and
       (5.18), Fig. 5.9 and Table 5.2.
    .. [2] UKAEA, PROCESS systems code, ``jcrit_rebco`` in
       ``process/models/superconductors.py``, https://github.com/ukaea/PROCESS.
    .. [3] J. Lion et al., "Stellaris: A high-field quasi-isodynamic stellarator for a
       prototypical fusion power plant", Fusion Eng. Des. 214, 114868 (2025),
       DOI 10.1016/j.fusengdes.2025.114868.

    Examples
    --------
    A conductor with 2.74e10 A/m^2 in its REBCO at 13.27 T and 4.5 K:

    >>> import bforge
    >>> float(bforge.rebco_temperature_margin(13.27, 4.5, 2.74e10))
    11.529
    """
    field_strength = jnp.asarray(peak_coil_field, dtype=jnp.float64)
    current_density = jnp.asarray(superconductor_current_density, dtype=jnp.float64)
    # At zero field and at zero current density the root is at an end of its interval.
    # The equation is solved there with stand-ins, and the result replaced by its limit.
    has_no_field = field_strength == 0.0
    has_no_current = current_density == 0.0
    log_field = jnp.log(jnp.where(has_no_field, 1.0, field_strength))
    log_ratio = (
        jnp.log(jnp.where(has_no_current, 1.0, current_density))
        + (1.0 - _REBCO_FIELD_EXPONENT) * log_field
        - math.log(_REBCO_SCALING_CONSTANT)
    )
    # ln(x) = -softplus(-y) for x = 1 / (1 + exp(-y)), and x = 1 without a current.
    log_reduced_field = jnp.where(
        has_no_current, 0.0, -jax.nn.softplus(-_rebco_reduced_field_logit(log_ratio))
    )
    field_ratio = jnp.exp(
        (log_field - log_reduced_field - math.log(_REBCO_IRREVERSIBILITY_FIELD))
        / _REBCO_TEMPERATURE_EXPONENT
    )
    current_sharing_temperature = _REBCO_CRITICAL_TEMPERATURE * (
        1.0 - jnp.where(has_no_field, 0.0, field_ratio)
    )
    return current_sharing_temperature - jnp.asarray(conductor_temperature, dtype=jnp.float64)


def _nb3sn_strain_factor(strain: Array) -> Array:
    """Compute the strain function of the ITER-2008 parameterization of Nb3Sn.

    Parameters
    ----------
    strain : Array
        Intrinsic longitudinal strain of the superconductor, dimensionless.

    Returns
    -------
    Array
        The factor by which strain lowers the upper critical field, dimensionless. It
        is 1 at zero strain and smaller elsewhere.
    """
    shear_strain = (
        _NB3SN_STRAIN_CONSTANT_2
        * _NB3SN_RESIDUAL_STRAIN
        / jnp.sqrt(_NB3SN_STRAIN_CONSTANT_1**2 - _NB3SN_STRAIN_CONSTANT_2**2)
    )
    unstrained_term = jnp.sqrt(shear_strain**2 + _NB3SN_RESIDUAL_STRAIN**2)
    strained_term = jnp.sqrt((strain - shear_strain) ** 2 + _NB3SN_RESIDUAL_STRAIN**2)
    return 1.0 + (
        _NB3SN_STRAIN_CONSTANT_1 * (unstrained_term - strained_term)
        - _NB3SN_STRAIN_CONSTANT_2 * strain
    ) / (1.0 - _NB3SN_STRAIN_CONSTANT_1 * _NB3SN_RESIDUAL_STRAIN)


def _rebco_residual_slope(logit: Array) -> Array:
    """Slope of the equation for the reduced field of REBCO at its current sharing point.

    Parameters
    ----------
    logit : Array
        The logarithm ``y = ln(x / (1 - x))`` of the reduced field ``x`` over its
        complement, dimensionless.

    Returns
    -------
    Array
        The derivative with respect to ``y`` of ``(p - beta) ln(x) + q ln(1 - x)``,
        dimensionless. It lies between ``-q`` and ``-(beta - p)``.
    """
    reduced_field = jax.nn.sigmoid(logit)
    return (
        -(_REBCO_FIELD_EXPONENT - _REBCO_LOW_FIELD_EXPONENT) * (1.0 - reduced_field)
        - _REBCO_HIGH_FIELD_EXPONENT * reduced_field
    )


def _rebco_newton_logit(log_ratio: Array, step_count: int) -> Array:
    """Solve for the reduced field of REBCO at its current sharing point by Newton's method.

    Parameters
    ----------
    log_ratio : Array
        The logarithm of ``J B**(1 - beta) / A``, with ``J`` the current density in
        A/m^2, ``B`` the field strength in T and ``A`` and ``beta`` the constants of
        the fit, dimensionless.
    step_count : int
        Number of Newton steps.

    Returns
    -------
    Array
        The value of ``y = ln(x / (1 - x))`` at which
        ``(p - beta) ln(x) + q ln(1 - x)`` equals ``log_ratio``, dimensionless, with
        the shape of ``log_ratio``.
    """
    # The start is the root where the reduced field is close to 1.
    logit = -log_ratio / _REBCO_HIGH_FIELD_EXPONENT
    for _ in range(step_count):
        residual = (
            (_REBCO_FIELD_EXPONENT - _REBCO_LOW_FIELD_EXPONENT) * jax.nn.softplus(-logit)
            - _REBCO_HIGH_FIELD_EXPONENT * jax.nn.softplus(logit)
            - log_ratio
        )
        logit = logit - residual / _rebco_residual_slope(logit)
    return logit


@jax.custom_jvp
def _rebco_reduced_field_logit(log_ratio: Array) -> Array:
    """Reduced field of REBCO at its current sharing point, as a logarithm.

    The derivative of this function is that of the root of its equation, by the
    implicit function theorem, and not that of the Newton steps that find it.

    Parameters
    ----------
    log_ratio : Array
        The logarithm of ``J B**(1 - beta) / A``, as for `_rebco_newton_logit`,
        dimensionless.

    Returns
    -------
    Array
        The root ``y = ln(x / (1 - x))``, dimensionless, with the shape of
        ``log_ratio``.
    """
    return _rebco_newton_logit(log_ratio, _REBCO_NEWTON_STEPS)


@_rebco_reduced_field_logit.defjvp
def _rebco_reduced_field_logit_jvp(
    primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    """Differentiate the root of the equation for the reduced field of REBCO.

    Parameters
    ----------
    primals : tuple[Array]
        The argument ``log_ratio`` of `_rebco_reduced_field_logit`.
    tangents : tuple[Array]
        The rate at which ``log_ratio`` changes.

    Returns
    -------
    tuple[Array, Array]
        The root and the rate at which it changes. The equation is
        ``g(y) = log_ratio``, so the rate is that of ``log_ratio`` over the slope of
        ``g`` at the root.
    """
    (log_ratio,) = primals
    (log_ratio_rate,) = tangents
    logit = _rebco_reduced_field_logit(log_ratio)
    return logit, log_ratio_rate / _rebco_residual_slope(logit)
