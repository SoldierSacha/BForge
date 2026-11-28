"""Coil current, peak field, superconductor limit, stored energy and stress of a stellarator."""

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
