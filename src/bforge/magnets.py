"""Coil current, peak field, superconductor limit, stored energy and stress of a stellarator."""

import math

import jax
import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._guard import guarded, guarded_formula
from bforge.constants import MU_0
from bforge.winding_pack import _regularization_length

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

    [1]_ states no range for the scaling.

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
    return guarded_formula(
        lambda current, field, field_reference, major, major_reference: (
            current * (field / field_reference) * (major / major_reference)
        ),
        reference_coil_current,
        magnetic_field_strength,
        reference_magnetic_field_strength,
        major_radius,
        reference_major_radius,
    )


def peak_coil_field(
    coil_current: ArrayLike,
    coil_count: ArrayLike,
    major_radius: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    reference_major_radius: ArrayLike,
    reference_coil_major_radius: ArrayLike,
    reference_coil_minor_radius: ArrayLike,
    reference_winding_pack_ratio: ArrayLike,
    peak_field_offset: ArrayLike,
    peak_field_slope: ArrayLike,
    peak_field_ratio_exponent: ArrayLike,
) -> Array:
    r"""Largest magnetic field strength on the winding packs of a coil set.

    Parameters
    ----------
    coil_current : ArrayLike
        Current in each coil, summed over its turns, in A.
    coil_count : ArrayLike
        Number of coils, dimensionless.
    major_radius : ArrayLike
        Major radius of the plasma, in m. The coils are scaled with it. Zero gives
        ``inf`` or ``nan``.
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m. Zero gives ``inf`` or ``nan``.
    winding_pack_ratio : ArrayLike
        Radial width of the winding pack over its toroidal width, dimensionless. A
        negative value has no meaning. At zero and with a positive exponent, only the
        part of the field that does not follow the winding pack is left. The derivative
        with respect to the ratio is then the slope from the positive side where the
        exponent is at least 1. Where it is below 1 the slope is infinite, and the
        derivative is returned as zero.
    reference_major_radius : ArrayLike
        Major radius of the plasma at the reference point, in m. Zero gives ``inf`` or
        ``nan``.
    reference_coil_major_radius : ArrayLike
        Average major radius of the coils at the reference point, in m.
    reference_coil_minor_radius : ArrayLike
        Average minor radius of the coils at the reference point, in m. A value equal
        to the major radius of the coils gives ``inf`` or ``nan``, or an immense field of
        either sign where the function is compiled and rounding keeps the two scaled radii
        apart.
    reference_winding_pack_ratio : ArrayLike
        Ratio of the sides of the winding pack for which the three parameters below
        hold, dimensionless. Zero gives ``inf`` or ``nan``.
    peak_field_offset : ArrayLike
        Parameter :math:`a_1` of the configuration, dimensionless.
    peak_field_slope : ArrayLike
        Parameter :math:`a_2` of the configuration, dimensionless.
    peak_field_ratio_exponent : ArrayLike
        Exponent :math:`q` with which the part of the field that follows the winding
        pack goes with the field of a straight bar of its ratio, dimensionless. It is 1
        for a bar alone.

    Returns
    -------
    Array
        The peak field strength on the conductor, in T, with the broadcast shape of
        the arguments. It has the sign of the current where the minor radius of the
        coils is below their major radius.

    Notes
    -----
    With the coil radii :math:`R_c` and :math:`a_c` scaled from their reference values
    by :math:`R / \hat R`, the radial width :math:`w` of the winding pack and its ratio
    :math:`r`, the peak field is

    .. math::

        B_\mathrm{max} = \frac{\mu_0 N I}{2 \pi (R_c - a_c)}
                         \left[ a_1 + a_2 \frac{R_c}{w}
                         \left( \frac{h(r)}{h(\hat r)} \right)^q \right], \qquad
        h(r) = \frac{1}{\pi} \left[ r \tan^{-1} \frac{1}{2 r}
               + \frac{1}{4} \ln(1 + 4 r^2) \right].

    At the ratio :math:`\hat r` this is the expression of the PROCESS code [2]_, after
    Eq. (39) of [1]_. The factor in front is the field of an ideal toroid at the inboard
    side of the coils, by Ampère's law. A narrower winding pack carries the same current
    closer to its own surface: :math:`\mu_0 I h(r) / w` is the field of a straight bar
    with the current :math:`I` at the middle of a side that its width ends on, by Eqs.
    (17) and (18) of [3]_.

    `coil_set_reference` gives the three parameters of a coil set, with which the
    result has the value and the derivatives of the peak field of those coils at one
    winding pack. It then holds near the width and the ratio of that winding pack, and can
    be too low where the largest field moves to another place of the coils. Section 20.4 of
    ``docs/validation.md`` gives how far it is off at other winding packs on the coils of
    Wendelstein 7-X. Section 9.4 compares the form with Eq. (39) of [1]_.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (37) to (39).
    .. [2] UKAEA, PROCESS systems code, ``bmax_from_awp`` in
       ``process/models/stellarator/coils/coils.py``,
       https://github.com/ukaea/PROCESS at commit ``ab6f6ab7``.
    .. [3] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (17) and
       (18).

    Examples
    --------
    Fifty coils of 13 MA with a winding pack 0.8 m wide, of the ratio of the fit:

    >>> import bforge
    >>> peak_field = bforge.peak_coil_field(
    ...     13e6, 50, 22.2, 0.8, 1.2, 22.2, 22.2, 4.7, 1.2, 0.0254, 0.0561, 1.0
    ... )
    >>> float(peak_field)
    11.7533
    """

    def _field(
        current: Array,
        count: Array,
        major: Array,
        width: Array,
        ratio: Array,
        major_reference: Array,
        coil_major_reference: Array,
        coil_minor_reference: Array,
        ratio_reference: Array,
        offset: Array,
        slope: Array,
        exponent: Array,
    ) -> Array:
        """Peak field of a coil set scaled from its reference, in T."""
        size_ratio = major / major_reference
        coil_major_radius = size_ratio * coil_major_reference
        coil_minor_radius = size_ratio * coil_minor_reference
        ideal_toroid_field = (
            MU_0 * (count * current) / (2.0 * jnp.pi * (coil_major_radius - coil_minor_radius))
        )
        bar_field = _bar_field_factor(ratio)
        reference_bar_field = _bar_field_factor(ratio_reference)
        # The power can be finite where a derivative of it is not: at a base of zero
        # with an exponent below 1, where its slope is infinite, and at a negative
        # base. It passes no derivative on there, and the rest of the field keeps its
        # own.
        ratio_factor = guarded(
            lambda bar, bar_reference, power: (bar / bar_reference) ** power,
            (bar_field * reference_bar_field > 0.0) | ((bar_field == 0.0) & (exponent >= 1.0)),
            bar_field,
            reference_bar_field,
            exponent,
            hold=True,
        )
        return ideal_toroid_field * (offset + slope * coil_major_radius / width * ratio_factor)

    return guarded_formula(
        _field,
        coil_current,
        coil_count,
        major_radius,
        winding_pack_width,
        winding_pack_ratio,
        reference_major_radius,
        reference_coil_major_radius,
        reference_coil_minor_radius,
        reference_winding_pack_ratio,
        peak_field_offset,
        peak_field_slope,
        peak_field_ratio_exponent,
    )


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
    constrains it. So does the protection against a quench: a design constrains this
    quantity to at most `quench_current_density_limit`.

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
    # The current times the ratio over w^2 f, and not the current over the area
    # w^2 f / r: a ratio of zero then divides nothing.
    return guarded_formula(
        lambda current, width, ratio, fraction: current * ratio / (width * width * fraction),
        coil_current,
        winding_pack_width,
        winding_pack_ratio,
        superconductor_fraction,
    )


def coil_set_inductance(
    major_radius: ArrayLike,
    coil_minor_radius: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    reference_major_radius: ArrayLike,
    reference_coil_minor_radius: ArrayLike,
    reference_winding_pack_width: ArrayLike,
    reference_winding_pack_ratio: ArrayLike,
    reference_coil_set_inductance: ArrayLike,
    inductance_slope: ArrayLike,
) -> Array:
    r"""Inductance of a coil set, scaled from a reference size and winding pack.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the plasma, in m. Zero gives ``inf`` or ``nan``.
    coil_minor_radius : ArrayLike
        Average minor radius of the coils, in m.
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m. Zero or a negative value gives ``inf``
        or ``nan``.
    winding_pack_ratio : ArrayLike
        Radial width of the winding pack over its toroidal width, dimensionless. Zero
        or a negative value gives ``nan``.
    reference_major_radius : ArrayLike
        Major radius of the plasma at the reference point, in m.
    reference_coil_minor_radius : ArrayLike
        Average minor radius of the coils at the reference point, in m. Zero gives
        ``inf`` or ``nan``.
    reference_winding_pack_width : ArrayLike
        Radial width of the winding pack at the reference point, in m. Zero or a
        negative value gives ``inf`` or ``nan``.
    reference_winding_pack_ratio : ArrayLike
        Ratio of the sides of the winding pack at the reference point, dimensionless.
        Zero or a negative value gives ``nan``.
    reference_coil_set_inductance : ArrayLike
        Inductance of the coil set at the reference point, in H: the energy that the
        set stores is half of it times the square of the current of one coil, summed
        over its turns. Where the currents of all the coils have the same magnitude, it is
        the sum of the inductance matrix, such as `winding_pack_inductance_matrix` gives,
        with the signs of both currents on each entry.
    inductance_slope : ArrayLike
        Derivative of the inductance with respect to the logarithm of the geometric mean
        distance of the winding pack, over the inductance, at the reference point,
        dimensionless. It is negative: :math:`-\mu_0 \ell / (2 \pi \hat L)` for coils of
        the total length :math:`\ell`. Zero leaves the winding pack out.

    Returns
    -------
    Array
        The inductance of the coil set, in H, with the broadcast shape of the
        arguments.

    Notes
    -----
    The inductance :math:`\hat L` is found once, from the coil shapes at the major
    radius :math:`\hat R` and the coil minor radius :math:`\hat a_c` with one winding
    pack, and then

    .. math::

        L = \hat L\, \frac{a_c^2}{\hat a_c^2}\, \frac{\hat R}{R}
            \left( 1 + \sigma_L \ln \frac{\lambda / R}{\hat\lambda / \hat R} \right).

    The first two factors are Eq. (51) of [1]_, which states no range for them. They are
    how the inductance of an ideal toroid changes with its two radii: its turns hold a
    field that goes as :math:`1 / R` over a cross-section that goes as :math:`a_c^2`.
    Where the coils keep their shape, so that :math:`a_c` goes as :math:`R`, the
    inductance grows as the size, as that of any coil set does.

    The last factor is for the winding pack, whose geometric mean distance from itself
    is :math:`\lambda = \sqrt{\delta a b}` for the sides :math:`a` and :math:`b`, with
    :math:`\delta` of Eqs. (12) and (13) of [2]_. The self-inductance of a coil of the
    length :math:`\ell` holds :math:`-\mu_0 \ell \ln(\lambda) / (2 \pi)`, the first term
    of Eq. (22) of [2]_, and no mutual inductance follows the winding pack. This holds
    where :math:`\lambda` is small compared with the radius of curvature of the coils.

    `coil_set_reference` gives the inductance and the slope of a coil set. Section 1 of
    ``docs/validation.md`` compares the expression with the one the PROCESS code
    evaluates, which has no slope. With the two numbers taken at one winding pack it holds
    near the width and the ratio of that winding pack. Section 20.4 gives how far it is off
    at other winding packs on the coils of Wendelstein 7-X.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (51).
    .. [2] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (12), (13)
       and (22).

    Examples
    --------
    A coil set of 1.66 mH at a major radius of 22.2 m, built at half the size with a
    winding pack half as wide:

    >>> import bforge
    >>> inductance = bforge.coil_set_inductance(
    ...     11.1, 2.38, 0.4, 1.2, 22.2, 4.76, 0.8, 1.2, 1.66e-3, -0.2
    ... )
    >>> float(inductance)
    0.00083
    """
    return _scaled_with_winding_pack(
        (reference_coil_set_inductance, inductance_slope),
        (coil_minor_radius, reference_coil_minor_radius),
        (major_radius, reference_major_radius),
        (winding_pack_width, winding_pack_ratio),
        (reference_winding_pack_width, reference_winding_pack_ratio),
    )


def stored_magnetic_energy(coil_current: ArrayLike, coil_set_inductance: ArrayLike) -> Array:
    r"""Magnetic energy stored in a coil set whose currents have the same magnitude.

    Parameters
    ----------
    coil_current : ArrayLike
        Current in each coil, summed over its turns, in A.
    coil_set_inductance : ArrayLike
        Inductance of the coil set, in H: the sum of all entries of the inductance
        matrix of the coils, with the signs of both currents on each entry.

    Returns
    -------
    Array
        The energy of the magnetic field of the coil set, in J, with the broadcast
        shape of the arguments. It is the same for either direction of the current.

    Notes
    -----
    With the currents :math:`I_i = s_i I`, of the same magnitude and of the signs
    :math:`s_i = \pm 1`, the energy :math:`\tfrac{1}{2} \sum_i \sum_j L_{ij} I_i I_j`
    of a coil set with the inductance matrix :math:`L_{ij}` is [1]_

    .. math::

        W = \frac{1}{2} L I^2, \qquad L = \sum_i \sum_j s_i s_j L_{ij}.

    In a set of `symmetric_coil_set` half of the coils carry a current of the opposite
    sign, so the plain sum of the matrix is not the inductance of the set. For currents
    whose magnitudes differ from coil to coil the energy is `coil_set_magnetic_energy`.
    Section 1 of ``docs/validation.md`` compares the expression with Eq. (50) of [2]_.

    The energy has to be removed from the coils when one of them quenches, which is
    what limits the current density of a large coil: `dump_time` is the time that
    takes, and `quench_current_density_limit` the current density that it allows.

    References
    ----------
    .. [1] UKAEA, PROCESS systems code, ``calculate_stored_magnetic_energy`` in
       ``process/models/stellarator/coils/calculate.py``,
       https://github.com/ukaea/PROCESS at commit ``ab6f6ab7``.
    .. [2] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (50).

    Examples
    --------
    Coils of 12.5 MA each in a set of 1.6 mH store 125 GJ:

    >>> import bforge
    >>> float(bforge.stored_magnetic_energy(12.5e6, 1.6e-3))
    1.25e+11
    """
    return guarded_formula(
        lambda current, inductance: 0.5 * inductance * current * current,
        coil_current,
        coil_set_inductance,
    )


def peak_force_per_length(
    coil_current: ArrayLike,
    major_radius: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    reference_coil_current: ArrayLike,
    reference_major_radius: ArrayLike,
    reference_winding_pack_width: ArrayLike,
    reference_winding_pack_ratio: ArrayLike,
    reference_peak_force_per_length: ArrayLike,
    peak_force_slope: ArrayLike,
) -> Array:
    r"""Largest force per length on the coils of a coil set, scaled from a reference.

    Parameters
    ----------
    coil_current : ArrayLike
        Current in each coil, summed over its turns, in A.
    major_radius : ArrayLike
        Major radius of the plasma, in m. The coils are scaled with it. Zero gives
        ``inf`` or ``nan``.
    winding_pack_width : ArrayLike
        Radial width of the winding pack, in m. Zero or a negative value gives ``inf``
        or ``nan``.
    winding_pack_ratio : ArrayLike
        Radial width of the winding pack over its toroidal width, dimensionless. Zero
        or a negative value gives ``nan``.
    reference_coil_current : ArrayLike
        Current in each coil at the reference point, in A. Zero gives ``inf`` or
        ``nan``.
    reference_major_radius : ArrayLike
        Major radius of the plasma at the reference point, in m.
    reference_winding_pack_width : ArrayLike
        Radial width of the winding pack at the reference point, in m. Zero or a
        negative value gives ``inf`` or ``nan``.
    reference_winding_pack_ratio : ArrayLike
        Ratio of the sides of the winding pack at the reference point, dimensionless.
        Zero or a negative value gives ``nan``.
    reference_peak_force_per_length : ArrayLike
        Largest force per length of coil at the reference point, in N/m: the largest
        magnitude, over all coils, of what `winding_pack_set_force_per_length` gives
        for the coil set there.
    peak_force_slope : ArrayLike
        Derivative of the largest force per length with respect to the logarithm of the
        geometric mean distance of the winding pack, over that force, at the reference
        point, dimensionless. It is negative where the force points away from the
        centre of curvature of the coil: :math:`-\mu_0 \hat I^2 / (4 \pi \rho \hat{\bar
        f})` where the radius of curvature is :math:`\rho` and the whole force points
        so. Zero leaves the winding pack out.

    Returns
    -------
    Array
        The largest force per length of coil, in N/m, with the broadcast shape of the
        arguments. It is the same for either direction of the current.

    Notes
    -----
    The force per length on a conductor is its current times the field across it,
    averaged over its cross-section. The field of a coil set of fixed shape is the
    current over the size, Eq. (36) of [1]_, so the force :math:`\hat{\bar f}` found
    once, from the coil shapes with the current :math:`\hat I` at the major radius
    :math:`\hat R` and one winding pack, becomes

    .. math::

        \bar f = \hat{\bar f}\, \frac{I^2}{\hat I^2}\, \frac{\hat R}{R}
                 \left( 1 + \sigma_f \ln \frac{\lambda / R}{\hat\lambda / \hat R}
                 \right).

    The last factor is for the winding pack, whose geometric mean distance from itself
    is :math:`\lambda = \sqrt{\delta a b}` for the sides :math:`a` and :math:`b`, with
    :math:`\delta` of Eqs. (12) and (13) of [2]_. The force of a coil on itself holds
    :math:`-\mu_0 I^2 \ln(\lambda) / (4 \pi \rho)` away from the centre of its curvature,
    by Eq. (14) and the first term of Eq. (23) of [2]_, and the force of the other coils
    does not follow the winding pack. This holds where :math:`\lambda` is small compared
    with the radius of curvature :math:`\rho`.

    `coil_set_reference` gives the force and the slope of a coil set. The force does not
    follow the peak field, as Eq. (42) of [1]_ and the PROCESS code have it: sections 7.3
    and 7.4 of ``docs/validation.md`` compare the two. With the two numbers taken at one
    winding pack the expression holds near the width and the ratio of that winding pack,
    and can be too low where the largest force moves to another place of the coils. Section
    20.4 gives how far it is off at other winding packs on the coils of Wendelstein 7-X.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (36) and (42).
    .. [2] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (12) to
       (14) and (23).

    Examples
    --------
    Coils with at most 57.6 MN/m at 13.06 MA, at 12 MA with a winding pack two thirds as
    wide:

    >>> import bforge
    >>> force = bforge.peak_force_per_length(
    ...     12.0e6, 22.2, 0.5, 1.2, 13.06e6, 22.2, 0.75, 1.2, 57.6e6, -0.062
    ... )
    >>> float(force)
    4.98519e+07
    """
    return _scaled_with_winding_pack(
        (reference_peak_force_per_length, peak_force_slope),
        (coil_current, reference_coil_current),
        (major_radius, reference_major_radius),
        (winding_pack_width, winding_pack_ratio),
        (reference_winding_pack_width, reference_winding_pack_ratio),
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
    a coil set at the place where the force per length is largest. Section 7.3 of
    ``docs/validation.md`` compares it with the PROCESS code.

    The ground insulation withstands a stress of the order of 100 MPa [1]_. A design
    states its limit as a constraint: nothing here enforces it. The stress in the
    case of the coil and in the structure between the coils is not modelled.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (41), (44) and (45).

    Examples
    --------
    A winding pack of 0.6 m by 0.5 m that bears 57.8 MN/m:

    >>> import bforge
    >>> float(bforge.peak_winding_pack_stress(57.8e6, 0.6, 1.2))
    1.156e+08
    """
    return guarded_formula(
        lambda force, width, ratio: force * ratio / width,
        peak_force_per_length,
        winding_pack_width,
        winding_pack_ratio,
    )


def nb3sn_critical_current_density(
    peak_coil_field: ArrayLike, conductor_temperature: ArrayLike, conductor_strain: ArrayLike
) -> Array:
    r"""Critical current density of the Nb3Sn strand of the ITER toroidal field coils.

    Parameters
    ----------
    peak_coil_field : ArrayLike
        Magnetic field strength at the superconductor, in T. Below the critical
        temperature zero gives ``inf``, because the fit diverges there, and a negative
        value gives ``nan``.
    conductor_temperature : ArrayLike
        Temperature of the superconductor, in K. Unlike a plasma temperature it is not
        given as an energy. A negative value gives ``nan``, or zero with a strain for
        which :math:`s` of the notes is negative. The derivative at zero is the slope
        from the positive side. Adding a margin to the operating temperature gives the
        critical current density with that margin.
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
        upper critical field or the temperature the critical temperature. Its
        derivatives are zero there: at a field above zero that is the slope from inside
        the surface, and at zero field there is no finite one.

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

    The form was tested on measurements of several strands that together span 2.35
    to 16 K, 0.5 to 19 T and intrinsic strains of -1.5% to 0.4%, and its strain
    function holds down to about -0.8% [1]_. A strain far outside that range, for
    which :math:`s` is negative, gives ``nan`` at a positive temperature and zero at any
    other. Sections 9.5 and 10 of ``docs/validation.md`` compare the parameters with
    those the PROCESS code evaluates.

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
    temperature = jnp.asarray(conductor_temperature, dtype=jnp.float64)
    strain = jnp.asarray(conductor_strain, dtype=jnp.float64)
    _, _, temperature_factor, upper_critical_field = _nb3sn_critical_surface(temperature, strain)
    # Beyond the critical surface the fit has no meaning, and zero takes its place.
    is_normal = (temperature_factor <= 0.0) | (field_strength >= upper_critical_field)
    return jnp.where(
        is_normal, 0.0, guarded_formula(_nb3sn_fit, field_strength, temperature, strain)
    )


def rebco_critical_current_density(
    peak_coil_field: ArrayLike, conductor_temperature: ArrayLike
) -> Array:
    r"""Critical current density of a tape of REBCO in a field perpendicular to it.

    The fit was made to measurements that stop at 20 T at 4.2, 14 and 50 K, at 15 T at
    22 and 33 K and at 14.4, 11.5 and 7.5 T at 65, 72 and 77 K (Fig. 5.9 of [1]_), and
    beyond them it is an extrapolation. A slide of the maker of the tape carries two
    series above 20 T [3]_. At 50 K the fit is too high, by 17% at 22 T and by 45% at
    33 T. At 4.2 K, up to 31 T, it is within 4% of the series scaled to those
    measurements, and from 15% below it to 12% above it by the other scales that the
    slide allows. It is from 4% below to 22% above the critical currents of a second
    slide [4]_ with a layer of 1.0 to 1.1 um, whose thickness the slide does not state
    for the tape that was measured. At other temperatures it is unverified above 20 T.

    Parameters
    ----------
    peak_coil_field : ArrayLike
        Magnetic field strength at the superconductor, in T, taken to be perpendicular
        to the tape. Below the critical temperature zero gives ``inf``, because the fit
        diverges there, and a negative value gives ``nan``.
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
        field at which the fit vanishes. Its derivatives are zero there: at a field
        above zero that is the slope from inside the surface, and at zero field there is
        no finite one.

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
    force :math:`J_c B` is largest at :math:`b = p / (p + q)`.

    In `superconductor_current_density` the ``superconductor_fraction`` of a conductor
    of these tapes is the fraction of the winding pack that is REBCO, which is 9e-4 in
    the coil of [1]_.

    In a field that is not perpendicular to the tape the critical current differs, and
    is mostly higher at these temperatures [2]_. The strain of the tape does not enter:
    a design limits it, as `tape_strain` describes.

    Sections 8.2 to 8.5 of ``docs/validation.md`` say where the fit comes from, which
    area its current density is over, how it compares with the PROCESS code, with the
    conductor of [1]_, with tapes made since and with [3]_ and [4]_, and what the
    critical temperature of the lines that [1]_ plots is.

    References
    ----------
    .. [1] P. V. Gade, "Conceptual design of high temperature superconducting toroidal
       field coils for future fusion power plants", dissertation, Karlsruhe Institute
       of Technology (2019), DOI 10.5445/IR/1000098163, Eq. (5.18), Fig. 5.9 and
       Tables 3.3, 5.2 and 5.3.
    .. [2] C. Senatore, M. Bonura and T. Bagni, "REBCO tapes for applications in
       ultra-high fields: critical current surface and scaling relations", Supercond.
       Sci. Technol. 37, 115013 (2024), DOI 10.1088/1361-6668/ad7f95, Table 1 and
       Sec. 4.1.
    .. [3] Y. Y. Xie et al., "Second-generation HTS wire for magnet applications",
       MT-21, Hefei (October 2009), slide 5.
    .. [4] D. W. Hazelton, "Application of SuperPower 2G HTS wire to high field
       devices", MT-22, Marseille (September 2011), page 7, numbered 6.

    Examples
    --------
    At 13.27 T and 4.5 K:

    >>> import bforge
    >>> float(bforge.rebco_critical_current_density(13.27, 4.5))
    3.9289e+10
    """
    field_strength = jnp.asarray(peak_coil_field, dtype=jnp.float64)
    temperature = jnp.asarray(conductor_temperature, dtype=jnp.float64)
    temperature_factor, irreversibility_field = _rebco_critical_surface(temperature)
    # Beyond the critical surface the fit has no meaning, and zero takes its place.
    is_normal = (temperature_factor <= 0.0) | (field_strength >= irreversibility_field)
    return jnp.where(is_normal, 0.0, guarded_formula(_rebco_fit, field_strength, temperature))


def rebco_temperature_margin(
    peak_coil_field: ArrayLike,
    conductor_temperature: ArrayLike,
    superconductor_current_density: ArrayLike,
) -> Array:
    r"""Temperature rise that brings a tape of REBCO to its critical current.

    The margin is that of the fit of `rebco_critical_current_density`: beyond the
    measurements of that fit, which stop at 15 T at 22 and 33 K and nowhere go above
    20 T, it rests on an extrapolation. Above 20 T the fit is too high at 50 K, and the
    margin there too large by 0.7 K to 1.4 K at the critical current. At 4.2 K, up to
    31 T, the error of the margin is between -1.0 K and 0.8 K by one scale of a measured
    series, between -4.8 K and 3.5 K by the three scales that the slide with that series
    allows, and between -1.1 K and 6.0 K against a second slide. At other temperatures
    the margin is unverified above 20 T (section 8.5 of ``docs/validation.md``).

    Parameters
    ----------
    peak_coil_field : ArrayLike
        Magnetic field strength at the superconductor, in T, taken to be perpendicular
        to the tape. Zero gives the margin to the critical temperature, 90 K. The
        slope with respect to the field is infinite there, and the derivative is
        returned as zero. A negative value gives ``nan``.
    conductor_temperature : ArrayLike
        Temperature of the superconductor, in K.
    superconductor_current_density : ArrayLike
        Current density in the layer of REBCO, in A/m^2. Zero gives the margin to the
        temperature at which the fit vanishes at the field. The slope with respect to
        the current density is infinite there, and the derivative is returned as zero.
        A negative value gives ``nan`` at a field above zero, and the margin to the
        critical temperature at a field of zero.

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
    the range of the fit. At a field and a current density above zero the derivatives
    of the margin are those of the root, by the implicit function theorem, and not
    those of the steps.

    Where the current density is above what the fit gives at zero temperature, the root
    is at a negative temperature: the fit is continued there, so that the margin stays
    a smooth function that a design can constrain.

    Sections 8.3 and 8.4 of ``docs/validation.md`` compare the margin with the
    estimates of [1]_ and with tapes made since, and say what the critical
    temperature of the lines that [1]_ plots does to it.

    References
    ----------
    .. [1] P. V. Gade, "Conceptual design of high temperature superconducting toroidal
       field coils for future fusion power plants", dissertation, Karlsruhe Institute
       of Technology (2019), DOI 10.5445/IR/1000098163, Sec. 5.3.4.1, Eq. (5.18) and
       Table 5.2.

    Examples
    --------
    A conductor with 2.74e10 A/m^2 in its REBCO at 13.27 T and 4.5 K:

    >>> import bforge
    >>> float(bforge.rebco_temperature_margin(13.27, 4.5, 2.74e10))
    11.529
    """
    field_strength = jnp.asarray(peak_coil_field, dtype=jnp.float64)
    current_density = jnp.asarray(superconductor_current_density, dtype=jnp.float64)
    # The equation has a root at a field and a current density that are finite and not
    # negative. It is solved once, and passes a derivative on only there.
    current_sharing_temperature = guarded(
        _rebco_current_sharing_temperature,
        (field_strength >= 0.0)
        & (field_strength < jnp.inf)
        & (current_density >= 0.0)
        & (current_density < jnp.inf),
        field_strength,
        current_density,
        hold=True,
    )
    return current_sharing_temperature - jnp.asarray(conductor_temperature, dtype=jnp.float64)


def _bar_field_factor(winding_pack_ratio: ArrayLike) -> Array:
    r"""Field of a straight bar at the middle of a side that its width ends on.

    Parameters
    ----------
    winding_pack_ratio : ArrayLike
        The width of the bar over its other side, dimensionless.

    Returns
    -------
    Array
        The field in units of :math:`\mu_0 I / w`, with :math:`I` the current in the bar
        and :math:`w` its width, dimensionless. Zero gives zero.

    Notes
    -----
    It is Eq. (17) of arXiv:2310.12087 at :math:`u = \pm 1` and :math:`v = 0`, with
    :math:`G` of its Eq. (18) written out:
    :math:`h(r) = [r \tan^{-1}(1 / (2r)) + \ln(1 + 4 r^2) / 4] / \pi`. The sum of Eq. (17)
    itself subtracts numbers that grow as the inverse of the ratio, and loses its digits
    for a ratio far below 1.
    """
    ratio = jnp.asarray(winding_pack_ratio, dtype=jnp.float64)
    return (ratio * jnp.arctan2(0.5, ratio) + 0.25 * jnp.log1p(4.0 * ratio * ratio)) / jnp.pi


def _scaled_with_winding_pack(
    reference_value_and_slope: tuple[ArrayLike, ArrayLike],
    squared_quantity: tuple[ArrayLike, ArrayLike],
    major_radii: tuple[ArrayLike, ArrayLike],
    winding_pack: tuple[ArrayLike, ArrayLike],
    reference_winding_pack: tuple[ArrayLike, ArrayLike],
) -> Array:
    r"""Scale a quantity of a coil set from a reference size and winding pack.

    Parameters
    ----------
    reference_value_and_slope : tuple[ArrayLike, ArrayLike]
        The quantity at the reference point, in its units, and its derivative with
        respect to the logarithm of the geometric mean distance of the winding pack,
        over the quantity, dimensionless.
    squared_quantity : tuple[ArrayLike, ArrayLike]
        What the quantity goes with the square of, and the same at the reference
        point, in the same units.
    major_radii : tuple[ArrayLike, ArrayLike]
        Major radius of the plasma and that at the reference point, in m.
    winding_pack : tuple[ArrayLike, ArrayLike]
        Radial width of the winding pack, in m, and its ratio to the toroidal width,
        dimensionless.
    reference_winding_pack : tuple[ArrayLike, ArrayLike]
        The same at the reference point.

    Returns
    -------
    Array
        :math:`\hat X (u / \hat u)^2 (\hat R / R) (1 + \sigma \ln[(\lambda / R)
        / (\hat\lambda / \hat R)])`, in the units of the reference value, with
        :math:`\lambda` the geometric mean distance of the winding pack from itself.
        The logarithm is zero for a device enlarged as a whole. Where a division or
        the logarithm is undefined the result is ``inf`` or ``nan`` and its
        derivatives are zero.
    """

    def _scaled(
        value: Array,
        rate: Array,
        part: Array,
        part_reference: Array,
        major: Array,
        major_reference: Array,
        side: Array,
        sides_ratio: Array,
        side_reference: Array,
        sides_ratio_reference: Array,
    ) -> Array:
        """Quantity scaled from its reference, in the units of the reference value."""
        part_ratio = part / part_reference
        inverse_size_ratio = major_reference / major
        # How the winding pack has grown more than the device that it belongs to.
        relative_distance = (
            _regularization_length(side, sides_ratio)
            / _regularization_length(side_reference, sides_ratio_reference)
            * inverse_size_ratio
        )
        return (
            value
            * part_ratio
            * part_ratio
            * inverse_size_ratio
            * (1.0 + rate * jnp.log(relative_distance))
        )

    return guarded_formula(
        _scaled,
        *reference_value_and_slope,
        *squared_quantity,
        *major_radii,
        *winding_pack,
        *reference_winding_pack,
    )


def _nb3sn_critical_surface(temperature: Array, strain: Array) -> tuple[Array, Array, Array, Array]:
    """Factors of the ITER-2008 parameterization of Nb3Sn that its critical surface is made of.

    Parameters
    ----------
    temperature : Array
        Temperature of the superconductor, in K.
    strain : Array
        Intrinsic longitudinal strain of the superconductor, dimensionless.

    Returns
    -------
    tuple[Array, Array, Array, Array]
        The strain function ``s``, the reduced temperature ``t`` and the factor
        ``1 - t**1.52``, all dimensionless, and the upper critical field, in T. A
        strain function of zero or a reduced temperature below zero gives ``inf`` or
        ``nan`` for the last two.
    """
    strain_factor = _nb3sn_strain_factor(strain)
    reduced_temperature = temperature / (_NB3SN_CRITICAL_TEMPERATURE * jnp.cbrt(strain_factor))
    temperature_factor = 1.0 - reduced_temperature**_NB3SN_TEMPERATURE_EXPONENT
    upper_critical_field = _NB3SN_UPPER_CRITICAL_FIELD * strain_factor * temperature_factor
    return strain_factor, reduced_temperature, temperature_factor, upper_critical_field


def _nb3sn_fit(field_strength: Array, temperature: Array, strain: Array) -> Array:
    """Evaluate the ITER-2008 parameterization of Nb3Sn inside its critical surface.

    Parameters
    ----------
    field_strength : Array
        Magnetic field strength at the superconductor, in T.
    temperature : Array
        Temperature of the superconductor, in K.
    strain : Array
        Intrinsic longitudinal strain of the superconductor, dimensionless.

    Returns
    -------
    Array
        The critical current density in the superconductor, in A/m^2. Beyond the
        critical surface it is ``nan`` or a number without a meaning, which
        `nb3sn_critical_current_density` replaces by zero.
    """
    strain_factor, reduced_temperature, temperature_factor, upper_critical_field = (
        _nb3sn_critical_surface(temperature, strain)
    )
    # C / B * b**p is written as B**(p - 1) / B_c2**p, which is infinite at zero field
    # as the fit is, where the product would be infinity times zero.
    strand_current = (
        _NB3SN_SCALING_CONSTANT
        * strain_factor
        * temperature_factor
        * (1.0 - reduced_temperature * reduced_temperature)
        * field_strength ** (_NB3SN_LOW_FIELD_EXPONENT - 1.0)
        / upper_critical_field**_NB3SN_LOW_FIELD_EXPONENT
        * (1.0 - field_strength / upper_critical_field) ** _NB3SN_HIGH_FIELD_EXPONENT
    )
    return strand_current / _NB3SN_STRAND_SUPERCONDUCTOR_AREA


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


def _rebco_critical_surface(temperature: Array) -> tuple[Array, Array]:
    """Factor of the temperature in the fit of REBCO and the field at which the fit vanishes.

    Parameters
    ----------
    temperature : Array
        Temperature of the superconductor, in K.

    Returns
    -------
    tuple[Array, Array]
        One less the temperature over the critical temperature, dimensionless, and
        132.5 T times that factor to the power 1.54121, in T. Above the critical
        temperature the field is ``nan``.
    """
    temperature_factor = 1.0 - temperature / _REBCO_CRITICAL_TEMPERATURE
    irreversibility_field = (
        _REBCO_IRREVERSIBILITY_FIELD * temperature_factor**_REBCO_TEMPERATURE_EXPONENT
    )
    return temperature_factor, irreversibility_field


def _rebco_fit(field_strength: Array, temperature: Array) -> Array:
    """Evaluate the fit of the critical current density of REBCO inside its critical surface.

    Parameters
    ----------
    field_strength : Array
        Magnetic field strength at the superconductor, in T.
    temperature : Array
        Temperature of the superconductor, in K.

    Returns
    -------
    Array
        The critical current density in the layer of REBCO, in A/m^2. Beyond the
        critical surface it is ``nan``, which `rebco_critical_current_density`
        replaces by zero.
    """
    _, irreversibility_field = _rebco_critical_surface(temperature)
    # A / B * b**p is written as B**(p - 1) / B_irr**p, which is infinite at zero field
    # as the fit is, where the product would be infinity times zero.
    return (
        _REBCO_SCALING_CONSTANT
        * field_strength ** (_REBCO_LOW_FIELD_EXPONENT - 1.0)
        * irreversibility_field ** (_REBCO_FIELD_EXPONENT - _REBCO_LOW_FIELD_EXPONENT)
        * (1.0 - field_strength / irreversibility_field) ** _REBCO_HIGH_FIELD_EXPONENT
    )


def _rebco_current_sharing_temperature(field_strength: Array, current_density: Array) -> Array:
    """Temperature at which a tape of REBCO reaches its critical current.

    Parameters
    ----------
    field_strength : Array
        Magnetic field strength at the superconductor, in T. A negative value gives
        ``nan``.
    current_density : Array
        Current density in the layer of REBCO, in A/m^2. A negative value gives
        ``nan`` at a field above zero.

    Returns
    -------
    Array
        The current sharing temperature, in K, as `rebco_temperature_margin` describes
        it. At zero field its derivatives are zero. At zero current density that with
        respect to the current density is zero, and that with respect to the field is
        the slope along that edge.
    """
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
    return _REBCO_CRITICAL_TEMPERATURE * (1.0 - jnp.where(has_no_field, 0.0, field_ratio))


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
