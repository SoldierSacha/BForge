"""Confinement, limits, stored energy, radiation and heating of a stellarator plasma."""

import jax.numpy as jnp
from jax import Array
from jax.scipy.special import betaln
from numpy.typing import ArrayLike

from bforge._guard import guarded, guarded_formula
from bforge._profile import is_in_profile_domain, profile_integral
from bforge.constants import _ELECTRON_REST_ENERGY, DT_ALPHA_ENERGY, DT_FUSION_ENERGY, KEV, MU_0

_MEGAWATT = 1.0e6

# ISS04: prefactor in s, for lengths in m, power in MW, density in 1e19 m^-3 and field
# strength in T, and the exponent of each quantity.
_ISS04_PREFACTOR = 0.134
_ISS04_DENSITY_UNIT = 1.0e19
_ISS04_MINOR_RADIUS_EXPONENT = 2.28
_ISS04_MAJOR_RADIUS_EXPONENT = 0.64
_ISS04_POWER_EXPONENT = -0.61
_ISS04_DENSITY_EXPONENT = 0.54
_ISS04_FIELD_EXPONENT = 0.84
_ISS04_TRANSFORM_EXPONENT = 0.41

# Sudo limit: density in m^-3 for power in MW, field strength in T and lengths in m.
_SUDO_PREFACTOR = 0.25e20

# Bremsstrahlung: power density in W/m^3 for an electron density of 1e20 m^-3, an
# electron temperature of 1 keV and an effective charge of 1.
_BREMSSTRAHLUNG_COEFFICIENT = 5.35e3
_BREMSSTRAHLUNG_DENSITY_UNIT = 1.0e20


def line_averaged_density(core_density: ArrayLike, density_peaking: ArrayLike) -> Array:
    r"""Line-averaged density of a profile along a chord through the magnetic axis.

    Parameters
    ----------
    core_density : ArrayLike
        Density on the magnetic axis, in m^-3.
    density_peaking : ArrayLike
        Exponent :math:`\alpha_n` of the density profile, dimensionless. Zero is a flat
        profile, and the derivative there is the slope from the positive side. A
        negative value describes a density that is infinite at the plasma edge and
        gives ``nan``.

    Returns
    -------
    Array
        The line-averaged density, in m^-3, with the broadcast shape of the arguments.

    Notes
    -----
    For the profile :math:`n(\rho) = n_0 (1 - \rho^2)^{\alpha_n}` of [1]_, Eq. (13),
    the average along a chord through the axis is

    .. math::

        \bar n = n_0 \int_0^1 (1 - \rho^2)^{\alpha_n}\, d\rho
               = n_0\, \frac{\sqrt{\pi}}{2}\,
                 \frac{\Gamma(\alpha_n + 1)}{\Gamma(\alpha_n + 3/2)},

    which is half the beta function :math:`B(\alpha_n + 1, 1/2)`. Confinement scalings
    and density limits are stated in this density, which an interferometer measures,
    and not in the volume average.

    Where a negative exponent gives ``nan``, ``jax.grad`` returns zero for both
    arguments, so an optimizer that reads only the gradient can take such a point for a
    stationary one. Section 9.9 of ``docs/validation.md`` gives the points sampled.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (13).

    Examples
    --------
    A parabolic profile averages to two thirds of its core value:

    >>> import bforge
    >>> float(bforge.line_averaged_density(3e20, 1.0))
    2e+20
    """
    # The beta function B(alpha + 1, 1/2) is the ratio of gamma functions above. For a
    # large exponent the two gamma functions are nearly equal, and the difference of
    # their logarithms would lose all its digits.
    return guarded_formula(
        lambda density, exponent: jnp.where(
            exponent >= 0.0, density * (0.5 * jnp.exp(betaln(exponent + 1.0, 0.5))), jnp.nan
        ),
        core_density,
        density_peaking,
    )


def iss04_confinement_time(
    minor_radius: ArrayLike,
    major_radius: ArrayLike,
    heating_power: ArrayLike,
    line_averaged_density: ArrayLike,
    magnetic_field_strength: ArrayLike,
    rotational_transform: ArrayLike,
    confinement_enhancement: ArrayLike,
) -> Array:
    r"""Energy confinement time of a stellarator plasma from the ISS04 scaling.

    Parameters
    ----------
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m.
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    heating_power : ArrayLike
        Power that leaves the plasma by transport, in W. In steady state it is the
        absorbed heating power less the power radiated from the core. Zero gives
        ``inf``.
    line_averaged_density : ArrayLike
        Line-averaged electron density, in m^-3.
    magnetic_field_strength : ArrayLike
        Magnetic field strength on the magnetic axis, in T.
    rotational_transform : ArrayLike
        Rotational transform at two thirds of the minor radius, dimensionless.
    confinement_enhancement : ArrayLike
        Factor applied to the scaling, dimensionless. It is 1 for the reference
        configuration of the scaling and is an input: no reliable way to predict it
        for a new configuration exists.

    Returns
    -------
    Array
        The energy confinement time, in s, with the broadcast shape of the arguments.
        A negative length, power, density, field strength or transform gives ``nan``,
        and a negative enhancement a negative time. A length, density, field strength
        or transform of zero gives zero. The slope with respect to it is infinite
        there, except for the minor radius, and every derivative is returned as zero.

    Notes
    -----
    The scaling is [1]_

    .. math::

        \tau_E = f \cdot 0.134\; a^{2.28}\, R^{0.64}\, P^{-0.61}\, \bar n^{0.54}\,
                 B^{0.84}\, \iota_{2/3}^{0.41},

    in s, with :math:`a` and :math:`R` in m, :math:`P` in MW, :math:`\bar n` in
    :math:`10^{19}` m^-3 and :math:`B` in T. It is a fit to stellarators and heliotrons
    with major radii of 0.94 to 3.82 m, minor radii of 0.09 to 0.63 m and fields of 0.44
    to 2.56 T [1]_; a power plant lies far outside that range in size and field strength.

    The power is that lost by transport, with core radiation counted separately. PROCESS,
    by its default ``i_rad_loss`` of 1, takes the heating power less the radiation of the
    core [2]_, and [3]_ replaces the heating power by the energy of the plasma over the
    energy confinement time. Section 9.2 of ``docs/validation.md`` says how the sources
    differ.

    References
    ----------
    .. [1] H. Yamada et al., "Characterization of energy confinement in net-current
       free plasmas using the extended International Stellarator Database", Nucl.
       Fusion 45, 1684 (2005), DOI 10.1088/0029-5515/45/12/024, Eq. (5) and Tables 1
       and 2.
    .. [2] UKAEA, PROCESS systems code, ``calculate_confinement_time`` in
       ``process/models/physics/confinement_time.py``,
       https://github.com/ukaea/PROCESS at commit ``ab6f6ab7``.
    .. [3] J. Lion et al., "Stellaris: A high-field quasi-isodynamic stellarator for a
       prototypical fusion power plant", Fusion Eng. Des. 214, 114868 (2025),
       DOI 10.1016/j.fusengdes.2025.114868, p. 9.

    Examples
    --------
    With every input equal to its unit, the result is the prefactor of the scaling:

    >>> import bforge
    >>> float(bforge.iss04_confinement_time(1.0, 1.0, 1e6, 1e19, 1.0, 1.0, 1.0))
    0.134
    """
    power_in_megawatts = jnp.asarray(heating_power, dtype=jnp.float64) / _MEGAWATT
    # A power of zero with an exponent below 1 is zero with an infinite slope.
    return guarded_formula(
        lambda power, *factors: _iss04_power_free_factor(*factors) * power**_ISS04_POWER_EXPONENT,
        power_in_megawatts,
        minor_radius,
        major_radius,
        line_averaged_density,
        magnetic_field_strength,
        rotational_transform,
        confinement_enhancement,
        is_smooth=_none_is_zero(
            major_radius, line_averaged_density, magnetic_field_strength, rotational_transform
        ),
    )


def iss04_loss_power(
    thermal_energy: ArrayLike,
    minor_radius: ArrayLike,
    major_radius: ArrayLike,
    line_averaged_density: ArrayLike,
    magnetic_field_strength: ArrayLike,
    rotational_transform: ArrayLike,
    confinement_enhancement: ArrayLike,
) -> Array:
    r"""Power that a stellarator plasma loses by transport in steady state.

    Parameters
    ----------
    thermal_energy : ArrayLike
        Thermal energy stored in the plasma, in J.
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m.
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    line_averaged_density : ArrayLike
        Line-averaged electron density, in m^-3.
    magnetic_field_strength : ArrayLike
        Magnetic field strength on the magnetic axis, in T.
    rotational_transform : ArrayLike
        Rotational transform at two thirds of the minor radius, dimensionless.
    confinement_enhancement : ArrayLike
        Factor applied to the ISS04 scaling, dimensionless.

    Returns
    -------
    Array
        The power lost by transport, in W, with the broadcast shape of the arguments.
        A negative length, density, field strength or transform gives ``nan``. So does
        a negative energy or a negative enhancement, unless both are negative, which
        gives a positive power with no meaning. A length, density, field strength,
        transform or enhancement of zero gives ``inf``. An energy of zero gives zero
        with a derivative of zero, which is the slope there.

    Notes
    -----
    In steady state the plasma loses by transport the power :math:`P = W / \tau_E`
    [1]_, and the ISS04 confinement time itself depends on that power as
    :math:`\tau_E = C P^{-0.61}`, where :math:`C` collects the other factors of the
    scaling (see `iss04_confinement_time`). Eliminating :math:`\tau_E` gives

    .. math::

        P = \left( \frac{W}{C} \right)^{1 / 0.39},

    with :math:`P` in MW and :math:`W` in MJ. It holds where the scaling of
    `iss04_confinement_time` does. The exponent makes the result sensitive to the
    confinement enhancement: 10% more confinement lowers the loss power by 22%.

    References
    ----------
    .. [1] J. Lion et al., "Stellaris: A high-field quasi-isodynamic stellarator for a
       prototypical fusion power plant", Fusion Eng. Des. 214, 114868 (2025),
       DOI 10.1016/j.fusengdes.2025.114868, Appendix A, the text before Eq. (A.8).

    Examples
    --------
    The loss power and the confinement time at that power give back the energy:

    >>> import bforge
    >>> plasma = (1.3, 12.74, 3.5e20, 9.0, 0.9, 1.0)
    >>> loss_power = bforge.iss04_loss_power(5e8, *plasma)
    >>> confinement_time = bforge.iss04_confinement_time(1.3, 12.74, loss_power, *plasma[2:])
    >>> float(loss_power * confinement_time)
    5e+08
    """
    energy_in_megajoules = jnp.asarray(thermal_energy, dtype=jnp.float64) / _MEGAWATT
    scaling_arguments = (
        minor_radius,
        major_radius,
        line_averaged_density,
        magnetic_field_strength,
        rotational_transform,
        confinement_enhancement,
    )
    # An infinite factor of the scaling gives a loss of zero, whose derivative is the
    # product of a zero and an infinite slope.
    return guarded_formula(
        lambda energy, *factors: (
            _MEGAWATT
            * (energy / _iss04_power_free_factor(*factors)) ** (1.0 / (1.0 + _ISS04_POWER_EXPONENT))
        ),
        energy_in_megajoules,
        *scaling_arguments,
        is_smooth=jnp.isfinite(_iss04_power_free_factor(*scaling_arguments)),
    )


def sudo_density_limit(
    absorbed_power: ArrayLike,
    magnetic_field_strength: ArrayLike,
    major_radius: ArrayLike,
    minor_radius: ArrayLike,
) -> Array:
    r"""Sudo density limit of a stellarator plasma.

    Parameters
    ----------
    absorbed_power : ArrayLike
        Heating power absorbed by the plasma, in W. In steady state it is the power that
        the plasma loses by transport and by radiation.
    magnetic_field_strength : ArrayLike
        Magnetic field strength on the magnetic axis, in T.
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m. Zero gives ``inf``.

    Returns
    -------
    Array
        The limit on the line-averaged electron density, in m^-3, with the broadcast
        shape of the arguments. The formula takes the square root of the product of
        power and field strength over major radius, so one negative value among those
        three gives ``nan``, and two give a positive number with no meaning. A zero
        major radius gives ``inf`` and a negative minor radius a negative density. A
        power or a field strength of zero gives zero. The slope with respect to it is
        infinite there, and every derivative is returned as zero.

    Notes
    -----
    The limit is [1]_

    .. math::

        \bar n_c = 0.25 \sqrt{\frac{P B}{R\, a^2}},

    in :math:`10^{20}` m^-3, with :math:`B` in T, :math:`R` and :math:`a` in m and
    :math:`P` the absorbed power in MW, the power deposited in the plasma less that
    lost by fast particles of the neutral beams [1]_. It is an empirical limit, which
    [1]_ relates to radiation that balances the absorbed power. Its data come from four
    devices with major radii of 0.9 to 2.2 m, minor radii of 0.07 to 0.2 m and fields of
    0.5 to 3.5 T, and [1]_ takes it as the practical limit where :math:`P / R` is above
    0.51 MW/m. Section 9.2 of ``docs/validation.md`` says where it has been exceeded.

    References
    ----------
    .. [1] S. Sudo et al., "Scalings of energy confinement and density limit in
       stellarator/heliotron devices", Nucl. Fusion 30, 11 (1990),
       DOI 10.1088/0029-5515/30/1/002, Eq. (17), Table I and pp. 12, 16 and 17.

    Examples
    --------
    With every input equal to its unit, the result is the prefactor of the limit:

    >>> import bforge
    >>> float(bforge.sudo_density_limit(1e6, 1.0, 1.0, 1.0))
    2.5e+19
    """
    power_in_megawatts = jnp.asarray(absorbed_power, dtype=jnp.float64) / _MEGAWATT
    field_strength = jnp.asarray(magnetic_field_strength, dtype=jnp.float64)
    plasma_major_radius = jnp.asarray(major_radius, dtype=jnp.float64)
    # The root of zero is zero with an infinite slope.
    return guarded_formula(
        lambda power, field, major, minor: (
            _SUDO_PREFACTOR * jnp.sqrt(power * field / major) / minor
        ),
        power_in_megawatts,
        field_strength,
        plasma_major_radius,
        minor_radius,
        is_smooth=power_in_megawatts * field_strength / plasma_major_radius != 0.0,
    )


def thermal_energy(
    plasma_volume: ArrayLike,
    core_electron_density: ArrayLike,
    core_ion_density: ArrayLike,
    core_electron_temperature: ArrayLike,
    core_ion_temperature: ArrayLike,
    density_peaking: ArrayLike,
    temperature_peaking: ArrayLike,
) -> Array:
    r"""Thermal energy stored in a plasma with peaked profiles.

    Parameters
    ----------
    plasma_volume : ArrayLike
        Volume of the plasma, in m^3.
    core_electron_density : ArrayLike
        Electron density on the magnetic axis, in m^-3.
    core_ion_density : ArrayLike
        Density of all ion species together on the magnetic axis, in m^-3.
    core_electron_temperature : ArrayLike
        Electron temperature on the magnetic axis, as the energy :math:`k_B T`, in J.
    core_ion_temperature : ArrayLike
        Ion temperature on the magnetic axis, as the energy :math:`k_B T`, in J.
    density_peaking : ArrayLike
        Exponent :math:`\alpha_n` of the density profiles, dimensionless. A negative
        value describes a density that is infinite at the plasma edge and gives ``nan``.
        The derivative at zero is the slope from the positive side.
    temperature_peaking : ArrayLike
        Exponent :math:`\alpha_T` of the temperature profiles, dimensionless. A
        negative value describes a temperature that is infinite at the plasma edge and
        gives ``nan``. The derivative at zero is the slope from the positive side.

    Returns
    -------
    Array
        The thermal energy, in J, with the broadcast shape of the arguments.

    Notes
    -----
    With densities :math:`n_0 (1 - \rho^2)^{\alpha_n}` and temperatures
    :math:`T_0 (1 - \rho^2)^{\alpha_T}` for electrons and ions alike, and
    :math:`dV = 2 V \rho\, d\rho` [1]_,

    .. math::

        W = \frac{3}{2} \int (n_e T_e + n_i T_i)\, dV
          = \frac{3}{2}\, \frac{(n_{e0} T_{e0} + n_{i0} T_{i0})\, V}
            {1 + \alpha_n + \alpha_T}.

    Where a negative exponent gives ``nan``, ``jax.grad`` returns zero for every
    argument, so an optimizer that reads only the gradient can take such a point for a
    stationary one. Section 9.9 of ``docs/validation.md`` gives the points sampled.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (10) to (13).

    Examples
    --------
    One cubic metre of a uniform plasma with 1e20 m^-3 of electrons and of ions at
    10 keV:

    >>> import bforge
    >>> hot = 10 * bforge.KEV
    >>> float(bforge.thermal_energy(1.0, 1e20, 1e20, hot, hot, 0.0, 0.0))
    4.8065e+05
    """
    return guarded_formula(
        _thermal_energy_of_profiles,
        plasma_volume,
        core_electron_density,
        core_ion_density,
        core_electron_temperature,
        core_ion_temperature,
        density_peaking,
        temperature_peaking,
    )


def plasma_beta(
    thermal_energy: ArrayLike, plasma_volume: ArrayLike, magnetic_field_strength: ArrayLike
) -> Array:
    r"""Volume-averaged beta of a plasma.

    Parameters
    ----------
    thermal_energy : ArrayLike
        Thermal energy stored in the plasma, in J.
    plasma_volume : ArrayLike
        Volume of the plasma, in m^3. Zero gives ``inf``.
    magnetic_field_strength : ArrayLike
        Magnetic field strength on the magnetic axis, in T. Zero gives ``inf``.

    Returns
    -------
    Array
        The ratio of the volume-averaged plasma pressure to the magnetic pressure,
        dimensionless, with the broadcast shape of the arguments.

    Notes
    -----
    The volume-averaged pressure of a plasma of thermal energy :math:`W` is
    :math:`\langle p \rangle = 2 W / (3 V)`, and

    .. math::

        \langle \beta \rangle = \frac{2 \mu_0 \langle p \rangle}{B^2}

    [1]_, with :math:`B` the field strength this function is given, usually the value
    on the magnetic axis. Section 9.2 of ``docs/validation.md`` says how studies differ
    in that choice.

    References
    ----------
    .. [1] A. Beresnyak, 2023 NRL Plasma Formulary, Naval Research Laboratory (2023),
       "Fundamental plasma parameters", p. 29: the thermal to magnetic energy ratio
       :math:`\beta = 8 \pi n k T / B^2` in Gaussian units, which is
       :math:`2 \mu_0 p / B^2` in SI.

    Examples
    --------
    One megajoule in a cubic metre at 5 T:

    >>> import bforge
    >>> float(bforge.plasma_beta(1e6, 1.0, 5.0))
    0.067021
    """
    return guarded_formula(
        lambda energy, volume, field: 2.0 * MU_0 * (2.0 * energy / (3.0 * volume)) / field / field,
        thermal_energy,
        plasma_volume,
        magnetic_field_strength,
    )


def bremsstrahlung_power(
    plasma_volume: ArrayLike,
    core_electron_density: ArrayLike,
    core_electron_temperature: ArrayLike,
    effective_charge: ArrayLike,
    density_peaking: ArrayLike,
    temperature_peaking: ArrayLike,
) -> Array:
    r"""Power that a plasma with peaked profiles radiates as bremsstrahlung.

    Parameters
    ----------
    plasma_volume : ArrayLike
        Volume of the plasma, in m^3. A negative value gives a negative power.
    core_electron_density : ArrayLike
        Electron density on the magnetic axis, in m^-3. It is squared, so a negative
        value gives the power of its magnitude.
    core_electron_temperature : ArrayLike
        Electron temperature on the magnetic axis, as the energy :math:`k_B T`, in J.
        Zero gives zero power. The slope is infinite there, and every derivative is
        returned as zero. A negative value gives ``nan``.
    effective_charge : ArrayLike
        Effective ion charge :math:`Z_\mathrm{eff} = \sum_j Z_j^2 n_j / n_e`,
        dimensionless. It is 1 for a pure hydrogen plasma. Zero gives the part of
        :math:`Z_\mathrm{eff} X_\mathrm{rel}` below that does not depend on it, not
        zero, and a negative value gives a power with no meaning.
    density_peaking : ArrayLike
        Exponent :math:`\alpha_n` of the density profile, dimensionless. A negative
        value describes a density that is infinite at the plasma edge and gives ``nan``.
        The derivative at zero is the slope from the positive side.
    temperature_peaking : ArrayLike
        Exponent :math:`\alpha_T` of the temperature profile, dimensionless. A negative
        value describes a temperature that is infinite at the plasma edge and gives
        ``nan``. The derivative at zero is the slope from the positive side.

    Returns
    -------
    Array
        The radiated power, in W, with the broadcast shape of the arguments.

    Notes
    -----
    The power density is [1]_

    .. math::

        p = 5.35 \times 10^{-3}\; Z_\mathrm{eff}\, n_e^2\, \sqrt{T_e}\; X_\mathrm{rel},
        \qquad
        X_\mathrm{rel} = (1 + 2 \tau) \left[ 1 + \frac{2}{Z_\mathrm{eff}}
                         \left( 1 - \frac{1}{1 + \tau} \right) \right],

    in MW/m^3, with :math:`n_e` in :math:`10^{20}` m^-3, :math:`T_e` in keV and
    :math:`\tau = T_e / m_e c^2` the temperature over the rest energy of the electron.
    :math:`X_\mathrm{rel}` is the relativistic factor of Eq. (14) of [1]_, which its
    Eq. (13) integrates over the profiles at the local temperature, as here.
    [1]_ states no range for it.

    With :math:`n_e = n_0 (1 - \rho^2)^{\alpha_n}`,
    :math:`T_e = T_0 (1 - \rho^2)^{\alpha_T}`, :math:`dV = 2 V \rho\, d\rho` and
    :math:`u = 1 - \rho^2`, the power is

    .. math::

        P = p_0 V \int_0^1 u^a \left[ Z_\mathrm{eff} + 2 \tau (Z_\mathrm{eff} + 2)
            - \frac{2 \tau}{1 + \tau} \right] du,
        \qquad a = 2 \alpha_n + \alpha_T / 2, \quad \tau = \tau_0 u^{\alpha_T},

    where the bracket is :math:`Z_\mathrm{eff} X_\mathrm{rel}` and :math:`p_0` the
    power density on the axis without the charge and the factor. The first two terms
    are integrated in closed form, and the last with 64 Gauss-Legendre points after the
    substitution :math:`u = s^4`, as in `fusion_power`. For peaking exponents between
    0 and 3 the result agrees with an adaptive quadrature to 1e-9.

    Where a negative exponent or a negative temperature gives ``nan``, ``jax.grad``
    returns zero for every argument, so an optimizer that reads only the gradient can
    take such a point for a stationary one. Section 9.9 of ``docs/validation.md`` gives
    the points sampled.

    It is the only radiation loss computed so far: line radiation from impurities and
    synchrotron radiation are not included. Sections 9.2 and 10 of
    ``docs/validation.md`` compare the coefficient with other sources and say where
    [1]_ takes the factor from.

    References
    ----------
    .. [1] P. E. Stott, "The feasibility of using D-3He and D-D fusion fuels", Plasma
       Phys. Control. Fusion 47, 1305 (2005), DOI 10.1088/0741-3335/47/8/011,
       Eqs. (13) and (14).

    Examples
    --------
    One cubic metre of uniform hydrogen plasma at 1e20 m^-3 and 1 keV:

    >>> import bforge
    >>> float(bforge.bremsstrahlung_power(1.0, 1e20, bforge.KEV, 1.0, 0.0, 0.0))
    5391.92
    """
    density_exponent = jnp.asarray(density_peaking, dtype=jnp.float64)
    temperature_exponent = jnp.asarray(temperature_peaking, dtype=jnp.float64)
    volume = jnp.asarray(plasma_volume, dtype=jnp.float64)
    core_density = jnp.asarray(core_electron_density, dtype=jnp.float64)
    core_temperature = jnp.asarray(core_electron_temperature, dtype=jnp.float64)
    charge = jnp.asarray(effective_charge, dtype=jnp.float64)
    has_finite_profiles = is_in_profile_domain(density_exponent, temperature_exponent)
    # The power is not finite where the volume, the density, the temperature or the
    # charge is not, and the root of the temperature has no finite slope at zero. The
    # power there, and the nan of a negative temperature, are those of the formula
    # itself.
    power = guarded(
        _bremsstrahlung_power_of_profiles,
        jnp.isfinite(volume)
        & jnp.isfinite(core_density)
        & jnp.isfinite(core_temperature)
        & jnp.isfinite(charge)
        & has_finite_profiles
        & (core_temperature > 0.0),
        volume,
        core_density,
        core_temperature,
        charge,
        density_exponent,
        temperature_exponent,
        hold=True,
    )
    return jnp.where(has_finite_profiles, power, jnp.nan)


def auxiliary_heating_power(
    heating_power: ArrayLike,
    bremsstrahlung_power: ArrayLike,
    fusion_power: ArrayLike,
    alpha_heating_fraction: ArrayLike,
) -> Array:
    r"""Heating power that a plasma needs from outside to stay in steady state.

    Parameters
    ----------
    heating_power : ArrayLike
        Power that leaves the plasma by transport, in W.
    bremsstrahlung_power : ArrayLike
        Power that the plasma radiates, in W. Bremsstrahlung is the only radiation
        computed so far, so the result is an underestimate.
    fusion_power : ArrayLike
        Fusion power of the deuterium-tritium plasma, alpha particles and neutrons
        together, in W.
    alpha_heating_fraction : ArrayLike
        Fraction of the alpha power that heats the plasma, dimensionless. The rest
        leaves with alpha particles that are lost before they slow down.

    Returns
    -------
    Array
        The auxiliary heating power absorbed by the plasma, in W, with the broadcast
        shape of the arguments. Zero is an ignited plasma. A negative value is a
        plasma that the alpha particles heat by more than it loses: it is not in
        steady state and would heat up.

    Notes
    -----
    In steady state the plasma loses what heats it [1]_,

    .. math::

        P_\mathrm{rad} + P_\mathrm{transport}
            = f_\alpha P_\alpha + P_\mathrm{aux},

    where the alpha particles carry the fraction :math:`E_\alpha / E`, 3.56 of
    17.59 MeV, of the fusion power. Hence

    .. math::

        P_\mathrm{aux} = P_\mathrm{transport} + P_\mathrm{rad}
            - f_\alpha \frac{E_\alpha}{E} P_\mathrm{fusion}.

    References
    ----------
    .. [1] J. Lion et al., "Stellaris: A high-field quasi-isodynamic stellarator for a
       prototypical fusion power plant", Fusion Eng. Des. 214, 114868 (2025),
       DOI 10.1016/j.fusengdes.2025.114868, Eq. (A.2).

    Examples
    --------
    A plasma that conducts 400 MW and radiates 150 MW while making 2 GW of fusion
    power, with all its alpha particles confined:

    >>> import bforge
    >>> float(bforge.auxiliary_heating_power(4e8, 1.5e8, 2e9, 1.0))
    1.4511e+08
    """
    return guarded_formula(
        lambda transport, radiation, fusion, fraction: (
            transport + radiation - fraction * (DT_ALPHA_ENERGY / DT_FUSION_ENERGY) * fusion
        ),
        heating_power,
        bremsstrahlung_power,
        fusion_power,
        alpha_heating_fraction,
    )


def _iss04_power_free_factor(
    minor_radius: ArrayLike,
    major_radius: ArrayLike,
    line_averaged_density: ArrayLike,
    magnetic_field_strength: ArrayLike,
    rotational_transform: ArrayLike,
    confinement_enhancement: ArrayLike,
) -> Array:
    """Compute the ISS04 confinement time without its power factor.

    Parameters
    ----------
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m.
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    line_averaged_density : ArrayLike
        Line-averaged electron density, in m^-3.
    magnetic_field_strength : ArrayLike
        Magnetic field strength on the magnetic axis, in T.
    rotational_transform : ArrayLike
        Rotational transform at two thirds of the minor radius, dimensionless.
    confinement_enhancement : ArrayLike
        Factor applied to the scaling, dimensionless.

    Returns
    -------
    Array
        The confinement time at a power of 1 MW, in s, with the broadcast shape of the
        arguments.
    """
    scaled_density = jnp.asarray(line_averaged_density, dtype=jnp.float64) / _ISS04_DENSITY_UNIT
    return (
        jnp.asarray(confinement_enhancement, dtype=jnp.float64)
        * _ISS04_PREFACTOR
        * jnp.asarray(minor_radius, dtype=jnp.float64) ** _ISS04_MINOR_RADIUS_EXPONENT
        * jnp.asarray(major_radius, dtype=jnp.float64) ** _ISS04_MAJOR_RADIUS_EXPONENT
        * scaled_density**_ISS04_DENSITY_EXPONENT
        * jnp.asarray(magnetic_field_strength, dtype=jnp.float64) ** _ISS04_FIELD_EXPONENT
        * jnp.asarray(rotational_transform, dtype=jnp.float64) ** _ISS04_TRANSFORM_EXPONENT
    )


def _thermal_energy_of_profiles(
    plasma_volume: Array,
    core_electron_density: Array,
    core_ion_density: Array,
    core_electron_temperature: Array,
    core_ion_temperature: Array,
    density_exponent: Array,
    temperature_exponent: Array,
) -> Array:
    """Integrate the pressure of a plasma over its profiles.

    Parameters
    ----------
    plasma_volume : Array
        Volume of the plasma, in m^3.
    core_electron_density : Array
        Electron density on the magnetic axis, in m^-3.
    core_ion_density : Array
        Density of all ion species together on the magnetic axis, in m^-3.
    core_electron_temperature : Array
        Electron temperature on the magnetic axis, as the energy, in J.
    core_ion_temperature : Array
        Ion temperature on the magnetic axis, as the energy, in J.
    density_exponent : Array
        Exponent of the density profiles, dimensionless.
    temperature_exponent : Array
        Exponent of the temperature profiles, dimensionless.

    Returns
    -------
    Array
        The thermal energy of `thermal_energy`, in J, with the broadcast shape of the
        arguments, and ``nan`` where a profile is infinite at the plasma edge.
    """
    core_pressure = (
        core_electron_density * core_electron_temperature + core_ion_density * core_ion_temperature
    )
    energy = 1.5 * core_pressure * plasma_volume / (1.0 + density_exponent + temperature_exponent)
    return jnp.where(is_in_profile_domain(density_exponent, temperature_exponent), energy, jnp.nan)


def _none_is_zero(*quantities: ArrayLike) -> Array:
    """Find where none of some quantities is zero.

    Parameters
    ----------
    *quantities : ArrayLike
        The quantities, in any units, of shapes that broadcast.

    Returns
    -------
    Array
        Whether no quantity is zero, with the broadcast shape of the quantities.
    """
    is_not_zero = jnp.asarray(True)
    for quantity in quantities:
        is_not_zero = is_not_zero & (jnp.asarray(quantity, dtype=jnp.float64) != 0.0)
    return is_not_zero


def _bremsstrahlung_power_of_profiles(
    plasma_volume: Array,
    core_electron_density: Array,
    core_electron_temperature: Array,
    effective_charge: Array,
    density_exponent: Array,
    temperature_exponent: Array,
) -> Array:
    """Integrate the bremsstrahlung over profiles that are finite at the plasma edge.

    Parameters
    ----------
    plasma_volume : Array
        Volume of the plasma, in m^3.
    core_electron_density : Array
        Electron density on the magnetic axis, in m^-3.
    core_electron_temperature : Array
        Electron temperature on the magnetic axis, as the energy, in J, above zero.
    effective_charge : Array
        Effective ion charge, dimensionless.
    density_exponent : Array
        Exponent of the density profile, dimensionless, zero or positive.
    temperature_exponent : Array
        Exponent of the temperature profile, dimensionless, zero or positive.

    Returns
    -------
    Array
        The radiated power of `bremsstrahlung_power`, in W, with the broadcast shape of
        the arguments.
    """
    scaled_density = core_electron_density / _BREMSSTRAHLUNG_DENSITY_UNIT
    core_power_density = (
        _BREMSSTRAHLUNG_COEFFICIENT
        * scaled_density
        * scaled_density
        * jnp.sqrt(core_electron_temperature / KEV)
    )
    # Z_eff X_rel = Z_eff + 2 tau (Z_eff + 2) - 2 tau / (1 + tau), with
    # tau = tau_0 u**alpha_T: the first two terms are powers of u.
    core_temperature_ratio = core_electron_temperature / _ELECTRON_REST_ENERGY
    emission_exponent = 2.0 * density_exponent + 0.5 * temperature_exponent
    relativistic_exponent = emission_exponent + temperature_exponent
    saturating_term = profile_integral(
        relativistic_exponent,
        lambda shape: (
            1.0
            / (1.0 + core_temperature_ratio[..., None] * shape ** temperature_exponent[..., None])
        ),
    )
    charge_weighted_factor = (
        effective_charge / (1.0 + emission_exponent)
        + 2.0 * core_temperature_ratio * (effective_charge + 2.0) / (1.0 + relativistic_exponent)
        - 2.0 * core_temperature_ratio * saturating_term
    )
    return core_power_density * plasma_volume * charge_weighted_factor
