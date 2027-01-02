"""Fusion reactivity and fusion power of a deuterium-tritium plasma."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._guard import guarded
from bforge._profile import is_in_profile_domain, profile_integral
from bforge.constants import DT_FUSION_ENERGY, KEV

# Bosch and Hale, Table VII, deuterium-tritium column. Temperatures are in keV and
# the reactivity is in cm^3/s.
_GAMOW_CONSTANT = 34.3827
_REDUCED_MASS_ENERGY = 1.124656e6
_FIT_COEFFICIENTS = (
    1.17302e-9,
    1.51361e-2,
    7.51886e-2,
    4.60643e-3,
    1.35000e-2,
    -1.06750e-4,
    1.36600e-5,
)
_CUBIC_CENTIMETRE = 1.0e-6

# Below this temperature, in keV, the fit is under 1e-800, far below the smallest
# float64, and is returned as exactly zero without being evaluated. Evaluated there,
# the inverse powers of the temperature in the fit and in its derivatives overflow.
_UNDERFLOW_TEMPERATURE = 1.0e-6


def deuterium_tritium_reactivity(ion_temperature: ArrayLike) -> Array:
    r"""Reactivity of the deuterium-tritium fusion reaction in a thermal plasma.

    The reactivity :math:`\langle \sigma v \rangle` is the fusion cross-section times
    the relative speed, averaged over Maxwellian distributions of both species. The
    reaction rate per unit volume is :math:`n_D n_T \langle \sigma v \rangle`.

    Parameters
    ----------
    ion_temperature : ArrayLike
        Ion temperature as the energy :math:`k_B T`, in J. A negative value gives
        ``nan``. The fit is valid from 0.2 keV to 100 keV and is extrapolated outside
        that range, except below 1e-6 keV, where it is far smaller than any float64
        and zero is returned with a derivative of zero. At zero that is the slope from
        the positive side.

    Returns
    -------
    Array
        The reactivity, in m^3/s, with the shape of ``ion_temperature``.

    Notes
    -----
    With :math:`T` in keV, the fit is [1]_

    .. math::

        \langle \sigma v \rangle = C_1\, \theta
        \sqrt{\frac{\xi}{m_r c^2\, T^3}}\, e^{-3 \xi}, \qquad
        \xi = \left( \frac{B_G^2}{4 \theta} \right)^{1/3},

    .. math::

        \theta = T \left[ 1 - \frac{T (C_2 + T (C_4 + T C_6))}
        {1 + T (C_3 + T (C_5 + T C_7))} \right]^{-1},

    in cm^3/s, with the constants :math:`B_G`, :math:`m_r c^2` and :math:`C_1` to
    :math:`C_7` of the deuterium-tritium reaction.

    References
    ----------
    .. [1] H.-S. Bosch and G. M. Hale, "Improved formulas for fusion cross-sections
       and thermal reactivities", Nucl. Fusion 32, 611 (1992),
       DOI 10.1088/0029-5515/32/4/I07, Eqs. (12) to (14) and Table VII.

    Examples
    --------
    The reactivity at 10 keV:

    >>> import bforge
    >>> float(bforge.deuterium_tritium_reactivity(10 * bforge.KEV))
    1.1362e-22
    """
    temperature = jnp.asarray(ion_temperature, dtype=jnp.float64) / KEV
    # A plasma too cold to react, an unphysical one, or one of infinite temperature, is
    # given a harmless stand-in for the fit, so that neither the value nor any derivative
    # overflows.
    is_finite = jnp.isfinite(temperature)
    is_reacting = (temperature > _UNDERFLOW_TEMPERATURE) & is_finite
    safe_temperature = jnp.where(is_reacting, temperature, 1.0)
    first, second, third, fourth, fifth, sixth, seventh = _FIT_COEFFICIENTS
    correction = (
        safe_temperature
        * (second + safe_temperature * (fourth + safe_temperature * sixth))
        / (
            1.0
            + safe_temperature * (third + safe_temperature * (fifth + safe_temperature * seventh))
        )
    )
    theta = safe_temperature / (1.0 - correction)
    xi = (_GAMOW_CONSTANT**2 / (4.0 * theta)) ** (1.0 / 3.0)
    reactivity = (
        _CUBIC_CENTIMETRE
        * first
        * theta
        * jnp.sqrt(xi / (_REDUCED_MASS_ENERGY * safe_temperature**3))
        * jnp.exp(-3.0 * xi)
    )
    cold_or_unphysical_reactivity = jnp.where((temperature >= 0.0) & is_finite, 0.0, jnp.nan)
    return jnp.where(is_reacting, reactivity, cold_or_unphysical_reactivity)


def fusion_power(
    plasma_volume: ArrayLike,
    core_deuterium_density: ArrayLike,
    core_tritium_density: ArrayLike,
    core_ion_temperature: ArrayLike,
    density_peaking: ArrayLike,
    temperature_peaking: ArrayLike,
) -> Array:
    r"""Fusion power of a deuterium-tritium plasma with peaked profiles.

    Parameters
    ----------
    plasma_volume : ArrayLike
        Volume of the plasma, in m^3.
    core_deuterium_density : ArrayLike
        Deuterium density on the magnetic axis, in m^-3.
    core_tritium_density : ArrayLike
        Tritium density on the magnetic axis, in m^-3.
    core_ion_temperature : ArrayLike
        Ion temperature on the magnetic axis, as the energy :math:`k_B T`, in J. Zero
        gives zero power with a derivative of zero, which is the slope from the
        positive side. A negative value gives ``nan``.
    density_peaking : ArrayLike
        Exponent :math:`\alpha_n` of the density profile, dimensionless. Zero is a flat
        profile, and the derivative there is the slope from the positive side. A
        negative value describes a density that is infinite at the plasma edge and
        gives ``nan``.
    temperature_peaking : ArrayLike
        Exponent :math:`\alpha_T` of the temperature profile, dimensionless. Zero is a
        flat profile, and the derivative there is the slope from the positive side. A
        negative value describes a temperature that is infinite at the plasma edge and
        gives ``nan``.

    Returns
    -------
    Array
        The fusion power, alpha particles and neutrons together, in W, with the
        broadcast shape of the arguments.

    Notes
    -----
    Both fuel densities follow :math:`n(\rho) = n_0 (1 - \rho^2)^{\alpha_n}` and the
    temperature follows :math:`T(\rho) = T_0 (1 - \rho^2)^{\alpha_T}`, with
    :math:`\rho` the normalized minor radius. These are the electron profiles of
    [1]_, Eqs. (12) and (13), applied to the fuel ions, whose profiles [1]_ takes to
    be multiples of them. The volume element is :math:`dV = 2 V \rho\, d\rho`, from
    the Jacobian proportional to :math:`\rho` in Eqs. (10) and (11) of [1]_.
    The power is the reaction rate integrated over the volume, times the energy
    :math:`E` of one reaction:

    .. math::

        P = E \int n_D\, n_T\, \langle \sigma v \rangle(T)\, dV
          = E\, V\, n_{D0}\, n_{T0} \int_0^1 u^{2 \alpha_n}\,
            \langle \sigma v \rangle(T_0 u^{\alpha_T})\, du,

    with :math:`u = 1 - \rho^2`. The integral is evaluated with 64 Gauss-Legendre
    points after the substitution :math:`u = s^4`, which smooths the integrand at the
    plasma edge. For peaking exponents between 0 and 3 its relative error is below
    1e-9. The fixed points do not adapt, so the error grows for more strongly peaked
    profiles:

    - with a flat temperature and a density peaking of several hundred, the profile is
      narrower than the spacing of the points, and the error is about 1e-2 at 300;
    - with a temperature peaking of 20, it is 2e-9.

    Where a negative exponent or a negative temperature gives ``nan``, ``jax.grad``
    returns zero for every argument, so an optimizer that reads only the gradient can
    take such a point for a stationary one. Section 9.9 of ``docs/validation.md`` gives
    the points sampled.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (10) to (13).

    Examples
    --------
    A 425 m^3 plasma with 1e20 m^-3 of each fuel species and 15 keV on axis:

    >>> import bforge
    >>> power = bforge.fusion_power(425.0, 1e20, 1e20, 15 * bforge.KEV, 0.35, 1.2)
    >>> float(power) > 1e8
    True
    """
    density_exponent = jnp.asarray(density_peaking, dtype=jnp.float64)
    temperature_exponent = jnp.asarray(temperature_peaking, dtype=jnp.float64)
    volume = jnp.asarray(plasma_volume, dtype=jnp.float64)
    deuterium_density = jnp.asarray(core_deuterium_density, dtype=jnp.float64)
    tritium_density = jnp.asarray(core_tritium_density, dtype=jnp.float64)
    core_temperature = jnp.asarray(core_ion_temperature, dtype=jnp.float64)
    has_finite_profiles = is_in_profile_domain(density_exponent, temperature_exponent)
    # The power is not finite where the volume, a density or the temperature is not, and
    # a product of the volume or of a density with a reactivity that is nan would have a
    # derivative that is. A negative temperature gives nan here, and not through the
    # formula, which gives zero where the temperature peaking is large.
    power = guarded(
        _fusion_power_of_profiles,
        jnp.isfinite(volume)
        & jnp.isfinite(deuterium_density)
        & jnp.isfinite(tritium_density)
        & jnp.isfinite(core_temperature)
        & has_finite_profiles
        & (core_temperature >= 0.0),
        volume,
        deuterium_density,
        tritium_density,
        core_temperature,
        density_exponent,
        temperature_exponent,
        hold=True,
    )
    return jnp.where(has_finite_profiles & ~(core_temperature < 0.0), power, jnp.nan)


def _fusion_power_of_profiles(
    plasma_volume: Array,
    core_deuterium_density: Array,
    core_tritium_density: Array,
    core_ion_temperature: Array,
    density_exponent: Array,
    temperature_exponent: Array,
) -> Array:
    """Integrate the fusion power over profiles that are finite at the plasma edge.

    Parameters
    ----------
    plasma_volume : Array
        Volume of the plasma, in m^3.
    core_deuterium_density : Array
        Deuterium density on the magnetic axis, in m^-3.
    core_tritium_density : Array
        Tritium density on the magnetic axis, in m^-3.
    core_ion_temperature : Array
        Ion temperature on the magnetic axis, as the energy, in J, zero or positive.
    density_exponent : Array
        Exponent of the density profile, dimensionless, zero or positive.
    temperature_exponent : Array
        Exponent of the temperature profile, dimensionless, zero or positive.

    Returns
    -------
    Array
        The fusion power of `fusion_power`, in W, with the broadcast shape of the
        arguments.
    """
    reaction_rate_integral = profile_integral(
        2.0 * density_exponent,
        lambda shape: deuterium_tritium_reactivity(
            core_ion_temperature[..., None] * shape ** temperature_exponent[..., None]
        ),
    )
    return (
        DT_FUSION_ENERGY
        * plasma_volume
        * core_deuterium_density
        * core_tritium_density
        * reaction_rate_integral
    )
