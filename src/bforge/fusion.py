"""Fusion reactivity and fusion power of a deuterium-tritium plasma."""

import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import ArrayLike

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

# Gauss-Legendre points for the volume integral in `fusion_power`.
_QUADRATURE_ORDER = 64
_QUADRATURE_NODES, _QUADRATURE_WEIGHTS = np.polynomial.legendre.leggauss(_QUADRATURE_ORDER)


def deuterium_tritium_reactivity(ion_temperature: ArrayLike) -> Array:
    r"""Reactivity of the deuterium-tritium fusion reaction in a thermal plasma.

    The reactivity :math:`\langle \sigma v \rangle` is the fusion cross-section times
    the relative speed, averaged over Maxwellian distributions of both species. The
    reaction rate per unit volume is :math:`n_D n_T \langle \sigma v \rangle`.

    Parameters
    ----------
    ion_temperature : ArrayLike
        Ion temperature as the energy :math:`k_B T`, in J. Zero gives zero and a
        negative value gives ``nan``. The fit is valid from 0.2 keV to 100 keV and is
        extrapolated outside that range.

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
    # A cold or unphysical plasma is given a harmless stand-in for the divisions below,
    # so that the gradient at zero temperature is finite.
    is_positive = temperature > 0.0
    safe_temperature = jnp.where(is_positive, temperature, 1.0)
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
    # The factor T**-1.5 is taken into the exponent. On its own it overflows for an
    # extremely cold plasma, where the exponential makes the product zero.
    reactivity = (
        _CUBIC_CENTIMETRE
        * first
        * theta
        * jnp.sqrt(xi / _REDUCED_MASS_ENERGY)
        * jnp.exp(-3.0 * xi - 1.5 * jnp.log(safe_temperature))
    )
    cold_or_unphysical_reactivity = jnp.where(temperature == 0.0, 0.0, jnp.nan)
    return jnp.where(is_positive, reactivity, cold_or_unphysical_reactivity)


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
        gives zero power and a negative value gives ``nan``.
    density_peaking : ArrayLike
        Exponent :math:`\alpha_n` of the density profile, dimensionless. Zero is a flat
        profile and a negative value a hollow one, whose density diverges at the edge.
        With a flat temperature profile the integral then diverges for -0.5 and below,
        and the result is ``inf``.
    temperature_peaking : ArrayLike
        Exponent :math:`\alpha_T` of the temperature profile, dimensionless. Zero is a
        flat profile. A negative value makes the temperature diverge at the edge, far
        outside the range of the reactivity fit: the result is then not meaningful, and
        is ``nan`` below about -8.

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
    1e-9. The fixed points do not adapt, so the error grows outside that range:

    - with a flat temperature and a hollow density, it is 2e-4 at
      :math:`\alpha_n = -0.4` and 2e-2 at -0.45;
    - with a flat temperature and a density peaking of several hundred, the profile is
      narrower than the spacing of the points, and the error is about 1e-2 at 300;
    - with a temperature peaking of 20, it is 2e-9.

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
    density_exponent = 2.0 * jnp.asarray(density_peaking, dtype=jnp.float64)
    temperature_exponent = jnp.asarray(temperature_peaking, dtype=jnp.float64)
    core_temperature = jnp.asarray(core_ion_temperature, dtype=jnp.float64)

    # u = s**4 with s between 0 and 1, so du = 4 s**3 ds.
    edge_coordinate = 0.5 * (_QUADRATURE_NODES + 1.0)
    edge_distance = edge_coordinate**4
    reactivity = deuterium_tritium_reactivity(
        core_temperature[..., None] * edge_distance ** temperature_exponent[..., None]
    )
    profile_integral = jnp.sum(
        0.5
        * _QUADRATURE_WEIGHTS
        * 4.0
        * edge_coordinate**3
        * edge_distance ** density_exponent[..., None]
        * reactivity,
        axis=-1,
    )
    # With a flat temperature the integrand is u**(2 alpha_n) times a constant, whose
    # integral diverges at the edge for 2 alpha_n <= -1. The fixed points cannot see that.
    diverges = (density_exponent <= -1.0) & (temperature_exponent == 0.0)
    return (
        DT_FUSION_ENERGY
        * jnp.asarray(plasma_volume, dtype=jnp.float64)
        * jnp.asarray(core_deuterium_density, dtype=jnp.float64)
        * jnp.asarray(core_tritium_density, dtype=jnp.float64)
        * jnp.where(diverges, jnp.inf, profile_integral)
    )
