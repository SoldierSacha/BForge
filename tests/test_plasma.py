"""Tests of confinement, operating limits, stored energy and radiation of a plasma.

None of the invariants CLAUDE.md lists for fields applies here: these are scalar
properties of a plasma, with no divergence, no coil current and no far-field limit.
Their place is taken by the published prefactor and exponents of each scaling, and by
numerical integration of each profile integral.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from bforge import (
    KEV,
    MU_0,
    auxiliary_heating_power,
    bremsstrahlung_power,
    iss04_confinement_time,
    iss04_loss_power,
    line_averaged_density,
    plasma_beta,
    sudo_density_limit,
    thermal_energy,
)

MEGAWATT = 1.0e6

# A reactor-like stellarator plasma: minor radius, major radius, heating power, line
# averaged density, field strength, rotational transform, confinement enhancement.
CONFINEMENT_ARGUMENTS = (1.3, 12.74, 345.6e6, 3.574e20, 9.0, 0.9, 1.0)
CONFINEMENT_EXPONENTS = (2.28, 0.64, -0.61, 0.54, 0.84, 0.41, 1.0)

# jax.jacfwd or jax.jacrev: the derivatives with respect to several arguments at once.
Differentiate = Callable[..., Callable[..., tuple[jax.Array, ...]]]


def logarithmic_derivatives(
    scaling: Callable[..., jax.Array], arguments: tuple[float, ...]
) -> np.ndarray:
    """Return d(log f)/d(log x_i) of a scaling law at a point, by automatic differentiation."""

    def log_value(log_arguments: jax.Array) -> jax.Array:
        return jnp.log(scaling(*jnp.exp(log_arguments)))

    return np.asarray(jax.grad(log_value)(jnp.log(jnp.asarray(arguments))))


def profile_average(exponent: float) -> float:
    """Integral from 0 to 1 of (1 - x)**exponent dx, by the midpoint rule on 400000 points.

    With x = rho**2 this is the volume average of (1 - rho**2)**exponent, because
    dV = 2 V rho drho = V dx.
    """
    midpoints = (np.arange(400000) + 0.5) / 400000
    return float(np.mean((1.0 - midpoints) ** exponent))


@pytest.mark.parametrize(
    ("density_peaking", "expected_ratio"),
    [(0.0, 1.0), (0.5, np.pi / 4.0), (1.0, 2.0 / 3.0), (2.0, 8.0 / 15.0)],
)
def test_line_average_of_simple_profiles(density_peaking: float, expected_ratio: float) -> None:
    # The line average along a chord through the axis is the integral from 0 to 1 of
    # (1 - rho**2)**alpha drho: 1 for a flat profile, pi/4 for a semicircle
    # (alpha = 1/2), 2/3 for a parabola and 8/15 for a squared parabola.
    assert_allclose(
        line_averaged_density(2.0e20, density_peaking), 2.0e20 * expected_ratio, rtol=1e-13
    )


def test_line_average_matches_numerical_integration() -> None:
    chord_positions = (np.arange(400000) + 0.5) / 400000
    expected = 2.0e20 * float(np.mean((1.0 - chord_positions**2) ** 0.35))

    assert_allclose(line_averaged_density(2.0e20, 0.35), expected, rtol=1e-7)


@pytest.mark.parametrize("density_peaking", [1.0e6, 1.0e12, 1.0e20, 1.0e30])
def test_line_average_of_an_extremely_peaked_profile(density_peaking: float) -> None:
    # For a large exponent the ratio of gamma functions has the Stirling expansion
    # Gamma(a + 1) / Gamma(a + 3/2) = a**-0.5 (1 - 3 / (8 a) + O(a**-2)), so the line
    # average tends to n_0 sqrt(pi / a) / 2. The two gamma functions are nearly equal
    # there, and their ratio must not be formed by subtracting their logarithms.
    expected = 0.5 * np.sqrt(np.pi / density_peaking) * (1.0 - 0.375 / density_peaking)

    assert_allclose(line_averaged_density(1.0, density_peaking), expected, rtol=1e-9)


def test_confinement_time_at_unit_inputs_is_the_published_prefactor() -> None:
    # ISS04: tau = 0.134 a**2.28 R**0.64 P**-0.61 n**0.54 B**0.84 iota**0.41 s, with a
    # and R in m, P in MW, n in 1e19 m^-3 and B in T.
    confinement_time = iss04_confinement_time(1.0, 1.0, MEGAWATT, 1.0e19, 1.0, 1.0, 1.0)

    assert_allclose(confinement_time, 0.134, rtol=1e-14)


def test_confinement_time_has_the_published_exponents() -> None:
    exponents = logarithmic_derivatives(iss04_confinement_time, CONFINEMENT_ARGUMENTS)

    assert_allclose(exponents, CONFINEMENT_EXPONENTS, rtol=1e-12)


def test_confinement_prefactor_with_density_in_units_of_1e20() -> None:
    # Hegna et al., J. Plasma Phys. 91, E76 (2025), Eq. (2.2) prints the same scaling
    # with the density in 1e20 m^-3 and the prefactor 0.465.
    confinement_time = iss04_confinement_time(1.0, 1.0, MEGAWATT, 1.0e20, 1.0, 1.0, 1.0)

    assert_allclose(confinement_time, 0.465, rtol=2e-3)


def test_confinement_time_of_a_published_design_point() -> None:
    # The Stellaris design point A (Lion et al., Fusion Eng. Des. 214, 114868 (2025),
    # Tables 2, 3 and 5): a = 1.3 m, R = 12.74 m, B = 9 T, thermal energy 504.65 MJ and
    # confinement time 1.46 s, so a loss power of 345.6 MW, with no enhancement over
    # ISS04. Two inputs are not published and are assumed here: a rotational transform
    # of 0.9 at two-thirds radius (0.86 on axis, 0.98 at the edge), and a line averaged
    # density of 1.1275 times the published volume average of 3.17e20 m^-3, which is
    # the ratio for a density peaking of 0.35 (line average 0.83519 n_0 against volume
    # average n_0 / 1.35). The tolerance of 5% reflects those two assumptions.
    confinement_time = iss04_confinement_time(*CONFINEMENT_ARGUMENTS)
    loss_power = iss04_loss_power(504.65e6, *CONFINEMENT_ARGUMENTS[:2], *CONFINEMENT_ARGUMENTS[3:])

    assert_allclose(confinement_time, 1.46, rtol=5e-2)
    assert_allclose(loss_power, 504.65e6 / 1.46, rtol=1.3e-1)


def test_loss_power_is_consistent_with_the_confinement_time() -> None:
    # In steady state the power lost by transport is P = W / tau(P).
    thermal = 504.65e6
    geometry, plasma = CONFINEMENT_ARGUMENTS[:2], CONFINEMENT_ARGUMENTS[3:]

    loss_power = float(iss04_loss_power(thermal, *geometry, *plasma))

    confinement_time = float(iss04_confinement_time(*geometry, loss_power, *plasma))
    assert_allclose(loss_power * confinement_time, thermal, rtol=1e-13)


def test_loss_power_has_the_exponents_of_the_closed_form() -> None:
    # Substituting P = W / tau into the scaling gives tau = C**2.56 W**-1.56 with
    # C = tau P**0.61 (Lion et al. 2025, Eq. A.7), so P = W / tau = (W / C)**(1 / 0.39):
    # every exponent of the scaling is divided by -0.39, and that of W is 1 / 0.39.
    arguments = (504.65e6, *CONFINEMENT_ARGUMENTS[:2], *CONFINEMENT_ARGUMENTS[3:])

    exponents = logarithmic_derivatives(iss04_loss_power, arguments)

    expected = np.array([1.0, -2.28, -0.64, -0.54, -0.84, -0.41, -1.0]) / 0.39
    assert_allclose(exponents, expected, rtol=1e-12)


def test_density_limit_at_unit_inputs_is_the_published_prefactor() -> None:
    # Sudo: n = 0.25e20 sqrt(P B / (R a**2)) m^-3, with P in MW, B in T, R and a in m.
    assert_allclose(sudo_density_limit(MEGAWATT, 1.0, 1.0, 1.0), 0.25e20, rtol=1e-14)


def test_density_limit_has_the_published_exponents() -> None:
    exponents = logarithmic_derivatives(sudo_density_limit, (345.6e6, 9.0, 12.74, 1.3))

    assert_allclose(exponents, [0.5, 0.5, -0.5, -1.0], rtol=1e-12)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
@pytest.mark.parametrize("zero_argument", [0, 1, 3, 4, 5])
def test_confinement_time_of_zero_has_derivatives_of_zero(
    differentiate: Differentiate, zero_argument: int
) -> None:
    # A positive power of zero is zero, so the time is zero where the minor radius, the
    # major radius, the density, the field strength or the transform is, whatever the
    # other arguments are, and its slope with respect to each of them is zero. With
    # respect to the quantity that is zero the slope is that of x**p at zero: zero for
    # the minor radius, with p = 2.28, and infinite for the others, with p below 1, for
    # which the derivative is returned as zero.
    arguments = list(CONFINEMENT_ARGUMENTS)
    arguments[zero_argument] = 0.0

    derivatives = differentiate(iss04_confinement_time, argnums=tuple(range(7)))(*arguments)

    assert float(iss04_confinement_time(*arguments)) == 0.0
    assert_allclose(np.asarray(derivatives), 0.0, atol=0.0)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_loss_power_without_energy_is_zero_with_derivatives_of_zero(
    differentiate: Differentiate,
) -> None:
    # P = (W / C)**(1 / 0.39) is zero for W = 0 whatever C is, and its slope with respect
    # to W, (W / C)**(0.61 / 0.39) / (0.39 C), is zero there as well.
    arguments = (0.0, *CONFINEMENT_ARGUMENTS[:2], *CONFINEMENT_ARGUMENTS[3:])

    derivatives = differentiate(iss04_loss_power, argnums=tuple(range(7)))(*arguments)

    assert float(iss04_loss_power(*arguments)) == 0.0
    assert_allclose(np.asarray(derivatives), 0.0, atol=0.0)


@pytest.mark.parametrize("zero_argument", [1, 2, 3, 4, 5, 6])
def test_loss_power_is_infinite_where_nothing_is_confined(zero_argument: int) -> None:
    # The confinement time at any power is zero where a length, the density, the field
    # strength, the transform or the enhancement is, and P = W / tau has no finite value.
    arguments = [504.65e6, *CONFINEMENT_ARGUMENTS[:2], *CONFINEMENT_ARGUMENTS[3:]]
    arguments[zero_argument] = 0.0

    assert float(iss04_loss_power(*arguments)) == np.inf


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
@pytest.mark.parametrize("arguments", [(0.0, 9.0, 12.74, 1.3), (345.6e6, 0.0, 12.74, 1.3)])
def test_density_limit_without_power_or_field_is_zero_with_derivatives_of_zero(
    differentiate: Differentiate, arguments: tuple[float, ...]
) -> None:
    # The limit is zero without power and without field, whatever the other arguments
    # are, so its slope with respect to each of them is zero. With respect to the one
    # that is zero the slope of the square root is infinite, and the derivative is
    # returned as zero.
    derivatives = differentiate(sudo_density_limit, argnums=(0, 1, 2, 3))(*arguments)

    assert float(sudo_density_limit(*arguments)) == 0.0
    assert_allclose(np.asarray(derivatives), 0.0, atol=0.0)


# Each scaling with a point inside its domain and the power of each argument that it is
# proportional to there, and with them every argument of it in turn.
LOSS_ARGUMENTS = (504.65e6, *CONFINEMENT_ARGUMENTS[:2], *CONFINEMENT_ARGUMENTS[3:])
LOSS_EXPONENTS = tuple(np.array([1.0, -2.28, -0.64, -0.54, -0.84, -0.41, -1.0]) / 0.39)
SCALINGS = [
    (iss04_confinement_time, CONFINEMENT_ARGUMENTS, CONFINEMENT_EXPONENTS),
    (iss04_loss_power, LOSS_ARGUMENTS, LOSS_EXPONENTS),
    (sudo_density_limit, (345.6e6, 9.0, 12.74, 1.3), (0.5, 0.5, -0.5, -1.0)),
]
ARGUMENTS_OF_SCALINGS = [
    (scaling, arguments, exponents, index)
    for scaling, arguments, exponents in SCALINGS
    for index in range(len(arguments))
]


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
@pytest.mark.parametrize(
    ("scaling", "arguments", "exponents", "edge_argument"), ARGUMENTS_OF_SCALINGS
)
def test_an_argument_at_zero_or_below_leaves_the_derivatives_of_the_other_entries(
    differentiate: Differentiate,
    scaling: Callable[..., jax.Array],
    arguments: tuple[float, ...],
    exponents: tuple[float, ...],
    edge_argument: int,
) -> None:
    # A result proportional to x**p has the derivative p times itself over x. One
    # argument is an array with an entry of zero and a negative one between two inside
    # the domain, and its entries share the other arguments. Reverse mode passes a zero
    # back through the two entries outside, and forward mode the zero rate of every
    # argument that is held, and neither may spoil the derivatives of the two entries
    # inside with respect to an argument that they share.
    point: list[float | np.ndarray] = list(arguments)
    point[edge_argument] = arguments[edge_argument] * np.array([1.0, 0.0, -1.0, 1.1])
    values = np.asarray(scaling(*point))

    derivatives = differentiate(scaling, argnums=tuple(range(len(point))))(*point)

    for shared_argument, exponent in enumerate(exponents):
        if shared_argument != edge_argument:
            assert_allclose(
                np.asarray(derivatives[shared_argument])[[0, 3]],
                exponent * values[[0, 3]] / arguments[shared_argument],
                rtol=1e-12,
            )


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_two_negative_arguments_give_the_value_and_the_slope_of_the_formula(
    differentiate: Differentiate,
) -> None:
    # The loss power depends on the energy over the enhancement, and the density limit
    # on the power times the field strength, so reversing the sign of both leaves each
    # result as it is. It is proportional to W**(1 / 0.39) and to sqrt(P), so the
    # derivative with respect to the energy and to the power is the result over them
    # times that exponent, with the sign of the argument. The docstrings say that such a
    # result has no meaning. It is finite, and no guard may put a zero in its place.
    loss_power = float(iss04_loss_power(*LOSS_ARGUMENTS))
    density_limit = float(sudo_density_limit(345.6e6, 9.0, 12.74, 1.3))
    reversed_loss_arguments = (-LOSS_ARGUMENTS[0], *LOSS_ARGUMENTS[1:6], -LOSS_ARGUMENTS[6])

    loss_slope = differentiate(iss04_loss_power, argnums=tuple(range(7)))(*reversed_loss_arguments)[
        0
    ]
    limit_slope = differentiate(sudo_density_limit, argnums=(0, 1, 2, 3))(
        -345.6e6, -9.0, 12.74, 1.3
    )[0]

    assert_allclose(iss04_loss_power(*reversed_loss_arguments), loss_power, rtol=1e-14)
    assert_allclose(sudo_density_limit(-345.6e6, -9.0, 12.74, 1.3), density_limit, rtol=1e-14)
    assert_allclose(loss_slope, loss_power / (0.39 * -LOSS_ARGUMENTS[0]), rtol=1e-13)
    assert_allclose(limit_slope, 0.5 * density_limit / -345.6e6, rtol=1e-13)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_a_plasma_without_volume_or_field_leaves_the_derivatives_of_beta_elsewhere(
    differentiate: Differentiate,
) -> None:
    # Beta is proportional to the thermal energy, which the entries share, so its
    # derivative with respect to it is beta over the energy. It is inf without a volume
    # and without a field.
    volumes = np.array([425.0, 0.0, 425.0, 1400.0])
    field_strengths = np.array([9.0, 9.0, 0.0, 5.5])
    beta = np.asarray(plasma_beta(5.0e8, volumes, field_strengths))

    derivatives = np.asarray(
        differentiate(plasma_beta, argnums=(0, 1, 2))(5.0e8, volumes, field_strengths)[0]
    )

    assert np.all(beta[1:3] == np.inf)
    assert_allclose(derivatives[[0, 3]], beta[[0, 3]] / 5.0e8, rtol=1e-13)


def test_thermal_energy_of_flat_profiles() -> None:
    # W = (3/2) (n_e T_e + n_i T_i) V for uniform density and temperature.
    expected = 1.5 * (2.0e20 * 12.0 * KEV + 1.8e20 * 11.0 * KEV) * 425.0

    energy = thermal_energy(425.0, 2.0e20, 1.8e20, 12.0 * KEV, 11.0 * KEV, 0.0, 0.0)

    assert_allclose(energy, expected, rtol=1e-14)


def test_thermal_energy_of_peaked_profiles_matches_numerical_integration() -> None:
    # The pressure profile is (1 - rho**2)**(alpha_n + alpha_T), whose volume average is
    # computed here by the midpoint rule.
    density_peaking, temperature_peaking = 0.35, 1.2
    flat_energy = 1.5 * (2.0e20 * 12.0 * KEV + 1.8e20 * 11.0 * KEV) * 425.0

    energy = thermal_energy(
        425.0, 2.0e20, 1.8e20, 12.0 * KEV, 11.0 * KEV, density_peaking, temperature_peaking
    )

    assert_allclose(
        energy, flat_energy * profile_average(density_peaking + temperature_peaking), rtol=1e-8
    )


def test_beta_is_the_ratio_of_plasma_pressure_to_magnetic_pressure() -> None:
    # beta = <p> / (B**2 / (2 MU_0)), and the average pressure of a plasma of thermal
    # energy W in a volume V is 2 W / (3 V). A plasma of 1e20 m^-3 electrons and as many
    # ions at 10 keV in 5 T has p = 2 n T = 3.2e5 Pa and beta = 3.22%.
    density, temperature, volume, field_strength = 1.0e20, 10.0 * KEV, 100.0, 5.0
    energy = float(thermal_energy(volume, density, density, temperature, temperature, 0.0, 0.0))
    pressure = 2.0 * density * temperature

    beta = plasma_beta(energy, volume, field_strength)

    assert_allclose(beta, pressure / (field_strength**2 / (2.0 * MU_0)), rtol=1e-14)
    assert_allclose(beta, 0.0322, rtol=2e-3)


# The rest energy of the electron, m_e c**2, in keV, from the CODATA 2022 mass of the
# electron, 9.1093837139e-31 kg (Mohr et al., Rev. Mod. Phys. 97, 025002 (2025),
# DOI 10.1103/RevModPhys.97.025002), and the exact speed of light and elementary charge:
# 510.99895 keV, of which the 511 keV of Stott (2005), Eq. (14), is the rounding.
ELECTRON_REST_ENERGY_IN_KEV = 9.1093837139e-31 * 299792458.0**2 / 1.602176634e-16


def stott_relativistic_factor(temperature_in_kev: float, effective_charge: float) -> float:
    """Stott (2005), Eq. (14): X_rel = (1 + 2 T / T_m)(1 + (2 / Z)(1 - 1 / (1 + T / T_m)))."""
    ratio = temperature_in_kev / ELECTRON_REST_ENERGY_IN_KEV
    return (1.0 + 2.0 * ratio) * (1.0 + (2.0 / effective_charge) * (1.0 - 1.0 / (1.0 + ratio)))


def stott_bremsstrahlung_power(
    plasma_volume: float,
    core_electron_density: float,
    core_temperature_in_kev: float,
    effective_charge: float,
    density_peaking: float,
    temperature_peaking: float,
) -> float:
    """Stott (2005), Eqs. (13) and (14), integrated with scipy over the volume.

    The local emission is 5.35e3 W/m^3 * Z_eff * (n_e / 1e20 m^-3)**2 * sqrt(T_e / keV)
    * X_rel(T_e), with n_e = n_0 (1 - rho**2)**alpha_n, T_e = T_0 (1 - rho**2)**alpha_T
    and dV = 2 V rho drho.
    """

    def emission(normalized_radius: float) -> float:
        shape = 1.0 - normalized_radius**2
        temperature = core_temperature_in_kev * shape**temperature_peaking
        return float(
            2.0
            * normalized_radius
            * shape ** (2.0 * density_peaking)
            * np.sqrt(temperature)
            * stott_relativistic_factor(temperature, effective_charge)
        )

    integral, _ = quad(emission, 0.0, 1.0, epsabs=0.0, epsrel=1e-13, limit=200)
    return (
        5.35e3 * effective_charge * (core_electron_density / 1.0e20) ** 2 * plasma_volume * integral
    )


def test_bremsstrahlung_of_a_uniform_plasma_is_the_relativistic_equation_of_stott() -> None:
    # Stott (2005), Eqs. (13) and (14), at 1 keV with Z_eff = 1 and at 12 keV with
    # Z_eff = 1.5: 5.35e-3 MW/m^3 at 1e20 m^-3, times sqrt(T_e) and X_rel(T_e).
    unit_power = bremsstrahlung_power(1.0, 1.0e20, 1.0 * KEV, 1.0, 0.0, 0.0)
    hot_power = bremsstrahlung_power(1.0, 2.0e20, 12.0 * KEV, 1.5, 0.0, 0.0)

    assert_allclose(unit_power, 5.35e3 * stott_relativistic_factor(1.0, 1.0), rtol=1e-13)
    assert_allclose(
        hot_power,
        5.35e3 * 1.5 * 4.0 * np.sqrt(12.0) * stott_relativistic_factor(12.0, 1.5),
        rtol=1e-13,
    )


def test_bremsstrahlung_at_a_low_temperature_is_the_non_relativistic_coefficient() -> None:
    # At 10 eV the relativistic factor of Stott (2005), Eq. (14), is 1 + 8e-5 with
    # Z_eff = 1, so the result is 5.35e-3 MW/m^3 times sqrt(0.01 keV) within 1e-4.
    power = bremsstrahlung_power(1.0, 1.0e20, 0.01 * KEV, 1.0, 0.0, 0.0)

    assert_allclose(power, 5.35e3 * np.sqrt(0.01), rtol=1e-4)


def test_bremsstrahlung_agrees_with_the_nrl_formulary() -> None:
    # 2023 NRL Plasma Formulary, Eq. (30), p. 58: P = 1.69e-32 N_e T_e**0.5 sum(Z**2 N_Z)
    # W/cm^3, with T_e in eV and densities in cm^-3. For n_e = 2e20 m^-3 = 2e14 cm^-3,
    # T_e = 12 keV and Z_eff = 1.5, sum(Z**2 N_Z) = Z_eff N_e, and 1 m^3 = 1e6 cm^3. The
    # formulary has no relativistic factor, so the result is divided by that of Stott
    # (2005), Eq. (14), before the comparison.
    expected = 1.69e-32 * 2.0e14 * np.sqrt(12.0e3) * 1.5 * 2.0e14 * 1.0e6

    power = bremsstrahlung_power(1.0, 2.0e20, 12.0 * KEV, 1.5, 0.0, 0.0)

    assert_allclose(power / stott_relativistic_factor(12.0, 1.5), expected, rtol=3e-3)


@pytest.mark.parametrize(
    ("core_temperature_in_kev", "printed_profile_factor"), [(70.0, 0.37), (100.0, 0.36)]
)
def test_bremsstrahlung_reproduces_the_profile_factors_of_stott(
    core_temperature_in_kev: float, printed_profile_factor: float
) -> None:
    # Stott (2005), Table 1, p. 1310: K_b = 0.37 and 0.36 at central temperatures of 70
    # and 100 keV, for Z_eff = 2, n = n_0 (1 - rho**2)**0.5 and T = T_0 (1 - rho**2). In
    # his Eq. (13) the volume average is 5.35e-3 Z_eff n_0**2 sqrt(T_0) K_b X_rel(T_0),
    # so K_b is the result over that product with K_b = 1. The table prints two figures.
    power = float(bremsstrahlung_power(1.0, 1.0e20, core_temperature_in_kev * KEV, 2.0, 0.5, 1.0))

    profile_factor = power / (
        5.35e3
        * 2.0
        * np.sqrt(core_temperature_in_kev)
        * stott_relativistic_factor(core_temperature_in_kev, 2.0)
    )

    assert_allclose(profile_factor, printed_profile_factor, rtol=0.0, atol=0.005)


def test_relativistic_factor_raises_the_bremsstrahlung_by_about_30_percent_at_70_kev() -> None:
    # Stott (2005), p. 1313: the factor "increases the volume-average bremsstrahlung
    # loss by about 30% for T_e = 70 keV (typically for Z_eff = 2)", with the profiles
    # of his Table 1. Without the factor the volume average is the central value over
    # 1 + 2 alpha_n + alpha_T / 2 = 2.5. "About" is taken as within one point.
    power = float(bremsstrahlung_power(1.0, 1.0e20, 70.0 * KEV, 2.0, 0.5, 1.0))

    increase = power / (5.35e3 * 2.0 * np.sqrt(70.0) / 2.5) - 1.0

    assert_allclose(increase, 0.30, rtol=0.0, atol=0.01)


@pytest.mark.parametrize(
    ("density_peaking", "temperature_peaking"),
    [(0.35, 1.2), (0.0, 3.0), (3.0, 0.5), (1.5, 2.0), (0.0, 0.0)],
)
def test_bremsstrahlung_of_peaked_profiles_matches_numerical_integration(
    density_peaking: float, temperature_peaking: float
) -> None:
    # Eqs. (13) and (14) of Stott (2005) with the relativistic factor at the local
    # temperature, integrated by scipy over the volume, at 15 keV on the axis.
    power = bremsstrahlung_power(
        425.0, 2.0e20, 15.0 * KEV, 1.5, density_peaking, temperature_peaking
    )

    expected = stott_bremsstrahlung_power(
        425.0, 2.0e20, 15.0, 1.5, density_peaking, temperature_peaking
    )

    assert_allclose(power, expected, rtol=1e-9)


def test_bremsstrahlung_with_a_flat_temperature_falls_with_the_density_profile() -> None:
    # With alpha_T = 0 the relativistic factor is the same everywhere, so the profile
    # enters only as the volume average of n_e**2, 1 / (1 + 2 alpha_n).
    flat = float(bremsstrahlung_power(425.0, 2.0e20, 15.0 * KEV, 1.5, 0.0, 0.0))

    peaked = bremsstrahlung_power(425.0, 2.0e20, 15.0 * KEV, 1.5, 0.35, 0.0)

    assert_allclose(peaked, flat / 1.7, rtol=1e-12)


def test_bremsstrahlung_scales_with_volume_and_density() -> None:
    reference = float(bremsstrahlung_power(425.0, 2.0e20, 12.0 * KEV, 1.5, 0.35, 1.2))

    assert_allclose(
        bremsstrahlung_power(850.0, 2.0e20, 12.0 * KEV, 1.5, 0.35, 1.2), 2.0 * reference, rtol=1e-13
    )
    assert_allclose(
        bremsstrahlung_power(425.0, 6.0e20, 12.0 * KEV, 1.5, 0.35, 1.2), 9.0 * reference, rtol=1e-13
    )


def test_bremsstrahlung_is_affine_in_the_effective_charge() -> None:
    # Z_eff X_rel = (1 + 2 tau)(Z_eff + 2 tau / (1 + tau)) with tau = T_e / (m_e c**2)
    # (Stott (2005), Eq. (14)), so equal steps in the charge give equal steps in the
    # power, and a zero charge leaves the part 2 tau (1 + 2 tau) / (1 + tau).
    powers = [
        float(bremsstrahlung_power(1.0, 1.0e20, 12.0 * KEV, charge, 0.0, 0.0))
        for charge in (0.0, 1.0, 2.0)
    ]
    ratio = 12.0 / ELECTRON_REST_ENERGY_IN_KEV

    assert_allclose(powers[2] - powers[1], powers[1] - powers[0], rtol=1e-12)
    assert_allclose(
        powers[0],
        5.35e3 * np.sqrt(12.0) * 2.0 * ratio * (1.0 + 2.0 * ratio) / (1.0 + ratio),
        rtol=1e-12,
    )


def test_bremsstrahlung_has_finite_derivatives() -> None:
    gradient = jax.grad(bremsstrahlung_power, argnums=(2, 3, 4, 5))(
        425.0, 2.0e20, 15.0 * KEV, 0.0, 0.35, 1.2
    )

    assert np.all(np.isfinite(np.asarray(gradient)))


@pytest.mark.parametrize(("density_peaking", "temperature_peaking"), [(-0.1, 1.2), (0.35, -0.1)])
def test_a_profile_that_diverges_at_the_edge_gives_nan(
    density_peaking: float, temperature_peaking: float
) -> None:
    # A negative exponent makes the density or the temperature infinite at the plasma
    # edge, which is outside the domain, as in `fusion_power`.
    energy = thermal_energy(
        425.0, 2.0e20, 1.8e20, 12.0 * KEV, 11.0 * KEV, density_peaking, temperature_peaking
    )
    radiation = bremsstrahlung_power(
        425.0, 2.0e20, 12.0 * KEV, 1.5, density_peaking, temperature_peaking
    )

    assert np.isnan(float(energy))
    assert np.isnan(float(radiation))
    assert np.isnan(float(line_averaged_density(2.0e20, -0.1)))


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
@pytest.mark.parametrize(
    ("profile_function", "arguments"),
    [
        # The exponent -1 is a pole of the beta function.
        (line_averaged_density, (2.0e20, -1.0)),
        (line_averaged_density, (2.0e20, -0.5)),
        # The exponents add up to -1, where the energy would divide by zero.
        (thermal_energy, (425.0, 2.0e20, 1.8e20, 12.0 * KEV, 11.0 * KEV, -0.5, -0.5)),
        (thermal_energy, (425.0, 2.0e20, 1.8e20, 12.0 * KEV, 11.0 * KEV, 0.35, -0.1)),
        # 2 alpha_n + alpha_T / 2 = -1, where the first term of the power would divide
        # by zero, and an exponent at which the powers of the profile are very large.
        (bremsstrahlung_power, (425.0, 2.0e20, 12.0 * KEV, 1.5, -0.5, 0.0)),
        (bremsstrahlung_power, (425.0, 2.0e20, 12.0 * KEV, 1.5, -30.0, 1.2)),
        (bremsstrahlung_power, (425.0, 2.0e20, -12.0 * KEV, 1.5, 0.35, 1.2)),
    ],
)
def test_derivatives_of_a_profile_function_where_it_is_nan_are_zero(
    differentiate: Differentiate,
    profile_function: Callable[..., jax.Array],
    arguments: tuple[float, ...],
) -> None:
    # The docstrings state it: an optimizer that reads only the gradient can take such a
    # point for a stationary one.
    derivatives = differentiate(profile_function, argnums=tuple(range(len(arguments))))(*arguments)

    assert np.isnan(float(profile_function(*arguments)))
    assert_allclose(np.asarray(derivatives), 0.0, atol=0.0)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_bremsstrahlung_without_temperature_is_zero_with_derivatives_of_zero(
    differentiate: Differentiate,
) -> None:
    # The emission is proportional to sqrt(T_e) (Stott (2005), Eq. (13)), so a plasma
    # without temperature radiates nothing whatever its other properties are, and the
    # slope with respect to each of them is zero. The slope of the root with respect to
    # the temperature is infinite at zero, and the derivative is returned as zero.
    arguments = (425.0, 2.0e20, 0.0, 1.5, 0.35, 1.2)

    derivatives = differentiate(bremsstrahlung_power, argnums=tuple(range(6)))(*arguments)

    assert float(bremsstrahlung_power(*arguments)) == 0.0
    assert_allclose(np.asarray(derivatives), 0.0, atol=0.0)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_a_temperature_outside_the_domain_leaves_the_derivatives_of_the_other_entries(
    differentiate: Differentiate,
) -> None:
    # The radiated power is proportional to the volume, which the entries share, so its
    # derivative with respect to it is the power over the volume. The entry without
    # temperature radiates nothing, and those with a negative and with an infinite
    # temperature are nan.
    temperatures = np.array([12.0, 0.0, -1.0, np.inf, 15.0]) * KEV
    arguments = (425.0, 2.0e20, temperatures, 1.5, 0.35, 1.2)
    power = np.asarray(bremsstrahlung_power(*arguments))

    derivatives = np.asarray(
        differentiate(bremsstrahlung_power, argnums=tuple(range(6)))(*arguments)[0]
    )

    assert power[1] == 0.0
    assert np.all(np.isnan(power[2:4]))
    assert_allclose(derivatives[[0, 4]], power[[0, 4]] / 425.0, rtol=1e-13)
    assert_allclose(derivatives[1:4], 0.0, atol=0.0)


def test_derivatives_at_flat_profiles_are_the_slopes_towards_peaked_ones() -> None:
    # Zero is the edge of the domain of an exponent. The thermal energy is proportional
    # to 1 / (1 + alpha_n + alpha_T), so its slope with respect to either exponent at
    # flat profiles is minus the energy. The line average is n_0 times the integral
    # from 0 to 1 of (1 - rho**2)**alpha drho, whose slope at alpha = 0 is the integral
    # of ln(1 - rho**2), which is 2 ln 2 - 2.
    plasma = (425.0, 2.0e20, 1.8e20, 12.0 * KEV, 11.0 * KEV)
    flat_energy = 1.5 * (2.0e20 * 12.0 * KEV + 1.8e20 * 11.0 * KEV) * 425.0

    energy_slopes = jax.grad(thermal_energy, argnums=(5, 6))(*plasma, 0.0, 0.0)
    line_average_slope = jax.grad(line_averaged_density, argnums=1)(2.0e20, 0.0)

    assert_allclose(np.asarray(energy_slopes), -flat_energy, rtol=1e-14)
    assert_allclose(line_average_slope, 2.0e20 * (2.0 * np.log(2.0) - 2.0), rtol=1e-13)


def test_extreme_inputs_do_not_overflow() -> None:
    # Each quantity at the largest and smallest supported sizes, against its scaling
    # from a moderate case.
    assert_allclose(
        iss04_confinement_time(1.0e30, 1.0, MEGAWATT, 1.0e19, 1.0, 1.0, 1.0),
        0.134 * 1.0e30**2.28,
        rtol=1e-12,
    )
    assert_allclose(
        iss04_confinement_time(1.0e-30, 1.0, MEGAWATT, 1.0e19, 1.0, 1.0, 1.0),
        0.134 * 1.0e-30**2.28,
        rtol=1e-12,
    )
    assert_allclose(sudo_density_limit(1.0e30, 1.0e30, 1.0e-30, 1.0), 0.25e20 * 1.0e42, rtol=1e-12)
    assert_allclose(
        thermal_energy(1.0e30, 1.0e30, 1.0e30, 1.0e-30, 1.0e-30, 0.0, 0.0), 3.0e30, rtol=1e-12
    )
    assert_allclose(
        bremsstrahlung_power(1.0e-30, 1.0e30, KEV, 1.0, 0.0, 0.0),
        5.35e3 * stott_relativistic_factor(1.0, 1.0) * 1.0e20 * 1.0e-30,
        rtol=1e-12,
    )
    assert_allclose(plasma_beta(1.0e-30, 1.0e30, 1.0e-30), 4.0 * MU_0 / 3.0, rtol=1e-12)
    assert_allclose(line_averaged_density(1.0e30, 0.0), 1.0e30, rtol=1e-12)
    assert_allclose(line_averaged_density(1.0e-30, 1.0), 1.0e-30 * 2.0 / 3.0, rtol=1e-12)
    # P = (W / C)**(1 / 0.39) in MW, with W in MJ and C = 0.134 s at unit inputs.
    assert_allclose(
        iss04_loss_power(1.0e30, 1.0, 1.0, 1.0e19, 1.0, 1.0, 1.0),
        MEGAWATT * (1.0e24 / 0.134) ** (1.0 / 0.39),
        rtol=1e-12,
    )
    assert_allclose(
        iss04_loss_power(1.0e-30, 1.0, 1.0, 1.0e19, 1.0, 1.0, 1.0),
        MEGAWATT * (1.0e-36 / 0.134) ** (1.0 / 0.39),
        rtol=1e-12,
    )


def test_gradients_match_finite_differences() -> None:
    def total(packed: jax.Array) -> jax.Array:
        volume, density, temperature, density_peaking, temperature_peaking, field = packed
        energy = thermal_energy(
            volume,
            density,
            0.9 * density,
            temperature,
            0.95 * temperature,
            density_peaking,
            temperature_peaking,
        )
        radiation = bremsstrahlung_power(
            volume, density, temperature, 1.5, density_peaking, temperature_peaking
        )
        line_average = line_averaged_density(density, density_peaking)
        loss = iss04_loss_power(energy, 1.3, 12.74, line_average, field, 0.9, 1.0)
        return loss + radiation + 1.0e9 * plasma_beta(energy, volume, field)

    arguments = jnp.asarray([425.0, 5.0e20, 15.0 * KEV, 0.35, 1.2, 9.0])
    gradient = np.asarray(jax.grad(total)(arguments))

    for index in range(arguments.size):
        step = 1.0e-6 * float(arguments[index])
        offset = jnp.zeros_like(arguments).at[index].set(step)
        finite_difference = (
            float(total(arguments + offset)) - float(total(arguments - offset))
        ) / (2.0 * step)
        assert_allclose(gradient[index], finite_difference, rtol=1e-6)


def test_functions_broadcast_compile_and_return_float64() -> None:
    radii = np.array([1.0, 1.3, 1.8])

    confinement_time = iss04_confinement_time(radii, 12.74, 345.6e6, 3.574e20, 9.0, 0.9, 1.0)
    compiled = jax.jit(iss04_confinement_time)(radii, 12.74, 345.6e6, 3.574e20, 9.0, 0.9, 1.0)

    assert isinstance(confinement_time, jax.Array)
    assert confinement_time.shape == (3,)
    assert confinement_time.dtype == jnp.float64
    assert_allclose(compiled, np.asarray(confinement_time), rtol=1e-13)
    for value in (
        line_averaged_density(2, 1),
        sudo_density_limit(1, 1, 1, 1),
        thermal_energy(1, 1, 1, 1, 1, 0, 0),
        plasma_beta(1, 1, 1),
        bremsstrahlung_power(1, 1, 1, 1, 0, 0),
        iss04_loss_power(1, 1, 1, 1, 1, 1, 1),
    ):
        assert value.dtype == jnp.float64


def test_heating_power_of_a_plasma_without_fusion_replaces_every_loss() -> None:
    # Lion et al., Fusion Eng. Des. 214, 114868 (2025), Eq. (A.2): the radiated and the
    # conducted power together equal the alpha heating and the auxiliary heating.
    assert_allclose(auxiliary_heating_power(3.0e8, 1.2e8, 0.0, 0.95), 4.2e8, rtol=1e-14)


def test_alpha_heating_is_a_fifth_of_the_fusion_power() -> None:
    # The Stellaris design makes 2700 MW of fusion power, of which 2160 MW is neutron
    # power (Lion et al. (2025), Table 5 and Section 2.8), which leaves 540 MW for the
    # alpha particles. That source rounds the neutron energy to four fifths of the
    # reaction energy; the fraction is 14.03 / 17.59, hence the tolerance. A plasma
    # that loses nothing is left with all of it to spare, as a negative heating power.
    surplus = auxiliary_heating_power(0.0, 0.0, 2700.0 * MEGAWATT, 1.0)

    assert_allclose(surplus, -540.0 * MEGAWATT, rtol=1.5e-2)
    assert_allclose(surplus, -2700.0 * MEGAWATT * 3.56 / 17.59, rtol=1e-3)


def test_alpha_particles_that_are_lost_must_be_replaced_by_heating() -> None:
    # Of the alpha power only the fraction that stays in the plasma heats it.
    confined = auxiliary_heating_power(3.0e8, 1.2e8, 2.0e9, 1.0)
    partly_lost = auxiliary_heating_power(3.0e8, 1.2e8, 2.0e9, 0.9)

    assert_allclose(partly_lost - confined, 0.1 * 2.0e9 * 3.56 / 17.59, rtol=1e-3)


def test_heating_power_balances_the_plasma_of_the_stellaris_design() -> None:
    # Design point A of Stellaris is ignited: its heating power is zero. It confines
    # 504.65 MJ for 1.46 s, so it conducts 345.6 MW, and 95% of its 540 MW of alpha
    # power heats it (Lion et al. (2025), Tables 4 and 5). By its Eq. (A.2) it must
    # then radiate 0.95 * 540 - 345.6 = 167.4 MW. The alpha power differs from the
    # rounded 540 MW by 1.2%, which is 6.6 MW, hence the absolute tolerance.
    heating = auxiliary_heating_power(504.65e6 / 1.46, 167.4 * MEGAWATT, 2700.0 * MEGAWATT, 0.95)

    assert_allclose(heating, 0.0, atol=7.0 * MEGAWATT)
