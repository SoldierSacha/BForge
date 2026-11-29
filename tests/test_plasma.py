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
    # C = tau P**0.61 (Lion et al. 2025, Eq. A.8), so P = W / tau = (W / C)**(1 / 0.39):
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


def test_bremsstrahlung_at_unit_inputs_is_the_published_coefficient() -> None:
    # 5.35e-3 MW/m^3 for Z_eff = 1, n_e = 1e20 m^-3 and T_e = 1 keV.
    power = bremsstrahlung_power(1.0, 1.0e20, 1.0 * KEV, 1.0, 0.0, 0.0)

    assert_allclose(power, 5.35e3, rtol=1e-14)


def test_bremsstrahlung_agrees_with_the_nrl_formulary() -> None:
    # 2023 NRL Plasma Formulary, Eq. (30), p. 58: P = 1.69e-32 N_e T_e**0.5 sum(Z**2 N_Z)
    # W/cm^3, with T_e in eV and densities in cm^-3. For n_e = 2e20 m^-3 = 2e14 cm^-3,
    # T_e = 12 keV and Z_eff = 1.5, sum(Z**2 N_Z) = Z_eff N_e, and 1 m^3 = 1e6 cm^3.
    expected = 1.69e-32 * 2.0e14 * np.sqrt(12.0e3) * 1.5 * 2.0e14 * 1.0e6

    power = bremsstrahlung_power(1.0, 2.0e20, 12.0 * KEV, 1.5, 0.0, 0.0)

    assert_allclose(power, expected, rtol=3e-3)


def test_bremsstrahlung_of_peaked_profiles_matches_numerical_integration() -> None:
    # The emission is proportional to n_e**2 sqrt(T_e), whose profile is
    # (1 - rho**2)**(2 alpha_n + alpha_T / 2).
    density_peaking, temperature_peaking = 0.35, 1.2
    flat_power = float(bremsstrahlung_power(425.0, 2.0e20, 12.0 * KEV, 1.5, 0.0, 0.0))

    power = bremsstrahlung_power(
        425.0, 2.0e20, 12.0 * KEV, 1.5, density_peaking, temperature_peaking
    )

    assert_allclose(
        power,
        flat_power * profile_average(2.0 * density_peaking + 0.5 * temperature_peaking),
        rtol=1e-8,
    )


def test_bremsstrahlung_scales_with_volume_charge_and_density() -> None:
    reference = float(bremsstrahlung_power(425.0, 2.0e20, 12.0 * KEV, 1.5, 0.35, 1.2))

    assert_allclose(
        bremsstrahlung_power(850.0, 2.0e20, 12.0 * KEV, 1.5, 0.35, 1.2), 2.0 * reference, rtol=1e-13
    )
    assert_allclose(
        bremsstrahlung_power(425.0, 2.0e20, 12.0 * KEV, 3.0, 0.35, 1.2), 2.0 * reference, rtol=1e-13
    )
    assert_allclose(
        bremsstrahlung_power(425.0, 6.0e20, 12.0 * KEV, 1.5, 0.35, 1.2), 9.0 * reference, rtol=1e-13
    )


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
        5.35e3 * 1.0e20 * 1.0e-30,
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
