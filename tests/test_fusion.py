"""Tests of the deuterium-tritium reactivity, reaction energies and fusion power.

None of the invariants CLAUDE.md lists for fields applies here: these are not fields,
so there is no divergence, no coil current and no far-field limit. Their place is
taken by conservation of energy and momentum in the reaction, and by the scaling of
the fusion power with density and volume.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import (
    DT_ALPHA_ENERGY,
    DT_FUSION_ENERGY,
    DT_NEUTRON_ENERGY,
    KEV,
    deuterium_tritium_reactivity,
    fusion_power,
)

MEV = 1.0e3 * KEV

# Rest energies in MeV, CODATA 2022 (NIST, https://physics.nist.gov/cuu/Constants/):
# "alpha particle mass energy equivalent in MeV" and the same for the neutron,
# deuteron and triton.
ALPHA_REST_ENERGY = 3727.3794118 * MEV
NEUTRON_REST_ENERGY = 939.56542194 * MEV
DEUTERON_REST_ENERGY = 1875.61294500 * MEV
TRITON_REST_ENERGY = 2808.92113668 * MEV

# (ion temperature in keV, reactivity in m^3/s) from the Bosch-Hale fit as implemented
# in the published package cfspopcon 9.0.2 (`DTFusionBoschHale.calc_rate_coefficient`), as
# printed by validation/cfspopcon_reactivity.py, the script of section 16 of
# docs/validation.md. These values were not produced by bforge.
CFSPOPCON_REACTIVITIES = [
    (0.2, 1.2539776998383544e-32),
    (1.0, 6.856884249593282e-27),
    (5.0, 1.365783318486788e-23),
    (10.0, 1.1361654705836235e-22),
    (20.0, 4.330201895538216e-22),
    (50.0, 8.649084945486892e-22),
    (64.0, 8.940829587309804e-22),
    (100.0, 8.447662458665837e-22),
]

# (ion temperature in keV, reactivity in m^3/s) from the table of D-T reaction rates in
# the 2023 NRL Plasma Formulary, p. 45, which lists them in cm^3/s to two significant
# figures.
NRL_FORMULARY_REACTIVITIES = [(10.0, 1.1e-22), (20.0, 4.2e-22), (50.0, 8.7e-22), (100.0, 8.5e-22)]


def test_kev_is_the_exact_si_value() -> None:
    # The elementary charge is exactly 1.602176634e-19 C in the SI since 2019, so
    # 1 keV = 1.602176634e-16 J exactly.
    assert KEV == 1.602176634e-16


@pytest.mark.parametrize(("temperature_in_kev", "expected"), CFSPOPCON_REACTIVITIES)
def test_reactivity_matches_an_independent_implementation(
    temperature_in_kev: float, expected: float
) -> None:
    reactivity = deuterium_tritium_reactivity(temperature_in_kev * KEV)

    assert_allclose(reactivity, expected, rtol=1e-11)


@pytest.mark.parametrize(("temperature_in_kev", "expected"), NRL_FORMULARY_REACTIVITIES)
def test_reactivity_matches_tabulated_data(temperature_in_kev: float, expected: float) -> None:
    # The table rounds to two figures and predates the Bosch-Hale evaluation, so the
    # two agree to a few per cent.
    reactivity = deuterium_tritium_reactivity(temperature_in_kev * KEV)

    assert_allclose(reactivity, expected, rtol=5e-2)


def test_reactivity_rises_to_a_single_peak_near_65_kev() -> None:
    # The D-T reactivity has its maximum between 60 and 70 keV.
    temperatures = np.linspace(1.0, 100.0, 199)
    reactivity = np.asarray(deuterium_tritium_reactivity(temperatures * KEV))

    peak_index = int(np.argmax(reactivity))
    assert 60.0 < temperatures[peak_index] < 70.0
    assert np.all(np.diff(reactivity[: peak_index + 1]) > 0.0)
    assert np.all(np.diff(reactivity[peak_index:]) < 0.0)


def test_reactivity_is_zero_at_zero_temperature_and_nan_below() -> None:
    # No reactions take place in a cold plasma. A negative temperature is not physical.
    reactivity = np.asarray(
        deuterium_tritium_reactivity(jnp.asarray([0.0, -1.0 * KEV, 10.0 * KEV]))
    )

    assert reactivity[0] == 0.0
    assert np.isnan(reactivity[1])
    assert reactivity[2] > 0.0


def test_reactivity_of_an_extremely_cold_plasma_is_zero_not_nan() -> None:
    # Far below the supported range the reactivity is zero to any precision. The fit
    # contains T**-1.5, which must not overflow before the exponential takes it to zero.
    temperatures = jnp.asarray([1.0e-100, 1.0e-200, 1.0e-250]) * KEV

    assert not np.any(deuterium_tritium_reactivity(temperatures))


def test_reactivity_is_finite_at_the_edges_of_the_supported_range() -> None:
    # 1e-30 J is 6e-15 keV, where the reactivity is below the smallest float64 and
    # rounds to zero. 1e30 J is far above any plasma; the fit is extrapolated there.
    reactivity = np.asarray(deuterium_tritium_reactivity(jnp.asarray([1.0e-30, 1.0e30])))

    assert reactivity[0] == 0.0
    assert np.isfinite(reactivity[1])
    assert reactivity[1] >= 0.0


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_reactivity_of_an_infinite_temperature_is_nan_and_leaves_the_other_entries(
    differentiate: Callable[[Callable[[jax.Array], jax.Array]], Callable[[jax.Array], jax.Array]],
) -> None:
    # The fit has no value at an infinite temperature. The reactivity of one entry does
    # not depend on the temperature of another, so the derivative of the two entries
    # with a value with respect to the infinite temperature is zero, and the entry
    # without a value passes no derivative on.
    temperatures = jnp.asarray([14.0 * KEV, np.inf, 15.0 * KEV])

    jacobian = np.asarray(differentiate(deuterium_tritium_reactivity)(temperatures))

    assert np.isnan(float(deuterium_tritium_reactivity(np.inf)))
    assert np.all(np.diag(jacobian)[[0, 2]] > 0.0)
    assert_allclose(jacobian - np.diag(np.diag(jacobian)), 0.0, atol=0.0)
    assert jacobian[1, 1] == 0.0


def test_reactivity_broadcasts_and_returns_float64() -> None:
    reactivity = deuterium_tritium_reactivity(np.full((2, 3), 10.0 * KEV))

    assert isinstance(reactivity, jax.Array)
    assert reactivity.shape == (2, 3)
    assert reactivity.dtype == jnp.float64


def test_gradient_of_the_reactivity_matches_finite_differences_and_is_finite_at_zero() -> None:
    temperature = 15.0 * KEV
    step = 1.0e-6 * temperature
    finite_difference = (
        float(deuterium_tritium_reactivity(temperature + step))
        - float(deuterium_tritium_reactivity(temperature - step))
    ) / (2.0 * step)

    gradient = jax.grad(deuterium_tritium_reactivity)

    assert_allclose(gradient(jnp.asarray(temperature)), finite_difference, rtol=1e-8)
    assert float(gradient(jnp.asarray(0.0))) == 0.0


@pytest.mark.parametrize("differentiate", [jax.grad, jax.jacfwd])
@pytest.mark.parametrize("temperature_in_kev", [1.0e-250, 1.0e-200, 1.0e-100, 1.0e-10])
def test_gradient_of_the_reactivity_of_an_extremely_cold_plasma_is_zero(
    differentiate: Callable[[Callable[[jax.Array], jax.Array]], Callable[[jax.Array], jax.Array]],
    temperature_in_kev: float,
) -> None:
    # The reactivity is zero to any precision here, and so is its slope. The derivative
    # of the fit contains inverse powers of the temperature that overflow on their own,
    # in forward and in reverse mode.
    gradient = differentiate(deuterium_tritium_reactivity)(jnp.asarray(temperature_in_kev * KEV))

    assert float(gradient) == 0.0


@pytest.mark.parametrize("differentiate", [jax.grad, jax.jacfwd])
@pytest.mark.parametrize("temperature_peaking", [7.0, 20.0, 50.0])
def test_gradient_of_the_fusion_power_of_a_steep_profile_matches_finite_differences(
    differentiate: Callable[[Callable[[jax.Array], jax.Array]], Callable[[jax.Array], jax.Array]],
    temperature_peaking: float,
) -> None:
    arguments = jnp.asarray([1.0, 1.0e20, 1.0e20, 15.0 * KEV, 0.35, temperature_peaking])

    def power(packed: jax.Array) -> jax.Array:
        return fusion_power(*packed)

    gradient = np.asarray(differentiate(power)(arguments))

    for index in (3, 4, 5):
        step = 1.0e-6 * float(arguments[index])
        offset = jnp.zeros_like(arguments).at[index].set(step)
        finite_difference = (
            float(power(arguments + offset)) - float(power(arguments - offset))
        ) / (2.0 * step)
        assert_allclose(gradient[index], finite_difference, rtol=1e-6)
    assert np.all(np.isfinite(np.asarray(jax.hessian(power)(arguments))))


def test_reaction_energy_is_the_mass_defect() -> None:
    # D + T -> alpha + n releases the difference of the rest energies, 17.59 MeV.
    mass_defect = (
        DEUTERON_REST_ENERGY + TRITON_REST_ENERGY - ALPHA_REST_ENERGY - NEUTRON_REST_ENERGY
    )

    assert_allclose(DT_FUSION_ENERGY, mass_defect, rtol=1e-8)
    assert_allclose(DT_FUSION_ENERGY, 17.59 * MEV, rtol=1e-3)


def test_reaction_products_conserve_energy_and_momentum() -> None:
    # For reactants at rest the alpha particle and the neutron share the reaction energy
    # and leave with equal and opposite momenta. A particle of rest energy m c^2 and
    # kinetic energy T has p c = sqrt(T**2 + 2 T m c**2) (special relativity). These two
    # conditions fix the split without reference to the formula used to compute it.
    alpha_momentum = np.sqrt(DT_ALPHA_ENERGY**2 + 2.0 * DT_ALPHA_ENERGY * ALPHA_REST_ENERGY)
    neutron_momentum = np.sqrt(DT_NEUTRON_ENERGY**2 + 2.0 * DT_NEUTRON_ENERGY * NEUTRON_REST_ENERGY)

    assert_allclose(DT_ALPHA_ENERGY + DT_NEUTRON_ENERGY, DT_FUSION_ENERGY, rtol=1e-14)
    assert_allclose(alpha_momentum, neutron_momentum, rtol=1e-9)


def test_reaction_products_are_close_to_the_usually_quoted_energies() -> None:
    # Most papers quote 3.5 MeV and 14.1 MeV, which round a split in the ratio of the
    # mass numbers. The exact values differ from them by under 2%.
    assert_allclose(DT_ALPHA_ENERGY, 3.5 * MEV, rtol=2e-2)
    assert_allclose(DT_NEUTRON_ENERGY, 14.1 * MEV, rtol=2e-2)


def test_fusion_power_of_flat_profiles_is_the_local_rate_times_the_volume() -> None:
    # With uniform density and temperature the integral of n_D n_T <sigma v> over the
    # volume is the product of the four, times the energy per reaction.
    plasma_volume, deuterium_density, tritium_density = 425.0, 1.2e20, 0.9e20
    ion_temperature = 14.0 * KEV
    expected = (
        DT_FUSION_ENERGY
        * deuterium_density
        * tritium_density
        * float(deuterium_tritium_reactivity(ion_temperature))
        * plasma_volume
    )

    power = fusion_power(
        plasma_volume, deuterium_density, tritium_density, ion_temperature, 0.0, 0.0
    )

    assert_allclose(power, expected, rtol=1e-13)


@pytest.mark.parametrize("density_peaking", [0.35, 1.0, 2.5])
def test_fusion_power_of_a_peaked_density_and_flat_temperature(density_peaking: float) -> None:
    # With n = n_0 (1 - rho**2)**alpha for both species, a uniform temperature and
    # dV = 2 V rho drho, the volume integral of n_D n_T is
    # n_D0 n_T0 V * integral from 0 to 1 of (1 - x)**(2 alpha) dx
    # = n_D0 n_T0 V / (1 + 2 alpha), with x = rho**2.
    plasma_volume, core_density, ion_temperature = 425.0, 2.0e20, 14.0 * KEV
    flat_power = float(
        fusion_power(plasma_volume, core_density, core_density, ion_temperature, 0.0, 0.0)
    )

    power = fusion_power(
        plasma_volume, core_density, core_density, ion_temperature, density_peaking, 0.0
    )

    assert_allclose(power, flat_power / (1.0 + 2.0 * density_peaking), rtol=1e-9)


def test_fusion_power_of_peaked_profiles_matches_fine_quadrature() -> None:
    # The same integral, P = E V * integral of n_D n_T <sigma v>(T) d(rho**2), by the
    # midpoint rule on 200000 points in rho**2, independent of the quadrature in bforge.
    plasma_volume, deuterium_density, tritium_density = 425.0, 2.4e20, 2.1e20
    core_temperature, density_peaking, temperature_peaking = 15.0 * KEV, 0.35, 1.2
    radius_squared = (np.arange(200000) + 0.5) / 200000
    local_rate = (
        deuterium_density
        * tritium_density
        * (1.0 - radius_squared) ** (2.0 * density_peaking)
        * np.asarray(
            deuterium_tritium_reactivity(
                core_temperature * (1.0 - radius_squared) ** temperature_peaking
            )
        )
    )
    expected = DT_FUSION_ENERGY * plasma_volume * float(np.mean(local_rate))

    power = fusion_power(
        plasma_volume,
        deuterium_density,
        tritium_density,
        core_temperature,
        density_peaking,
        temperature_peaking,
    )

    assert_allclose(power, expected, rtol=1e-8)


@pytest.mark.parametrize(
    ("temperature_peaking", "reaction_rate", "rtol"),
    [(7.0, 1.49591207953212e17, 1e-9), (20.0, 5.52132945240241e16, 1e-7)],
)
def test_fusion_power_of_steep_temperature_profiles_matches_numerical_integration(
    temperature_peaking: float, reaction_rate: float, rtol: float
) -> None:
    # Reactions per second in a 1 m^3 plasma with 1e20 m^-3 of each species, 15 keV on
    # axis and a density peaking of 0.35, from 30-digit adaptive quadrature (mpmath) of
    # the integral of n_D n_T <sigma v> with a separate implementation of the fit. They
    # were not produced by bforge. The edge temperature of these profiles is far below
    # 1e-90 keV. A temperature peaking of 20 is far outside the range in which the
    # quadrature is accurate to 1e-9; its error there is 2e-9.
    power = fusion_power(1.0, 1.0e20, 1.0e20, 15.0 * KEV, 0.35, temperature_peaking)

    assert_allclose(power, DT_FUSION_ENERGY * reaction_rate, rtol=rtol)


@pytest.mark.parametrize(
    ("density_peaking", "temperature_peaking"),
    [(-0.25, 0.0), (-1.0, 1.2), (0.35, -0.1), (-0.5, -0.5), (-1.0e-12, 0.0)],
)
@pytest.mark.parametrize("core_ion_temperature", [15.0 * KEV, 0.0, -1.0 * KEV])
def test_fusion_power_of_a_profile_that_diverges_at_the_edge_is_nan(
    density_peaking: float, temperature_peaking: float, core_ion_temperature: float
) -> None:
    # (1 - rho**2)**alpha is infinite at the plasma edge for a negative exponent, which
    # no density or temperature profile is, so such a profile is outside the domain.
    power = fusion_power(
        425.0, 1.0e20, 1.0e20, core_ion_temperature, density_peaking, temperature_peaking
    )

    assert np.isnan(float(power))


@pytest.mark.parametrize("temperature_peaking", [0.0, 1.2, 4.0e5, 5.0e5, 1.0e6, 1.0e30])
@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_fusion_power_at_a_negative_temperature_is_nan_at_every_peaking(
    differentiate: Callable[..., Callable[..., tuple[jax.Array, ...]]], temperature_peaking: float
) -> None:
    # Point 6 of issue 134. A negative temperature on the axis is outside the domain
    # whatever the profiles are, and the docstring gives nan for it. Up to that issue
    # the power was nan for a temperature peaking up to 4e5 and 0 from 5e5.
    arguments = (1000.0, 5.0e19, 5.0e19, -15.0 * KEV, 1.0, temperature_peaking)

    derivatives = differentiate(fusion_power, argnums=tuple(range(6)))(*arguments)

    assert np.isnan(float(fusion_power(*arguments)))
    assert_allclose(np.asarray(derivatives), 0.0, atol=0.0)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
@pytest.mark.parametrize(
    ("core_ion_temperature", "density_peaking", "temperature_peaking"),
    [
        (15.0 * KEV, -0.25, 0.0),
        (15.0 * KEV, -30.0, 1.2),
        (15.0 * KEV, 0.35, -30.0),
        (-15.0 * KEV, 0.35, 1.2),
        (-1.0e-3 * KEV, 0.35, 1.2),
    ],
)
def test_derivatives_of_the_fusion_power_where_it_is_nan_are_zero(
    differentiate: Callable[..., Callable[..., tuple[jax.Array, ...]]],
    core_ion_temperature: float,
    density_peaking: float,
    temperature_peaking: float,
) -> None:
    # The docstring states it: an optimizer that reads only the gradient can take such a
    # point for a stationary one. At an exponent of -30 the powers of the profile are
    # very large, and a negative temperature makes the reactivity nan.
    arguments = (425.0, 1.0e20, 1.0e20, core_ion_temperature, density_peaking, temperature_peaking)

    derivatives = differentiate(fusion_power, argnums=tuple(range(6)))(*arguments)

    assert np.isnan(float(fusion_power(*arguments)))
    assert_allclose(np.asarray(derivatives), 0.0, atol=0.0)


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_a_temperature_outside_the_domain_leaves_the_derivatives_of_the_other_entries(
    differentiate: Callable[..., Callable[..., tuple[jax.Array, ...]]],
) -> None:
    # The power is proportional to the volume, which the four entries share, so its
    # derivative with respect to the volume is the power over the volume for the two
    # entries inside the domain. Reverse mode passes a zero back through the entries
    # with a negative and with an infinite temperature, which are nan, and that must not
    # spoil them.
    temperatures = np.array([10.0, -1.0, np.inf, 15.0]) * KEV
    arguments = (100.0, 1.0e20, 1.0e20, temperatures, 1.0, 1.0)
    power = np.asarray(fusion_power(*arguments))

    derivatives = np.asarray(differentiate(fusion_power, argnums=tuple(range(6)))(*arguments)[0])

    assert np.all(np.isnan(power[1:3]))
    assert_allclose(derivatives[[0, 3]], power[[0, 3]] / 100.0, rtol=1e-13)
    assert_allclose(derivatives[1:3], 0.0, atol=0.0)


def test_fusion_power_is_nan_only_for_the_entries_outside_the_domain() -> None:
    power = np.asarray(
        fusion_power(425.0, 1.0e20, 1.0e20, 15.0 * KEV, np.array([0.35, -0.35, 0.0]), 1.2)
    )

    assert np.isfinite(power[0])
    assert np.isnan(power[1])
    assert np.isfinite(power[2])


def test_fusion_power_scales_with_volume_and_density() -> None:
    arguments = (425.0, 2.4e20, 2.1e20, 15.0 * KEV, 0.35, 1.2)
    reference = float(fusion_power(*arguments))

    doubled_volume = fusion_power(850.0, *arguments[1:])
    tripled_densities = fusion_power(425.0, 7.2e20, 6.3e20, *arguments[3:])

    assert_allclose(doubled_volume, 2.0 * reference, rtol=1e-13)
    assert_allclose(tripled_densities, 9.0 * reference, rtol=1e-13)


@pytest.mark.parametrize(("density_peaking", "temperature_peaking"), [(0.35, 1.2), (0.0, 0.0)])
def test_fusion_power_is_zero_for_a_cold_plasma_missing_fuel_or_no_volume(
    density_peaking: float, temperature_peaking: float
) -> None:
    profile = (density_peaking, temperature_peaking)

    assert float(fusion_power(425.0, 2.4e20, 2.1e20, 0.0, *profile)) == 0.0
    assert float(fusion_power(425.0, 2.4e20, 0.0, 15.0 * KEV, *profile)) == 0.0
    assert float(fusion_power(425.0, 0.0, 2.1e20, 15.0 * KEV, *profile)) == 0.0
    assert float(fusion_power(0.0, 2.4e20, 2.1e20, 15.0 * KEV, *profile)) == 0.0
    assert np.isnan(float(fusion_power(425.0, 2.4e20, 2.1e20, -1.0 * KEV, *profile)))


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_derivatives_of_the_fusion_power_of_a_cold_plasma_are_zero(
    differentiate: Callable[..., Callable[..., tuple[jax.Array, ...]]],
) -> None:
    # The reactivity is zero below 1e-6 keV, so the power is zero for every temperature
    # on the axis from zero up to there, whatever the other arguments are: its slope
    # from the positive side at zero is zero, and so is that with respect to each of
    # the others.
    derivatives = differentiate(fusion_power, argnums=tuple(range(6)))(
        425.0, 2.4e20, 2.1e20, 0.0, 0.35, 1.2
    )

    assert_allclose(np.asarray(derivatives), 0.0, atol=0.0)


def test_derivative_at_a_flat_density_is_the_slope_towards_a_peaked_one() -> None:
    # Zero is the edge of the domain of an exponent. With a uniform temperature the
    # power is proportional to 1 / (1 + 2 alpha_n), so its slope with respect to the
    # density exponent at a flat profile is minus twice the power.
    arguments = (425.0, 2.0e20, 2.0e20, 14.0 * KEV)
    flat_power = float(fusion_power(*arguments, 0.0, 0.0))

    slope = jax.grad(fusion_power, argnums=4)(*arguments, 0.0, 0.0)

    assert_allclose(slope, -2.0 * flat_power, rtol=1e-9)


def test_fusion_power_does_not_overflow_at_the_edges_of_the_supported_range() -> None:
    reference = float(fusion_power(1.0, 1.0e20, 1.0e20, 15.0 * KEV, 0.35, 1.2))

    largest = fusion_power(1.0e30, 1.0e30, 1.0e30, 15.0 * KEV, 0.35, 1.2)
    smallest = fusion_power(1.0e-30, 1.0e-30, 1.0e-30, 15.0 * KEV, 0.35, 1.2)

    assert_allclose(largest, reference * 1.0e30 * 1.0e10 * 1.0e10, rtol=1e-12)
    assert_allclose(smallest, reference * 1.0e-30 * 1.0e-50 * 1.0e-50, rtol=1e-12)


def test_gradient_of_the_fusion_power_matches_finite_differences() -> None:
    arguments = jnp.asarray([425.0, 2.4e20, 2.1e20, 15.0 * KEV, 0.35, 1.2])

    def power(packed: jax.Array) -> jax.Array:
        return fusion_power(*packed)

    gradient = np.asarray(jax.grad(power)(arguments))

    for index in range(arguments.size):
        step = 1.0e-6 * float(arguments[index])
        offset = jnp.zeros_like(arguments).at[index].set(step)
        finite_difference = (
            float(power(arguments + offset)) - float(power(arguments - offset))
        ) / (2.0 * step)
        assert_allclose(gradient[index], finite_difference, rtol=1e-6)


def test_fusion_power_broadcasts_and_compiles() -> None:
    volumes = np.array([100.0, 425.0])

    power = fusion_power(volumes, 2.4e20, 2.1e20, 15.0 * KEV, 0.35, 1.2)
    compiled = jax.jit(fusion_power)(volumes, 2.4e20, 2.1e20, 15.0 * KEV, 0.35, 1.2)

    assert isinstance(power, jax.Array)
    assert power.shape == (2,)
    assert power.dtype == jnp.float64
    assert_allclose(power[1] / power[0], 4.25, rtol=1e-13)
    assert_allclose(compiled, np.asarray(power), rtol=1e-13)
