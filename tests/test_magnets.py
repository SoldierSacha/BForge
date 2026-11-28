"""Tests of the plant's models of the coils: current, field, superconductor, energy, stress.

Of the invariants CLAUDE.md lists for fields, linearity in ``coil_current`` applies to
the peak field and to the current density, and is tested; the stored energy is
quadratic in it. The others do not: these are single numbers for a whole coil set, with
no divergence, no symmetry and no far-field limit. Their place is taken by the scaling
of the Biot-Savart law with size, by the field and the inductance of an ideal toroid,
and by the published form of the critical surface. The largest force per length is
linear in the coil current at a given peak field, and quadratic in it where the peak
field follows the current.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import (
    MU_0,
    coil_current,
    coil_set_inductance,
    loop_magnetic_field,
    nb3sn_critical_current_density,
    peak_coil_field,
    peak_force_per_length,
    peak_winding_pack_stress,
    stored_magnetic_energy,
    superconductor_current_density,
)

# The HELIAS configuration that PROCESS distributes as
# tests/regression/input_files/stellarator_helias.stella_conf.json: 50 coils of
# 12.983 MA each at major radius 22.193 m, coil major and minor radii, the two fit
# parameters of the peak field, and a winding pack of 0.5333 m^2 whose radial width is
# 1.2 times its toroidal width, so a radial width of sqrt(0.5333 * 1.2) = 0.8 m.
HELIAS_COIL_CURRENT = 12.98310033e6
HELIAS_COIL_COUNT = 50.0
HELIAS_MAJOR_RADIUS = 22.19309491
HELIAS_COIL_MAJOR_RADIUS = 22.22954927
HELIAS_COIL_MINOR_RADIUS = 4.69015768
HELIAS_PEAK_FIELD_OFFSET = 0.0254274
HELIAS_PEAK_FIELD_SLOPE = 0.05608523
HELIAS_WINDING_PACK_WIDTH = 0.8
HELIAS_PEAK_FIELD = 11.49413032

# The ITER reference strand for toroidal field conductors: 0.82 mm in diameter, half of
# it copper (Kovari et al., Fusion Eng. Des. 104, 9 (2016), Eq. (10) and Table 1).
STRAND_SUPERCONDUCTOR_AREA = np.pi * (0.41e-3) ** 2 * 0.5
UPPER_CRITICAL_FIELD = 32.97
CRITICAL_TEMPERATURE = 16.06


def test_coil_current_at_the_reference_point_is_the_reference_current() -> None:
    assert_allclose(coil_current(5.6, 22.0, 13.0e6, 5.6, 22.0), 13.0e6, rtol=1e-14)


def test_coil_current_keeps_the_field_of_a_loop_that_is_enlarged() -> None:
    # The Biot-Savart law gives a field proportional to the current over the size of
    # the coil. A loop of radius 2 m with 3 kA has some field at its centre; the
    # current this function gives for a loop 1.7 times larger and a field 1.4 times
    # stronger must produce that stronger field, computed here by the loop solver.
    centre = np.zeros((1, 3))
    reference_field = float(loop_magnetic_field(centre, 2.0, 3.0e3)[0, 2])

    current = coil_current(1.4 * reference_field, 1.7 * 2.0, 3.0e3, reference_field, 2.0)

    assert_allclose(
        loop_magnetic_field(centre, 1.7 * 2.0, current)[0, 2], 1.4 * reference_field, rtol=1e-13
    )
    assert_allclose(current, 1.4 * 1.7 * 3.0e3, rtol=1e-14)


def test_peak_field_without_the_fit_is_the_field_of_an_ideal_toroid() -> None:
    # With an offset of 1 and a slope of 0 the expression is Ampere's law on a circle
    # of radius r = R_coil - a_coil that encloses N coils of current I: the field of a
    # straight wire of current N I at a distance r, mu_0 N I / (2 pi r). For 50 coils
    # of 10 MA and r = 20 - 5 = 15 m: 2e-7 * 5e8 / 15 = 6.667 T, to the 2e-10 by
    # which mu_0 differs from 4e-7 pi. A missing 2 pi or a sum of the radii would fail.
    peak_field = peak_coil_field(10.0e6, 50.0, 22.0, 0.8, 22.0, 20.0, 5.0, 1.0, 0.0)

    assert_allclose(peak_field, MU_0 * 50.0 * 10.0e6 / (2.0 * np.pi * 15.0), rtol=1e-14)
    assert_allclose(peak_field, 100.0 / 15.0, rtol=1e-9)


def test_peak_field_reproduces_the_value_computed_for_the_helias_coils() -> None:
    # The configuration file gives 11.494 T for the peak field computed directly on
    # the reference winding pack, beside the two parameters fitted to such
    # calculations. The fit is within 3% of it.
    peak_field = peak_coil_field(
        HELIAS_COIL_CURRENT,
        HELIAS_COIL_COUNT,
        HELIAS_MAJOR_RADIUS,
        HELIAS_WINDING_PACK_WIDTH,
        HELIAS_MAJOR_RADIUS,
        HELIAS_COIL_MAJOR_RADIUS,
        HELIAS_COIL_MINOR_RADIUS,
        HELIAS_PEAK_FIELD_OFFSET,
        HELIAS_PEAK_FIELD_SLOPE,
    )

    assert_allclose(peak_field, HELIAS_PEAK_FIELD, rtol=3e-2)


def test_peak_field_is_linear_in_the_coil_current_and_the_number_of_coils() -> None:
    arguments = (22.0, 0.8, 22.0, 22.2, 4.7, 0.03, 0.06)
    reference = peak_coil_field(10.0e6, 50.0, *arguments)

    assert_allclose(peak_coil_field(-25.0e6, 50.0, *arguments), -2.5 * reference, rtol=1e-14)
    assert_allclose(peak_coil_field(10.0e6, 150.0, *arguments), 3.0 * reference, rtol=1e-14)
    assert_allclose(peak_coil_field(0.0, 50.0, *arguments), 0.0, atol=0.0)


def test_peak_field_of_a_device_enlarged_as_a_whole_falls_as_its_size() -> None:
    # The Biot-Savart law: with every length doubled, winding pack included, and the
    # current kept, the field is halved everywhere.
    reference = peak_coil_field(10.0e6, 50.0, 22.0, 0.8, 22.0, 22.2, 4.7, 0.03, 0.06)

    enlarged = peak_coil_field(10.0e6, 50.0, 44.0, 1.6, 22.0, 22.2, 4.7, 0.03, 0.06)

    assert_allclose(enlarged, 0.5 * reference, rtol=1e-14)


def test_a_narrower_winding_pack_has_a_higher_peak_field() -> None:
    # The same current in a smaller cross-section is closer to its own surface.
    wide = peak_coil_field(10.0e6, 50.0, 22.0, 0.8, 22.0, 22.2, 4.7, 0.03, 0.06)
    narrow = peak_coil_field(10.0e6, 50.0, 22.0, 0.4, 22.0, 22.2, 4.7, 0.03, 0.06)

    # Only the slope term, 0.06 * 22.2 / w, depends on the width, and it doubles.
    ideal = MU_0 * 50.0 * 10.0e6 / (2.0 * np.pi * (22.2 - 4.7))
    assert_allclose(narrow - wide, ideal * 0.06 * 22.2 / 0.8, rtol=1e-13)


def test_current_density_is_the_current_over_the_superconductor_area() -> None:
    # A winding pack 0.8 m wide radially and 0.8 / 1.6 = 0.5 m toroidally has an area
    # of 0.4 m^2. With a quarter of it superconductor, 12 MA flow through 0.1 m^2.
    current_density = superconductor_current_density(12.0e6, 0.8, 1.6, 0.25)

    assert_allclose(current_density, 1.2e8, rtol=1e-14)


def test_current_density_is_linear_in_the_coil_current() -> None:
    reference = superconductor_current_density(12.0e6, 0.8, 1.2, 0.2)

    assert_allclose(
        superconductor_current_density(-36.0e6, 0.8, 1.2, 0.2), -3.0 * reference, rtol=1e-14
    )


def test_critical_current_of_the_iter_strand_at_its_test_point() -> None:
    # Bottura and Bordini, IEEE Trans. Appl. Supercond. 19, 1521 (2009), Eqs. (2), (3),
    # (5) and (6), with the parameters of Kovari et al. (2016), Table 1, evaluated by
    # hand at 12 T, 4.2 K and an intrinsic strain of -0.25%:
    #   eps_sh = 4 * 0.00256 / sqrt(44**2 - 4**2) = 2.33695e-4
    #   s      = 1 + (44 (sqrt(eps_sh**2 + 0.00256**2)
    #                     - sqrt((-0.0025 - eps_sh)**2 + 0.00256**2)) + 4 * 0.0025)
    #                / (1 - 44 * 0.00256) = 0.953028
    #   t      = 4.2 / (16.06 * s**(1/3)) = 0.265747
    #   B_c2   = 32.97 * s * (1 - t**1.52) = 27.2294 T,  b = 12 / B_c2 = 0.440701
    #   I_c    = (16500 / 12) s (1 - t**1.52) (1 - t**2) b**0.63 (1 - b)**2.1 = 185.90 A
    critical_current_density = nb3sn_critical_current_density(12.0, 4.2, -0.0025)

    assert_allclose(critical_current_density * STRAND_SUPERCONDUCTOR_AREA, 185.899, rtol=1e-5)
    assert_allclose(critical_current_density, 7.04e8, rtol=1e-3)


def test_critical_current_without_strain_follows_the_field_and_temperature_factors() -> None:
    # At zero intrinsic strain s = 1, so with t = T / 16.06 and b = B / (32.97 (1 -
    # t**1.52)) the strand current is (16500 / B) (1 - t**1.52) (1 - t**2) b**0.63
    # (1 - b)**2.1 (Bottura and Bordini, Eq. (2)).
    field_strength, temperature = 9.0, 6.5
    reduced_temperature = temperature / CRITICAL_TEMPERATURE
    temperature_factor = 1.0 - reduced_temperature**1.52
    reduced_field = field_strength / (UPPER_CRITICAL_FIELD * temperature_factor)
    expected_current = (
        16500.0
        / field_strength
        * temperature_factor
        * (1.0 - reduced_temperature**2)
        * reduced_field**0.63
        * (1.0 - reduced_field) ** 2.1
    )

    critical_current_density = nb3sn_critical_current_density(field_strength, temperature, 0.0)

    assert_allclose(
        critical_current_density * STRAND_SUPERCONDUCTOR_AREA, expected_current, rtol=1e-13
    )


def test_pinning_force_peaks_at_the_reduced_field_set_by_its_exponents() -> None:
    # The pinning force J_c B goes as b**p (1 - b)**q, which is largest at
    # b = p / (p + q) = 0.63 / 2.73. At 4.2 K without strain the upper critical field
    # is 32.97 (1 - (4.2 / 16.06)**1.52) T.
    upper_critical_field = UPPER_CRITICAL_FIELD * (1.0 - (4.2 / CRITICAL_TEMPERATURE) ** 1.52)
    field_of_peak = upper_critical_field * 0.63 / 2.73

    def pinning_force(field_strength: jax.Array) -> jax.Array:
        return nb3sn_critical_current_density(field_strength, 4.2, 0.0) * field_strength

    slope = jax.grad(pinning_force)(jnp.asarray(field_of_peak))
    slope_scale = float(pinning_force(jnp.asarray(field_of_peak))) / field_of_peak

    assert_allclose(slope, 0.0, atol=1e-12 * slope_scale)
    assert float(jax.grad(pinning_force)(jnp.asarray(0.9 * field_of_peak))) > 0.0
    assert float(jax.grad(pinning_force)(jnp.asarray(1.1 * field_of_peak))) < 0.0


def test_strain_of_either_sign_lowers_the_critical_current() -> None:
    # The strain function has its maximum, 1, at zero intrinsic strain (Bottura and
    # Bordini, Eqs. (5) and (6)). Its term -C_a2 eps, with C_a2 = 4 > 0, makes tension
    # lower it faster than the same compression.
    def critical_current_density(strain: jax.Array) -> jax.Array:
        return nb3sn_critical_current_density(12.0, 4.2, strain)

    unstrained = float(critical_current_density(jnp.asarray(0.0)))
    compressed = float(critical_current_density(jnp.asarray(-0.003)))
    stretched = float(critical_current_density(jnp.asarray(0.003)))

    assert_allclose(jax.grad(critical_current_density)(jnp.asarray(0.0)), 0.0, atol=1e-3)
    assert stretched < compressed < unstrained


def test_critical_current_vanishes_on_the_critical_surface() -> None:
    # Bottura and Bordini, Eq. (4): at a field B without strain the critical
    # temperature is 16.06 (1 - B / 32.97)**(1 / 1.52) K. Just below it some current
    # is carried, and at it or above it none.
    critical_temperature = CRITICAL_TEMPERATURE * (1.0 - 12.0 / UPPER_CRITICAL_FIELD) ** (
        1.0 / 1.52
    )

    assert float(nb3sn_critical_current_density(12.0, 0.999 * critical_temperature, 0.0)) > 0.0
    assert_allclose(
        nb3sn_critical_current_density(12.0, 1.001 * critical_temperature, 0.0), 0.0, atol=0.0
    )
    assert_allclose(nb3sn_critical_current_density(33.0, 4.2, 0.0), 0.0, atol=0.0)
    assert_allclose(nb3sn_critical_current_density(5.0, 17.0, 0.0), 0.0, atol=0.0)
    assert_allclose(nb3sn_critical_current_density(40.0, 20.0, 0.0), 0.0, atol=0.0)


def test_critical_current_has_a_zero_gradient_beyond_the_critical_surface() -> None:
    gradient = jax.grad(nb3sn_critical_current_density, argnums=(0, 1, 2))(
        jnp.asarray(35.0), jnp.asarray(4.2), jnp.asarray(-0.002)
    )

    assert_allclose(np.asarray(gradient), 0.0, atol=0.0)


def test_critical_current_outside_the_domain_of_the_fit() -> None:
    # The fit diverges at zero field as B**(0.63 - 1). A negative field or temperature
    # has no meaning.
    assert np.isposinf(float(nb3sn_critical_current_density(0.0, 4.2, 0.0)))
    assert np.isnan(float(nb3sn_critical_current_density(-1.0, 4.2, 0.0)))
    assert np.isnan(float(nb3sn_critical_current_density(12.0, -1.0, 0.0)))


@pytest.mark.parametrize("field_strength", [1.0e-30, 1.0e30])
def test_critical_current_at_extreme_fields_is_finite(field_strength: float) -> None:
    critical_current_density = float(nb3sn_critical_current_density(field_strength, 4.2, 0.0))

    assert np.isfinite(critical_current_density)
    assert critical_current_density >= 0.0


def test_inductance_at_the_reference_point_is_the_reference_inductance() -> None:
    assert_allclose(coil_set_inductance(22.0, 4.7, 22.0, 4.7, 1.6e-3), 1.6e-3, rtol=1e-14)


def test_inductance_follows_that_of_an_ideal_toroid() -> None:
    # Lion et al., Nucl. Fusion 61, 126021 (2021), Eq. (51), which rests on an ideal
    # toroid. A toroid of N turns, each of minor radius a at the major radius R, holds
    # the field mu_0 N I / (2 pi R) by Ampere's law, so the flux through one turn is
    # that field times pi a^2 and the inductance is N times that flux over the current,
    # mu_0 N^2 a^2 / (2 R). The reference is a toroid of 50 turns with a = 4.7 m and
    # R = 22 m. Scaled to a = 3 m and R = 15 m it must be the toroid of that size.
    reference = MU_0 * 50.0**2 * 4.7**2 / (2.0 * 22.0)

    inductance = coil_set_inductance(15.0, 3.0, 22.0, 4.7, reference)

    assert_allclose(inductance, MU_0 * 50.0**2 * 3.0**2 / (2.0 * 15.0), rtol=1e-14)


def test_inductance_of_a_coil_set_enlarged_as_a_whole_grows_as_its_size() -> None:
    # An inductance is mu_0 times a length. With every length doubled it doubles:
    # 1.6 mH times 2^2 for the minor radius, over 2 for the major radius, is 3.2 mH.
    # The square of the minor radius alone quadruples it, and the major radius alone
    # halves it.
    assert_allclose(coil_set_inductance(44.0, 9.4, 22.0, 4.7, 1.6e-3), 3.2e-3, rtol=1e-14)
    assert_allclose(coil_set_inductance(22.0, 9.4, 22.0, 4.7, 1.6e-3), 6.4e-3, rtol=1e-14)
    assert_allclose(coil_set_inductance(44.0, 4.7, 22.0, 4.7, 1.6e-3), 0.8e-3, rtol=1e-14)


def test_stored_energy_is_half_the_inductance_times_the_squared_coil_current() -> None:
    # W = L I^2 / 2: with 1.6 mH and 12.5 MA, 0.5 * 1.6e-3 * 1.5625e14 = 1.25e11 J.
    # A missing half or a current that is not squared would fail.
    assert_allclose(stored_magnetic_energy(12.5e6, 1.6e-3), 1.25e11, rtol=1e-14)


def test_stored_energy_is_quadratic_in_the_coil_current() -> None:
    reference = stored_magnetic_energy(12.5e6, 1.6e-3)

    assert_allclose(stored_magnetic_energy(-37.5e6, 1.6e-3), 9.0 * reference, rtol=1e-14)
    assert_allclose(stored_magnetic_energy(0.0, 1.6e-3), 0.0, atol=0.0)


def test_force_per_length_at_the_reference_point_is_the_reference_force() -> None:
    assert_allclose(peak_force_per_length(13.0e6, 12.0, 13.0e6, 12.0, 6.0e7), 6.0e7, rtol=1e-14)


def test_force_per_length_follows_the_coil_current_and_the_peak_field() -> None:
    # Lion et al., Nucl. Fusion 61, 126021 (2021), Eq. (42): the reference force times
    # the ratios of the currents and of the peak fields. With half the current and
    # 15 T against 12 T: 6.0e7 * 0.5 * 1.25 = 3.75e7 N/m. A ratio upside down would fail.
    assert_allclose(peak_force_per_length(6.5e6, 15.0, 13.0e6, 12.0, 6.0e7), 3.75e7, rtol=1e-14)
    # The force on a filament is its current times the field: both exponents are 1.
    current_exponent, field_exponent = jax.grad(
        lambda log_current, log_field: jnp.log(
            peak_force_per_length(jnp.exp(log_current), jnp.exp(log_field), 13.0e6, 12.0, 6.0e7)
        ),
        argnums=(0, 1),
    )(jnp.log(6.5e6), jnp.log(15.0))
    assert_allclose(current_exponent, 1.0, rtol=1e-12)
    assert_allclose(field_exponent, 1.0, rtol=1e-12)


def test_force_per_length_is_the_same_for_either_direction_of_the_current() -> None:
    # `peak_coil_field` has the sign of the current, so both change sign together.
    assert_allclose(peak_force_per_length(-6.5e6, -15.0, 13.0e6, 12.0, 6.0e7), 3.75e7, rtol=1e-14)


def test_stress_is_the_force_density_times_the_radial_width() -> None:
    # Lion et al. (2021), Eqs. (41) and (45). A winding pack 0.5 m wide along the radius
    # and 0.4 m across has the area 0.2 m^2. With 3.75e7 N/m the force per volume is
    # 1.875e8 N/m^3, and times the radial width of 0.5 m it is 9.375e7 Pa: the force per
    # length over the 0.4 m of the side that bears it. Dividing by the radial width
    # instead would give 7.5e7 Pa and fail.
    assert_allclose(peak_winding_pack_stress(3.75e7, 0.5, 1.25), 9.375e7, rtol=1e-14)


def test_stress_of_the_helias_preset_of_process() -> None:
    # The preset "Helias 5b" of PROCESS has a force density of 120 MN/m^3 in a winding
    # pack of 0.8 m by 0.6 m at 13.06 MA and 11.44 T. PROCESS scales the force density
    # by the current, the peak field and the inverse of the area, and multiplies it by
    # the radial width (`calculate_max_force_density` and `calculate_maximum_stress` in
    # process/models/stellarator/coils/forces.py). At 12.0 MA and 12.5 T in a winding
    # pack 0.6 m wide with a ratio of 1.2, whose area is 0.3 m^2, that is, by hand,
    #   120e6 * (12.0 / 13.06) * (12.5 / 11.44) * (0.48 / 0.3) = 1.927628e8 N/m^3
    #   1.927628e8 * 0.6 = 1.156577e8 Pa
    force = peak_force_per_length(12.0e6, 12.5, 13.06e6, 11.44, 120.0e6 * 0.48)
    assert_allclose(peak_winding_pack_stress(force, 0.6, 1.2), 1.156577e8, rtol=1e-6)


def test_magnet_quantities_are_float64_jax_arrays_and_broadcast() -> None:
    currents = coil_current(np.array([5.0, 6.0]), 20.0, 13.0e6, 5.6, 22.0)
    peak_fields = peak_coil_field(currents, 50.0, 20.0, 0.8, 22.0, 22.2, 4.7, 0.03, 0.06)
    current_densities = superconductor_current_density(currents, 0.8, 1.2, 0.2)
    critical_current_densities = nb3sn_critical_current_density(peak_fields, 4.5, -0.003)
    inductances = coil_set_inductance(np.array([20.0, 21.0]), 4.5, 22.0, 4.7, 1.6e-3)
    energies = stored_magnetic_energy(currents, inductances)
    forces = peak_force_per_length(currents, peak_fields, 13.0e6, 11.4, 6.0e7)
    stresses = peak_winding_pack_stress(forces, 0.8, 1.2)

    for quantity in (
        currents,
        peak_fields,
        current_densities,
        critical_current_densities,
        inductances,
        energies,
        forces,
        stresses,
    ):
        assert isinstance(quantity, jax.Array)
        assert quantity.dtype == jnp.float64
        assert quantity.shape == (2,)
