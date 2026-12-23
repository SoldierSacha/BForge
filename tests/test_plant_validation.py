"""Validation of the stellarator plant against a published design and against PROCESS.

Two comparisons, of different standing. ``docs/validation.md`` reports both in full.

The comparison with PROCESS is the validation: every tolerance in `PROCESS_VALUES` was
fixed before the output of the PROCESS run was read. The run is of commit
ab6f6ab7b19be51f7f8fab00b3c012729aa360c2 of https://github.com/ukaea/PROCESS on its
input ``tests/regression/input_files/helias_5b.IN.DAT``, by ``process -i
helias_5b.IN.DAT``. The numbers are copied from its ``helias_5b.OUT.DAT``, where
powers are in MW, temperatures in keV, currents in MA and the stored energy in GJ, and
are written here in SI.

The comparison with the Stellaris design point A (Lion et al., Fusion Eng. Des. 214,
114868 (2025), DOI 10.1016/j.fusengdes.2025.114868) is a consistency check: its
tolerances were set after the results were known, because the investigation of the
thermal energy came first. The comparison of the Sudo density limit with Table 5 of the
paper, at the points A and B, has the tolerances that section 2.3 of
``docs/validation.md`` committed before the plant was evaluated at point B. At point B
its two comparisons of the limit are a validation; at point A, whose result was worked
out first, and for the fusion power at point B, they are consistency checks.

The field invariants CLAUDE.md lists do not apply: these are scalar properties of a
plant, with no divergence, no coil current to be linear in and no far-field limit.
"""

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import (
    DT_ALPHA_ENERGY,
    DT_FUSION_ENERGY,
    KEV,
    MU_0,
    YEAR,
    deuterium_tritium_reactivity,
    quench_current_density_limit,
    stellarator_plant,
)

MEGAWATT = 1.0e6
MEGAJOULE = 1.0e6

# Inputs that the compared quantities do not depend on: the cost model, which
# docs/decisions/release-1.md says cannot be compared with PROCESS, the life of the
# coils and, for Stellaris, their protection against a quench, which the design of
# PROCESS replaces with its own values.
UNCOMPARED_INPUTS = {
    "conductor_current": 1.0e5,
    "dump_voltage": 1.0e4,
    "quench_detection_time": 3.0,
    "hot_spot_temperature_limit": 150.0,
    "copper_fraction": 0.3,
    "helium_fraction": 0.15,
    "residual_resistivity_ratio": 100.0,
    "installed_heating_power": 5.0e7,
    "full_power_time": 30.0 * YEAR,
    "plant_availability": 0.75,
    "blanket_fluence_limit": 15.0e6 * YEAR,
    "fixed_charge_rate": 0.078 / YEAR,
    "capitalization_factor": 1.06,
    "construction_time": 6.0 * YEAR,
}

# Stellaris design point A. Tables 2 and 5: size, field, peak densities and
# temperatures, 48 coils of at most 15.4 MA. Table 4: no enhancement of the
# confinement and 95% of the alpha power heating the plasma. Section 2.3: profile
# exponents 0.35 and 1.2. Table 6: power multiplication 1.20. Section 2.1: conversion
# efficiency 1/3. The ions are the deuterium, the tritium and the helium ash, whose
# peak densities are 1.96e20, 1.96e20 and 0.56e20 m^-3.
STELLARIS_PEAK_FUEL_DENSITY = 3.92e20
STELLARIS_PEAK_HELIUM_DENSITY = 0.56e20
STELLARIS_PEAK_ELECTRON_TEMPERATURE = 15.40 * KEV
STELLARIS_PEAK_ION_TEMPERATURE = 14.63 * KEV
STELLARIS_PLASMA_VOLUME = 425.0
STELLARIS_THERMAL_ENERGY = 504.65 * MEGAJOULE
STELLARIS_INPUTS = {
    **UNCOMPARED_INPUTS,
    "major_radius": 12.74,
    "minor_radius": 1.3,
    "magnetic_field_strength": 9.0,
    "confinement_enhancement": 1.0,
    "core_electron_density": 5.06e20,
    "core_ion_density": STELLARIS_PEAK_FUEL_DENSITY + STELLARIS_PEAK_HELIUM_DENSITY,
    "core_deuterium_density": 1.96e20,
    "core_tritium_density": 1.96e20,
    "core_electron_temperature": STELLARIS_PEAK_ELECTRON_TEMPERATURE,
    "core_ion_temperature": STELLARIS_PEAK_ION_TEMPERATURE,
    "density_peaking": 0.35,
    "temperature_peaking": 1.2,
    "effective_charge": 1.20,
    "alpha_heating_fraction": 0.95,
    "auxiliary_heating_power": 0.0,
    "blanket_energy_multiplication": 1.20,
    "thermal_efficiency": 1.0 / 3.0,
    "coil_count": 48.0,
    "reference_coil_current": 15.4e6,
    "reference_major_radius": 12.74,
    "reference_minor_radius": 1.3,
    "reference_magnetic_field_strength": 9.0,
    "reference_plasma_surface_area": 940.0,
    # Not published, and assumed as in tests/test_plasma.py: a rotational transform
    # of 0.9 at two thirds of the radius, between the 0.86 on the axis and the 0.98
    # at the edge of Table 3.
    "rotational_transform": 0.9,
    # The coils are of high-temperature superconductor at 24.9 T, outside the Nb3Sn
    # model, and the paper gives no radial build in the form of this model. The
    # values below are placeholders: no quantity compared here depends on them.
    "reference_coil_plasma_distance": 1.5,
    "coil_plasma_distance_slope": -1.6,
    "reference_coil_coil_distance": 0.5,
    "coil_coil_gap_radial_slope": 0.0,
    "coil_coil_gap_toroidal_slope": -1.0,
    "reference_coil_major_radius": 12.74,
    "reference_coil_minor_radius": 3.5,
    "reference_coil_set_inductance": 1.0e-3,
    "reference_winding_pack_width": 0.5,
    "reference_winding_pack_ratio": 1.2,
    "inductance_slope": 0.0,
    "reference_peak_force_per_length": 1.0e8,
    "peak_force_slope": 0.0,
    "peak_field_offset": 0.5,
    "peak_field_slope": 0.03,
    "peak_field_ratio_exponent": 1.0,
    "winding_pack_width": 0.5,
    "winding_pack_ratio": 1.2,
    "superconductor_fraction": 0.1,
    "conductor_temperature": 4.2,
    "conductor_strain": -0.005,
    "coil_case_thickness": 0.06,
    "winding_pack_insulation_thickness": 0.01,
    "scrape_off_thickness": 0.2,
    "first_wall_thickness": 0.03,
    "blanket_thickness": 0.6,
    "shield_thickness": 0.3,
    "vessel_thickness": 0.2,
    "vessel_coil_gap": 0.05,
    "wall_load_peaking": 1.4,
    "coolant_pumping_fraction": 0.05,
    "heating_efficiency": 0.5,
    "cryogenic_heat_load": 1.0e5,
    "cryogenic_efficiency": 0.13,
    "base_electric_power": 1.0e8,
}

# Stellaris design point B. Table 5: the peak densities and temperatures, the helium ash,
# the effective charge and the auxiliary heating at the operating point. The ion density
# is the deuterium, the tritium and the helium ash, as at point A. The rest is as at point
# A, the assumed rotational transform included.
STELLARIS_B_INPUTS = {
    **STELLARIS_INPUTS,
    "core_electron_density": 6.89e20,
    "core_ion_density": 2.60e20 + 2.60e20 + 0.83e20,
    "core_deuterium_density": 2.60e20,
    "core_tritium_density": 2.60e20,
    "core_electron_temperature": 12.25 * KEV,
    "core_ion_temperature": 11.64 * KEV,
    "effective_charge": 1.21,
    "auxiliary_heating_power": 14.77 * MEGAWATT,
}
# The tolerance of the comparisons of the Sudo limit, committed in section 2.3 of
# docs/validation.md before the plant was evaluated at point B.
SUDO_TOLERANCE = 5e-2

# The PROCESS run of helias_5b. It prints the volume-averaged densities, which are
# the peak ones over 1 + 0.35 for its profile exponent of 0.35.
PROCESS_MINOR_RADIUS = 1.784266017843
PROCESS_ELECTRON_DENSITY = 2.127582717500e20
PROCESS_LINE_AVERAGED_DENSITY = 2.398855458548e20
PROCESS_ION_DENSITY = 1.913776223205e20
PROCESS_FUEL_DENSITY = 1.700463895119e20
PROCESS_THERMAL_ENERGY = 1.091842173510e9
PROCESS_THERMAL_ENERGY_DENSITY = 7.881774365705e5
PROCESS_TOTAL_BETA = 4.631360801284e-2
PROCESS_FAST_ALPHA_BETA = 2.888643753188e-3
PROCESS_PRIMARY_HEAT = 3703.206264712 * MEGAWATT
PROCESS_PUMPING_POWER = 200.0 * MEGAWATT
PROCESS_CRYOGENIC_POWER = 112.3456524212 * MEGAWATT
PROCESS_RADIATED_POWER = 553.8400891815 * MEGAWATT
PROCESS_FIRST_WALL_AREA = 2125.142724503
PROCESS_DIVERTOR_AREA = 42.16083828145
PROCESS_SUDO_DENSITY_LIMIT = 1.354160466745e20
# The total heating power given to the plasma and the power lost by transport that
# PROCESS prints, p_plasma_heating_total_mw and p_plasma_loss_mw. The first is the
# second plus the core radiation, 132.9246 MW.
PROCESS_HEATING_POWER = 607.9039062128 * MEGAWATT
PROCESS_LOSS_POWER = 474.9793160056 * MEGAWATT
PROCESS_NEUTRON_POWER = 2530.491293685 * MEGAWATT
PROCESS_NEUTRON_WALL_LOAD = 1.209148935656 * MEGAWATT
# The preset "Helias 5b" stores the largest force per volume of winding pack, in a
# winding pack of 0.8 m by 0.6 m. PROCESS uses the two only as their product, which is
# the largest force per length that `peak_force_per_length` takes. Their ratio of 1.2
# makes the reference winding pack 0.759 m wide. PROCESS has no number for how the force
# follows the winding pack: the slope is that of a circular coil of the average minor
# radius of the coils, -mu_0 I^2 / (4 pi a f). And it scales the force by the peak field,
# from the value that it stores for the reference point.
PROCESS_REFERENCE_FORCE_DENSITY = 120.0e6
PROCESS_REFERENCE_WINDING_PACK_AREA = 0.8 * 0.6
PROCESS_REFERENCE_FORCE_PER_LENGTH = (
    PROCESS_REFERENCE_FORCE_DENSITY * PROCESS_REFERENCE_WINDING_PACK_AREA
)
PROCESS_REFERENCE_PEAK_FIELD = 11.44
PROCESS_WINDING_PACK_WIDTH = 0.5160829464692
PROCESS_FORCE_DENSITY = 282.7631131875e6
PROCESS_STRESS = 145.9292206066e6
# The protection against a quench. PROCESS prints the current of one turn, the voltage
# across a coil for its discharge of 10 s, and the current density over the winding pack
# that the quench allows: the output of validation/process_quench.py, the script of
# section 11.3 of docs/validation.md. A turn of 56 mm, with a conduit of 1.2 mm and an
# insulation of 2 mm, holds a cable space of 0.9 times the square of what is left
# (`calculate_winding_pack_geometry` in process/models/stellarator/coils/calculate.py),
# of which the input gives 30% to the helium and 69% of the rest to the copper. The
# detection time of 3 s is the default of PROCESS. Its tables state neither a
# temperature limit nor a purity of the copper: 150 K above the operating temperature
# and a residual resistivity ratio of 100 are assumed, as section 11.3 says.
PROCESS_TURN_CURRENT = 1.79599791868087254e5
PROCESS_DUMP_VOLTAGE = 2.95233986818905114e3
PROCESS_DUMP_TIME = 10.0
PROCESS_QUENCH_CURRENT_DENSITY = 4.34180638778291643e7
PROCESS_CABLE_FRACTION = 0.9 * (0.056 - 2.0 * (0.0012 + 0.002)) ** 2 / 0.056**2
# The spacing of the coils, printed by validation/process_coil_spacing.py for section 21.1
# of docs/validation.md: the toroidal thickness of a coil, the smallest distance between the
# centre lines of two coils and the gap that is left between two coils, in m.
PROCESS_COIL_TOROIDAL_THICKNESS = 5.86069122057668812e-01
PROCESS_COIL_DISTANCE = 8.32432432432432368e-01
PROCESS_COIL_GAP = 2.46363310374763556e-01
# The reference point is its preset "Helias 5b" in
# process/models/stellarator/preset_config.py. That preset stores the derivative of
# the coil distance as -1.0, which is the slope of `coil_plasma_distance` plus one.
# Base load, tritium plant, vacuum pumps and coil power supplies make up the loads
# that this model takes as one input. The heat load of the cryogenic plant is the one
# that gives the electric power PROCESS prints, at 4.2 K and 13% of the ideal
# efficiency: Q = P eta T / (293.15 K - T).
PROCESS_INPUTS = {
    **UNCOMPARED_INPUTS,
    "major_radius": 22.0,
    "minor_radius": PROCESS_MINOR_RADIUS,
    "magnetic_field_strength": 5.5,
    "rotational_transform": 0.9,
    "confinement_enhancement": 1.219907795567,
    "core_electron_density": 1.35 * PROCESS_ELECTRON_DENSITY,
    "core_ion_density": 1.35 * PROCESS_ION_DENSITY,
    "core_deuterium_density": 0.5 * 1.35 * PROCESS_FUEL_DENSITY,
    "core_tritium_density": 0.5 * 1.35 * PROCESS_FUEL_DENSITY,
    "core_electron_temperature": 15.70030116260 * KEV,
    "core_ion_temperature": 14.91528610447 * KEV,
    "density_peaking": 0.35,
    "temperature_peaking": 1.2,
    "effective_charge": 1.224766276436,
    "alpha_heating_fraction": 0.95,
    "auxiliary_heating_power": 0.0,
    "reference_major_radius": 22.2,
    "reference_minor_radius": 1.8,
    "reference_plasma_surface_area": 1960.0,
    "reference_coil_plasma_distance": 1.9,
    "coil_plasma_distance_slope": -2.0,
    # `dmin` of the preset, with the slopes of Eq. (57) of Lion et al. (2021).
    "reference_coil_coil_distance": 0.84,
    "coil_coil_gap_radial_slope": 0.0,
    "coil_coil_gap_toroidal_slope": -1.0,
    "reference_coil_current": 13.06e6,
    "reference_magnetic_field_strength": 5.6,
    "reference_coil_major_radius": 22.44,
    "reference_coil_minor_radius": 4.76,
    "reference_coil_set_inductance": 1655.76e-6,
    "reference_winding_pack_width": float(np.sqrt(PROCESS_REFERENCE_WINDING_PACK_AREA * 1.2)),
    "reference_winding_pack_ratio": 1.2,
    "inductance_slope": 0.0,
    "reference_peak_force_per_length": PROCESS_REFERENCE_FORCE_PER_LENGTH,
    "peak_force_slope": -MU_0
    * 13.06e6**2
    / (4.0 * np.pi * 4.76 * PROCESS_REFERENCE_FORCE_PER_LENGTH),
    "peak_field_offset": 0.688,
    "peak_field_slope": 0.025,
    "peak_field_ratio_exponent": 1.0,
    "coil_count": 50.0,
    "winding_pack_width": PROCESS_WINDING_PACK_WIDTH,
    "winding_pack_ratio": 1.2,
    "superconductor_fraction": 0.1532108571429,
    "conductor_temperature": 4.2,
    "conductor_strain": -0.005,
    "coil_case_thickness": 0.06,
    "winding_pack_insulation_thickness": 0.018,
    "first_wall_thickness": 0.022,
    "vessel_thickness": 0.35,
    "vessel_coil_gap": 0.025,
    "wall_load_peaking": 1.0,
    "blanket_energy_multiplication": 1.18,
    "coolant_pumping_fraction": PROCESS_PUMPING_POWER
    / (PROCESS_PRIMARY_HEAT - PROCESS_PUMPING_POWER),
    "thermal_efficiency": 0.4,
    "heating_efficiency": 0.7,
    "cryogenic_heat_load": PROCESS_CRYOGENIC_POWER * 0.13 * 4.2 / (293.15 - 4.2),
    "cryogenic_efficiency": 0.13,
    "base_electric_power": (69.47134886449 + 15.0 + 0.5 + 83.96358061540) * MEGAWATT,
    "conductor_current": PROCESS_TURN_CURRENT,
    "dump_voltage": PROCESS_DUMP_VOLTAGE,
    "quench_detection_time": 3.0,
    "hot_spot_temperature_limit": 4.2 + 150.0,
    "copper_fraction": PROCESS_CABLE_FRACTION * 0.7 * 0.69,
    "helium_fraction": PROCESS_CABLE_FRACTION * 0.3,
    "residual_resistivity_ratio": 100.0,
}
# PROCESS has an inboard and an outboard thickness of the scrape-off layer, the
# blanket and the shield, where this model has one of each. Its first wall stands at
# the average of the two scrape-off thicknesses, and its radial build is the inboard
# one.
PROCESS_AVERAGE_BUILD = {
    "scrape_off_thickness": 0.225,
    "blanket_thickness": 0.75,
    "shield_thickness": 0.55,
}
PROCESS_INBOARD_BUILD = {
    "scrape_off_thickness": 0.15,
    "blanket_thickness": 0.7,
    "shield_thickness": 0.4,
}

# Quantity, value of PROCESS in SI units and relative tolerance. Four values are not
# printed by PROCESS as such and are formed from what it prints:
# - the plasma surface area is 0.92 of its neutron power over its neutron wall load,
#   because it computes that wall load as the fraction `ffwal` = 0.92 of the neutron
#   power over the plasma surface area (`st_phys` in
#   process/models/stellarator/stellarator.py, for `i_pflux_fw_neutron` = 1);
# - the plasma volume is its thermal energy over its thermal energy density;
# - the thermal beta is its total beta less that of the fast alpha particles, because
#   it prints zero for the thermal beta of a stellarator;
# - the thermal power is its primary heat less the heat of the coolant pumps.
# Two are printed under another definition and are converted, as the tests of them
# below explain: the first wall area and the density limit.
PROCESS_VALUES = [
    ("plasma_surface_area", 0.92 * PROCESS_NEUTRON_POWER / PROCESS_NEUTRON_WALL_LOAD, 1e-3),
    ("line_averaged_density", PROCESS_LINE_AVERAGED_DENSITY, 1e-3),
    ("coil_current", 12.71122908623e6, 1e-3),
    ("peak_coil_field", 12.80677258018, 1e-2),
    ("coil_set_inductance", 1.640843243243e-3, 1e-3),
    ("stored_magnetic_energy", 132.5599064627e9, 1e-3),
    ("dump_time", PROCESS_DUMP_TIME, 1e-3),
    ("plasma_volume", PROCESS_THERMAL_ENERGY / PROCESS_THERMAL_ENERGY_DENSITY, 2e-2),
    ("fusion_power", 3170.273211280 * MEGAWATT, 3e-2),
    ("thermal_energy", PROCESS_THERMAL_ENERGY, 3e-2),
    ("plasma_beta", PROCESS_TOTAL_BETA - PROCESS_FAST_ALPHA_BETA, 3e-2),
    ("neutron_wall_load", PROCESS_NEUTRON_WALL_LOAD, 5e-2),
    ("thermal_power", PROCESS_PRIMARY_HEAT - PROCESS_PUMPING_POWER, 8e-2),
    ("gross_electric_power", 1481.282505885 * MEGAWATT, 8e-2),
    ("heating_power", 474.9793160056 * MEGAWATT, 1e-1),
    ("net_electric_power", 1000.001923984 * MEGAWATT, 15e-2),
]


@pytest.fixture(scope="module")
def stellaris() -> dict[str, jax.Array]:
    return stellarator_plant().evaluate(STELLARIS_INPUTS)


@pytest.fixture(scope="module")
def helias() -> dict[str, jax.Array]:
    return stellarator_plant().evaluate({**PROCESS_INPUTS, **PROCESS_AVERAGE_BUILD})


def stellaris_profiles(helium_follows_the_reaction_rate: bool) -> tuple[float, float]:
    """Return the volume-averaged electron density and the thermal energy of point A.

    Both are integrated by the midpoint rule on 400000 points of x = rho**2, for
    which dV = V dx, without `thermal_energy`. The fuel has the profile of Eq. (3) of
    the paper and the temperatures that of its Eq. (2). The helium ash has either the
    profile of the fuel or that of the reaction rate n_D n_T <sigma v>(T_i), which
    its Eq. (A.5) gives it, scaled to the published peak. The electrons neutralize
    the fuel and the helium. The reactivity is `deuterium_tritium_reactivity`, which
    tests/test_fusion.py checks against the published fit.
    """
    midpoints = (np.arange(400000) + 0.5) / 400000
    density_shape = (1.0 - midpoints) ** 0.35
    temperature_shape = (1.0 - midpoints) ** 1.2
    ion_temperature = STELLARIS_PEAK_ION_TEMPERATURE * temperature_shape
    electron_temperature = STELLARIS_PEAK_ELECTRON_TEMPERATURE * temperature_shape
    fuel_density = STELLARIS_PEAK_FUEL_DENSITY * density_shape
    helium_shape = density_shape
    if helium_follows_the_reaction_rate:
        reaction_rate = density_shape**2 * np.asarray(deuterium_tritium_reactivity(ion_temperature))
        helium_shape = reaction_rate / reaction_rate[0]
    helium_density = STELLARIS_PEAK_HELIUM_DENSITY * helium_shape
    electron_density = fuel_density + 2.0 * helium_density
    pressure = electron_density * electron_temperature + (
        (fuel_density + helium_density) * ion_temperature
    )
    energy = 1.5 * STELLARIS_PLASMA_VOLUME * float(np.mean(pressure))
    return float(np.mean(electron_density)), energy


def test_stellaris_plasma_volume(stellaris: dict[str, jax.Array]) -> None:
    assert_allclose(stellaris["plasma_volume"], STELLARIS_PLASMA_VOLUME, rtol=1e-2)


def test_stellaris_fusion_power(stellaris: dict[str, jax.Array]) -> None:
    # Table 5: 2700 MW.
    assert_allclose(stellaris["fusion_power"], 2700.0 * MEGAWATT, rtol=2e-2)


def test_stellaris_thermal_energy_is_that_of_helium_ash_on_the_fuel_profile(
    stellaris: dict[str, jax.Array],
) -> None:
    # The plant gives every species the profile of the fuel, and so gives 574.6 MJ
    # where Table 5 has 504.65 MJ. The independent integral with the helium on the
    # fuel profile reproduces the plant: the difference from the paper is not an
    # error of `thermal_energy`. The remaining 0.2% is the published peak electron
    # density, 5.06e20 m^-3, against the 5.04e20 m^-3 that neutralize the fuel and
    # the helium. The two agree within the rounding of the four published densities.
    _, energy = stellaris_profiles(helium_follows_the_reaction_rate=False)

    assert_allclose(stellaris["thermal_energy"], energy, rtol=5e-3)
    assert stellaris["thermal_energy"] > 1.13 * STELLARIS_THERMAL_ENERGY


def test_helium_ash_on_the_reaction_rate_profile_gives_the_published_density() -> None:
    # Table 5 has a volume-averaged electron density of 3.17e20 m^-3. With one
    # profile for every species it would be 5.06e20 / 1.35 = 3.75e20 m^-3. The helium
    # ash of Eq. (A.5), which is born where the reactions are, gives 3.156e20 m^-3:
    # this is the evidence that the paper's helium is on that profile.
    electron_density, _ = stellaris_profiles(helium_follows_the_reaction_rate=True)

    assert_allclose(electron_density, 3.17e20, rtol=1e-2)


def test_helium_ash_on_the_reaction_rate_profile_explains_the_published_energy() -> None:
    # With the helium where the paper has it the thermal energy is 518.3 MJ, 2.7%
    # above the published 504.65 MJ, where the plant's is 13.9% above. The 2.7% is
    # not explained: docs/validation.md says what was tried.
    _, energy = stellaris_profiles(helium_follows_the_reaction_rate=True)

    assert_allclose(energy, STELLARIS_THERMAL_ENERGY, rtol=3e-2)


def test_stellaris_confinement_time(stellaris: dict[str, jax.Array]) -> None:
    # Table 5: 1.46 s. The tolerance is that of the same comparison in
    # tests/test_plasma.py, for the assumed rotational transform.
    confinement_time = stellaris["thermal_energy"] / stellaris["heating_power"]

    assert_allclose(confinement_time, 1.46, rtol=5e-2)


def test_stellaris_is_ignited_to_within_a_tenth_of_its_alpha_heating(
    stellaris: dict[str, jax.Array],
) -> None:
    # Table 5: no auxiliary power at the operation point. The required heating power
    # is the difference of terms of about 500 MW, so it is compared with a tenth of
    # the alpha heating, 0.95 * 2700 MW * 3.56 / 17.59 = 52 MW. It comes out
    # negative, at -17 MW, largely because the model radiates 128 MW of
    # bremsstrahlung where the paper's balance needs 0.95 * 540 - 504.65 / 1.46 =
    # 167 MW of radiation of all kinds.
    alpha_heating = 0.95 * 2700.0 * MEGAWATT * DT_ALPHA_ENERGY / DT_FUSION_ENERGY

    assert_allclose(stellaris["required_heating_power"], 0.0, atol=0.1 * alpha_heating)
    assert stellaris["bremsstrahlung_power"] < 167.4 * MEGAWATT


def test_stellaris_thermal_power(stellaris: dict[str, jax.Array]) -> None:
    # Table 2: a peak thermal power of about 3150 MW after blanket multiplication.
    assert_allclose(stellaris["thermal_power"], 3150.0 * MEGAWATT, rtol=1e-2)


@pytest.fixture(scope="module")
def stellaris_points(stellaris: dict[str, jax.Array]) -> dict[str, dict[str, jax.Array]]:
    return {"A": stellaris, "B": stellarator_plant().evaluate(STELLARIS_B_INPUTS)}


def sudo_limit_of_the_paper(absorbed_power: float) -> float:
    """Return Eq. (17) of Sudo et al. (1990) at the size of Stellaris, in m^-3.

    0.25 (P B / (a^2 R))^(1/2) in 1e20 m^-3, with P in MW, B = 9 T, a = 1.3 m and
    R = 12.74 m (Table 5), written here without `sudo_density_limit`.
    """
    return 0.25e20 * float(np.sqrt(absorbed_power / MEGAWATT * 9.0 / (1.3**2 * 12.74)))


@pytest.mark.parametrize(("point", "auxiliary_power"), [("A", 0.0), ("B", 14.77 * MEGAWATT)])
def test_sudo_limit_is_eq_17_on_the_absorbed_power_of_the_paper(
    stellaris_points: dict[str, dict[str, jax.Array]], point: str, auxiliary_power: float
) -> None:
    # Section 2.3 of docs/validation.md. The absorbed power of the balance of the paper,
    # its Eq. (A.2), is the alpha heating, 95% (Table 4) of a fifth of the 2700 MW of
    # fusion power (Table 5), plus the auxiliary heating of Table 5: 513.0 MW at point A
    # and 527.8 MW at point B. The fifth is the 3.5 MeV of the alpha particle (p. 5) over
    # the 17.5 MeV per reaction that the tritium burn rate of Table 5 gives, 416.57 g/day
    # at 2700 MW. The plant gives the limit its own absorbed power, the transport loss
    # plus the bremsstrahlung. Found: -0.9% at A, known before the tolerance was written,
    # and -2.0% at B.
    absorbed_power = 0.95 * 0.2 * 2700.0 * MEGAWATT + auxiliary_power
    limit = stellaris_points[point]["sudo_density_limit"]

    assert_allclose(limit, sudo_limit_of_the_paper(absorbed_power), rtol=SUDO_TOLERANCE)


@pytest.mark.parametrize(
    ("point", "volume_averaged_density", "published_ratio"),
    [("A", 3.17e20, 1.00), ("B", 4.21e20, 1.55)],
)
def test_sudo_ratio_of_table_5_is_not_that_of_the_plant(
    stellaris_points: dict[str, dict[str, jax.Array]],
    point: str,
    volume_averaged_density: float,
    published_ratio: float,
) -> None:
    # Section 2.3 of docs/validation.md. Table 5 divides the volume-averaged electron
    # density by its Sudo limit: 1.00 at point A and 1.55 at point B. The published density
    # over the plant's limit is 0.874 at A (-12.6%, known before the tolerance was written)
    # and 1.156 at B (-25.4%). The miss is recorded and the tolerance is not widened: the
    # test asserts that the ratio is below the published one by more than the tolerance.
    ratio = volume_averaged_density / stellaris_points[point]["sudo_density_limit"]

    assert ratio < (1.0 - SUDO_TOLERANCE) * published_ratio


def test_stellaris_b_fusion_power(stellaris_points: dict[str, dict[str, jax.Array]]) -> None:
    # Section 2.3 of docs/validation.md, a consistency check. Table 5: 2700 MW at point B.
    # Found: +0.75%.
    assert_allclose(stellaris_points["B"]["fusion_power"], 2700.0 * MEGAWATT, rtol=2e-2)


@pytest.mark.parametrize(("name", "process_value", "tolerance"), PROCESS_VALUES)
def test_plant_reproduces_process(
    helias: dict[str, jax.Array], name: str, process_value: float, tolerance: float
) -> None:
    assert_allclose(helias[name], process_value, rtol=tolerance)


def test_gap_between_coils_is_that_of_process(helias: dict[str, jax.Array]) -> None:
    # Section 21.1 of docs/validation.md: with `dmin` of the preset and the slopes of
    # Eq. (57) of Lion et al. (2021) the plant has the three lengths that PROCESS prints, at
    # the tolerance that was committed before PROCESS was run for them. PROCESS scales the
    # distance with the difference of the two radii of its coils, which both follow the major
    # radius in this input, and takes the gap as the distance less the toroidal thickness.
    thickness, gap = helias["coil_toroidal_thickness"], helias["coil_coil_gap"]

    assert_allclose(thickness, PROCESS_COIL_TOROIDAL_THICKNESS, rtol=1e-9)
    assert_allclose(gap, PROCESS_COIL_GAP, rtol=1e-9)
    assert_allclose(gap + thickness, PROCESS_COIL_DISTANCE, rtol=1e-9)


def test_the_form_of_process_gives_its_stress_from_the_field_of_the_plant(
    helias: dict[str, jax.Array],
) -> None:
    # A consistency check and not a validation: the two numbers of PROCESS were read,
    # and reproduced by hand from its formula, before the tolerance of 0.1% was written
    # in the plan of pull request 5 of release 3. PROCESS scales the force per length by
    # the ratios of the current and of the peak field (Lion et al. (2021), Eq. (42)), and
    # prints the stress and the force per volume of winding pack, whose area is its radial
    # width squared over the ratio of its sides, 1.2. The plant has not had that form since
    # pull request 10: it is evaluated here, from the current and the peak field of the
    # plant, and by validation/process_force_form.py.
    process_force_per_length = PROCESS_FORCE_DENSITY * PROCESS_WINDING_PACK_WIDTH**2 / 1.2
    form_of_process = (
        PROCESS_REFERENCE_FORCE_PER_LENGTH
        * (helias["coil_current"] / 13.06e6)
        * (helias["peak_coil_field"] / PROCESS_REFERENCE_PEAK_FIELD)
    )

    assert_allclose(form_of_process, process_force_per_length, rtol=1e-3)
    assert_allclose(form_of_process * 1.2 / PROCESS_WINDING_PACK_WIDTH, PROCESS_STRESS, rtol=1e-3)


def test_stress_of_the_plant_is_a_tenth_below_that_of_process(
    helias: dict[str, jax.Array],
) -> None:
    # The corrected form, by hand. The current is 13.06e6 * (5.5 / 5.6) * (22.0 / 22.2) =
    # 1.2711229e7 A, and the winding pack 0.5160829 m where that of the reference point is
    # 0.7589466 * 22.0 / 22.2 = 0.7521093 m at this size, with the same ratio:
    #   57.6e6 * (12.711229 / 13.06)^2 * (22.2 / 22.0) = 5.506067e7 N/m
    #   1 + 0.0622095 * ln(0.7521093 / 0.5160829) = 1.0234290
    #   5.506067e7 * 1.0234290 * 1.2 / 0.5160829 = 1.310271e8 Pa
    # PROCESS has 145.9 MPa: its force has followed the peak field of a winding pack that
    # is a third narrower.
    assert_allclose(helias["peak_winding_pack_stress"], 1.310271e8, rtol=1e-6)
    assert_allclose(helias["peak_winding_pack_stress"] / PROCESS_STRESS, 0.898, rtol=1e-3)


def test_quench_limit_without_a_field_is_that_of_process(helias: dict[str, jax.Array]) -> None:
    # The tables of the stellarator model of PROCESS have no field, so the limit is taken
    # without one, with the dump time of the plant and the fractions that the plant was
    # given. The tolerance of 10% was fixed in the plan of pull request 7 of release 3,
    # before either number existed.
    inputs = PROCESS_INPUTS
    limit = quench_current_density_limit(
        helias["dump_time"],
        inputs["quench_detection_time"],
        inputs["conductor_temperature"],
        inputs["hot_spot_temperature_limit"],
        inputs["copper_fraction"],
        inputs["helium_fraction"],
        inputs["superconductor_fraction"],
        inputs["residual_resistivity_ratio"],
        0.0,
    )

    assert_allclose(
        limit * inputs["superconductor_fraction"], PROCESS_QUENCH_CURRENT_DENSITY, rtol=1e-1
    )


def test_quench_limit_of_the_plant_is_below_that_of_process_and_below_the_design(
    helias: dict[str, jax.Array],
) -> None:
    # Reported only, in section 11.3 of docs/validation.md. The plant takes the limit at
    # its peak field of 12.8 T, where the resistivity of cold copper is four times that
    # without a field, so that its limit is a fifth below the one PROCESS prints. The
    # input of this run does not apply the limit of PROCESS: its winding pack carries
    # more than either code allows.
    superconductor_fraction = PROCESS_INPUTS["superconductor_fraction"]
    plant_limit = float(helias["quench_current_density_limit"]) * superconductor_fraction
    design_current_density = (
        float(helias["superconductor_current_density"]) * superconductor_fraction
    )

    assert design_current_density > PROCESS_QUENCH_CURRENT_DENSITY > plant_limit


def test_first_wall_area_is_that_of_process_before_it_removes_the_divertor(
    helias: dict[str, jax.Array],
) -> None:
    # PROCESS prints the wall area less the fraction that the divertor covers, which
    # it takes as its divertor area over that printed wall area. `first_wall_area`
    # does not subtract openings, as its documentation says, so it is compared with
    # the area before the subtraction, at the tolerance fixed for the wall area.
    divertor_fraction = PROCESS_DIVERTOR_AREA / PROCESS_FIRST_WALL_AREA
    process_whole_wall_area = PROCESS_FIRST_WALL_AREA / (1.0 - divertor_fraction)

    assert_allclose(helias["first_wall_area"], process_whole_wall_area, rtol=1e-2)


def test_density_limit_is_that_of_process_for_the_line_average_and_the_absorbed_power(
    helias: dict[str, jax.Array],
) -> None:
    # PROCESS evaluates the same scaling with its power lost by transport, and then
    # multiplies it by its ratio of volume-averaged to line-averaged density, to print a
    # limit on the volume average. `sudo_density_limit` is the limit on the line average,
    # with the absorbed power, so the printed value is converted back with the two
    # densities that PROCESS prints, and to the absorbed power with the square root of
    # the two powers that it prints. The second conversion was chosen after the result
    # was known (docs/validation.md, section 1). The comparison is at the tolerance fixed
    # for the density limit.
    process_absorbed_power_limit = (
        PROCESS_SUDO_DENSITY_LIMIT
        * PROCESS_LINE_AVERAGED_DENSITY
        / PROCESS_ELECTRON_DENSITY
        * np.sqrt(PROCESS_HEATING_POWER / PROCESS_LOSS_POWER)
    )

    assert_allclose(helias["sudo_density_limit"], process_absorbed_power_limit, rtol=6e-2)


def test_radial_build_is_the_inboard_build_of_process() -> None:
    # PROCESS: 1.98304 m required between the plasma and the centre line of the coil
    # on the inboard side, and 1.88192 m available.
    inboard = stellarator_plant().evaluate({**PROCESS_INPUTS, **PROCESS_INBOARD_BUILD})

    assert_allclose(inboard["required_coil_distance"], 1.983041473235, rtol=2e-2)
    assert_allclose(inboard["coil_plasma_distance"], 1.881918414765, rtol=2e-2)


def test_radiation_is_below_that_of_process(helias: dict[str, jax.Array]) -> None:
    # PROCESS adds line radiation and synchrotron radiation, which release 1 leaves
    # out (docs/decisions/release-1.md).
    assert helias["bremsstrahlung_power"] < PROCESS_RADIATED_POWER
