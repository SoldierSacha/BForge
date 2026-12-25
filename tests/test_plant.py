"""Tests of the assembly of the plant models into a stellarator plant.

The plant adds no physics, so the field invariants CLAUDE.md lists do not apply: it
has no divergence, no symmetry and no far-field limit. What must hold is that every
quantity is the value its model gives for the quantities it is computed from, that
these are the quantities of the model's equation, that the plant asks for the inputs it
should and no others, and that derivatives pass through it. Its values are compared
with a published design and with the PROCESS code in ``tests/test_plant_validation.py``.
"""

import inspect
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import bforge
from bforge import KEV, YEAR, stellarator_plant

# A plant of the size of HELIAS 5-B. The values need only be physical: every test
# here compares the plant with a direct call of a model on the same numbers.
PLANT_INPUTS = {
    "major_radius": 22.0,
    "minor_radius": 1.8,
    "magnetic_field_strength": 5.5,
    "rotational_transform": 0.9,
    "confinement_enhancement": 1.2,
    "core_electron_density": 2.8e20,
    "core_ion_density": 2.5e20,
    "core_deuterium_density": 1.1e20,
    "core_tritium_density": 1.1e20,
    "core_electron_temperature": 15.0 * KEV,
    "core_ion_temperature": 14.0 * KEV,
    "density_peaking": 0.35,
    "temperature_peaking": 1.2,
    "effective_charge": 1.4,
    "alpha_heating_fraction": 0.95,
    "auxiliary_heating_power": 2.0e7,
    "installed_heating_power": 5.0e7,
    "reference_major_radius": 22.2,
    "reference_minor_radius": 1.8,
    "reference_plasma_surface_area": 1950.0,
    "reference_coil_plasma_distance": 1.9,
    "coil_plasma_distance_slope": -1.6,
    "reference_coil_coil_distance": 1.1,
    "coil_coil_gap_radial_slope": -0.3,
    "coil_coil_gap_toroidal_slope": -0.9,
    "reference_coil_current": 13.0e6,
    "reference_magnetic_field_strength": 5.6,
    "reference_coil_major_radius": 22.2,
    "reference_coil_minor_radius": 4.7,
    "reference_coil_set_inductance": 1.6e-3,
    "reference_winding_pack_width": 0.7,
    "reference_winding_pack_ratio": 1.2,
    "inductance_slope": -0.2,
    "reference_peak_force_per_length": 6.0e7,
    "peak_force_slope": -0.06,
    "peak_field_ratio_exponent": 1.1,
    "peak_field_offset": 0.025,
    "peak_field_slope": 0.056,
    "coil_count": 50.0,
    "winding_pack_width": 0.8,
    "winding_pack_ratio": 1.2,
    "superconductor_fraction": 0.1,
    "conductor_temperature": 4.2,
    "conductor_strain": -0.005,
    "conductor_current": 1.0e5,
    "dump_voltage": 1.0e4,
    "quench_detection_time": 3.0,
    "hot_spot_temperature_limit": 150.0,
    "copper_fraction": 0.3,
    "helium_fraction": 0.15,
    "residual_resistivity_ratio": 100.0,
    "coil_case_thickness": 0.06,
    "winding_pack_insulation_thickness": 0.01,
    "scrape_off_thickness": 0.25,
    "first_wall_thickness": 0.05,
    "blanket_thickness": 0.7,
    "shield_thickness": 0.5,
    "vessel_thickness": 0.35,
    "vessel_coil_gap": 0.025,
    "wall_load_peaking": 1.6,
    "full_power_time": 30.0 * YEAR,
    "blanket_energy_multiplication": 1.18,
    "coolant_pumping_fraction": 0.06,
    "thermal_efficiency": 0.4,
    "heating_efficiency": 0.5,
    "cryogenic_heat_load": 1.0e5,
    "cryogenic_efficiency": 0.13,
    "base_electric_power": 1.0e8,
    "plant_availability": 0.75,
    "blanket_fluence_limit": 15.0e6 * YEAR,
    "fixed_charge_rate": 0.078 / YEAR,
    "capitalization_factor": 1.06,
    "construction_time": 6.0 * YEAR,
}

# The quantities whose model is the public function of the same name.
QUANTITIES_NAMED_AFTER_THEIR_MODEL = (
    "fusion_power",
    "thermal_energy",
    "sudo_density_limit",
    "plasma_beta",
    "bremsstrahlung_power",
    "plasma_surface_area",
    "first_wall_area",
    "coil_plasma_distance",
    "coil_thickness",
    "required_coil_distance",
    "coil_toroidal_thickness",
    "coil_coil_gap",
    "coil_current",
    "peak_coil_field",
    "superconductor_current_density",
    "coil_set_inductance",
    "stored_magnetic_energy",
    "dump_time",
    "quench_current_density_limit",
    "peak_force_per_length",
    "peak_winding_pack_stress",
    "neutron_wall_load",
    "coil_neutron_fluence",
    "thermal_power",
    "coolant_pumping_power",
    "gross_electric_power",
    "heating_electric_power",
    "cryogenic_electric_power",
    "net_electric_power",
    "blanket_volume",
    "shield_volume",
    "coil_volume",
    "structure_volume",
    "fusion_island_volume",
    "fusion_island_cost",
    "direct_capital_cost",
    "capital_cost",
    "operating_cost",
    "cost_of_electricity",
)

# What the model of each quantity of the plant takes, in the order of its arguments: the
# quantities in its equation, by their names in ``docs/quantities.md``. `assemble` gives a
# parameter the quantity of its name, so a model whose parameter has the name of another
# quantity of the same unit takes that one. The table is therefore written by hand from the
# equations, and not read from the models.
QUANTITIES_IN_THE_EQUATION_OF_A_MODEL = {
    "plasma_volume": ("major_radius", "minor_radius"),
    "fusion_power": (
        "plasma_volume",
        "core_deuterium_density",
        "core_tritium_density",
        "core_ion_temperature",
        "density_peaking",
        "temperature_peaking",
    ),
    "thermal_energy": (
        "plasma_volume",
        "core_electron_density",
        "core_ion_density",
        "core_electron_temperature",
        "core_ion_temperature",
        "density_peaking",
        "temperature_peaking",
    ),
    "line_averaged_density": ("core_electron_density", "density_peaking"),
    # The power lost by transport, for the confinement time of ISS04.
    "heating_power": (
        "thermal_energy",
        "minor_radius",
        "major_radius",
        "line_averaged_density",
        "magnetic_field_strength",
        "rotational_transform",
        "confinement_enhancement",
    ),
    "absorbed_power": ("heating_power", "bremsstrahlung_power"),
    "required_heating_power": (
        "heating_power",
        "bremsstrahlung_power",
        "fusion_power",
        "alpha_heating_fraction",
    ),
    "sudo_density_limit": (
        "absorbed_power",
        "magnetic_field_strength",
        "major_radius",
        "minor_radius",
    ),
    "plasma_beta": ("thermal_energy", "plasma_volume", "magnetic_field_strength"),
    # The electrons radiate, at their own temperature.
    "bremsstrahlung_power": (
        "plasma_volume",
        "core_electron_density",
        "core_electron_temperature",
        "effective_charge",
        "density_peaking",
        "temperature_peaking",
    ),
    "plasma_surface_area": (
        "major_radius",
        "minor_radius",
        "reference_major_radius",
        "reference_minor_radius",
        "reference_plasma_surface_area",
    ),
    "first_wall_area": ("plasma_surface_area", "minor_radius", "scrape_off_thickness"),
    "coil_plasma_distance": (
        "major_radius",
        "minor_radius",
        "reference_major_radius",
        "reference_minor_radius",
        "reference_coil_plasma_distance",
        "coil_plasma_distance_slope",
    ),
    "coil_thickness": (
        "winding_pack_width",
        "coil_case_thickness",
        "winding_pack_insulation_thickness",
    ),
    "required_coil_distance": (
        "scrape_off_thickness",
        "first_wall_thickness",
        "blanket_thickness",
        "shield_thickness",
        "vessel_thickness",
        "vessel_coil_gap",
        "coil_thickness",
    ),
    "coil_toroidal_thickness": (
        "winding_pack_width",
        "winding_pack_ratio",
        "coil_case_thickness",
        "winding_pack_insulation_thickness",
    ),
    "coil_coil_gap": (
        "major_radius",
        "reference_major_radius",
        "coil_thickness",
        "coil_toroidal_thickness",
        "reference_coil_coil_distance",
        "coil_coil_gap_radial_slope",
        "coil_coil_gap_toroidal_slope",
    ),
    "coil_major_radius": ("major_radius", "reference_major_radius", "reference_coil_major_radius"),
    "coil_minor_radius": ("major_radius", "reference_major_radius", "reference_coil_minor_radius"),
    "coil_current": (
        "magnetic_field_strength",
        "major_radius",
        "reference_coil_current",
        "reference_magnetic_field_strength",
        "reference_major_radius",
    ),
    "peak_coil_field": (
        "coil_current",
        "coil_count",
        "major_radius",
        "winding_pack_width",
        "winding_pack_ratio",
        "reference_major_radius",
        "reference_coil_major_radius",
        "reference_coil_minor_radius",
        "reference_winding_pack_ratio",
        "peak_field_offset",
        "peak_field_slope",
        "peak_field_ratio_exponent",
    ),
    "superconductor_current_density": (
        "coil_current",
        "winding_pack_width",
        "winding_pack_ratio",
        "superconductor_fraction",
    ),
    "critical_current_density": ("peak_coil_field", "conductor_temperature", "conductor_strain"),
    "coil_set_inductance": (
        "major_radius",
        "coil_minor_radius",
        "winding_pack_width",
        "winding_pack_ratio",
        "reference_major_radius",
        "reference_coil_minor_radius",
        "reference_winding_pack_width",
        "reference_winding_pack_ratio",
        "reference_coil_set_inductance",
        "inductance_slope",
    ),
    "stored_magnetic_energy": ("coil_current", "coil_set_inductance"),
    # The current is that of one turn.
    "dump_time": ("stored_magnetic_energy", "coil_count", "conductor_current", "dump_voltage"),
    "quench_current_density_limit": (
        "dump_time",
        "quench_detection_time",
        "conductor_temperature",
        "hot_spot_temperature_limit",
        "copper_fraction",
        "helium_fraction",
        "superconductor_fraction",
        "residual_resistivity_ratio",
        "peak_coil_field",
    ),
    "peak_force_per_length": (
        "coil_current",
        "major_radius",
        "winding_pack_width",
        "winding_pack_ratio",
        "reference_coil_current",
        "reference_major_radius",
        "reference_winding_pack_width",
        "reference_winding_pack_ratio",
        "reference_peak_force_per_length",
        "peak_force_slope",
    ),
    "peak_winding_pack_stress": (
        "peak_force_per_length",
        "winding_pack_width",
        "winding_pack_ratio",
    ),
    "neutron_wall_load": ("fusion_power", "first_wall_area", "wall_load_peaking"),
    "coil_neutron_fluence": (
        "neutron_wall_load",
        "first_wall_thickness",
        "blanket_thickness",
        "shield_thickness",
        "coil_case_thickness",
        "full_power_time",
    ),
    "thermal_power": ("fusion_power", "auxiliary_heating_power", "blanket_energy_multiplication"),
    # The heat deposited in the coolant, which is more than the fusion power.
    "coolant_pumping_power": ("thermal_power", "coolant_pumping_fraction"),
    "gross_electric_power": ("thermal_power", "coolant_pumping_power", "thermal_efficiency"),
    # The power delivered to the plasma, and not that of the systems installed.
    "heating_electric_power": ("auxiliary_heating_power", "heating_efficiency"),
    "cryogenic_electric_power": (
        "cryogenic_heat_load",
        "conductor_temperature",
        "cryogenic_efficiency",
    ),
    "net_electric_power": (
        "gross_electric_power",
        "heating_electric_power",
        "coolant_pumping_power",
        "cryogenic_electric_power",
        "base_electric_power",
    ),
    "blanket_volume": (
        "major_radius",
        "minor_radius",
        "scrape_off_thickness",
        "first_wall_thickness",
        "blanket_thickness",
    ),
    "shield_volume": (
        "major_radius",
        "minor_radius",
        "scrape_off_thickness",
        "coil_major_radius",
        "coil_minor_radius",
        "winding_pack_width",
        "blanket_volume",
    ),
    "coil_volume": (
        "coil_count",
        "winding_pack_width",
        "winding_pack_ratio",
        "coil_minor_radius",
        "peak_coil_field",
    ),
    "structure_volume": (
        "coil_major_radius",
        "coil_minor_radius",
        "winding_pack_width",
        "coil_volume",
    ),
    "fusion_island_volume": ("coil_major_radius", "coil_minor_radius", "winding_pack_width"),
    # The heating systems are bought at the power installed.
    "fusion_island_cost": (
        "thermal_power",
        "coil_volume",
        "shield_volume",
        "structure_volume",
        "blanket_volume",
        "installed_heating_power",
    ),
    "direct_capital_cost": (
        "fusion_island_cost",
        "fusion_island_volume",
        "thermal_power",
        "net_electric_power",
    ),
    "capital_cost": ("direct_capital_cost", "capitalization_factor", "construction_time"),
    "operating_cost": (
        "blanket_volume",
        "neutron_wall_load",
        "installed_heating_power",
        "net_electric_power",
        "plant_availability",
        "blanket_fluence_limit",
        "fixed_charge_rate",
        "capitalization_factor",
        "construction_time",
    ),
    "cost_of_electricity": (
        "capital_cost",
        "operating_cost",
        "net_electric_power",
        "fixed_charge_rate",
        "plant_availability",
    ),
}


@pytest.fixture(scope="module")
def plant_values() -> dict[str, jax.Array]:
    return stellarator_plant().evaluate(PLANT_INPUTS)


def test_plant_asks_for_exactly_the_inputs_of_a_design() -> None:
    assert set(stellarator_plant().inputs) == set(PLANT_INPUTS)


@pytest.mark.parametrize("name", QUANTITIES_NAMED_AFTER_THEIR_MODEL)
def test_quantity_is_the_value_of_the_model_of_its_name(
    plant_values: dict[str, jax.Array], name: str
) -> None:
    model = getattr(bforge, name)
    parameters = inspect.signature(model).parameters

    expected = model(*(plant_values[parameter] for parameter in parameters))

    assert_allclose(plant_values[name], expected, rtol=1e-14)


@pytest.mark.parametrize("name", stellarator_plant().outputs)
def test_model_takes_the_quantities_of_its_equation(name: str) -> None:
    # The test above reads the names from the model, and passes where one of them is wrong. A
    # comparison of values passes where the two quantities are equal in the plant of these
    # tests, as the minor radius and its reference value are.
    taken = stellarator_plant()._arguments[name]

    assert taken == QUANTITIES_IN_THE_EQUATION_OF_A_MODEL[name]


def test_plasma_volume_is_that_of_a_torus(plant_values: dict[str, jax.Array]) -> None:
    assert_allclose(plant_values["plasma_volume"], bforge.torus_volume(22.0, 1.8), rtol=1e-14)


def test_line_average_is_that_of_the_electron_density(
    plant_values: dict[str, jax.Array],
) -> None:
    expected = bforge.line_averaged_density(2.8e20, 0.35)

    assert_allclose(plant_values["line_averaged_density"], expected, rtol=1e-14)


def test_transport_loss_is_that_of_the_iss04_scaling(plant_values: dict[str, jax.Array]) -> None:
    expected = bforge.iss04_loss_power(
        plant_values["thermal_energy"],
        1.8,
        22.0,
        plant_values["line_averaged_density"],
        5.5,
        0.9,
        1.2,
    )

    assert_allclose(plant_values["heating_power"], expected, rtol=1e-14)


def test_density_limit_takes_the_absorbed_power(plant_values: dict[str, jax.Array]) -> None:
    # Sudo et al., Nucl. Fusion 30, 11 (1990), Eq. (17), p. 16: n_c = 0.25e20
    # sqrt(P B / (R a**2)) m^-3, with P the absorbed power in MW (p. 12), here at 5.5 T,
    # 22 m and 1.8 m. In steady state the absorbed power is what the plasma loses by
    # transport and by radiation (Lion et al., Fusion Eng. Des. 214, 114868 (2025),
    # Eq. (A.2)).
    absorbed_power = plant_values["heating_power"] + plant_values["bremsstrahlung_power"]

    expected = 0.25e20 * jnp.sqrt(absorbed_power / 1.0e6 * 5.5 / (22.0 * 1.8**2))

    assert_allclose(plant_values["absorbed_power"], absorbed_power, rtol=1e-14)
    assert_allclose(plant_values["sudo_density_limit"], expected, rtol=1e-14)


def test_required_heating_power_closes_the_power_balance_of_the_plasma(
    plant_values: dict[str, jax.Array],
) -> None:
    # Lion et al., Fusion Eng. Des. 214, 114868 (2025), Eq. (A.2): the heating from
    # outside that a steady plasma needs is what it loses by transport and radiation
    # less the alpha heating. It is not the heating power the plant delivers, which
    # is an input.
    expected = bforge.auxiliary_heating_power(
        plant_values["heating_power"],
        plant_values["bremsstrahlung_power"],
        plant_values["fusion_power"],
        0.95,
    )

    assert_allclose(plant_values["required_heating_power"], expected, rtol=1e-14)
    assert_allclose(plant_values["auxiliary_heating_power"], 2.0e7, rtol=1e-14)


def test_critical_current_density_is_that_of_nb3sn(plant_values: dict[str, jax.Array]) -> None:
    expected = bforge.nb3sn_critical_current_density(plant_values["peak_coil_field"], 4.2, -0.005)

    assert_allclose(plant_values["critical_current_density"], expected, rtol=1e-14)


def test_coils_grow_with_the_plasma(plant_values: dict[str, jax.Array]) -> None:
    # The coils keep their shape when the device is resized, as `peak_coil_field`
    # assumes (Lion et al., Nucl. Fusion 61, 126021 (2021), Eqs. (37) to (39)): here
    # the plasma is 22.0 / 22.2 of its reference size.
    assert_allclose(plant_values["coil_major_radius"], 22.2 * 22.0 / 22.2, rtol=1e-14)
    assert_allclose(plant_values["coil_minor_radius"], 4.7 * 22.0 / 22.2, rtol=1e-14)


def test_stored_energy_is_that_of_the_resized_coil_set(plant_values: dict[str, jax.Array]) -> None:
    # The plant is 22.0 / 22.2 of its reference size and has 5.5 / 5.6 of its
    # reference field. The coils keep their shape, so the inductance of Lion et al.,
    # Nucl. Fusion 61, 126021 (2021), Eq. (51), grows as the size, and the current of
    # each coil as the field times the size, Eq. (36). The winding pack is 0.8 m wide
    # where that of the reference point, at this size, would be 0.7 * 22.0 / 22.2 m, and
    # its ratio is the same, so its geometric mean distance has grown as its width, and
    # the inductance has fallen by 0.2 for each unit of the logarithm. The energy is
    # L I^2 / 2:
    #   ln(0.8 / 0.7 * 22.2 / 22.0) = 0.1425812
    #   L = 1.6e-3 * 22.0 / 22.2 * (1 - 0.2 * 0.1425812) = 1.540371e-3 H
    #   I = 13.0e6 * (5.5 / 5.6) * (22.0 / 22.2) = 1.265283e7 A
    #   W = 0.5 * L * I^2 = 1.233022e11 J
    size_ratio = 22.0 / 22.2
    expected_inductance = 1.6e-3 * size_ratio * (1.0 - 0.2 * np.log(0.8 / 0.7 / size_ratio))
    expected_current = 13.0e6 * (5.5 / 5.6) * size_ratio

    assert_allclose(plant_values["coil_set_inductance"], expected_inductance, rtol=1e-12)
    assert_allclose(
        plant_values["stored_magnetic_energy"],
        0.5 * expected_inductance * expected_current**2,
        rtol=1e-12,
    )
    assert_allclose(plant_values["stored_magnetic_energy"], 1.233022e11, rtol=1e-6)


def test_stored_energy_grows_as_the_cube_of_the_size_and_the_square_of_the_field() -> None:
    # W = L I^2 / 2 with L proportional to the size and I to the field times the size,
    # so the logarithmic derivative of the energy is 3 with respect to the major
    # radius and 2 with respect to the field strength: a field energy density
    # B^2 / (2 mu_0) in a volume. That holds for a device enlarged as a whole, with its
    # winding packs.
    plant = stellarator_plant()

    def log_stored_energy(log_major_radius: jax.Array, log_field_strength: jax.Array) -> jax.Array:
        inputs: dict[str, jax.Array | float] = {
            **PLANT_INPUTS,
            "major_radius": jnp.exp(log_major_radius),
            "winding_pack_width": 0.8 / 22.0 * jnp.exp(log_major_radius),
            "magnetic_field_strength": jnp.exp(log_field_strength),
        }
        return jnp.log(plant.evaluate(inputs)["stored_magnetic_energy"])

    size_exponent, field_exponent = jax.grad(log_stored_energy, argnums=(0, 1))(
        jnp.log(22.0), jnp.log(5.5)
    )

    assert_allclose(size_exponent, 3.0, rtol=1e-12)
    assert_allclose(field_exponent, 2.0, rtol=1e-12)


def test_dump_time_is_that_of_the_stored_energy_at_the_dump_voltage(
    plant_values: dict[str, jax.Array],
) -> None:
    # The stored energy is 1.233022e11 J, as above, in 50 coils that are each discharged
    # at 10 kV through a conductor of 100 kA. The current decays with
    # 2 W / (N U I) = 2 * 1.233022e11 / (50 * 1e4 * 1e5) = 4.932086 s (Lion et al., Nucl.
    # Fusion 61, 126021 (2021), Eqs. (50) and (52)).
    assert_allclose(plant_values["dump_time"], 4.932086, rtol=1e-6)


def test_quench_limit_takes_the_dump_time_and_the_peak_field_of_the_plant(
    plant_values: dict[str, jax.Array],
) -> None:
    expected = bforge.quench_current_density_limit(
        4.932086, 3.0, 4.2, 150.0, 0.3, 0.15, 0.1, 100.0, 11.418112
    )

    assert_allclose(plant_values["quench_current_density_limit"], expected, rtol=1e-6)


def test_quench_limit_falls_as_a_larger_plant_takes_longer_to_discharge() -> None:
    # At a given voltage and conductor current the dump time follows the stored energy,
    # which grows as the cube of the size of a device enlarged with its winding packs. The
    # current density that a quench allows goes
    # as (tau / 2 + t_d)^(-1/2), here with tau = 4.932086 s and t_d = 3 s, and falls
    # further because the peak field, and with it the resistivity of the copper, grows
    # with the size.
    plant = stellarator_plant()

    def log_quantity(name: str) -> Callable[[jax.Array], jax.Array]:
        def evaluate(log_major_radius: jax.Array) -> jax.Array:
            inputs: dict[str, jax.Array | float] = {
                **PLANT_INPUTS,
                "major_radius": jnp.exp(log_major_radius),
                "winding_pack_width": 0.8 / 22.0 * jnp.exp(log_major_radius),
            }
            return jnp.log(plant.evaluate(inputs)[name])

        return evaluate

    time_exponent = jax.grad(log_quantity("dump_time"))(jnp.log(22.0))
    limit_exponent = jax.grad(log_quantity("quench_current_density_limit"))(jnp.log(22.0))

    assert_allclose(time_exponent, 3.0, rtol=1e-12)
    without_the_field = -0.5 * 3.0 * (0.5 * 4.932086) / (0.5 * 4.932086 + 3.0)
    assert float(limit_exponent) < without_the_field
    assert float(limit_exponent) > 1.5 * without_the_field


def test_hot_spot_temperature_enters_as_an_extra_model_without_new_inputs(
    plant_values: dict[str, jax.Array],
) -> None:
    plant = stellarator_plant({"hot_spot_temperature": bforge.hot_spot_temperature})
    values = plant.evaluate(PLANT_INPUTS)

    expected = bforge.hot_spot_temperature(
        plant_values["superconductor_current_density"],
        plant_values["dump_time"],
        3.0,
        4.2,
        0.3,
        0.15,
        0.1,
        100.0,
        plant_values["peak_coil_field"],
    )

    assert set(plant.inputs) == set(PLANT_INPUTS)
    assert_allclose(values["hot_spot_temperature"], expected, rtol=1e-14)
    # The current density of this plant is below the one that a quench allows, so its
    # hot spot stays below the temperature limit of 150 K.
    assert float(values["superconductor_current_density"]) < float(
        values["quench_current_density_limit"]
    )
    assert 4.2 < float(values["hot_spot_temperature"]) < 150.0


def test_stress_is_that_of_the_resized_coil_set(plant_values: dict[str, jax.Array]) -> None:
    # The coil current is 13.0e6 * (5.5 / 5.6) * (22.0 / 22.2) = 1.265283e7 A, as above.
    # The coils are 22.0 / 22.2 of their reference size, so their radii are 22.0 m and
    # 4.657658 m, and the peak field of `peak_coil_field` is, by hand,
    #   mu_0 * 50 * 1.265283e7 / (2 pi (22.0 - 4.657658)) = 7.295918 T
    #   7.295918 * (0.025 + 0.056 * 22.0 / 0.8) = 11.418112 T
    # The largest force per length is the reference one times the squared ratio of the
    # currents over that of the sizes, less 0.06 of it for each unit of the logarithm by
    # which the winding pack has grown, 0.1425812 as above. The stress is that force over
    # the toroidal width of the winding pack, 0.8 m / 1.2 (Lion et al., Nucl. Fusion 61,
    # 126021 (2021), Eqs. (41) and (45)):
    #   6.0e7 * (1.265283e7 / 13.0e6)^2 * (22.2 / 22.0) = 5.735487e7 N/m
    #   5.735487e7 * (1 - 0.06 * 0.1425812) = 5.686420e7 N/m
    #   5.686420e7 * 1.2 / 0.8 = 8.529631e7 Pa
    assert_allclose(plant_values["peak_coil_field"], 11.418112, rtol=1e-6)
    assert_allclose(plant_values["peak_force_per_length"], 5.686420e7, rtol=1e-6)
    assert_allclose(plant_values["peak_winding_pack_stress"], 8.529631e7, rtol=1e-6)


def test_stress_grows_as_the_square_of_the_field_and_falls_with_the_winding_pack() -> None:
    # The force per length is a coil current times a field, and both follow the field
    # strength, so the stress is quadratic in it. A narrower winding pack is pressed
    # harder twice over: the force bears on a narrower side, and the force of the coil on
    # itself is a little larger. The force is 1 - 0.06 x of its reference value with
    # x = 0.1425812, as above, so the logarithmic derivative with respect to the width is
    # -(1 + 0.06 / (1 - 0.06 x)). Were the force to follow the peak field, 0.06 would be
    # 0.98.
    plant = stellarator_plant()

    def log_stress(log_field_strength: jax.Array, log_width: jax.Array) -> jax.Array:
        inputs: dict[str, jax.Array | float] = {
            **PLANT_INPUTS,
            "magnetic_field_strength": jnp.exp(log_field_strength),
            "winding_pack_width": jnp.exp(log_width),
        }
        return jnp.log(plant.evaluate(inputs)["peak_winding_pack_stress"])

    field_exponent, width_exponent = jax.grad(log_stress, argnums=(0, 1))(
        jnp.log(5.5), jnp.log(0.8)
    )

    assert_allclose(field_exponent, 2.0, rtol=1e-12)
    growth = np.log(0.8 / 0.7 * 22.2 / 22.0)
    assert_allclose(width_exponent, -(1.0 + 0.06 / (1.0 - 0.06 * growth)), rtol=1e-12)


def test_net_electric_power_falls_by_each_watt_of_base_load() -> None:
    # The base load is subtracted once and enters nothing else, so the derivative is
    # exactly -1: a wrong sign or a load counted twice would fail.
    plant = stellarator_plant()

    def net_electric_power(base_electric_power: jax.Array) -> jax.Array:
        inputs: dict[str, jax.Array | float] = {
            **PLANT_INPUTS,
            "base_electric_power": base_electric_power,
        }
        return plant.evaluate(inputs)["net_electric_power"]

    assert_allclose(jax.grad(net_electric_power)(jnp.asarray(1.0e8)), -1.0, rtol=1e-14)


def test_every_derivative_of_the_cost_of_electricity_is_finite() -> None:
    plant = stellarator_plant()
    inputs = {name: jnp.asarray(value) for name, value in PLANT_INPUTS.items()}

    gradient = jax.grad(lambda values: plant.evaluate(values)["cost_of_electricity"])(inputs)

    assert set(gradient) == set(PLANT_INPUTS)
    assert all(bool(jnp.isfinite(derivative)) for derivative in gradient.values())


@pytest.mark.parametrize("cost_name", ["fusion_island_cost", "direct_capital_cost"])
def test_costs_of_a_plant_without_tritium_or_heating_have_finite_derivatives(
    cost_name: str,
) -> None:
    # Without tritium and without heating the plant has no thermal power, and the costs
    # that go as its power 0.6 have an infinite slope with it, for which zero is taken.
    # Their derivatives with every input are then finite, and those with the size of the
    # plasma, which sets the volumes, are the central differences with a step of 1e-5 of
    # the input. The peaking of the density enters through the power alone.
    plant = stellarator_plant()
    point = {name: jnp.asarray(float(value)) for name, value in PLANT_INPUTS.items()}
    point |= {"core_tritium_density": jnp.asarray(0.0), "auxiliary_heating_power": jnp.asarray(0.0)}
    cost = jax.jit(lambda inputs: plant.evaluate(inputs)[cost_name])

    slope = jax.grad(cost)(point)

    assert all(np.isfinite(float(part)) for part in slope.values())
    assert_allclose(slope["density_peaking"], 0.0, atol=0.0)
    for name in ("major_radius", "minor_radius"):
        step = 1.0e-5 * float(point[name])
        raised = cost({**point, name: point[name] + step})
        lowered = cost({**point, name: point[name] - step})
        assert_allclose(slope[name], (raised - lowered) / (2.0 * step), rtol=1e-6)


def test_an_extra_model_adds_a_quantity(plant_values: dict[str, jax.Array]) -> None:
    def negative_net_electric_power(net_electric_power: jax.Array) -> jax.Array:
        return -net_electric_power

    plant = stellarator_plant({"negative_net_electric_power": negative_net_electric_power})
    values = plant.evaluate(PLANT_INPUTS)

    assert_allclose(
        values["negative_net_electric_power"], -plant_values["net_electric_power"], rtol=1e-14
    )


def test_an_extra_model_replaces_the_model_of_its_name() -> None:
    def plasma_volume(reference_plasma_volume: jax.Array) -> jax.Array:
        return reference_plasma_volume

    plant = stellarator_plant({"plasma_volume": plasma_volume})
    values = plant.evaluate({**PLANT_INPUTS, "reference_plasma_volume": 1400.0})

    assert "reference_plasma_volume" in plant.inputs
    assert_allclose(values["plasma_volume"], 1400.0, rtol=1e-14)
    assert_allclose(
        values["thermal_energy"],
        bforge.thermal_energy(1400.0, 2.8e20, 2.5e20, 15.0 * KEV, 14.0 * KEV, 0.35, 1.2),
        rtol=1e-14,
    )


def test_rebco_models_replace_the_critical_current_and_add_the_temperature_margin(
    plant_values: dict[str, jax.Array],
) -> None:
    # The two functions of REBCO take the plant's names, so they enter as models: the
    # strain of the Nb3Sn strand is then no longer an input.
    plant = stellarator_plant(
        {
            "critical_current_density": bforge.rebco_critical_current_density,
            "temperature_margin": bforge.rebco_temperature_margin,
        }
    )
    inputs = {name: value for name, value in PLANT_INPUTS.items() if name != "conductor_strain"}
    values = plant.evaluate({**inputs, "conductor_temperature": 20.0})

    assert set(plant.inputs) == set(inputs)
    assert_allclose(values["peak_coil_field"], plant_values["peak_coil_field"], rtol=1e-14)
    assert_allclose(
        values["critical_current_density"],
        bforge.rebco_critical_current_density(values["peak_coil_field"], 20.0),
        rtol=1e-14,
    )
    assert_allclose(
        values["temperature_margin"],
        bforge.rebco_temperature_margin(
            values["peak_coil_field"], 20.0, values["superconductor_current_density"]
        ),
        rtol=1e-14,
    )
    assert float(values["temperature_margin"]) > 0.0
