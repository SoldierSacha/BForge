import inspect
from collections.abc import Callable
from importlib.resources import files

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import ArrayLike
from numpy.testing import assert_allclose

import bforge

# The parameters by which a public function takes the current of a coil, in A.
CURRENT_PARAMETERS = {"coil_current", "reference_coil_current", "coil_currents"}

# A circle of radius 2 m about the z axis, as Fourier coefficients, and a set of two
# such circles 0.5 m apart. A square filament of side sqrt(2) m, and a point off every
# conductor.
CIRCLE = [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]]
TWO_CIRCLES = [CIRCLE, [[0.0, 0.0, 0.5], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]]]
SQUARE = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]
FIELD_POINT = [[0.3, 0.2, 0.5]]

# Every public function that takes a current, called with the given current, in A, in
# every coil of a set, and with fixed values of its other arguments.
CALLS_WITH_A_CURRENT: dict[str, Callable[[ArrayLike], jax.Array]] = {
    "coil_current": lambda current: bforge.coil_current(5.0, 20.0, current, 5.5, 22.0),
    "coil_set_magnetic_energy": lambda current: bforge.coil_set_magnetic_energy(
        [[2.0, 0.5], [0.5, 3.0]], jnp.full(2, current)
    ),
    "curve_force_per_length": lambda current: bforge.curve_force_per_length(
        CIRCLE, 16, current, [[0.0, 0.0, 2.0]]
    ),
    "curve_self_force_per_length": lambda current: bforge.curve_self_force_per_length(
        CIRCLE, 16, current, 0.05
    ),
    "curve_self_magnetic_field": lambda current: bforge.curve_self_magnetic_field(
        CIRCLE, 16, current, 0.05
    ),
    "curve_set_deviation_sensitivity": lambda current: bforge.curve_set_deviation_sensitivity(
        [[[0.0, 0.0, 0.8], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]],
        8,
        jnp.full(1, current),
        1,
        [[[1.0, 0.0]], [[0.3, 0.3]]],
        4,
        2,
        1.0,
    ),
    "curve_set_force_per_length": lambda current: bforge.curve_set_force_per_length(
        TWO_CIRCLES, 16, jnp.full(2, current), 0.05
    ),
    "curve_set_magnetic_field": lambda current: bforge.curve_set_magnetic_field(
        TWO_CIRCLES, 16, jnp.full(2, current), FIELD_POINT
    ),
    "filament_magnetic_field": lambda current: bforge.filament_magnetic_field(
        FIELD_POINT, SQUARE, current
    ),
    "filament_vector_potential": lambda current: bforge.filament_vector_potential(
        FIELD_POINT, SQUARE, current
    ),
    "loop_magnetic_field": lambda current: bforge.loop_magnetic_field(FIELD_POINT, 1.0, current),
    "loop_vector_potential": lambda current: bforge.loop_vector_potential(
        FIELD_POINT, 1.0, current
    ),
    "peak_coil_field": lambda current: bforge.peak_coil_field(
        current, 50, 22.2, 0.8, 1.2, 22.2, 22.2, 4.7, 1.2, 0.0254, 0.0561, 1.0
    ),
    "peak_force_per_length": lambda current: bforge.peak_force_per_length(
        current, 22.0, 0.6, 1.2, 13.0e6, 22.2, 0.75, 1.2, 5.76e7, -0.06
    ),
    "stored_magnetic_energy": lambda current: bforge.stored_magnetic_energy(current, 1.6e-3),
    "superconductor_current_density": lambda current: bforge.superconductor_current_density(
        current, 0.8, 1.2, 0.3
    ),
    "symmetric_coil_currents": lambda current: bforge.symmetric_coil_currents(
        jnp.full(2, current), 3
    ),
    "winding_pack_magnetic_field": lambda current: bforge.winding_pack_magnetic_field(
        CIRCLE, 16, current, 0.05, 0.5, 0.0, -0.01, 0.02
    ),
    "winding_pack_peak_field": lambda current: bforge.winding_pack_peak_field(
        CIRCLE, 16, current, 0.05, 0.5, 0.0, 3
    ),
    "winding_pack_self_force_per_length": lambda current: bforge.winding_pack_self_force_per_length(
        CIRCLE, 16, current, 0.05, 0.5
    ),
    "winding_pack_self_magnetic_field": lambda current: bforge.winding_pack_self_magnetic_field(
        CIRCLE, 16, current, 0.05, 0.5
    ),
    "winding_pack_set_force_per_length": lambda current: bforge.winding_pack_set_force_per_length(
        TWO_CIRCLES, 16, jnp.full(2, current), 0.05, 0.5
    ),
    "winding_pack_set_peak_field": lambda current: bforge.winding_pack_set_peak_field(
        TWO_CIRCLES, 16, jnp.full(2, current), 0.05, 0.5, 0.0, 3
    ),
    "winding_pack_set_stress": lambda current: bforge.winding_pack_set_stress(
        TWO_CIRCLES, 16, jnp.full(2, current), 0.05, 0.5
    ),
}


def test_package_ships_py_typed_marker() -> None:
    assert files("bforge").joinpath("py.typed").is_file()


def test_importing_bforge_enables_64_bit_jax() -> None:
    # JAX computes in float32 unless 64-bit mode is on.
    assert jnp.asarray(1.0).dtype == jnp.float64


def test_public_names_are_exported() -> None:
    assert bforge.__all__ == [
        "DT_ALPHA_ENERGY",
        "DT_FUSION_ENERGY",
        "DT_NEUTRON_ENERGY",
        "KEV",
        "MEGAWATT_HOUR",
        "MU_0",
        "YEAR",
        "Assembly",
        "Constraint",
        "MakegridCoils",
        "OptimizationResult",
        "assemble",
        "at_least",
        "at_most",
        "auxiliary_heating_power",
        "blanket_volume",
        "bremsstrahlung_power",
        "capital_cost",
        "coil_coil_gap",
        "coil_current",
        "coil_neutron_fluence",
        "coil_plasma_distance",
        "coil_set_inductance",
        "coil_set_magnetic_energy",
        "coil_set_reference",
        "coil_thickness",
        "coil_toroidal_thickness",
        "coil_volume",
        "coolant_pumping_power",
        "copper_heat_capacity",
        "copper_resistivity",
        "cost_of_electricity",
        "cryogenic_electric_power",
        "curve_bend_radius",
        "curve_curvature",
        "curve_filament_vertices",
        "curve_force_per_length",
        "curve_inductance_matrix",
        "curve_length",
        "curve_position",
        "curve_self_force_per_length",
        "curve_self_magnetic_field",
        "curve_set_coil_distance",
        "curve_set_deviation_sensitivity",
        "curve_set_force_per_length",
        "curve_set_magnetic_field",
        "curve_set_plasma_distance",
        "curve_speed_variance",
        "curve_tangent",
        "curve_torsion",
        "deuterium_tritium_reactivity",
        "direct_capital_cost",
        "dump_time",
        "equal_to",
        "filament_curve_coefficients",
        "filament_magnetic_field",
        "filament_vector_potential",
        "first_wall_area",
        "fusion_island_cost",
        "fusion_island_volume",
        "fusion_power",
        "gross_electric_power",
        "heating_electric_power",
        "helium_heat_capacity",
        "hot_spot_temperature",
        "iss04_confinement_time",
        "iss04_loss_power",
        "line_averaged_density",
        "loop_magnetic_field",
        "loop_vector_potential",
        "nb3sn_critical_current_density",
        "net_electric_power",
        "neutron_wall_load",
        "operating_cost",
        "optimize",
        "optimize_with_corrections",
        "peak_coil_field",
        "peak_force_per_length",
        "peak_winding_pack_stress",
        "plasma_beta",
        "plasma_surface_area",
        "poincare_section",
        "quench_current_density_limit",
        "read_makegrid_coils",
        "rebco_critical_current_density",
        "rebco_temperature_margin",
        "relative_squared_flux",
        "required_coil_distance",
        "shield_volume",
        "squared_flux",
        "stellarator_coils",
        "stellarator_plant",
        "stored_magnetic_energy",
        "structure_volume",
        "sudo_density_limit",
        "superconductor_current_density",
        "surface_element_area",
        "surface_normal",
        "surface_position",
        "symmetric_coil_currents",
        "symmetric_coil_set",
        "tape_bending_strain",
        "tape_strain",
        "tape_torsional_strain",
        "thermal_energy",
        "thermal_power",
        "torus_volume",
        "trace_field_line",
        "winding_pack_bend_radius",
        "winding_pack_binormal",
        "winding_pack_inductance_matrix",
        "winding_pack_magnetic_field",
        "winding_pack_normal",
        "winding_pack_peak_field",
        "winding_pack_self_force_per_length",
        "winding_pack_self_magnetic_field",
        "winding_pack_set_coil_clearance",
        "winding_pack_set_force_per_length",
        "winding_pack_set_peak_field",
        "winding_pack_set_plasma_clearance",
        "winding_pack_set_stress",
    ]
    assert all(hasattr(bforge, name) for name in bforge.__all__)


def test_every_public_function_that_takes_a_current_is_called_below() -> None:
    takes_a_current = {
        name
        for name, function in inspect.getmembers(bforge, inspect.isfunction)
        if name in bforge.__all__
        and CURRENT_PARAMETERS & set(inspect.signature(function).parameters)
    }

    assert takes_a_current == set(CALLS_WITH_A_CURRENT)


@pytest.mark.parametrize("name", sorted(CALLS_WITH_A_CURRENT))
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("make_array", [np.asarray, jnp.asarray], ids=["numpy", "jax"])
def test_current_of_lower_precision_gives_the_float64_result(
    name: str, dtype: type[np.floating], make_array: Callable[..., np.ndarray | jax.Array]
) -> None:
    # In float16 and in float32, -3.3 A rounds to a current whose square is not exact at
    # that precision, and MU_0 times it would carry a relative error of 8e-3 in float16
    # and 5e-8 in float32. The expected result is that of the rounded current in float64.
    call = CALLS_WITH_A_CURRENT[name]
    current = make_array(-3.3, dtype=dtype)
    result = call(current)

    assert result.dtype == jnp.float64
    assert_allclose(result, call(float(current)), rtol=1e-15)
