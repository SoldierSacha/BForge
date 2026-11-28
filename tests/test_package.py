from importlib.resources import files

import jax.numpy as jnp

import bforge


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
        "OptimizationResult",
        "assemble",
        "at_least",
        "at_most",
        "auxiliary_heating_power",
        "blanket_volume",
        "bremsstrahlung_power",
        "capital_cost",
        "coil_current",
        "coil_neutron_fluence",
        "coil_plasma_distance",
        "coil_set_inductance",
        "coil_set_magnetic_energy",
        "coil_thickness",
        "coil_volume",
        "coolant_pumping_power",
        "cost_of_electricity",
        "cryogenic_electric_power",
        "curve_curvature",
        "curve_filament_vertices",
        "curve_force_per_length",
        "curve_inductance_matrix",
        "curve_length",
        "curve_position",
        "curve_self_force_per_length",
        "curve_self_magnetic_field",
        "curve_tangent",
        "curve_torsion",
        "deuterium_tritium_reactivity",
        "direct_capital_cost",
        "equal_to",
        "filament_magnetic_field",
        "filament_vector_potential",
        "first_wall_area",
        "fusion_island_cost",
        "fusion_island_volume",
        "fusion_power",
        "gross_electric_power",
        "heating_electric_power",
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
        "peak_coil_field",
        "plasma_beta",
        "plasma_surface_area",
        "poincare_section",
        "required_coil_distance",
        "shield_volume",
        "stellarator_plant",
        "stored_magnetic_energy",
        "structure_volume",
        "sudo_density_limit",
        "superconductor_current_density",
        "thermal_energy",
        "thermal_power",
        "torus_volume",
        "trace_field_line",
        "winding_pack_binormal",
        "winding_pack_inductance_matrix",
        "winding_pack_magnetic_field",
        "winding_pack_normal",
        "winding_pack_peak_field",
        "winding_pack_self_force_per_length",
        "winding_pack_self_magnetic_field",
    ]
    assert all(hasattr(bforge, name) for name in bforge.__all__)
