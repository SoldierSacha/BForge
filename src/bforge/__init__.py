"""Fusion reactor design and optimization, starting with stellarators.

Importing this package switches JAX to 64-bit mode for the whole process, because
every result is computed and returned as ``float64``.
"""

from collections.abc import Callable

import jax

from bforge.assembly import Assembly, assemble
from bforge.bend_radius import curve_bend_radius, winding_pack_bend_radius
from bforge.build import (
    coil_coil_gap,
    coil_plasma_distance,
    coil_thickness,
    coil_toroidal_thickness,
    required_coil_distance,
)
from bforge.clearance import (
    curve_set_coil_distance,
    curve_set_plasma_distance,
    winding_pack_set_coil_clearance,
    winding_pack_set_plasma_clearance,
)
from bforge.coil_force import (
    curve_force_per_length,
    curve_self_force_per_length,
    curve_self_magnetic_field,
)
from bforge.coil_set import (
    curve_set_force_per_length,
    curve_set_magnetic_field,
    winding_pack_set_force_per_length,
    winding_pack_set_peak_field,
    winding_pack_set_stress,
)
from bforge.coils import stellarator_coils
from bforge.conductor import copper_heat_capacity, copper_resistivity, helium_heat_capacity
from bforge.constants import (
    DT_ALPHA_ENERGY,
    DT_FUSION_ENERGY,
    DT_NEUTRON_ENERGY,
    KEV,
    MEGAWATT_HOUR,
    MU_0,
    YEAR,
)
from bforge.cost import (
    capital_cost,
    cost_of_electricity,
    direct_capital_cost,
    fusion_island_cost,
    operating_cost,
)
from bforge.curve import (
    curve_curvature,
    curve_filament_vertices,
    curve_length,
    curve_position,
    curve_speed_variance,
    curve_tangent,
    curve_torsion,
    filament_curve_coefficients,
)
from bforge.deviation import curve_set_deviation_sensitivity
from bforge.fidelity import coil_set_reference, optimize_with_corrections
from bforge.field_line import poincare_section, trace_field_line
from bforge.filament import filament_magnetic_field, filament_vector_potential
from bforge.flux import relative_squared_flux, squared_flux
from bforge.fusion import deuterium_tritium_reactivity, fusion_power
from bforge.geometry import (
    blanket_volume,
    coil_volume,
    first_wall_area,
    fusion_island_volume,
    plasma_surface_area,
    shield_volume,
    structure_volume,
    torus_volume,
)
from bforge.inductance import (
    coil_set_magnetic_energy,
    curve_inductance_matrix,
    winding_pack_inductance_matrix,
)
from bforge.loop import loop_magnetic_field, loop_vector_potential
from bforge.magnets import (
    coil_current,
    coil_set_inductance,
    nb3sn_critical_current_density,
    peak_coil_field,
    peak_force_per_length,
    peak_winding_pack_stress,
    rebco_critical_current_density,
    rebco_temperature_margin,
    stored_magnetic_energy,
    superconductor_current_density,
)
from bforge.makegrid import MakegridCoils, read_makegrid_coils
from bforge.neutronics import coil_neutron_fluence, neutron_wall_load
from bforge.optimization import (
    Constraint,
    OptimizationResult,
    at_least,
    at_most,
    equal_to,
    optimize,
)
from bforge.plant import stellarator_plant
from bforge.plasma import (
    auxiliary_heating_power,
    bremsstrahlung_power,
    iss04_confinement_time,
    iss04_loss_power,
    line_averaged_density,
    plasma_beta,
    sudo_density_limit,
    thermal_energy,
)
from bforge.power import (
    coolant_pumping_power,
    cryogenic_electric_power,
    gross_electric_power,
    heating_electric_power,
    net_electric_power,
    thermal_power,
)
from bforge.quench import dump_time, hot_spot_temperature, quench_current_density_limit
from bforge.surface import surface_element_area, surface_normal, surface_position
from bforge.symmetry import symmetric_coil_currents, symmetric_coil_set
from bforge.tape import tape_bending_strain, tape_strain, tape_torsional_strain
from bforge.winding_pack import (
    winding_pack_binormal,
    winding_pack_magnetic_field,
    winding_pack_normal,
    winding_pack_peak_field,
    winding_pack_self_force_per_length,
    winding_pack_self_magnetic_field,
)

# `jax.config.update` has no type annotations, so its signature is stated here.
_update_jax_config: Callable[[str, bool], None] = jax.config.update
_update_jax_config("jax_enable_x64", True)

__all__ = [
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
