"""Tests of the derivatives of every public function at the edges of its domain.

The rule is that of CLAUDE.md, under "Physics conventions". Where a value is finite at
the edge of a domain, its derivative is the slope from inside, or zero where there is no
finite one. An output that is ``nan`` makes no derivative of another output ``nan``, in
forward or in reverse mode.

Each case calls one public function at an edge that its docstring names, among values
inside the domain: an array with one entry at the edge, a curve with one point at it, a
coil set with one coil at it. The test takes the derivatives with respect to every
argument of the case in both modes and holds three things. A derivative of an output that
is finite is finite. The two modes agree. And where the case names a direction that leads
inside the domain, the derivative along it is the slope that the case states: the
difference quotient of the values from inside, which is independent of the derivative
under test, or zero where the function has no finite slope there.

The cases are in ``SCALAR_EDGES``, for the functions that take scalars and broadcast, and
in ``EDGES``. A function whose docstring names no edge is in ``WITHOUT_AN_EDGE`` with the
reason, and one test holds that every public function that computes a quantity is in one
of the three.

A plant and a coil set give the result of one model to another as an argument. Every
function of scalars is therefore also called with each argument ``nan`` in one entry,
and ``inf`` where a model of the plant or of a coil set computes that argument. The two
assemblies are walked at the end: a coil set at the edges that `stellarator_coils` and
the functions it joins name, and a plant with one design of several at an edge. The
invariants CLAUDE.md lists for fields do not apply to a rule on derivatives.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray

import bforge

FloatArray = NDArray[np.float64]

# Relative step of a difference quotient, and the tolerance of its comparison with a
# derivative: a quotient from one side is off by about the step times the second
# derivative over the first.
DIFFERENCE_STEP = 1.0e-6
DIFFERENCE_TOLERANCE = 1.0e-4


@dataclass(frozen=True)
class Edge:
    """One call of a public function at an edge of its domain."""

    function: str
    """Name of the public function."""
    label: str
    """What the edge is, in a few words."""
    call: Callable[..., jax.Array]
    """The function of the arguments that are differentiated, the others being fixed."""
    point: tuple[FloatArray, ...]
    """The arguments that are differentiated, at the edge."""
    inside: tuple[FloatArray, ...] | None = None
    """A change of the arguments that leads inside the domain, where the value is finite."""
    slope: str = "none"
    """``"inside"`` for the slope along ``inside``, ``"zero"`` where there is no finite one."""


def jacobians(edge: Edge) -> tuple[FloatArray, tuple[FloatArray, ...], tuple[FloatArray, ...]]:
    """Value of a case with its derivatives in forward and in reverse mode."""
    every = tuple(range(len(edge.point)))
    point = tuple(jnp.asarray(argument) for argument in edge.point)
    value = np.asarray(edge.call(*point))
    forward = tuple(np.asarray(part) for part in jax.jacfwd(edge.call, every)(*point))
    reverse = tuple(np.asarray(part) for part in jax.jacrev(edge.call, every)(*point))
    return value, forward, reverse


def check_edge(edge: Edge) -> None:
    """Hold the rule of this module for one case."""
    value, forward, reverse = jacobians(edge)
    is_finite = np.isfinite(value)
    # A case in which nothing is finite would hold nothing.
    assert is_finite.any()
    value_size = float(np.max(np.abs(value[is_finite])))
    for argument, forward_part, reverse_part in zip(edge.point, forward, reverse, strict=True):
        assert np.all(np.isfinite(forward_part[is_finite]))
        assert np.all(np.isfinite(reverse_part[is_finite]))
        # The two modes agree to rounding. Where a derivative is zero but for rounding,
        # that is a part in 1e12 of the value over the argument.
        sizes = np.abs(argument)[np.isfinite(argument)]
        argument_size = float(np.max(sizes, initial=0.0)) or 1.0
        derivative_size = float(np.max(np.abs(forward_part[is_finite])))
        assert_allclose(
            reverse_part[is_finite],
            forward_part[is_finite],
            rtol=1e-9,
            atol=1e-9 * derivative_size + 1e-12 * value_size / argument_size,
        )
    if edge.inside is None:
        return
    point = tuple(jnp.asarray(argument) for argument in edge.point)
    direction = tuple(jnp.asarray(change) for change in edge.inside)
    _, slope = jax.jvp(edge.call, point, direction)
    if edge.slope == "zero":
        assert_allclose(np.asarray(slope)[is_finite], 0.0, atol=0.0)
        return
    moved = tuple(
        argument + DIFFERENCE_STEP * change
        for argument, change in zip(point, direction, strict=True)
    )
    quotient = (np.asarray(edge.call(*moved)) - value) / DIFFERENCE_STEP
    scale = float(np.max(np.abs(quotient[is_finite])))
    assert scale > 0.0
    assert_allclose(
        np.asarray(slope)[is_finite],
        quotient[is_finite],
        rtol=DIFFERENCE_TOLERANCE,
        atol=DIFFERENCE_TOLERANCE * scale,
    )


# A value inside the domain for each scalar argument of the public functions: those of a
# plant of the size of HELIAS 5-B, rounded.
BASE = {
    "absorbed_power": 559000000.0,
    "alpha_heating_fraction": 0.95,
    "auxiliary_heating_power": 20000000.0,
    "base_electric_power": 100000000.0,
    "blanket_energy_multiplication": 1.18,
    "blanket_fluence_limit": 473000000000000.0,
    "blanket_thickness": 0.7,
    "blanket_volume": 1580.0,
    "bremsstrahlung_power": 148400000.0,
    "capital_cost": 21400000000.0,
    "capitalization_factor": 1.06,
    "coil_case_thickness": 0.06,
    "coil_coil_gap_radial_slope": -0.3,
    "coil_coil_gap_toroidal_slope": -0.9,
    "coil_count": 50.0,
    "coil_current": 12650000.0,
    "coil_major_radius": 22.0,
    "coil_minor_radius": 4.658,
    "coil_plasma_distance_slope": -1.6,
    "coil_set_inductance": 0.00154,
    "coil_thickness": 0.94,
    "coil_toroidal_thickness": 0.8067,
    "coil_volume": 2408.0,
    "conductor_current": 100000.0,
    "conductor_strain": -0.005,
    "conductor_temperature": 4.2,
    "confinement_enhancement": 1.2,
    "construction_time": 189200000.0,
    "coolant_pumping_fraction": 0.06,
    "coolant_pumping_power": 176400000.0,
    "copper_fraction": 0.3,
    "core_deuterium_density": 1.1e20,
    "core_electron_density": 2.8e20,
    "core_electron_temperature": 2.403e-15,
    "core_ion_density": 2.5e20,
    "core_ion_temperature": 2.243e-15,
    "core_tritium_density": 1.1e20,
    "cryogenic_efficiency": 0.13,
    "cryogenic_electric_power": 52920000.0,
    "cryogenic_heat_load": 100000.0,
    "density_peaking": 0.35,
    "direct_capital_cost": 14680000000.0,
    "dump_time": 4.932,
    "dump_voltage": 10000.0,
    "effective_charge": 1.4,
    "first_wall_area": 2201.0,
    "first_wall_thickness": 0.05,
    "fixed_charge_rate": 2.473e-09,
    "full_power_time": 946100000.0,
    "fusion_island_cost": 9179000000.0,
    "fusion_island_volume": 23270.0,
    "fusion_power": 2553000000.0,
    "gross_electric_power": 1247000000.0,
    "heating_efficiency": 0.5,
    "heating_electric_power": 40000000.0,
    "heating_power": 410600000.0,
    "helium_fraction": 0.15,
    "hot_spot_temperature_limit": 150.0,
    "inductance_slope": -0.2,
    "installed_heating_power": 50000000.0,
    "line_averaged_density": 2.339e20,
    "magnetic_field_strength": 5.5,
    "major_radius": 22.0,
    "minor_radius": 1.8,
    "net_electric_power": 877200000.0,
    "neutron_wall_load": 1481000.0,
    "operating_cost": 7.199,
    "peak_coil_field": 11.42,
    "peak_field_offset": 0.025,
    "peak_field_ratio_exponent": 1.1,
    "peak_field_slope": 0.056,
    "peak_force_per_length": 56860000.0,
    "peak_force_slope": -0.06,
    "plant_availability": 0.75,
    "plasma_surface_area": 1932.0,
    "plasma_volume": 1407.0,
    "quench_detection_time": 3.0,
    "reference_coil_coil_distance": 1.1,
    "reference_coil_current": 13000000.0,
    "reference_coil_major_radius": 22.2,
    "reference_coil_minor_radius": 4.7,
    "reference_coil_plasma_distance": 1.9,
    "reference_coil_set_inductance": 0.0016,
    "reference_magnetic_field_strength": 5.6,
    "reference_major_radius": 22.2,
    "reference_minor_radius": 1.8,
    "reference_peak_force_per_length": 60000000.0,
    "reference_plasma_surface_area": 1950.0,
    "reference_winding_pack_ratio": 1.2,
    "reference_winding_pack_width": 0.7,
    "residual_resistivity_ratio": 100.0,
    "rotational_transform": 0.9,
    "scrape_off_thickness": 0.25,
    "shield_thickness": 0.5,
    "shield_volume": 4468.0,
    "stored_magnetic_energy": 123300000000.0,
    "structure_volume": 4968.0,
    "superconductor_current_density": 237200000.0,
    "superconductor_fraction": 0.1,
    "temperature_peaking": 1.2,
    "thermal_efficiency": 0.4,
    "thermal_energy": 1021000000.0,
    "thermal_power": 2940000000.0,
    "vessel_coil_gap": 0.025,
    "vessel_thickness": 0.35,
    "wall_load_peaking": 1.6,
    "winding_pack_insulation_thickness": 0.01,
    "winding_pack_ratio": 1.2,
    "winding_pack_width": 0.8,
    "core_density": 2.8e20,
    "ion_temperature": 2.243e-15,
}


def scalar_edge(
    function: str, argument: str, value: float, slope: str = "none", inward: float = 1.0
) -> Edge:
    """Case of a function of scalars: one argument at an edge between two values inside.

    The argument is an array of three values, the second of them at the edge, and the
    others are scalars, so that the derivatives of the two outer results with respect to
    every argument pass the edge in reverse mode. ``inward`` is the sign of the change
    of the argument that leads inside the domain.
    """
    model = getattr(bforge, function)
    parameters = list(inspect.signature(model).parameters)
    index = parameters.index(argument)
    point = [np.asarray(BASE[parameter]) for parameter in parameters]
    scale = abs(BASE[argument])
    point[index] = np.array([BASE[argument], value, 1.1 * BASE[argument]])
    inside = None
    if slope != "none":
        changes = [np.zeros_like(part) for part in point]
        changes[index] = np.array([0.0, inward * scale, 0.0])
        inside = tuple(changes)
    return Edge(function, f"{argument} of {value:g}", model, tuple(point), inside, slope)


def coil_ring(angle: float, major_radius: float = 1.0, radius: float = 0.5) -> FloatArray:
    """A circular coil in the plane through the ``z`` axis at a toroidal angle, as five rows."""
    cosine, sine = np.cos(angle), np.sin(angle)
    rows = np.zeros((5, 3))
    rows[0] = [major_radius * cosine, major_radius * sine, 0.0]
    rows[1] = [0.0, 0.0, -radius]
    rows[2] = [radius * cosine, radius * sine, 0.0]
    return rows


# Two rings about a torus of one field period, which have no magnetic axis, with the other
# inputs of a coil set, and the assembly of such a coil set.
COIL_RINGS = np.stack([coil_ring(np.pi / 8.0), coil_ring(3.0 * np.pi / 8.0)])
COIL_INPUTS: dict[str, ArrayLike] = {
    "coil_set_coefficients": COIL_RINGS,
    "coil_currents": np.array([1.0e5, 1.0e5]),
    "winding_pack_width": 0.06,
    "winding_pack_ratio": 1.5,
    "winding_pack_rotation": 0.1,
    "tape_width": 0.004,
    "smoothing_length": 1.0e-3,
    "smoothing_force_per_length": 10.0,
    "smoothing_field_strength": 1.0e-3,
    "smoothing_strain": 1.0e-5,
}
COIL_ASSEMBLY = bforge.stellarator_coils(1, 16, 2, [[[1.0, 0.0]], [[0.3, 0.3]]], 4, 2)


# Function, argument, its value at the edge, and for a finite value there the slope with
# respect to that argument and the sign of the change that leads inside.
SCALAR_EDGES: list[tuple[str, str, float] | tuple[str, str, float, str, float]] = [
    # Costs, the conductor, the quench, curves, winding packs, forces, coil sets and clearances.
    # cost
    ("fusion_island_cost", "thermal_power", 0.0, "zero", 1.0),
    ("fusion_island_cost", "thermal_power", -2.0e9),
    ("direct_capital_cost", "thermal_power", 0.0, "zero", 1.0),
    ("direct_capital_cost", "thermal_power", -2.0e9),
    ("direct_capital_cost", "fusion_island_volume", 0.0, "zero", 1.0),
    ("direct_capital_cost", "fusion_island_volume", -1.0e4),
    ("operating_cost", "neutron_wall_load", 0.0, "inside", 1.0),
    ("operating_cost", "plant_availability", 0.0, "inside", 1.0),
    ("operating_cost", "net_electric_power", 0.0, "zero", 1.0),
    ("operating_cost", "net_electric_power", -1.0e9),
    ("operating_cost", "blanket_fluence_limit", 0.0),
    ("cost_of_electricity", "net_electric_power", 0.0),
    ("cost_of_electricity", "plant_availability", 0.0),
    # conductor
    ("copper_resistivity", "conductor_temperature", 0.0, "zero", 1.0),
    ("copper_resistivity", "conductor_temperature", -4.2),
    ("copper_resistivity", "residual_resistivity_ratio", 0.0),
    ("copper_heat_capacity", "conductor_temperature", 0.5),
    ("copper_heat_capacity", "conductor_temperature", 1400.0),
    ("helium_heat_capacity", "conductor_temperature", 3.0),
    ("helium_heat_capacity", "conductor_temperature", 400.0),
    # quench
    ("dump_time", "coil_count", 0.0),
    ("dump_time", "conductor_current", 0.0),
    ("dump_time", "dump_voltage", 0.0),
    ("quench_current_density_limit", "conductor_temperature", 3.0),
    ("quench_current_density_limit", "conductor_temperature", 400.0),
    ("quench_current_density_limit", "hot_spot_temperature_limit", 400.0),
    (
        "quench_current_density_limit",
        "hot_spot_temperature_limit",
        BASE["conductor_temperature"],
        "zero",
        1.0,
    ),
    ("quench_current_density_limit", "hot_spot_temperature_limit", 3.0, "zero", 1.0),
    ("quench_current_density_limit", "copper_fraction", 0.0, "zero", 1.0),
    ("quench_current_density_limit", "superconductor_fraction", 0.0),
    ("quench_current_density_limit", "residual_resistivity_ratio", 0.0, "zero", 1.0),
    ("quench_current_density_limit", "quench_detection_time", -0.5 * BASE["dump_time"]),
    ("quench_current_density_limit", "quench_detection_time", -BASE["dump_time"]),
    ("hot_spot_temperature", "superconductor_current_density", 0.0, "zero", 1.0),
    ("hot_spot_temperature", "superconductor_current_density", 1.0e10),
    ("hot_spot_temperature", "conductor_temperature", 3.0),
    ("hot_spot_temperature", "conductor_temperature", 400.0),
    ("hot_spot_temperature", "copper_fraction", 0.0),
    ("hot_spot_temperature", "quench_detection_time", -BASE["dump_time"]),
    # The plasma, the fusion power, the powers of the plant and the neutrons.
    # The exponent -1 is a pole of the beta function, where the value before the nan is inf.
    ("line_averaged_density", "density_peaking", 0.0, "inside", 1.0),
    ("line_averaged_density", "density_peaking", -1.0),
    ("iss04_confinement_time", "heating_power", 0.0),
    ("iss04_confinement_time", "heating_power", -4.0e8),
    ("iss04_confinement_time", "minor_radius", 0.0, "zero", 1.0),
    ("iss04_confinement_time", "minor_radius", -1.8),
    ("iss04_confinement_time", "major_radius", 0.0, "zero", 1.0),
    ("iss04_confinement_time", "major_radius", -22.0),
    ("iss04_confinement_time", "line_averaged_density", 0.0, "zero", 1.0),
    ("iss04_confinement_time", "line_averaged_density", -2.0e20),
    ("iss04_confinement_time", "magnetic_field_strength", 0.0, "zero", 1.0),
    ("iss04_confinement_time", "magnetic_field_strength", -5.5),
    ("iss04_confinement_time", "rotational_transform", 0.0, "zero", 1.0),
    ("iss04_confinement_time", "rotational_transform", -0.9),
    ("iss04_loss_power", "thermal_energy", 0.0, "zero", 1.0),
    ("iss04_loss_power", "thermal_energy", -1.0e9),
    ("iss04_loss_power", "confinement_enhancement", 0.0),
    ("iss04_loss_power", "confinement_enhancement", -1.2),
    ("iss04_loss_power", "minor_radius", 0.0),
    ("iss04_loss_power", "minor_radius", -1.8),
    ("iss04_loss_power", "major_radius", 0.0),
    ("iss04_loss_power", "major_radius", -22.0),
    ("iss04_loss_power", "line_averaged_density", 0.0),
    ("iss04_loss_power", "line_averaged_density", -2.0e20),
    ("iss04_loss_power", "magnetic_field_strength", 0.0),
    ("iss04_loss_power", "magnetic_field_strength", -5.5),
    ("iss04_loss_power", "rotational_transform", 0.0),
    ("iss04_loss_power", "rotational_transform", -0.9),
    ("sudo_density_limit", "absorbed_power", 0.0, "zero", 1.0),
    ("sudo_density_limit", "absorbed_power", -5.0e8),
    ("sudo_density_limit", "magnetic_field_strength", 0.0, "zero", 1.0),
    ("sudo_density_limit", "magnetic_field_strength", -5.5),
    ("sudo_density_limit", "major_radius", 0.0),
    ("sudo_density_limit", "major_radius", -22.0),
    ("sudo_density_limit", "minor_radius", 0.0),
    # With a temperature exponent of -1.35 the two exponents add up to -1, where the
    # energy before the nan is a division by zero.
    ("thermal_energy", "density_peaking", 0.0, "inside", 1.0),
    ("thermal_energy", "density_peaking", -0.35),
    ("thermal_energy", "temperature_peaking", 0.0, "inside", 1.0),
    ("thermal_energy", "temperature_peaking", -1.35),
    ("plasma_beta", "plasma_volume", 0.0),
    ("plasma_beta", "magnetic_field_strength", 0.0),
    # With a density exponent of -0.8 or a temperature exponent of -3.4 the exponent of
    # the emission is -1, where the power before the nan is a division by zero.
    ("bremsstrahlung_power", "core_electron_temperature", 0.0, "zero", 1.0),
    ("bremsstrahlung_power", "core_electron_temperature", -2.4e-15),
    ("bremsstrahlung_power", "effective_charge", 0.0, "inside", 1.0),
    ("bremsstrahlung_power", "density_peaking", 0.0, "inside", 1.0),
    ("bremsstrahlung_power", "density_peaking", -0.8),
    ("bremsstrahlung_power", "temperature_peaking", 0.0, "inside", 1.0),
    ("bremsstrahlung_power", "temperature_peaking", -3.4),
    # 1.6e-23 J is 1e-7 keV, below the temperature under which the reactivity is zero.
    ("deuterium_tritium_reactivity", "ion_temperature", 0.0, "zero", 1.0),
    ("deuterium_tritium_reactivity", "ion_temperature", 1.6e-23, "zero", 1.0),
    ("deuterium_tritium_reactivity", "ion_temperature", -2.2e-15),
    # At an exponent of -30 the powers of the profile are very large.
    ("fusion_power", "core_ion_temperature", 0.0, "zero", 1.0),
    ("fusion_power", "core_ion_temperature", -2.2e-15),
    ("fusion_power", "density_peaking", 0.0, "inside", 1.0),
    ("fusion_power", "density_peaking", -30.0),
    ("fusion_power", "temperature_peaking", 0.0, "inside", 1.0),
    ("fusion_power", "temperature_peaking", -30.0),
    ("heating_electric_power", "heating_efficiency", 0.0),
    ("cryogenic_electric_power", "conductor_temperature", 0.0),
    ("cryogenic_electric_power", "conductor_temperature", 293.15, "inside", -1.0),
    ("cryogenic_electric_power", "cryogenic_efficiency", 0.0),
    ("neutron_wall_load", "first_wall_area", 0.0),
    # The geometry, the radial build and the magnets.
    # geometry.py
    ("plasma_surface_area", "reference_major_radius", 0.0),
    ("plasma_surface_area", "reference_minor_radius", 0.0),
    ("first_wall_area", "minor_radius", 0.0),
    ("coil_volume", "winding_pack_ratio", 0.0),
    ("coil_volume", "peak_coil_field", -12.0),
    # (B / 12 T)**1.5 has a slope of zero from the positive side.
    ("coil_volume", "peak_coil_field", 0.0, "zero", 1.0),
    # build.py
    ("coil_plasma_distance", "reference_major_radius", 0.0),
    ("coil_toroidal_thickness", "winding_pack_ratio", 0.0),
    ("coil_coil_gap", "reference_major_radius", 0.0),
    # magnets.py
    ("coil_current", "reference_magnetic_field_strength", 0.0),
    ("coil_current", "reference_major_radius", 0.0),
    ("peak_coil_field", "major_radius", 0.0),
    ("peak_coil_field", "winding_pack_width", 0.0),
    ("peak_coil_field", "winding_pack_ratio", -1.2),
    # With the exponent of 1.1 of the baseline the slope from the positive side is zero.
    ("peak_coil_field", "winding_pack_ratio", 0.0, "zero", 1.0),
    ("peak_coil_field", "reference_major_radius", 0.0),
    # The minor radius of the coils equal to their major radius.
    ("peak_coil_field", "reference_coil_minor_radius", BASE["reference_coil_major_radius"]),
    ("peak_coil_field", "reference_winding_pack_ratio", 0.0),
    ("peak_coil_field", "reference_winding_pack_ratio", -1.2),
    ("superconductor_current_density", "winding_pack_width", 0.0),
    ("superconductor_current_density", "superconductor_fraction", 0.0),
    # The current density is linear in the ratio, and zero is no edge of it.
    ("superconductor_current_density", "winding_pack_ratio", 0.0, "inside", 1.0),
    ("coil_set_inductance", "major_radius", 0.0),
    ("coil_set_inductance", "major_radius", -22.0),
    ("coil_set_inductance", "winding_pack_width", 0.0),
    ("coil_set_inductance", "winding_pack_width", -0.8),
    ("coil_set_inductance", "winding_pack_ratio", 0.0),
    ("coil_set_inductance", "winding_pack_ratio", -1.2),
    ("coil_set_inductance", "reference_major_radius", 0.0),
    ("coil_set_inductance", "reference_major_radius", -22.2),
    ("coil_set_inductance", "reference_coil_minor_radius", 0.0),
    ("coil_set_inductance", "reference_winding_pack_width", 0.0),
    ("coil_set_inductance", "reference_winding_pack_width", -0.7),
    ("coil_set_inductance", "reference_winding_pack_ratio", 0.0),
    ("coil_set_inductance", "reference_winding_pack_ratio", -1.2),
    ("peak_force_per_length", "major_radius", 0.0),
    ("peak_force_per_length", "major_radius", -22.0),
    ("peak_force_per_length", "winding_pack_width", 0.0),
    ("peak_force_per_length", "winding_pack_width", -0.8),
    ("peak_force_per_length", "winding_pack_ratio", 0.0),
    ("peak_force_per_length", "winding_pack_ratio", -1.2),
    ("peak_force_per_length", "reference_coil_current", 0.0),
    ("peak_force_per_length", "reference_major_radius", 0.0),
    ("peak_force_per_length", "reference_major_radius", -22.2),
    ("peak_force_per_length", "reference_winding_pack_width", 0.0),
    ("peak_force_per_length", "reference_winding_pack_width", -0.7),
    ("peak_force_per_length", "reference_winding_pack_ratio", 0.0),
    ("peak_force_per_length", "reference_winding_pack_ratio", -1.2),
    ("peak_winding_pack_stress", "winding_pack_width", 0.0),
    # Nb3Sn below its critical temperature: the fit diverges at zero field.
    ("nb3sn_critical_current_density", "peak_coil_field", 0.0),
    ("nb3sn_critical_current_density", "peak_coil_field", -12.0),
    # Beyond the critical surface, at 40 T and at 20 K, the value is zero.
    ("nb3sn_critical_current_density", "peak_coil_field", 40.0, "zero", -1.0),
    ("nb3sn_critical_current_density", "conductor_temperature", 20.0, "zero", -1.0),
    # t**1.52 and t**2 have a slope of zero from the positive side.
    ("nb3sn_critical_current_density", "conductor_temperature", 0.0, "zero", 1.0),
    ("nb3sn_critical_current_density", "conductor_temperature", -4.2),
    # Strains for which the strain function is negative.
    ("nb3sn_critical_current_density", "conductor_strain", -0.05),
    ("nb3sn_critical_current_density", "conductor_strain", 0.05),
    ("rebco_critical_current_density", "peak_coil_field", 0.0),
    ("rebco_critical_current_density", "peak_coil_field", -12.0),
    # Beyond the critical surface, at 140 T and at 95 K, the value is zero.
    ("rebco_critical_current_density", "peak_coil_field", 140.0, "zero", -1.0),
    ("rebco_critical_current_density", "conductor_temperature", 95.0, "zero", -1.0),
    # A negative temperature continues the fit.
    ("rebco_critical_current_density", "conductor_temperature", -4.2),
    ("rebco_temperature_margin", "peak_coil_field", 0.0, "zero", 1.0),
    ("rebco_temperature_margin", "peak_coil_field", -12.0),
    ("rebco_temperature_margin", "superconductor_current_density", 0.0, "zero", 1.0),
    ("rebco_temperature_margin", "superconductor_current_density", -2.0e8),
]

# Rows of a curve: the constant, then the sine and the cosine of each order.
# A cardioid, whose speed is zero at the first point of a grid.
CARDIOID = np.array(
    [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]]
)
# A curve whose tangent at the first point of a grid lies along the line from its centroid,
# exactly: both are (1, 0, 0) there, so that the winding pack has no frame at that point.
FRAMELESS = np.array(
    [[3.0, 0.0, 0.0], [1.0, -0.6, 0.0], [1.0, 0.0, -0.2], [0.0, 0.3, 0.0], [0.0, 0.0, 0.2]]
)
# (9 cos(phi), 9 sin(phi) + sin(3 phi), 0), which is straight at phi = pi / 2, point 2 of 8:
# its second derivative there is (0, -9 + 9, 0), exactly.
STRAIGHT_POINT = np.zeros((7, 3))
STRAIGHT_POINT[1, 1] = STRAIGHT_POINT[2, 0] = 9.0
STRAIGHT_POINT[5, 1] = 1.0
SHIFT = np.zeros((5, 3))
SHIFT[0, 0] = 1.0
RNG = np.random.default_rng(11)
ANY_CHANGE = RNG.normal(size=(7, 3))


RINGS = np.stack([coil_ring(0.3, 3.0, 1.0), coil_ring(1.1, 3.0, 1.0), coil_ring(2.0, 3.0, 1.0)])
WITH_A_CUSP = np.stack(
    [
        coil_ring(0.3, 3.0, 1.0),
        CARDIOID + np.array([[0.0, 6.0, 0.0]] + [[0.0, 0.0, 0.0]] * 4),
        coil_ring(2.0, 3.0, 1.0),
    ]
)
WITH_A_FRAMELESS = np.stack(
    [
        coil_ring(0.3, 3.0, 1.0),
        FRAMELESS + np.array([[4.0, 4.0, 0.0]] + [[0.0, 0.0, 0.0]] * 4),
        coil_ring(2.0, 3.0, 1.0),
    ]
)
CURRENTS = np.array([1.0e5, 1.2e5, 0.9e5])
PLASMA = np.asarray(bforge.surface_position([[[3.0, 0.0]], [[0.3, 0.3]]], 2, 4, 3))


def reference_numbers(
    major_radius: jax.Array,
    winding_pack_width: jax.Array,
    winding_pack_ratio: jax.Array,
    coil_case_thickness: jax.Array,
    winding_pack_insulation_thickness: jax.Array,
) -> jax.Array:
    """The numbers of `coil_set_reference` for the two rings, in the order of their names."""
    found = bforge.coil_set_reference(
        COIL_ASSEMBLY,
        COIL_INPUTS,
        major_radius,
        winding_pack_width,
        winding_pack_ratio,
        coil_case_thickness,
        winding_pack_insulation_thickness,
    )
    return jnp.stack([found[name] for name in sorted(found)])


def base_point(function: str, **replaced: ArrayLike) -> tuple[FloatArray, ...]:
    """Arguments of a function of scalars at `BASE`, with some of them replaced."""
    names = inspect.signature(getattr(bforge, function)).parameters
    return tuple(np.asarray(replaced.get(name, BASE[name])) for name in names)


def change_of(function: str, **changed: ArrayLike) -> tuple[FloatArray, ...]:
    """Change of the arguments of a function of scalars, zero but for those named."""
    names = inspect.signature(getattr(bforge, function)).parameters
    return tuple(np.asarray(changed.get(name, 0.0)) for name in names)


def _peak_field_of_a_ratio(
    ratio: jax.Array, coil_current: jax.Array, exponent: jax.Array
) -> jax.Array:
    """`peak_coil_field` of 50 coils as a function of the ratio, the current and the exponent."""
    return bforge.peak_coil_field(
        coil_current, 50.0, 22.0, 0.8, ratio, 22.0, 22.2, 4.7, 1.2, 0.03, 0.06, exponent
    )


# A winding pack without a ratio between two with one, and the change that gives it one.
_RATIOS = np.array([1.2, 0.0, 1.5])
_TO_A_RATIO = np.array([0.0, 1.0, 0.0])

# ---- filament: a polyline whose coordinates are binary fractions, so that the middle of
# a segment is on it exactly.
POLYLINE = np.array([[0.5, 0.25, -1.0], [2.0, -1.25, 0.75], [-0.5, 1.5, 2.25], [-1.75, 0.5, 0.125]])
OFF_THE_POLYLINE = np.array([[0.3, 0.9, 0.2], [2.0, -1.0, 0.5]])
ON_THE_POLYLINE = np.vstack([0.5 * (POLYLINE[1] + POLYLINE[2]), OFF_THE_POLYLINE, POLYLINE[3]])
BESIDE_THE_POLYLINE = np.vstack(
    [np.nextafter(0.5 * (POLYLINE[1] + POLYLINE[2]), np.inf), OFF_THE_POLYLINE]
)
WITH_A_REPEATED_VERTEX = np.insert(POLYLINE, 2, POLYLINE[2], axis=0)
# The second of the two equal vertices moves, so that the segment between them grows.
GROWING_SEGMENT = np.zeros_like(WITH_A_REPEATED_VERTEX)
GROWING_SEGMENT[3] = [0.3, -0.5, 0.4]
# Points as another function can hand them over: one of a field line that has ended, and
# one that has run away.
NOT_FINITE_POINTS = np.array([[np.nan, 0.0, 0.5], [0.2, np.inf, 0.1]])


def filament_edges(function: str) -> list[Edge]:
    model = getattr(bforge, function)
    still = (np.zeros_like(OFF_THE_POLYLINE), GROWING_SEGMENT, np.zeros(()))
    return [
        Edge(
            function,
            "a point on a segment and one on a vertex",
            model,
            (ON_THE_POLYLINE, POLYLINE, np.asarray(40.0)),
        ),
        Edge(
            function,
            "a point within rounding of a segment",
            model,
            (BESIDE_THE_POLYLINE, POLYLINE, np.asarray(40.0)),
        ),
        Edge(
            function,
            "a vertex repeated consecutively",
            model,
            (OFF_THE_POLYLINE, WITH_A_REPEATED_VERTEX, np.asarray(40.0)),
            still,
            "inside",
        ),
        Edge(
            function,
            "a single vertex, with a point on it",
            model,
            (np.vstack([OFF_THE_POLYLINE, POLYLINE[:1]]), POLYLINE[:1], np.asarray(40.0)),
        ),
        Edge(
            function,
            "points that are nan and infinite",
            model,
            (np.vstack([OFF_THE_POLYLINE, NOT_FINITE_POINTS]), POLYLINE, np.asarray(40.0)),
        ),
        Edge(
            function,
            "a current that is nan and one that is infinite beside one of 40 A",
            lambda position, vertices, currents: jnp.stack(
                [model(position, vertices, current) for current in currents]
            ),
            (OFF_THE_POLYLINE, POLYLINE, np.array([40.0, np.nan, np.inf])),
        ),
    ]


# ---- loop: (3, 4, 0) is exactly on a loop of radius 5.
AROUND_THE_LOOP = np.array(
    [[5.0, 0.0, 0.0], [1.0, 2.0, 0.5], [3.0, 4.0, 0.0], [0.0, 0.0, 0.4], [7.0, 1.0, -2.0]]
)
ON_THE_AXIS = np.array([[0.0, 0.0, 0.4], [1.0, 2.0, 0.5]])
# The point on the axis moves away from it.
OFF_THE_AXIS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def loop_edges(function: str) -> list[Edge]:
    model = getattr(bforge, function)
    return [
        Edge(
            function,
            "two points on the conductor",
            model,
            (AROUND_THE_LOOP, np.asarray(5.0), np.asarray(40.0)),
        ),
        Edge(
            function,
            "a loop of zero radius beside one of 5 m",
            lambda position, radii, current: jnp.stack(
                [model(position, radii[0], current), model(position, radii[1], current)]
            ),
            (AROUND_THE_LOOP[[1, 3, 4]], np.array([5.0, 0.0]), np.asarray(40.0)),
        ),
        Edge(
            function,
            "a point on the axis",
            model,
            (ON_THE_AXIS, np.asarray(5.0), np.asarray(40.0)),
            (OFF_THE_AXIS, np.zeros(()), np.zeros(())),
            "inside",
        ),
        Edge(
            function,
            "points that are nan and infinite",
            model,
            (
                np.vstack([AROUND_THE_LOOP[[1, 4]], NOT_FINITE_POINTS]),
                np.asarray(5.0),
                np.asarray(40.0),
            ),
        ),
        Edge(
            function,
            "a current that is nan and one that is infinite beside one of 40 A",
            lambda position, radius, currents: jnp.stack(
                [model(position, radius, current) for current in currents]
            ),
            (AROUND_THE_LOOP[[1, 4]], np.asarray(5.0), np.array([40.0, np.nan, np.inf])),
        ),
        Edge(
            function,
            "a radius that is nan beside one of 5 m",
            lambda position, radii, current: jnp.stack(
                [model(position, radius, current) for radius in radii]
            ),
            (AROUND_THE_LOOP[[1, 4]], np.array([5.0, np.nan]), np.asarray(40.0)),
        ),
    ]


# ---- inductance
CIRCLE = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])


def raised(height: float) -> FloatArray:
    lift = np.array([[0.0, 0.0, height], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    return np.asarray(CIRCLE + lift, dtype=np.float64)


COILS_APART = np.stack([CIRCLE, raised(0.5), raised(1.0)])
COILS_ON_ONE_LINE = np.stack([CIRCLE, CIRCLE, raised(1.0)])
# A circle in the plane y = 0 through (1, 0, 0), which is the first point of both grids.
COILS_THAT_CROSS = np.stack(
    [CIRCLE, np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]]), raised(3.0)]
)


def round_conductors(coils: jax.Array, radius: jax.Array) -> jax.Array:
    return bforge.curve_inductance_matrix(coils, 16, radius)


def winding_packs(coils: jax.Array, width: jax.Array, ratio: jax.Array) -> jax.Array:
    return bforge.winding_pack_inductance_matrix(coils, 16, width, ratio)


INDUCTANCE_EDGES = (
    [
        Edge(
            "curve_inductance_matrix",
            "two coils on one centre line",
            round_conductors,
            (COILS_ON_ONE_LINE, np.asarray(0.1)),
        ),
        Edge(
            "curve_inductance_matrix",
            "two coils that meet at a point of the grid",
            round_conductors,
            (COILS_THAT_CROSS, np.asarray(0.1)),
        ),
        Edge(
            "curve_inductance_matrix",
            "a conductor radius of zero",
            round_conductors,
            (COILS_APART, np.asarray(0.0)),
        ),
        Edge(
            "curve_inductance_matrix",
            "a negative conductor radius",
            round_conductors,
            (COILS_APART, np.asarray(-0.1)),
        ),
        Edge(
            "winding_pack_inductance_matrix",
            "two coils on one centre line",
            winding_packs,
            (COILS_ON_ONE_LINE, np.asarray(0.1), np.asarray(1.5)),
        ),
    ]
    + [
        Edge(
            "curve_inductance_matrix",
            f"a conductor radius of {radius:g}",
            round_conductors,
            (COILS_APART, np.asarray(radius)),
        )
        for radius in (np.nan, np.inf)
    ]
    + [
        Edge(
            "winding_pack_inductance_matrix",
            f"a width of {width:g} and a ratio of {ratio:g}",
            winding_packs,
            (COILS_APART, np.asarray(width), np.asarray(ratio)),
        )
        for width, ratio in (
            (0.0, 1.5),
            (-0.1, 1.5),
            (0.1, 0.0),
            (0.1, -1.5),
            (np.nan, 1.5),
            (np.inf, 1.5),
            (0.1, np.nan),
            (0.1, np.inf),
        )
    ]
)


def matrix_and_energy(coils: jax.Array, radius: jax.Array, currents: jax.Array) -> jax.Array:
    """The entries of an inductance matrix, and the energy that is computed from it."""
    matrix = bforge.curve_inductance_matrix(coils, 16, radius)
    return jnp.concatenate(
        [matrix.ravel(), bforge.coil_set_magnetic_energy(matrix, currents)[None]]
    )


THREE_CURRENTS = np.array([1.0e5, 2.0e5, -3.0e5])
ENERGY_EDGES = [
    Edge(
        "coil_set_magnetic_energy",
        "the matrix of two coils on one centre line, beside that matrix",
        matrix_and_energy,
        (COILS_ON_ONE_LINE, np.asarray(0.1), THREE_CURRENTS),
    ),
    Edge(
        "coil_set_magnetic_energy",
        "the matrix of conductors without a cross-section, beside that matrix",
        matrix_and_energy,
        (COILS_APART, np.asarray(0.0), THREE_CURRENTS),
    ),
    Edge(
        "coil_set_magnetic_energy",
        "a current that is nan, beside the matrix",
        matrix_and_energy,
        (COILS_APART, np.asarray(0.1), np.array([1.0e5, np.nan, -3.0e5])),
    ),
    Edge(
        "coil_set_magnetic_energy",
        "a current that is infinite, beside the matrix",
        matrix_and_energy,
        (COILS_APART, np.asarray(0.1), np.array([1.0e5, np.inf, -3.0e5])),
    ),
]

# ---- flux: two fluxes through one surface, as two results of a coil set are. The second
# field is that of the first with one point changed.
FLUX_FIELD = np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 2.0], [0.5, 0.5, 0.5]])
FLUX_NORMAL = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
FLUX_AREA = np.array([0.5, 2.0, 1.0])


def two_fluxes(function: str) -> Callable[..., jax.Array]:
    model = getattr(bforge, function)
    return lambda field, other_field, normal, area: jnp.stack(
        [model(field, normal, area), model(other_field, normal, area)]
    )


def two_normals(function: str) -> Callable[..., jax.Array]:
    """Two fluxes of one field through one surface, with a normal for each."""
    model = getattr(bforge, function)
    return lambda field, normal, other_normal, area: jnp.stack(
        [model(field, normal, area), model(field, other_normal, area)]
    )


def with_second_point(value: float) -> FloatArray:
    return np.asarray(np.where(np.arange(3)[:, None] == 1, value, FLUX_FIELD), dtype=np.float64)


FLUX_EDGES = [
    Edge(
        function,
        f"a field that is {label} at a point, beside a flux of the same surface",
        two_fluxes(function),
        (FLUX_FIELD, with_second_point(value), FLUX_NORMAL, FLUX_AREA),
    )
    for function, label, value in (
        ("squared_flux", "nan", np.nan),
        ("squared_flux", "infinite", np.inf),
        ("relative_squared_flux", "zero", 0.0),
        ("relative_squared_flux", "nan", np.nan),
        ("relative_squared_flux", "infinite", np.inf),
    )
] + [
    Edge(
        function,
        "a normal that is nan at a point, beside a flux of the same field",
        two_normals(function),
        (
            FLUX_FIELD,
            FLUX_NORMAL,
            np.where(np.arange(3)[:, None] == 1, np.nan, FLUX_NORMAL),
            FLUX_AREA,
        ),
    )
    for function in ("squared_flux", "relative_squared_flux")
]


# ---- field lines
def helical_field(position: jax.Array, pitch: jax.Array) -> jax.Array:
    """A field that circles the z axis and rises by `pitch` per radian."""
    return jnp.stack(
        [-position[:, 1], position[:, 0], pitch * jnp.ones_like(position[:, 0])], axis=-1
    )


def field_with_a_null(position: jax.Array, pitch: jax.Array) -> jax.Array:
    """The helical field below z = 0.3 m, and no field above."""
    return jnp.where(position[:, 2:] > 0.3, 0.0, helical_field(position, pitch))


def field_with_a_hole(position: jax.Array, pitch: jax.Array) -> jax.Array:
    """The helical field below z = 0.3 m, and nan above."""
    return jnp.where(position[:, 2:] > 0.3, jnp.nan, helical_field(position, pitch))


def field_without_a_toroidal_part(position: jax.Array, pitch: jax.Array) -> jax.Array:
    """The helical field below z = 0.3 m, and a field along z above."""
    vertical = jnp.zeros_like(position).at[:, 2].set(1.0)
    return jnp.where(position[:, 2:] > 0.3, vertical, helical_field(position, pitch))


def field_of_a_wire_and_a_field_across(position: jax.Array, scale: jax.Array) -> jax.Array:
    """A wire on the z axis and a uniform field along x, over the uniform field.

    With `scale` a in m, a line that is nearer to the wire than |a| / e where it crosses
    the plane y = 0 comes round, and one further out turns back: `tests/test_field_line.py`
    has the closed form.
    """
    squared_radius = position[:, 0] ** 2 + position[:, 1] ** 2
    return jnp.stack(
        [
            1.0 - scale * position[:, 1] / squared_radius,
            scale * position[:, 0] / squared_radius,
            jnp.zeros_like(squared_radius),
        ],
        axis=-1,
    )


# The second line is near z = 0.3 m and the third starts above it.
LINE_STARTS = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.25], [0.5, 0.5, 0.31]])
# The first line stays below z = 0.3 m for three turns, the second starts on the z axis,
# the third rises above 0.3 m in its second turn and the fourth in its first.
SECTION_STARTS = np.array([[1.0, 0.0, -1.2], [0.0, 0.0, 0.1], [0.8, 0.1, -0.5], [0.5, 0.5, 0.0]])


def traced(field: Callable[[jax.Array, jax.Array], jax.Array]) -> Callable[..., jax.Array]:
    return lambda step_length, start_position, pitch: bforge.trace_field_line(
        lambda position: field(position, pitch), start_position, step_length, 6
    )


def section(
    field: Callable[[jax.Array, jax.Array], jax.Array], steps_per_turn: int = 8
) -> Callable[..., jax.Array]:
    return lambda start_position, pitch: bforge.poincare_section(
        lambda position: field(position, pitch), start_position, 3, steps_per_turn
    )


FIELD_LINE_EDGES = [
    Edge(
        "trace_field_line",
        "lines that meet a field of zero",
        traced(field_with_a_null),
        (np.asarray(0.1), LINE_STARTS, np.asarray(0.2)),
    ),
    Edge(
        "trace_field_line",
        "lines that meet a field that is not finite",
        traced(field_with_a_hole),
        (np.asarray(0.1), LINE_STARTS, np.asarray(0.2)),
    ),
    Edge(
        "trace_field_line",
        "a step length of zero",
        traced(helical_field),
        (np.asarray(0.0), LINE_STARTS, np.asarray(0.2)),
        (np.asarray(1.0), np.zeros_like(LINE_STARTS), np.zeros(())),
        "inside",
    ),
    Edge(
        "poincare_section",
        "a line that starts on the z axis",
        section(helical_field),
        (SECTION_STARTS[:2], np.asarray(0.05)),
    ),
    Edge(
        "poincare_section",
        "lines that meet a field of zero",
        section(field_with_a_null),
        (SECTION_STARTS, np.asarray(0.05)),
    ),
    Edge(
        "poincare_section",
        "lines that meet a field without a toroidal part",
        section(field_without_a_toroidal_part),
        (SECTION_STARTS, np.asarray(0.05)),
    ),
    Edge(
        "poincare_section",
        "lines that meet a field that is not finite",
        section(field_with_a_hole),
        (SECTION_STARTS, np.asarray(0.05)),
    ),
    # The first line comes round and the second turns back in its toroidal angle and ends.
    Edge(
        "poincare_section",
        "a line that turns back, beside one that comes round",
        section(field_of_a_wire_and_a_field_across, 64),
        (np.array([[0.25, 0.0, 0.1], [1.0, 0.0, -0.2]]), np.asarray(1.0)),
    ),
    Edge(
        "trace_field_line",
        "a start that is nan",
        traced(helical_field),
        (
            np.asarray(0.1),
            np.where(np.arange(3)[:, None] == 1, np.nan, LINE_STARTS),
            np.asarray(0.2),
        ),
    ),
    Edge(
        "poincare_section",
        "a start that is nan",
        section(helical_field),
        (np.where(np.arange(4)[:, None] == 2, np.nan, SECTION_STARTS), np.asarray(0.05)),
    ),
]

# ---- surface
TORUS = np.array([[[3.0, 0.0]], [[1.0, 1.0]]])
# R = 3 + cos(theta) - cos(2 theta) and Z = sin(theta) - sin(2 theta) / 2: both derivatives
# with respect to the poloidal angle are zero at the angle zero, where the first three
# points of the grid are.
PINCHED = np.array([[[3.0, 0.0]], [[1.0, 1.0]], [[-1.0, -0.5]]])
PINCH_OPENS = np.array([[[0.0, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]])

SURFACE_EDGES = [
    Edge(
        "surface_position",
        "no field periods",
        lambda coefficients: bforge.surface_position(coefficients, 0, 4, 3),
        (TORUS,),
    ),
    Edge(
        "surface_normal",
        "points at which a derivative of the surface is zero",
        lambda coefficients: bforge.surface_normal(coefficients, 2, 4, 3),
        (PINCHED,),
    ),
    Edge(
        "surface_element_area",
        "elements without area beside others",
        lambda coefficients: bforge.surface_element_area(coefficients, 2, 4, 3),
        (PINCHED,),
    ),
    Edge(
        "surface_element_area",
        "the elements without area",
        lambda coefficients: bforge.surface_element_area(coefficients, 2, 4, 3)[:3],
        (PINCHED,),
        (PINCH_OPENS,),
        "zero",
    ),
]

# ---- deviation: two coils above a torus, and their images below. With one coil alone
# the result would not change with the current, and the two modes would be compared on
# the rounding of a derivative of zero.
TWO_COILS = np.array(
    [
        [[0.0, 0.0, 0.8], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.5], [0.0, 1.2, 0.0], [1.2, 0.0, 0.0]],
    ]
)
SMALL_TORUS = np.array([[[1.0, 0.0]], [[0.3, 0.3]]])


def sensitivity(
    point_count: int = 8, field_period_count: int = 1, poloidal_point_count: int = 4
) -> Callable[..., jax.Array]:
    return lambda coils, currents, surface, angle: bforge.curve_set_deviation_sensitivity(
        coils, point_count, currents, field_period_count, surface, poloidal_point_count, 2, angle
    )


def deviation_point(angle: float) -> tuple[FloatArray, ...]:
    return (TWO_COILS, np.array([1.0e5, 6.0e4]), SMALL_TORUS, np.asarray(angle))


TOWARDS_FINITE_ANGLES = (
    np.zeros_like(TWO_COILS),
    np.zeros(2),
    np.zeros_like(SMALL_TORUS),
    np.asarray(-1.0),
)

DEVIATION_EDGES = [
    Edge(
        "curve_set_deviation_sensitivity",
        "an infinite correlation angle",
        sensitivity(),
        deviation_point(np.inf),
        TOWARDS_FINITE_ANGLES,
        "zero",
    ),
    Edge(
        "curve_set_deviation_sensitivity",
        "a correlation angle of zero",
        sensitivity(),
        deviation_point(0.0),
    ),
    Edge(
        "curve_set_deviation_sensitivity",
        "no points on a coil",
        sensitivity(point_count=0),
        deviation_point(0.7),
    ),
    Edge(
        "curve_set_deviation_sensitivity",
        "no field periods",
        sensitivity(field_period_count=0),
        deviation_point(0.7),
    ),
    Edge(
        "curve_set_deviation_sensitivity",
        "no points of the boundary",
        sensitivity(poloidal_point_count=0),
        deviation_point(0.7),
    ),
    Edge(
        "curve_set_deviation_sensitivity",
        "currents of zero, beside a result with the same coils, boundary and angle",
        lambda coils, currents, no_currents, surface, angle: jnp.stack(
            [
                sensitivity()(coils, currents, surface, angle),
                sensitivity()(coils, no_currents, surface, angle),
            ]
        ),
        (TWO_COILS, np.array([1.0e5, 6.0e4]), np.zeros(2), SMALL_TORUS, np.asarray(0.7)),
    ),
]

EDGES: list[Edge] = [
    # Costs, the conductor, the quench, curves, winding packs, forces, coil sets and clearances.
    # curve
    Edge(
        "curve_tangent",
        "a point at which the curve stops",
        lambda curve: bforge.curve_tangent(curve, 8),
        (CARDIOID,),
    ),
    Edge(
        "curve_curvature",
        "a point at which the curve stops",
        lambda curve: bforge.curve_curvature(curve, 8),
        (CARDIOID,),
    ),
    Edge(
        "curve_curvature",
        "a straight point",
        lambda curve: bforge.curve_curvature(curve, 8),
        (STRAIGHT_POINT,),
    ),
    Edge(
        "curve_curvature",
        "its slope at a straight point",
        lambda curve: bforge.curve_curvature(curve, 8)[2],
        (STRAIGHT_POINT,),
        (ANY_CHANGE,),
        "zero",
    ),
    Edge(
        "curve_torsion",
        "a point at which the curve stops",
        lambda curve: bforge.curve_torsion(curve + 0.1 * np.eye(5, 3, k=-2), 8),
        (CARDIOID,),
    ),
    Edge(
        "curve_torsion",
        "a straight point",
        lambda curve: bforge.curve_torsion(curve + 0.1 * np.eye(7, 3, k=-2), 8),
        (STRAIGHT_POINT,),
    ),
    Edge(
        "curve_length",
        "a point at which the curve stops, and a shift",
        lambda curve: bforge.curve_length(curve, 8),
        (CARDIOID,),
        (SHIFT,),
        "zero",
    ),
    Edge(
        "curve_speed_variance",
        "a point at which the curve stops, and a shift",
        lambda curve: bforge.curve_speed_variance(curve, 8),
        (CARDIOID,),
        (SHIFT,),
        "zero",
    ),
    # coil_force
    Edge(
        "curve_self_magnetic_field",
        "a point at which the curve stops",
        lambda curve, current, radius: bforge.curve_self_magnetic_field(curve, 8, current, radius),
        (CARDIOID, np.asarray(1.0e6), np.asarray(0.05)),
    ),
    Edge(
        "curve_self_force_per_length",
        "a point at which the curve stops",
        lambda curve, current, radius: bforge.curve_self_force_per_length(
            curve, 8, current, radius
        ),
        (CARDIOID, np.asarray(1.0e6), np.asarray(0.05)),
    ),
    Edge(
        "curve_force_per_length",
        "a point at which the curve stops",
        lambda curve, current, field: bforge.curve_force_per_length(curve, 8, current, field),
        (CARDIOID, np.asarray(2.0e5), RNG.normal(size=(8, 3))),
    ),
    Edge(
        "curve_force_per_length",
        "a point at which the field is nan",
        lambda curve, current, field: bforge.curve_force_per_length(curve, 8, current, field),
        (
            CIRCLE,
            np.asarray(2.0e5),
            np.where(np.arange(8)[:, None] == 3, np.nan, RNG.normal(size=(8, 3))),
        ),
    ),
    # winding_pack
    Edge(
        "winding_pack_normal",
        "a point at which the curve stops",
        lambda curve, rotation: bforge.winding_pack_normal(curve, 8, rotation),
        (CARDIOID, np.asarray(0.2)),
    ),
    Edge(
        "winding_pack_normal",
        "a point without a frame",
        lambda curve, rotation: bforge.winding_pack_normal(curve, 8, rotation),
        (FRAMELESS, np.asarray(0.2)),
    ),
    Edge(
        "winding_pack_binormal",
        "a point at which the curve stops",
        lambda curve, rotation: bforge.winding_pack_binormal(curve, 8, rotation),
        (CARDIOID, np.asarray(0.2)),
    ),
    Edge(
        "winding_pack_binormal",
        "a point without a frame",
        lambda curve, rotation: bforge.winding_pack_binormal(curve, 8, rotation),
        (FRAMELESS, np.asarray(0.2)),
    ),
    Edge(
        "winding_pack_self_magnetic_field",
        "a point at which the curve stops",
        lambda curve, current, width, ratio: bforge.winding_pack_self_magnetic_field(
            curve, 8, current, width, ratio
        ),
        (CARDIOID, np.asarray(1.0e6), np.asarray(0.1), np.asarray(1.5)),
    ),
    Edge(
        "winding_pack_self_force_per_length",
        "a point at which the curve stops",
        lambda curve, current, width, ratio: bforge.winding_pack_self_force_per_length(
            curve, 8, current, width, ratio
        ),
        (CARDIOID, np.asarray(1.0e6), np.asarray(0.1), np.asarray(1.5)),
    ),
    Edge(
        "winding_pack_magnetic_field",
        "a point without a frame",
        lambda curve, current, width, ratio, rotation: bforge.winding_pack_magnetic_field(
            curve, 8, current, width, ratio, rotation, 0.01, 0.02
        ),
        (FRAMELESS, np.asarray(1.0e6), np.asarray(0.1), np.asarray(1.5), np.asarray(0.2)),
    ),
    Edge(
        "winding_pack_magnetic_field",
        "a place outside the conductor",
        lambda curve, current, width, ratio, offset: bforge.winding_pack_magnetic_field(
            curve, 8, current, width, ratio, 0.2, offset, 0.02
        ),
        (
            CIRCLE,
            np.asarray(1.0e6),
            np.asarray(0.1),
            np.asarray(1.5),
            np.where(np.arange(8) == 3, 0.06, 0.01),
        ),
    ),
    Edge(
        "winding_pack_magnetic_field",
        "a place on a face, by the offset across it",
        lambda offset: bforge.winding_pack_magnetic_field(
            CIRCLE, 8, 1.0e6, 0.05, 0.5, 0.0, offset, 0.0
        )[0],
        (np.asarray(-0.025),),
        (np.asarray(1.0e-2),),
        "inside",
    ),
    Edge(
        "winding_pack_magnetic_field",
        "a place on a face, by the width",
        lambda width: bforge.winding_pack_magnetic_field(
            CIRCLE, 8, 1.0e6, width, 0.5, 0.0, -0.025, 0.0
        )[0],
        (np.asarray(0.05),),
        (np.asarray(1.0e-2),),
        "inside",
    ),
    Edge(
        "winding_pack_magnetic_field",
        "a place on a face, by the ratio",
        lambda ratio: bforge.winding_pack_magnetic_field(
            CIRCLE, 8, 1.0e6, 0.05, ratio, 0.0, 0.0, 0.05
        )[0],
        (np.asarray(0.5),),
        (np.asarray(-1.0e-1),),
        "inside",
    ),
    Edge(
        "winding_pack_magnetic_field",
        "a corner that the place moves with",
        lambda width, ratio: bforge.winding_pack_magnetic_field(
            CIRCLE, 8, 1.0e6, width, ratio, 0.0, 0.5 * width, 0.5 * width / ratio
        )[0],
        (np.asarray(0.05), np.asarray(0.5)),
        (np.asarray(1.0e-2), np.asarray(3.0e-2)),
        "inside",
    ),
    Edge(
        "winding_pack_peak_field",
        "a point at which the curve stops",
        lambda curve, current, width, ratio, rotation: bforge.winding_pack_peak_field(
            curve, 8, current, width, ratio, rotation, 2
        ),
        (CARDIOID, np.asarray(1.0e6), np.asarray(0.1), np.asarray(1.5), np.asarray(0.2)),
    ),
    Edge(
        "winding_pack_peak_field",
        "a point without a frame",
        lambda curve, current, width, ratio, rotation: bforge.winding_pack_peak_field(
            curve, 8, current, width, ratio, rotation, 2
        ),
        (FRAMELESS, np.asarray(1.0e6), np.asarray(0.1), np.asarray(1.5), np.asarray(0.2)),
    ),
    # tape
    Edge(
        "tape_bending_strain",
        "a point without a frame",
        lambda curve, rotation, width: bforge.tape_bending_strain(curve, 8, rotation, width),
        (FRAMELESS, np.asarray(0.2), np.asarray(0.004)),
    ),
    Edge(
        "tape_bending_strain",
        "a point at which the curve stops",
        lambda curve, rotation, width: bforge.tape_bending_strain(curve, 8, rotation, width),
        (CARDIOID, np.asarray(0.2), np.asarray(0.004)),
    ),
    Edge(
        "tape_bending_strain",
        "a strain of zero",
        lambda rotation: bforge.tape_bending_strain(CIRCLE, 4, rotation, 0.004),
        (np.array([0.0, 0.3, 0.5, 0.7]),),
        (np.array([1.0, 0.0, 0.0, 0.0]),),
        "zero",
    ),
    Edge(
        "tape_torsional_strain",
        "a point without a frame",
        lambda curve, rotation, width: bforge.tape_torsional_strain(curve, 8, rotation, width),
        (FRAMELESS, np.asarray(0.2), np.asarray(0.004)),
    ),
    Edge(
        "tape_strain",
        "a point without a frame",
        lambda curve, rotation, width: bforge.tape_strain(curve, 8, rotation, width),
        (FRAMELESS, np.asarray(0.2), np.asarray(0.004)),
    ),
    Edge(
        "tape_strain",
        "a point at which the curve stops",
        lambda curve, rotation, width: bforge.tape_strain(curve, 8, rotation, width),
        (CARDIOID, np.asarray(0.2), np.asarray(0.004)),
    ),
    Edge(
        "tape_strain",
        "a bending strain of zero",
        lambda rotation: bforge.tape_strain(CIRCLE, 4, rotation, 0.004)[0],
        (np.asarray(0.0),),
        (np.asarray(1.0),),
        "zero",
    ),
    # bend_radius
    Edge(
        "curve_bend_radius",
        "a straight point",
        lambda curve, length: bforge.curve_bend_radius(curve, 8, length),
        (STRAIGHT_POINT, np.asarray(1.0e-3)),
    ),
    Edge(
        "winding_pack_bend_radius",
        "a straight point",
        lambda curve, width, ratio, rotation, length: bforge.winding_pack_bend_radius(
            curve, 8, width, ratio, rotation, length
        ),
        (STRAIGHT_POINT, np.asarray(0.05), np.asarray(1.5), np.asarray(0.2), np.asarray(1.0e-3)),
    ),
    # coil_set
    Edge(
        "curve_set_magnetic_field",
        "a point on a point of a coil, and one that is nan",
        lambda coils, currents, position: bforge.curve_set_magnetic_field(
            coils, 8, currents, position
        ),
        (
            RINGS,
            CURRENTS,
            np.concatenate(
                [
                    RNG.normal(size=(3, 3)),
                    np.asarray(bforge.curve_position(RINGS[1], 8))[2:3],
                    [[np.nan, 0.0, 1.0]],
                ]
            ),
        ),
    ),
    Edge(
        "curve_set_force_per_length",
        "a coil with a point at which it stops",
        lambda coils, currents, radius: bforge.curve_set_force_per_length(
            coils, 8, currents, radius
        ),
        (WITH_A_CUSP, CURRENTS, np.asarray(0.05)),
    ),
    Edge(
        "winding_pack_set_force_per_length",
        "a coil with a point at which it stops",
        lambda coils, currents, width, ratio: bforge.winding_pack_set_force_per_length(
            coils, 8, currents, width, ratio
        ),
        (WITH_A_CUSP, CURRENTS, np.asarray(0.1), np.asarray(1.5)),
    ),
    Edge(
        "winding_pack_set_stress",
        "a coil with a point at which it stops",
        lambda coils, currents, width, ratio: bforge.winding_pack_set_stress(
            coils, 8, currents, width, ratio
        ),
        (WITH_A_CUSP, CURRENTS, np.asarray(0.1), np.asarray(1.5)),
    ),
    Edge(
        "winding_pack_set_stress",
        "no force",
        lambda coils, currents, width, ratio: bforge.winding_pack_set_stress(
            coils, 8, currents, width, ratio
        ),
        (RINGS, np.zeros(3), np.asarray(0.1), np.asarray(1.5)),
        (np.zeros_like(RINGS), np.ones(3), np.asarray(0.0), np.asarray(0.0)),
        "zero",
    ),
    Edge(
        "winding_pack_set_peak_field",
        "a coil with a point without a frame",
        lambda coils, currents, width, ratio, rotation: bforge.winding_pack_set_peak_field(
            coils, 8, currents, width, ratio, rotation, 2
        ),
        (WITH_A_FRAMELESS, CURRENTS, np.asarray(0.1), np.asarray(1.5), np.asarray(0.2)),
    ),
    # fidelity: without an axis the reference field strength is nan, alone of the 22 numbers.
    Edge(
        "coil_set_reference",
        "coils without a magnetic axis",
        reference_numbers,
        (np.asarray(20.0), np.asarray(0.8), np.asarray(1.2), np.asarray(0.06), np.asarray(0.01)),
    ),
    # clearance
    Edge(
        "curve_set_coil_distance",
        "centre lines that touch",
        lambda coils, length: bforge.curve_set_coil_distance(coils, 8, length),
        (
            np.stack(
                [
                    coil_ring(0.0, 3.0, 1.0),
                    coil_ring(0.0, 3.0, 1.0) + np.array([[2.0, 0.0, 0.0]] + [[0.0, 0.0, 0.0]] * 4),
                ]
            ),
            np.asarray(1.0e-3),
        ),
    ),
    Edge(
        "curve_set_plasma_distance",
        "a point of the plasma on a centre line",
        lambda coils, plasma, length: bforge.curve_set_plasma_distance(coils, 8, plasma, length),
        (
            RINGS,
            np.concatenate([PLASMA, np.asarray(bforge.curve_position(RINGS[0], 8))[1:2]]),
            np.asarray(1.0e-3),
        ),
    ),
    Edge(
        "winding_pack_set_coil_clearance",
        "winding packs apart",
        lambda coils, width, ratio, rotation, length: bforge.winding_pack_set_coil_clearance(
            coils, 8, width, ratio, rotation, 2, length
        ),
        (RINGS, np.asarray(0.1), np.asarray(1.5), np.asarray(0.2), np.asarray(1.0e-3)),
    ),
    Edge(
        "winding_pack_set_plasma_clearance",
        "winding packs away from the plasma",
        lambda coils, width, ratio, rotation, plasma, length: (
            bforge.winding_pack_set_plasma_clearance(
                coils, 8, width, ratio, rotation, plasma, length
            )
        ),
        (RINGS, np.asarray(0.1), np.asarray(1.5), np.asarray(0.2), PLASMA, np.asarray(1.0e-3)),
    ),
    # A width of zero puts a winding pack on its centre line, and the clearance is a number
    # there, with a slope: a guard that held it would leave the value and lose the slope.
    Edge(
        "winding_pack_set_plasma_clearance",
        "a width of zero, by the width",
        lambda coils, width, ratio: bforge.winding_pack_set_plasma_clearance(
            coils, 8, width, ratio, 0.2, PLASMA, 1.0e-3
        ),
        (RINGS, np.asarray(0.0), np.asarray(1.5)),
        (np.zeros_like(RINGS), np.asarray(1.0), np.asarray(0.0)),
        "inside",
    ),
    Edge(
        "winding_pack_set_plasma_clearance",
        "a width of zero, by the coils",
        lambda coils, width, ratio: bforge.winding_pack_set_plasma_clearance(
            coils, 8, width, ratio, 0.2, PLASMA, 1.0e-3
        ),
        (RINGS, np.asarray(0.0), np.asarray(1.5)),
        (
            0.01 * np.random.default_rng(12).normal(size=RINGS.shape),
            np.asarray(0.0),
            np.asarray(0.0),
        ),
        "inside",
    ),
    # The plasma, the fusion power, the powers of the plant and the neutrons.
    # Two negative values give a number with no meaning, which is finite and has the
    # derivatives of the formula: the guard of the root must leave it alone.
    Edge(
        "iss04_loss_power",
        "a negative energy with a negative enhancement",
        bforge.iss04_loss_power,
        base_point(
            "iss04_loss_power",
            thermal_energy=np.array([1.0e9, -1.0e9, 1.1e9]),
            confinement_enhancement=-1.2,
        ),
        change_of("iss04_loss_power", thermal_energy=np.array([0.0, -1.0e9, 0.0])),
        "inside",
    ),
    Edge(
        "sudo_density_limit",
        "a negative power with a negative field strength",
        bforge.sudo_density_limit,
        base_point(
            "sudo_density_limit",
            absorbed_power=np.array([5.0e8, -5.0e8, 5.5e8]),
            magnetic_field_strength=-5.5,
        ),
        change_of("sudo_density_limit", absorbed_power=np.array([0.0, -5.0e8, 0.0])),
        "inside",
    ),
    # No heating power over no efficiency is nan, where the cases above have inf.
    Edge(
        "heating_electric_power",
        "no heating power at an efficiency of zero",
        bforge.heating_electric_power,
        (np.array([2.0e7, 0.0, 2.2e7]), np.array([0.5, 0.0, 0.55])),
    ),
    # The geometry, the radial build and the magnets.
    Edge(
        "peak_coil_field",
        "winding_pack_ratio of 0 with an exponent of 1",
        _peak_field_of_a_ratio,
        (_RATIOS, np.asarray(1.0e7), np.asarray(1.0)),
        (_TO_A_RATIO, np.asarray(0.0), np.asarray(0.0)),
        "inside",
    ),
    Edge(
        "peak_coil_field",
        "winding_pack_ratio of 0 with an exponent below 1",
        _peak_field_of_a_ratio,
        (_RATIOS, np.asarray(1.0e7), np.asarray(0.5)),
        (_TO_A_RATIO, np.asarray(0.0), np.asarray(0.0)),
        "zero",
    ),
    # With an exponent of 1 the power of a negative ratio is finite, and its derivative
    # with respect to the exponent, the logarithm of a negative number, is not.
    Edge(
        "peak_coil_field",
        "winding_pack_ratio of -1.2 with an exponent of 1",
        _peak_field_of_a_ratio,
        (np.array([1.2, -1.2, 1.5]), np.asarray(1.0e7), np.asarray(1.0)),
    ),
    # A strain for which the strain function is negative gives zero at a temperature that
    # is not positive: at -4.2 K, at 0 K, and at -40 K, at which the factor of the
    # temperature is negative too.
    Edge(
        "nb3sn_critical_current_density",
        "a strain far outside the range at a temperature that is not positive",
        bforge.nb3sn_critical_current_density,
        (
            np.asarray(12.0),
            np.array([4.2, -4.2, 0.0, -40.0]),
            np.array([-0.005, -0.05, -0.05, -0.05]),
        ),
    ),
    # 20 K and 95 K are above the critical temperatures, 16.06 K and 90 K. The second point
    # is at zero field, at which the fits diverge below those temperatures.
    Edge(
        "nb3sn_critical_current_density",
        "zero field above the critical temperature",
        lambda field, temperature: bforge.nb3sn_critical_current_density(field, temperature, 0.0),
        (np.array([12.0, 0.0, 0.5]), np.array([4.2, 20.0, 20.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0])),
        "zero",
    ),
    Edge(
        "rebco_critical_current_density",
        "zero field above the critical temperature",
        bforge.rebco_critical_current_density,
        (np.array([12.0, 0.0, 0.5]), np.array([4.2, 95.0, 95.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0])),
        "zero",
    ),
    # Filaments, loops, the inductance, the flux, field lines, surfaces and deviations.
    *filament_edges("filament_magnetic_field"),
    *filament_edges("filament_vector_potential"),
    *loop_edges("loop_magnetic_field"),
    *loop_edges("loop_vector_potential"),
    *INDUCTANCE_EDGES,
    *ENERGY_EDGES,
    *FLUX_EDGES,
    *FIELD_LINE_EDGES,
    *SURFACE_EDGES,
    *DEVIATION_EDGES,
]

# A conductor whose size is zero or below has no field, no force and no stress, and a
# winding pack whose ratio is zero has no second side. Each case sets the result at such a
# size beside that at a good one, which shares the coils and the currents with it, as one
# design stands beside another. A clearance and a bend radius are numbers at some of these
# sizes, and must then have derivatives that are.
ONE_COIL = coil_ring(0.3, 3.0, 1.0)
ONE_CURRENT: FloatArray = np.asarray(1.0e5)
ROUND_WITHOUT_A_SIZE: dict[str, tuple[float, ...]] = {
    "a radius of zero": (0.0,),
    "a radius of minus zero": (-0.0,),
    "a negative radius": (-0.03,),
}
PACK_WITHOUT_A_SIZE: dict[str, tuple[float, ...]] = {
    "a width of zero": (0.0, 1.5),
    "a negative width": (-0.06, 1.5),
    "a ratio of zero": (0.06, 0.0),
    "a ratio of minus zero": (0.06, -0.0),
    "a negative ratio": (0.06, -1.5),
    "no width and no ratio": (0.0, 0.0),
    "a negative width and no ratio": (-0.06, 0.0),
}
# For each function: the call with the sizes last, the coils, the currents, sizes inside
# the domain, and the sizes outside it.
SizedCase = tuple[
    Callable[..., jax.Array],
    FloatArray,
    FloatArray,
    tuple[float, ...],
    dict[str, tuple[float, ...]],
]
SIZED: dict[str, SizedCase] = {
    "curve_self_magnetic_field": (
        lambda curve, current, radius: bforge.curve_self_magnetic_field(curve, 8, current, radius),
        ONE_COIL,
        ONE_CURRENT,
        (0.03,),
        ROUND_WITHOUT_A_SIZE,
    ),
    "curve_self_force_per_length": (
        lambda curve, current, radius: bforge.curve_self_force_per_length(
            curve, 8, current, radius
        ),
        ONE_COIL,
        ONE_CURRENT,
        (0.03,),
        ROUND_WITHOUT_A_SIZE,
    ),
    "curve_set_force_per_length": (
        lambda coils, currents, radius: bforge.curve_set_force_per_length(
            coils, 8, currents, radius
        ),
        RINGS,
        CURRENTS,
        (0.03,),
        ROUND_WITHOUT_A_SIZE,
    ),
    "winding_pack_self_magnetic_field": (
        lambda curve, current, width, ratio: bforge.winding_pack_self_magnetic_field(
            curve, 8, current, width, ratio
        ),
        ONE_COIL,
        ONE_CURRENT,
        (0.06, 1.5),
        PACK_WITHOUT_A_SIZE,
    ),
    "winding_pack_self_force_per_length": (
        lambda curve, current, width, ratio: bforge.winding_pack_self_force_per_length(
            curve, 8, current, width, ratio
        ),
        ONE_COIL,
        ONE_CURRENT,
        (0.06, 1.5),
        PACK_WITHOUT_A_SIZE,
    ),
    "winding_pack_magnetic_field": (
        lambda curve, current, width, ratio: bforge.winding_pack_magnetic_field(
            curve, 8, current, width, ratio, 0.2, 0.0, 0.0
        ),
        ONE_COIL,
        ONE_CURRENT,
        (0.06, 1.5),
        PACK_WITHOUT_A_SIZE,
    ),
    "winding_pack_peak_field": (
        lambda curve, current, width, ratio: bforge.winding_pack_peak_field(
            curve, 8, current, width, ratio, 0.2, 2
        ),
        ONE_COIL,
        ONE_CURRENT,
        (0.06, 1.5),
        PACK_WITHOUT_A_SIZE,
    ),
    "winding_pack_set_force_per_length": (
        lambda coils, currents, width, ratio: bforge.winding_pack_set_force_per_length(
            coils, 8, currents, width, ratio
        ),
        RINGS,
        CURRENTS,
        (0.06, 1.5),
        PACK_WITHOUT_A_SIZE,
    ),
    "winding_pack_set_stress": (
        lambda coils, currents, width, ratio: bforge.winding_pack_set_stress(
            coils, 8, currents, width, ratio
        ),
        RINGS,
        CURRENTS,
        (0.06, 1.5),
        PACK_WITHOUT_A_SIZE,
    ),
    "winding_pack_set_peak_field": (
        lambda coils, currents, width, ratio: bforge.winding_pack_set_peak_field(
            coils, 8, currents, width, ratio, 0.2, 2
        ),
        RINGS,
        CURRENTS,
        (0.06, 1.5),
        PACK_WITHOUT_A_SIZE,
    ),
    # The currents do not enter these three.
    "winding_pack_bend_radius": (
        lambda curve, _, width, ratio: bforge.winding_pack_bend_radius(
            curve, 8, width, ratio, 0.2, 1.0e-3
        ),
        ONE_COIL,
        ONE_CURRENT,
        (0.06, 1.5),
        PACK_WITHOUT_A_SIZE,
    ),
    "winding_pack_set_coil_clearance": (
        lambda coils, _, width, ratio: bforge.winding_pack_set_coil_clearance(
            coils, 8, width, ratio, 0.2, 2, 1.0e-3
        ),
        RINGS,
        CURRENTS,
        (0.06, 1.5),
        PACK_WITHOUT_A_SIZE,
    ),
    "winding_pack_set_plasma_clearance": (
        lambda coils, _, width, ratio: bforge.winding_pack_set_plasma_clearance(
            coils, 8, width, ratio, 0.2, PLASMA, 1.0e-3
        ),
        RINGS,
        CURRENTS,
        (0.06, 1.5),
        PACK_WITHOUT_A_SIZE,
    ),
}


def beside_a_good_size(
    call: Callable[..., jax.Array], good: tuple[float, ...]
) -> Callable[..., jax.Array]:
    """The result at sizes inside the domain, that at the sizes given, and those sizes.

    The sizes come back as results of their own, whose derivative with respect to
    themselves is 1: a result without a value that passed a derivative on to its own size
    would spoil it in reverse mode, as it would for any other result that shares the size.
    """

    def both(geometry: jax.Array, current: jax.Array, *sizes: jax.Array) -> jax.Array:
        return jnp.concatenate(
            [
                jnp.ravel(call(geometry, current, *good)),
                jnp.ravel(call(geometry, current, *sizes)),
                jnp.stack(sizes),
            ]
        )

    return both


EDGES += [
    Edge(
        function,
        f"{label}, beside a conductor with a size",
        beside_a_good_size(call, good),
        (geometry, current, *(np.asarray(size) for size in sizes)),
    )
    for function, (call, geometry, current, good, without) in SIZED.items()
    for label, sizes in without.items()
]

# The public functions that compute a quantity and whose docstring names no edge.
WITHOUT_AN_EDGE: dict[str, str] = {
    "capital_cost": "a product of its arguments",
    "curve_position": "a sum of the terms of a series",
    "curve_filament_vertices": "a sum of the terms of a series",
    "filament_curve_coefficients": "linear in the vertices",
    "symmetric_coil_set": "turns and mirrors of the coils",
    "symmetric_coil_currents": "the currents and their negatives",
    "auxiliary_heating_power": "a sum of products of its arguments",
    "thermal_power": "a sum of products of its arguments",
    "coolant_pumping_power": "a product of its arguments",
    "gross_electric_power": "a product of sums of its arguments",
    "net_electric_power": "a sum of its arguments",
    "coil_neutron_fluence": "a product of its arguments and an exponential",
    "torus_volume": "a product of its arguments",
    "blanket_volume": "a polynomial in its arguments",
    "shield_volume": "a polynomial in its arguments",
    "structure_volume": "a polynomial in its arguments",
    "fusion_island_volume": "a polynomial in its arguments",
    "coil_thickness": "a sum of its arguments",
    "required_coil_distance": "a sum of its arguments",
    "stored_magnetic_energy": "a product of its arguments",
}
# The public functions that compute no quantity, which CLAUDE.md names: they read a file,
# make an object for another function to take, or run the optimizer.
NOT_A_QUANTITY = {
    "assemble",
    "at_least",
    "at_most",
    "equal_to",
    "optimize",
    "optimize_with_corrections",
    "read_makegrid_coils",
}
# The two that return an assembly, whose quantities are walked at the end of this module.
ASSEMBLIES = {"stellarator_coils", "stellarator_plant"}

ALL_EDGES = [scalar_edge(*entry) for entry in SCALAR_EDGES] + EDGES

# The functions of scalars: every argument has a value in BASE.
SCALAR_FUNCTIONS = sorted(
    name
    for name in bforge.__all__
    if inspect.isfunction(getattr(bforge, name))
    and all(parameter in BASE for parameter in inspect.signature(getattr(bforge, name)).parameters)
)
# A quantity that a model computes can reach the next model as inf, where the model that
# computed it has no value. A quantity that only a caller gives is nan at the worst.
COMPUTED = set(bforge.stellarator_plant().outputs) | set(COIL_ASSEMBLY.outputs)
ARGUMENT_EDGES = [
    scalar_edge(function, argument, value)
    for function in SCALAR_FUNCTIONS
    for argument in inspect.signature(getattr(bforge, function)).parameters
    for value in ((np.nan, np.inf, -np.inf) if argument in COMPUTED else (np.nan,))
]


def test_every_public_function_that_computes_a_quantity_is_walked() -> None:
    functions = {
        name
        for name in bforge.__all__
        if inspect.isfunction(getattr(bforge, name)) and name not in NOT_A_QUANTITY | ASSEMBLIES
    }
    walked = {edge.function for edge in ALL_EDGES}

    assert walked.isdisjoint(WITHOUT_AN_EDGE)
    assert walked | set(WITHOUT_AN_EDGE) == functions


@pytest.mark.parametrize("edge", ALL_EDGES, ids=lambda edge: f"{edge.function}: {edge.label}")
def test_derivatives_at_an_edge_follow_the_rule(edge: Edge) -> None:
    check_edge(edge)


@pytest.mark.parametrize("edge", ARGUMENT_EDGES, ids=lambda edge: f"{edge.function}: {edge.label}")
def test_argument_that_is_no_number_leaves_the_derivatives_of_the_other_entries(
    edge: Edge,
) -> None:
    # One derivative in each mode, of all the entries that have a value at once: along a
    # change of every argument in forward mode, and with a zero passed back to the entries
    # without a value in reverse mode, which is where a product with nan or inf shows.
    point = tuple(jnp.asarray(argument) for argument in edge.point)
    value, slope = jax.jvp(edge.call, point, tuple(jnp.ones_like(part) for part in point))
    has_value = jnp.isfinite(value)

    assert bool(has_value[0] & has_value[2])
    assert np.all(np.isfinite(np.asarray(slope)[np.asarray(has_value)]))
    _, pull_back = jax.vjp(edge.call, *point)
    for part in pull_back(jnp.where(has_value, 1.0, 0.0)):
        assert np.all(np.isfinite(np.asarray(part)))


# The two assemblies. A result of one model is an argument of another, and an optimizer
# takes the derivatives of several results at once, in reverse mode where there are many
# variables.

Jacobian = Callable[[dict[str, jax.Array]], dict[str, jax.Array]]


def coils_with_second(coil: FloatArray) -> FloatArray:
    """The two rings with the second replaced by another coil of five rows."""
    return np.stack([COIL_RINGS[0], coil])


# A figure of eight in the plane y = 0.5 about (2, 0.5, 0.3), which passes through its centroid
# at two points of a grid of 16, a loop about the z axis, whose centroid is on that axis, and
# the curve without a frame at its first point, away from the x axis, about which the coils
# of one field period are turned onto their images.
EIGHT = np.zeros((5, 3))
EIGHT[0], EIGHT[2, 0], EIGHT[3, 2] = [2.0, 0.5, 0.3], 0.4, 0.3
LOOP_ABOUT_THE_AXIS = np.zeros((5, 3))
LOOP_ABOUT_THE_AXIS[0, 2], LOOP_ABOUT_THE_AXIS[1, 1], LOOP_ABOUT_THE_AXIS[2, 0] = 0.8, 0.5, 0.5
FRAMELESS_COIL = 0.3 * FRAMELESS
FRAMELESS_COIL[0] = [0.9, 0.9, 0.2]
# A coil whose first point of a grid is the first point of the first ring, exactly: the
# cosine row is along z, so that the centre less that row and then with it has the
# components of the point again.
MEETING_COIL = np.zeros((5, 3))
MEETING_COIL[1], MEETING_COIL[2] = [0.3, -0.3, 0.0], [0.0, 0.0, 0.4]
MEETING_COIL[0] = COIL_RINGS[0][0] + COIL_RINGS[0][2] - MEETING_COIL[2]

# What each case changes in the inputs, and results that it must leave without a value: the
# case is then the edge that its name says.
COIL_CASES: dict[str, tuple[dict[str, ArrayLike], set[str]]] = {
    "one coil without a current": ({"coil_currents": np.array([1.0e5, 0.0])}, set()),
    "no coil with a current": (
        {"coil_currents": np.zeros(2)},
        {
            "relative_squared_flux",
            "closed_line_residue",
            "magnetic_field_strength",
            "coil_set_inductance",
        },
    ),
    "coils without a magnetic axis": ({}, {"magnetic_field_strength"}),
    "a coil that stops at a point": (
        {
            "coil_set_coefficients": coils_with_second(
                0.2 * CARDIOID + coil_ring(1.2)[:1] * [[1], [0], [0], [0], [0]]
            )
        },
        {"peak_force_per_length", "peak_tape_strain", "coil_coil_distance", "bend_radius"},
    ),
    "a coil without a frame at a point": (
        {"coil_set_coefficients": coils_with_second(FRAMELESS_COIL)},
        {"peak_tape_strain", "coil_coil_clearance", "turn_bend_radius"},
    ),
    "a centroid on the z axis": (
        {"coil_set_coefficients": coils_with_second(LOOP_ABOUT_THE_AXIS)},
        set(),
    ),
    "a point of a coil on its centroid": (
        {"coil_set_coefficients": coils_with_second(EIGHT)},
        set(),
    ),
    "coils that meet at a point": (
        {"coil_set_coefficients": coils_with_second(MEETING_COIL)},
        {
            "peak_force_per_length",
            "stored_magnetic_energy",
            "coil_set_inductance",
            "peak_winding_pack_stress",
        },
    ),
    "two coils on one centre line": (
        {"coil_set_coefficients": coils_with_second(COIL_RINGS[0])},
        {"stored_magnetic_energy", "coil_set_inductance"},
    ),
    "a winding pack without a width": (
        {"winding_pack_width": 0.0},
        {"peak_force_per_length", "peak_coil_field", "peak_winding_pack_stress"},
    ),
    "a winding pack without a second side": (
        {"winding_pack_ratio": 0.0},
        {"peak_force_per_length", "peak_coil_field", "peak_winding_pack_stress"},
    ),
    "a winding pack with a negative ratio": (
        {"winding_pack_ratio": -1.5},
        {"peak_force_per_length", "peak_coil_field", "peak_winding_pack_stress"},
    ),
    "no smoothing length": (
        {"smoothing_length": 0.0},
        {"coil_coil_distance", "coil_plasma_distance", "bend_radius"},
    ),
}


@pytest.fixture(scope="module")
def coil_results() -> tuple[tuple[str, ...], Jacobian, Jacobian, Jacobian]:
    """The results of a coil set as one array, with its two Jacobians, each compiled once."""

    def results(inputs: dict[str, jax.Array]) -> jax.Array:
        values = COIL_ASSEMBLY.evaluate(inputs)
        return jnp.stack([values[name] for name in COIL_ASSEMBLY.outputs])

    return (
        COIL_ASSEMBLY.outputs,
        jax.jit(results),
        jax.jit(jax.jacfwd(results)),
        jax.jit(jax.jacrev(results)),
    )


@pytest.mark.parametrize("label", COIL_CASES)
def test_results_of_coils_without_a_value_pass_no_derivative_to_the_others(
    coil_results: tuple[tuple[str, ...], Jacobian, Jacobian, Jacobian], label: str
) -> None:
    names, value_of, forward_of, reverse_of = coil_results
    changed, without_a_value = COIL_CASES[label]
    inputs = {name: jnp.asarray(value) for name, value in {**COIL_INPUTS, **changed}.items()}

    is_finite = np.isfinite(np.asarray(value_of(inputs)))

    assert without_a_value <= {
        name for name, finite in zip(names, is_finite, strict=True) if not finite
    }
    assert is_finite.any()
    forward, reverse = forward_of(inputs), reverse_of(inputs)
    for name in inputs:
        forward_rows = np.asarray(forward[name]).reshape(len(names), -1)[is_finite]
        reverse_rows = np.asarray(reverse[name]).reshape(len(names), -1)[is_finite]
        assert np.all(np.isfinite(forward_rows)), name
        assert np.all(np.isfinite(reverse_rows)), name


# Three designs of a plant at once, the second at an edge of one of its models. What each
# case changes in the second design.
PLANT_CASES: dict[str, dict[str, float]] = {
    "a negative ion temperature": {"core_ion_temperature": -BASE["core_ion_temperature"]},
    "a heating without efficiency": {"heating_efficiency": 0.0},
    "neither tritium nor heating": {"core_tritium_density": 0.0, "auxiliary_heating_power": 0.0},
    "neither copper nor helium nor superconductor": {
        "copper_fraction": 0.0,
        "helium_fraction": 0.0,
        "superconductor_fraction": 0.0,
    },
    "a winding pack without a ratio": {"winding_pack_ratio": 0.0},
    "a conductor colder than the table of helium": {"conductor_temperature": 3.0},
}


@pytest.fixture(scope="module")
def plant_results() -> tuple[Jacobian, Jacobian, Jacobian]:
    """The quantities of three plants as one array, with its two Jacobians, compiled once."""
    plant = bforge.stellarator_plant()

    def results(inputs: dict[str, jax.Array]) -> jax.Array:
        values = plant.evaluate(inputs)
        return jnp.stack([jnp.broadcast_to(values[name], (3,)) for name in plant.outputs])

    return jax.jit(results), jax.jit(jax.jacfwd(results)), jax.jit(jax.jacrev(results))


@pytest.mark.parametrize("label", PLANT_CASES)
def test_design_without_a_value_passes_no_derivative_to_the_designs_beside_it(
    plant_results: tuple[Jacobian, Jacobian, Jacobian], label: str
) -> None:
    value_of, forward_of, reverse_of = plant_results
    inputs = {
        name: jnp.asarray([BASE[name], PLANT_CASES[label].get(name, BASE[name]), 1.1 * BASE[name]])
        for name in bforge.stellarator_plant().inputs
    }

    is_finite = np.isfinite(np.asarray(value_of(inputs)))

    # The two designs beside the edge have every quantity, and the one at it has some.
    assert np.all(is_finite[:, [0, 2]])
    assert is_finite[:, 1].any()
    forward, reverse = forward_of(inputs), reverse_of(inputs)
    for name in inputs:
        assert np.all(np.isfinite(np.asarray(forward[name])[is_finite])), name
        assert np.all(np.isfinite(np.asarray(reverse[name])[is_finite])), name
