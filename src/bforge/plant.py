"""The models of a stellarator power plant, assembled into one."""

from collections.abc import Mapping

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge.assembly import Assembly, ModelFunction, assemble
from bforge.build import (
    coil_coil_gap,
    coil_plasma_distance,
    coil_thickness,
    coil_toroidal_thickness,
    required_coil_distance,
)
from bforge.cost import (
    capital_cost,
    cost_of_electricity,
    direct_capital_cost,
    fusion_island_cost,
    operating_cost,
)
from bforge.fusion import fusion_power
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
from bforge.magnets import (
    coil_current,
    coil_set_inductance,
    nb3sn_critical_current_density,
    peak_coil_field,
    peak_force_per_length,
    peak_winding_pack_stress,
    stored_magnetic_energy,
    superconductor_current_density,
)
from bforge.neutronics import coil_neutron_fluence, neutron_wall_load
from bforge.plasma import (
    auxiliary_heating_power,
    bremsstrahlung_power,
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
from bforge.quench import dump_time, quench_current_density_limit


def stellarator_plant(extra_models: Mapping[str, ModelFunction] | None = None) -> Assembly:
    """Assemble the models of a stellarator power plant.

    The plant goes from the size, the field and the plasma of a design to its net
    electric power and its cost of electricity. Each quantity is computed by the
    function of this package named after it, with these exceptions:

    - ``plasma_volume`` is `torus_volume`;
    - ``line_averaged_density`` is that of the electrons;
    - ``heating_power``, the power lost by transport, is `iss04_loss_power`;
    - ``absorbed_power``, the power that the plasma absorbs, is that power plus
      ``bremsstrahlung_power``, as in steady state, and `sudo_density_limit` takes it.
      Bremsstrahlung is the only radiation computed, so the absorbed power and the
      density limit are too low where line or synchrotron radiation matters;
    - ``critical_current_density`` is `nb3sn_critical_current_density`;
    - ``coil_major_radius`` and ``coil_minor_radius`` are their reference values
      times ``major_radius / reference_major_radius``: the coils keep their shape
      when the device is resized, as `peak_coil_field` assumes [1]_;
    - ``required_heating_power`` is `auxiliary_heating_power`, the heating from
      outside that would hold the plasma in steady state.

    The input ``auxiliary_heating_power`` is the heating power that the plant
    delivers to the plasma, and the power balance of the plant uses it. The plasma is
    in steady state where it equals ``required_heating_power``, and it is ignited
    where that is zero or negative. Nothing here enforces either: nor that the radial
    build fits between the plasma and the coils, nor that neighbouring coils stay apart,
    nor any operating limit. A design states them as constraints of `optimize`, such as
    ``at_most("required_heating_power", "auxiliary_heating_power")``,
    ``at_least("coil_plasma_distance", "required_coil_distance")`` and
    ``at_least("coil_coil_gap", 0.0)``.

    ``coil_coil_gap`` is the smallest gap between two coils, each its winding pack inside
    its insulation and its case: ``coil_thickness`` along the radial direction and
    ``coil_toroidal_thickness`` along the toroidal one. It is a straight line in those two
    thicknesses, and `coil_coil_gap` says what its three numbers are for the spacing rule
    of [1]_, its Eq. (57), and for a coil set.

    Three quantities limit the current density of the coils, and a design states each
    as a constraint. ``critical_current_density`` is the first. The second is
    ``peak_winding_pack_stress``, the stress with which the force on a winding pack
    presses on its insulation, as in ``at_most("peak_winding_pack_stress", 1.0e8)``:
    section 7.4 of ``docs/validation.md`` says where its model holds. The third is the
    protection against a quench. ``stored_magnetic_energy``, the energy of the field of
    the coils, gives ``dump_time``, the time in which the coils are discharged at the
    voltage ``dump_voltage``, and that gives ``quench_current_density_limit``, the
    current density in the superconductor at which the place of a quench reaches
    ``hot_spot_temperature_limit``: a design states
    ``at_most("superconductor_current_density", "quench_current_density_limit")``.
    ``conductor_current``, the current of one turn, is an input of its own, so that a
    coil has as many turns as its current asks for. `hot_spot_temperature` takes the
    names of the plant and can be added as an extra model. It is not one of the plant's
    own, because it is ``nan`` for a hot spot above 300 K.

    Two quantities serve more than one model. ``neutron_wall_load`` includes
    ``wall_load_peaking``, and both the fluence at the coils and the replacement of
    the blanket in `operating_cost` use it: with a peaking above 1 the whole blanket
    is replaced as often as its most loaded part. Each layer between the plasma and
    the coils has one thickness, which gives the room it takes where the coils are
    closest. The thicknesses of the first wall and the blanket also give their volume.
    Those of the shield and the vessel change no volume and no cost: `shield_volume`
    counts everything between the blanket and the coils.

    The inputs whose names begin with ``reference_``, the fit parameters of the peak field
    and the five slopes ``coil_plasma_distance_slope``, ``peak_force_slope``,
    ``inductance_slope``, ``coil_coil_gap_radial_slope`` and ``coil_coil_gap_toroidal_slope``
    describe one set of coils, at any size and current. The plant resizes those coils. A
    ``peak_force_slope`` or an ``inductance_slope`` of zero leaves the size of the winding
    pack out of the force or of the inductance.
    `coil_set_reference` gives all of them for the coils of `stellarator_coils`, and
    `optimize_with_corrections` takes them again at each optimum.

    Parameters
    ----------
    extra_models : Mapping[str, ModelFunction], optional
        Models to add to those of the plant, by the name of the quantity each
        computes. A model named after a quantity of the plant replaces the plant's
        model of it. The units of each quantity are those of its model.

    Returns
    -------
    Assembly
        The plant. Its ``inputs`` and ``outputs`` are quantities named as in the
        documentation of the functions that take and return them, each in the SI
        units given there.

    Raises
    ------
    ValueError
        If an extra model has positional-only or variadic parameters, or makes
        models need each other's quantities in a loop.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (37) to (39) and (57).

    Examples
    --------
    >>> import bforge
    >>> plant = bforge.stellarator_plant()
    >>> "major_radius" in plant.inputs
    True
    >>> plant.outputs[-1]
    'cost_of_electricity'
    """
    models: dict[str, ModelFunction] = {
        "plasma_volume": torus_volume,
        "plasma_surface_area": plasma_surface_area,
        "first_wall_area": first_wall_area,
        "fusion_power": fusion_power,
        "thermal_energy": thermal_energy,
        "plasma_beta": plasma_beta,
        "line_averaged_density": _electron_line_averaged_density,
        "heating_power": iss04_loss_power,
        "absorbed_power": _absorbed_power,
        "sudo_density_limit": sudo_density_limit,
        "bremsstrahlung_power": bremsstrahlung_power,
        "required_heating_power": auxiliary_heating_power,
        "coil_plasma_distance": coil_plasma_distance,
        "coil_thickness": coil_thickness,
        "required_coil_distance": required_coil_distance,
        "coil_toroidal_thickness": coil_toroidal_thickness,
        "coil_coil_gap": coil_coil_gap,
        "coil_major_radius": _coil_major_radius,
        "coil_minor_radius": _coil_minor_radius,
        "coil_current": coil_current,
        "peak_coil_field": peak_coil_field,
        "superconductor_current_density": superconductor_current_density,
        "critical_current_density": nb3sn_critical_current_density,
        "coil_set_inductance": coil_set_inductance,
        "stored_magnetic_energy": stored_magnetic_energy,
        "dump_time": dump_time,
        "quench_current_density_limit": quench_current_density_limit,
        "peak_force_per_length": peak_force_per_length,
        "peak_winding_pack_stress": peak_winding_pack_stress,
        "neutron_wall_load": neutron_wall_load,
        "coil_neutron_fluence": coil_neutron_fluence,
        "thermal_power": thermal_power,
        "coolant_pumping_power": coolant_pumping_power,
        "gross_electric_power": gross_electric_power,
        "heating_electric_power": heating_electric_power,
        "cryogenic_electric_power": cryogenic_electric_power,
        "net_electric_power": net_electric_power,
        "blanket_volume": blanket_volume,
        "shield_volume": shield_volume,
        "coil_volume": coil_volume,
        "structure_volume": structure_volume,
        "fusion_island_volume": fusion_island_volume,
        "fusion_island_cost": fusion_island_cost,
        "direct_capital_cost": direct_capital_cost,
        "capital_cost": capital_cost,
        "operating_cost": operating_cost,
        "cost_of_electricity": cost_of_electricity,
    }
    return assemble({**models, **(extra_models or {})})


def _electron_line_averaged_density(
    core_electron_density: ArrayLike, density_peaking: ArrayLike
) -> Array:
    """Line-averaged density of the electrons.

    Parameters
    ----------
    core_electron_density : ArrayLike
        Electron density on the magnetic axis, in m^-3.
    density_peaking : ArrayLike
        Exponent of the density profile, dimensionless.

    Returns
    -------
    Array
        The line-averaged electron density, in m^-3.
    """
    return line_averaged_density(core_electron_density, density_peaking)


def _absorbed_power(heating_power: ArrayLike, bremsstrahlung_power: ArrayLike) -> Array:
    """Heating power that the plasma absorbs in steady state.

    Parameters
    ----------
    heating_power : ArrayLike
        Power that the plasma loses by transport, in W.
    bremsstrahlung_power : ArrayLike
        Power that the plasma radiates, in W.

    Returns
    -------
    Array
        The absorbed power, the sum of the two, in W.

    Notes
    -----
    In steady state the plasma absorbs what it loses, by transport and by radiation
    [1]_.

    References
    ----------
    .. [1] J. Lion et al., "Stellaris: A high-field quasi-isodynamic stellarator for a
       prototypical fusion power plant", Fusion Eng. Des. 214, 114868 (2025),
       DOI 10.1016/j.fusengdes.2025.114868, Eq. (A.2).
    """
    transport_loss = jnp.asarray(heating_power, dtype=jnp.float64)
    radiated_power = jnp.asarray(bremsstrahlung_power, dtype=jnp.float64)
    return transport_loss + radiated_power


def _coil_major_radius(
    major_radius: ArrayLike,
    reference_major_radius: ArrayLike,
    reference_coil_major_radius: ArrayLike,
) -> Array:
    """Average major radius of the coils of a resized device.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    reference_major_radius : ArrayLike
        Major radius of the plasma at the reference size, in m.
    reference_coil_major_radius : ArrayLike
        Average major radius of the coils at the reference size, in m.

    Returns
    -------
    Array
        The average major radius of the coils, in m.
    """
    return _resized(reference_coil_major_radius, major_radius, reference_major_radius)


def _coil_minor_radius(
    major_radius: ArrayLike,
    reference_major_radius: ArrayLike,
    reference_coil_minor_radius: ArrayLike,
) -> Array:
    """Average minor radius of the coils of a resized device.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    reference_major_radius : ArrayLike
        Major radius of the plasma at the reference size, in m.
    reference_coil_minor_radius : ArrayLike
        Average minor radius of the coils at the reference size, in m.

    Returns
    -------
    Array
        The average minor radius of the coils, in m.
    """
    return _resized(reference_coil_minor_radius, major_radius, reference_major_radius)


def _resized(
    reference_length: ArrayLike, major_radius: ArrayLike, reference_major_radius: ArrayLike
) -> Array:
    """Length of a part of the coils when the device is resized as a whole.

    Parameters
    ----------
    reference_length : ArrayLike
        The length at the reference size, in m.
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    reference_major_radius : ArrayLike
        Major radius of the plasma at the reference size, in m.

    Returns
    -------
    Array
        The length times ``major_radius / reference_major_radius``, in m.
    """
    return (
        jnp.asarray(reference_length, dtype=jnp.float64)
        * jnp.asarray(major_radius, dtype=jnp.float64)
        / jnp.asarray(reference_major_radius, dtype=jnp.float64)
    )
