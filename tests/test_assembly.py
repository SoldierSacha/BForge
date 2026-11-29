"""Tests of the assembly of models into one function.

An assembly is not a physics function, so the field invariants CLAUDE.md lists do not
apply. What must hold is that it evaluates the models in a valid order, whatever order
they are given in, and that it refuses a set of models that cannot be ordered.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import KEV, assemble, fusion_power, thermal_energy, torus_volume


def area(width: jax.Array, height: jax.Array) -> jax.Array:
    return width * height


def volume(area: jax.Array, depth: jax.Array) -> jax.Array:
    return area * depth


def mass(volume: jax.Array, mass_density: jax.Array) -> jax.Array:
    return volume * mass_density


BOX_INPUTS = {"width": 2.0, "height": 3.0, "depth": 4.0, "mass_density": 10.0}


@pytest.mark.parametrize(
    "order", [("area", "volume", "mass"), ("mass", "volume", "area"), ("volume", "mass", "area")]
)
def test_models_are_evaluated_in_a_valid_order_whatever_order_they_are_given_in(
    order: tuple[str, ...],
) -> None:
    models = {"area": area, "volume": volume, "mass": mass}

    box = assemble({name: models[name] for name in order})
    values = box.evaluate(BOX_INPUTS)

    assert box.outputs == ("area", "volume", "mass")
    assert set(box.inputs) == set(BOX_INPUTS)
    assert_allclose(values["area"], 6.0, rtol=1e-14)
    assert_allclose(values["volume"], 24.0, rtol=1e-14)
    assert_allclose(values["mass"], 240.0, rtol=1e-14)
    assert_allclose(values["width"], 2.0, rtol=1e-14)


def test_inputs_are_listed_in_the_order_they_are_first_needed() -> None:
    box = assemble({"mass": mass, "volume": volume, "area": area})

    assert box.inputs == ("width", "height", "depth", "mass_density")


def test_values_are_float64_jax_arrays_and_broadcast() -> None:
    box = assemble({"area": area, "volume": volume})

    values = box.evaluate({"width": np.array([1, 2]), "height": 3, "depth": 4})

    assert all(isinstance(value, jax.Array) for value in values.values())
    assert all(value.dtype == jnp.float64 for value in values.values())
    assert_allclose(values["volume"], [12.0, 24.0], rtol=1e-14)


def test_a_parameter_with_a_default_is_not_a_quantity() -> None:
    def scaled_area(width: jax.Array, height: jax.Array, factor: float = 2.0) -> jax.Array:
        return factor * width * height

    box = assemble({"area": scaled_area, "volume": partial(volume, depth=jnp.asarray(5.0))})

    assert box.inputs == ("width", "height")
    assert_allclose(box.evaluate({"width": 2.0, "height": 3.0})["volume"], 60.0, rtol=1e-14)


def test_a_loop_between_models_is_refused_and_named() -> None:
    def pressure(density: jax.Array, temperature: jax.Array) -> jax.Array:
        return density * temperature

    def temperature(heating: jax.Array, pressure: jax.Array) -> jax.Array:
        return heating / pressure

    with pytest.raises(ValueError, match="pressure -> temperature -> pressure"):
        assemble({"pressure": pressure, "temperature": temperature})


def test_a_model_that_needs_its_own_result_is_refused() -> None:
    def temperature(temperature: jax.Array) -> jax.Array:
        return temperature

    with pytest.raises(ValueError, match="temperature -> temperature"):
        assemble({"temperature": temperature})


def test_a_model_with_a_variable_number_of_parameters_is_refused() -> None:
    def total(*terms: jax.Array) -> jax.Array:
        return jnp.sum(jnp.asarray(terms))

    with pytest.raises(ValueError, match="total"):
        assemble({"total": total})


def test_a_missing_input_is_reported_by_name() -> None:
    box = assemble({"area": area, "volume": volume})

    with pytest.raises(ValueError, match="depth"):
        box.evaluate({"width": 2.0, "height": 3.0})


def test_a_value_that_is_not_an_input_is_refused() -> None:
    box = assemble({"area": area, "volume": volume})

    with pytest.raises(ValueError, match="area"):
        box.evaluate({"width": 2.0, "height": 3.0, "depth": 4.0, "area": 5.0})
    with pytest.raises(ValueError, match="colour"):
        box.evaluate({"width": 2.0, "height": 3.0, "depth": 4.0, "colour": 1.0})


def test_library_functions_assemble_by_their_parameter_names() -> None:
    plasma = assemble(
        {
            "thermal_energy": thermal_energy,
            "fusion_power": fusion_power,
            "plasma_volume": torus_volume,
        }
    )
    inputs = {
        "major_radius": 12.74,
        "minor_radius": 1.3,
        "core_electron_density": 5.0e20,
        "core_ion_density": 4.5e20,
        "core_deuterium_density": 2.2e20,
        "core_tritium_density": 2.2e20,
        "core_electron_temperature": 15.0 * KEV,
        "core_ion_temperature": 14.0 * KEV,
        "density_peaking": 0.35,
        "temperature_peaking": 1.2,
    }

    values = plasma.evaluate(inputs)

    assert plasma.outputs == ("plasma_volume", "thermal_energy", "fusion_power")
    assert set(plasma.inputs) == set(inputs)
    plasma_volume = torus_volume(12.74, 1.3)
    assert_allclose(
        values["fusion_power"],
        np.asarray(fusion_power(plasma_volume, 2.2e20, 2.2e20, 14.0 * KEV, 0.35, 1.2)),
        rtol=1e-14,
    )


def test_an_assembly_can_be_differentiated_and_compiled() -> None:
    box = assemble({"area": area, "volume": volume, "mass": mass})

    def box_mass(width: jax.Array) -> jax.Array:
        return box.evaluate({**BOX_INPUTS, "width": width})["mass"]

    # mass = width * height * depth * density, so d(mass)/d(width) = 3 * 4 * 10.
    assert_allclose(jax.grad(box_mass)(jnp.asarray(2.0)), 120.0, rtol=1e-14)
    assert_allclose(jax.jit(box_mass)(jnp.asarray(2.0)), 240.0, rtol=1e-14)
