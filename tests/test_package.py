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
        "MU_0",
        "deuterium_tritium_reactivity",
        "filament_magnetic_field",
        "filament_vector_potential",
        "fusion_power",
        "loop_magnetic_field",
        "loop_vector_potential",
        "poincare_section",
        "trace_field_line",
    ]
    assert all(hasattr(bforge, name) for name in bforge.__all__)
