"""Fusion reactor design and optimization, starting with stellarators.

Importing this package switches JAX to 64-bit mode for the whole process, because
every result is computed and returned as ``float64``.
"""

from collections.abc import Callable

import jax

from bforge.constants import (
    DT_ALPHA_ENERGY,
    DT_FUSION_ENERGY,
    DT_NEUTRON_ENERGY,
    KEV,
    MU_0,
)
from bforge.field_line import poincare_section, trace_field_line
from bforge.filament import filament_magnetic_field, filament_vector_potential
from bforge.fusion import deuterium_tritium_reactivity, fusion_power
from bforge.loop import loop_magnetic_field, loop_vector_potential

# `jax.config.update` has no type annotations, so its signature is stated here.
_update_jax_config: Callable[[str, bool], None] = jax.config.update
_update_jax_config("jax_enable_x64", True)

__all__ = [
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
