"""The stress of `helias_5b` by the form of PROCESS and by the plant, for section 7.3.

Section 7.3 of ``docs/validation.md`` has the case. PROCESS scales the largest force per
length on a coil by the ratio of the currents and by that of the peak fields, Eq. (42) of
J. Lion et al., Nucl. Fusion 61, 126021 (2021), and the plant of ``bforge`` did until pull
request 10 of release 3. The plant now scales it by the square of the current over the size,
with the logarithm of the size of the winding pack. This script evaluates both at the point
of PROCESS and prints them beside what PROCESS printed. It runs no PROCESS: its numbers are
those of ``tests/test_plant_validation.py``, which it takes the inputs from as well. Run it
from the root of the repository::

    uv run python -W ignore validation/process_force_form.py
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import bforge

REPOSITORY = Path(__file__).resolve().parent.parent
MEGA = 1.0e6


def validation_tests() -> ModuleType:
    """Import ``tests/test_plant_validation.py``, which is in no package.

    Returns
    -------
    ModuleType
        The module, with the inputs of the plant and the numbers that PROCESS printed.
    """
    specification = importlib.util.spec_from_file_location(
        "test_plant_validation", REPOSITORY / "tests" / "test_plant_validation.py"
    )
    if specification is None or specification.loader is None:
        raise ImportError("tests/test_plant_validation.py cannot be loaded")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def write(name: str, force_per_length: float, stress: float) -> None:
    """Write one row of the comparison to the standard output.

    Parameters
    ----------
    name : str
        What the row is.
    force_per_length : float
        Largest force per length, in N/m.
    stress : float
        Stress on the insulation of the winding pack, in Pa.
    """
    sys.stdout.write(f"{name:46s} {force_per_length / MEGA:8.3f} MN/m {stress / MEGA:8.2f} MPa\n")


def main() -> None:
    """Print the force per length and the stress by each form."""
    tests = validation_tests()
    inputs = {**tests.PROCESS_INPUTS, **tests.PROCESS_INBOARD_BUILD}
    plant = bforge.stellarator_plant()
    values = {name: float(value) for name, value in plant.evaluate(inputs).items()}
    width, ratio = values["winding_pack_width"], values["winding_pack_ratio"]
    current_ratio = values["coil_current"] / values["reference_coil_current"]
    field_ratio = values["peak_coil_field"] / tests.PROCESS_REFERENCE_PEAK_FIELD
    sys.stdout.write(
        f"ratio of the currents {current_ratio:.5f}, of the peak fields {field_ratio:.5f}, "
        f"of the sizes {values['major_radius'] / values['reference_major_radius']:.5f}\n"
        f"winding pack {width:.5f} m wide, at the reference point "
        f"{values['reference_winding_pack_width']:.5f} m; slope of the force "
        f"{values['peak_force_slope']:.5f}\n"
    )

    process_force = tests.PROCESS_FORCE_DENSITY * tests.PROCESS_WINDING_PACK_WIDTH**2 / ratio
    write("printed by PROCESS", process_force, tests.PROCESS_STRESS)
    process_form = values["reference_peak_force_per_length"] * current_ratio * field_ratio
    write("the form of PROCESS", process_form, process_form * ratio / width)
    without_slope = plant.evaluate({**inputs, "peak_force_slope": 0.0})
    for name, quantities in (
        ("the plant", values),
        ("the plant with a slope of zero", without_slope),
    ):
        write(
            name,
            float(quantities["peak_force_per_length"]),
            float(quantities["peak_winding_pack_stress"]),
        )


if __name__ == "__main__":
    main()
