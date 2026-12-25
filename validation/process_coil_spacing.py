"""The spacing of the coils by PROCESS, for section 21.1 of ``docs/validation.md``.

Run it with the PROCESS of ``tools/setup_reference.sh``::

    .reference/process_env/bin/python validation/process_coil_spacing.py

It runs PROCESS on its input ``tests/regression/input_files/helias_5b.IN.DAT``, in
``output/process_coil_spacing/``, and prints three lengths of its output, in m, which
``tests/test_plant_validation.py`` holds: the toroidal thickness of a coil, the smallest
distance between the centre lines of two coils, and the gap that is left between two coils.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RUN_DIRECTORY = REPOSITORY_ROOT / "output" / "process_coil_spacing"
PRINTED_NAMES = ("dx_tf_inboard_out_toroidal", "toroidalgap", "coilcoilgap")


def quench_script() -> ModuleType:
    """Load ``validation/process_quench.py``, which runs PROCESS on the same input."""
    specification = importlib.util.spec_from_file_location(
        "process_quench", Path(__file__).with_name("process_quench.py")
    )
    if specification is None or specification.loader is None:
        message = "validation/process_quench.py cannot be loaded"
        raise ImportError(message)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def main() -> None:
    """Run PROCESS on helias_5b and print the three lengths."""
    script = quench_script()
    output_text = script.run_helias_5b(RUN_DIRECTORY)
    for name in PRINTED_NAMES:
        sys.stdout.write(f"{name} {script.printed_value(output_text, name)}\n")


if __name__ == "__main__":
    main()
