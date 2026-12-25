"""Quench protection by PROCESS, for section 11.3 of ``docs/validation.md``.

Run it with the PROCESS of ``tools/setup_reference.sh``::

    .reference/process_env/bin/python validation/process_quench.py

It prints three things, each of which ``tests/test_quench.py``, ``tests/test_conductor.py``
or ``tests/test_plant_validation.py`` holds:

1. what PROCESS prints for the protection of the coils of its input
   ``tests/regression/input_files/helias_5b.IN.DAT``, which it runs in
   ``output/process_quench/``: the time constant of the discharge in s, the voltage across
   a coil in kV, the current of a turn in A and the current density over the winding pack
   that the quench allows in A/m^2;
2. the resistivity of copper of its routine for tokamaks, in ohm m, at eight points of
   temperature in K and field in T, for a residual resistivity ratio of 100 and no
   irradiation;
3. the current density over the cable space that its routine for tokamaks allows, in
   A/m^2, for a cable without superconductor that is discharged in 10 s after 3 s from
   4.2 K to 154.2 K at 12 T, with a residual resistivity ratio of 100 and no irradiation,
   with a helium fraction of the cable space of 0.3 and of 0.
"""

import shutil
import subprocess
import sys
from pathlib import Path

from process.models.tfcoil.quench import (
    _copper_electrical_resistivity,
    calculate_quench_protection_current_density,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = REPOSITORY_ROOT / ".reference/PROCESS/tests/regression/input_files/helias_5b.IN.DAT"
RUN_DIRECTORY = REPOSITORY_ROOT / "output" / "process_quench"
PRINTED_NAMES = (
    "t_tf_superconductor_quench",
    "v_tf_coil_dump_quench_kv",
    "c_tf_turn",
    "j_tf_wp_quench_heat_max",
)

RESIDUAL_RESISTIVITY_RATIO = 100.0
# Temperature in K and field in T.
RESISTIVITY_POINTS = [
    (4.2, 0.0),
    (20.0, 0.0),
    (50.0, 0.0),
    (150.0, 0.0),
    (4.2, 12.0),
    (20.0, 12.0),
    (50.0, 12.0),
    (150.0, 12.0),
]

# The cable of the third comparison: time constant and detection time in s, field in T,
# the two temperatures in K, and the fractions of the cable space that are helium.
DISCHARGE_TIME = 10.0
DETECTION_TIME = 3.0
PEAK_FIELD = 12.0
CONDUCTOR_TEMPERATURE = 4.2
TEMPERATURE_LIMIT = 154.2
HELIUM_FRACTIONS = (0.3, 0.0)


def printed_value(output_text: str, name: str) -> str:
    """Return the number that PROCESS prints after a variable name in its output file."""
    for line in output_text.splitlines():
        if f"({name})" in line:
            return line.split(f"({name})")[1].split()[0]
    message = f"{name} is not in the output of PROCESS"
    raise ValueError(message)


def run_helias_5b(run_directory: Path) -> str:
    """Run PROCESS on a copy of its input helias_5b and return the text of its output file."""
    run_directory.mkdir(parents=True, exist_ok=True)
    run_input = run_directory / INPUT_PATH.name
    shutil.copyfile(INPUT_PATH, run_input)
    subprocess.run(
        [str(Path(sys.executable).parent / "process"), "-i", str(run_input)],
        check=True,
        cwd=run_directory,
        stdout=subprocess.DEVNULL,
    )
    return (run_directory / "helias_5b.OUT.DAT").read_text()


def main() -> None:
    """Run PROCESS on helias_5b and print the three comparisons."""
    output_text = run_helias_5b(RUN_DIRECTORY)
    for name in PRINTED_NAMES:
        sys.stdout.write(f"{name} {printed_value(output_text, name)}\n")

    for conductor_temperature, peak_coil_field in RESISTIVITY_POINTS:
        resistivity = _copper_electrical_resistivity(
            conductor_temperature, peak_coil_field, RESIDUAL_RESISTIVITY_RATIO, 0.0
        )
        sys.stdout.write(f"{conductor_temperature} {peak_coil_field} {float(resistivity)!r}\n")

    for helium_fraction in HELIUM_FRACTIONS:
        current_density = calculate_quench_protection_current_density(
            DISCHARGE_TIME,
            PEAK_FIELD,
            1.0,
            helium_fraction,
            CONDUCTOR_TEMPERATURE,
            TEMPERATURE_LIMIT,
            RESIDUAL_RESISTIVITY_RATIO,
            DETECTION_TIME,
            0.0,
        )
        sys.stdout.write(f"{helium_fraction} {float(current_density)!r}\n")


if __name__ == "__main__":
    main()
