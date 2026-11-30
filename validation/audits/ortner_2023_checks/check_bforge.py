"""Loop field and potential of ``bforge`` against a 50-digit reference.

The sheet is ``validation/audits/ortner_2023.md``. Write the reference with
``make_reference_points.py`` first, then run this from the repository root::

    uv run python validation/audits/ortner_2023_checks/check_bforge.py

It reads ``output/audits/ortner_2023/reference_points.json`` and prints, at each of its
points, the relative error of ``bforge.loop_magnetic_field`` (as a vector and in B_z) and of
``bforge.loop_vector_potential`` against the 50-digit Eq. (5) of Ortner et al. (2023), and
the difference of the field from Eq. (17) as printed and with the sign of its B_z reversed.
Then it prints, at the points near the zero of B_z or at rho = 1, the loss of digits that
Eq. (19) predicts against the errors of the print and of ``bforge``.
"""

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

import bforge

OUTPUT_DIRECTORY = Path(__file__).resolve().parents[3] / "output" / "audits" / "ortner_2023"
REFERENCE_PATH = OUTPUT_DIRECTORY / "reference_points.json"


def vector_error(computed: np.ndarray, reference: list[float]) -> float:
    """Return the relative error of a vector, or nan where the reference is zero."""
    reference_vector = np.asarray(reference, dtype=float)
    norm = np.linalg.norm(reference_vector)
    if not norm:
        return float("nan")
    return float(np.linalg.norm(np.asarray(computed) - reference_vector) / norm)


def component_error(computed: np.ndarray | list[float], reference: list[float]) -> list[float]:
    """Return the relative error of each component, or its absolute value against zero."""
    return [
        float(abs(component - expected) / abs(expected)) if expected != 0 else float(abs(component))
        for component, expected in zip(computed, reference, strict=True)
    ]


def printed_errors(field: np.ndarray, printed: list[float] | None) -> tuple[str, str]:
    """Return the error of the field from Eq. (17) as printed and with -B_z of (17b)."""
    if printed is None:
        return "  (rho=0)", "  (rho=0)"
    as_printed = f"{vector_error(field, printed):9.1e}"
    sign_fixed = f"{vector_error(field, [printed[0], printed[1], -printed[2]]):9.1e}"
    return as_printed, sign_fixed


def digit_loss_note(case: dict[str, Any], field_reference: list[float], bz_error: float) -> str:
    """Return the loss of digits of Eq. (19) against the B_z errors of the print and bforge."""
    printed = case["field_printed_eq17_float64"]
    radial = math.hypot(field_reference[0], field_reference[1])
    predicted = 2.0**-53 * abs(radial / (2.0 * field_reference[2]))
    printed_bz = component_error([0, 0, -printed[2]], field_reference)[2]
    return (
        f"{case['label']}: |B_rho/2B_z| = {abs(radial / (2 * field_reference[2])):.3g}; "
        f"Eq. (19) loss -> ~{predicted:.1e}; printed -(17b) B_z err {printed_bz:.1e}; "
        f"bforge B_z err {bz_error:.1e}"
    )


def compare(case: dict[str, Any]) -> tuple[str, str | None]:
    """Return the line of the table for a case and its note on the loss of digits, if any."""
    position = np.array([case["position"]])
    field = np.asarray(bforge.loop_magnetic_field(position, case["radius"], case["current"]))[0]
    potential = np.asarray(bforge.loop_vector_potential(position, case["radius"], case["current"]))[
        0
    ]
    field_reference = [float(value) for value in case["field_reference"]]
    potential_reference = [float(value) for value in case["potential_reference"]]
    printed = case["field_printed_eq17_float64"]
    as_printed, sign_fixed = printed_errors(field, printed)
    bz_error = component_error(field, field_reference)[2]
    potential_error = vector_error(potential, potential_reference)
    if not any(potential_reference):
        # Absolute, since the reference is zero.
        potential_error = float(np.max(np.abs(potential)))
    note = None
    if (printed is not None and "zero crossing" in case["label"]) or "rho=1" in case["label"]:
        note = digit_loss_note(case, field_reference, bz_error)
    line = (
        f"{case['label'][:58]:58s} {vector_error(field, field_reference):9.1e} {bz_error:9.1e} "
        f"{potential_error:9.1e} {as_printed:>9s} {sign_fixed:>9s}"
    )
    return line, note


def main() -> None:
    """Print the table of errors at each reference point, then the notes on lost digits."""
    sys.stdout.write(f"bforge MU_0 = {float(bforge.MU_0)!r}\n")
    with REFERENCE_PATH.open(encoding="utf-8") as handle:
        cases = json.load(handle)
    notes = []
    sys.stdout.write(
        f"{'point':58s} {'B vec err':>9s} {'Bz err':>9s} {'A vec err':>9s} "
        f"{'vs (17)':>9s} {'vs -(17b)':>9s}\n"
    )
    for case in cases:
        line, note = compare(case)
        if note is not None:
            notes.append(note)
        sys.stdout.write(f"{line}\n")
    sys.stdout.write("\n")
    sys.stdout.write("\n".join(notes) + "\n")


if __name__ == "__main__":
    main()
