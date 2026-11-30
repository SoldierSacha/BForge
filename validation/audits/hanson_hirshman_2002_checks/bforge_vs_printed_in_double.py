"""Compare Eqs. (7) and (8) of Hanson and Hirshman (2002) in double, and BForge, at 60 digits.

The source is J. D. Hanson and S. P. Hirshman, Phys. Plasmas 9, 4410 (2002),
DOI 10.1063/1.1507589, and the sheet is ``validation/audits/hanson_hirshman_2002.md``
(section "Checked against the source itself"). At the points of section D of
``printed_equations.py``, beside the middle of a 2 m segment and far on its bisector, it
prints the relative error of the printed Eqs. (8) and (7) evaluated literally in IEEE double,
and of ``bforge.filament_magnetic_field`` and ``bforge.filament_vector_potential``, each
against Eqs. (8) and (7) at 60 digits for the same double inputs. Run it from the repository
root::

    uv run python validation/audits/hanson_hirshman_2002_checks/bforge_vs_printed_in_double.py
"""

import sys

import numpy as np
from printed_equations import (
    TWO_METRE_END,
    TWO_METRE_START,
    double_error,
    eq7,
    eq8,
    rel,
    to_decimal,
)

import bforge

# Distances beside the middle of the segment and along its bisector, in m.
BESIDE_DISTANCES = [1e-2, 1e-5, 1e-7, 3e-8, 1e-8, 1e-12]
BISECTOR_DISTANCES = [1e4, 1e8, 1e12, 1e17]


def print_point(label: str, point: list[float]) -> None:
    """Print the errors of the printed equations in double and of BForge at one point."""
    start_decimal, end_decimal = to_decimal(TWO_METRE_START), to_decimal(TWO_METRE_END)
    segment = [TWO_METRE_START, TWO_METRE_END]
    field = np.asarray(bforge.filament_magnetic_field([point], segment, 1.0))[0]
    potential = np.asarray(bforge.filament_vector_potential([point], segment, 1.0))[0]
    field_error = rel(field, eq8(to_decimal(point), start_decimal, end_decimal))
    potential_error = rel(potential, eq7(to_decimal(point), start_decimal, end_decimal))
    sys.stdout.write(
        f"{label}: Eq.(8) literal {double_error(eq8, point, eq8)}, bforge B {field_error:.1e}; "
        f"Eq.(7) literal {double_error(eq7, point, eq7)}, bforge A {potential_error:.1e}\n"
    )


def main() -> None:
    """Print the errors beside the middle of the 2 m segment, then on its bisector."""
    for distance in BESIDE_DISTANCES:
        print_point(f"s={distance:.0e} beside the middle", [distance, 0.0, 0.0])
    for distance in BISECTOR_DISTANCES:
        print_point(f"r={distance:.0e} on the bisector", [distance, 0.0, 0.0])


if __name__ == "__main__":
    main()
