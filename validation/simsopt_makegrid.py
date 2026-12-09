"""A coil of a coils file of MAKEGRID by SIMSOPT, for section 15.3 of ``docs/validation.md``.

Run it from the root of the repository with the SIMSOPT of ``tools/setup_reference.sh``::

    .reference/simsopt_env/bin/python validation/simsopt_makegrid.py

It loads ``validation/data/coils.COIL_OPT_FREE_first_coil``, the first coil of a coils
file of STELLOPT, with ``load_coils_from_makegrid_file`` at the order 20. It prints the
current of the coil, in A, and then its Fourier coefficients, in m: a row for each of
``x``, ``y`` and ``z``, in the order constant, sine 1, cosine 1, sine 2 and so on.
``tests/test_makegrid.py`` holds the printed values.

It then writes the eight points ``x = 1 + 0.5 cos(4 phi)`` to a coils file in
``output/simsopt_makegrid/``, loads it at the order 4 and prints the coefficient that
SIMSOPT gives the cosine of order 4. Section 15.3 reports that number, and no test
holds it.
"""

import sys
from pathlib import Path

import numpy as np
from simsopt.field import load_coils_from_makegrid_file
from simsopt.geo import CurveXYZFourier

REPOSITORY = Path(__file__).resolve().parent.parent
STELLOPT_COIL = REPOSITORY / "validation" / "data" / "coils.COIL_OPT_FREE_first_coil"
OUTPUT = REPOSITORY / "output" / "simsopt_makegrid"
CURVE_ORDER = 20
EIGHT_POINT_COUNT = 8
EIGHT_POINT_ORDER = 4


def eight_point_file() -> Path:
    """Write the eight points ``x = 1 + 0.5 cos(4 phi)`` as a coils file.

    Returns
    -------
    Path
        The file, in ``output/simsopt_makegrid/``. Its coil has the eight points at
        ``phi = 2 pi j / 8``, with ``y = z = 0`` and a current of 1 A, and a closing
        line that repeats the first point.
    """
    OUTPUT.mkdir(parents=True, exist_ok=True)
    coils_file = OUTPUT / "coils.eight_points"
    first_coordinates = [1.0 + 0.5 * (-1.0) ** index for index in range(EIGHT_POINT_COUNT)]
    lines = ["periods 1", "begin filament", "mirror NIL"]
    lines += [f"{coordinate!r} 0.0 0.0 1.0" for coordinate in first_coordinates]
    lines += [f"{first_coordinates[0]!r} 0.0 0.0 0.0 1 EIGHT", "end"]
    coils_file.write_text("\n".join(lines) + "\n")
    return coils_file


def main() -> None:
    """Print the current and the coefficients of the coil, and the doubled coefficient."""
    np.set_printoptions(precision=17, linewidth=100)
    (coil,) = load_coils_from_makegrid_file(str(STELLOPT_COIL), order=CURVE_ORDER)
    sys.stdout.write(repr(coil.current.get_value()) + "\n")
    sys.stdout.write(repr(np.asarray(coil.curve.get_dofs()).reshape(3, -1)) + "\n")

    (curve,) = CurveXYZFourier.load_curves_from_makegrid_file(
        str(eight_point_file()), order=EIGHT_POINT_ORDER
    )
    first_coordinate_dofs = np.asarray(curve.get_dofs()).reshape(3, -1)[0]
    sys.stdout.write(repr(float(first_coordinate_dofs[2 * EIGHT_POINT_ORDER])) + "\n")


if __name__ == "__main__":
    main()
