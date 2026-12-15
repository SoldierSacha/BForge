"""The order of the coils of ``coils_via_symmetries`` of SIMSOPT, for section 14.4.

Section 14.4 of ``docs/validation.md`` has the case and its tolerance. Run it with the
SIMSOPT of ``tools/setup_reference.sh``::

    .reference/simsopt_env/bin/python validation/simsopt_coil_order.py

No image of the two coils of ``BASE_COILS`` is another of their images. For three and for
five field periods the script completes them by the symmetry of a stellarator and prints
the number of field periods, then, for each coil in the order of SIMSOPT, its point at
the curve parameter zero, in m, and its current, in A. ``tests/test_symmetry.py`` holds
the printed values.
"""

import sys

import numpy as np
from simsopt.field import Current, coils_via_symmetries
from simsopt.geo import CurveXYZFourier

FIELD_PERIOD_COUNTS = (3, 5)
# For each coil the constant, the first sine and the first cosine of x, y and z, in m.
BASE_COILS = np.array(
    [
        [[1.0, 0.2, 0.1], [0.1, -0.3, 0.4], [0.5, 0.1, -0.2]],
        [[0.8, 0.5, -0.1], [-0.2, 0.4, 0.3], [0.3, 0.2, 0.4]],
    ]
)
BASE_CURRENTS = (1.0e5, 1.3e5)
COIL_POINT_COUNT = 8


def main() -> None:
    """Print the first point and the current of every coil."""
    curves = []
    for coefficients in BASE_COILS:
        curve = CurveXYZFourier(np.arange(COIL_POINT_COUNT) / COIL_POINT_COUNT, 1)
        # SIMSOPT takes the coefficients of x, then those of y, then those of z.
        curve.x = coefficients.T.ravel()
        curves.append(curve)
    currents = [Current(current) for current in BASE_CURRENTS]
    np.set_printoptions(precision=17, linewidth=100)
    for field_period_count in FIELD_PERIOD_COUNTS:
        coils = coils_via_symmetries(curves, currents, field_period_count, True)
        sys.stdout.write(f"{field_period_count} field periods\n")
        sys.stdout.write(repr(np.array([coil.curve.gamma()[0] for coil in coils])) + "\n")
        sys.stdout.write(repr(np.array([coil.current.get_value() for coil in coils])) + "\n")


if __name__ == "__main__":
    main()
