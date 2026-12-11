"""The published coils of the 18 m case, their flux, lengths and curvatures by SIMSOPT.

Section 19.1 of ``docs/validation.md`` has the case and its tolerances. Run it with the
SIMSOPT of ``tools/setup_reference.sh``::

    .reference/simsopt_env/bin/python validation/simsopt_published_coils.py

The coils are the optimum of the case of 18 m of F. Wechsung et al. (PNAS 119,
e2202084119 (2022)): the file ``xmin.txt`` of the run that ``PUBLISHED_RUN`` names, in the
archive of the repository of that paper. It holds 399 numbers, the currents of the
second, the third and the fourth coil over 100 kA and then the 99 coefficients of each of
the four coils of half a field period. The repository states no licence, so the file is
not committed: the script reads the copy in ``.reference/wechsung_2022_coils/``, which
``validation/papers.md`` lists, and stops if it is another file. The boundary is that of
``validation/data/input.LandremanPaul2021_QA`` on the grid of the published optimization,
32 by 32 points of half a field period. The script prints, one array or number to a
line group:

1. ``SquaredFlux`` with its definition ``"local"``;
2. the length of each of the four coils, in m, and then their sum;
3. the largest curvature of each of the four coils at its 160 points, in 1/m;
4. the current of each of the four coils, in A.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
from simsopt.field import BiotSavart, Current, coils_via_symmetries
from simsopt.geo import CurveLength, CurveXYZFourier, SurfaceRZFourier
from simsopt.objectives import SquaredFlux

REPOSITORY = Path(__file__).resolve().parent.parent
BOUNDARY_FILE = REPOSITORY / "validation" / "data" / "input.LandremanPaul2021_QA"
PUBLISHED_RUN = "well_False_lengthbound_18.0_kap_5.0_msc_5.0_dist_0.1_fil_0_ig_7_order_16_expquad"
PUBLISHED_FILE = (
    REPOSITORY
    / ".reference"
    / "wechsung_2022_coils"
    / "best_xmin"
    / f"output__{PUBLISHED_RUN}__xmin.txt"
)
PUBLISHED_FILE_SHA_256 = "fa6e311041b19a667e32e55f8afb4033eb068a5186fe8da14ff1eea08b086f38"
FIELD_PERIOD_COUNT = 2
ANGLE_POINT_COUNT = 32
BASE_COIL_COUNT = 4
COIL_ORDER = 16
COIL_POINT_COUNT = 160
COIL_CURRENT = 1.0e5


def main() -> None:
    """Print the flux, the lengths, the curvatures and the currents of the published coils."""
    if hashlib.sha256(PUBLISHED_FILE.read_bytes()).hexdigest() != PUBLISHED_FILE_SHA_256:
        raise SystemExit(f"{PUBLISHED_FILE} is not the published file")
    published = np.loadtxt(PUBLISHED_FILE)
    current_count = BASE_COIL_COUNT - 1
    base_curves = []
    for coil_coefficients in published[current_count:].reshape(BASE_COIL_COUNT, -1):
        curve = CurveXYZFourier(COIL_POINT_COUNT, COIL_ORDER)
        curve.x = coil_coefficients
        base_curves.append(curve)
    base_currents = [Current(factor) * COIL_CURRENT for factor in [1.0, *published[:current_count]]]
    coils = coils_via_symmetries(base_curves, base_currents, FIELD_PERIOD_COUNT, True)
    # The grid of the published optimization, which the range "half period" also gives.
    toroidal = np.linspace(0.0, 0.5 / FIELD_PERIOD_COUNT, ANGLE_POINT_COUNT, endpoint=False)
    surface = SurfaceRZFourier.from_vmec_input(
        str(BOUNDARY_FILE),
        quadpoints_phi=toroidal + 0.5 * toroidal[1],
        quadpoints_theta=np.linspace(0.0, 1.0, ANGLE_POINT_COUNT, endpoint=False),
    )
    lengths = np.array([CurveLength(curve).J() for curve in base_curves])

    np.set_printoptions(precision=17, linewidth=100)
    printed = [
        np.array([SquaredFlux(surface, BiotSavart(coils), definition="local").J()]),
        lengths,
        np.array([np.sum(lengths)]),
        np.array([np.max(curve.kappa()) for curve in base_curves]),
        np.array([coil.current.get_value() for coil in coils[:BASE_COIL_COUNT]]),
    ]
    for values in printed:
        sys.stdout.write(repr(values) + "\n")


if __name__ == "__main__":
    main()
