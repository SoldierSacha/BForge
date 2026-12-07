"""A boundary, starting coils, their field and its flux by SIMSOPT, for section 14.2.

Section 14.2 of ``docs/validation.md`` has the case and its tolerances. Run it with the
SIMSOPT of ``tools/setup_reference.sh``::

    .reference/simsopt_env/bin/python validation/simsopt_stage_two.py

The boundary is that of ``validation/data/input.LandremanPaul2021_QA``, on a grid of 32
by 32 points of half a field period. The coils are four circles of radius 0.6 m in half
a field period, with 100 kA each and 160 points, completed by the symmetry of a
stellarator to sixteen. The script prints, one array or number to a line group:

1. the position, in m, of the twenty points of the grid with the toroidal indices
   ``TOROIDAL_INDICES`` and the poloidal indices ``POLOIDAL_INDICES``, the toroidal index
   changing slowest;
2. the unit normal at those points;
3. the magnitude of SIMSOPT's normal at those points, which is the cross product of the
   derivatives of the position with respect to its two parameters;
4. the area and the volume of the boundary;
5. for each of the four starting coils, the constant, the first sine and the first cosine
   coefficient of its three coordinates, in m, one row for each;
6. the first point of each of the sixteen coils, in m;
7. the current of each of the sixteen coils, in A;
8. the magnetic field, in T, at the twenty points;
9. ``SquaredFlux`` with its definition ``"quadratic flux"`` and then with ``"local"``;
10. the mean of the field strength, in T, over the 1024 points of the grid.

``tests/test_stage_two_validation.py`` holds the printed values.
"""

import sys
from pathlib import Path

import numpy as np
from simsopt.field import BiotSavart, Current, coils_via_symmetries
from simsopt.geo import SurfaceRZFourier, create_equally_spaced_curves
from simsopt.objectives import SquaredFlux

BOUNDARY_FILE = Path(__file__).parent / "data" / "input.LandremanPaul2021_QA"
FIELD_PERIOD_COUNT = 2
ANGLE_POINT_COUNT = 32
TOROIDAL_INDICES = [0, 11, 22, 31]
POLOIDAL_INDICES = [0, 7, 14, 21, 28]
BASE_COIL_COUNT = 4
COIL_MAJOR_RADIUS = 1.1
COIL_RADIUS = 0.6
COIL_ORDER = 16
COIL_POINT_COUNT = 160
COIL_CURRENT = 1.0e5


def at_compared_points(grid_values: np.ndarray) -> np.ndarray:
    """Return the values at the twenty compared points, the toroidal index slowest."""
    return grid_values[np.ix_(TOROIDAL_INDICES, POLOIDAL_INDICES)]


def main() -> None:
    """Print the boundary, the coils, their field and the two fluxes."""
    surface = SurfaceRZFourier.from_vmec_input(
        str(BOUNDARY_FILE),
        range="half period",
        nphi=ANGLE_POINT_COUNT,
        ntheta=ANGLE_POINT_COUNT,
    )
    base_curves = create_equally_spaced_curves(
        BASE_COIL_COUNT,
        FIELD_PERIOD_COUNT,
        stellsym=True,
        R0=COIL_MAJOR_RADIUS,
        R1=COIL_RADIUS,
        order=COIL_ORDER,
        numquadpoints=COIL_POINT_COUNT,
    )
    base_currents = [Current(COIL_CURRENT) for _ in base_curves]
    coils = coils_via_symmetries(base_curves, base_currents, FIELD_PERIOD_COUNT, True)
    field = BiotSavart(coils)
    field.set_points(surface.gamma().reshape(-1, 3))
    grid_shape = surface.gamma().shape

    np.set_printoptions(precision=17, linewidth=100)
    printed = [
        at_compared_points(surface.gamma()).reshape(-1, 3),
        at_compared_points(surface.unitnormal()).reshape(-1, 3),
        at_compared_points(np.linalg.norm(surface.normal(), axis=2)).reshape(-1),
        np.array([surface.area(), surface.volume()]),
        np.array([curve.x.reshape(3, -1).T[:3] for curve in base_curves]),
        np.array([coil.curve.gamma()[0] for coil in coils]),
        np.array([coil.current.get_value() for coil in coils]),
        at_compared_points(field.B().reshape(grid_shape)).reshape(-1, 3),
        np.array(
            [
                SquaredFlux(surface, field).J(),
                SquaredFlux(surface, field, definition="local").J(),
            ]
        ),
        np.array([np.mean(field.AbsB())]),
    ]
    for values in printed:
        sys.stdout.write(repr(values) + "\n")


if __name__ == "__main__":
    main()
