"""Find the distance beside a segment below which BForge returns nan.

Eqs. (7) and (8) of J. D. Hanson and S. P. Hirshman, Phys. Plasmas 9, 4410 (2002),
DOI 10.1063/1.1507589, are still finite there. The sheet of the source is
``validation/audits/hanson_hirshman_2002.md`` (item (a) of "Would change a number"). For a
slanted segment of length 2 m centred 0 m and 1000 m from the origin, at its middle and 1 cm
from its start, it bisects in 60 steps between 1e-18 m and 1e-9 m for the perpendicular
distance below which ``bforge.filament_magnetic_field`` gives nan, and prints it beside the
machine epsilon times the distances of the point and of the start from the origin. Run it
from the repository root::

    uv run python validation/audits/hanson_hirshman_2002_checks/nan_band.py
"""

import sys

import numpy as np

import bforge

# Half the segment, from its centre to its end, and a unit vector normal to it, in m.
AXIS = np.array([0.6, 0.48, 0.64])
NORMAL = np.array([0.8, -0.36, -0.48])
BISECTION_STEPS = 60


def nan_distance(centre: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Return the distance in m beside ``centre`` below which BForge gives nan, by bisection."""
    lower, upper = 1e-18, 1e-9
    for _ in range(BISECTION_STEPS):
        distance = np.sqrt(lower * upper)
        field = np.asarray(
            bforge.filament_magnetic_field([centre + distance * NORMAL], [start, end], 1.0)
        )
        if np.any(np.isnan(field)):
            lower = distance
        else:
            upper = distance
    return upper


def main() -> None:
    """Print the nan distance at two places on each of the two segments."""
    for shift in [0.0, 1.0e3]:
        start, end = shift - AXIS, shift + AXIS
        for name, centre in [
            ("middle", shift + np.zeros(3)),
            ("1 cm from the start", start + 0.01 * AXIS),
        ]:
            upper = nan_distance(centre, start, end)
            rounding = np.finfo(float).eps * (np.linalg.norm(centre) + np.linalg.norm(start))
            sys.stdout.write(
                f"segment of length 2 m centred {shift:g} m from the origin, {name}: "
                f"nan below s = {upper:.2e} m "
                f"(machine epsilon x (|x| + |vertex|) = {rounding:.1e} m)\n"
            )


if __name__ == "__main__":
    main()
