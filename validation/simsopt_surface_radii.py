"""The two average radii that SIMSOPT gives the boundary of Landreman and Paul, for section 20.1.

Section 20.1 of ``docs/validation.md`` has the case and its tolerance. Run it from the root
of the repository with the SIMSOPT of ``tools/setup_reference.sh``::

    .reference/simsopt_env/bin/python validation/simsopt_surface_radii.py

It prints ``Surface.minor_radius`` and ``Surface.major_radius``, in m, of the boundary in
``validation/data/input.LandremanPaul2021_QA``, with two numbers of points, so that the two
lines show whether the sums have converged. ``tests/test_stage_two_validation.py`` holds the
printed values.
"""

import sys
from pathlib import Path

from simsopt.geo import SurfaceRZFourier

BOUNDARY = Path(__file__).resolve().parent / "data" / "input.LandremanPaul2021_QA"
POINT_COUNTS = (64, 128)


def main() -> None:
    """Print the two radii with each number of points."""
    for point_count in POINT_COUNTS:
        surface = SurfaceRZFourier.from_vmec_input(
            str(BOUNDARY), range="field period", nphi=point_count, ntheta=point_count
        )
        sys.stdout.write(
            f"{point_count} by {point_count} points: minor radius {surface.minor_radius()!r} m, "
            f"major radius {surface.major_radius()!r} m\n"
        )


if __name__ == "__main__":
    main()
