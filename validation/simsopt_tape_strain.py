"""Strain of a wound tape by SIMSOPT, for section 8.1 of ``docs/validation.md``.

Run it with the SIMSOPT of ``tools/setup_reference.sh``::

    .reference/simsopt_env/bin/python validation/simsopt_tape_strain.py

It prints, for each of the two curves of ``tests/test_tape.py``, the strain from
bending in the plane of the tape and then the strain from twisting, at every eighth
of 64 points. ``tests/test_tape.py`` holds the printed values.
"""

import sys

import numpy as np
from simsopt.geo import CurveXYZFourier
from simsopt.geo.framedcurve import FramedCurveCentroid, FrameRotation
from simsopt.geo.strain_optimization import CoilStrain

GENERAL_CURVE = np.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0], [0.1, 0.0, 0.25], [0.0, 0.05, 0.3]]
)
ELLIPSE = np.array([[0.3, -0.2, 0.1], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0]])
TAPE_WIDTH = 0.004
POINT_COUNT = 64
# The rotation 0.6 + 0.3 sin(phi) + 0.2 cos(2 phi), in the order constant, sine 1,
# cosine 1, sine 2, cosine 2.
ROTATION_COEFFICIENTS = np.array([0.6, 0.3, 0.0, 0.0, 0.2])


def main() -> None:
    """Print the two strains of each curve at every eighth point."""
    np.set_printoptions(precision=17, linewidth=100)
    for coefficients in (GENERAL_CURVE, ELLIPSE):
        curve = CurveXYZFourier(
            np.arange(POINT_COUNT) / POINT_COUNT, (coefficients.shape[0] - 1) // 2
        )
        curve.x = coefficients.T.reshape(-1)
        rotation = FrameRotation(curve.quadpoints, 2)
        rotation.x = ROTATION_COEFFICIENTS
        strain = CoilStrain(FramedCurveCentroid(curve, rotation), width=TAPE_WIDTH)
        for values in (strain.binormal_curvature_strain(), strain.torsional_strain()):
            sys.stdout.write(repr(np.asarray(values)[::8]) + "\n")


if __name__ == "__main__":
    main()
