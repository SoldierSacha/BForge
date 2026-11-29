"""Frame and self-force of a winding pack by SIMSOPT, for section 5.1 of ``docs/validation.md``.

Run it with the SIMSOPT of ``tools/setup_reference.sh``::

    .reference/simsopt_env/bin/python validation/simsopt_winding_pack.py

It prints, at every eighth of 64 points of ``GENERAL_CURVE`` of
``tests/test_winding_pack.py``, with 300 kA in a winding pack of 0.06 m by 0.04 m
turned by 0.6 rad from the centroid frame, the self-field, the force per length of the
coil on itself, and the normal and the binormal of the winding pack.
``tests/test_winding_pack.py`` holds the printed values.
"""

import sys

import numpy as np
from simsopt.field.selffield import B_regularized_pure, regularization_rect
from simsopt.geo import CurveXYZFourier
from simsopt.geo.framedcurve import rotated_centroid_frame

GENERAL_CURVE = np.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0], [0.1, 0.0, 0.25], [0.0, 0.05, 0.3]]
)
COIL_CURRENT = 3.0e5
WINDING_PACK_WIDTH = 0.06
WINDING_PACK_RATIO = 1.5
WINDING_PACK_ROTATION = 0.6
POINT_COUNT = 64


def main() -> None:
    """Print the self-field, the self-force, the normal and the binormal."""
    curve = CurveXYZFourier(np.arange(POINT_COUNT) / POINT_COUNT, 2)
    curve.x = GENERAL_CURVE.T.reshape(-1)
    self_field = np.asarray(
        B_regularized_pure(
            curve.gamma(),
            curve.gammadash(),
            curve.gammadashdash(),
            curve.quadpoints,
            COIL_CURRENT,
            regularization_rect(WINDING_PACK_WIDTH, WINDING_PACK_WIDTH / WINDING_PACK_RATIO),
        )
    )
    tangent, normal, binormal = rotated_centroid_frame(
        curve.gamma(), curve.gammadash(), np.full(POINT_COUNT, WINDING_PACK_ROTATION)
    )
    np.set_printoptions(precision=17, linewidth=100)
    for values in (
        self_field,
        COIL_CURRENT * np.cross(np.asarray(tangent), self_field),
        np.asarray(normal),
        np.asarray(binormal),
    ):
        sys.stdout.write(repr(values[::8]) + "\n")


if __name__ == "__main__":
    main()
