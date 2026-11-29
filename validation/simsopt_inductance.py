"""Inductance matrix of two coils by SIMSOPT, for section 6.1 of ``docs/validation.md``.

Run it with the SIMSOPT of ``tools/setup_reference.sh``::

    .reference/simsopt_env/bin/python validation/simsopt_inductance.py

It prints, in H, the mutual inductance of ``GENERAL_CURVE`` and ``OTHER_CURVE`` of
``tests/test_inductance.py`` with 64 points on each, and then the self-inductance of
``GENERAL_CURVE`` with 4096 points, with a round conductor of radius 0.05 m and with a
rectangular one of 0.06 m by 0.04 m. ``tests/test_inductance.py`` holds the printed
values.
"""

import sys

import numpy as np
from simsopt.field.force import _coil_coil_inductances_pure
from simsopt.field.selffield import regularization_circ, regularization_rect
from simsopt.geo import CurveXYZFourier

ROTATION = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
GENERAL_CURVE = np.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0], [0.1, 0.0, 0.25], [0.0, 0.05, 0.3]]
)
OTHER_CURVE = (GENERAL_CURVE * np.array([0.8, 1.1, 0.9])) @ ROTATION.T
OTHER_CURVE[0] += np.array([0.3, 0.2, 2.5])


def simsopt_curve(curve_coefficients: np.ndarray, point_count: int) -> CurveXYZFourier:
    """Return the curve of order 2 with these coefficients at ``point_count`` points."""
    curve = CurveXYZFourier(np.arange(point_count) / point_count, 2)
    curve.x = curve_coefficients.T.reshape(-1)
    return curve


def simsopt_inductance_matrix(
    coil_set_coefficients: list[np.ndarray], point_count: int, regularizations: list[float]
) -> np.ndarray:
    """Return SIMSOPT's inductance matrix, in H, of curves of order 2 with these coefficients."""
    curves = [simsopt_curve(coefficients, point_count) for coefficients in coil_set_coefficients]
    return np.asarray(
        _coil_coil_inductances_pure(
            np.array([curve.gamma() for curve in curves]),
            np.array([curve.gammadash() for curve in curves]),
            downsample=1,
            regularizations=np.asarray(regularizations),
        )
    )


def main() -> None:
    """Print the mutual inductance and the two self-inductances."""
    round_conductor = regularization_circ(0.05)
    rectangular_conductor = regularization_rect(0.06, 0.04)
    mutual_inductance = simsopt_inductance_matrix(
        [GENERAL_CURVE, OTHER_CURVE], 64, [round_conductor] * 2
    )[0, 1]
    sys.stdout.write(repr(mutual_inductance) + "\n")
    for regularization in (round_conductor, rectangular_conductor):
        self_inductance = simsopt_inductance_matrix([GENERAL_CURVE], 4096, [regularization])[0, 0]
        sys.stdout.write(repr(self_inductance) + "\n")


if __name__ == "__main__":
    main()
