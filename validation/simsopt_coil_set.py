"""Forces on a set of three coils by SIMSOPT, for section 7.1 of ``docs/validation.md``.

Run it with the SIMSOPT of ``tools/setup_reference.sh``::

    .reference/simsopt_env/bin/python validation/simsopt_coil_set.py

It prints, for round conductors of radius 0.05 m and then for rectangular ones of
0.06 m by 0.04 m, the force per length on each of ``GENERAL_CURVE``, ``OTHER_CURVE``
and ``THIRD_CURVE`` of ``tests/test_coil_set.py`` at every eighth of 64 points, and
then the value of ``LpCurveForce`` with ``p = 2`` and no threshold on the first two
coils in the field of all three, with round conductors. ``tests/test_coil_set.py``
holds the printed values.
"""

import sys

import numpy as np
from simsopt.field import BiotSavart, Coil, Current, RegularizedCoil
from simsopt.field.force import LpCurveForce
from simsopt.field.selffield import B_regularized_pure, regularization_circ, regularization_rect
from simsopt.geo import CurveXYZFourier

ROTATION = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
GENERAL_CURVE = np.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0], [0.1, 0.0, 0.25], [0.0, 0.05, 0.3]]
)
OTHER_CURVE = (GENERAL_CURVE * np.array([0.8, 1.1, 0.9])) @ ROTATION.T
OTHER_CURVE[0] += np.array([0.3, 0.2, 2.5])
THIRD_CURVE = (GENERAL_CURVE * np.array([0.9, 1.2, 1.1])) @ ROTATION
THIRD_CURVE[0] += np.array([-0.5, 0.4, -2.4])
CURRENTS = [3.0e5, -1.7e5, 2.2e5]
POINT_COUNT = 64


def simsopt_curve(curve_coefficients: np.ndarray) -> CurveXYZFourier:
    """Return the curve of order 2 with these coefficients at ``POINT_COUNT`` points."""
    curve = CurveXYZFourier(np.arange(POINT_COUNT) / POINT_COUNT, 2)
    curve.x = curve_coefficients.T.reshape(-1)
    return curve


def main() -> None:
    """Print the force per length on each coil and the value of ``LpCurveForce``."""
    curves = [
        simsopt_curve(coefficients) for coefficients in (GENERAL_CURVE, OTHER_CURVE, THIRD_CURVE)
    ]
    np.set_printoptions(precision=17, linewidth=100)
    for regularization in (regularization_circ(0.05), regularization_rect(0.06, 0.04)):
        for coil, curve in enumerate(curves):
            self_field = np.asarray(
                B_regularized_pure(
                    curve.gamma(),
                    curve.gammadash(),
                    curve.gammadashdash(),
                    curve.quadpoints,
                    CURRENTS[coil],
                    regularization,
                )
            )
            others = [
                Coil(curves[other], Current(CURRENTS[other])) for other in range(3) if other != coil
            ]
            other_field = BiotSavart(others).set_points(curve.gamma()).B()
            tangent = curve.gammadash() / np.linalg.norm(curve.gammadash(), axis=1)[:, None]
            force = CURRENTS[coil] * np.cross(tangent, self_field + other_field)
            sys.stdout.write(repr(force[::8]) + "\n")

    coils = [
        RegularizedCoil(curve, Current(current), regularization_circ(0.05))
        for curve, current in zip(curves, CURRENTS, strict=True)
    ]
    squared_force = float(LpCurveForce(coils[:2], coils, p=2.0, threshold=0.0).J())
    sys.stdout.write(repr(squared_force) + "\n")


if __name__ == "__main__":
    main()
