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


def simsopt_curve(curve_coefficients: np.ndarray, point_count: int) -> CurveXYZFourier:
    """Return the curve of order 2 with these coefficients at ``point_count`` points."""
    curve = CurveXYZFourier(np.arange(point_count) / point_count, 2)
    curve.x = curve_coefficients.T.reshape(-1)
    return curve


def simsopt_force_per_length(
    curves: list[CurveXYZFourier], coil_index: int, regularization: float
) -> np.ndarray:
    """Return SIMSOPT's force per length, in N/m, on one coil in the field of all of them."""
    curve = curves[coil_index]
    self_field = np.asarray(
        B_regularized_pure(
            curve.gamma(),
            curve.gammadash(),
            curve.gammadashdash(),
            curve.quadpoints,
            CURRENTS[coil_index],
            regularization,
        )
    )
    other_coils = [
        Coil(curves[j], Current(CURRENTS[j])) for j in range(len(curves)) if j != coil_index
    ]
    other_field = BiotSavart(other_coils).set_points(curve.gamma()).B()
    tangent = curve.gammadash() / np.linalg.norm(curve.gammadash(), axis=1)[:, None]
    return CURRENTS[coil_index] * np.cross(tangent, self_field + other_field)


def main() -> None:
    """Print the force per length on each coil and the value of ``LpCurveForce``."""
    curves = [
        simsopt_curve(coefficients, POINT_COUNT)
        for coefficients in (GENERAL_CURVE, OTHER_CURVE, THIRD_CURVE)
    ]
    round_conductor = regularization_circ(0.05)
    rectangular_conductor = regularization_rect(0.06, 0.04)
    np.set_printoptions(precision=17, linewidth=100)
    for regularization in (round_conductor, rectangular_conductor):
        for coil_index in range(len(curves)):
            force = simsopt_force_per_length(curves, coil_index, regularization)
            sys.stdout.write(repr(force[::8]) + "\n")

    coils = [
        RegularizedCoil(curve, Current(current), round_conductor)
        for curve, current in zip(curves, CURRENTS, strict=True)
    ]
    squared_force = float(LpCurveForce(coils[:2], coils, p=2.0, threshold=0.0).J())
    sys.stdout.write(repr(squared_force) + "\n")


if __name__ == "__main__":
    main()
