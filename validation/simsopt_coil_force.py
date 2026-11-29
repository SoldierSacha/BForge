"""Self-field and forces of a coil by SIMSOPT, for section 4 of ``docs/validation.md``.

Run it with the SIMSOPT of ``tools/setup_reference.sh``::

    .reference/simsopt_env/bin/python validation/simsopt_coil_force.py

It prints, at every eighth of 64 points of ``GENERAL_CURVE`` of
``tests/test_coil_force.py``, the self-field of the coil, the force per length that it
exerts on itself and the force per length that ``OTHER_CURVE`` exerts on it.
``tests/test_coil_force.py`` holds the printed values.
"""

import sys

import numpy as np
from simsopt.field import BiotSavart, Coil, Current
from simsopt.field.selffield import B_regularized_pure, regularization_circ
from simsopt.geo import CurveXYZFourier

ROTATION = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
GENERAL_CURVE = np.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0], [0.1, 0.0, 0.25], [0.0, 0.05, 0.3]]
)
OTHER_CURVE = (GENERAL_CURVE * np.array([0.8, 1.1, 0.9])) @ ROTATION.T
OTHER_CURVE[0] += np.array([0.3, 0.2, 2.5])
COIL_CURRENT = 3.0e5
OTHER_CURRENT = -1.7e5
CONDUCTOR_RADIUS = 0.05


def simsopt_curve(curve_coefficients: np.ndarray, point_count: int) -> CurveXYZFourier:
    """Return the curve of order 2 with these coefficients at ``point_count`` points."""
    curve = CurveXYZFourier(np.arange(point_count) / point_count, 2)
    curve.x = curve_coefficients.T.reshape(-1)
    return curve


def main() -> None:
    """Print the self-field, the self-force and the force from the other coil."""
    curve = simsopt_curve(GENERAL_CURVE, 64)
    self_field = np.asarray(
        B_regularized_pure(
            curve.gamma(),
            curve.gammadash(),
            curve.gammadashdash(),
            curve.quadpoints,
            COIL_CURRENT,
            regularization_circ(CONDUCTOR_RADIUS),
        )
    )
    tangent = curve.gammadash() / np.linalg.norm(curve.gammadash(), axis=1)[:, None]
    other_coil = Coil(simsopt_curve(OTHER_CURVE, 400), Current(OTHER_CURRENT))
    other_field = BiotSavart([other_coil]).set_points(curve.gamma()).B()
    np.set_printoptions(precision=17, linewidth=100)
    for values in (
        self_field,
        COIL_CURRENT * np.cross(tangent, self_field),
        COIL_CURRENT * np.cross(tangent, other_field),
    ):
        sys.stdout.write(repr(values[::8]) + "\n")


if __name__ == "__main__":
    main()
