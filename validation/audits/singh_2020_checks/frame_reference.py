"""The coil centroid frame of Singh et al. (2020) as printed.

The sheet is ``validation/audits/singh_2020.md``. Run it from the repository root with the
system Python and NumPy alone::

    python3 -I validation/audits/singh_2020_checks/frame_reference.py

It writes ``output/audits/singh_2020/frame_reference.json``, which
``frame_compare_bforge.py`` reads, and prints, for each curve, how far the mean of r lies
from X_c0 in m and the smallest |dt/dphi|, then the frame on the circle at phi = 0. It takes
nothing from ``bforge``.

- Eq. (2.1): r(phi) = X_c0 + sum_n [X_cn cos(n phi) + X_sn sin(n phi)].
- Eq. (3.1): R = (1 / 2 pi) int_0^{2 pi} r(phi) dphi, which the text says is X_c0.
- Eqs. (3.2) to (3.4): t = r' / |r'|, n = (d - (d.t) t) / |d - (d.t) t| with
  d = r - X_c0, b = t x n.
- Eqs. (2.8) and (2.9) with Fig. 1: a filament at (r_f, alpha_f) sits at
  x_f = r_f cos(alpha + alpha_f), y_f = r_f sin(alpha + alpha_f), where Fig. 1 measures
  alpha_f from b-hat towards n-hat, so x is along b-hat and y along n-hat. The axes of
  the turned pack are then the images of b-hat (alpha_f = 0) and of n-hat
  (alpha_f = pi / 2):
  b'(alpha) = cos(alpha) b + sin(alpha) n,   n'(alpha) = -sin(alpha) b + cos(alpha) n.
  This script computes them from the filament formula itself, not from these two lines.

The curves are written both as Singh's coefficients and in the row order of BForge's
``curve_position`` (row 0 the constant, row 2n - 1 the sine and row 2n the cosine of order
n), so that ``frame_compare_bforge.py`` can evaluate BForge on the same curves.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

OUTPUT_DIRECTORY = Path(__file__).resolve().parents[3] / "output" / "audits" / "singh_2020"
REFERENCE_PATH = OUTPUT_DIRECTORY / "frame_reference.json"

CURVES: dict[str, dict[str, Any]] = {
    # A circle of radius 2 m in a plane z = const, counter-clockwise seen from +z, off the
    # origin.
    "circle": {
        "constant": [0.3, -0.2, 0.1],
        "cosines": [[2.0, 0.0, 0.0]],
        "sines": [[0.0, 2.0, 0.0]],
        "points": 12,
    },
    # A closed helix on a torus: ((2 + 0.5 cos 3phi) cos phi, (2 + 0.5 cos 3phi) sin phi,
    # 0.5 sin 3phi), moved off the origin. Expanded: cos phi cos 3phi = (cos 2phi + cos 4phi)/2,
    # sin phi cos 3phi = (sin 4phi - sin 2phi)/2.
    "toroidal_helix": {
        "constant": [0.4, -1.3, 2.2],
        "cosines": [[2.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, 0.0, 0.0], [0.25, 0.0, 0.0]],
        "sines": [[0.0, 2.0, 0.0], [0.0, -0.25, 0.0], [0.0, 0.0, 0.5], [0.0, 0.25, 0.0]],
        "points": 48,
    },
    # (cos phi, sin phi + sin(3 phi) / 9, 0): r'' = 0 at phi = pi / 2, where the Frenet
    # normal of Eq. (2.11) is 0 / 0.
    "straight_point": {
        "constant": [0.0, 0.0, 0.0],
        "cosines": [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "sines": [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0 / 9.0, 0.0]],
        "points": 8,
    },
    # GENERAL_CURVE of tests/test_winding_pack.py (non-planar, order 2).
    "general_curve": {
        "constant": [0.0, 0.0, 0.0],
        "cosines": [[1.6, 0.0, 0.0], [0.0, 0.05, 0.3]],
        "sines": [[0.0, 1.0, 0.0], [0.1, 0.0, 0.25]],
        "points": 64,
    },
}


def position_and_velocity(
    constant: list[float], cosines: list[list[float]], sines: list[list[float]], phi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return Eq. (2.1), in m, and its derivative in phi, in m/rad, at each of ``phi``.

    ``cosines[n - 1]`` and ``sines[n - 1]`` are X_cn and X_sn, and ``constant`` is X_c0.
    """
    position = np.tile(np.asarray(constant, float), (phi.size, 1))
    velocity = np.zeros_like(position)
    for n, (cosine, sine) in enumerate(zip(cosines, sines, strict=True), start=1):
        position += np.outer(np.cos(n * phi), cosine) + np.outer(np.sin(n * phi), sine)
        velocity += n * (np.outer(-np.sin(n * phi), cosine) + np.outer(np.cos(n * phi), sine))
    return position, velocity


def centroid_frame(
    constant: list[float], cosines: list[list[float]], sines: list[list[float]], phi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the unit tangent, normal and binormal of Eqs. (3.2) to (3.4) at each of ``phi``."""
    position, velocity = position_and_velocity(constant, cosines, sines, phi)
    tangent = velocity / np.linalg.norm(velocity, axis=1, keepdims=True)
    delta = position - np.asarray(constant, float)
    across = delta - np.sum(delta * tangent, axis=1, keepdims=True) * tangent
    normal = across / np.linalg.norm(across, axis=1, keepdims=True)
    binormal = np.cross(tangent, normal)
    return tangent, normal, binormal


def filament_offset(
    normal: np.ndarray,
    binormal: np.ndarray,
    radius: float,
    filament_angle: np.ndarray,
    rotation: np.ndarray,
) -> np.ndarray:
    """Return the offset of Eqs. (2.8), (2.9) with x along b-hat and y along n-hat, as in Fig. 1.

    The offset has the unit of ``radius``; ``filament_angle`` and ``rotation`` are in rad.
    """
    x_f = radius * np.cos(rotation + filament_angle)
    y_f = radius * np.sin(rotation + filament_angle)
    return x_f[:, None] * binormal + y_f[:, None] * normal


def bforge_rows(
    constant: list[float], cosines: list[list[float]], sines: list[list[float]]
) -> list[list[float]]:
    """Return the coefficients in the row order of BForge's ``curve_position``."""
    rows = [list(map(float, constant))]
    for cosine, sine in zip(cosines, sines, strict=True):
        rows += [list(map(float, sine)), list(map(float, cosine))]
    return rows


def rotation_cases(normal: np.ndarray, binormal: np.ndarray, phi: np.ndarray) -> dict[str, Any]:
    """Return the turned pack axes for each of four profiles of the rotation alpha."""
    count = phi.size
    rotations = {
        "zero": np.zeros(count),
        "constant_0.6": np.full(count, 0.6),
        "quarter_turn": np.full(count, 0.5 * np.pi),
        "varying": 0.4 + 0.3 * np.sin(2.0 * phi),
    }
    cases = {}
    for label, rotation in rotations.items():
        # The pack axes from the filament formula: alpha_f = pi/2 is the image of n-hat,
        # alpha_f = 0 the image of b-hat (unit r_f).
        pack_normal = filament_offset(normal, binormal, 1.0, np.full(count, 0.5 * np.pi), rotation)
        pack_binormal = filament_offset(normal, binormal, 1.0, np.zeros(count), rotation)
        cases[label] = {
            "rotation": rotation.tolist(),
            "normal": pack_normal.tolist(),
            "binormal": pack_binormal.tolist(),
        }
    return cases


def smallest_tangent_rate(
    constant: list[float], cosines: list[list[float]], sines: list[list[float]], phi: np.ndarray
) -> float:
    """Return the smallest |dt/dphi|, in 1/rad, by central differences of step 1e-6 rad."""
    step = 1e-6
    _, velocity_ahead = position_and_velocity(constant, cosines, sines, phi + step)
    _, velocity_behind = position_and_velocity(constant, cosines, sines, phi - step)
    tangent_rate = (
        velocity_ahead / np.linalg.norm(velocity_ahead, axis=1, keepdims=True)
        - velocity_behind / np.linalg.norm(velocity_behind, axis=1, keepdims=True)
    ) / (2.0 * step)
    return float(np.min(np.linalg.norm(tangent_rate, axis=1)))


def curve_entry(curve: dict[str, Any]) -> dict[str, Any]:
    """Return the frame of a curve, its centroid error and its cases of rotation."""
    count = curve["points"]
    coefficients = (curve["constant"], curve["cosines"], curve["sines"])
    phi = 2.0 * np.pi * np.arange(count) / count
    tangent, normal, binormal = centroid_frame(*coefficients, phi)
    # Eq. (3.1) by a fine trapezoidal sum against the constant term.
    fine = 2.0 * np.pi * np.arange(4096) / 4096
    fine_position, _ = position_and_velocity(*coefficients, fine)
    centroid_error = float(np.max(np.abs(fine_position.mean(axis=0) - curve["constant"])))
    return {
        "rows": bforge_rows(*coefficients),
        "points": count,
        "centroid_error": centroid_error,
        "handedness": float(np.min(np.einsum("ij,ij->i", np.cross(tangent, normal), binormal))),
        "smallest_tangent_rate": smallest_tangent_rate(*coefficients, phi),
        "cases": rotation_cases(normal, binormal, phi),
    }


def main() -> None:
    """Write the frame of every curve and print its checks and the sense of the rotation."""
    output = {}
    for name, curve in CURVES.items():
        entry = curve_entry(curve)
        output[name] = entry
        sys.stdout.write(
            f"{name}: |mean of r - X_c0| = {entry['centroid_error']:.1e} m (Eq. 3.1 = X_c0), "
            f"min |dt/dphi| = {entry['smallest_tangent_rate']:.2e}\n"
        )
    # The sense of the rotation, in words, on the circle at phi = 0.
    circle = output["circle"]["cases"]
    sys.stdout.write(
        f"circle phi=0, alpha=0:    n = {np.round(circle['zero']['normal'][0], 12)} "
        f" b = {np.round(circle['zero']['binormal'][0], 12)}\n"
    )
    sys.stdout.write(
        f"circle phi=0, alpha=pi/2: n' = {np.round(circle['quarter_turn']['normal'][0], 12)} "
        f" b' = {np.round(circle['quarter_turn']['binormal'][0], 12)}\n"
    )
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with REFERENCE_PATH.open("w") as handle:
        json.dump(output, handle)


if __name__ == "__main__":
    main()
