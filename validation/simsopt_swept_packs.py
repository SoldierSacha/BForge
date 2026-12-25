"""Distances between swept winding packs of published coils, by SIMSOPT.

It is the reference of the comparison of section 12.8 of ``docs/validation.md``.

Run it with the SIMSOPT of ``tools/setup_reference.sh``, from the root of the
repository::

    .reference/simsopt_env/bin/python validation/simsopt_swept_packs.py

It takes the coils that SIMSOPT ships in ``simsopt.configs`` for NCSX, HSX and W7-X and
builds the winding pack of each as the surface that its rectangular cross-section
sweeps, in the frame of SIMSOPT's ``rotated_centroid_frame`` on 16,384 cross-sections.
The winding packs of a configuration have a width of a quarter of the smallest distance
between the centre lines of two neighbouring coils of that configuration, a ratio of
their sides of 1.5 and the rotation ``0.4 sin(3 phi + 1)`` rad from the centroid frame.
For each pair of neighbouring coils it prints the smallest distance between the two
surfaces: first between every eighth cross-section with 17 places on a side, then
between the 129 cross-sections about the nearest place on each coil with 257 places on
a side.

It takes nothing from ``bforge``. It writes the coefficients of the coils, in the layout
of ``curve_position``, the widths and the distances to
``output/simsopt_swept_packs.json``, which ``validation/clearance_lines.py swept`` reads.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from simsopt import configs
from simsopt.geo import CurveXYZFourier
from simsopt.geo.framedcurve import rotated_centroid_frame

CONFIGURATIONS = {
    "NCSX": configs.get_ncsx_data,
    "HSX": configs.get_hsx_data,
    "W7-X": configs.get_w7x_data,
}
CROSS_SECTION_COUNT = 16384
COARSE_STRIDE = 8
COARSE_SIDE_COUNT = 17
FINE_HALF_WINDOW = 64
FINE_SIDE_COUNT = 257
WIDTH_OVER_DISTANCE = 0.25
WINDING_PACK_RATIO = 1.5
ROTATION_AMPLITUDE = 0.4
ROTATION_HARMONIC = 3
ROTATION_PHASE = 1.0
OUTPUT = Path(__file__).resolve().parents[1] / "output" / "simsopt_swept_packs.json"


def cross_sections(
    coefficients: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the centre, the normal and the binormal of the cross-sections of a pack.

    Parameters
    ----------
    coefficients : np.ndarray
        Degrees of freedom of a ``CurveXYZFourier`` of SIMSOPT, in m.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        The centre of each of ``CROSS_SECTION_COUNT`` cross-sections, in m, and the unit
        normal and binormal of the winding pack there, each of shape
        ``(CROSS_SECTION_COUNT, 3)``.
    """
    parameter = np.arange(CROSS_SECTION_COUNT) / CROSS_SECTION_COUNT
    curve = CurveXYZFourier(parameter, (coefficients.size // 3 - 1) // 2)
    curve.x = coefficients
    rotation = ROTATION_AMPLITUDE * np.sin(
        ROTATION_HARMONIC * 2.0 * np.pi * parameter + ROTATION_PHASE
    )
    _, normal, binormal = rotated_centroid_frame(curve.gamma(), curve.gammadash(), rotation)
    return curve.gamma(), np.asarray(normal), np.asarray(binormal)


def surface(
    frame: tuple[np.ndarray, np.ndarray, np.ndarray],
    chosen: np.ndarray,
    width: float,
    side_count: int,
) -> np.ndarray:
    """Return places on the four sides of chosen cross-sections of a winding pack.

    Parameters
    ----------
    frame : tuple[np.ndarray, np.ndarray, np.ndarray]
        The centre, the normal and the binormal of every cross-section, as
        `cross_sections` gives them.
    chosen : np.ndarray
        Indices of the cross-sections to take.
    width : float
        Side of the winding pack along its normal, in m.
    side_count : int
        Number of places on each side, from corner to corner.

    Returns
    -------
    np.ndarray
        The places, in m, of shape ``(chosen.size * 4 * side_count, 3)``.
    """
    centre, normal, binormal = (part[chosen] for part in frame)
    along = np.linspace(-1.0, 1.0, side_count)
    edge = np.ones(side_count)
    across_normal = 0.5 * width * np.concatenate([along, along, edge, -edge])
    across_binormal = 0.5 * width / WINDING_PACK_RATIO * np.concatenate([edge, -edge, along, along])
    places = (
        centre[:, None, :]
        + across_normal[None, :, None] * normal[:, None, :]
        + across_binormal[None, :, None] * binormal[:, None, :]
    )
    return places.reshape(-1, 3)


def smallest_distance(
    first: tuple[np.ndarray, np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray, np.ndarray],
    width: float,
) -> float:
    """Return the smallest distance between the surfaces of two swept winding packs.

    Parameters
    ----------
    first : tuple[np.ndarray, np.ndarray, np.ndarray]
        The cross-sections of one winding pack, as `cross_sections` gives them.
    second : tuple[np.ndarray, np.ndarray, np.ndarray]
        The cross-sections of the other.
    width : float
        Side of both winding packs along their normals, in m.

    Returns
    -------
    float
        The smallest distance between the sampled places of the two surfaces, in m,
        with the fine sampling about the nearest places of the coarse one.
    """
    coarse = np.arange(0, CROSS_SECTION_COUNT, COARSE_STRIDE)
    per_cross_section = 4 * COARSE_SIDE_COUNT
    first_places = surface(first, coarse, width, COARSE_SIDE_COUNT)
    second_places = surface(second, coarse, width, COARSE_SIDE_COUNT)
    distance, nearest = cKDTree(second_places).query(first_places)
    on_first = int(np.argmin(distance))
    window = np.arange(-FINE_HALF_WINDOW, FINE_HALF_WINDOW + 1)
    first_chosen = (coarse[on_first // per_cross_section] + window) % CROSS_SECTION_COUNT
    second_chosen = (
        coarse[int(nearest[on_first]) // per_cross_section] + window
    ) % CROSS_SECTION_COUNT
    fine_distance, _ = cKDTree(surface(second, second_chosen, width, FINE_SIDE_COUNT)).query(
        surface(first, first_chosen, width, FINE_SIDE_COUNT)
    )
    return float(np.min(fine_distance))


def main() -> None:
    """Print the distances between the swept winding packs and write them to a file."""
    cases = []
    for name, get_coils in CONFIGURATIONS.items():
        curves = get_coils()[0]
        coefficients = [np.asarray(curve.x) for curve in curves]
        centre_lines = [cross_sections(coil)[0][::COARSE_STRIDE] for coil in coefficients]
        between_centre_lines = [
            float(np.min(cKDTree(centre_lines[index + 1]).query(centre_lines[index])[0]))
            for index in range(len(curves) - 1)
        ]
        width = WIDTH_OVER_DISTANCE * min(between_centre_lines)
        frames = [cross_sections(coil) for coil in coefficients]
        distances = [
            smallest_distance(frames[index], frames[index + 1], width)
            for index in range(len(curves) - 1)
        ]
        sys.stdout.write(
            f"{name}: width {width:.6f} m, distances between neighbouring swept packs, in m: "
            + ", ".join(f"{distance:.6f}" for distance in distances)
            + "\n"
        )
        cases.append(
            {
                "name": name,
                "winding_pack_width": width,
                "winding_pack_ratio": WINDING_PACK_RATIO,
                "rotation": [ROTATION_AMPLITUDE, ROTATION_HARMONIC, ROTATION_PHASE],
                "coefficients": [coil.reshape(3, -1).T.tolist() for coil in coefficients],
                "distances": distances,
            }
        )
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(cases))


if __name__ == "__main__":
    main()
