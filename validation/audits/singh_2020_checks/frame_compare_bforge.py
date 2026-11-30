"""The winding-pack frame of ``bforge`` against Singh et al. (2020).

The sheet is ``validation/audits/singh_2020.md``. Write the reference with
``frame_reference.py`` first, then run this from the repository root::

    uv run python validation/audits/singh_2020_checks/frame_compare_bforge.py

It reads ``output/audits/singh_2020/frame_reference.json``, which holds Singh's
Eqs. (2.1), (3.1) to (3.4), (2.8), (2.9) and Fig. 1 evaluated without ``bforge``, and
prints, for each curve and rotation, the largest distance of ``bforge.winding_pack_normal``
and ``bforge.winding_pack_binormal`` from them. Then it prints the normal of ``bforge``
where Singh says the frame fails.
"""

import json
import sys
from pathlib import Path

import numpy as np

import bforge

OUTPUT_DIRECTORY = Path(__file__).resolve().parents[3] / "output" / "audits" / "singh_2020"
REFERENCE_PATH = OUTPUT_DIRECTORY / "frame_reference.json"

# Where Singh says the frame fails: a segment along a ray from the centroid. The curve
# (cos phi + sin 2phi, sin phi - sin(2 phi) / 2, 0) has r = (1, 0, 0) and r' = (2, 0, 0)
# at phi = 0: the tangent points straight away from the centroid at the origin.
RADIAL = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, -0.5, 0], [0, 0, 0]]


def main() -> None:
    """Print the largest difference from the reference for each case, then the radial case."""
    with REFERENCE_PATH.open() as handle:
        reference = json.load(handle)
    largest = 0.0
    for name, curve in reference.items():
        for label, case in curve["cases"].items():
            rotation = np.asarray(case["rotation"])
            normal = np.asarray(
                bforge.winding_pack_normal(curve["rows"], curve["points"], rotation)
            )
            binormal = np.asarray(
                bforge.winding_pack_binormal(curve["rows"], curve["points"], rotation)
            )
            normal_difference = float(
                np.max(np.linalg.norm(normal - np.asarray(case["normal"]), axis=1))
            )
            binormal_difference = float(
                np.max(np.linalg.norm(binormal - np.asarray(case["binormal"]), axis=1))
            )
            largest = max(largest, normal_difference, binormal_difference)
            sys.stdout.write(
                f"{name:15s} {label:13s} max |p_bforge - p_singh| = {normal_difference:.1e}, "
                f"max |q_bforge - q_singh| = {binormal_difference:.1e}\n"
            )
    sys.stdout.write(f"largest difference over all cases: {largest:.1e}\n")
    radial_normal = np.asarray(bforge.winding_pack_normal(RADIAL, 8, 0.0))[0]
    sys.stdout.write(f"radial tangent at phi = 0, normal: {radial_normal}\n")


if __name__ == "__main__":
    main()
