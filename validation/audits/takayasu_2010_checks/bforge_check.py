"""The torsional strain of ``bforge`` at the tapes of Takayasu et al. (2010).

The sheet is ``validation/audits/takayasu_2010.md``. Run it from the repository root::

    uv run python validation/audits/takayasu_2010_checks/bforge_check.py

A straight tape twisted at theta = 2 pi / Lp rad/m (Takayasu Eq. (2), p. 338; the
2 pi reading is the one that reproduces Fig. 3a, see ``fig3a_model.py``) is imitated by a
planar circle of radius R = 1 m, whose centroid frame does not twist, with the winding
pack turned by alpha(phi) = theta R sin(phi). At phi = 0 the twist rate is
alpha'(0) / R = theta. N = 16 points resolve sin(phi) exactly. For each tape and pitch it
prints the width in mm, the pitch in mm, theta in rad/m, Takayasu Eq. (7), p. 339,
eps_max = w^2 theta^2 / 12, the strain of ``bforge.tape_torsional_strain`` at phi = 0 and
their relative difference.
"""

import math
import sys

import numpy as np

import bforge

RADIUS = 1.0
POINT_COUNT = 16
CIRCLE = [[0.0, 0.0, 0.0], [0.0, RADIUS, 0.0], [RADIUS, 0.0, 0.0]]
# Tape name and width in m, p. 341.
TAPES = (("YBCO", 4.05e-3), ("BSCCO", 3.05e-3))
PITCHES_MM = (75, 89, 90, 100, 103, 120, 130, 150, 200, 1000)


def main() -> None:
    """Print Eq. (7) and the strain of ``bforge`` for each tape and twist pitch."""
    grid = 2 * math.pi * np.arange(POINT_COUNT) / POINT_COUNT
    sys.stdout.write("tape     w(mm)  Lp(mm)  theta(rad/m)  Eq.(7)        bforge        rel.diff\n")
    for tape, width in TAPES:
        for pitch_mm in PITCHES_MM:
            theta = 2 * math.pi / (pitch_mm * 1e-3)
            rotation = theta * RADIUS * np.sin(grid)
            computed = float(bforge.tape_torsional_strain(CIRCLE, POINT_COUNT, rotation, width)[0])
            expected = width**2 * theta**2 / 12
            sys.stdout.write(
                f"{tape:6s}  {width * 1e3:5.2f}  {pitch_mm:6d}  {theta:11.4f}  "
                f"{expected:.6e}  {computed:.6e}  {computed / expected - 1:+.1e}\n"
            )


if __name__ == "__main__":
    main()
