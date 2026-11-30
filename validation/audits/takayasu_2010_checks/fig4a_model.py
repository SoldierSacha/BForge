"""Takayasu et al. (2010) Eqs. (5), (13), (15) for the BSCCO tape of Fig. 4a.

The sheet is ``validation/audits/takayasu_2010.md``. Run it from the repository root with the
system Python and NumPy alone::

    python3 -I validation/audits/takayasu_2010_checks/fig4a_model.py

Tape, p. 341: Bi-2223, width 3.05 mm. theta = 2 pi / Lp (the reading that reproduces
Fig. 3a, see ``fig3a_model.py``).
Eq. (15), p. 343, as printed:
    Ic/Io = exp(70 eps)                              eps < 0
    Ic/Io = exp{-(400-12.8) eps - 400 x 0.004}       0 < eps < 0.004
    Ic/Io = exp(400 eps)                             0.004 < eps
The text under it says the fit gives "5% degradation at 0.4% strain".
RECONSTRUCTED (an inference of this audit, not printed): the middle branch
exp(-12.8 eps), which gives exp(-0.0512) = 0.950 at 0.004, and the top branch
exp{-400 eps + (400 - 12.8) x 0.004}, continuous with it.
The green line of Fig. 4a, digitized off the embedded image with ``digitize_fig4a.py``, is
given for comparison. The line starts with a round cap: its first column is at 92 mm,
the centre of the cap near 99 mm.

It prints the printed Eq. (15) on either side of its joins, then, at each digitized pitch in
mm, the edge strain, the digitized Ic/Io and Ic/Io of the printed and the reconstructed
fit. It takes nothing from ``bforge``.
"""

import math
import sys
from collections.abc import Callable

import numpy as np

WIDTH = 3.05e-3  # m

DIGITIZED = [  # (pitch mm, Ic/Ico) of the green line, read by digitize_fig4a.py
    (92, 0.9515),
    (99, 0.9515),
    (128, 0.9706),
    (164, 0.9822),
    (200, 0.9883),
    (272, 0.9930),
    (344, 0.9962),
    (452, 0.9980),
    (561, 0.9984),
    (705, 1.0002),
    (849, 1.0002),
    (1004, 1.0002),
]


def printed(strain: np.ndarray) -> np.ndarray:
    """Return Ic/Io of Eq. (15) as printed at the dimensionless strain ``strain``."""
    return np.where(
        strain < 0,
        np.exp(70 * strain),
        np.where(
            strain < 0.004, np.exp(-(400 - 12.8) * strain - 400 * 0.004), np.exp(400 * strain)
        ),
    )


def reconstructed(strain: np.ndarray) -> np.ndarray:
    """Return Ic/Io of the reconstructed Eq. (15) at the dimensionless strain ``strain``."""
    return np.where(
        strain < 0,
        np.exp(70 * strain),
        np.where(
            strain < 0.004,
            np.exp(-12.8 * strain),
            np.exp(-400 * strain + (400 - 12.8) * 0.004),
        ),
    )


def ratio(fit: Callable[[np.ndarray], np.ndarray], pitch: float, count: int = 20000) -> float:
    """Return Ic/Io of Eq. (13) for the fit ``fit`` at the pitch ``pitch`` in m.

    The integral over the width is the midpoint rule of ``count`` points.
    """
    theta = 2 * math.pi / pitch
    x = (np.arange(count) + 0.5) / count * WIDTH - 0.5 * WIDTH
    return np.mean(fit(theta**2 / 2 * (x**2 - WIDTH**2 / 12)))


def main() -> None:
    """Print the joins of the printed fit and both fits against the digitized line."""
    sys.stdout.write(
        f"printed Eq. (15) at eps=0-: {printed(np.array(-1e-12)):.4f}, "
        f"0+: {printed(np.array(1e-12)):.4f}, 0.004-: {printed(np.array(0.004 - 1e-12)):.4f}, "
        f"0.004+: {printed(np.array(0.004 + 1e-12)):.4f}, 0.006: {printed(np.array(0.006)):.4f}\n"
    )
    sys.stdout.write(f"reconstructed at 0.004: {reconstructed(np.array(0.004)):.4f}\n")
    sys.stdout.write("Lp(mm)  edge strain  digitized  printed  reconstructed\n")
    for pitch_mm, read in DIGITIZED:
        pitch = pitch_mm * 1e-3
        edge = (2 * math.pi / pitch) ** 2 * WIDTH**2 / 12
        sys.stdout.write(
            f"{pitch_mm:5d}  {edge:.5f}  {read:.3f}  {ratio(printed, pitch):.4f}  "
            f"{ratio(reconstructed, pitch):.4f}\n"
        )


if __name__ == "__main__":
    main()
