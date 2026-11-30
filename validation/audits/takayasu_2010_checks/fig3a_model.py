"""Takayasu et al. (2010) Eqs. (5), (13), (14) for the YBCO tape of Fig. 3a.

The sheet is ``validation/audits/takayasu_2010.md``. Run it from the repository root with the
system Python and NumPy alone::

    python3 -I validation/audits/takayasu_2010_checks/fig3a_model.py

Eq. (5), p. 339:  eps_x = theta**2 / 2 * (x**2 - w**2 / 12), theta = phi / L
                  (twist angle per unit length, Eq. (2), p. 338).
Eq. (13), p. 340: Ic = ts * integral_{-w/2}^{w/2} jc(x) dx, jc = Ic(eps) / (ts w),
                  so Ic/Io = (1/w) * integral of the Eq. (14) ratio.
Eq. (14), p. 342: polynomial in eps_x for SuperPower YBCO.
Tape, p. 341: SCS4050, width 4.05 mm.

The source does not print how the twist pitch Lp of Fig. 3a gives theta. Two readings
are evaluated: theta = 2 pi / Lp (one full turn per pitch) and theta = pi / Lp.
Integration: Gauss-Legendre of order 40, as the source says it used (p. 342), checked
against a 20000-point midpoint rule. It prints Eq. (14) at selected strains, the checks of
Eqs. (4), (5), (7) and (8) against each other, the edge strain and Ic/Io at each pitch in mm
for both readings, and the pitch at which each reading crosses given levels of Ic/Io. It
takes nothing from ``bforge``.
"""

import math
import sys

import numpy as np

WIDTH = 4.05e-3  # m, p. 341
COEFFICIENTS = [  # Eq. (14), highest power first, then the constant 1
    0.057713e12,
    -0.03979215e10,
    -0.2090279e8,
    0.02385557e6,
    -0.1668065e4,
    -0.003662115e2,
    1.0,
]
STRAINS = (-0.006, -0.004, -0.003, -0.002, -0.001, 0.0, 0.002, 0.004, 0.005, 0.006, 0.008, 0.01)
PITCHES_MM = (
    60,
    70,
    75,
    76,
    80,
    85,
    89,
    90,
    100,
    102,
    110,
    120,
    128,
    130,
    150,
    200,
    300,
    500,
    1000,
)
LEVELS = (0.96, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999)


def ratio_of_strain(strain: float | np.ndarray) -> float | np.ndarray:
    """Return Ic/Io of Eq. (14) at the dimensionless strain ``strain``."""
    return np.polyval(COEFFICIENTS, strain)


def strain(x: float | np.ndarray, theta: float, width: float) -> float | np.ndarray:
    """Return eps_x of Eq. (5) at ``x`` in m, for ``theta`` in rad/m and ``width`` in m."""
    return theta**2 / 2.0 * (x**2 - width**2 / 12.0)


def critical_current_ratio(theta: float, width: float, order: int = 40) -> float:
    """Return Ic/Io of Eq. (13) by Gauss-Legendre quadrature of order ``order``."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = 0.5 * width * nodes
    return 0.5 * np.sum(weights * ratio_of_strain(strain(x, theta, width)))


def critical_current_ratio_midpoint(theta: float, width: float, count: int = 20000) -> float:
    """Return Ic/Io of Eq. (13) by the midpoint rule of ``count`` points."""
    x = (np.arange(count) + 0.5) / count * width - 0.5 * width
    return np.mean(ratio_of_strain(strain(x, theta, width)))


def print_self_consistency() -> None:
    """Print Eq. (14) at selected strains and Eqs. (4), (5), (7), (8) against each other."""
    sys.stdout.write("Eq. (14) at selected strains:\n")
    for eps in STRAINS:
        sys.stdout.write(f"  eps={eps:+.4f}: Ic/Io={ratio_of_strain(eps):.5f}\n")
    # The mean of Eq. (5) over the width is zero.
    theta = 2 * math.pi / 0.1
    x = (np.arange(200000) + 0.5) / 200000 * WIDTH - 0.5 * WIDTH
    mean_strain = np.mean(strain(x, theta, WIDTH))
    sys.stdout.write(
        f"mean of Eq. (5) over the width (theta={theta:.3f} rad/m): {mean_strain:.3e}\n"
    )
    sys.stdout.write(
        f"Eq. (5) at x=w/2: {strain(WIDTH / 2, theta, WIDTH):.6e}, "
        f"Eq. (7) w^2 theta^2/12: {WIDTH**2 * theta**2 / 12:.6e}\n"
    )
    sys.stdout.write(
        f"Eq. (5) at x=0: {strain(0.0, theta, WIDTH):.6e}, "
        f"Eq. (8) -w^2 theta^2/24: {-(WIDTH**2) * theta**2 / 24:.6e}\n"
    )
    sys.stdout.write(
        f"Eq. (2) mean over width theta^2 w^2/24: {theta**2 * WIDTH**2 / 24:.6e}"
        f" vs -Eq. (4): {theta**2 * WIDTH**2 / 24:.6e}\n"
    )
    sys.stdout.write(
        f"zero of Eq. (5): x = w/(2 sqrt 3) = {WIDTH / (2 * math.sqrt(3)) * 1e3:.4f} mm\n"
    )


def print_pitches() -> None:
    """Print the edge strain and Ic/Io at each pitch for both readings of theta."""
    sys.stdout.write(
        "Lp(mm)  theta=2pi/Lp: edge strain, Ic/Io(GL40), Ic/Io(mid) | "
        "theta=pi/Lp: edge strain, Ic/Io\n"
    )
    for pitch_mm in PITCHES_MM:
        pitch = pitch_mm * 1e-3
        full = 2 * math.pi / pitch
        half = math.pi / pitch
        sys.stdout.write(
            f"{pitch_mm:5d}  {WIDTH**2 * full**2 / 12:.5f} "
            f"{critical_current_ratio(full, WIDTH):.5f} "
            f"{critical_current_ratio_midpoint(full, WIDTH):.5f} | "
            f"{WIDTH**2 * half**2 / 12:.5f} {critical_current_ratio(half, WIDTH):.5f}\n"
        )


def crossing_pitch(level: float, turns: float) -> float:
    """Return the pitch, in m, at which Ic/Io with theta = ``turns`` / Lp crosses ``level``.

    It bisects 80 times between 0.02 m and 1 m.
    """
    low, high = 0.02, 1.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        if critical_current_ratio(turns / middle, WIDTH) < level:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def main() -> None:
    """Print the checks of the equations, the table of pitches and the crossings."""
    print_self_consistency()
    sys.stdout.write("\n")
    print_pitches()
    sys.stdout.write("\n")
    for level in LEVELS:
        for label, turns in (("2pi/Lp", 2 * math.pi), ("pi/Lp", math.pi)):
            sys.stdout.write(
                f"Ic/Io={level}: theta={label} crosses at "
                f"Lp={crossing_pitch(level, turns) * 1e3:.1f} mm\n"
            )


if __name__ == "__main__":
    main()
