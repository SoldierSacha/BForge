"""Printed equations of Sudo et al. (1990) against the paper's own numbers, for ``sudo_1990.md``.

The source is S. Sudo et al., Nucl. Fusion 30, 11 (1990), and the sheet is
``validation/audits/sudo_1990.md`` (section "Checked against the source itself"). It is plain
Python and takes nothing from ``bforge``. Run it from the repository root::

    uv run python validation/audits/sudo_1990_checks/sudo_1990_check.py

It prints, in six numbered parts, Eq. (25) rebuilt from Eqs. (16) and (17), Eq. (24) rebuilt
from Eqs. (10) and (17), the crossing of the two terms of Eq. (18), the abscissa of Fig. 7 for
Heliotron E, the example of p. 15, and the absorbed power and the field implied by the
abscissae of a point in Figs. 7 and 8. Units are those the paper prints: P in MW, B in T, a and
R in m, densities in 1e20 m^-3. The figure readings it quotes were taken from 600 dpi renders
of PDF pages 7 and 8 (journal pp. 16-17) with the tools beside this file; each is the value
read, not a printed number.
"""

import math
import sys

# Vacuum permeability in H/m, CODATA 2022 (DOI 10.1103/RevModPhys.97.025002).
MU_0 = 1.25663706127e-6
C17 = 0.25  # Eq. (17), p. 16
C18 = 0.35  # Eq. (18), second term, p. 17

# Table I, p. 12, minor and major radius in m. B is 1.9 or 0.94 T for Heliotron E (H-E) and
# 3.5 to 1 T for W7-A.
HELIOTRON_E = {"minor_radius": 0.2, "major_radius": 2.2}
W7_A = {"minor_radius": 0.1, "major_radius": 2.0}

# Each point moved between Fig. 7 and Fig. 8: label, abscissa in Fig. 7, abscissa in Fig. 8
# (both in 1e20 m^-3) and device.
MOVED_POINTS = (
    ("W7A NBI y=0.69", 1.98, 1.30, W7_A),
    ("W7A NBI y=0.59", 2.10, 1.42, W7_A),
    ("H-E ECH y=0.35", 0.765, 0.483, HELIOTRON_E),
    ("H-E NBI y=0.40-0.56", 0.676, 0.544, HELIOTRON_E),
    ("H-E ECH y=0.03", 0.68, 0.38, HELIOTRON_E),
    ("H-E ECH y=0.03", 0.202, 0.051, HELIOTRON_E),
)


def eq17_density_limit(
    absorbed_power: float,
    magnetic_field_strength: float,
    minor_radius: float,
    major_radius: float,
    coefficient: float = C17,
) -> float:
    """Return n_c^S of Eq. (17), c (P B / a^2 R)^0.5.

    Parameters
    ----------
    absorbed_power : float
        Absorbed power P, in MW.
    magnetic_field_strength : float
        Field B on the plasma axis, in T.
    minor_radius : float
        Average minor radius a, in m.
    major_radius : float
        Major radius R, in m.
    coefficient : float, optional
        Coefficient c, 0.25 as printed.

    Returns
    -------
    float
        n_c^S, in 1e20 m^-3.
    """
    return coefficient * math.sqrt(
        absorbed_power * magnetic_field_strength / (minor_radius**2 * major_radius)
    )


def eq18_second_term(
    absorbed_power: float,
    magnetic_field_strength: float,
    minor_radius: float,
    major_radius: float,
    coefficient: float = C18,
) -> float:
    """Return the second term of Eq. (18), c P B^0.5 / (a R).

    Parameters
    ----------
    absorbed_power : float
        Absorbed power P, in MW.
    magnetic_field_strength : float
        Field B on the plasma axis, in T.
    minor_radius : float
        Average minor radius a, in m.
    major_radius : float
        Major radius R, in m.
    coefficient : float, optional
        Coefficient c, 0.35 as printed.

    Returns
    -------
    float
        The second term, in 1e20 m^-3.
    """
    return (
        coefficient
        * absorbed_power
        * math.sqrt(magnetic_field_strength)
        / (minor_radius * major_radius)
    )


def implied_power_and_field(
    abscissa_17: float, abscissa_18: float, minor_radius: float, major_radius: float
) -> tuple[float, float]:
    """Return P and B implied by a point's abscissae in Figs. 7 and 8, with the printed constants.

    Parameters
    ----------
    abscissa_17 : float
        Abscissa of the point in Fig. 7, Eq. (17), in 1e20 m^-3.
    abscissa_18 : float
        Abscissa of the point in Fig. 8, the second term of Eq. (18), in 1e20 m^-3.
    minor_radius : float
        Average minor radius a, in m.
    major_radius : float
        Major radius R, in m.

    Returns
    -------
    tuple[float, float]
        Absorbed power P, in MW, and field B, in T.
    """
    absorbed_power = major_radius * (abscissa_18 * C17 / (C18 * abscissa_17)) ** 2
    magnetic_field_strength = (
        (abscissa_17 / C17) ** 2 * minor_radius**2 * major_radius / absorbed_power
    )
    return absorbed_power, magnetic_field_strength


def write_eq25() -> None:
    """Print part 1, Eq. (25) from Eqs. (16) and (17)."""
    sys.stdout.write(
        "1. Eq. (25) from Eqs. (16) and (17): (n tau T) = 3.1e-2 P^-0.16 n^1.4 B^1.7 a^2.0 R^0.5"
        " with n = n_c^S\n"
    )
    prefactor = 3.1e-2 * C17**1.4
    sys.stdout.write(f"   prefactor 3.1e-2 * 0.25^1.4 = {prefactor:.4e} (printed 4.5e-3)\n")
    sys.stdout.write(
        f"   exponents P {-0.16 + 0.7:.2f} B {1.7 + 0.7:.2f} a {2.0 - 1.4:.2f} "
        f"R {0.5 - 0.7:.2f} (printed 0.54, 2.4, 0.60, -0.20)\n"
    )
    for coefficient in (0.20, 0.30):
        sys.stdout.write(f"   with c = {coefficient}: {3.1e-2 * coefficient**1.4:.2e}\n")
    lowest = (4.45e-3 / 3.15e-2) ** (1 / 1.4)
    highest = (4.55e-3 / 3.05e-2) ** (1 / 1.4)
    sys.stdout.write(
        f"   c allowed by the rounding of 4.5e-3 and 3.1e-2: {lowest:.4f} to {highest:.4f}\n"
    )


def write_eq24() -> None:
    """Print part 2, Eq. (24) from Eqs. (10) and (17), on assumptions the paper does not state."""
    sys.stdout.write(
        "2. Eq. (24) from Eq. (10) and Eq. (17); the paper states none of the assumptions\n"
    )
    sys.stdout.write(
        "   W = P tau_E (MJ), W = 1.5 <p> V, V = 2 pi^2 R a^2, beta = 2 mu0 <p> / B^2\n"
    )
    for label, confinement_prefactor in (
        ("e^-1.8 (Eq. 10)", math.exp(-1.8)),
        ("0.17 (abstract)", 0.17),
    ):
        beta_prefactor = (
            100 * 2 * MU_0 * (2e6 / 3) / (2 * math.pi**2) * confinement_prefactor * C17**0.69
        )
        sys.stdout.write(
            f"   tau prefactor {label}: beta_c prefactor {beta_prefactor:.3f} % (printed 0.55)\n"
        )
    sys.stdout.write(
        f"   exponents P {-0.58 + 0.69 * 0.5 + 1:.3f} B {0.84 + 0.69 * 0.5 - 2:.3f} "
        f"a {2.0 - 0.69 - 2:.2f} R {0.75 - 0.69 * 0.5 - 1:.3f} "
        "(printed 0.77, -0.82, -0.69, -0.60)\n"
    )


def write_eq18_crossing() -> None:
    """Print part 3, the P/R at which the two terms of Eq. (18) are equal."""
    sys.stdout.write("3. Eq. (18): the two terms are equal where P/R = (0.25/0.35)^2\n")
    sys.stdout.write(f"   (0.25/0.35)^2 = {(C17 / C18) ** 2:.4f} MW/m (printed 0.51)\n")


def write_fig7_abscissa() -> None:
    """Print part 4, the abscissa of Fig. 7 for Heliotron E at 1.9 T, and the readings."""
    sys.stdout.write("4. Fig. 7 abscissa at H-E, B = 1.9 T (Fig. 6 prints 1.9 T)\n")
    for absorbed_power in (0.03, 2.3, 3.5):
        density_limit = eq17_density_limit(absorbed_power, 1.9, **HELIOTRON_E)
        sys.stdout.write(f"   P = {absorbed_power} MW: n_c^S = {density_limit:.3f}\n")
    sys.stdout.write(
        "   read: leftmost H-E ECH column x = 0.20; rightmost H-E NBI column x = 1.77, "
        "top point (1.78, 1.77)\n"
    )
    implied_power = (
        (1.78 / C17) ** 2 * HELIOTRON_E["minor_radius"] ** 2 * HELIOTRON_E["major_radius"] / 1.9
    )
    sys.stdout.write(
        "   read: Fig. 6 density plateau 1.66 to 1.82, P absorbed implied by n = 1.78 at 1.9 T: "
        f"{implied_power:.2f} MW\n"
    )


def write_text_example() -> None:
    """Print part 5, the example of p. 15 and the power of Fig. 4b against Eqs. (17) and (18)."""
    sys.stdout.write(
        "5. Text example, p. 15: H-E ECH 0.64 MW, 1.9 T, highest density at finite Te 0.35\n"
    )
    limit_17 = eq17_density_limit(0.64, 1.9, **HELIOTRON_E)
    limit_18 = eq18_second_term(0.64, 1.9, **HELIOTRON_E)
    sys.stdout.write(f"   Eq. (17): {limit_17:.3f}, ratio {0.35 / limit_17:.2f}\n")
    sys.stdout.write(f"   Eq. (18) second term: {limit_18:.3f}, ratio {0.35 / limit_18:.2f}\n")
    sys.stdout.write(
        f"   Fig. 4b, 0.32 MW: Eq. (17) {eq17_density_limit(0.32, 1.9, **HELIOTRON_E):.3f}, "
        f"Eq. (18) second term {eq18_second_term(0.32, 1.9, **HELIOTRON_E):.3f}\n"
    )


def write_moved_points() -> None:
    """Print part 6, P and B implied by the points that move between Figs. 7 and 8."""
    sys.stdout.write(
        "6. Points moved between Fig. 7 (x17) and Fig. 8 (x18), same ordinate; P and B implied\n"
    )
    for name, abscissa_17, abscissa_18, device in MOVED_POINTS:
        absorbed_power, magnetic_field_strength = implied_power_and_field(
            abscissa_17, abscissa_18, device["minor_radius"], device["major_radius"]
        )
        sys.stdout.write(
            f"   {name}: P = {absorbed_power:.3f} MW, B = {magnetic_field_strength:.2f} T\n"
        )
    sys.stdout.write(
        "   H-E NBI points (P/R >= 0.51) keep their abscissa: 1.77 -> 1.81, 1.34 -> 1.32, "
        "1.37 -> 1.37, 1.70 -> 1.72\n"
    )


def main() -> None:
    """Print the six parts of the check."""
    write_eq25()
    write_eq24()
    write_eq18_crossing()
    write_fig7_abscissa()
    write_text_example()
    write_moved_points()


if __name__ == "__main__":
    main()
