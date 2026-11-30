"""Profile factors of Stott (2005), Table 1, against Eqs. (13)-(14), for ``stott_2005_xrel.md``.

The source is P. E. Stott, Plasma Phys. Control. Fusion 47, 1305 (2005), and the sheet is
``validation/audits/stott_2005_xrel.md`` (section "Checked against the source itself"). It is
plain Python with NumPy and SciPy and takes nothing from ``bforge``. Run it from the repository
root::

    uv run python validation/audits/stott_2005_xrel_checks/table1_kb.py

It uses the profiles printed on p. 1310, n(r) = n [1 - (r/a)^2]^alpha_n and
T(r) = T_edge + (T - T_edge) [1 - (r/a)^gamma_T]^alpha_T, with alpha_n = 0.5. The parabolic
profile has gamma_T = 2, alpha_T = 1 and T_edge = 0; the advanced tokamak profile has
gamma_T = 5, alpha_T = 8 and T_edge = 2 keV. Averages over the poloidal cross-section use the
area element 2 rho d rho, written du with u = rho^2. It prints K_n, K_L, K_T and K_beta, then
four readings of K_b of Eq. (13) against Table 1, the increase of the bremsstrahlung by X_rel
of Eq. (14) for Z_eff from 1 to 3, X_rel at a uniform temperature, and X_rel as Z_eff goes to
zero. Temperatures are in keV, as the source prints them.
"""

import sys
from collections.abc import Callable

import numpy as np
from scipy.integrate import quad

T_M = 511.0  # keV, as printed under Eq. (14)
Z_EFF = 2.0  # Table 1 row "Bremsstrahlung (Zeff = 2)"
ALPHA_N = 0.5

PROFILES = {
    "parabolic": {"gamma": 2.0, "alpha": 1.0, "t_edge": 0.0},
    "advanced tokamak": {"gamma": 5.0, "alpha": 8.0, "t_edge": 2.0},
}
TABLE_KB = {
    ("parabolic", 70): 0.37,
    ("parabolic", 100): 0.36,
    ("advanced tokamak", 70): 0.33,
    ("advanced tokamak", 100): 0.32,
}
TABLE_KT = {"parabolic": 0.5, "advanced tokamak": 0.37}
TABLE_KBETA = {"parabolic": 0.4, "advanced tokamak": 0.33}


def x_rel(t_kev: float, z_eff: float = Z_EFF, t_m: float = T_M) -> float:
    """Return the relativistic factor X_rel of Eq. (14) as printed.

    Parameters
    ----------
    t_kev : float
        Electron temperature, in keV.
    z_eff : float, optional
        Effective charge, dimensionless.
    t_m : float, optional
        Electron rest energy T_m of Eq. (14), in keV.

    Returns
    -------
    float
        X_rel, dimensionless.
    """
    ratio = t_kev / t_m
    return (1 + 2 * ratio) * (1 + (2 / z_eff) * (1 - (1 + ratio) ** -1))


def density(rho_squared: float) -> float:
    """Return the density profile n(r)/n of p. 1310, dimensionless, at u = rho^2."""
    return (1 - rho_squared) ** ALPHA_N


def temperature(rho_squared: float, t0: float, profile: str) -> float:
    """Return the temperature profile T(r) of p. 1310.

    Parameters
    ----------
    rho_squared : float
        Square u = rho^2 of the normalised minor radius, dimensionless.
    t0 : float
        Central temperature, in keV.
    profile : str
        Key of ``PROFILES``.

    Returns
    -------
    float
        Temperature at u, in keV.
    """
    shape = PROFILES[profile]
    return (
        shape["t_edge"]
        + (t0 - shape["t_edge"]) * (1 - rho_squared ** (shape["gamma"] / 2)) ** shape["alpha"]
    )


def emission(rho_squared: float, t0: float, profile: str, z_eff: float = Z_EFF) -> float:
    """Return n^2 T^0.5 X_rel(T(r)) at u = rho^2, per n0^2, in keV^0.5."""
    return (
        density(rho_squared) ** 2
        * np.sqrt(temperature(rho_squared, t0, profile))
        * x_rel(temperature(rho_squared, t0, profile), z_eff=z_eff)
    )


def classical_emission(rho_squared: float, t0: float, profile: str) -> float:
    """Return n^2 T^0.5 at u = rho^2, per n0^2, in keV^0.5."""
    return density(rho_squared) ** 2 * np.sqrt(temperature(rho_squared, t0, profile))


def pressure(rho_squared: float, t0: float, profile: str) -> float:
    """Return n T at u = rho^2, per n0, in keV."""
    return density(rho_squared) * temperature(rho_squared, t0, profile)


def area_average(integrand: Callable[..., float], *arguments: object) -> float:
    """Return the average over the cross-section, with weight 2 rho d rho = du on [0, 1].

    Parameters
    ----------
    integrand : callable
        Function of u = rho^2 and of ``arguments``.
    *arguments : object
        Further arguments of ``integrand``.

    Returns
    -------
    float
        The average, in the unit of ``integrand``.
    """
    return quad(integrand, 0.0, 1.0, args=arguments, epsabs=1e-13, epsrel=1e-12, limit=200)[0]


def line_average(integrand: Callable[[float], float]) -> float:
    """Return the average along a chord, with weight d rho, of a function of u = rho^2."""
    return quad(lambda rho: integrand(rho**2), 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=200)[0]


def write_profile_factors() -> None:
    """Print K_n, K_L, K_T and K_beta against Table 1."""
    sys.stdout.write(
        f"Kn (Table 1: 0.65): area-weighted {round(area_average(density), 5)}"
        f"  line-weighted {round(line_average(density), 5)}\n"
    )
    sys.stdout.write(f"KL (Table 1: 0.8):  line average {round(line_average(density), 5)}\n")
    for profile in PROFILES:
        for t0 in (70.0, 100.0):
            kt = area_average(temperature, t0, profile) / t0
            kbeta = area_average(pressure, t0, profile) / t0
            sys.stdout.write(
                f"{profile:17s} T0={t0:5.0f}: KT={kt:.4f} (Table {TABLE_KT[profile]}), "
                f"Kbeta={kbeta:.4f} (Table {TABLE_KBETA[profile]})\n"
            )


def write_kb_readings() -> None:
    """Print the four readings A to D of K_b of Eq. (13) against Table 1."""
    sys.stdout.write("\nKb readings (Zeff = 2):\n")
    sys.stdout.write(
        "  A = <n^2 T^.5 Xrel(T(r))> / (n0^2 T0^.5 Xrel(T0))   "
        "[Xrel(T0) in Eq. 13, no double count]\n"
    )
    sys.stdout.write(
        "  B = <n^2 T^.5 Xrel(T(r))> / (n0^2 T0^.5)            [Xrel counted twice in Eq. 13]\n"
    )
    sys.stdout.write("  C = <n^2 T^.5> / (n0^2 T0^.5)                       [no Xrel in Kb]\n")
    sys.stdout.write(
        "  D = <n^2 T^.5 Xrel(T(r))> / (n0^2 T0^.5 Xrel(<T>))  "
        "[normalised by Xrel at volume-average T]\n"
    )
    for (profile, t0), table in TABLE_KB.items():
        emission_average = area_average(emission, t0, profile) / np.sqrt(t0)
        classical_average = area_average(classical_emission, t0, profile) / np.sqrt(t0)
        t_average = area_average(temperature, t0, profile)
        kb_a = emission_average / x_rel(t0)
        kb_b = emission_average
        kb_c = classical_average
        kb_d = emission_average / x_rel(t_average)
        sys.stdout.write(
            f"  {profile:17s} T0={t0:3.0f}: Table {table:.2f} | A {kb_a:.4f}  B {kb_b:.4f}  "
            f"C {kb_c:.4f}  D {kb_d:.4f} | Xrel(T0)={x_rel(t0):.4f} <T>={t_average:.2f} keV\n"
        )


def write_xrel_increase() -> None:
    """Print <n^2 T^.5 X_rel> / <n^2 T^.5> - 1 for each Z_eff, profile and central temperature."""
    sys.stdout.write(
        "\nIncrease of the volume-average loss by Xrel, <n^2 T^.5 Xrel>/<n^2 T^.5>, by Zeff:\n"
    )
    for z_eff in (1.0, 1.5, 2.0, 3.0):
        cells = []
        for profile in PROFILES:
            for t0 in (50.0, 70.0, 100.0):
                with_xrel = area_average(emission, t0, profile, z_eff)
                without_xrel = area_average(classical_emission, t0, profile)
                cells.append(f"{profile[:4]} {t0:3.0f}: {with_xrel / without_xrel - 1:+.3f}")
        sys.stdout.write(f"  Zeff={z_eff}: " + "  ".join(cells) + "\n")


def write_xrel_limits() -> None:
    """Print X_rel at a uniform temperature, and X_rel and Z_eff X_rel as Z_eff goes to zero."""
    sys.stdout.write("\n")
    for t_kev in (35.0, 50.0, 70.0, 100.0):
        sys.stdout.write(
            f"Xrel at a uniform T={t_kev:5.1f} keV: Zeff=1 {x_rel(t_kev, 1.0):.4f}  "
            f"Zeff=2 {x_rel(t_kev, 2.0):.4f}\n"
        )
    sys.stdout.write("\nZeff -> 0: Zeff*Xrel stays finite; Xrel itself diverges as 1/Zeff:\n")
    for z_eff in (1e-1, 1e-3, 1e-6):
        sys.stdout.write(
            f"  Zeff={z_eff:g}: Xrel(70 keV)={x_rel(70.0, z_eff):.6g}  "
            f"Zeff*Xrel={z_eff * x_rel(70.0, z_eff):.6g}\n"
        )
    ratio = 70.0 / T_M
    sys.stdout.write(
        f"  limit 2 (1 + 2t) t / (1 + t), t = 70/511: {2 * (1 + 2 * ratio) * ratio / (1 + ratio)}\n"
    )


def main() -> None:
    """Print the profile factors, the readings of K_b and the behaviour of X_rel."""
    write_profile_factors()
    write_kb_readings()
    write_xrel_increase()
    write_xrel_limits()


if __name__ == "__main__":
    main()
