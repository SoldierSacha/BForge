"""Variants of the check of Stott (2005), Table 1, for ``stott_2005_xrel.md``.

The source is P. E. Stott, Plasma Phys. Control. Fusion 47, 1305 (2005), and the sheet is
``validation/audits/stott_2005_xrel.md`` (sections "Checked against the source itself" and
"What the quantity is"). It is plain Python with NumPy and SciPy and takes nothing from
``bforge``. Run it from the repository root::

    uv run python validation/audits/stott_2005_xrel_checks/table1_variants.py

It prints K_b (reading A of ``table1_kb.py``), K_T and K_beta under the area weighting
2 rho d rho and the chord weighting d rho, for the parabolic profile and for the advanced
tokamak profile with T_edge = 2 keV and T_edge = 0, then K_n. It then compares
T_m = 511 keV of Eq. (14) with m_e c^2 from ``scipy.constants``, whose CODATA edition depends
on the SciPy version. Temperatures are in keV, as the source prints them.
"""

import sys
from collections.abc import Callable
from functools import partial

import numpy as np
import scipy
from scipy.constants import physical_constants
from scipy.integrate import quad

ALPHA_N = 0.5

# Name, gamma_T, alpha_T and T_edge in keV of each temperature profile.
CASES = [
    ("parabolic", 2, 1, 0.0),
    ("adv. tok., T_edge=2", 5, 8, 2.0),
    ("adv. tok., T_edge=0", 5, 8, 0.0),
]


def x_rel(t_kev: float, z_eff: float = 2.0, t_m: float = 511.0) -> float:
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


def temperature(rho: float, t0: float, gamma: float, alpha: float, t_edge: float) -> float:
    """Return the temperature profile T(r) of p. 1310.

    Parameters
    ----------
    rho : float
        Normalised minor radius r/a, dimensionless.
    t0 : float
        Central temperature, in keV.
    gamma : float
        Exponent gamma_T, dimensionless.
    alpha : float
        Exponent alpha_T, dimensionless.
    t_edge : float
        Edge temperature, in keV.

    Returns
    -------
    float
        Temperature at rho, in keV.
    """
    return t_edge + (t0 - t_edge) * (1 - rho**gamma) ** alpha


def pressure(rho: float, t0: float, gamma: float, alpha: float, t_edge: float) -> float:
    """Return n T at rho, per n0, in keV, with the arguments of ``temperature``."""
    return (1 - rho**2) ** ALPHA_N * temperature(rho, t0, gamma, alpha, t_edge)


def density(rho: float) -> float:
    """Return the density profile n(r)/n of p. 1310, dimensionless, at rho."""
    return (1 - rho**2) ** ALPHA_N


def area_weight(rho: float) -> float:
    """Return the weight 2 rho of an average over the cross-section."""
    return 2 * rho


def chord_weight(_rho: float) -> float:
    """Return the weight 1 of an average along a chord, whatever rho."""
    return 1.0


WEIGHTS = {"area": area_weight, "chord": chord_weight}


def average(integrand: Callable[[float], float], weight: str) -> float:
    """Return the average of a function of rho on [0, 1] under a weighting.

    Parameters
    ----------
    integrand : callable
        Function of rho.
    weight : str
        ``"area"`` for 2 rho d rho, ``"chord"`` for d rho.

    Returns
    -------
    float
        The average, in the unit of ``integrand``.
    """
    weight_function = WEIGHTS[weight]
    return quad(
        lambda rho: weight_function(rho) * integrand(rho),
        0,
        1,
        epsabs=1e-13,
        epsrel=1e-12,
        limit=200,
    )[0]


def kb_reading_a(
    t0: float, gamma: float, alpha: float, t_edge: float, weight: str, t_m: float = 511.0
) -> float:
    """Return K_b normalised by n0^2 T0^0.5 X_rel(T0), reading A of ``table1_kb.py``.

    Parameters
    ----------
    t0 : float
        Central temperature, in keV.
    gamma : float
        Exponent gamma_T, dimensionless.
    alpha : float
        Exponent alpha_T, dimensionless.
    t_edge : float
        Edge temperature, in keV.
    weight : str
        ``"area"`` or ``"chord"``, as for ``average``.
    t_m : float, optional
        Electron rest energy T_m of Eq. (14), in keV.

    Returns
    -------
    float
        K_b, dimensionless.
    """

    def emission(rho: float) -> float:
        t_local = temperature(rho, t0, gamma, alpha, t_edge)
        return (1 - rho**2) ** (2 * ALPHA_N) * np.sqrt(t_local) * x_rel(t_local, t_m=t_m)

    return average(emission, weight) / (np.sqrt(t0) * x_rel(t0, t_m=t_m))


def write_weightings() -> None:
    """Print K_b, K_T and K_beta of each profile under each weighting, then K_n."""
    sys.stdout.write(
        "Kb (reading A), KT, Kbeta under each weighting; Table: Kb 0.37/0.36 para, 0.33/0.32 AT;"
        " KT 0.5 / 0.37; Kbeta 0.4 / 0.33\n"
    )
    for weight in ("area", "chord"):
        for name, gamma, alpha, t_edge in CASES:
            cells = []
            for t0 in (70.0, 100.0):
                shape = {"t0": t0, "gamma": gamma, "alpha": alpha, "t_edge": t_edge}
                kb = kb_reading_a(t0, gamma, alpha, t_edge, weight)
                kt = average(partial(temperature, **shape), weight) / t0
                kbeta = average(partial(pressure, **shape), weight) / t0
                cells.append(f"T0={t0:.0f}: Kb={kb:.4f} KT={kt:.4f} Kbeta={kbeta:.4f}")
            sys.stdout.write(f"  {weight:5s} {name:21s} " + " | ".join(cells) + "\n")
    sys.stdout.write(
        f"  Kn: area {average(density, 'area')}  chord {average(density, 'chord')}  (Table 0.65)\n"
    )


def write_electron_rest_energy() -> None:
    """Print m_e c^2 of SciPy against 511 keV, and X_rel and K_b under each."""
    mec2_kev = physical_constants["electron mass energy equivalent in MeV"][0] * 1e3
    sys.stdout.write(
        f"\nm_e c^2 from scipy {scipy.__version__} physical_constants: {mec2_kev:.8f} keV;"
        f" 511/m_e c^2 - 1 = {511.0 / mec2_kev - 1:.3e}\n"
    )
    for t0 in (70.0, 100.0):
        sys.stdout.write(
            f"  Xrel({t0:.0f} keV, Zeff=2): T_m=511 {x_rel(t0):.8f}"
            f"  T_m=m_e c^2 {x_rel(t0, t_m=mec2_kev):.8f}"
            f"  Kb para {kb_reading_a(t0, 2, 1, 0.0, 'area'):.6f} vs "
            f"{kb_reading_a(t0, 2, 1, 0.0, 'area', t_m=mec2_kev):.6f}\n"
        )


def main() -> None:
    """Print the weightings and the electron rest energy variants."""
    write_weightings()
    write_electron_rest_energy()


if __name__ == "__main__":
    main()
