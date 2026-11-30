"""F_b of Stott (2005) from Eqs. (2), (4) and (13)-(14), for ``stott_2005_xrel.md``.

The source is P. E. Stott, Plasma Phys. Control. Fusion 47, 1305 (2005), and the sheet is
``validation/audits/stott_2005_xrel.md`` (section "Checked against the source itself"). It is
plain Python with NumPy and SciPy and takes nothing from ``bforge``. Run it from the repository
root::

    uv run python validation/audits/stott_2005_xrel_checks/fb_check.py

It checks the coefficient and the units of Eq. (13) against Stott's F_b ~ 0.35 (p. 1313: pure
D:3He 70:30, 70 keV central, parabolic T, the factors of Table 1), with <sigma v> from the fits
of Bosch and Hale, Nucl. Fusion 32, 611 (1992), Table VII (p. 625). It prints <sigma v>,
n_D/n_e and Z_eff, then P_P of Eq. (2), P_b of Eq. (13) and F_b for xi_T = 0 and 1, and last
the change of Z_eff and of the bremsstrahlung of footnote 5 (p. 1314). Temperatures are in keV
and power densities in MW m^-3 at n_e = 1e20 m^-3, as the source prints them.
"""

import math
import sys

import numpy as np
from scipy.integrate import quad

# Table VII of Bosch and Hale (1992), p. 625: B_G in keV^0.5, m_r c^2 in keV, then C1 to C7.
BOSCH_HALE = {
    "DHe3": (
        68.7508,
        1124572.0,
        5.51036e-10,
        6.41918e-3,
        -2.02896e-3,
        -1.91080e-5,
        1.35776e-4,
        0.0,
        0.0,
    ),
    "DDp": (31.3970, 937814.0, 5.65718e-12, 3.41267e-3, 1.99167e-3, 0.0, 1.05060e-5, 0.0, 0.0),
    "DDn": (31.3970, 937814.0, 5.43360e-12, 5.85778e-3, 7.68222e-3, 0.0, -2.96400e-6, 0.0, 0.0),
}

T0 = 70.0  # Central temperature, in keV.
K_DHE, K_DD = 0.24, 0.31  # Table 1, parabolic, 70 keV.


def sigma_v_m3(reaction: str, t_kev: float) -> float:
    """Return the reactivity <sigma v> of the fit of Bosch and Hale (1992).

    Parameters
    ----------
    reaction : str
        Key of ``BOSCH_HALE``.
    t_kev : float
        Ion temperature, in keV.

    Returns
    -------
    float
        <sigma v>, in m^3/s.
    """
    b_g, mrc2, c1, c2, c3, c4, c5, c6, c7 = BOSCH_HALE[reaction]
    theta = t_kev / (
        1
        - t_kev * (c2 + t_kev * (c4 + t_kev * c6)) / (1 + t_kev * (c3 + t_kev * (c5 + t_kev * c7)))
    )
    xi = (b_g**2 / (4 * theta)) ** (1 / 3)
    return c1 * theta * math.sqrt(xi / (mrc2 * t_kev**3)) * math.exp(-3 * xi) * 1e-6


def x_rel(t_kev: float, z_eff: float, t_m: float = 511.0) -> float:
    """Return the relativistic factor X_rel of Eq. (14) as printed.

    Parameters
    ----------
    t_kev : float
        Electron temperature, in keV.
    z_eff : float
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


def kb_times_xrel_parabolic(t0: float, z_eff: float) -> float:
    """Return <n^2 T^0.5 X_rel(T(r))> / (n0^2 T0^0.5) for the parabolic profiles.

    The profiles are n = (1 - u)^0.5 and T = T0 (1 - u), with u = rho^2.

    Parameters
    ----------
    t0 : float
        Central temperature, in keV.
    z_eff : float
        Effective charge, dimensionless.

    Returns
    -------
    float
        K_b X_rel(T0), dimensionless.
    """
    return quad(
        lambda u: (1 - u) * np.sqrt(1 - u) * x_rel(t0 * (1 - u), z_eff),
        0,
        1,
        epsabs=1e-13,
        epsrel=1e-12,
    )[0]


def z_eff_of_mix(deuterium_fraction: float) -> float:
    """Return Z_eff of Eq. (4), without impurities, for a D fraction of the D-3He fuel."""
    he_over_d = (1 - deuterium_fraction) / deuterium_fraction
    d_over_e = 1 / (1 + 2 * he_over_d)
    return d_over_e * (1 + 4 * he_over_d)


def write_bremsstrahlung_fraction() -> None:
    """Print <sigma v>, n_D/n_e, Z_eff, P_P, P_b and F_b for D:3He 70:30 at 70 keV."""
    he_over_d = 0.30 / 0.70
    d_over_e = 1 / (1 + 2 * he_over_d)  # Eq. (4), no impurities
    z_eff = d_over_e * (1 + 4 * he_over_d)
    reactivity_dhe3 = sigma_v_m3("DHe3", T0)
    reactivity_dd = sigma_v_m3("DDp", T0) + sigma_v_m3("DDn", T0)
    sys.stdout.write(
        f"<sigma v>(70 keV): D-3He {reactivity_dhe3:.4e} m^3/s, "
        f"D-D (sum) {reactivity_dd:.4e} m^3/s\n"
    )
    sys.stdout.write(f"nD/ne = {d_over_e:.4f}, Zeff = {z_eff:.4f}\n")
    kb_xrel = kb_times_xrel_parabolic(T0, z_eff)
    # P_b of Eq. (13), reading A, in MW/m^3 at ne = 1e20 m^-3.
    p_b = 5.35e-3 * z_eff * math.sqrt(T0) * kb_xrel
    for xi_t in (0.0, 1.0):
        # P_P of Eq. (2), times 1.6e21.
        p_p = (
            d_over_e**2
            * (
                18.35 * he_over_d * reactivity_dhe3 * K_DHE
                + 0.25 * (4.85 + 3.5 * xi_t) * reactivity_dd * K_DD
            )
            * 1.6e21
        )
        sys.stdout.write(
            f"xi_T={xi_t:.0f}: P_P = {p_p:.4f} MW/m^3, P_b = {p_b:.4f} MW/m^3, "
            f"F_b = {p_b / p_p:.3f}, with x1.5: {1.5 * p_b / p_p:.3f}, without Xrel: "
            f"{p_b / kb_xrel * 0.4 / p_p:.3f}  (Stott: ~0.35)\n"
        )


def write_footnote_5() -> None:
    """Print Z_eff for D:3He 50:50 and 15:85, and the ratio of the bremsstrahlung."""
    sys.stdout.write(
        "\nFootnote 5: Zeff 50:50 -> 15:85, and the bremsstrahlung ratio at fixed ne, "
        "T0 = 70 keV:\n"
    )
    z_effs = [z_eff_of_mix(deuterium_fraction) for deuterium_fraction in (0.50, 0.15)]
    emission_ratio = (z_effs[1] * kb_times_xrel_parabolic(T0, z_effs[1])) / (
        z_effs[0] * kb_times_xrel_parabolic(T0, z_effs[0])
    )
    sys.stdout.write(
        f"  Zeff = {z_effs[0]:.3f} -> {z_effs[1]:.3f}; Zeff ratio {z_effs[1] / z_effs[0]:.4f};"
        f" Zeff*<..Xrel..> ratio {emission_ratio:.4f}\n"
    )


def main() -> None:
    """Print F_b and the check of footnote 5."""
    write_bremsstrahlung_fraction()
    write_footnote_5()


if __name__ == "__main__":
    main()
