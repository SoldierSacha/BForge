"""Sudo 1990 beta limit re-derived from its tau_E and n_c scalings, for ``iss04_sudo.md``.

Abstract, as printed (IOP abstract images)::

    tau_E^S (s)        = 0.17 P^-0.58 n^0.69 B^0.84 a^2.0 R^0.75
    n_c^S (1e20 m^-3)  = 0.25 P^0.5 B^0.5 a^-1 R^-0.5
    beta_c^S (%)       = 0.55 P^0.77 B^-0.82 a^-0.69 R^-0.60

Assumed here, not stated in the abstract: W = P tau_E, W = 1.5 <p> V, V = 2 pi^2 R a^2,
beta = 2 mu_0 <p> / B^2, P in MW. It is plain Python and takes nothing from ``bforge``.
Run it from the repository root::

    uv run python validation/audits/iss04_sudo_checks/sudo_beta_check.py

It prints the derived prefactor and exponents of beta_c^S beside the printed ones, the
range of the n_c prefactor that the two printed digits of the beta prefactor allow, and
the beta prefactor for three trial n_c prefactors. ``validation/audits/iss04_sudo.md``
reports what it prints.
"""

import math
import sys

# The vacuum permeability of 1990, in H/m.
MU_0_1990 = 4e-7 * math.pi

# Prefactor "c" and exponents of the abstract's scalings, and of its beta limit.
TAU = {"c": 0.17, "P": -0.58, "n": 0.69, "B": 0.84, "a": 2.0, "R": 0.75}
DENSITY_LIMIT = {"c": 0.25, "P": 0.5, "B": 0.5, "a": -1.0, "R": -0.5}
BETA_PRINTED = {"c": 0.55, "P": 0.77, "B": -0.82, "a": -0.69, "R": -0.60}

# Exponents of P, B, a and R in beta proportional to P tau / (R a^2 B^2).
GEOMETRIC_EXPONENTS = {"P": 1.0, "B": -2.0, "a": -2.0, "R": -1.0}

# Beta in % per MW s / (m^3 T^2): 100 * 2 mu_0 * 1e6 / (1.5 * 2 pi^2).
GEOMETRY_FACTOR = 100.0 * 2.0 * MU_0_1990 * 1e6 / (1.5 * 2.0 * math.pi**2)

# Ends of the range that the two printed digits of the beta prefactor 0.55 allow.
BETA_PREFACTOR_RANGE = (0.545, 0.555)

# Trial prefactors of n_c, in 1e20 m^-3.
TRIAL_DENSITY_PREFACTORS = (0.20, 0.25, 0.30)


def derived_beta_limit() -> dict[str, float]:
    """Return the prefactor and exponents of beta_c^S with n = n_c^S put into tau_E^S.

    Returns
    -------
    dict[str, float]
        The prefactor "c", in %, and the exponents of P, B, a and R, dimensionless.
    """
    derived = {}
    for name in ("P", "B", "a", "R"):
        tau_at_limit = TAU[name] + TAU["n"] * DENSITY_LIMIT[name]
        derived[name] = tau_at_limit + GEOMETRIC_EXPONENTS[name]
    derived["c"] = GEOMETRY_FACTOR * TAU["c"] * DENSITY_LIMIT["c"] ** TAU["n"]
    return derived


def print_beta_limit() -> None:
    """Print the derived prefactor and exponents beside those the abstract prints."""
    derived = derived_beta_limit()
    for name in ("c", "P", "B", "a", "R"):
        sys.stdout.write(
            f"{name}: derived {derived[name]:+.4f}  printed {BETA_PRINTED[name]:+.2f}\n"
        )


def print_density_prefactor_range() -> None:
    """Print the n_c prefactors the printed beta prefactor allows, and three trials."""
    base = GEOMETRY_FACTOR * TAU["c"]
    low, high = (
        (beta_prefactor / base) ** (1.0 / TAU["n"]) for beta_prefactor in BETA_PREFACTOR_RANGE
    )
    sys.stdout.write(
        f"n_c prefactor allowed by beta prefactor 0.545..0.555: {low:.4f} .. {high:.4f}\n"
    )
    for density_prefactor in TRIAL_DENSITY_PREFACTORS:
        sys.stdout.write(
            f"n_c prefactor {density_prefactor}: "
            f"beta prefactor {base * density_prefactor ** TAU['n']:.4f}\n"
        )


def main() -> None:
    """Print the derived beta limit and the range of n_c prefactors it allows."""
    print_beta_limit()
    print_density_prefactor_range()


if __name__ == "__main__":
    main()
