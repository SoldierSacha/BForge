"""Exponents of tau_E(T) from the ISS04 scaling of Lion 2025, for ``iss04_sudo.md``.

They follow from tau_E = C a^2.28 B^0.84 iota^0.41 n^x R^0.64 P^-0.61 with P = W / tau_E and
W proportional to n T R a^2 (Lion 2025, Eqs. (A.7) to (A.8)). It is plain Python and takes
nothing from ``bforge``. Run it from the repository root::

    uv run python validation/audits/iss04_sudo_checks/a8_check.py

It prints the exponents, rounded to three decimals, for a density exponent x of 0.54 and
of 0.52, then those printed in (A.8). ``validation/audits/iss04_sudo.md`` reports what it
prints.
"""

import sys

# Exponent of the heating power P in Eq. (A.7).
POWER_EXPONENT = -0.61

# Density exponents x of Lion 2025, Eq. (A.7), and of Lion 2021, Eq. (9).
DENSITY_EXPONENTS = (0.54, 0.52)


def temperature_form_exponents(density_exponent: float) -> dict[str, float]:
    """Return the exponents of tau_E written in terms of the temperature T.

    Parameters
    ----------
    density_exponent : float
        Exponent x of the density in Eq. (A.7), dimensionless.

    Returns
    -------
    dict[str, float]
        Exponent of each quantity, dimensionless, keyed by the name (A.8) gives it.
    """
    # tau^(1 + POWER_EXPONENT) = C W^POWER_EXPONENT
    tau_exponent = 1.0 + POWER_EXPONENT
    return {
        "f_ren": 1.0 / tau_exponent,
        "a": (2.28 + 2 * POWER_EXPONENT) / tau_exponent,
        "B": 0.84 / tau_exponent,
        "iota": 0.41 / tau_exponent,
        "n19": (density_exponent + POWER_EXPONENT) / tau_exponent,
        "R": (0.64 + POWER_EXPONENT) / tau_exponent,
        "T": POWER_EXPONENT / tau_exponent,
    }


def main() -> None:
    """Print the exponents for each density exponent, then those printed in (A.8)."""
    for density_exponent in DENSITY_EXPONENTS:
        exponents = temperature_form_exponents(density_exponent)
        rounded = {name: round(exponent, 3) for name, exponent in exponents.items()}
        sys.stdout.write(f"{density_exponent} {rounded}\n")
    sys.stdout.write(
        "printed (A.8): f_ren 2.56, a 2.72, B 2.15, iota 1.05, n19 -0.18, R 0.08, T -1.56\n"
    )


if __name__ == "__main__":
    main()
