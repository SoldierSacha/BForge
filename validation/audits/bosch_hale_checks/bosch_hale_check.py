"""Bosch-Hale D-T reactivity fit against Table VIII of its erratum, for ``bosch_hale.md``.

The fit of Eqs. (12) to (14), with the constants that BForge takes, is evaluated against
the D-T column of Table VIII as reprinted in the 1993 erratum (Nucl. Fusion 33, 1919). It
is plain Python and takes nothing from ``bforge``. Run it from the repository root::

    uv run python validation/audits/bosch_hale_checks/bosch_hale_check.py

It prints each row of the table beside the fit, the rows that disagree after rounding to
the table's four figures, the fit at the two rows the erratum corrected, the smallest
relative change of each constant that the table detects, the Gamow constant from CODATA
2018 rest energies, and the fit above the table. Temperatures are in keV and reactivities
in cm^3/s, as in the table. ``validation/audits/bosch_hale.md`` reports what it prints.
"""

import math
import sys

CONSTANTS = dict(
    B_G=34.3827,
    MRC2=1124656.0,
    C1=1.17302e-9,
    C2=1.51361e-2,
    C3=7.51886e-2,
    C4=4.60643e-3,
    C5=1.35000e-2,
    C6=-1.06750e-4,
    C7=1.36600e-5,
)

# (T in keV, <sigma v> in cm^3/s), D(t,n)alpha column, erratum page 1919, read
# from the page rendered at 300 dpi.
TABLE_VIII_DT = [
    (0.2, 1.254e-26),
    (0.3, 7.292e-25),
    (0.4, 9.344e-24),
    (0.5, 5.697e-23),
    (0.6, 2.253e-22),
    (0.7, 6.740e-22),
    (0.8, 1.662e-21),
    (1.0, 6.857e-21),
    (1.25, 2.546e-20),
    (1.3, 3.174e-20),
    (1.5, 6.923e-20),
    (1.75, 1.539e-19),
    (1.8, 1.773e-19),
    (2.0, 2.977e-19),
    (2.5, 8.425e-19),
    (3.0, 1.867e-18),
    (4.0, 5.974e-18),
    (5.0, 1.366e-17),
    (6.0, 2.554e-17),
    (8.0, 6.222e-17),
    (10.0, 1.136e-16),
    (12.0, 1.747e-16),
    (15.0, 2.740e-16),
    (20.0, 4.330e-16),
    (30.0, 6.681e-16),
    (40.0, 7.998e-16),
    (50.0, 8.649e-16),
]

# The rows that the erratum says were wrong in the original table: the original
# 1.3 and 1.8 keV lines held the 1.25 and 1.75 keV values. Temperatures in keV.
CORRECTED_ROWS = [(1.3, 1.25), (1.8, 1.75)]

# Decimal exponents of the relative changes tried on each constant, from 1e-10 to 1 in
# quarter decades.
RELATIVE_CHANGE_EXPONENTS = [quarter / 4 for quarter in range(-40, 1)]

# Independent of the source: CODATA 2018 rest energies of the deuteron and the triton
# in keV, and the inverse of the fine-structure constant.
DEUTERON_REST_ENERGY = 1875612.94257
TRITON_REST_ENERGY = 2808921.132
INVERSE_FINE_STRUCTURE_CONSTANT = 137.035999084

# Temperatures above the table at which the fit is evaluated, in keV.
EXTRAPOLATION_TEMPERATURES = (64.0, 100.0, 200.0)


def correction(temperature: float, constants: dict[str, float]) -> float:
    """Return the term that theta subtracts from 1 in the Bosch-Hale fit.

    It is ``T (C2 + T (C4 + T C6)) / (1 + T (C3 + T (C5 + T C7)))``, and
    ``theta = T / (1 - correction)``.

    Parameters
    ----------
    temperature : float
        Ion temperature, in keV.
    constants : dict[str, float]
        Constants of the fit, with the keys of ``CONSTANTS``.

    Returns
    -------
    float
        The correction, dimensionless.
    """
    numerator = temperature * (
        constants["C2"] + temperature * (constants["C4"] + temperature * constants["C6"])
    )
    denominator = 1.0 + temperature * (
        constants["C3"] + temperature * (constants["C5"] + temperature * constants["C7"])
    )
    return numerator / denominator


def reactivity(temperature: float, constants: dict[str, float]) -> float:
    """Return the D-T reactivity of the Bosch-Hale fit.

    Parameters
    ----------
    temperature : float
        Ion temperature, in keV.
    constants : dict[str, float]
        Constants of the fit, with the keys of ``CONSTANTS``.

    Returns
    -------
    float
        The reactivity <sigma v>, in cm^3/s.
    """
    theta = temperature / (1.0 - correction(temperature, constants))
    xi = (constants["B_G"] ** 2 / (4.0 * theta)) ** (1.0 / 3.0)
    return (
        constants["C1"]
        * theta
        * math.sqrt(xi / (constants["MRC2"] * temperature**3))
        * math.exp(-3.0 * xi)
    )


def round_to_four_figures(value: float) -> float:
    """Return a value rounded to four significant figures.

    Parameters
    ----------
    value : float
        The value to round, in any unit.

    Returns
    -------
    float
        The value rounded to four significant figures, in the same unit.
    """
    return float(f"{value:.3e}")


def all_rows_match(constants: dict[str, float]) -> bool:
    """Return whether the fit reproduces every row of Table VIII to four figures.

    Parameters
    ----------
    constants : dict[str, float]
        Constants of the fit, with the keys of ``CONSTANTS``.

    Returns
    -------
    bool
        True if the fit, rounded to four figures, equals every printed row.
    """
    return all(
        round_to_four_figures(reactivity(temperature, constants)) == printed
        for temperature, printed in TABLE_VIII_DT
    )


def print_table_comparison() -> None:
    """Print each row of Table VIII beside the fit, then the count of mismatches."""
    sys.stdout.write(
        f"{'T keV':>6} {'Table VIII':>11} {'fit':>14} {'fit 4 fig':>10} "
        f"{'rel diff':>10} {'diff/half-ulp':>13}\n"
    )
    worst = 0.0
    mismatches = 0
    for temperature, printed in TABLE_VIII_DT:
        fit = reactivity(temperature, CONSTANTS)
        exponent = math.floor(math.log10(printed))
        half_ulp = 0.5e-3 * 10.0**exponent
        relative_difference = fit / printed - 1.0
        worst = max(worst, abs(relative_difference))
        matches = round_to_four_figures(fit) == printed
        mismatches += not matches
        flag = "" if matches else "  MISMATCH"
        sys.stdout.write(
            f"{temperature:6.2f} {printed:11.3e} {fit:14.6e} "
            f"{round_to_four_figures(fit):10.3e} {relative_difference:+10.2e} "
            f"{(fit - printed) / half_ulp:+13.2f}{flag}\n"
        )
    sys.stdout.write(
        f"rows: {len(TABLE_VIII_DT)}, rows not matching after rounding to 4 figures: "
        f"{mismatches}, max |rel diff|: {worst:.2e}\n"
    )


def print_corrected_rows() -> None:
    """Print the fit at the two rows the erratum corrected and at the values they held."""
    for labelled_temperature, held_temperature in CORRECTED_ROWS:
        sys.stdout.write(
            f"fit at {labelled_temperature} keV: "
            f"{reactivity(labelled_temperature, CONSTANTS):.4e}; "
            f"fit at {held_temperature} keV: {reactivity(held_temperature, CONSTANTS):.4e}\n"
        )


def smallest_detected_change(name: str) -> float | None:
    """Return the smallest relative change of a constant that Table VIII detects.

    A change is detected when, made up or down, it makes a row disagree after rounding
    to the table's four figures.

    Parameters
    ----------
    name : str
        Key of the constant in ``CONSTANTS``.

    Returns
    -------
    float or None
        The smallest relative change of ``RELATIVE_CHANGE_EXPONENTS`` that is detected,
        dimensionless, or None if none is.
    """
    for exponent in RELATIVE_CHANGE_EXPONENTS:
        step: float = 10.0**exponent
        if any(
            not all_rows_match({**CONSTANTS, name: CONSTANTS[name] * (1 + sign * step)})
            for sign in (1, -1)
        ):
            return step
    return None


def print_detected_changes() -> None:
    """Print, for each constant, its last printed digit and the change the table detects."""
    sys.stdout.write(
        "\nsmallest relative change of each constant detected by Table VIII (4 figures):\n"
    )
    for name, constant in CONSTANTS.items():
        detected = smallest_detected_change(name)
        printed_digits = len(f"{abs(constant):.6g}".replace(".", "").lstrip("0").rstrip("0")) or 1
        last_digit_relative = 10.0 ** (
            math.floor(math.log10(abs(constant))) - (printed_digits - 1)
        ) / abs(constant)
        sys.stdout.write(
            f"  {name:5s} = {constant:<12g} one unit in last printed digit = "
            f"{last_digit_relative:.1e} rel; detected from {detected:.1e} rel\n"
        )


def print_gamow_constant() -> None:
    """Print m_r c^2 and B_G from CODATA rest energies, and B_G from the taken m_r c^2."""
    reduced = (
        DEUTERON_REST_ENERGY * TRITON_REST_ENERGY / (DEUTERON_REST_ENERGY + TRITON_REST_ENERGY)
    )
    gamow = math.pi / INVERSE_FINE_STRUCTURE_CONSTANT * math.sqrt(2.0 * reduced)
    sys.stdout.write(
        f"\nm_r c^2 from CODATA rest energies: {reduced:.1f} keV; "
        f"B_G = pi alpha sqrt(2 m_r c^2) = {gamow:.4f} keV^1/2\n"
    )
    taken_gamow = math.pi / INVERSE_FINE_STRUCTURE_CONSTANT * math.sqrt(2.0 * CONSTANTS["MRC2"])
    sys.stdout.write(f"B_G from the taken m_r c^2: {taken_gamow:.4f}\n")


def print_extrapolation() -> None:
    """Print the fit above the table, and 1 - correction at 100, 1000 and 1e4 keV."""
    for temperature in EXTRAPOLATION_TEMPERATURES:
        sys.stdout.write(
            f"fit at {temperature} keV: {reactivity(temperature, CONSTANTS):.4e} cm^3/s\n"
        )
    sys.stdout.write(
        f"1 - correction at 100 keV: {1.0 - correction(100.0, CONSTANTS):.4f}; "
        f"at 1000 keV: {1.0 - correction(1000.0, CONSTANTS):.4f}; "
        f"at 1e4 keV: {1.0 - correction(1e4, CONSTANTS):.4f}\n"
    )


def main() -> None:
    """Print the comparison of the fit with Table VIII and the checks around it."""
    print_table_comparison()
    print_corrected_rows()
    print_detected_changes()
    print_gamow_constant()
    print_extrapolation()


if __name__ == "__main__":
    main()
