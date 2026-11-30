"""Which printed digits of the Bosch-Hale constants Table VIII detects, for ``bosch_hale.md``.

Each constant, as written in ``PRINTED``, is changed by +1 and by -1 in each of its printed
digits. A digit is caught when both changes make a row of Table VIII (erratum, D-T
column) disagree after rounding to the table's four figures. The fit and the table are
those of ``bosch_hale_check.py`` beside this script. It is plain Python and takes nothing
from ``bforge``. Run it from the repository root::

    uv run python validation/audits/bosch_hale_checks/bosch_hale_digit_sensitivity.py

It prints, for each constant, whether each digit is caught, from the leading digit to the
last. Then it prints the largest value of the correction ``T (C2 + ...) / (1 + ...)`` of
theta from 1e-3 to 1e6 keV, its value at 100 keV and its limit C6/C7, and the temperature
in keV at which its numerator vanishes. ``validation/audits/bosch_hale.md`` reports what
it prints.
"""

import math
import sys
from decimal import Decimal

from bosch_hale_check import CONSTANTS, all_rows_match, correction

# The constants as written, with the keys of ``CONSTANTS``.
PRINTED = dict(
    B_G="34.3827",
    MRC2="1124656",
    C1="1.17302e-9",
    C2="1.51361e-2",
    C3="7.51886e-2",
    C4="4.60643e-3",
    C5="1.35000e-2",
    C6="-1.06750e-4",
    C7="1.36600e-5",
)

# Temperatures from 1e-3 to 1e6 keV, 1000 to a decade, at which the correction is
# evaluated.
SCAN_TEMPERATURES = [10 ** (millidecade / 1000) for millidecade in range(-3000, 6001)]


def caught_digits(name: str, text: str) -> list[str]:
    """Return whether Table VIII catches a change of +-1 in each printed digit of a constant.

    Parameters
    ----------
    name : str
        Key of the constant in ``CONSTANTS``.
    text : str
        The constant as written, in the unit of ``CONSTANTS``.

    Returns
    -------
    list[str]
        For each digit from the leading one, "y" if both changes make a row disagree
        after rounding to four figures and "n" if not.
    """
    written = Decimal(text)
    digit_tuple = written.as_tuple()
    digit_count = len(digit_tuple.digits)
    # A finite Decimal has an integer exponent.
    last_digit_exponent = int(digit_tuple.exponent)
    detected_positions = []
    for position in range(digit_count):
        unit = Decimal(1).scaleb(last_digit_exponent + (digit_count - 1 - position))
        caught = all(
            not all_rows_match({**CONSTANTS, name: float(written + sign * unit)})
            for sign in (1, -1)
        )
        detected_positions.append("y" if caught else "n")
    return detected_positions


def print_caught_digits() -> None:
    """Print, for each constant, whether a change of +-1 in each digit is caught."""
    for name, text in PRINTED.items():
        detected_positions = caught_digits(name, text)
        sys.stdout.write(
            f"{name:5s} {text:>14s}  digits {len(detected_positions)}  "
            f"+-1 caught per digit (lead..last): {' '.join(detected_positions)}\n"
        )


def print_correction_extremes() -> None:
    """Print the largest correction, its value at 100 keV and limit, and its numerator root."""
    peak = max(SCAN_TEMPERATURES, key=lambda temperature: correction(temperature, CONSTANTS))
    sys.stdout.write(
        "max of the correction T(C2+..)/(1+..) over 1e-3..1e6 keV: "
        f"{correction(peak, CONSTANTS):.4f} at {peak:.1f} keV\n"
    )
    sys.stdout.write(
        f"correction at 100 keV: {correction(100.0, CONSTANTS):.4f}; "
        f"limit C6/C7 = {CONSTANTS['C6'] / CONSTANTS['C7']:.4f}\n"
    )
    # The numerator C2 + C4 T + C6 T^2 changes sign at the root of this quadratic in T.
    quadratic, linear, constant_term = CONSTANTS["C6"], CONSTANTS["C4"], CONSTANTS["C2"]
    root = (-linear - math.sqrt(linear * linear - 4 * quadratic * constant_term)) / (2 * quadratic)
    sys.stdout.write(
        f"numerator C2 + C4 T + C6 T^2 vanishes at T = {root:.2f} keV (theta = T there)\n"
    )


def main() -> None:
    """Print which digits of each constant Table VIII catches, and the correction's extremes."""
    print_caught_digits()
    print_correction_extremes()


if __name__ == "__main__":
    main()
