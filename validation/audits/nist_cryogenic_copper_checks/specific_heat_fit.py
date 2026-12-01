"""The NIST curve fit of the specific heat of OFHC copper beside what does not depend on it.

The sheet is ``validation/audits/nist_cryogenic_copper.md``. Run it from the repository
root::

    uv run python validation/audits/nist_cryogenic_copper_checks/specific_heat_fit.py

It is plain Python and takes nothing from ``bforge``. The fit is
``log10 c = sum_k coefficient_k (log10 T)^k`` with ``c`` in J/(kg K) and ``T`` in K. It is
evaluated twice: with the coefficients as the page prints them (revised 02/03/2010) and with
those of Table 2 of Marquardt, Le and Radebaugh (2000), which differ in ``d`` alone
(-18.996 against -18.99640). It prints, at 4, 10, 20, 30, 50, 77, 100, 150, 200, 250 and
300 K,

- both evaluations and their ratio;
- the heat capacity of copper of White and Collocott, J. Phys. Chem. Ref. Data 13, 1251
  (1984): Table 2 where it has the temperature, and Eq. (2) of that paper, which
  interpolates the table between 25 and 300 K, at 77, 150 and 250 K;
- the low-temperature form ``gamma T + beta T^3`` with ``gamma`` and ``beta`` the first two
  coefficients of Eq. (1) of that paper, the copper reference equation, at 4 and 10 K: the
  next terms of that equation are 0.05% of it at 4 K and 1.8% at 10 K;
- the Dulong-Petit limit ``3 R / M`` and each fit as a fraction of it;
- the polynomial of NIST Monograph 177 with the coefficients as PROCESS quotes them, which
  were not read in the monograph here, the ratio of each fit to it and its own ratio to
  White and Collocott.

It then prints both fits outside 4 to 300 K, where the polynomial has its maximum, and how
far the rounding of the printed coefficients to five decimals can move the fit.

Not from the NIST source, and supplied here: the gas constant (CODATA 2022, exact), the
molar mass of copper, 63.546 g/mol, which was not read in a source (White and Collocott
print 63.54 g for one mole with their Eq. (1)), and everything of White and Collocott.
"""

import math
import sys

# The page, table "Specific Heat", rows a to i, as printed, in J/(kg K).
PAGE_COEFFICIENTS = (-1.91844, -0.15973, 8.61013, -18.996, 21.9661, -12.7328, 3.54322, -0.3797, 0.0)
# Marquardt, Le and Radebaugh (2000), Table 2, column "OFCH copper", as printed.
PAPER_COEFFICIENTS = (
    -1.91844,
    -0.15973,
    8.61013,
    -18.99640,
    21.96610,
    -12.73280,
    3.54322,
    -0.37970,
    0.0,
)
# Eq. 7-1 of NIST Monograph 177 as PROCESS quotes it, in J/(kg K): not read here.
MONOGRAPH_177_AS_PROCESS_QUOTES = (1.131, -9.454, 12.99, -5.501, 0.7637)

MOLAR_GAS_CONSTANT = 8.314462618  # J/(mol K), CODATA 2022, exact
COPPER_MOLAR_MASS = 63.546e-3  # kg/mol, supplied, not read in a source

# White and Collocott (1984), Eq. (1), p. 1253: C_p = sum_i A_i T^(2i-1) in mJ/(mol K),
# below 25 K. A_1 is gamma and A_2 is beta.
REFERENCE_EQUATION_LOW = (6.9434e-1, 4.7548e-2, 1.6314e-6, 9.4786e-8, -1.3639e-10, 5.3898e-14)
# White and Collocott (1984), Eq. (2), p. 1253: C_p = sum_n a_n (T/100)^n in J/(mol K),
# 25 to 300 K.
REFERENCE_EQUATION_HIGH = (
    4.89287,
    -57.51701,
    238.2039,
    -345.4283,
    275.8975,
    -132.5425,
    38.17399,
    -6.07962,
    0.4118687,
)
# White and Collocott (1984), Table 2, p. 1252: T in K and C_p in J/(mol K).
REFERENCE_TABLE = {
    1: 0.000743,
    2: 0.00177,
    3: 0.00337,
    4: 0.00582,
    5: 0.00943,
    6: 0.0145,
    8: 0.0301,
    10: 0.0555,
    12: 0.0936,
    14: 0.149,
    16: 0.225,
    18: 0.328,
    20: 0.462,
    25: 0.963,
    30: 1.693,
    35: 2.64,
    40: 3.74,
    50: 6.15,
    60: 8.595,
    70: 10.86,
    80: 12.85,
    90: 14.56,
    100: 16.01,
    120: 18.25,
    140: 19.87,
    160: 21.05,
    180: 21.94,
    200: 22.63,
    220: 23.17,
    240: 23.60,
    260: 23.94,
    280: 24.22,
    300: 24.45,
    350: 24.88,
    400: 25.25,
}
TEMPERATURES = (4, 10, 20, 30, 50, 77, 100, 150, 200, 250, 300)
ROUNDING_HALF_STEP = 5e-6
LOW_TEMPERATURE_FORM_LIMIT = 10


def log_polynomial(coefficients: tuple[float, ...], temperature: float) -> float:
    """Return 10 to the polynomial in log10 of the temperature in K."""
    log_temperature = math.log10(temperature)
    return 10 ** sum(c * log_temperature**k for k, c in enumerate(coefficients))


def reference_per_mass(temperature: int) -> tuple[float, str]:
    """Return the heat capacity of White and Collocott in J/(kg K) and where it is from."""
    if temperature in REFERENCE_TABLE:
        return REFERENCE_TABLE[temperature] / COPPER_MOLAR_MASS, "Table 2"
    molar = sum(a * (temperature / 100) ** n for n, a in enumerate(REFERENCE_EQUATION_HIGH))
    return molar / COPPER_MOLAR_MASS, "Eq. (2)"


def low_temperature_form(temperature: float) -> float:
    """Return gamma T + beta T^3 of the copper reference equation, in J/(kg K)."""
    gamma, beta = REFERENCE_EQUATION_LOW[:2]
    return 1e-3 * (gamma * temperature + beta * temperature**3) / COPPER_MOLAR_MASS


def print_reference_check() -> None:
    """Print how well the typed equations of White and Collocott give their Table 2."""
    worst_low, worst_high = 0.0, 0.0
    for temperature, molar in REFERENCE_TABLE.items():
        if temperature <= 25:
            low = 1e-3 * sum(
                a * temperature ** (2 * i + 1) for i, a in enumerate(REFERENCE_EQUATION_LOW)
            )
            worst_low = max(worst_low, abs(low / molar - 1))
        if 25 <= temperature <= 300:
            high = sum(a * (temperature / 100) ** n for n, a in enumerate(REFERENCE_EQUATION_HIGH))
            worst_high = max(worst_high, abs(high / molar - 1))
    gamma, beta = REFERENCE_EQUATION_LOW[:2]
    debye_temperature = (12 * math.pi**4 * MOLAR_GAS_CONSTANT / (5 * beta * 1e-3)) ** (1 / 3)
    sys.stdout.write(
        "White and Collocott (1984), as typed in: Eq. (1) gives Table 2 from 1 to 25 K within "
        f"{worst_low:.2%}, Eq. (2) from 25 to 300 K within {worst_high:.2%}\n"
        f"gamma = {gamma:.5f} mJ/(mol K^2), beta = {beta:.6f} mJ/(mol K^4), "
        f"Debye temperature (12 pi^4 R / (5 beta))^(1/3) = {debye_temperature:.1f} K\n\n"
    )


def print_reference_table() -> None:
    """Print both fits beside the heat capacity of White and Collocott."""
    sys.stdout.write(
        "Both printed sets beside White and Collocott (1984), in J/(kg K)\n"
        "   T (K)  page fit   paper fit  page/paper  W&C        from     page/W&C  paper/W&C\n"
    )
    for temperature in TEMPERATURES:
        page = log_polynomial(PAGE_COEFFICIENTS, temperature)
        paper = log_polynomial(PAPER_COEFFICIENTS, temperature)
        reference, origin = reference_per_mass(temperature)
        sys.stdout.write(
            f"{temperature:8d}  {page:9.4f}  {paper:9.4f}  {page / paper:10.4f}  "
            f"{reference:9.4f}  {origin:7s}  {page / reference:8.4f}  {paper / reference:9.4f}\n"
        )
    sys.stdout.write("\n")


def print_limits_table() -> None:
    """Print both fits beside the two limits and the Monograph 177 polynomial."""
    dulong_petit = 3 * MOLAR_GAS_CONSTANT / COPPER_MOLAR_MASS
    sys.stdout.write(
        f"Dulong-Petit limit 3 R / M = {dulong_petit:.2f} J/(kg K); gamma T + beta T^3 is "
        f"printed up to {LOW_TEMPERATURE_FORM_LIMIT} K\n"
        "   T (K)  page/3R/M  paper/3R/M  gamma T + beta T^3  page/low-T  M177 as PROCESS  "
        "page/M177  paper/M177  M177/W&C\n"
    )
    for temperature in TEMPERATURES:
        page = log_polynomial(PAGE_COEFFICIENTS, temperature)
        paper = log_polynomial(PAPER_COEFFICIENTS, temperature)
        monograph = log_polynomial(MONOGRAPH_177_AS_PROCESS_QUOTES, temperature)
        if temperature <= LOW_TEMPERATURE_FORM_LIMIT:
            low = low_temperature_form(temperature)
            low_text = f"{low:18.4f}  {page / low:10.4f}"
        else:
            low_text = f"{'-':>18s}  {'-':>10s}"
        reference, _ = reference_per_mass(temperature)
        sys.stdout.write(
            f"{temperature:8d}  {page / dulong_petit:9.4f}  {paper / dulong_petit:10.4f}  "
            f"{low_text}  {monograph:15.4f}  {page / monograph:9.4f}  "
            f"{paper / monograph:10.4f}  {monograph / reference:8.4f}\n"
        )
    sys.stdout.write("\n")


def print_outside_range() -> None:
    """Print both fits outside 4 to 300 K and where the polynomial has its maximum."""
    sys.stdout.write("Outside 4 to 300 K\n  T    page fit   paper fit  W&C Table 2  page/W&C\n")
    for temperature in (1, 2, 3, 350, 400):
        page = log_polynomial(PAGE_COEFFICIENTS, temperature)
        paper = log_polynomial(PAPER_COEFFICIENTS, temperature)
        reference, _ = reference_per_mass(temperature)
        sys.stdout.write(
            f"{temperature:4d}  {page:9.5f}  {paper:9.5f}  {reference:9.5f}    "
            f"{page / reference:.4f}\n"
        )
    for name, coefficients in (("page", PAGE_COEFFICIENTS), ("paper", PAPER_COEFFICIENTS)):
        grid = [250 + 0.01 * step for step in range(15001)]
        peak = max(grid, key=lambda temperature: log_polynomial(coefficients, temperature))
        sys.stdout.write(
            f"maximum of the {name} fit: {log_polynomial(coefficients, peak):.2f} J/(kg K) at "
            f"{peak:.1f} K, after which it falls\n"
        )
    sys.stdout.write("\n")


def print_rounding() -> None:
    """Print how far half a unit of the fifth decimal of each coefficient moves the fit."""
    sys.stdout.write(
        "Rounding of the eight coefficients to five decimals: largest relative change of c\n"
    )
    for temperature in (4, 20, 100, 300):
        log_temperature = math.log10(temperature)
        exponent_change = ROUNDING_HALF_STEP * sum(log_temperature**k for k in range(8))
        sys.stdout.write(f"{temperature:4d} K  +-{10**exponent_change - 1:.3%}\n")


def main() -> None:
    """Print every comparison of the sheet that needs no figure."""
    print_reference_check()
    print_reference_table()
    print_limits_table()
    print_outside_range()
    print_rounding()


if __name__ == "__main__":
    main()
