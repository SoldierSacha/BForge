"""Where Eqs. (1) and (2) and the splines of White and Collocott (1984) meet and end.

The sheet is ``validation/audits/white_collocott_1984.md``. Run it from the repository
root::

    uv run python validation/audits/white_collocott_1984_checks/joins_and_limits.py

It is plain Python, takes the printed numbers from ``printed_values.py`` and nothing from
``bforge``. It prints

- the value and the first derivative of Eq. (1), of Eq. (2) and of the first spline of
  Table 3 at 25 K, with the step from Eq. (1) to each, and the temperatures near 25 K at
  which Eqs. (1) and (2) give the same value;
- the same for Eq. (2) and the splines at 300 K, beside the slope that the neighbouring rows
  of Table 2 give;
- each equation just outside its stated range, beside the representation that holds there;
- Eq. (2) beside the splines on a grid of 0.05 K from 25 to 300 K: the largest difference in
  value and in slope, and whether each rises throughout;
- the step in value, slope and curvature at each knot of Table 3, which the rounding of the
  printed coefficients leaves;
- the low-temperature limit of Eq. (1): its first two coefficients, the Debye temperature
  that the second gives and the share of the higher terms at 4, 10 and 25 K;
- the density that the printed molar volume gives, and ``C_p / C_v`` of Table 2;
- how far one unit in the last printed digit of each coefficient moves each equation, and
  the cancellation in Eq. (2).

Not from the paper, and supplied here: the molar gas constant (CODATA 2022, exact) and the
atomic weight 63.546 g/mol, which was given with the task. The paper prints 63.54 g and, on
p. 1251, ``C_l = (12 pi^4 / 5) N n k (T / theta_0)^3``, "approximately 1944 n (T/theta_0)^3
per mole", in J/(mol K) by its number.
"""

import itertools
import math
import sys
from collections.abc import Callable

from printed_values import (
    EQUATION_1_COEFFICIENTS,
    EQUATION_1_LAST_DIGITS,
    EQUATION_2_COEFFICIENTS,
    EQUATION_2_LAST_DIGITS,
    MOLAR_MASS_PRINTED,
    MOLAR_VOLUME_300_K,
    MOLAR_VOLUME_1300_K,
    SPLINE_SEGMENTS,
    equation_1,
    equation_1_slope,
    equation_2,
    equation_2_slope,
    spline,
    spline_curvature,
    spline_slope,
    table_2_rows,
)

MOLAR_GAS_CONSTANT = 8.314462618  # J/(mol K), CODATA 2022, exact; not from the paper
STANDARD_ATOMIC_WEIGHT = 63.546e-3  # kg/mol, given with the task; not from the paper
DEBYE_PREFACTOR_PRINTED = 1944.0  # J/(mol K), p. 1251
GRID_STEP = 0.05  # K


def bisect(function: Callable[[float], float], lower: float, upper: float) -> float:
    """Return the zero of a function between two temperatures at which its sign differs."""
    for _ in range(80):
        middle = 0.5 * (lower + upper)
        if function(lower) * function(middle) <= 0:
            upper = middle
        else:
            lower = middle
    return 0.5 * (lower + upper)


def print_join_at_25_kelvin() -> None:
    """Print the three representations and their slopes at 25 K."""
    low, low_slope = equation_1(25), equation_1_slope(25)
    sys.stdout.write(
        "At 25 K, C_p in J/(mol K) and dC_p/dT in J/(mol K^2)\n"
        f"  Eq. (1)             {low:.6f}  {low_slope:.7f}\n"
    )
    for name, value, slope in (
        ("Eq. (2)            ", equation_2(25), equation_2_slope(25)),
        ("Table 3, row 1     ", spline(25), spline_slope(25)),
    ):
        sys.stdout.write(
            f"  {name} {value:.6f}  {slope:.7f}   step from Eq. (1): {value / low - 1:+.4%} "
            f"in value, {slope / low_slope - 1:+.4%} in slope\n"
        )

    def difference(temperature: float) -> float:
        return equation_2(temperature) - equation_1(temperature)

    for lower, upper in ((24.0, 25.0), (28.0, 31.0)):
        crossing = bisect(difference, lower, upper)
        slope_ratio = equation_2_slope(crossing) / equation_1_slope(crossing)
        sys.stdout.write(
            f"  Eqs. (1) and (2) are equal at {crossing:.3f} K ({equation_1(crossing):.5f}): "
            f"slope of Eq. (2) over Eq. (1) {slope_ratio:.4f}\n"
        )
    sys.stdout.write("\n")


def print_join_at_300_kelvin() -> None:
    """Print Eq. (2) and the splines at 300 K, with the slope of the table."""
    table = {temperature: float(printed) for temperature, printed, _ in table_2_rows()}
    high, high_slope = equation_2(300), equation_2_slope(300)
    by_spline, spline_gradient = spline(300), spline_slope(300)
    sys.stdout.write(
        "At 300 K, C_p in J/(mol K) and dC_p/dT in J/(mol K^2)\n"
        f"  Table 2             {table[300]:.2f}\n"
        f"  Eq. (2)             {high:.4f}   {high_slope:.5f}\n"
        f"  Table 3, row 6      {by_spline:.4f}   {spline_gradient:.5f}   Eq. (2) over splines: "
        f"{high / by_spline - 1:+.4%} in value, {high_slope / spline_gradient:.3f} in slope\n"
        f"  slope of Table 2: {(table[300] - table[280]) / 20:.5f} from 280 to 300 K, "
        f"{(table[350] - table[300]) / 50:.5f} from 300 to 350 K, "
        f"{(table[350] - table[280]) / 70:.5f} from 280 to 350 K\n\n"
    )


def print_outside() -> None:
    """Print each equation outside its stated range."""
    sys.stdout.write(
        "Above 25 K, J/(mol K): Eq. (1), Eq. (2), splines, Eq. (1) and Eq. (2) over splines\n"
    )
    for temperature in (25.5, 26, 26.7, 27, 28, 29, 30, 32, 35, 40):
        low, high, by_spline = equation_1(temperature), equation_2(temperature), spline(temperature)
        sys.stdout.write(
            f"  {temperature:4.1f} K  {low:9.5f}  {high:9.5f}  {by_spline:9.5f}  "
            f"{low / by_spline - 1:+.3%}  {high / by_spline - 1:+.3%}\n"
        )
    sys.stdout.write("Eq. (2) below 25 K beside Eq. (1), J/(mol K)\n")
    for temperature in (0, 4, 10, 15, 20, 22, 23, 24):
        high, low = equation_2(temperature), equation_1(temperature)
        ratio = f"{high / low - 1:+.2%}" if temperature else "-"
        sys.stdout.write(f"  {temperature:4d} K  {high:9.5f}  {low:9.5f}  {ratio}\n")
    lowest = min((equation_2(0.01 * step), 0.01 * step) for step in range(2501))
    sys.stdout.write(
        f"  lowest value of Eq. (2) below 25 K: {lowest[0]:.4f} at {lowest[1]:.2f} K\n"
    )
    sys.stdout.write("Eq. (2) above 300 K beside the splines, J/(mol K)\n")
    for temperature in (301, 302, 305, 310, 320, 350, 400):
        high, by_spline = equation_2(temperature), spline(temperature)
        sys.stdout.write(
            f"  {temperature:4d} K  {high:9.4f}  {by_spline:9.4f}  {high / by_spline - 1:+.3%}\n"
        )
    sys.stdout.write("Eq. (1) at the low end, mJ/(mol K)\n")
    for temperature in (0.3, 1.0, 4.0):
        sys.stdout.write(f"  {temperature:4.1f} K  {1e3 * equation_1(temperature):.5f}\n")
    sys.stdout.write("\n")


def print_equation_2_beside_splines() -> None:
    """Print the largest difference of Eq. (2) from the splines between 25 and 300 K."""
    grid = [25 + GRID_STEP * step for step in range(round(275 / GRID_STEP) + 1)]
    by_value = max(grid, key=lambda t: abs(equation_2(t) / spline(t) - 1))
    by_slope = max(grid, key=lambda t: abs(equation_2_slope(t) / spline_slope(t) - 1))
    sys.stdout.write(
        f"Eq. (2) over the splines on a grid of {GRID_STEP} K from 25 to 300 K\n"
        f"  largest difference in value: {equation_2(by_value) / spline(by_value) - 1:+.3%} at "
        f"{by_value:.2f} K\n"
        f"  largest difference in slope: "
        f"{equation_2_slope(by_slope) / spline_slope(by_slope) - 1:+.2%} at {by_slope:.2f} K\n"
    )
    for lower, upper in ((25, 30), (30, 50), (50, 100), (100, 200), (200, 280), (280, 300)):
        band = [t for t in grid if lower <= t <= upper]
        value = max(abs(equation_2(t) / spline(t) - 1) for t in band)
        slope = max(abs(equation_2_slope(t) / spline_slope(t) - 1) for t in band)
        sys.stdout.write(
            f"  {lower:3d} to {upper:3d} K: value within {value:.3%}, slope within {slope:.2%}\n"
        )
    sys.stdout.write(
        f"  lowest slope of Eq. (2): {min(equation_2_slope(t) for t in grid):.5f} J/(mol K^2); "
        f"of the splines: {min(spline_slope(t) for t in grid):.5f}\n"
    )
    wide = [25 + step for step in range(1276)]
    sys.stdout.write(
        f"  lowest slope of the splines from 25 to 1300 K: "
        f"{min(spline_slope(t) for t in wide):.6f} J/(mol K^2)\n"
    )
    for temperature in (25, 30, 50, 100, 200, 280, 290, 300):
        sys.stdout.write(
            f"  slope at {temperature:3d} K: Eq. (2) {equation_2_slope(temperature):.5f}, splines "
            f"{spline_slope(temperature):.5f}, ratio "
            f"{equation_2_slope(temperature) / spline_slope(temperature):.3f}\n"
        )
    sys.stdout.write("\n")


def print_knots() -> None:
    """Print the step in value, slope and curvature at each knot of Table 3."""
    sys.stdout.write(
        "Knots of Table 3: step from the row below to the row above\n"
        "    T (K)   C_p J/(mol K)   step in value   step in slope   step in curvature\n"
    )
    for below, above in itertools.pairwise(SPLINE_SEGMENTS):
        knot = 100 * above[0]
        value = spline(knot, above) / spline(knot, below) - 1
        slope = spline_slope(knot, above) / spline_slope(knot, below) - 1
        curvature = spline_curvature(knot, above) / spline_curvature(knot, below) - 1
        sys.stdout.write(
            f"  {knot:7.2f}   {spline(knot, above):10.4f}   {value:+12.5%}   {slope:+12.4%}   "
            f"{curvature:+12.2%}\n"
        )
    sys.stdout.write("\n")


def print_low_temperature_limit() -> None:
    """Print the first two coefficients of Eq. (1) and the Debye temperature they give."""
    linear, cubic = EQUATION_1_COEFFICIENTS[:2]
    debye = (12 * math.pi**4 * MOLAR_GAS_CONSTANT / (5 * cubic * 1e-3)) ** (1 / 3)
    debye_printed_prefactor = (DEBYE_PREFACTOR_PRINTED / (cubic * 1e-3)) ** (1 / 3)
    sys.stdout.write(
        "Low-temperature limit of Eq. (1)\n"
        f"  coefficient of T:   A_1 = {linear} mJ/(mol K^2) = "
        f"{linear / (1e3 * MOLAR_MASS_PRINTED):.6f} J/(kg K^2) with 63.54 g\n"
        f"  coefficient of T^3: A_2 = {cubic} mJ/(mol K^4)\n"
        f"  Debye temperature (12 pi^4 R / (5 A_2))^(1/3) = {debye:.2f} K with R of CODATA 2022, "
        f"{debye_printed_prefactor:.2f} K with the 1944 of p. 1251\n"
    )
    for temperature in (1, 4, 10, 20, 25):
        whole = equation_1(temperature)
        one_term = 1e-3 * linear * temperature
        two_terms = one_term + 1e-3 * cubic * temperature**3
        sys.stdout.write(
            f"  {temperature:3d} K: A_1 T is {one_term / whole:.2%} of Eq. (1), and "
            f"A_1 T + A_2 T^3 is {two_terms / whole:.4%} of it\n"
        )
    sys.stdout.write("\n")


def print_density_and_ratio() -> None:
    """Print the density from the printed molar volume and C_p / C_v of Table 2."""
    sys.stdout.write("Density from the printed molar volume, kg/m^3\n")
    for temperature, volume in ((300, MOLAR_VOLUME_300_K), (1300, MOLAR_VOLUME_1300_K)):
        sys.stdout.write(
            f"  {temperature:4d} K, V = {1e6 * volume:.2f} cm^3: {MOLAR_MASS_PRINTED / volume:.1f} "
            f"with 63.54 g, {STANDARD_ATOMIC_WEIGHT / volume:.1f} with 63.546 g; half a unit of "
            f"the last digit of V is {0.005e-6 / volume:.2%}\n"
        )
    table = {temperature: float(printed) for temperature, printed, _ in table_2_rows()}
    sys.stdout.write(
        f"  C_p / V at 300 K: {table[300] / MOLAR_VOLUME_300_K:.4e} J/(m^3 K) from Table 2\n"
        "C_p / C_v of Table 2\n"
    )
    for temperature, at_constant_pressure, at_constant_volume in table_2_rows():
        if temperature in (40, 100, 200, 300, 1000, 1300):
            ratio = float(at_constant_pressure) / float(at_constant_volume)
            sys.stdout.write(f"  {temperature:5g} K  {ratio:.4f}\n")
    sys.stdout.write("\n")


def print_digit_sensitivity() -> None:
    """Print how far one unit of the last printed digit of each coefficient moves C_p."""
    sys.stdout.write(
        "One unit in the last printed digit of a coefficient, as a fraction of C_p\n"
        "  Eq. (1)      at 4 K     at 25 K\n"
    )
    for index, unit in enumerate(EQUATION_1_LAST_DIGITS):
        changes = [
            1e-3 * unit * temperature ** (2 * index + 1) / equation_1(temperature)
            for temperature in (4, 25)
        ]
        sys.stdout.write(f"  A_{index + 1}       {changes[0]:9.5%}  {changes[1]:9.5%}\n")
    sys.stdout.write("  Eq. (2)     at 25 K    at 100 K    at 300 K\n")
    for index, unit in enumerate(EQUATION_2_LAST_DIGITS):
        changes = [
            unit * (temperature / 100) ** index / equation_2(temperature)
            for temperature in (25, 100, 300)
        ]
        sys.stdout.write(
            f"  a_{index}       {changes[0]:9.5%}  {changes[1]:9.5%}  {changes[2]:9.5%}\n"
        )
    for temperature in (25, 100, 300):
        magnitude = sum(
            abs(a) * (temperature / 100) ** n for n, a in enumerate(EQUATION_2_COEFFICIENTS)
        )
        sys.stdout.write(
            f"  Eq. (2) at {temperature} K: the terms add up to {magnitude:.1f} in magnitude and "
            f"to {equation_2(temperature):.3f} with their signs, a ratio of "
            f"{magnitude / equation_2(temperature):.0f}\n"
        )


def main() -> None:
    """Print every check of the sheet that is not a comparison with Table 2."""
    print_join_at_25_kelvin()
    print_join_at_300_kelvin()
    print_outside()
    print_equation_2_beside_splines()
    print_knots()
    print_low_temperature_limit()
    print_density_and_ratio()
    print_digit_sensitivity()


if __name__ == "__main__":
    main()
