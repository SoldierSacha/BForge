"""Eqs. (1) and (2) and the splines of Table 3 of White and Collocott (1984) against Table 2.

The sheet is ``validation/audits/white_collocott_1984.md``. Run it from the repository
root::

    uv run python validation/audits/white_collocott_1984_checks/equations_against_table2.py

It is plain Python, takes the printed numbers from ``printed_values.py`` and nothing from
``bforge``. It prints

- every row of Table 2 beside Eq. (1) up to 30 K, Eq. (2) from 20 to 400 K and the splines
  from 25 to 1300 K: the value, its ratio to the tabulated value and the difference in
  units of the last tabulated digit. A value that rounds to the tabulated one is within
  0.5 unit. The rows that lie outside the stated range of an equation (30 K for Eq. (1);
  20, 350 and 400 K for Eq. (2)) are marked "outside";
- for each representation, inside its stated range, the largest deviation and where it is,
  the root mean square of the deviations and the rows that do not round to the table;
- the temperatures of the sheet, tabulated or not, in J/(mol K) and in J/(kg K) with the
  molar mass that the paper prints, 63.54 g, and with 63.546 g, which the paper does not
  print.
"""

import math
import sys

from printed_values import (
    EQUATION_1_UPPER_LIMIT,
    EQUATION_2_LOWER_LIMIT,
    EQUATION_2_UPPER_LIMIT,
    MOLAR_MASS_PRINTED,
    SPLINE_LOWER_LIMIT,
    equation_1,
    equation_2,
    last_digit,
    spline,
    table_2_rows,
)

STANDARD_ATOMIC_WEIGHT = 63.546e-3  # kg/mol, given with the task, not printed in the paper
SHEET_TEMPERATURES = (4, 10, 20, 25, 30, 50, 77.35, 80, 100, 150, 200, 250, 298.15, 300)
EQUATION_1_PRINTED_UP_TO = 30.0  # K
EQUATION_2_PRINTED_FROM = 20.0  # K
EQUATION_2_PRINTED_UP_TO = 400.0  # K
ROUNDS_TO_TABLE = 0.5


def compared(computed: float, printed: str) -> tuple[float, float]:
    """Return computed/tabulated and the difference in units of the last tabulated digit."""
    tabulated = float(printed)
    return computed / tabulated, (computed - tabulated) / last_digit(printed)


def cell(computed: float, printed: str, inside: bool) -> str:
    """Return one comparison of a row as text."""
    ratio, units = compared(computed, printed)
    mark = " " if inside else "*"
    return f"{computed:10.6g} {ratio:8.5f} {units:+10.2f}{mark}"


def print_all_rows() -> None:
    """Print every row of Table 2 beside the three representations."""
    blank = " " * 31
    sys.stdout.write(
        "Table 2 beside the printed equations, C_p in J/(mol K). Each block: value, ratio to\n"
        "the table, difference in units of the last tabulated digit. * = outside the stated\n"
        "range of the equation.\n"
        "   T (K)     table |  Eq. (1)                         |  Eq. (2)                        "
        " |  Table 3 splines\n"
    )
    for temperature, printed, _ in table_2_rows():
        low = (
            cell(equation_1(temperature), printed, temperature <= EQUATION_1_UPPER_LIMIT)
            if temperature <= EQUATION_1_PRINTED_UP_TO
            else blank
        )
        high = (
            cell(
                equation_2(temperature),
                printed,
                EQUATION_2_LOWER_LIMIT <= temperature <= EQUATION_2_UPPER_LIMIT,
            )
            if EQUATION_2_PRINTED_FROM <= temperature <= EQUATION_2_PRINTED_UP_TO
            else blank
        )
        splines = (
            cell(spline(temperature), printed, True) if temperature >= SPLINE_LOWER_LIMIT else blank
        )
        sys.stdout.write(f"{temperature:8g} {printed:>9s} | {low} | {high} | {splines}\n")
    sys.stdout.write("\n")


def print_summary(name: str, rows: list[tuple[float, float, float]]) -> None:
    """Print the largest and the rms deviation of one representation inside its range."""
    worst = max(rows, key=lambda row: abs(row[1] - 1))
    rms = math.sqrt(sum((ratio - 1) ** 2 for _, ratio, _ in rows) / len(rows))
    not_rounding = [
        f"{row[0]:g} K ({row[2]:+.2f})" for row in rows if abs(row[2]) > ROUNDS_TO_TABLE
    ]
    sys.stdout.write(
        f"{name}: {len(rows)} rows, largest deviation {worst[1] - 1:+.3%} at {worst[0]:g} K, "
        f"rms {rms:.3%}\n  does not round to the table at: {', '.join(not_rounding) or 'none'}\n"
    )


def print_summaries() -> None:
    """Print the summary of each representation inside its stated range."""
    low, high, splines = [], [], []
    for temperature, printed, _ in table_2_rows():
        if temperature <= EQUATION_1_UPPER_LIMIT:
            low.append((temperature, *compared(equation_1(temperature), printed)))
        if EQUATION_2_LOWER_LIMIT <= temperature <= EQUATION_2_UPPER_LIMIT:
            high.append((temperature, *compared(equation_2(temperature), printed)))
        if temperature >= SPLINE_LOWER_LIMIT:
            splines.append((temperature, *compared(spline(temperature), printed)))
    print_summary("Eq. (1), 1 to 25 K", low)
    print_summary("Eq. (2), 25 to 300 K", high)
    print_summary(
        "Eq. (2), 35 to 300 K", [row for row in high if row[0] > EQUATION_1_PRINTED_UP_TO]
    )
    print_summary("Table 3 splines, 25 to 1300 K", splines)
    print_summary(
        "Table 3 splines, 25 to 400 K",
        [row for row in splines if row[0] <= EQUATION_2_PRINTED_UP_TO],
    )
    sys.stdout.write("\n")


def print_sheet_rows() -> None:
    """Print the temperatures of the sheet in J/(mol K) and in J/(kg K)."""
    table = {temperature: printed for temperature, printed, _ in table_2_rows()}
    per_mass = 1 / MOLAR_MASS_PRINTED
    sys.stdout.write(
        "The temperatures of the sheet. Equation: Eq. (1) up to 25 K, Eq. (2) above. The last\n"
        "four columns are in J/(kg K): three with 63.54 g, then the equation with 63.546 g.\n"
        "   T (K)     table   equation    ratio    splines    ratio |    table  equation   "
        "splines | equation\n"
    )
    for temperature in SHEET_TEMPERATURES:
        printed = table.get(temperature)
        computed = (
            equation_1(temperature)
            if temperature <= EQUATION_1_UPPER_LIMIT
            else equation_2(temperature)
        )
        by_spline = spline(temperature) if temperature >= SPLINE_LOWER_LIMIT else None
        molar = [
            f"{printed:>9s}" if printed else f"{'-':>9s}",
            f"{computed:10.5g}",
            f"{computed / float(printed):8.5f}" if printed else f"{'-':>8s}",
            f"{by_spline:10.5g}" if by_spline else f"{'-':>10s}",
            f"{by_spline / float(printed):8.5f}" if printed and by_spline else f"{'-':>8s}",
        ]
        by_mass = [
            f"{float(printed) * per_mass:8.5g}" if printed else f"{'-':>8s}",
            f"{computed * per_mass:9.5g}",
            f"{by_spline * per_mass:9.5g}" if by_spline else f"{'-':>9s}",
        ]
        sys.stdout.write(
            f"{temperature:8g} {' '.join(molar)} | {' '.join(by_mass)} | "
            f"{computed / STANDARD_ATOMIC_WEIGHT:8.5g}\n"
        )
    sys.stdout.write(
        f"\n1 J/(mol K) = {per_mass:.4f} J/(kg K) with 63.54 g and "
        f"{1 / STANDARD_ATOMIC_WEIGHT:.4f} J/(kg K) with 63.546 g: "
        f"{MOLAR_MASS_PRINTED / STANDARD_ATOMIC_WEIGHT - 1:+.4%}\n"
    )


def main() -> None:
    """Print the three comparisons."""
    print_all_rows()
    print_summaries()
    print_sheet_rows()


if __name__ == "__main__":
    main()
