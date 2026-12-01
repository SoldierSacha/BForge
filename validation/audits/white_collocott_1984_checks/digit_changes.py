"""Whether another digit in a coefficient of White and Collocott (1984) fits Table 2 better.

The sheet is ``validation/audits/white_collocott_1984.md``. Run it from the repository
root::

    uv run python validation/audits/white_collocott_1984_checks/digit_changes.py

It is plain Python, takes Table 2 from ``printed_values.py`` and nothing from ``bforge``.
The file is a scan, and a digit of a coefficient can be misread or misprinted. For Eq. (1),
with the rows of Table 2 from 1 to 25 K, and for Eq. (2), with the rows from 25 to 300 K,
it replaces each printed digit of each coefficient in turn by each of the nine other digits
and prints

- the root mean square and the largest deviation from Table 2 with the coefficients as
  read;
- how many of the changes lower the root mean square, and the five that lower it most. A
  misread digit would show as one change that brings the equation much closer to the table
  than the reading does;
- for each coefficient, the first digit, counted from the left, that the table cannot
  confirm: a change of it by one unit raises the root mean square by less than a tenth;
- for Eq. (1), the same against the first row of Table 3, whose ``a_0`` and ``a_1`` the
  paper says are the value and the first derivative of Eq. (1) at 25 K: a digit is
  confirmed where a change of it by one unit no longer rounds to the printed 0.962 97 or
  to the printed 12.4259.
"""

import math
import sys
from collections.abc import Callable

from printed_values import table_2_rows

Equation = Callable[[list[float], float], float]
Printed = tuple[tuple[str, int], ...]

# The coefficients as printed, as text. Eq. (1): mantissa and power of ten, in mJ/(mol K).
EQUATION_1_PRINTED: Printed = (
    ("6.9434", -1),
    ("4.7548", -2),
    ("1.6314", -6),
    ("9.4786", -8),
    ("-1.3639", -10),
    ("5.3898", -14),
)
# Eq. (2), in J/(mol K).
EQUATION_2_PRINTED: Printed = (
    ("4.89287", 0),
    ("-57.51701", 0),
    ("238.2039", 0),
    ("-345.4283", 0),
    ("275.8975", 0),
    ("-132.5425", 0),
    ("38.17399", 0),
    ("-6.07962", 0),
    ("0.4118687", 0),
)
CONFIRMED_ABOVE = 1.1
SHOWN = 5
# Table 3, first row: a_0 in J/(mol K) and a_1 in J/(mol K) for a step of 100 K, at 25 K.
FIRST_SPLINE_VALUE = "0.96297"
FIRST_SPLINE_SLOPE = "12.4259"
JOIN_TEMPERATURE = 25.0  # K


def values(printed: Printed) -> list[float]:
    """Return the coefficients that the printed text stands for."""
    return [float(mantissa) * 10.0**power for mantissa, power in printed]


def equation_1(coefficients: list[float], temperature: float) -> float:
    """Return Eq. (1) in J/(mol K) with the given coefficients in mJ/(mol K)."""
    return 1e-3 * sum(a * temperature ** (2 * i + 1) for i, a in enumerate(coefficients))


def equation_2(coefficients: list[float], temperature: float) -> float:
    """Return Eq. (2) in J/(mol K) with the given coefficients."""
    return sum(a * (temperature / 100) ** n for n, a in enumerate(coefficients))


def deviations(
    equation: Equation, coefficients: list[float], rows: list[tuple[float, float]]
) -> tuple[float, float]:
    """Return the root mean square and the largest relative deviation from the rows."""
    relative = [equation(coefficients, t) / tabulated - 1 for t, tabulated in rows]
    return math.sqrt(sum(r * r for r in relative) / len(relative)), max(abs(r) for r in relative)


def changed(printed: Printed, index: int, position: int, digit: str) -> list[float]:
    """Return the coefficients with one digit of one of them replaced."""
    mantissa, power = printed[index]
    altered = list(printed)
    altered[index] = (mantissa[:position] + digit + mantissa[position + 1 :], power)
    return values(tuple(altered))


def first_unconfirmed_digit(
    equation: Equation, printed: Printed, index: int, rows: list[tuple[float, float]]
) -> str:
    """Return which digit of a coefficient the table cannot tell from its neighbour."""
    baseline, _ = deviations(equation, values(printed), rows)
    mantissa = printed[index][0]
    count = 0
    for position, character in enumerate(mantissa):
        if not character.isdigit():
            continue
        count += 1
        neighbour = str(int(character) + 1) if character != "9" else "8"
        rms, _ = deviations(equation, changed(printed, index, position, neighbour), rows)
        if rms < CONFIRMED_ABOVE * baseline:
            return f"digit {count} of {sum(c.isdigit() for c in mantissa)}"
    return "none: every digit is confirmed"


def report(
    name: str, symbol: str, first_index: int, equation: Equation, printed: Printed, rows: list
) -> None:
    """Print what every change of one digit does to the agreement with Table 2."""
    baseline, largest = deviations(equation, values(printed), rows)
    sys.stdout.write(
        f"{name}, {len(rows)} rows of Table 2: rms {baseline:.3%}, largest {largest:.3%} as read\n"
    )
    trials = []
    for index, (mantissa, _) in enumerate(printed):
        for position, character in enumerate(mantissa):
            if not character.isdigit():
                continue
            for digit in "0123456789":
                if digit != character:
                    altered = changed(printed, index, position, digit)
                    rms, worst = deviations(equation, altered, rows)
                    label = f"{symbol}_{index + first_index}: {mantissa} -> "
                    label += mantissa[:position] + digit + mantissa[position + 1 :]
                    trials.append((rms, worst, label))
    better = sorted(trial for trial in trials if trial[0] < baseline)
    sys.stdout.write(f"  {len(trials)} changes of one digit, {len(better)} with a lower rms\n")
    for rms, worst, label in better[:SHOWN]:
        sys.stdout.write(f"    {label}: rms {rms:.3%}, largest {worst:.3%}\n")
    for index in range(len(printed)):
        unconfirmed = first_unconfirmed_digit(equation, printed, index, rows)
        sys.stdout.write(
            f"  {symbol}_{index + first_index} = {printed[index][0]}: first digit that the "
            f"table does not confirm: {unconfirmed}\n"
        )
    sys.stdout.write("\n")


def rounds_to_first_spline(coefficients: list[float]) -> bool:
    """Return whether Eq. (1) rounds to a_0 and a_1 of the first row of Table 3 at 25 K."""
    value = equation_1(coefficients, JOIN_TEMPERATURE)
    slope = 0.1 * sum(
        (2 * i + 1) * a * JOIN_TEMPERATURE ** (2 * i) for i, a in enumerate(coefficients)
    )
    return f"{value:.5f}" == FIRST_SPLINE_VALUE and f"{slope:.4f}" == FIRST_SPLINE_SLOPE


def report_first_spline() -> None:
    """Print which digits of Eq. (1) the first row of Table 3 confirms."""
    coefficients = values(EQUATION_1_PRINTED)
    slope = 0.1 * sum(
        (2 * i + 1) * a * JOIN_TEMPERATURE ** (2 * i) for i, a in enumerate(coefficients)
    )
    sys.stdout.write(
        f"Eq. (1) at 25 K as read: {equation_1(coefficients, JOIN_TEMPERATURE):.7f} J/(mol K) "
        f"and {slope:.6f} J/(mol K) for a step of 100 K; Table 3 prints {FIRST_SPLINE_VALUE} "
        f"and {FIRST_SPLINE_SLOPE}: rounds to both: {rounds_to_first_spline(coefficients)}\n"
    )
    for index, (mantissa, _) in enumerate(EQUATION_1_PRINTED):
        count, unconfirmed = 0, "none: every digit is confirmed"
        for position, character in enumerate(mantissa):
            if not character.isdigit():
                continue
            count += 1
            neighbours = [str(int(character) + step) for step in (-1, 1)]
            if any(
                len(digit) == 1
                and rounds_to_first_spline(changed(EQUATION_1_PRINTED, index, position, digit))
                for digit in neighbours
            ):
                unconfirmed = f"digit {count} of {sum(c.isdigit() for c in mantissa)}"
                break
        sys.stdout.write(
            f"  A_{index + 1} = {mantissa}: first digit that the first row of Table 3 does not "
            f"confirm: {unconfirmed}\n"
        )
    sys.stdout.write("\n")


def main() -> None:
    """Print the search for Eq. (1) and for Eq. (2)."""
    table = [(temperature, float(printed)) for temperature, printed, _ in table_2_rows()]
    low_rows = [row for row in table if row[0] <= 25]
    high_rows = [row for row in table if 25 <= row[0] <= 300]
    report("Eq. (1), 1 to 25 K", "A", 1, equation_1, EQUATION_1_PRINTED, low_rows)
    report_first_spline()
    report("Eq. (2), 25 to 300 K", "a", 0, equation_2, EQUATION_2_PRINTED, high_rows)


if __name__ == "__main__":
    main()
