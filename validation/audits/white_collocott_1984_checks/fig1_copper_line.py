"""The copper line of Fig. 1 of White and Collocott (1984), read off its pixels.

The sheet is ``validation/audits/white_collocott_1984.md``. Run ``render_pages.py`` first,
then, from the repository root::

    uv run python validation/audits/white_collocott_1984_checks/fig1_copper_line.py

It needs NumPy and Pillow, takes the printed numbers from ``printed_values.py`` and nothing
from ``bforge``. Fig. 1, p. 1252, "The heat capacity of copper and tungsten", plots C in
J/(mol K) against the temperature from 0 to 3500 K. The line labelled "Cp(Cu)" is dashed
and is the uppermost of three from about 430 K; below that it runs in one line with the two
of tungsten. The figure is a coarse check: it resolves about 1% and shows no data points.

Calibration, read off the 600 dpi page and printed again here. The frame is turned by about
0.8 degrees: its left edge is centred on column ``1612.5 + 0.01583 (row - 800)`` and its
lower edge on row ``2095 - 0.0121 (column - 1700)``. The ticks of the lower edge, read 14
rows above it, are centred on columns 2235.5 (1000 K), 2842.5 (2000 K) and 3444.5 (3000 K),
and those of the left edge, read 14 columns right of it, on rows 1788.5 (10 J/(mol K)),
1485.5 (20), 1181 (30) and 876.5 (40). That is 0.6045 column for a kelvin and 30.4 rows for
a J/(mol K). The zero of the ordinate that the ticks give lies 3 rows (0.1 J/(mol K)) above
the centre of the lower edge, which is 5 rows thick: the readings use the ticks. The lines
are 7 to 9 rows thick (0.25 to 0.3 J/(mol K)).

It prints the centre of the uppermost line in a set of columns, as a temperature and a heat
capacity, beside the splines of Table 3, which follow Table 2 within 0.08%, and the end of
the dashed line.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from printed_values import spline

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PAGE_PATH = REPOSITORY_ROOT / "output" / "audits" / "white_collocott_1984" / "page_600-2.png"

INK_BELOW = 128
COLUMNS_FOR_A_KELVIN = 0.6045
ROWS_FOR_A_UNIT = 30.4
LEFT_EDGE_TILT = 0.01583  # columns for a row
LOWER_EDGE_TILT = -0.0121  # rows for a column
ORIGIN_COLUMN = 1631.2
ORIGIN_ROW = 2092.7
SEPARATE_FROM_COLUMN = 1880  # the copper line is apart from those of tungsten from here
LAST_COLUMN_OF_THE_LINE = 2416  # the label "Cp(Cu)" starts at column 2436
FIRST_ROW, LAST_ROW = 900, 2000
LINES_WHERE_SEPARATE = 3
COLUMNS = (1700, 1740, 1800, 1840, 1980, 2040, 2120, 2180, 2220, 2280, 2320, 2360, 2400)


def ink_runs(ink: np.ndarray, offset: int) -> list[tuple[int, int]]:
    """Return the first and the last index of each run of ink along a line of pixels."""
    padded = np.concatenate(([False], ink, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [
        (int(start) + offset, int(stop) - 1 + offset)
        for start, stop in zip(edges[::2], edges[1::2], strict=True)
    ]


def to_plot(column: float, row: float) -> tuple[float, float]:
    """Return the temperature in K and the heat capacity in J/(mol K) of a pixel."""
    axes = np.array(
        [
            [COLUMNS_FOR_A_KELVIN, -ROWS_FOR_A_UNIT * LEFT_EDGE_TILT],
            [COLUMNS_FOR_A_KELVIN * LOWER_EDGE_TILT, -ROWS_FOR_A_UNIT],
        ]
    )
    temperature, heat_capacity = np.linalg.solve(
        axes, np.array([column - ORIGIN_COLUMN, row - ORIGIN_ROW])
    )
    return float(temperature), float(heat_capacity)


def main() -> None:
    """Print the readings of the copper line beside the splines of Table 3."""
    with Image.open(PAGE_PATH) as page:
        ink = np.asarray(page.convert("L")) < INK_BELOW
    sys.stdout.write(
        "Fig. 1, uppermost line: T (K), C read (J/(mol K)), splines of Table 3, ratio\n"
    )
    for column in COLUMNS:
        runs = ink_runs(ink[FIRST_ROW:LAST_ROW, column], FIRST_ROW)
        if column >= SEPARATE_FROM_COLUMN and len(runs) < LINES_WHERE_SEPARATE:
            sys.stdout.write(f"  column {column}: no dash of the copper line\n")
            continue
        first, last = runs[0]
        temperature, heat_capacity = to_plot(column, 0.5 * (first + last))
        note = "" if column >= SEPARATE_FROM_COLUMN else "  (one line with tungsten)"
        sys.stdout.write(
            f"  {temperature:6.0f}  {heat_capacity:6.2f}  {spline(temperature):6.2f}  "
            f"{heat_capacity / spline(temperature):.3f}  rows {first} to {last}{note}\n"
        )
    for column in range(LAST_COLUMN_OF_THE_LINE, SEPARATE_FROM_COLUMN, -1):
        runs = ink_runs(ink[FIRST_ROW:LAST_ROW, column], FIRST_ROW)
        if len(runs) >= LINES_WHERE_SEPARATE:
            first, last = runs[0]
            temperature, heat_capacity = to_plot(column, 0.5 * (first + last))
            sys.stdout.write(
                f"The dashed line ends in column {column}, rows {first} to {last}: "
                f"{temperature:.0f} K, {heat_capacity:.2f} J/(mol K). Table 2 ends at 1300 K "
                "with 32.16.\n"
            )
            break
    lower_edge = ink_runs(ink[2060:2110, 1700], 2060)
    sys.stdout.write(
        f"Lower edge of the frame in column 1700: rows {lower_edge[0][0]} to {lower_edge[0][1]}, "
        f"which reads {to_plot(1700, 0.5 * sum(lower_edge[0]))[1]:+.2f} J/(mol K)\n"
    )


if __name__ == "__main__":
    main()
