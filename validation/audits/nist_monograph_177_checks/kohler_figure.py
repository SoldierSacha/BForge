"""Eq. (8-7) of NIST Monograph 177 against the heavy line of its Fig. 8.14.

The sheet is ``validation/audits/nist_monograph_177.md``. Run it from the repository root
with the system Python, which has NumPy and Pillow, and with ``pdftoppm`` on the path::

    python3 -I validation/audits/nist_monograph_177_checks/kohler_figure.py

It renders page 323 (p. 8-27) of ``.reference/papers/simon_1992_nist_monograph_177.pdf`` at
350 dpi into ``output/audits/nist_monograph_177/``. Fig. 8.14 plots the fractional increase
in resistance, (R_T(B) - R_T(0)) / R_T(0), from 0.001 to 100, against the product
B R_273K(0) / R_T(0), from 10 T to 100 000 T, on logarithmic axes: a heavy line (the average
curve) inside a dotted band (the uncertainty).

Calibration, read off the render by summing dark pixels along short pieces of each grid
line: the grid lines 10, 100, 1000, 10 000 and 100 000 T are at columns 766.5, 1123.9, 1485.0,
1842.3 and 2202.4 at row 840 and at columns 760.0, 1119.5, 1481.0, 1840.0 and 2203.2 at row
2560; the grid lines 100, 10, 1, 0.1, 0.01 and 0.001 are at rows 806.1, 1161.5, 1518.4,
1876.0, 2236.2 and 2593.4 at column 800 and at rows 809.1, 1163.1, 1519.4, 1877.5, 2237.9 and
2591.8 at column 2180.

The heavy line is followed column by column from the column 1300, where it is the run of dark
pixels centred on row 1569.5: in each column the run of 9 to 22 pixels nearest the line
continued from the columns before it, leaving out the columns and rows within a line's width
of a grid line. It prints where the line starts and ends, the line beside Eq. (8-7) at given
products, the edges of the band at four products, and where Eq. (8-7) has its minimum. It
takes nothing from ``bforge``.
"""

import importlib.util
import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "simon_1992_nist_monograph_177.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "nist_monograph_177"
PAGE_PREFIX = OUTPUT_DIRECTORY / "fig_8_14_page"

LOG_PRODUCTS = (1.0, 2.0, 3.0, 4.0, 5.0)
COLUMNS_TOP = (766.5, 1123.9, 1485.0, 1842.3, 2202.4)
COLUMNS_BOTTOM = (760.0, 1119.5, 1481.0, 1840.0, 2203.2)
ROW_TOP, ROW_BOTTOM = 840.0, 2560.0
LOG_RATIOS = (2.0, 1.0, 0.0, -1.0, -2.0, -3.0)
ROWS_LEFT = (806.1, 1161.5, 1518.4, 1876.0, 2236.2, 2593.4)
ROWS_RIGHT = (809.1, 1163.1, 1519.4, 1877.5, 2237.9, 2591.8)
COLUMN_LEFT, COLUMN_RIGHT = 800.0, 2180.0
SEED_COLUMN, SEED_ROW = 1300, 1569.5
LINE_HEIGHTS = (9, 22)
GRID_CLEARANCE_COLUMNS, GRID_CLEARANCE_ROWS = 9.0, 12.0
MISSES_ALLOWED = 60
PRODUCTS = (11.0, 12.0, 15.0, 20.0, 30.0, 50.0, 70.0, 150.0, 200.0, 300.0, 500.0, 700.0)
PRODUCTS += (1500.0, 2000.0, 3000.0, 5000.0, 7000.0, 15000.0, 20000.0, 22000.0)
BAND_PRODUCTS = (10.5, 105.0, 1050.0, 10500.0)


def load_equations() -> ModuleType:
    """Return the module ``equations.py`` of this folder."""
    spec = importlib.util.spec_from_file_location(
        "equations", Path(__file__).with_name("equations.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grid_columns(row: float) -> np.ndarray:
    """Return the columns of the vertical grid lines at a row."""
    weight = (row - ROW_TOP) / (ROW_BOTTOM - ROW_TOP)
    return np.array(COLUMNS_TOP) + weight * (np.array(COLUMNS_BOTTOM) - np.array(COLUMNS_TOP))


def grid_rows(column: float) -> np.ndarray:
    """Return the rows of the horizontal grid lines at a column."""
    weight = (column - COLUMN_LEFT) / (COLUMN_RIGHT - COLUMN_LEFT)
    return np.array(ROWS_LEFT) + weight * (np.array(ROWS_RIGHT) - np.array(ROWS_LEFT))


def log_product(column: float, row: float) -> float:
    """Return log10 of the product B R_273K / R_T, in T, of a pixel."""
    return float(np.interp(column, grid_columns(row), LOG_PRODUCTS))


def log_ratio(column: float, row: float) -> float:
    """Return log10 of the fractional increase in resistance of a pixel."""
    return float(np.interp(row, grid_rows(column), LOG_RATIOS))


def dark_runs(is_dark: np.ndarray, column: int) -> list[tuple[float, int]]:
    """Return the centre row and the height of each run of dark pixels in a column."""
    first, last = round(ROWS_LEFT[0]) - 15, round(ROWS_LEFT[-1]) + 5
    padded = np.concatenate(([False], is_dark[first:last, column], [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [
        (first + 0.5 * (start + stop - 1), int(stop - start))
        for start, stop in zip(edges[0::2], edges[1::2], strict=True)
    ]


def follow_line(is_dark: np.ndarray, step: int) -> dict[int, float]:
    """Return the centre row of the heavy line in each column, going one way from the seed."""
    found = [(SEED_COLUMN, SEED_ROW)]
    column, misses = SEED_COLUMN, 0
    while COLUMNS_TOP[0] + 2 < column + step < COLUMNS_TOP[-1] - 2 and misses <= MISSES_ALLOWED:
        column += step
        recent = np.array(found[-40:])
        slope = np.polyfit(recent[:, 0], recent[:, 1], 1)[0] if len(found) >= 12 else -1.0
        expected = found[-1][1] + slope * (column - found[-1][0])
        near_grid = (
            np.abs(grid_columns(expected) - column).min() < GRID_CLEARANCE_COLUMNS
            or np.abs(grid_rows(column) - expected).min() < GRID_CLEARANCE_ROWS
        )
        candidates = [
            row
            for row, height in dark_runs(is_dark, column)
            if abs(row - expected) <= 5.0 and LINE_HEIGHTS[0] <= height <= LINE_HEIGHTS[1]
        ]
        if candidates and not near_grid:
            found.append((column, min(candidates, key=lambda row: abs(row - expected))))
            misses = 0
        else:
            misses += 1
    return dict(found)


def line_at(line: dict[int, float], product: float) -> float | None:
    """Return the fractional increase of the heavy line at a product in T."""
    columns = np.array(sorted(line))
    rows = np.array([line[column] for column in columns])
    target = math.log10(product)
    logs = np.array([log_product(c, r) for c, r in zip(columns, rows, strict=True)])
    near = np.abs(logs - target) <= 0.04
    if near.sum() < 8 or logs[near].min() > target or logs[near].max() < target:
        return None
    column = float(np.polyval(np.polyfit(logs[near], columns[near], 1), target))
    row = float(np.polyval(np.polyfit(columns[near], rows[near], 1), column))
    return 10.0 ** log_ratio(column, row)


def print_line(line: dict[int, float], equations: ModuleType) -> None:
    """Print the ends of the heavy line and the line beside Eq. (8-7)."""
    first, last = min(line), max(line)
    for label, column in (("starts", first), ("ends", last)):
        sys.stdout.write(
            f"heavy line {label} at B S = {10.0 ** log_product(column, line[column]):.4g} T, "
            f"dR/R = {10.0 ** log_ratio(column, line[column]):.4g}\n"
        )
    sys.stdout.write("B S [T]  heavy line  Eq. (8-7)  line / Eq.\n")
    for product in PRODUCTS:
        plotted = line_at(line, product)
        printed = equations.magnetoresistance_ratio(product)
        if plotted is None:
            sys.stdout.write(f"{product:7g}  not read (grid line or end)  {printed:.4g}\n")
        else:
            sys.stdout.write(
                f"{product:7g}  {plotted:.4g}  {printed:.4g}  {plotted / printed:.3f}\n"
            )


def print_band(is_dark: np.ndarray, equations: ModuleType) -> None:
    """Print the runs of dark pixels taller than the dots of the band at four products."""
    sys.stdout.write("band: runs of 6 px or more, as dR/R (height in px), and Eq. (8-7)\n")
    for product in BAND_PRODUCTS:
        column = round(float(np.interp(math.log10(product), LOG_PRODUCTS, grid_columns(1700.0))))
        runs = " ".join(
            f"{10.0 ** log_ratio(column, row):.3g}({height})"
            for row, height in dark_runs(is_dark, column)
            if height >= 6
        )
        printed = equations.magnetoresistance_ratio(product)
        sys.stdout.write(f"B S = {product:g} T: {runs}; Eq. (8-7) {printed:.3g}\n")


def print_minimum(equations: ModuleType) -> None:
    """Print where Eq. (8-7) has its minimum and its values below the plotted range."""
    logs = np.linspace(-3.0, 1.0, 400001)
    values = np.array([equations.kohler_log_ratio(value) for value in logs])
    lowest = logs[values.argmin()]
    sys.stdout.write(
        f"Eq. (8-7) has its minimum at B S = {10.0**lowest:.3f} T, "
        f"d rho / rho = {10.0 ** values.min():.5f}\n"
    )
    for product in (0.01, 0.03, 0.1, 1.0, 3.0, 10.0):
        sys.stdout.write(
            f"B S = {product:g} T: d rho / rho = {equations.magnetoresistance_ratio(product):.4g}\n"
        )


def main() -> None:
    """Render Fig. 8.14, follow its heavy line and compare it with Eq. (8-7)."""
    equations = load_equations()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    options = ["-r", "350", "-f", "323", "-l", "323", "-png", "-singlefile"]
    subprocess.run(["pdftoppm", *options, str(PDF_PATH), str(PAGE_PREFIX)], check=True)
    is_dark = np.asarray(Image.open(PAGE_PREFIX.with_suffix(".png")).convert("L")) < 128
    line = follow_line(is_dark, +1) | follow_line(is_dark, -1)
    sys.stdout.write(f"heavy line found in {len(line)} columns\n")
    print_line(line, equations)
    print_band(is_dark, equations)
    print_minimum(equations)


if __name__ == "__main__":
    main()
