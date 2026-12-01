"""The drafted band of Fig. 7.2 of NIST Monograph 177 against Eq. (7-1) and Table 7.3.

The sheet is ``validation/audits/nist_monograph_177.md``. Run it from the repository root
with the system Python, which has NumPy and Pillow, and with ``pdftoppm`` on the path::

    python3 -I validation/audits/nist_monograph_177_checks/specific_heat_figure.py

It renders page 245 (p. 7-15) of ``.reference/papers/simon_1992_nist_monograph_177.pdf`` at
350 dpi into ``output/audits/nist_monograph_177/``. Fig. 7.2 plots Cp in J/(kg K), from 0.1
to 1000, against the temperature from 4 K to 300 K on logarithmic axes: a centre curve
between the two edges of a band of two standard deviations.

Calibration, read off the render by summing dark pixels along short pieces of each grid
line: the grid lines 10 K and 100 K are at columns 901.0 and 1831.0; the grid lines 1000,
100, 10 and 1 J/(kg K) are at rows 859.6, 1220.0, 1586.0 and 1950.0 at column 560 and at rows
864.0, 1222.0, 1586.0 and 1948.1 at column 2250.

It prints, at given temperatures, every run of dark pixels in the column of that temperature
that is not a grid line (Cp and height in pixels; the three lines of the band are among
them, the centre curve the tallest), beside Eq. (7-1) with the printed coefficients and the
row of Table 7.3. It takes nothing from ``bforge``.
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
PAGE_PREFIX = OUTPUT_DIRECTORY / "fig_7_2_page"

COLUMN_10_K, COLUMN_100_K = 901.0, 1831.0
LOG_HEATS = (3.0, 2.0, 1.0, 0.0)
ROWS_LEFT = (859.6, 1220.0, 1586.0, 1950.0)
ROWS_RIGHT = (864.0, 1222.0, 1586.0, 1948.1)
COLUMN_LEFT, COLUMN_RIGHT = 560.0, 2250.0
GRID_CLEARANCE_ROWS = 6.0
# Temperature in K: the row of Table 7.3, J/(kg K).
TABLE_7_3_ROWS = {15: 3.13, 30: 26.3, 50: 90.6, 70: 164.0, 150: 333.0, 250: 372.0, 290: 376.0}


def load_equations() -> ModuleType:
    """Return the module ``equations.py`` of this folder."""
    spec = importlib.util.spec_from_file_location(
        "equations", Path(__file__).with_name("equations.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grid_rows(column: float) -> np.ndarray:
    """Return the rows of the horizontal grid lines at a column."""
    weight = (column - COLUMN_LEFT) / (COLUMN_RIGHT - COLUMN_LEFT)
    return np.array(ROWS_LEFT) + weight * (np.array(ROWS_RIGHT) - np.array(ROWS_LEFT))


def band_lines(is_dark: np.ndarray, column: int) -> list[tuple[float, int]]:
    """Return Cp and the height of each run of dark pixels between 1 and 1000 J/(kg K)."""
    rows = grid_rows(column)
    first, last = round(rows[0]) + 8, round(rows[-1]) - 8
    padded = np.concatenate(([False], is_dark[first:last, column], [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    lines = []
    for start, stop in zip(edges[0::2], edges[1::2], strict=True):
        row = first + 0.5 * (start + stop - 1)
        if np.abs(rows - row).min() > GRID_CLEARANCE_ROWS:
            lines.append((10.0 ** float(np.interp(row, rows, LOG_HEATS)), int(stop - start)))
    return lines


def main() -> None:
    """Render Fig. 7.2 and print its lines beside Eq. (7-1) and Table 7.3."""
    equations = load_equations()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    options = ["-r", "350", "-f", "245", "-l", "245", "-png", "-singlefile"]
    subprocess.run(["pdftoppm", *options, str(PDF_PATH), str(PAGE_PREFIX)], check=True)
    is_dark = np.asarray(Image.open(PAGE_PREFIX.with_suffix(".png")).convert("L")) < 128
    sys.stdout.write("T [K]  Eq. (7-1) as printed  Table 7.3  runs in Fig. 7.2, J/(kg K) (px)\n")
    for temperature, tabulated in TABLE_7_3_ROWS.items():
        decades = math.log10(temperature / 10.0)
        column = round(COLUMN_10_K + (COLUMN_100_K - COLUMN_10_K) * decades)
        printed = equations.specific_heat(temperature, equations.SPECIFIC_HEAT_COEFFICIENTS)
        runs = " ".join(f"{heat:.4g}({height})" for heat, height in band_lines(is_dark, column))
        sys.stdout.write(f"{temperature:5d}  {printed:.4g}  {tabulated:g}  {runs}\n")


if __name__ == "__main__":
    main()
