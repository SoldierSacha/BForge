"""The analytical line of Fig. 3a of Takayasu et al. (2010) read off its pixels.

The sheet is ``validation/audits/takayasu_2010.md``. Run it from the repository root with the
system Python, which has NumPy and Pillow::

    python3 -I validation/audits/takayasu_2010_checks/digitize_fig3a.py

It extracts the embedded images of page 7 (journal p. 342) of
``.reference/papers/takayasu_2010_torsion_strain.pdf`` with ``pdfimages -f 7 -l 7 -png`` into
``output/audits/takayasu_2010/`` and reads the first, ``fig3a-000.png`` (933 x 648 px).
Axis calibration was read off the gridlines of that image: twist pitch 0 mm at
column 151, 1000 mm at column 888.5; Ic/Ico 1.01 at row 35.5, 0.96 at row 514.
It prints the extent of the green line, its lowest pixel, the pitch in mm at which it
crosses given levels of Ic/Ico and its Ic/Ico at given pitches. It takes nothing from
``bforge``.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "takayasu_2010_torsion_strain.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "takayasu_2010"
IMAGE_PREFIX = OUTPUT_DIRECTORY / "fig3a"
IMAGE_PATH = OUTPUT_DIRECTORY / "fig3a-000.png"

X0_COLUMN, X1000_COLUMN = 151.0, 888.5
Y101_ROW, Y096_ROW = 35.5, 514.0


def extract_image() -> None:
    """Write the embedded images of page 7 of the paper to ``OUTPUT_DIRECTORY``."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["pdfimages", "-f", "7", "-l", "7", "-png", str(PDF_PATH), str(IMAGE_PREFIX)], check=True
    )


def pitch_of_column(column: float) -> float:
    """Return the twist pitch, in mm, of a column of the image."""
    return (column - X0_COLUMN) * 1000.0 / (X1000_COLUMN - X0_COLUMN)


def ratio_of_row(row: float) -> float:
    """Return Ic/Ico of a row of the image."""
    return 1.01 - (row - Y101_ROW) * 0.05 / (Y096_ROW - Y101_ROW)


def green_mask() -> np.ndarray:
    """Return the mask of the green pixels of the image."""
    pixels = np.asarray(Image.open(IMAGE_PATH).convert("RGB")).astype(int)
    red, green, blue = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    return (green > 80) & (green - red > 40) & (green - blue > 40)


def print_extent(is_green: np.ndarray) -> None:
    """Print the columns and rows the green line spans and its lowest pixel."""
    columns = np.where(is_green.any(axis=0))[0]
    sys.stdout.write(
        f"green columns {columns.min()} to {columns.max()} = pitch "
        f"{round(pitch_of_column(columns.min()), 1)} to "
        f"{round(pitch_of_column(columns.max()), 1)} mm\n"
    )
    rows_all = np.where(is_green.any(axis=1))[0]
    sys.stdout.write(
        f"green rows {rows_all.min()} to {rows_all.max()} = Ic/Ico "
        f"{round(ratio_of_row(rows_all.max()), 4)} to {round(ratio_of_row(rows_all.min()), 4)}\n"
    )
    # Lowest point of the line: the column of the lowest green pixel.
    lowest_row = rows_all.max()
    lowest_cols = np.where(is_green[lowest_row])[0]
    sys.stdout.write(
        f"lowest green pixel row {lowest_row} columns {lowest_cols} pitch "
        f"{[round(pitch_of_column(column), 1) for column in lowest_cols]}\n"
    )


def print_crossings(is_green: np.ndarray) -> None:
    """Print the pitch at which the centre of the green band crosses given levels."""
    for level in (0.965, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995, 0.999):
        row = round(Y101_ROW + (1.01 - level) * (Y096_ROW - Y101_ROW) / 0.05)
        cols = np.where(is_green[row])[0]
        if cols.size:
            sys.stdout.write(
                f"Ic/Ico={level}: green columns {cols.min()}-{cols.max()}, "
                f"pitch {pitch_of_column(cols.min()):.1f}-{pitch_of_column(cols.max()):.1f} mm, "
                f"centre {pitch_of_column(0.5 * (cols.min() + cols.max())):.1f} mm\n"
            )


def print_levels(is_green: np.ndarray) -> None:
    """Print Ic/Ico of the centre of the green band at given pitches."""
    for pitch in (100, 120, 150, 200, 300, 500, 800, 1000):
        column = round(X0_COLUMN + pitch * (X1000_COLUMN - X0_COLUMN) / 1000.0)
        rows = np.where(is_green[:, column])[0]
        if rows.size:
            sys.stdout.write(
                f"pitch {pitch} mm: rows {rows.min()}-{rows.max()}, "
                f"Ic/Ico centre {ratio_of_row(0.5 * (rows.min() + rows.max())):.4f}\n"
            )


def main() -> None:
    """Extract Fig. 3a and print where its green line runs."""
    extract_image()
    is_green = green_mask()
    print_extent(is_green)
    print_crossings(is_green)
    print_levels(is_green)


if __name__ == "__main__":
    main()
