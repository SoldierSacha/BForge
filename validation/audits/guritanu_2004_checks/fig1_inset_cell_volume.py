"""The lattice parameters of the inset of Fig. 1 of Guritanu et al. (2004) and the cell volume.

The sheet is ``validation/audits/guritanu_2004.md``. Run it from the repository root with the
system Python, which has NumPy and Pillow::

    python3 -I validation/audits/guritanu_2004_checks/fig1_inset_cell_volume.py

It extracts the embedded image of page 21 of
``.reference/papers/guritanu_2004_nb3sn_specific_heat.pdf`` with ``pdfimages -f 21 -l 21 -png``
into ``output/audits/guritanu_2004/`` as ``fig1-000.png`` (640 x 480 px, grey, stored as JPEG).
The axes of the inset were read off that image: the frame at 5.27 A is row 167 and the ticks
of 5.28 and 5.29 A are rows 104 and 39, so that one pixel is 0.00016 A; the frame at 0 K is
column 398 and the ticks of 20 and 40 K are columns 473 and 549.

The first markers, at 10 K, are a filled circle for a and an open circle for c, both about
column 436. The middle of a marker is the mean of the rows in which it is widest. It prints a
and c at 10 K, c / a - 1 beside the printed -0.0026 (p. 4), a / c beside the printed
1.0026 +- 0.0001 (Table I, p. 17), and the atomic volume a**2 c N_A / 8 beside the printed
11.085 +- 0.005 cm3/gat (Table I).

It also prints where the open circle labelled "293 K" is drawn, beside the printed
a = 5.293 +- 0.001 A. That circle sits on the upper right corner of the inset: the upper frame
hides its top and the arrow of the label touches its lower left. Its middle is therefore taken
as its lowest row right of the frame, less half of its width in the three rows about its
middle, less one half. The Avogadro constant is the CODATA value. It takes nothing from
``bforge``.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "guritanu_2004_nb3sn_specific_heat.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "guritanu_2004"
IMAGE_PREFIX = OUTPUT_DIRECTORY / "fig1"
IMAGE_PATH = OUTPUT_DIRECTORY / "fig1-000.png"

AVOGADRO = 6.02214076e23  # 1/mol
ATOMS_PER_CELL = 8
ROW_527, ROW_528, ROW_529 = 167.0, 104.0, 39.0
COLUMN_0K, COLUMN_20K, COLUMN_40K = 398.0, 473.0, 549.0
MARKER_COLUMNS = (430, 442)
A_MARKER_ROWS = (60, 78)
C_MARKER_ROWS = (148, 165)
ROOM_MARKER_COLUMNS = (600, 610)
ROOM_MARKER_WIDTH_ROWS = (9, 11)  # clear of the upper frame, row 7, and of the arrow, row 13
ROOM_MARKER_RIGHT_COLUMNS = (606, 610)  # right of the frame of the inset, column 605
ROOM_MARKER_ROWS = (8, 16)
DARK_BELOW = 128


def write(line: str) -> None:
    """Write one line to standard output."""
    sys.stdout.write(line + "\n")


def extract_image() -> None:
    """Write the embedded image of page 21 of the paper to ``OUTPUT_DIRECTORY``."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["pdfimages", "-f", "21", "-l", "21", "-png", str(PDF_PATH), str(IMAGE_PREFIX)], check=True
    )


def parameter_of_row(row: float) -> float:
    """Return the lattice parameter, in angstrom, of a row of the image."""
    return 5.27 + (ROW_527 - row) * 0.02 / (ROW_527 - ROW_529)


def widest_rows(is_dark: np.ndarray, rows: tuple[int, int], columns: tuple[int, int]) -> list[int]:
    """Return the rows of a window in which the dark pixels span the most columns."""
    spans = {}
    for row in range(rows[0], rows[1] + 1):
        dark_columns = np.where(is_dark[row, columns[0] : columns[1] + 1])[0]
        spans[row] = int(dark_columns.max() - dark_columns.min()) + 1 if dark_columns.size else 0
    widest = max(spans.values())
    return [row for row, span in spans.items() if span == widest]


def marker_parameter(is_dark: np.ndarray, rows: tuple[int, int], columns: tuple[int, int]) -> float:
    """Return the lattice parameter, in angstrom, at the middle of a marker."""
    return parameter_of_row(float(np.mean(widest_rows(is_dark, rows, columns))))


def room_marker_row(is_dark: np.ndarray) -> float:
    """Return the row of the middle of the circle labelled 293 K."""
    width_window = is_dark[
        ROOM_MARKER_WIDTH_ROWS[0] : ROOM_MARKER_WIDTH_ROWS[1] + 1,
        ROOM_MARKER_COLUMNS[0] : ROOM_MARKER_COLUMNS[1] + 1,
    ]
    dark_columns = np.where(width_window.any(axis=0))[0]
    width = int(dark_columns.max() - dark_columns.min()) + 1
    right_window = is_dark[
        ROOM_MARKER_ROWS[0] : ROOM_MARKER_ROWS[1] + 1,
        ROOM_MARKER_RIGHT_COLUMNS[0] : ROOM_MARKER_RIGHT_COLUMNS[1] + 1,
    ]
    lowest_row = int(np.where(right_window.any(axis=1))[0].max()) + ROOM_MARKER_ROWS[0]
    write(f"marker labelled 293 K: {width} px wide, lowest row {lowest_row}")
    return lowest_row - 0.5 * (width - 1)


def main() -> None:
    """Extract Fig. 1 and print the lattice parameters and the atomic volume at 10 K."""
    extract_image()
    is_dark = np.asarray(Image.open(IMAGE_PATH).convert("L")) < DARK_BELOW
    pixels_per_kelvin = (COLUMN_40K - COLUMN_0K) / 40.0
    write(f"rows per 0.01 A: {ROW_527 - ROW_528:.0f} and {ROW_528 - ROW_529:.0f}")
    write(f"first markers at column 436 = {(436 - COLUMN_0K) / pixels_per_kelvin:.1f} K")
    a_parameter = marker_parameter(is_dark, A_MARKER_ROWS, MARKER_COLUMNS)
    c_parameter = marker_parameter(is_dark, C_MARKER_ROWS, MARKER_COLUMNS)
    volume = a_parameter**2 * c_parameter * 1e-24 * AVOGADRO / ATOMS_PER_CELL
    write(f"a(10 K) = {a_parameter:.4f} A, c(10 K) = {c_parameter:.4f} A")
    write(f"c / a - 1 = {c_parameter / a_parameter - 1:.5f} (printed -0.0026)")
    write(f"a / c = {a_parameter / c_parameter:.5f} (printed 1.0026 +- 0.0001)")
    write(f"a^2 c N_A / 8 = {volume:.3f} cm3/gat (printed 11.085 +- 0.005)")
    one_pixel = parameter_of_row(0.0) - parameter_of_row(1.0)
    relative = one_pixel * (2.0 / a_parameter + 1.0 / c_parameter)
    write(f"one pixel = {one_pixel:.5f} A; on a and c together, {relative * volume:.3f} cm3/gat")
    room = parameter_of_row(room_marker_row(is_dark))
    write(f"marker labelled 293 K is drawn at {room:.4f} A (printed 5.293 +- 0.001)")
    write(f"upper frame of the inset, row 7 = {parameter_of_row(7.0):.4f} A")
    write(f"(5.293 / {room:.4f})^3 - 1 = {(5.293 / room) ** 3 - 1:.5f}")


if __name__ == "__main__":
    main()
