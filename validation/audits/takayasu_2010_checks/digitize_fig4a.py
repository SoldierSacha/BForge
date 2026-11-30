"""The analytical line of Fig. 4a of Takayasu et al. (2010) read off its pixels.

The sheet is ``validation/audits/takayasu_2010.md``. Run it from the repository root with the
system Python, which has NumPy and Pillow::

    python3 -I validation/audits/takayasu_2010_checks/digitize_fig4a.py

It extracts the embedded images of page 8 (journal p. 343) of
``.reference/papers/takayasu_2010_torsion_strain.pdf`` with ``pdfimages -f 8 -l 8 -png`` into
``output/audits/takayasu_2010/`` and reads the first, ``fig4a-000.png`` (1040 x 753 px).
Axis calibration off the gridlines: twist pitch 0 mm at column 156.5, 1200 mm at
column 988; Ic/Ico 1.1 at row 42.5, 0.7 at row 597.5. Red circles overlap the line near
200, 250, 300 and 400 mm. It prints, every 25 columns along the green line, the pitch in mm,
the rows of the line and Ic/Ico at its centre. It takes nothing from ``bforge``.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "takayasu_2010_torsion_strain.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "takayasu_2010"
IMAGE_PREFIX = OUTPUT_DIRECTORY / "fig4a"
IMAGE_PATH = OUTPUT_DIRECTORY / "fig4a-000.png"

X0_COLUMN, X1200_COLUMN = 156.5, 988.0
Y110_ROW, Y070_ROW = 42.5, 597.5


def extract_image() -> None:
    """Write the embedded images of page 8 of the paper to ``OUTPUT_DIRECTORY``."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["pdfimages", "-f", "8", "-l", "8", "-png", str(PDF_PATH), str(IMAGE_PREFIX)], check=True
    )


def main() -> None:
    """Extract Fig. 4a and print the pitch and Ic/Ico along its green line."""
    extract_image()
    pixels = np.asarray(Image.open(IMAGE_PATH).convert("RGB")).astype(int)
    red, green, blue = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    is_green = (green > 80) & (green - red > 40) & (green - blue > 40)
    # The legend.
    is_green[50:160, 440:1000] = False
    columns = np.where(is_green.any(axis=0))[0]
    for column in [*columns[:3], *range(columns[0] + 25, columns[-1], 25), columns[-1]]:
        rows = np.where(is_green[:, column])[0]
        pitch = (column - X0_COLUMN) * 1200.0 / (X1200_COLUMN - X0_COLUMN)
        ratio = 1.1 - (0.5 * (rows.min() + rows.max()) - Y110_ROW) * 0.4 / (Y070_ROW - Y110_ROW)
        sys.stdout.write(
            f"column {column}: pitch {pitch:6.1f} mm, rows {rows.min()}-{rows.max()}, "
            f"Ic/Ico {ratio:.4f}\n"
        )


if __name__ == "__main__":
    main()
