"""Render the pages of NIST Technical Note 1334 (revised, 1998) that the audit read.

The sheet is ``validation/audits/nist_helium.md``. Run it from the repository root with the
system Python alone; it calls ``pdftoppm`` of Poppler::

    python3 -I validation/audits/nist_helium_checks/render_pages.py

It reads ``.reference/papers/arp_1998_helium_nist_tn_1334.pdf``, a scan of 156 pages whose
text layer is an optical reading with wrong digits (it gives the saturation pressure at
4.950 K on p. 20 as 0.1686 and 0.1866 MPa where the page prints 0.1886 twice), so the rows
that ``isobar_checks.py`` holds were read from these images. The page of the PDF is the
printed page plus 6.

Into ``output/audits/nist_helium/`` it writes, at 150 dpi, ``page-<pdf page>.png`` for the
title page, the revision notes (p. iv), the printed pages 1 to 3 (fixed points, the overlap
of the two state equations, Table 2), 18 and 20 (Appendix A, saturation), 23 (the format of
Appendix B), 34 (0.101325 MPa), 62 (0.500 MPa), 64 and 65 (0.600 MPa) and 66 (0.800 MPa), and
at 300 dpi the crops of the rows of pp. 34, 64 and 65 that were read digit by digit. It takes
nothing from ``bforge``.
"""

import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "arp_1998_helium_nist_tn_1334.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "nist_helium"

# Pages of the PDF rendered whole at 150 dpi.
FULL_PAGES = (3, 6, 7, 8, 9, 24, 26, 29, 40, 68, 70, 71, 72)
# Crops at 300 dpi: name, page of the PDF, left, top, width and height in pixels.
CROPS = (
    ("p034_rows_0p8_5p1", 40, 300, 380, 2100, 1000),
    ("p064_rows_2p1_5p1", 70, 340, 860, 2020, 440),
    ("p064_rows_5p3_15", 70, 340, 1290, 2020, 340),
    ("p064_rows_20_350", 70, 340, 1620, 2020, 640),
    ("p065_rows_3p3_15", 71, 200, 1030, 2040, 600),
    ("p065_rows_20_350", 71, 200, 1610, 2040, 640),
)


def render_full_page(page: int) -> None:
    """Write page ``page`` of the PDF at 150 dpi as ``page-<page>.png``."""
    subprocess.run(
        [
            "pdftoppm",
            "-r",
            "150",
            "-f",
            str(page),
            "-l",
            str(page),
            "-png",
            str(PDF_PATH),
            str(OUTPUT_DIRECTORY / "page"),
        ],
        check=True,
    )


def render_crop(name: str, page: int, left: int, top: int, width: int, height: int) -> None:
    """Write a crop of page ``page`` at 300 dpi; the box is in pixels of that rendering."""
    subprocess.run(
        [
            "pdftoppm",
            "-r",
            "300",
            "-f",
            str(page),
            "-l",
            str(page),
            "-x",
            str(left),
            "-y",
            str(top),
            "-W",
            str(width),
            "-H",
            str(height),
            "-png",
            str(PDF_PATH),
            str(OUTPUT_DIRECTORY / name),
        ],
        check=True,
    )


def main() -> None:
    """Render the pages and the crops and print the files written."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for page in FULL_PAGES:
        render_full_page(page)
    for crop in CROPS:
        render_crop(*crop)
    for path in sorted(OUTPUT_DIRECTORY.glob("*.png")):
        sys.stdout.write(f"{path.relative_to(REPOSITORY_ROOT)}\n")


if __name__ == "__main__":
    main()
