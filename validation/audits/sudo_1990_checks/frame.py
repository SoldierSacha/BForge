"""Find the frame lines of a plot of Sudo et al. (1990) in a page render, for ``sudo_1990.md``.

The source is S. Sudo et al., Nucl. Fusion 30, 11 (1990), and the sheet is
``validation/audits/sudo_1990.md`` (section "Checked against the source itself"). It prints
the rows and the columns of a rectangle of the 600 dpi render of a PDF page (made by
``calib.page_render``) in which more than 40 % of the pixels are dark: the frame lines of a
plot. Run it from the repository root, with ``pdftoppm`` of Poppler on the path, with the PDF
page and the left, top, right and bottom edges of the rectangle in pixels::

    uv run python validation/audits/sudo_1990_checks/frame.py PAGE LEFT TOP RIGHT BOTTOM

The audit searched Figs. 7, 6, 8 and 9 with::

    uv run python validation/audits/sudo_1990_checks/frame.py 7 2700 500 4500 2500
    uv run python validation/audits/sudo_1990_checks/frame.py 7 820 4150 2200 4800
    uv run python validation/audits/sudo_1990_checks/frame.py 8 500 550 2300 2350
    uv run python validation/audits/sudo_1990_checks/frame.py 8 2650 4050 4450 5900
"""

import argparse
import sys

from calib import dark_pixels

# Fraction of dark pixels above which a row or a column is taken to be a frame line.
DARK_FRACTION = 0.4


def parse_arguments() -> argparse.Namespace:
    """Return the page and the rectangle given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("page", type=int, help="page of the PDF, counted from 1")
    for edge in ("left", "top", "right", "bottom"):
        parser.add_argument(edge, type=int, help=f"{edge} edge of the rectangle, in pixels")
    return parser.parse_args()


def main() -> None:
    """Print the rows and the columns of the rectangle that are mostly dark."""
    arguments = parse_arguments()
    dark = dark_pixels(arguments.page)[
        arguments.top : arguments.bottom, arguments.left : arguments.right
    ]
    row_counts = dark.sum(axis=1)
    column_counts = dark.sum(axis=0)
    frame_rows = [
        (arguments.top + i, int(count))
        for i, count in enumerate(row_counts)
        if count > DARK_FRACTION * dark.shape[1]
    ]
    frame_columns = [
        (arguments.left + j, int(count))
        for j, count in enumerate(column_counts)
        if count > DARK_FRACTION * dark.shape[0]
    ]
    sys.stdout.write(f"rows with > 40% dark: {frame_rows}\n")
    sys.stdout.write(f"cols with > 40% dark: {frame_columns}\n")


if __name__ == "__main__":
    main()
