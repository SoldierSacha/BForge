"""Find the tick marks of a plot of Sudo et al. (1990) in a page render, for ``sudo_1990.md``.

The source is S. Sudo et al., Nucl. Fusion 30, 11 (1990), and the sheet is
``validation/audits/sudo_1990.md`` (section "Checked against the source itself"). It takes a
thin strip of the 600 dpi render of a PDF page (made by ``calib.page_render``) beside an axis
and prints each run of columns (for the x axis) or of rows (for the y axis) in which at least
60 % of the strip is dark, as its first and last pixel and its centre: the tick marks. Run it
from the repository root, with ``pdftoppm`` of Poppler on the path::

    uv run python validation/audits/sudo_1990_checks/ticks.py PAGE AXIS A0 A1 B0 B1

For AXIS ``x`` the strip is rows A0 to A1 and the scan runs over columns B0 to B1; for ``y``
the strip is columns A0 to A1 and the scan runs over rows B0 to B1, the second pixel of each
pair being left out. The audit found the ticks of Figs. 7, 6, 8 and 9 with these arguments::

    7 x 2205 2230 2765 4362    7 x 2242 2262 2765 4362    (Fig. 7, bottom, inside and outside)
    7 y 2765 2790 590 2230     7 y 2730 2752 590 2230     (Fig. 7, left, inside and outside)
    7 y 880 900 4240 4800                                 (Fig. 6, left)
    8 x 2255 2282 606 2196     8 y 606 630 632 2282       (Fig. 8, bottom and left)
    8 x 5705 5730 2735 4315    8 y 2735 2758 4120 5730    (Fig. 9, bottom and left)
    8 x 5712 5730 2735 4315                               (Fig. 9, bottom, thinner strip)
"""

import argparse
import sys

import numpy as np
from calib import dark_pixels
from numpy.typing import NDArray

# Fraction of the strip that must be dark for a column or a row to belong to a tick mark.
DARK_FRACTION = 0.6


def parse_arguments() -> argparse.Namespace:
    """Return the page, the axis, the strip and the scan given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("page", type=int, help="page of the PDF, counted from 1")
    parser.add_argument("axis", choices=("x", "y"), help="axis beside which the strip lies")
    parser.add_argument("strip_start", type=int, help="first pixel of the strip")
    parser.add_argument("strip_stop", type=int, help="pixel after the last of the strip")
    parser.add_argument("scan_start", type=int, help="first pixel of the scan")
    parser.add_argument("scan_stop", type=int, help="pixel after the last of the scan")
    return parser.parse_args()


def dark_runs(
    dark_counts: NDArray[np.int64], threshold: float, scan_start: int
) -> list[tuple[int, int]]:
    """Return the runs of the scan whose dark count reaches the threshold.

    Parameters
    ----------
    dark_counts : numpy.ndarray
        Number of dark pixels of the strip at each pixel of the scan.
    threshold : float
        Smallest count of a pixel inside a run.
    scan_start : int
        Pixel of the render at which the scan starts.

    Returns
    -------
    list of tuple of int
        First and last pixel of each run, in pixels of the render.
    """
    runs = []
    start = None
    for i, count in enumerate(dark_counts):
        if count >= threshold and start is None:
            start = i
        if count < threshold and start is not None:
            runs.append((scan_start + start, scan_start + i - 1))
            start = None
    if start is not None:
        runs.append((scan_start + start, scan_start + len(dark_counts) - 1))
    return runs


def main() -> None:
    """Print the first pixel, the last pixel and the centre of each tick mark."""
    arguments = parse_arguments()
    dark = dark_pixels(arguments.page)
    if arguments.axis == "x":
        strip = dark[
            arguments.strip_start : arguments.strip_stop, arguments.scan_start : arguments.scan_stop
        ]
        dark_counts = strip.sum(axis=0)
    else:
        strip = dark[
            arguments.scan_start : arguments.scan_stop, arguments.strip_start : arguments.strip_stop
        ]
        dark_counts = strip.sum(axis=1)
    threshold = DARK_FRACTION * (arguments.strip_stop - arguments.strip_start)
    runs = dark_runs(dark_counts, threshold, arguments.scan_start)
    sys.stdout.write(f"{[(first, last, (first + last) / 2) for first, last in runs]}\n")


if __name__ == "__main__":
    main()
