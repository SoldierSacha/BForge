"""Find the marks inside a log-log plot of Sudo et al. (1990), for ``sudo_1990.md``.

The source is S. Sudo et al., Nucl. Fusion 30, 11 (1990), and the sheet is
``validation/audits/sudo_1990.md`` (section "Checked against the source itself", the points of
Figs. 7 to 9). Inside the frame of a plot in the 600 dpi render of a PDF page (made by
``calib.page_render``), less a margin of 12 pixels, it blanks a band around the line y = x,
drawn in pixels through the calibration, and any masked rectangles (a legend), so that the
markers come apart from the line. It then labels the connected sets of dark pixels and prints,
for each set of at least ``minpx`` pixels and in order of abscissa, its centre in data units,
y/x, its width, height and pixel count, its centre in pixels and the ordinate of its top. Run it
from the repository root, with ``pdftoppm`` of Poppler on the path::

    uv run python validation/audits/sudo_1990_checks/blobs.py PAGE CONFIG

CONFIG is a JSON object: ``frame`` is the left, top, right and bottom frame line in pixels
(``frame.py``), ``xcal`` and ``ycal`` the pixels and the values of the tick marks of each axis
(``ticks.py``), ``band`` the half-height in rows of the band blanked around y = x (0 for none),
``mask`` a list of rectangles [left, top, right, bottom] in pixels to blank, and ``minpx`` the
smallest set kept (30 by default). The audit found the marks of Figs. 7, 8 and 9 with::

    uv run python validation/audits/sudo_1990_checks/blobs.py 7 '{
        "frame": [2759, 583, 4367, 2236],
        "xcal": [[2759, 3170.5, 3585.5, 3769, 4185, 4367], [0.02, 0.1, 0.5, 1, 5, 10]],
        "ycal": [[2236, 1987.5, 1798.5, 1364.5, 1181.5, 768, 583.5],
                 [0.02, 0.05, 0.1, 0.5, 1, 5, 10]],
        "band": 7, "mask": [[2800, 700, 3260, 1240]], "minpx": 30}'
    uv run python validation/audits/sudo_1990_checks/blobs.py 8 '{
        "frame": [599, 626, 2202, 2288],
        "xcal": [[599, 1014.5, 1428.5, 1606, 2022.5, 2202], [0.02, 0.1, 0.5, 1, 5, 10]],
        "ycal": [[2288, 2040, 1853.5, 1421.5, 1239.5, 816, 626],
                 [0.02, 0.05, 0.1, 0.5, 1, 5, 10]],
        "band": 7, "minpx": 100}'
    uv run python validation/audits/sudo_1990_checks/blobs.py 8 '{
        "frame": [2728, 4114, 4320, 5737],
        "xcal": [[2728, 3140, 3733.5, 4145.5, 4320], [0.0202, 0.1, 1, 5, 10]],
        "ycal": [[5737, 5320.5, 4910, 4728.5, 4114], [0.0198, 0.1, 0.5, 1, 10]],
        "band": 7, "minpx": 100, "mask": [[2740, 4130, 3200, 4720]]}'
"""

import argparse
import json
import sys
from typing import Any, NamedTuple

import numpy as np
from calib import Conversion, dark_pixels, log_axis
from numpy.typing import NDArray
from scipy import ndimage

# Pixels inside the frame lines that are left out, so that the frame is not taken for a mark.
FRAME_MARGIN = 12
SMALLEST_MARK = 30


class Mark(NamedTuple):
    """A connected set of dark pixels; marks sort by abscissa first."""

    x: float
    y: float
    width: int
    height: int
    pixel_count: int
    column: float
    row: float
    top_row: int


def parse_arguments() -> argparse.Namespace:
    """Return the page and the configuration given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("page", type=int, help="page of the PDF, counted from 1")
    parser.add_argument(
        "config", type=json.loads, help="JSON object with frame, xcal, ycal, band, mask, minpx"
    )
    return parser.parse_args()


def blank_diagonal(
    inside: NDArray[np.bool_], config: dict[str, Any], x_to_data: Conversion, y_to_pixel: Conversion
) -> None:
    """Blank, in place, the band of ``config["band"]`` rows on each side of the line y = x.

    Parameters
    ----------
    inside : numpy.ndarray
        Dark pixels inside the frame, less the margin.
    config : dict
        The configuration of the command line.
    x_to_data : callable
        Conversion of the x axis from pixels to values.
    y_to_pixel : callable
        Conversion of the y axis from values to pixels.
    """
    band = config.get("band", 0)
    if not band:
        return
    left, top = config["frame"][0], config["frame"][1]
    for j in range(inside.shape[1]):
        column = left + FRAME_MARGIN + j
        x_value = x_to_data(column)
        if np.isnan(x_value):
            continue
        row = y_to_pixel(x_value) - (top + FRAME_MARGIN)
        lowest, highest = int(row - band), int(row + band)
        inside[max(lowest, 0) : max(highest, 0), j] = False


def blank_masks(inside: NDArray[np.bool_], config: dict[str, Any]) -> None:
    """Blank, in place, the rectangles of ``config["mask"]``, given in pixels of the page."""
    left, top = config["frame"][0], config["frame"][1]
    for mask_left, mask_top, mask_right, mask_bottom in config.get("mask", []):
        inside[
            mask_top - top - FRAME_MARGIN : mask_bottom - top - FRAME_MARGIN,
            mask_left - left - FRAME_MARGIN : mask_right - left - FRAME_MARGIN,
        ] = False


def find_marks(
    inside: NDArray[np.bool_], config: dict[str, Any], x_to_data: Conversion, y_to_data: Conversion
) -> list[Mark]:
    """Return the connected sets of dark pixels of at least ``config["minpx"]`` pixels.

    Parameters
    ----------
    inside : numpy.ndarray
        Dark pixels inside the frame, less the margin, with the band and the masks blanked.
    config : dict
        The configuration of the command line.
    x_to_data : callable
        Conversion of the x axis from pixels to values.
    y_to_data : callable
        Conversion of the y axis from pixels to values.

    Returns
    -------
    list of Mark
        The marks, sorted by abscissa.
    """
    left, top = config["frame"][0], config["frame"][1]
    labels, _ = ndimage.label(inside, structure=np.ones((3, 3)))
    marks = []
    for label, (rows, columns) in enumerate(ndimage.find_objects(labels), 1):
        height = rows.stop - rows.start
        width = columns.stop - columns.start
        pixel_count = int((labels[rows, columns] == label).sum())
        if pixel_count < config.get("minpx", SMALLEST_MARK):
            continue
        centre_row = (rows.start + rows.stop - 1) / 2 + top + FRAME_MARGIN
        centre_column = (columns.start + columns.stop - 1) / 2 + left + FRAME_MARGIN
        top_row = rows.start + top + FRAME_MARGIN
        marks.append(
            Mark(
                x_to_data(centre_column),
                y_to_data(centre_row),
                width,
                height,
                pixel_count,
                centre_column,
                centre_row,
                top_row,
            )
        )
    marks.sort()
    return marks


def main() -> None:
    """Print each mark of the plot in data units and in pixels."""
    arguments = parse_arguments()
    config = arguments.config
    left, top, right, bottom = config["frame"]
    x_to_data, _ = log_axis(*config["xcal"])
    y_to_data, y_to_pixel = log_axis(*config["ycal"])
    inside = dark_pixels(arguments.page)[
        top + FRAME_MARGIN : bottom - FRAME_MARGIN, left + FRAME_MARGIN : right - FRAME_MARGIN
    ].copy()
    blank_diagonal(inside, config, x_to_data, y_to_pixel)
    blank_masks(inside, config)
    for mark in find_marks(inside, config, x_to_data, y_to_data):
        sys.stdout.write(
            f"x={mark.x:6.3f} y={mark.y:6.3f} y/x={mark.y / mark.x:5.2f}  w={mark.width:3d} "
            f"h={mark.height:4d} npx={mark.pixel_count:5d}  "
            f"px=({mark.column:.0f},{mark.row:.0f}) top_y={y_to_data(mark.top_row):.3f}\n"
        )


if __name__ == "__main__":
    main()
