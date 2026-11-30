"""Trace the line y = x of a log-log plot of Sudo et al. (1990), for ``sudo_1990.md``.

The source is S. Sudo et al., Nucl. Fusion 30, 11 (1990), and the sheet is
``validation/audits/sudo_1990.md`` (section "Checked against the source itself", the line of
Fig. 7). At each abscissa it looks in the column of the 600 dpi render of a PDF page (made by
``calib.page_render``) for dark pixels within 40 rows of where y = x would be, and prints their
rows, the ordinate of their mean row and its ratio to the abscissa. Run it from the repository
root, with ``pdftoppm`` of Poppler on the path::

    uv run python validation/audits/sudo_1990_checks/diag.py PAGE CONFIG

CONFIG is a JSON object: ``xcal`` and ``ycal`` are the pixels and the values of the tick marks
of each axis (``ticks.py``), and ``xs`` the abscissae to trace. The audit traced Figs. 8 and 9
with::

    uv run python validation/audits/sudo_1990_checks/diag.py 8 '{
        "xcal": [[599, 1014.5, 1428.5, 1606, 2022.5, 2202], [0.02, 0.1, 0.5, 1, 5, 10]],
        "ycal": [[2288, 2040, 1853.5, 1421.5, 1239.5, 816, 626],
                 [0.02, 0.05, 0.1, 0.5, 1, 5, 10]],
        "xs": [0.03, 0.05, 0.1, 0.2, 0.5, 1.0, 2.5, 5, 8]}'
    uv run python validation/audits/sudo_1990_checks/diag.py 8 '{
        "xcal": [[2728, 3140, 3734, 4328], [0.0202, 0.1, 1, 10]],
        "ycal": [[5737, 5320.5, 4910, 4728.5, 4136.5], [0.0198, 0.1, 0.5, 1, 10]],
        "xs": [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 2.5, 5, 8]}'

It traced Fig. 7 with an earlier form of this tool that looked within 60 rows. This tool, with
the calibration of Fig. 7 in ``blobs.py``, prints the same rows and y/x at x = 0.03 to 5::

    uv run python validation/audits/sudo_1990_checks/diag.py 7 '{
        "xcal": [[2759, 3170.5, 3585.5, 3769, 4185, 4367], [0.02, 0.1, 0.5, 1, 5, 10]],
        "ycal": [[2236, 1987.5, 1798.5, 1364.5, 1181.5, 768, 583.5],
                 [0.02, 0.05, 0.1, 0.5, 1, 5, 10]],
        "xs": [0.03, 0.05, 0.1, 0.2, 0.5, 2.5, 3, 5, 8]}'
"""

import argparse
import json
import sys

import numpy as np
from calib import dark_pixels, log_axis

# Half-height, in rows, of the window searched around the expected row of the line.
WINDOW = 40


def parse_arguments() -> argparse.Namespace:
    """Return the page and the configuration given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("page", type=int, help="page of the PDF, counted from 1")
    parser.add_argument("config", type=json.loads, help="JSON object with xcal, ycal and xs")
    return parser.parse_args()


def main() -> None:
    """Print the rows of the line, its ordinate and y/x at each abscissa."""
    arguments = parse_arguments()
    config = arguments.config
    dark = dark_pixels(arguments.page)
    _, x_to_pixel = log_axis(*config["xcal"])
    y_to_data, y_to_pixel = log_axis(*config["ycal"])
    for x_value in config["xs"]:
        column = round(float(x_to_pixel(x_value)))
        expected_row = float(y_to_pixel(x_value))
        line_rows = [
            row
            for row in range(int(expected_row) - WINDOW, int(expected_row) + WINDOW)
            if dark[row, column]
        ]
        if not line_rows:
            sys.stdout.write(f"{x_value} none\n")
            continue
        centre = np.mean(line_rows)
        y_value = float(y_to_data(centre))
        sys.stdout.write(
            f"x={x_value:5}: rows {min(line_rows)}-{max(line_rows)}, y={y_value:.4f}, "
            f"y/x={y_value / x_value:.3f}\n"
        )


if __name__ == "__main__":
    main()
