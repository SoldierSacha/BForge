"""Read a time trace of Sudo et al. (1990) from a page render, for ``sudo_1990.md``.

The source is S. Sudo et al., Nucl. Fusion 30, 11 (1990), and the sheet is
``validation/audits/sudo_1990.md`` (section "Checked against the source itself", Fig. 6). For
each column of a range of the 600 dpi render of a PDF page (made by ``calib.page_render``) it
takes the centre of the first run of dark pixels below a start row, converts it to a value
linearly between two calibration rows, and prints the number of columns, the smallest, the
largest and the median value, and the value at five fractions of the span. Run it from the
repository root, with ``pdftoppm`` of Poppler on the path::

    uv run python validation/audits/sudo_1990_checks/trace.py PAGE C0 C1 R0 R1 RU VU RL VL

The trace is read in columns C0 to C1 and rows R0 to R1, the second of each pair being left
out, and the value is VU at row RU and VL at row RL. The audit read the density plateau of
Fig. 6, with the tick marks at rows 4290.5 and 4443.5 that ``ticks.py`` found taken as 2 and
1, with the arguments::

    7 1460 1880 4240 4580 4290.5 2 4443.5 1
"""

import argparse
import sys

import numpy as np
from calib import dark_pixels
from numpy.typing import NDArray

# Fractions of the span of columns at which a value is printed.
FRACTIONS = [0, 0.25, 0.5, 0.75, 1.0]


def parse_arguments() -> argparse.Namespace:
    """Return the page, the columns, the rows and the calibration given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("page", type=int, help="page of the PDF, counted from 1")
    parser.add_argument("first_column", type=int, help="first column of the trace")
    parser.add_argument("stop_column", type=int, help="column after the last of the trace")
    parser.add_argument("first_row", type=int, help="row at which the search starts")
    parser.add_argument("stop_row", type=int, help="row after the last of the search")
    parser.add_argument("upper_row", type=float, help="row of the upper calibration tick")
    parser.add_argument("upper_value", type=float, help="value of the upper calibration tick")
    parser.add_argument("lower_row", type=float, help="row of the lower calibration tick")
    parser.add_argument("lower_value", type=float, help="value of the lower calibration tick")
    return parser.parse_args()


def first_run_centre(column: NDArray[np.bool_]) -> float | None:
    """Return the centre of the first run of dark pixels of a column, or None if it has none.

    Parameters
    ----------
    column : numpy.ndarray
        Dark pixels of the column, from the start row down.

    Returns
    -------
    float or None
        Centre of the run, in pixels from the start row.
    """
    dark_indices = np.flatnonzero(column)
    if dark_indices.size == 0:
        return None
    start = dark_indices[0]
    end = start
    while end + 1 < column.size and column[end + 1]:
        end += 1
    return (start + end) / 2


def main() -> None:
    """Print the statistics of the trace and its value at five fractions of the span."""
    arguments = parse_arguments()
    dark = dark_pixels(arguments.page)
    trace_values = []
    for column in range(arguments.first_column, arguments.stop_column):
        centre = first_run_centre(dark[arguments.first_row : arguments.stop_row, column])
        if centre is None:
            continue
        row = arguments.first_row + centre
        trace_values.append(
            arguments.upper_value
            + (row - arguments.upper_row)
            * (arguments.lower_value - arguments.upper_value)
            / (arguments.lower_row - arguments.upper_row)
        )
    values = np.array(trace_values)
    sys.stdout.write(
        f"n={values.size} min={values.min():.3f} max={values.max():.3f} "
        f"median={np.median(values):.3f}\n"
    )
    for fraction in FRACTIONS:
        i = int(fraction * (values.size - 1))
        sys.stdout.write(f"  at fraction {fraction:.2f} of the span: {values[i]:.3f}\n")


if __name__ == "__main__":
    main()
