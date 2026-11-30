"""Ticks, curve and blue marks of Fig. 3.9 of Gade (2019), for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself", "Figs. 3.8 and 3.9 against Fig. 5.9"). The calibration of the axes of Fig. 3.9 in
``fig39.py`` agrees with the ticks it prints. Fig. 3.9 is read from its embedded raster, PDF
p. 56, which ``gade_figures.py`` extracts into ``output/audits/rebco_gade/`` if it is not
there yet. It takes nothing from ``bforge``. Run it from the repository root::

    uv run python validation/audits/rebco_gade_checks/ticks39.py

It prints the columns of the ticks on the bottom and top axes and the rows of those on the
left and right axes. Then, for the black curve, the column, the first and last row and the
median row of its dark pixels in the first and last eight columns where it is found. Last,
the bounding box of the blue pixels (the operating-point star and dashed lines) and, for
each of rows 140 to 174 that has any, their first and last column and their number.
"""

import sys

import numpy as np
from gade_figures import Box, read_figure
from numpy.typing import NDArray

# Boxes of the ticks of the bottom, top, left and right axes, as (rows, columns).
BOTTOM_TICKS = np.s_[370:378, 97:609]
TOP_TICKS = np.s_[3:10, 97:609]
LEFT_TICKS = np.s_[4:378, 96:104]
RIGHT_TICKS = np.s_[4:378, 602:610]


def tick_columns(dark: NDArray[np.bool_], band: Box) -> list[int]:
    """Return the columns of a band in which at least four pixels are dark.

    Parameters
    ----------
    dark : NDArray[np.bool_]
        Dark pixels of the raster.
    band : Box
        Rows and columns of the band along a horizontal axis.

    Returns
    -------
    list[int]
        Columns of the raster.
    """
    return (np.where(dark[band].sum(axis=0) >= 4)[0] + band[1].start).tolist()


def tick_rows(dark: NDArray[np.bool_], band: Box) -> list[int]:
    """Return the rows of a band in which at least four pixels are dark.

    Parameters
    ----------
    dark : NDArray[np.bool_]
        Dark pixels of the raster.
    band : Box
        Rows and columns of the band along a vertical axis.

    Returns
    -------
    list[int]
        Rows of the raster.
    """
    return (np.where(dark[band].sum(axis=1) >= 4)[0] + band[0].start).tolist()


def curve_columns(brightness: NDArray[np.int_]) -> list[tuple[int, np.intp, np.intp, float]]:
    """Return the pixels darker than 350 in rows 5 to 376 of each of columns 100 to 604.

    Parameters
    ----------
    brightness : NDArray[np.int_]
        Sum of red, green and blue of each pixel.

    Returns
    -------
    list[tuple[int, np.intp, np.intp, float]]
        Column, first row, last row and median row, for each column that has any.
    """
    curve = []
    for column in range(100, 605):
        rows = np.where(brightness[5:377, column] < 350)[0] + 5
        if rows.size:
            curve.append((column, rows.min(), rows.max(), float(np.median(rows))))
    return curve


def print_blue(image: NDArray[np.int_]) -> None:
    """Print the bounding box of the blue pixels and their extent in each of rows 140 to 174.

    Parameters
    ----------
    image : NDArray[np.int_]
        RGB raster of Fig. 3.9, of shape ``(rows, columns, 3)``.
    """
    blue = (image[..., 2] > 150) & (image[..., 0] < 120) & (image[..., 1] < 120)
    blue_rows, blue_columns = np.where(blue)
    sys.stdout.write(
        f"blue pixels bbox {blue_columns.min()} {blue_columns.max()} "
        f"{blue_rows.min()} {blue_rows.max()}\n"
    )
    for row in range(140, 175):
        columns = np.where(blue[row])[0]
        if columns.size:
            sys.stdout.write(f"blue row {row} {columns.min()} {columns.max()} {columns.size}\n")


def main() -> None:
    """Print the ticks, the ends of the curve and the blue marks of Fig. 3.9."""
    image = read_figure("3.9")
    brightness = image.sum(axis=2)
    dark = brightness < 300
    sys.stdout.write(f"x tick cols {tick_columns(dark, BOTTOM_TICKS)}\n")
    sys.stdout.write(f"x top tick cols {tick_columns(dark, TOP_TICKS)}\n")
    sys.stdout.write(f"y tick rows {tick_rows(dark, LEFT_TICKS)}\n")
    sys.stdout.write(f"y right tick rows {tick_rows(dark, RIGHT_TICKS)}\n")
    curve = curve_columns(brightness)
    sys.stdout.write(f"curve first {curve[:8]}\n")
    sys.stdout.write(f"curve last {curve[-8:]}\n")
    print_blue(image)


if __name__ == "__main__":
    main()
