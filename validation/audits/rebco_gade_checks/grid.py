"""Gridlines and axes of a figure of Gade (2019), for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself"). The axes of Fig. 3.8 that ``gade_figures.py`` holds are at the dark columns and
rows that it prints for that figure. The figure is read from its embedded raster, which
``gade_figures.py`` extracts into ``output/audits/rebco_gade/`` if it is not there yet. It
takes nothing from ``bforge``. Run it from the repository root with the number of the
figure, ``3.8``, ``3.9`` or ``5.9``::

    uv run python validation/audits/rebco_gade_checks/grid.py 3.8

It prints the size of the raster in pixels, the columns and rows of which more than a
quarter of the pixels are grey (gridlines), and those of which more than 40 % are dark
(axes), each with that share.
"""

import argparse
import sys

import numpy as np
from gade_figures import FIGURE_RASTERS, read_figure
from numpy.typing import NDArray


def shares_above(shares: NDArray[np.float64], threshold: float) -> list[tuple[int, float]]:
    """Return the lines whose share of pixels is above a threshold, with that share.

    Parameters
    ----------
    shares : NDArray[np.float64]
        Share of the pixels of each column, or of each row, without unit.
    threshold : float
        Share that a line must exceed, without unit.

    Returns
    -------
    list[tuple[int, float]]
        Index of each such line and its share, rounded to two decimals.
    """
    return [(i, round(shares[i], 2)) for i in range(len(shares)) if shares[i] > threshold]


def main() -> None:
    """Print the grey and dark columns and rows of the figure named on the command line."""
    parser = argparse.ArgumentParser(description="Print the gridlines and axes of a figure.")
    parser.add_argument("figure", choices=sorted(FIGURE_RASTERS), help="number of the figure")
    image = read_figure(parser.parse_args().figure)
    height, width, _ = image.shape
    brightness = image.sum(axis=2)
    grey = (brightness < 600) & (brightness > 300) & (np.ptp(image, axis=2) < 25)
    dark = brightness < 200
    sys.stdout.write(f"size {width} {height}\n")
    sys.stdout.write(f"grey cols {shares_above(grey.mean(axis=0), 0.25)}\n")
    sys.stdout.write(f"grey rows {shares_above(grey.mean(axis=1), 0.25)}\n")
    sys.stdout.write(f"dark cols {shares_above(dark.mean(axis=0), 0.4)}\n")
    sys.stdout.write(f"dark rows {shares_above(dark.mean(axis=1), 0.4)}\n")


if __name__ == "__main__":
    main()
