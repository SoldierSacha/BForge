"""Palette, gridlines and axes of Fig. 5.9 of Gade (2019), for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself": the calibration of the axes of Fig. 5.9 on its gridlines). The calibration and the
palette colours that ``gade_figures.py`` holds agree with what it prints. Fig. 5.9 is read
from its embedded raster, PDF p. 100, which ``gade_figures.py`` extracts into
``output/audits/rebco_gade/`` if it is not there yet. It takes nothing from ``bforge``. Run
it from the repository root::

    uv run python validation/audits/rebco_gade_checks/palette.py

It prints the size of the raster in pixels, its 40 most common colours with their counts,
then the columns and rows of which more than 30 % of the pixels are grey (gridlines) and
those of which more than half are dark (axes).
"""

import sys
from collections import Counter

import numpy as np
from gade_figures import read_figure
from numpy.typing import NDArray


def lines_above(shares: NDArray[np.float64], threshold: float) -> list[int]:
    """Return the indices of the lines whose share of pixels is above a threshold.

    Parameters
    ----------
    shares : NDArray[np.float64]
        Share of the pixels of each column, or of each row, without unit.
    threshold : float
        Share that a line must exceed, without unit.

    Returns
    -------
    list[int]
        Index of each such line.
    """
    return [i for i in range(len(shares)) if shares[i] > threshold]


def main() -> None:
    """Print the most common colours of Fig. 5.9 and its grey and dark columns and rows."""
    image = read_figure("5.9")
    height, width, _ = image.shape
    sys.stdout.write(f"size {width} {height}\n")
    colour_counts = Counter(map(tuple, image.reshape(-1, 3)))
    for colour, count in colour_counts.most_common(40):
        sys.stdout.write(f"{colour} {count}\n")
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    grey = (np.abs(red - green) < 8) & (np.abs(green - blue) < 8) & (red < 200) & (red > 60)
    dark = image.sum(axis=2) < 150
    sys.stdout.write(f"grey columns {lines_above(grey[100:1250].mean(axis=0), 0.3)}\n")
    sys.stdout.write(f"grey rows {lines_above(grey[:, 300:1950].mean(axis=1), 0.3)}\n")
    sys.stdout.write(f"dark columns {lines_above(dark[20:1250].mean(axis=0), 0.5)}\n")
    sys.stdout.write(f"dark rows {lines_above(dark[:, 300:1950].mean(axis=1), 0.5)}\n")


if __name__ == "__main__":
    main()
