"""Helpers shared by the figure tools of the Sudo et al. (1990) audit, for ``sudo_1990.md``.

The source is S. Sudo et al., Nucl. Fusion 30, 11 (1990), and the sheet is
``validation/audits/sudo_1990.md``. The tools beside this module (``frame.py``, ``ticks.py``,
``trace.py``, ``diag.py``, ``blobs.py`` and ``overlay.py``) import it; it is not run on its
own. It renders a page of ``.reference/papers/sudo_1990_confinement_density_limit.pdf`` at 600 dpi
with ``pdftoppm`` of Poppler into ``output/audits/sudo_1990/`` the first time a tool asks for
it, gives the dark pixels of the render, and converts between pixels and data on a log-log
plot, piecewise between tick marks. Figs. 6 and 7 are on PDF page 7 (journal p. 16), Figs. 8
and 9 on PDF page 8 (journal p. 17).
"""

import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PAPER = REPOSITORY_ROOT / ".reference" / "papers" / "sudo_1990_confinement_density_limit.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "sudo_1990"
# Resolution of the page renders, in dpi, and the grey level below which a pixel is dark.
RESOLUTION = 600
DARK_LEVEL = 128

Conversion = Callable[[ArrayLike], NDArray[np.float64]]


def page_render(page: int) -> Path:
    """Return the 600 dpi render of a page of the paper, rendering it if it does not exist.

    Parameters
    ----------
    page : int
        Page of the PDF, counted from 1 (journal page minus 9).

    Returns
    -------
    Path
        The PNG render, in ``output/audits/sudo_1990/``.
    """
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_DIRECTORY / f"page-{page:02d}-{RESOLUTION}dpi"
    render = stem.with_suffix(".png")
    if not render.exists():
        subprocess.run(
            [
                "pdftoppm",
                "-r",
                str(RESOLUTION),
                "-f",
                str(page),
                "-l",
                str(page),
                "-singlefile",
                "-png",
                str(PAPER),
                str(stem),
            ],
            check=True,
        )
    return render


def dark_pixels(page: int) -> NDArray[np.bool_]:
    """Return which pixels of the render of a page are darker than ``DARK_LEVEL``.

    Parameters
    ----------
    page : int
        Page of the PDF, counted from 1.

    Returns
    -------
    numpy.ndarray
        Boolean array indexed by row, then column, of the 600 dpi render.
    """
    return np.asarray(Image.open(page_render(page)).convert("L")) < DARK_LEVEL


def log_axis(tick_pixels: ArrayLike, tick_values: ArrayLike) -> tuple[Conversion, Conversion]:
    """Return the conversions between pixels and data of a logarithmic axis.

    The logarithm of the value is interpolated linearly between the tick marks.

    Parameters
    ----------
    tick_pixels : array_like
        Column or row of each tick mark, in pixels of the render.
    tick_values : array_like
        Value of each tick mark, in the unit of the axis.

    Returns
    -------
    tuple of callable
        The conversion from pixels to values, which gives ``nan`` outside the tick marks, and
        the conversion from values to pixels.
    """
    pixels = np.asarray(tick_pixels, float)
    logs = np.log10(np.asarray(tick_values, float))
    order = np.argsort(pixels)
    pixels, logs = pixels[order], logs[order]

    def to_data(pixel: ArrayLike) -> NDArray[np.float64]:
        return 10 ** np.interp(pixel, pixels, logs, left=np.nan, right=np.nan)

    def to_pixel(value: ArrayLike) -> NDArray[np.float64]:
        if logs[0] < logs[-1]:
            return np.interp(np.log10(value), logs, pixels)
        return np.interp(np.log10(value), logs[::-1], pixels[::-1])

    return to_data, to_pixel
