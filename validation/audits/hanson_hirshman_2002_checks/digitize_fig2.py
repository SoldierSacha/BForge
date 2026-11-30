"""Digitize the points of Fig. 2 of Hanson and Hirshman (2002), p. 4411.

The source is J. D. Hanson and S. P. Hirshman, Phys. Plasmas 9, 4410 (2002),
DOI 10.1063/1.1507589, and the sheet is ``validation/audits/hanson_hirshman_2002.md``
(section "Checked against the source itself"). It renders p. 4411, page 3 of
``.reference/papers/hanson_hirshman_2002_filament_segment.pdf``, at 300 dpi with ``pdftoppm`` into
``output/audits/hanson_hirshman_2002/``, finds the dots of Fig. 2 as connected sets of dark
pixels and prints them per window of +-0.15 decade around each power of ten, with a
least-squares fit of log10 of the relative error against log10 y. Run it from the repository
root, with ``pdftoppm`` of Poppler on the path::

    uv run python validation/audits/hanson_hirshman_2002_checks/digitize_fig2.py

Axis calibration from the tick marks found in the image: x (log10 y) from -7 at column
1550.5 to -2 at column 2175; relative error from 1e0 at row 236.5 to 1e-12 at row 790.5.
"""

import statistics
import subprocess
import sys
from pathlib import Path

from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PAPER = REPOSITORY_ROOT / ".reference" / "papers" / "hanson_hirshman_2002_filament_segment.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "hanson_hirshman_2002"
# Page 3 of the PDF is p. 4411 of the journal; the resolution is in dpi.
FIG2_PAGE = 3
RESOLUTION = 300
# Columns and rows of the pixels inside the axes, and the darkest grey level of a dot.
COLUMN_START, COLUMN_STOP, ROW_START, ROW_STOP = 1556, 2190, 230, 786
DARK_LEVEL = 128
# Columns of the ticks log10 y = -7 and -2, rows of the ticks err = 1e0 and 1e-12.
COLUMN_MINUS_7, COLUMN_MINUS_2 = 1550.5, 2175
ROW_ZERO, ROW_MINUS_12 = 236.5, 790.5
# Blobs of fewer pixels than this are taken to be noise, not dots.
SMALLEST_BLOB = 3

Pixel = tuple[int, int]


def render_page() -> Path:
    """Render p. 4411 of the paper at 300 dpi into the output directory and return its path."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_DIRECTORY / f"page-{FIG2_PAGE}-{RESOLUTION}dpi"
    subprocess.run(
        [
            "pdftoppm",
            "-r",
            str(RESOLUTION),
            "-f",
            str(FIG2_PAGE),
            "-l",
            str(FIG2_PAGE),
            "-singlefile",
            "-png",
            str(PAPER),
            str(stem),
        ],
        check=True,
    )
    return stem.with_suffix(".png")


def dark_pixels(image_path: Path) -> set[Pixel]:
    """Return the dark pixels inside the axes of Fig. 2, as (column, row)."""
    pixels = Image.open(image_path).convert("L").load()
    return {
        (column, row)
        for column in range(COLUMN_START, COLUMN_STOP)
        for row in range(ROW_START, ROW_STOP)
        if pixels[column, row] < DARK_LEVEL
    }


def blob_of(seed: Pixel, dark: set[Pixel], seen: set[Pixel]) -> list[Pixel]:
    """Return the dark pixels connected to ``seed``, adding them to ``seen``."""
    stack, component = [seed], []
    seen.add(seed)
    while stack:
        column, row = stack.pop()
        component.append((column, row))
        for column_step in (-1, 0, 1):
            for row_step in (-1, 0, 1):
                neighbour = (column + column_step, row + row_step)
                if neighbour in dark and neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
    return component


def blobs(dark: set[Pixel]) -> list[list[Pixel]]:
    """Return the sets of connected dark pixels, touching diagonally or side by side."""
    seen: set[Pixel] = set()
    found = []
    for pixel in dark:
        if pixel in seen:
            continue
        found.append(blob_of(pixel, dark, seen))
    return found


def digitized_points(found: list[list[Pixel]]) -> list[tuple[float, float, int]]:
    """Return log10 y, log10 of the relative error and the size of each blob's centroid."""
    points = []
    for component in found:
        if len(component) < SMALLEST_BLOB:
            continue
        column = sum(pixel[0] for pixel in component) / len(component)
        row = sum(pixel[1] for pixel in component) / len(component)
        log_y = -7 + (column - COLUMN_MINUS_7) / ((COLUMN_MINUS_2 - COLUMN_MINUS_7) / 5)
        log_err = 0 - (row - ROW_ZERO) / ((ROW_MINUS_12 - ROW_ZERO) / 12)
        points.append((log_y, log_err, len(component)))
    return points


def print_windows(points: list[tuple[float, float, int]]) -> None:
    """Print the digitized points per window of +-0.15 decade around each power of ten."""
    for decade in range(-7, -1):
        window = sorted(log_err for log_y, log_err, _ in points if abs(log_y - decade) <= 0.15)
        if window:
            sys.stdout.write(
                f"y ~ 1e{decade}: {len(window)} blobs, log10(err) from {window[0]:.2f} "
                f"to {window[-1]:.2f}, median {statistics.median(window):.2f}\n"
            )


def print_fit(points: list[tuple[float, float, int]]) -> None:
    """Print the range of the points and the least-squares line of log10 err against log10 y."""
    log_ys = [p[0] for p in points]
    sys.stdout.write(f"x range of the points: 1e{min(log_ys):.2f} to 1e{max(log_ys):.2f}\n")
    count = len(points)
    mean_x = sum(p[0] for p in points) / count
    mean_y = sum(p[1] for p in points) / count
    slope = sum((p[0] - mean_x) * (p[1] - mean_y) for p in points) / sum(
        (p[0] - mean_x) ** 2 for p in points
    )
    sys.stdout.write(
        f"fitted slope d log10(err) / d log10(y) = {slope:.2f}, "
        f"intercept at y=1e-2: {mean_y + slope * (-2 - mean_x):.2f}\n"
    )


def main() -> None:
    """Render p. 4411, digitize the dots of Fig. 2 and print their windows and fit."""
    points = digitized_points(blobs(dark_pixels(render_page())))
    sys.stdout.write(f"{len(points)} blobs (touching dots merge into one blob)\n")
    print_windows(points)
    print_fit(points)


if __name__ == "__main__":
    main()
