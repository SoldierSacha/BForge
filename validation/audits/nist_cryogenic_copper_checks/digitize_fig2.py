"""The copper line of Fig. 2 of Marquardt, Le and Radebaugh (2000), read off its pixels.

The sheet is ``validation/audits/nist_cryogenic_copper.md``. Run it from the repository
root, with ``pdfimages`` of Poppler on the path::

    uv run python validation/audits/nist_cryogenic_copper_checks/digitize_fig2.py

It extracts the embedded image of page 4 of
``.reference/papers/marquardt_2000_cryogenic_material_properties.pdf`` into
``output/audits/nist_cryogenic_copper/``. The image, ``fig2-000.png``, is Fig. 2, "Specific
heat of various materials", as a mask of 1755 x 1254 pixels in which ink is white. It takes
nothing from ``bforge``. ``render_pages.py`` renders the page itself.

Calibration, read off that image and printed again by this script: the frame is three pixels
thick, as the copper line is where it is flat, with its centre at columns 223 (1 K) and
1722 and at rows 24 (1000 J/(kg K)) and 1073 (0.1 J/(kg K)). The decade ticks, two pixels
thick, are centred at columns 222.5, 827.5 and 1432.5 and at rows 23.5, 285.5, 547.5, 810.5
and 1072.5, half a pixel from the frame. The scale used is the spacing of the ticks, 605
columns and 262.25 rows for a decade, from the centres of the frame. One row is 0.88% in
specific heat and one column is 0.38% in temperature.

The solid line labelled "OFCH Copper" is the lowest curve at 300 K. It is followed from
there to the left by the lower edge of its ink, which no other curve touches from below. The
line is three pixels wide across its direction, so a column of it is ``3 sqrt(1 + s^2)``
pixels high where its slope is ``s`` rows per column, the slope being that of the lower edge
over 16 columns. A column counts as clean where the ink is at most 0.6 pixel higher than
that: higher ink is a crossing with a leader line or a dashed curve, one of which runs along
the line from 62 to 73 K. The script prints

- the calibration;
- the ends of the line and the zigzag at its low end;
- at each temperature of the sheet, the median reading of the clean columns within three
  columns, beside the fit with the coefficients of the page (d = -18.996) and with those of
  Table 2 of the paper (d = -18.99640), with the difference in rows;
- the median of the ratio of the reading to each fit in five bands of temperature, with
  the lowest and the highest ratio to the fit of the paper;
- the coefficient ``d`` that a least-squares fit of the line gives when the other
  coefficients are those of the paper and a constant offset in rows is left free.

It also writes ``fig2_overlay.png`` there: the figure enlarged three times with the centres
that were read in red, the fit of the paper in blue and the fit of the page in green.
"""

import math
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = (
    REPOSITORY_ROOT / ".reference" / "papers" / "marquardt_2000_cryogenic_material_properties.pdf"
)
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "nist_cryogenic_copper"
IMAGE_PATH = OUTPUT_DIRECTORY / "fig2-000.png"

COLUMN_OF_1_KELVIN = 223.0
COLUMNS_PER_DECADE = 605.0
ROW_OF_1000 = 24.0
ROWS_PER_DECADE = 262.25
FIRST_ROW_INSIDE, LAST_ROW_INSIDE = 26, 1071
RIGHT_START_COLUMN, RIGHT_START_ROW = 1720, 134
LAST_SMOOTH_COLUMN = 604
ZIGZAG_COLUMNS = range(584, 606)
WINDOW_HALF_WIDTH = 3
LINE_WIDTH = 3.0
SLOPE_HALF_SPAN = 8
THICKNESS_MARGIN = 0.6
OVERLAY_SCALE = 3
OVERLAY_PATH = OUTPUT_DIRECTORY / "fig2_overlay.png"

PAGE_COEFFICIENTS = (-1.91844, -0.15973, 8.61013, -18.996, 21.9661, -12.7328, 3.54322, -0.3797)
PAPER_COEFFICIENTS = (-1.91844, -0.15973, 8.61013, -18.9964, 21.9661, -12.7328, 3.54322, -0.3797)
TEMPERATURES = (4.3, 5, 7, 10, 20, 30, 50, 77, 100, 150, 200, 250, 298)
BANDS = ((4.3, 10), (10, 30), (30, 100), (100, 200), (200, 300))


def fit(coefficients: tuple[float, ...], temperature: float) -> float:
    """Return the curve fit of the specific heat, in J/(kg K), at a temperature in K."""
    log_temperature = math.log10(temperature)
    return 10 ** sum(c * log_temperature**k for k, c in enumerate(coefficients))


def temperature_of_column(column: float) -> float:
    """Return the temperature, in K, of a column of the image."""
    return 10 ** ((column - COLUMN_OF_1_KELVIN) / COLUMNS_PER_DECADE)


def column_of_temperature(temperature: float) -> float:
    """Return the column of the image of a temperature in K."""
    return COLUMN_OF_1_KELVIN + COLUMNS_PER_DECADE * math.log10(temperature)


def specific_heat_of_row(row: float) -> float:
    """Return the specific heat, in J/(kg K), of a row of the image."""
    return 10 ** (3.0 - (row - ROW_OF_1000) / ROWS_PER_DECADE)


def row_of_specific_heat(specific_heat: float) -> float:
    """Return the row of the image of a specific heat in J/(kg K)."""
    return ROW_OF_1000 + ROWS_PER_DECADE * (3.0 - math.log10(specific_heat))


def extract_figure() -> np.ndarray:
    """Extract Fig. 2 from page 4 and return its ink as a boolean array."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure_prefix = str(OUTPUT_DIRECTORY / "fig2")
    subprocess.run(
        ["pdfimages", "-f", "4", "-l", "4", "-png", str(PDF_PATH), figure_prefix], check=True
    )
    return np.asarray(Image.open(IMAGE_PATH).convert("L")) > 127


def runs_of(line: np.ndarray, first: int, last: int) -> list[tuple[int, int]]:
    """Return the first and last index of each run of ink of a line of pixels."""
    indices = np.flatnonzero(line[first : last + 1]) + first
    if indices.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.concatenate(([indices[0]], indices[breaks + 1]))
    ends = np.concatenate((indices[breaks], [indices[-1]]))
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]


def print_calibration(ink: np.ndarray) -> None:
    """Print the frame and the decade ticks as they are found in the image."""
    frame_rows = np.flatnonzero(ink.sum(axis=1) > 1000)
    frame_columns = np.flatnonzero(ink.sum(axis=0) > 700)
    sys.stdout.write(f"image {ink.shape[1]} x {ink.shape[0]} pixels\n")
    sys.stdout.write(f"rows of the frame: {frame_rows.tolist()}\n")
    sys.stdout.write(f"columns of the frame: {frame_columns.tolist()}\n")
    sys.stdout.write(f"decade ticks below the frame, row 1095: {runs_of(ink[1095, :], 0, 1754)}\n")
    sys.stdout.write(
        f"decade ticks left of the frame, column 210: {runs_of(ink[:, 210], 0, 1253)}\n"
    )
    sys.stdout.write(
        f"right edge of the frame, column 1722: {temperature_of_column(1722.0):.1f} K; "
        f"one row is {10 ** (1 / ROWS_PER_DECADE) - 1:.2%} in specific heat, one column "
        f"{10 ** (1 / COLUMNS_PER_DECADE) - 1:.2%} in temperature\n\n"
    )


def trace_line(ink: np.ndarray) -> dict[int, tuple[int, int]]:
    """Follow the copper line from 300 K to the left by the lower edge of its ink."""
    trace: dict[int, tuple[int, int]] = {}
    lower_edges = [float(RIGHT_START_ROW), float(RIGHT_START_ROW)]
    for column in range(RIGHT_START_COLUMN, LAST_SMOOTH_COLUMN - 1, -1):
        predicted = 2 * lower_edges[-1] - lower_edges[-2]
        runs = runs_of(ink[:, column], FIRST_ROW_INSIDE, LAST_ROW_INSIDE)
        top, bottom = min(runs, key=lambda run: abs(run[1] - predicted))
        trace[column] = (top, bottom)
        lower_edges = [lower_edges[-1], float(bottom)]
    return trace


def clean_centres(trace: dict[int, tuple[int, int]]) -> dict[int, float]:
    """Return the centre row of the columns whose ink is as thick as the line alone."""
    centres: dict[int, float] = {}
    for column, (top, bottom) in trace.items():
        left = max(column - SLOPE_HALF_SPAN, LAST_SMOOTH_COLUMN)
        right = min(column + SLOPE_HALF_SPAN, RIGHT_START_COLUMN)
        slope = (trace[left][1] - trace[right][1]) / (right - left)
        expected_thickness = LINE_WIDTH * math.hypot(1.0, slope)
        if bottom - top + 1 <= expected_thickness + THICKNESS_MARGIN:
            centres[column] = (top + bottom) / 2
    return centres


def print_ends(ink: np.ndarray, trace: dict[int, tuple[int, int]]) -> None:
    """Print where the line ends and the rows of the zigzag at its low end."""
    top, bottom = trace[RIGHT_START_COLUMN]
    sys.stdout.write(
        f"high end: column {RIGHT_START_COLUMN}, {temperature_of_column(RIGHT_START_COLUMN):.1f} "
        f"K, rows {top} to {bottom}, {specific_heat_of_row(bottom):.1f} to "
        f"{specific_heat_of_row(top):.1f} J/(kg K); the line runs into the frame\n"
    )
    sys.stdout.write("low end, column by column: T in K, rows of ink, specific heat, paper fit\n")
    for column in ZIGZAG_COLUMNS:
        runs = [run for run in runs_of(ink[:, column], 1000, LAST_ROW_INSIDE) if run[1] > 1030]
        temperature = temperature_of_column(column)
        spans = ", ".join(
            f"rows {top}-{bottom} = {specific_heat_of_row(bottom):.4f}-"
            f"{specific_heat_of_row(top):.4f}"
            for top, bottom in runs
        )
        sys.stdout.write(
            f"  column {column}  {temperature:.3f} K  {spans or 'no ink'}  "
            f"fit {fit(PAPER_COEFFICIENTS, temperature):.4f}\n"
        )
    sys.stdout.write("\n")


def row_offsets(
    centres: dict[int, float], columns: list[int], coefficients: tuple[float, ...]
) -> float:
    """Return the median distance, in rows, of the reading below a fit."""
    return statistics.median(
        centres[column] - row_of_specific_heat(fit(coefficients, temperature_of_column(column)))
        for column in columns
    )


def print_readings(centres: dict[int, float]) -> None:
    """Print the reading of the line beside both fits at each temperature of the sheet."""
    sys.stdout.write(
        "   T (K)  columns  read      page fit  read/page  rows   paper fit  read/paper  rows\n"
    )
    for target in TEMPERATURES:
        middle = round(column_of_temperature(target))
        window = range(middle - WINDOW_HALF_WIDTH, middle + WINDOW_HALF_WIDTH + 1)
        columns = [column for column in window if column in centres]
        if not columns:
            sys.stdout.write(f"{target:8.1f}  no clean column\n")
            continue
        page_offset = row_offsets(centres, columns, PAGE_COEFFICIENTS)
        paper_offset = row_offsets(centres, columns, PAPER_COEFFICIENTS)
        page_value, paper_value = fit(PAGE_COEFFICIENTS, target), fit(PAPER_COEFFICIENTS, target)
        read = paper_value * 10 ** (-paper_offset / ROWS_PER_DECADE)
        sys.stdout.write(
            f"{target:8.1f}  {len(columns):7d}  {read:8.4f}  {page_value:8.4f}  "
            f"{read / page_value:9.4f}  {page_offset:+5.2f}  {paper_value:9.4f}  "
            f"{read / paper_value:10.4f}  {paper_offset:+5.2f}\n"
        )
    sys.stdout.write("\n")


def print_bands(centres: dict[int, float]) -> None:
    """Print the ratio of the reading to each fit in bands of temperature."""
    sys.stdout.write(
        "band (K)     clean columns  read/page: median  read/paper: median, lowest, highest\n"
    )
    for low, high in BANDS:
        page_ratios, paper_ratios = [], []
        for column, centre in centres.items():
            temperature = temperature_of_column(column)
            if low <= temperature < high:
                read = specific_heat_of_row(centre)
                page_ratios.append(read / fit(PAGE_COEFFICIENTS, temperature))
                paper_ratios.append(read / fit(PAPER_COEFFICIENTS, temperature))
        sys.stdout.write(
            f"{low:5.1f}-{high:<5.0f}  {len(page_ratios):13d}  "
            f"{statistics.median(page_ratios):17.4f}  {statistics.median(paper_ratios):18.4f}  "
            f"{min(paper_ratios):.4f}  {max(paper_ratios):.4f}\n"
        )


def print_coefficient_estimate(centres: dict[int, float]) -> None:
    """Print the coefficient d that the line itself gives, by least squares.

    The reading is ``log10 c = (paper fit) + offset + change_of_d * (log10 T)^3``, with the
    offset, a constant shift in rows, left free. The fit is done on all clean columns and on
    each half of them in temperature.
    """
    columns = np.array(sorted(centres))
    temperatures = np.array([temperature_of_column(column) for column in columns])
    residuals = np.array(
        [
            math.log10(specific_heat_of_row(centres[column]) / fit(PAPER_COEFFICIENTS, t))
            for column, t in zip(columns, temperatures, strict=True)
        ]
    )
    cubes = np.log10(temperatures) ** 3
    sys.stdout.write("\ncoefficient d from the line, with a constant offset left free\n")
    selections = (
        ("4.3 to 300 K", temperatures > 0),
        ("4.3 to 100 K", temperatures < 100),
        ("30 to 300 K", temperatures >= 30),
    )
    for name, selected in selections:
        design = np.column_stack((np.ones(selected.sum()), cubes[selected]))
        (offset, change), *_ = np.linalg.lstsq(design, residuals[selected], rcond=None)
        sys.stdout.write(
            f"  {name:13s} d = {PAPER_COEFFICIENTS[3] + change:.5f}, offset "
            f"{-offset * ROWS_PER_DECADE:+.2f} rows\n"
        )
    sys.stdout.write("  the paper prints -18.99640 and the page -18.996\n")


def write_overlay(ink: np.ndarray, centres: dict[int, float]) -> None:
    """Write the figure enlarged, with the centres that were read and both fits."""
    canvas = np.where(ink[:, :, None], 0, 255).astype(np.uint8).repeat(3, axis=2)
    canvas = canvas.repeat(OVERLAY_SCALE, axis=0).repeat(OVERLAY_SCALE, axis=1)
    fits = ((PAGE_COEFFICIENTS, (0, 160, 0)), (PAPER_COEFFICIENTS, (0, 0, 255)))
    first_x = round(column_of_temperature(4.0) * OVERLAY_SCALE)
    last_x = round(column_of_temperature(300.0) * OVERLAY_SCALE)
    for coefficients, colour in fits:
        for x in range(first_x, last_x):
            temperature = temperature_of_column((x + 0.5) / OVERLAY_SCALE - 0.5)
            row = row_of_specific_heat(fit(coefficients, temperature))
            canvas[round((row + 0.5) * OVERLAY_SCALE - 0.5), x] = colour
    for column, centre in centres.items():
        y = round((centre + 0.5) * OVERLAY_SCALE - 0.5)
        canvas[y, column * OVERLAY_SCALE + OVERLAY_SCALE // 2] = (255, 0, 0)
    Image.fromarray(canvas).save(OVERLAY_PATH)


def main() -> None:
    """Read the copper line of Fig. 2 and compare it with the two printed sets."""
    ink = extract_figure()
    print_calibration(ink)
    trace = trace_line(ink)
    centres = clean_centres(trace)
    sys.stdout.write(f"columns followed: {len(trace)}, of which clean: {len(centres)}\n")
    print_ends(ink, trace)
    print_readings(centres)
    print_bands(centres)
    print_coefficient_estimate(centres)
    write_overlay(ink, centres)


if __name__ == "__main__":
    main()
