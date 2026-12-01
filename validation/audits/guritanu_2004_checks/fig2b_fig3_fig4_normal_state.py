"""The normal-state fit of Guritanu et al. (2004) against its Figs. 2b, 3 and 4.

The sheet is ``validation/audits/guritanu_2004.md``. Run it from the repository root with the
system Python, which has NumPy and Pillow::

    python3 -I validation/audits/guritanu_2004_checks/fig2b_fig3_fig4_normal_state.py

It extracts the embedded images of pages 23, 24 and 25 of
``.reference/papers/guritanu_2004_nb3sn_specific_heat.pdf`` with ``pdfimages -png`` into
``output/audits/guritanu_2004/`` as ``fig2b-000.png``, ``fig3-000.png`` and ``fig4-000.png``
(603 or 604 x 460 px, one bit per pixel). The axes were read off the frames and ticks of each
image and are the ``*_MARKS`` below, as (value, pixel). One pixel is 0.28 mJ/(K2 gat) in
Fig. 2b, 0.11 in Fig. 3 and 0.14 in Fig. 4.

The printed fit (p. 6 and p. 7, for T < 22 K) is, per gram-atom,

    C_n / T = gamma + beta_3 T**2 + beta_5 T**4,
    S_n / T = gamma + beta_3 T**2 / 3 + beta_5 T**4 / 5,

with gamma = 13.7 mJ/K2, beta_3 = 0.152 mJ/K4 and beta_5 = -0.077 uJ/K6. It prints:

- Fig. 2b: the dashed "normal-state extrapolation" where its dashes are free of the data
  (0.2 to 4.3 K), the lowest band of data where a field has made the sample normal and the
  curves of the other fields lie well above (14 to 17.5 K) and the zero-field data above Tc
  (18.5 to 22.3 K), each beside C_n / T; then the top of the zero-field curve below Tc, the
  temperatures between which it drops and the jump to the printed C_n / T, beside the printed
  midpoint of 17.75 K (p. 5) and jump of 34 mJ/(K2 gat) (p. 6);
- Fig. 3: the thin full line (T**2 = 10 to 80 K2) and the zero-field data above Tc (T**2 = 320
  to 495 K2), beside S_n / T;
- Fig. 4: the plateau of C_e / T = (C - beta_3 T**3 - beta_5 T**5) / T in the normal state,
  beside gamma.

A band is the run of dark pixels of a column in which no gap exceeds 1 px for a drawn line and
5 px for data, which are open symbols, and a reading is its middle. It takes nothing from
``bforge``.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "guritanu_2004_nb3sn_specific_heat.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "guritanu_2004"
PAGES = {"fig2b": 23, "fig3": 24, "fig4": 25}

GAMMA = 13.7  # mJ/(K2 gat), p. 7
BETA_3 = 0.152  # mJ/(K4 gat), p. 7
BETA_5 = -0.077e-3  # mJ/(K6 gat), p. 7

Marks = tuple[tuple[float, float], ...]
FIG2B_TEMPERATURE_MARKS: Marks = ((0, 113), (5, 216), (10, 318), (15, 421), (20, 524))
FIG2B_HEAT_MARKS: Marks = ((0, 375), (20, 304), (40, 234), (60, 164), (80, 93), (100, 22))
FIG3_SQUARE_MARKS: Marks = ((0, 105), (100, 198), (200, 291), (300, 383), (400, 476), (500, 569))
FIG3_ENTROPY_MARKS: Marks = ((0, 373), (10, 286), (20, 198), (30, 110), (40, 23))
FIG4_SQUARE_MARKS: Marks = ((0, 87), (100, 185), (200, 283), (300, 382), (400, 480), (500, 578))
FIG4_HEAT_MARKS: Marks = ((0, 370), (10, 301), (20, 231), (30, 162), (40, 92), (50, 23))

FIG2B_DASH_TEMPERATURES = (0.2, 1.0, 1.6, 2.3, 3.1, 3.6, 4.3)  # K
FIG2B_DASH_ROWS = (310, 330)  # below the tick of 20 mJ/(K2 gat), above the data
FIG2B_FIELD_TEMPERATURES = (14.0, 15.0, 16.5, 17.0, 17.5)  # K
FIG2B_ZERO_FIELD_TEMPERATURES = (18.5, 19.0, 19.5, 20.0, 20.5, 21.0, 21.5, 22.0, 22.3)  # K
FIG2B_DATA_ROWS = (23, 290)  # above the labels "(b)" and "B = 0"
FIG2B_JUMP_COLUMNS = (460, 490)  # 16.9 to 18.3 K, right of the inset
FIG2B_SYMBOL_RADIUS = 3  # px, half the height of an open circle of the zero-field curve
FIG3_LINE_SQUARES = (10, 20, 30, 40, 50, 60, 70, 80)  # K2
FIG3_DATA_SQUARES = (320, 350, 400, 450, 484, 495)  # K2
FIG3_ROWS = (24, 372)
FIG4_SQUARES = (180, 200, 230, 260, 300, 350, 400, 450, 484, 495)  # K2
FIG4_ROWS = (24, 363)
LINE_GAP, DATA_GAP = 1, 5


def write(line: str) -> None:
    """Write one line to standard output."""
    sys.stdout.write(line + "\n")


def load(name: str) -> np.ndarray:
    """Extract the embedded image of a figure and return the mask of its dark pixels."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    page = str(PAGES[name])
    prefix = OUTPUT_DIRECTORY / name
    subprocess.run(
        ["pdfimages", "-f", page, "-l", page, "-png", str(PDF_PATH), str(prefix)], check=True
    )
    return np.asarray(Image.open(f"{prefix}-000.png").convert("L")) < 128


def axis(marks: Marks) -> tuple[float, float]:
    """Return the pixels per unit and the pixel of zero of the line through the marks."""
    values = np.array([mark[0] for mark in marks], dtype=float)
    pixels = np.array([mark[1] for mark in marks], dtype=float)
    slope, intercept = np.polyfit(values, pixels, 1)
    return float(slope), float(intercept)


def band(is_dark: np.ndarray, column: int, rows: tuple[int, int], gap: int) -> tuple[int, int]:
    """Return the first and last row of a band of a column.

    A positive ``gap`` gives the highest band of the rows and a negative one the lowest. Its
    magnitude is the largest gap, in pixels, between two dark pixels of the same band.
    """
    dark_rows = [int(row) + rows[0] for row in np.where(is_dark[rows[0] : rows[1] + 1, column])[0]]
    ordered = dark_rows if gap > 0 else dark_rows[::-1]
    run = [ordered[0]]
    for row in ordered[1:]:
        if abs(row - run[-1]) > abs(gap) + 1:
            break
        run.append(row)
    return min(run), max(run)


def read(
    is_dark: np.ndarray,
    marks: tuple[Marks, Marks],
    abscissa: float,
    rows: tuple[int, int],
    gap: int,
) -> tuple[float, float, float]:
    """Return the middle, the bottom and the top of a band at an abscissa, in axis units."""
    pixels_per_abscissa, zero_column = axis(marks[0])
    pixels_per_ordinate, zero_row = axis(marks[1])
    column = round(zero_column + abscissa * pixels_per_abscissa)
    first, last = band(is_dark, column, rows, gap)
    return (
        (0.5 * (first + last) - zero_row) / pixels_per_ordinate,
        (last - zero_row) / pixels_per_ordinate,
        (first - zero_row) / pixels_per_ordinate,
    )


def heat_over_temperature(temperature: float) -> float:
    """Return the printed C_n / T in mJ/(K2 gat)."""
    return GAMMA + BETA_3 * temperature**2 + BETA_5 * temperature**4


def entropy_over_temperature(square: float) -> float:
    """Return the printed S_n / T in mJ/(K2 gat) at a temperature squared in K2."""
    return GAMMA + BETA_3 * square / 3.0 + BETA_5 * square**2 / 5.0


def report(label: str, reading: tuple[float, float, float], printed: float) -> None:
    """Write a reading with its band beside the printed value."""
    middle, bottom, top = reading
    write(
        f"  {label}: read {middle:6.2f} [{bottom:6.2f}, {top:6.2f}], printed {printed:6.2f},"
        f" read - printed {middle - printed:+5.2f} mJ/(K2 gat)"
        f" ({(middle / printed - 1) * 100:+5.1f} %)"
    )


def print_fig2b() -> None:
    """Print the dashed line and the normal-state data of Fig. 2b beside C_n / T."""
    is_dark = load("fig2b")
    marks = (FIG2B_TEMPERATURE_MARKS, FIG2B_HEAT_MARKS)
    write("Fig. 2b, dashed normal-state extrapolation, C/T")
    for temperature in FIG2B_DASH_TEMPERATURES:
        reading = read(is_dark, marks, temperature, FIG2B_DASH_ROWS, LINE_GAP)
        report(f"T = {temperature:4.1f} K", reading, heat_over_temperature(temperature))
    write("Fig. 2b, data in the normal state (in a field below 17.8 K, zero field above), C/T")
    for temperature in FIG2B_FIELD_TEMPERATURES + FIG2B_ZERO_FIELD_TEMPERATURES:
        reading = read(is_dark, marks, temperature, FIG2B_DATA_ROWS, -DATA_GAP)
        report(f"T = {temperature:4.1f} K", reading, heat_over_temperature(temperature))
    pixels_per_kelvin, zero_column = axis(FIG2B_TEMPERATURE_MARKS)
    columns = np.where(is_dark[FIG2B_DATA_ROWS[0] : 200].any(axis=0))[0]
    last_column = int(columns[columns < 574].max())
    write(
        f"  frame at column 574 = {(574 - zero_column) / pixels_per_kelvin:.2f} K; last column"
        f" with data {last_column} = {(last_column - zero_column) / pixels_per_kelvin:.2f} K"
    )
    print_jump(is_dark)


def print_jump(is_dark: np.ndarray) -> None:
    """Print the top of the zero-field curve of Fig. 2b below Tc and where it drops."""
    pixels_per_kelvin, zero_column = axis(FIG2B_TEMPERATURE_MARKS)
    pixels_per_heat, zero_row = axis(FIG2B_HEAT_MARKS)
    columns = range(FIG2B_JUMP_COLUMNS[0], FIG2B_JUMP_COLUMNS[1] + 1)
    top_rows = {column: band(is_dark, column, FIG2B_DATA_ROWS, DATA_GAP)[0] for column in columns}
    peak_column = min(top_rows, key=lambda column: top_rows[column])
    peak = (top_rows[peak_column] + FIG2B_SYMBOL_RADIUS - zero_row) / pixels_per_heat
    peak_temperature = (peak_column - zero_column) / pixels_per_kelvin
    half_row = 0.5 * (top_rows[peak_column] + top_rows[FIG2B_JUMP_COLUMNS[1]])
    start = max(column for column in columns if top_rows[column] <= top_rows[peak_column] + 3)
    end = min(column for column in columns if column > start and top_rows[column] > half_row)
    write(
        f"  zero-field curve highest at {peak_temperature:.2f} K: C/T = {peak:.1f} mJ/(K2 gat);"
        f" it drops between {(start - zero_column) / pixels_per_kelvin:.2f}"
        f" and {(end - zero_column) / pixels_per_kelvin:.2f} K (printed midpoint 17.75 K)"
    )
    normal = heat_over_temperature(17.75)
    write(
        f"  highest C/T - printed C_n/T at 17.75 K = {peak:.1f} - {normal:.1f}"
        f" = {peak - normal:.1f} mJ/(K2 gat) (printed jump 34)"
    )


def print_fig3() -> None:
    """Print the full line and the zero-field data of Fig. 3 beside S_n / T."""
    is_dark = load("fig3")
    marks = (FIG3_SQUARE_MARKS, FIG3_ENTROPY_MARKS)
    write("Fig. 3, thin full line, S/T")
    for square in FIG3_LINE_SQUARES:
        reading = read(is_dark, marks, square, FIG3_ROWS, LINE_GAP)
        report(f"T^2 = {square:3d} K2", reading, entropy_over_temperature(square))
    write("Fig. 3, zero-field data above Tc, S/T")
    for square in FIG3_DATA_SQUARES:
        reading = read(is_dark, marks, square, FIG3_ROWS, DATA_GAP)
        report(f"T^2 = {square:3d} K2", reading, entropy_over_temperature(square))


def print_fig4() -> None:
    """Print the normal-state plateau of Fig. 4 beside gamma."""
    is_dark = load("fig4")
    marks = (FIG4_SQUARE_MARKS, FIG4_HEAT_MARKS)
    write("Fig. 4, normal-state plateau of C_e/T")
    for square in FIG4_SQUARES:
        reading = read(is_dark, marks, square, FIG4_ROWS, -DATA_GAP)
        report(f"T^2 = {square:3d} K2", reading, GAMMA)


def main() -> None:
    """Print what Figs. 2b, 3 and 4 give beside the printed normal-state fit."""
    print_fig2b()
    print_fig3()
    print_fig4()


if __name__ == "__main__":
    main()
