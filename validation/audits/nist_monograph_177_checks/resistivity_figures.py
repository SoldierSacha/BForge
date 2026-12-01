"""Eq. (8-1) against Fig. 8.2 of NIST Monograph 177 and Fig. 2.3.7 of NBSIR 84-3007.

The sheet is ``validation/audits/nist_monograph_177.md``. Run it from the repository root
with the system Python, which has NumPy and Pillow, and with ``pdftoppm`` on the path::

    python3 -I validation/audits/nist_monograph_177_checks/resistivity_figures.py

It renders page 301 (p. 8-5) of ``.reference/papers/simon_1992_nist_monograph_177.pdf`` at
350 dpi and page 64 (p. 58) of ``.reference/papers/hust_lankford_1984_nbsir_84_3007.pdf`` at
300 dpi into ``output/audits/nist_monograph_177/``. Both figures plot the resistivity in
nOhm m against the temperature in K on logarithmic axes, for RRR = 30, 100, 300, 1000 and
3000. The axis of Fig. 2.3.7 is marked "x10^-1": its tick 100 is 10 nOhm m.

Calibration, read off the renders by summing dark pixels along rows and columns:

- Fig. 8.2: the grid lines 10 K and 100 K are at columns 1381.2 and 1926.0; the grid lines
  10, 1, 0.1 and 0.01 nOhm m are at rows 1081.5, 1503.4, 1924.5 and 2344.2 at column 870 and
  at rows 1084.5, 1503.7, 1925.4 and 2344.9 at column 2150.
- Fig. 2.3.7: the ticks 1000 (the frame), 100, 10, 1 and 0.1 are at rows 244.0, 622.5,
  1001.0, 1378.5 and 1757.5 at column 386 and at rows 250.0, 627.5, 1004.5, 1380.5 and 1758.5
  at column 2133; the ticks 10 K, 100 K and 1000 K are at columns 947.0, 1526.5 and 2103.0 at
  row 2004 and at columns 949.5, 1528.0 and 2105.0 at row 263.

For each figure it prints, at given temperatures, every run of dark pixels in the column of
that temperature (its resistivity and its height in pixels), then Eq. (8-1) with the exponent
``P2 - P4`` and with the printed ``P2 + P4``, and for each RRR the run nearest the first, as a
ratio to it. Eq. (8-1) takes rho_o = 15.53 nOhm m / RRR for Fig. 8.2 and
rho_o = 15.4 nOhm m / (RRR - 1) for Fig. 2.3.7. It then prints the plateau of each curve, at
the second temperature of each list, times RRR and times RRR - 1. It writes each figure with
both curves drawn over it (red ``P2 - P4``, blue ``P2 + P4``) as ``fig_8_2_overlay.png`` and
``nbsir_fig_2_3_7_overlay.png``. It takes nothing from ``bforge``.
"""

import importlib.util
import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
from PIL import Image, ImageDraw

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PAPERS = REPOSITORY_ROOT / ".reference" / "papers"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "nist_monograph_177"
RRR_VALUES = (30.0, 100.0, 300.0, 1000.0, 3000.0)
DARK_BELOW = 128


@dataclass(frozen=True)
class Figure:
    """A rendered figure and the position of its logarithmic axes.

    Attributes
    ----------
    name : str
        Name of the figure in the printed output and of its files.
    pdf : str
        File name of the source in ``.reference/papers/``.
    page : int
        Page of the PDF.
    dpi : int
        Resolution of the render.
    decades : tuple[float, ...]
        log10 of the resistivity, in nOhm m, of each calibrated row.
    rows_left, rows_right : tuple[float, ...]
        Rows of ``decades`` at the columns ``column_left`` and ``column_right``.
    column_left, column_right : float
        Columns at which the rows were read.
    columns_bottom, columns_top : tuple[float, float]
        Columns of 10 K and of 100 K at the rows ``row_bottom`` and ``row_top``.
    row_bottom, row_top : float
        Rows at which the columns were read.
    rows_scanned : tuple[int, int]
        First and last row inside the frame.
    temperatures : tuple[float, ...]
        Temperatures, in K, at which the figure is read.
    """

    name: str
    pdf: str
    page: int
    dpi: int
    decades: tuple[float, ...]
    rows_left: tuple[float, ...]
    rows_right: tuple[float, ...]
    column_left: float
    column_right: float
    columns_bottom: tuple[float, float]
    columns_top: tuple[float, float]
    row_bottom: float
    row_top: float
    rows_scanned: tuple[int, int]
    temperatures: tuple[float, ...]

    def column(self, temperature: float, row: float) -> float:
        """Return the column of a temperature in K at a row."""
        weight = (self.row_bottom - row) / (self.row_bottom - self.row_top)
        ten = self.columns_bottom[0] + weight * (self.columns_top[0] - self.columns_bottom[0])
        hundred = self.columns_bottom[1] + weight * (self.columns_top[1] - self.columns_bottom[1])
        return ten + (hundred - ten) * (math.log10(temperature) - 1.0)

    def row_fit(self, column: float) -> tuple[float, float]:
        """Return slope and intercept of row against log10(resistivity) at a column."""
        weight = (column - self.column_left) / (self.column_right - self.column_left)
        rows = [
            left + weight * (right - left)
            for left, right in zip(self.rows_left, self.rows_right, strict=True)
        ]
        slope, intercept = np.polyfit(self.decades, rows, 1)
        return float(slope), float(intercept)

    def row(self, resistivity_nohm_m: float, column: float) -> float:
        """Return the row of a resistivity in nOhm m at a column."""
        slope, intercept = self.row_fit(column)
        return intercept + slope * math.log10(resistivity_nohm_m)

    def resistivity(self, row: float, column: float) -> float:
        """Return the resistivity, in nOhm m, of a row at a column."""
        slope, intercept = self.row_fit(column)
        return 10.0 ** ((row - intercept) / slope)


NBSIR_TEMPERATURES = (2.0, 4.2, 8.0, 10.0, 12.0, 15.0, 18.0, 20.0, 22.0, 27.0, 30.0, 33.0, 40.0)
NBSIR_TEMPERATURES += (50.0, 65.0, 77.0, 100.0, 150.0, 200.0, 250.0, 273.0, 300.0, 400.0, 600.0)
NBSIR_TEMPERATURES += (900.0, 1100.0)

FIG_8_2 = Figure(
    name="fig_8_2",
    pdf="simon_1992_nist_monograph_177.pdf",
    page=301,
    dpi=350,
    decades=(1.0, 0.0, -1.0, -2.0),
    rows_left=(1081.5, 1503.4, 1924.5, 2344.2),
    rows_right=(1084.5, 1503.7, 1925.4, 2344.9),
    column_left=870.0,
    column_right=2150.0,
    columns_bottom=(1381.2, 1926.0),
    columns_top=(1381.2, 1926.0),
    row_bottom=2565.0,
    row_top=884.0,
    rows_scanned=(892, 2556),
    temperatures=(1.3, 3.0, 6.0, 12.0, 14.0, 17.0, 22.0, 27.0, 45.0, 65.0, 150.0, 230.0, 295.0),
)
NBSIR_FIG_2_3_7 = Figure(
    name="nbsir_fig_2_3_7",
    pdf="hust_lankford_1984_nbsir_84_3007.pdf",
    page=64,
    dpi=300,
    decades=(2.0, 1.0, 0.0, -1.0, -2.0),
    rows_left=(244.0, 622.5, 1001.0, 1378.5, 1757.5),
    rows_right=(250.0, 627.5, 1004.5, 1380.5, 1758.5),
    column_left=386.0,
    column_right=2133.0,
    columns_bottom=(947.0, 1526.5),
    columns_top=(949.5, 1528.0),
    row_bottom=2004.0,
    row_top=263.0,
    rows_scanned=(262, 2008),
    temperatures=NBSIR_TEMPERATURES,
)


def load_equations() -> ModuleType:
    """Return the module ``equations.py`` of this folder."""
    spec = importlib.util.spec_from_file_location(
        "equations", Path(__file__).with_name("equations.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render(figure: Figure) -> Path:
    """Render the page of a figure into ``OUTPUT_DIRECTORY`` and return the file."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    prefix = OUTPUT_DIRECTORY / f"{figure.name}_page"
    page = str(figure.page)
    options = ["-r", str(figure.dpi), "-f", page, "-l", page, "-png", "-singlefile"]
    subprocess.run(["pdftoppm", *options, str(PAPERS / figure.pdf), str(prefix)], check=True)
    return prefix.with_suffix(".png")


def dark_runs(is_dark: np.ndarray, column: int, rows: tuple[int, int]) -> list[tuple[float, int]]:
    """Return the centre row and the height of each run of dark pixels in a column."""
    padded = np.concatenate(([False], is_dark[rows[0] : rows[1], column], [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts, stops = edges[0::2], edges[1::2]
    return [
        (rows[0] + 0.5 * (start + stop - 1), int(stop - start))
        for start, stop in zip(starts, stops, strict=True)
    ]


def print_readings(
    figure: Figure, is_dark: np.ndarray, equations: ModuleType, rho_o: Callable[[float], float]
) -> None:
    """Print the dark runs of a figure and Eq. (8-1) at the temperatures of the figure."""
    middle_row = 0.5 * (figure.row_bottom + figure.row_top)
    for temperature in figure.temperatures:
        column = round(figure.column(temperature, middle_row))
        runs = [
            (figure.resistivity(row, column), height)
            for row, height in dark_runs(is_dark, column, figure.rows_scanned)
        ]
        listed = " ".join(f"{value:.4g}({height})" for value, height in runs)
        sys.stdout.write(f"T = {temperature:g} K, runs in nOhm m (height in px): {listed}\n")
        for label, exponent in (
            ("P2 - P4", equations.EXPONENT_OF_THE_FIGURES),
            ("P2 + P4", equations.EXPONENT_AS_PRINTED),
        ):
            model = [
                1e9 * equations.resistivity(temperature, rho_o(rrr), exponent) for rrr in RRR_VALUES
            ]
            listed = " ".join(f"{value:.4g}" for value in model)
            sys.stdout.write(f"  Eq. (8-1), {label}: {listed}\n")
            if exponent == equations.EXPONENT_OF_THE_FIGURES and runs:
                nearest = [min(runs, key=lambda run: abs(math.log(run[0] / m))) for m in model]
                sys.stdout.write(
                    "  nearest run / Eq.:  "
                    + " ".join(
                        f"{run[0] / m:.3f}({run[1]})" for run, m in zip(nearest, model, strict=True)
                    )
                    + "\n"
                )


def write_overlay(
    figure: Figure, page: Path, equations: ModuleType, rho_o: Callable[[float], float]
) -> None:
    """Write the figure with Eq. (8-1) drawn over it for both exponents."""
    image = Image.open(page).convert("RGB")
    draw = ImageDraw.Draw(image)
    highest = max(figure.temperatures)
    for rrr in RRR_VALUES:
        for exponent, colour in (
            (equations.EXPONENT_AS_PRINTED, (0, 0, 255)),
            (equations.EXPONENT_OF_THE_FIGURES, (255, 0, 0)),
        ):
            points = []
            for step in range(801):
                temperature = highest ** (step / 800.0)
                value = 1e9 * equations.resistivity(temperature, rho_o(rrr), exponent)
                column = figure.column(temperature, 0.5 * (figure.row_bottom + figure.row_top))
                points.append((column, figure.row(value, column)))
            draw.line(points, fill=colour, width=2)
    image.save(OUTPUT_DIRECTORY / f"{figure.name}_overlay.png")


def main() -> None:
    """Read both figures and compare them with Eq. (8-1)."""
    equations = load_equations()
    for figure, rho_o, definition in (
        (FIG_8_2, equations.residual_resistivity_monograph, "rho_o = 15.53 nOhm m / RRR"),
        (NBSIR_FIG_2_3_7, equations.residual_resistivity_nbsir, "rho_o = 15.4 nOhm m / (RRR - 1)"),
    ):
        page = render(figure)
        is_dark = np.asarray(Image.open(page).convert("L")) < DARK_BELOW
        sys.stdout.write(f"=== {figure.name}, RRR = 30, 100, 300, 1000, 3000, {definition}\n")
        print_readings(figure, is_dark, equations, rho_o)
        write_overlay(figure, page, equations, rho_o)
    sys.stdout.write("=== plateau of each curve times RRR and times (RRR - 1), nOhm m\n")
    for figure in (FIG_8_2, NBSIR_FIG_2_3_7):
        page = OUTPUT_DIRECTORY / f"{figure.name}_page.png"
        is_dark = np.asarray(Image.open(page).convert("L")) < DARK_BELOW
        temperature = figure.temperatures[1]
        column = round(figure.column(temperature, 0.5 * (figure.row_bottom + figure.row_top)))
        runs = [
            figure.resistivity(row, column)
            for row, _ in dark_runs(is_dark, column, figure.rows_scanned)
        ]
        for rrr in RRR_VALUES:
            plateau = min(runs, key=lambda value, rrr=rrr: abs(math.log(value * rrr / 15.5)))
            sys.stdout.write(
                f"{figure.name} at {temperature:g} K, RRR {rrr:g}: {plateau:.4g}, "
                f"x RRR = {plateau * rrr:.2f}, x (RRR - 1) = {plateau * (rrr - 1.0):.2f}\n"
            )


if __name__ == "__main__":
    main()
