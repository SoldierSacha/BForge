"""The total specific heat of Fig. 2a of Guritanu et al. (2004) read off its pixels.

The sheet is ``validation/audits/guritanu_2004.md``. Run it from the repository root with the
system Python, which has NumPy and Pillow::

    python3 -I validation/audits/guritanu_2004_checks/fig2a_total_specific_heat.py

It extracts the embedded image of page 22 of
``.reference/papers/guritanu_2004_nb3sn_specific_heat.pdf`` with ``pdfimages -f 22 -l 22 -png``
into ``output/audits/guritanu_2004/`` as ``fig2a-000.png`` (603 x 460 px, one bit per pixel).
The axes were read off that image: the frame and the ticks of T = 0, 50, 100, 150, 200 K are at
columns 93, 212, 330, 448, 566, and those of C = 0, 5, 10, 15, 20, 25 J/(K gat) at rows 370,
301, 231, 163, 93, 24. A straight line through them gives 2.364 px per K and 13.84 px per
J/(K gat): one pixel is 0.42 K and 0.072 J/(K gat).

The curve is a band of open circles 3 to 6 px thick. Left of column 188 the label "(a)" lies
above it, and right of it the inset lies below it, so the band is the lowest run of dark pixels
of a column on the left and the highest on the right, where one light pixel does not end a run.
A reading is the mean, over the column of the temperature and its two neighbours, of the
middle of the band, and its bracket is the lowest and the highest dark pixel of the three
bands.

It prints, at each temperature:

- the reading, in J/(K gat) and, with the printed 99.5 g per gram-atom, in J/(kg K);
- the printed gamma T + beta_3 T**3 + beta_5 T**5 (p. 6, constants of p. 7), which the source
  states for T < 22 K;
- the effective Debye temperature of the reading, with the electronic term gamma T and with
  gamma T / 3 (p. 6: the first up to 0.2 Theta_D, the second above 0.3 Theta_D);
- the three-constant form of PROCESS, 1 / (1 / 210 + 1 / (0.001 T**3 + 0.1 T)) J/(kg K), copied
  from ``.reference/PROCESS/process/models/tfcoil/quench.py`` (lines 276 to 283), its ratio
  to the reading, that ratio times 8040 / 8910, the density of PROCESS
  (``process/core/constants.py``, line 328) over the X-ray density of the source (p. 4), and the
  same form with the constants of the source in place of those of PROCESS (gamma, beta_3 and
  3R per kg).

Then it prints the column at which the curve ends and, beside the reading at 200 K, the Debye
specific heat for the printed Theta_D(200 K) = 350 K plus gamma T / 3 and plus gamma T. The
last lines, marked "not in the source", carry the same Debye temperature to 300 K, which the
source does not do. It takes nothing from ``bforge``.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "guritanu_2004_nb3sn_specific_heat.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "guritanu_2004"
IMAGE_PREFIX = OUTPUT_DIRECTORY / "fig2a"
IMAGE_PATH = OUTPUT_DIRECTORY / "fig2a-000.png"

TEMPERATURE_MARKS = ((0.0, 93.0), (50.0, 212.0), (100.0, 330.0), (150.0, 448.0), (200.0, 566.0))
HEAT_MARKS = ((0.0, 370.0), (5.0, 301.0), (10.0, 231.0), (15.0, 163.0), (20.0, 93.0), (25.0, 24.0))
FIRST_ROW, LAST_ROW = 25, 363  # inside the frame and above the ticks of the temperature axis
LABEL_LAST_COLUMN = 188  # the label "(a)" lies above the curve left of this column
RIGHT_FRAME_COLUMN = 566

GAS_CONSTANT = 8.314462618  # J/(mol K), CODATA
GAMMA = 13.7e-3  # J/(K2 gat), p. 7
BETA_3 = 0.152e-3  # J/(K4 gat), p. 7
BETA_5 = -0.077e-6  # J/(K6 gat), p. 7
GRAM_ATOM_MASS = 99.5e-3  # kg/gat, p. 3
THETA_200 = 350.0  # K, p. 6
PROCESS_GAMMA, PROCESS_BETA, PROCESS_CP_300 = 0.1, 0.001, 210.0  # J/(kg K2), J/(kg K4), J/(kg K)
DENSITY_RATIO = 8040.0 / 8910.0  # PROCESS over the X-ray density of p. 4
TEMPERATURES = (20.0, 22.0, 30.0, 40.0, 50.0, 77.0, 100.0, 150.0, 200.0)  # K


def write(line: str) -> None:
    """Write one line to standard output."""
    sys.stdout.write(line + "\n")


def extract_image() -> None:
    """Write the embedded image of page 22 of the paper to ``OUTPUT_DIRECTORY``."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["pdfimages", "-f", "22", "-l", "22", "-png", str(PDF_PATH), str(IMAGE_PREFIX)], check=True
    )


def axis(marks: tuple[tuple[float, float], ...]) -> tuple[float, float]:
    """Return the pixels per unit and the pixel of zero of the line through the marks."""
    values = np.array([mark[0] for mark in marks])
    pixels = np.array([mark[1] for mark in marks])
    slope, intercept = np.polyfit(values, pixels, 1)
    return float(slope), float(intercept)


def band_of_column(is_dark: np.ndarray, column: int) -> tuple[int, int]:
    """Return the first and last row of the band of the curve in a column of the image."""
    rows = np.where(is_dark[FIRST_ROW : LAST_ROW + 1, column])[0] + FIRST_ROW
    runs: list[list[int]] = []
    for row in rows:
        if runs and row - runs[-1][-1] <= 2:
            runs[-1].append(int(row))
        else:
            runs.append([int(row)])
    run = runs[-1] if column < LABEL_LAST_COLUMN else runs[0]
    return run[0], run[-1]


def read_curve(is_dark: np.ndarray, temperature: float) -> tuple[float, float, float]:
    """Return the middle, the bottom and the top of the band at a temperature, in J/(K gat)."""
    pixels_per_kelvin, zero_column = axis(TEMPERATURE_MARKS)
    pixels_per_heat, zero_row = axis(HEAT_MARKS)
    centre_column = min(
        round(zero_column + temperature * pixels_per_kelvin), RIGHT_FRAME_COLUMN - 2
    )
    bands = [
        band_of_column(is_dark, column) for column in range(centre_column - 1, centre_column + 2)
    ]
    middle_row = float(np.mean([0.5 * (first + last) for first, last in bands]))
    top_row = min(first for first, _ in bands)
    bottom_row = max(last for _, last in bands)
    return (
        (middle_row - zero_row) / pixels_per_heat,
        (bottom_row - zero_row) / pixels_per_heat,
        (top_row - zero_row) / pixels_per_heat,
    )


def normal_state(temperature: float) -> float:
    """Return the printed gamma T + beta_3 T**3 + beta_5 T**5 in J/(K gat)."""
    return GAMMA * temperature + BETA_3 * temperature**3 + BETA_5 * temperature**5


def debye_specific_heat(debye_temperature: float, temperature: float) -> float:
    """Return the Debye specific heat 3 R f_D(Theta_D / T) in J/(K gat)."""
    upper = debye_temperature / temperature
    points = np.linspace(1e-9, upper, 20001)
    integrand = points**4 * np.exp(points) / np.expm1(points) ** 2
    step = points[1] - points[0]
    integral = step * (integrand.sum() - 0.5 * (integrand[0] + integrand[-1]))
    return float(9.0 * GAS_CONSTANT * integral / upper**3)


def effective_debye_temperature(lattice_heat: float, temperature: float) -> float:
    """Return the Theta_D at which the Debye specific heat equals a lattice specific heat."""
    low, high = 50.0, 1000.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if debye_specific_heat(middle, temperature) > lattice_heat:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def three_constant_form(temperature: float, gamma: float, beta: float, limit: float) -> float:
    """Return 1 / (1 / limit + 1 / (beta T**3 + gamma T)), the form of PROCESS, in J/(kg K)."""
    return 1.0 / (1.0 / limit + 1.0 / (beta * temperature**3 + gamma * temperature))


def print_readings(is_dark: np.ndarray) -> None:
    """Print the reading, the printed polynomial and the Debye temperature at each temperature."""
    write(
        "T/K   read J/(K gat) [band]      J/(kg K)  polynomial  /read   Theta_D(gT)  Theta_D(gT/3)"
    )
    for temperature in TEMPERATURES:
        middle, bottom, top = read_curve(is_dark, temperature)
        polynomial = normal_state(temperature)
        theta_full = effective_debye_temperature(middle - GAMMA * temperature, temperature)
        theta_reduced = effective_debye_temperature(middle - GAMMA * temperature / 3.0, temperature)
        write(
            f"{temperature:5.1f} {middle:7.3f} [{bottom:6.3f}, {top:6.3f}]"
            f" {middle / GRAM_ATOM_MASS:8.1f}  {polynomial:9.3f}  {polynomial / middle:6.3f}"
            f"   {theta_full:8.0f}   {theta_reduced:8.0f}"
        )


def print_process(is_dark: np.ndarray) -> None:
    """Print the form of PROCESS beside the readings, with its constants and with the source's."""
    limit = 3.0 * GAS_CONSTANT / GRAM_ATOM_MASS
    write("T/K   read J/(kg K)  PROCESS  /read  [band]        x 8040/8910  source constants  /read")
    for temperature in TEMPERATURES:
        middle, bottom, top = (value / GRAM_ATOM_MASS for value in read_curve(is_dark, temperature))
        process = three_constant_form(temperature, PROCESS_GAMMA, PROCESS_BETA, PROCESS_CP_300)
        source = three_constant_form(
            temperature, GAMMA / GRAM_ATOM_MASS, BETA_3 / GRAM_ATOM_MASS, limit
        )
        write(
            f"{temperature:5.1f} {middle:8.1f}      {process:7.2f}  {process / middle:5.3f}"
            f"  [{process / top:5.3f}, {process / bottom:5.3f}]"
            f"  {process / middle * DENSITY_RATIO:5.3f}"
            f"        {source:8.1f}          {source / middle:6.3f}"
        )
    printed_20 = normal_state(20.0) / GRAM_ATOM_MASS
    process_20 = three_constant_form(20.0, PROCESS_GAMMA, PROCESS_BETA, PROCESS_CP_300)
    write(
        f"at 20 K against the printed polynomial, {printed_20:.2f} J/(kg K):"
        f" PROCESS / printed = {process_20 / printed_20:.3f},"
        f" x 8040/8910 = {process_20 / printed_20 * DENSITY_RATIO:.3f}"
    )


def print_upper_end(is_dark: np.ndarray) -> None:
    """Print the end of the curve and the Debye specific heat of the printed Theta_D(200 K)."""
    pixels_per_kelvin, zero_column = axis(TEMPERATURE_MARKS)
    last_column = RIGHT_FRAME_COLUMN - 1
    first, last = band_of_column(is_dark, last_column)
    write(
        f"curve present in column {last_column}, next to the frame:"
        f" T = {(last_column - zero_column) / pixels_per_kelvin:.1f} K, rows {first} to {last}"
    )
    middle, bottom, top = read_curve(is_dark, 200.0)
    lattice = debye_specific_heat(THETA_200, 200.0)
    dulong_petit = 3.0 * GAS_CONSTANT
    write(
        f"Debye, Theta_D = 350 K, T = 200 K: {lattice:.3f} J/(K gat)"
        f" = {lattice / dulong_petit:.4f} of 3R"
    )
    for label, electronic in (("gamma T / 3", GAMMA * 200.0 / 3.0), ("gamma T", GAMMA * 200.0)):
        write(
            f"  plus {label} = {electronic:.3f}: {lattice + electronic:.3f} J/(K gat);"
            f" read {middle:.3f} [{bottom:.3f}, {top:.3f}]"
        )
    write(f"read at 200 K / 3R = {middle / dulong_petit:.3f}; 3R = {dulong_petit:.3f} J/(K gat)")
    for theta in (340.0, 350.0, 360.0):
        value = debye_specific_heat(theta, 300.0)
        write(
            f"not in the source: Debye, Theta_D = {theta:.0f} K, T = 300 K: {value:.2f} J/(K gat);"
            f" plus gamma T / 3: {(value + GAMMA * 300.0 / 3.0) / GRAM_ATOM_MASS:.0f} J/(kg K)"
        )


def main() -> None:
    """Extract Fig. 2a and print what its curve gives beside the printed constants."""
    extract_image()
    is_dark = np.asarray(Image.open(IMAGE_PATH).convert("L")) < 128
    pixels_per_kelvin, zero_column = axis(TEMPERATURE_MARKS)
    pixels_per_heat, zero_row = axis(HEAT_MARKS)
    write(f"T axis: {pixels_per_kelvin:.4f} px/K, T = 0 at column {zero_column:.2f}")
    write(f"C axis: {-pixels_per_heat:.4f} px per J/(K gat), C = 0 at row {zero_row:.2f}")
    print_readings(is_dark)
    print_process(is_dark)
    print_upper_end(is_dark)


if __name__ == "__main__":
    main()
