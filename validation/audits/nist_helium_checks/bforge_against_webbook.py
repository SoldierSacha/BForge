"""Compare the helium of BForge between the rows of its table with the NIST WebBook.

The sheet is ``validation/audits/nist_helium.md``. ``bforge.helium_heat_capacity``
interpolates the 0.600 MPa isobar of NIST Technical Note 1334 (revised, 1998), whose rows
do not resolve the peak of the heat capacity per volume between 6.5 K and 7.0 K. This
script compares it with the two tables of the NIST Chemistry WebBook at 0.6 MPa that the
audit saved in ``.reference/papers/``, which rest on another equation of state: at every
temperature of those tables, and as the integral from 4.5 K to 10 K. Run it from the
repository root::

    uv run python validation/audits/nist_helium_checks/bforge_against_webbook.py

It prints what section 11.1 of ``docs/validation.md`` reports. The integral is that of the
heat capacity of helium alone: nothing is divided by a resistivity.
"""

import sys
from pathlib import Path

import numpy as np

import bforge

PAPERS_DIRECTORY = Path(__file__).resolve().parents[3] / ".reference" / "papers"
WEBBOOK_PATHS = (
    PAPERS_DIRECTORY / "lemmon_2026_webbook_helium_0p6mpa_4_300k.tsv",
    PAPERS_DIRECTORY / "lemmon_2026_webbook_helium_0p6mpa_4_10k.tsv",
)
# The rows at this temperature belong to the critical point, not to the isobar.
PLACEHOLDER_TEMPERATURE = 600.0
# Bands of temperature in K over which the largest difference is printed.
BANDS = ((4.0, 6.0), (6.0, 9.0), (9.0, 14.0), (14.0, 300.0))
INTEGRAL_RANGE = (4.5, 10.0)


def read_webbook(path: Path) -> np.ndarray:
    """Read a table of the WebBook as rows of temperature in K and heat capacity in J/(m^3 K)."""
    header, *rows = [line.split("\t") for line in path.read_text().splitlines() if line]
    temperature, density, specific_heat = (
        header.index(name) for name in ("Temperature (K)", "Density (kg/m3)", "Cp (J/g*K)")
    )
    return np.array(
        [
            (float(row[temperature]), float(row[density]) * 1.0e3 * float(row[specific_heat]))
            for row in rows
            if float(row[temperature]) != PLACEHOLDER_TEMPERATURE
        ]
    )


def main() -> None:
    """Print the comparison at each temperature, by band and as an integral."""
    table = np.unique(np.concatenate([read_webbook(path) for path in WEBBOOK_PATHS]), axis=0)
    temperatures, webbook = table[:, 0], table[:, 1]
    ratios = np.asarray(bforge.helium_heat_capacity(temperatures)) / webbook
    sys.stdout.write("T [K]  WebBook [J/(m^3 K)]  BForge / WebBook - 1\n")
    for temperature, heat_capacity, ratio in zip(temperatures, webbook, ratios, strict=True):
        sys.stdout.write(f"{temperature:7.2f}  {heat_capacity:.5e}  {ratio - 1.0:+.4f}\n")
    for lower, upper in BANDS:
        in_band = (temperatures >= lower) & (temperatures <= upper)
        worst = np.argmax(np.abs(ratios[in_band] - 1.0))
        sys.stdout.write(
            f"{lower:g} K to {upper:g} K: largest difference {ratios[in_band][worst] - 1.0:+.4f}"
            f" at {temperatures[in_band][worst]:g} K\n"
        )
    lower, upper = INTEGRAL_RANGE
    in_range = (temperatures >= lower) & (temperatures <= upper)
    webbook_integral = np.trapezoid(webbook[in_range], temperatures[in_range])
    fine_temperatures = np.linspace(lower, upper, 20001)
    bforge_integral = np.trapezoid(
        np.asarray(bforge.helium_heat_capacity(fine_temperatures)), fine_temperatures
    )
    sys.stdout.write(
        f"integral from {lower:g} K to {upper:g} K: WebBook {webbook_integral:.4e} J/m^3"
        f" by the trapezoid over its rows, BForge {bforge_integral:.4e} J/m^3,"
        f" difference {bforge_integral / webbook_integral - 1.0:+.4f}\n"
    )


if __name__ == "__main__":
    main()
