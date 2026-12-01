"""The 0.600 MPa isobar of helium-4 in NIST Technical Note 1334 (revised, 1998), checked.

The sheet is ``validation/audits/nist_helium.md``. Run it from the repository root with the
system Python alone::

    python3 -I validation/audits/nist_helium_checks/isobar_checks.py

It holds the rows of Appendix B at 0.600 MPa from 3.600 K to 300.0 K as printed on pp. 64 and
65 of V. D. Arp, R. D. McCarty and D. G. Friend, NIST Technical Note 1334 (revised), September
1998 (``.reference/papers/arp_1998_helium_nist_tn_1334.pdf``, page of the PDF = printed page
+ 6), read from the page images that ``render_pages.py`` writes. The density is printed in
kg/m^3 and the specific heats in J/(g K), so the heat capacity per volume in J/(m^3 K) is
1000 times the product of the two printed numbers. Every printed number has four significant
digits, and a check passes when the difference is within what that rounding allows.

It prints, and writes to ``output/audits/nist_helium/isobar_checks.txt``:

1. the rows with ``rho * c_p`` in J/(m^3 K);
2. each row against the other columns of the same row: ``PV/RT = p M / (rho R T)`` with
   M = 4.0026 g/mol (p. 1), ``h = u + p / rho``, the thermal diffusivity
   ``lambda / (rho c_p)`` (Eq. (10), p. 5), ``c_p - c_v = p E^2 / (rho T K)`` with
   ``E = (T/V)(dV/dT)_p`` and ``K = (p/rho)(d rho/dp)_T``, the Grueneisen parameter
   ``E p / (rho T K c_v)``, the speed of sound ``sqrt(c_p p / (c_v rho K))`` and the Prandtl
   number ``c_p eta / lambda`` (Eq. (11), p. 6); the entropy and the dielectric constant are
   held as printed and not checked;
3. the difference of the enthalpy between neighbouring rows against the integral of ``c_p``
   interpolated linearly between the two rows and as the cubic through the four nearest
   rows, which says where the temperatures of the table do not resolve ``c_p``;
4. where ``c_p`` and ``rho * c_p`` peak, each row from 5.5 K to 10 K predicted linearly
   from its two neighbours, and the temperatures between which the density is within 20 %
   of the critical density, the band that Table 2 (p. 3) calls the critical region;
5. the rows at 100, 200 and 300 K against the ideal gas, ``c_p = 5 R / (2 M)`` and
   ``rho c_p = 5 p / (2 T)``, with the second virial coefficient that the density implies;
6. ``rho * c_p`` at 0.500 MPa (p. 62) and 0.800 MPa (p. 66) against 0.600 MPa;
7. the saturated liquid and vapour of the 0.101325 MPa isobar (p. 34) against Appendix A
   (p. 18) interpolated to the normal boiling point of Table 1 (p. 1);
8. the isobar against the NIST Chemistry WebBook at 0.6 MPa, where the two tables that the
   audit saved are in ``.reference/papers/``: at the temperatures of the Technical Note, and
   between them with linear and with log-log interpolation of the rows of the Technical Note;
   what the temperatures of the Technical Note cost on the curve of the WebBook itself; and
   the integral of ``rho c_p`` of helium alone from 4.5 K to 10 K. That integral is not the
   quench integral: nothing is divided by a resistivity.
9. the rows from 2.000 K to 3.300 K: the lambda line, the smallest ``c_p`` and the
   temperatures T_A and T_M of p. 2 between which the table averages two state equations.

The gas constant is the CODATA 2022 value, since the source prints none. It takes nothing
from ``bforge``.
"""

import itertools
import math
import sys
from pathlib import Path
from typing import NamedTuple

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PAPERS_DIRECTORY = REPOSITORY_ROOT / ".reference" / "papers"
OUTPUT_PATH = REPOSITORY_ROOT / "output" / "audits" / "nist_helium" / "isobar_checks.txt"
WEBBOOK_PATHS = (
    PAPERS_DIRECTORY / "lemmon_2026_webbook_helium_0p6mpa_4_300k.tsv",
    PAPERS_DIRECTORY / "lemmon_2026_webbook_helium_0p6mpa_4_10k.tsv",
)

PRESSURE = 0.6e6  # Pa, heading of pp. 64 and 65
MOLAR_MASS = 4.0026e-3  # kg/mol, p. 1
GAS_CONSTANT = 8.314462618  # J/(mol K), CODATA 2022; the source prints none
BOILING_TEMPERATURE = 4.2221  # K at 101 325 Pa, Table 1, p. 1
CRITICAL_DENSITY = 69.64  # kg/m^3, Table 1, p. 1


class StateRow(NamedTuple):
    """A row of the first page of an isobar, in the units of the table."""

    temperature: float  # K
    density: float  # kg/m^3
    compressibility_factor: float  # PV/RT
    energy: float  # J/g
    enthalpy: float  # J/g
    entropy: float  # J/(g K)
    cv: float  # J/(g K)
    cp: float  # J/(g K)
    sound_speed: float  # m/s


class DerivativeRow(NamedTuple):
    """A row of the second page of an isobar, in the units of the table."""

    temperature: float  # K
    expansivity: float  # (T/V)(dV/dT)_p
    gruneisen: float  # (V/C_v)(dP/dT)_V
    compressibility: float  # (P/rho)(d rho/dP)_T
    dielectric: float  # dielectric constant minus 1
    conductivity: float  # W/(m K)
    viscosity: float  # micro Pa s
    diffusivity: float  # m^2/s
    prandtl: float


class Deviation(NamedTuple):
    """A number computed from a row, the number printed in the row and the rounding bound."""

    name: str
    computed: float
    printed: float
    bound: float


# Appendix B, PRESSURE = 0.600 [MPa], p. 64: TEMP, DENSITY, PV/RT, ENERGY, ENTHALPY, ENTROPY,
# Cv, Cp, VSOUND.
STATE_ROWS = tuple(
    StateRow(*values)
    for values in (
        (3.600, 148.8, 0.5393, 5.925, 9.959, 2.651, 2.180, 2.779, 261.7),
        (3.900, 146.1, 0.5069, 6.734, 10.84, 2.886, 2.298, 3.098, 256.0),
        (4.200, 143.1, 0.4807, 7.623, 11.82, 3.127, 2.376, 3.415, 249.7),
        (4.500, 139.6, 0.4598, 8.594, 12.89, 3.374, 2.430, 3.757, 242.7),
        (4.800, 135.7, 0.4436, 9.654, 14.08, 3.629, 2.472, 4.152, 234.8),
        (5.000, 132.7, 0.4352, 10.42, 14.94, 3.805, 2.496, 4.464, 228.9),
        (5.100, 131.2, 0.4318, 10.82, 15.39, 3.895, 2.508, 4.639, 225.7),
        (5.300, 127.8, 0.4266, 11.66, 16.36, 4.081, 2.532, 5.040, 219.0),
        (5.500, 124.0, 0.4236, 12.57, 17.41, 4.276, 2.557, 5.529, 211.5),
        (6.000, 112.2, 0.4292, 15.25, 20.60, 4.829, 2.631, 7.386, 190.1),
        (6.500, 95.65, 0.4646, 18.73, 25.00, 5.533, 2.735, 10.32, 168.2),
        (7.000, 76.99, 0.5360, 22.78, 30.57, 6.357, 2.854, 11.37, 157.5),
        (8.000, 52.91, 0.6824, 29.59, 40.93, 7.744, 2.991, 9.249, 161.8),
        (9.000, 41.12, 0.7805, 34.76, 49.35, 8.738, 3.048, 7.757, 173.4),
        (10.00, 34.24, 0.8437, 39.16, 56.68, 9.511, 3.079, 6.980, 185.2),
        (12.00, 26.27, 0.9163, 46.97, 69.81, 10.71, 3.113, 6.253, 206.4),
        (15.00, 19.91, 0.9672, 57.67, 87.81, 12.05, 3.134, 5.813, 233.3),
        (20.00, 14.45, 0.9993, 74.52, 116.0, 13.68, 3.142, 5.526, 270.5),
        (25.00, 11.44, 1.010, 90.85, 143.3, 14.89, 3.141, 5.401, 302.1),
        (30.00, 9.491, 1.014, 106.9, 170.1, 15.87, 3.138, 5.335, 330.3),
        (40.00, 7.109, 1.016, 138.7, 223.1, 17.40, 3.133, 5.269, 379.8),
        (50.00, 5.693, 1.015, 170.2, 275.6, 18.57, 3.129, 5.239, 423.2),
        (60.00, 4.751, 1.013, 201.6, 327.9, 19.52, 3.126, 5.223, 462.4),
        (80.00, 3.572, 1.011, 264.3, 432.2, 21.02, 3.123, 5.207, 532.0),
        (100.0, 2.863, 1.009, 326.7, 536.3, 22.18, 3.121, 5.201, 593.5),
        (120.0, 2.389, 1.007, 389.2, 640.3, 23.13, 3.120, 5.197, 649.1),
        (140.0, 2.050, 1.006, 451.5, 744.2, 23.93, 3.119, 5.196, 700.4),
        (160.0, 1.795, 1.005, 513.9, 848.1, 24.63, 3.119, 5.194, 748.1),
        (180.0, 1.597, 1.005, 576.3, 952.0, 25.24, 3.118, 5.194, 793.0),
        (200.0, 1.438, 1.004, 638.6, 1056.0, 25.79, 3.118, 5.193, 835.5),
        (220.0, 1.308, 1.004, 700.9, 1160.0, 26.28, 3.118, 5.193, 875.9),
        (240.0, 1.199, 1.004, 763.3, 1264.0, 26.73, 3.117, 5.193, 914.5),
        (260.0, 1.107, 1.003, 825.6, 1367.0, 27.15, 3.117, 5.193, 951.6),
        (280.0, 1.029, 1.003, 887.9, 1471.0, 27.53, 3.117, 5.193, 987.3),
        (300.0, 0.9602, 1.003, 950.3, 1575.0, 27.89, 3.117, 5.193, 1022.0),
    )
)

# Appendix B, PRESSURE = 0.600 [MPa], p. 65: TEMP, (T/V)(dV/dT)_P, (V/Cv)(dP/dT)_V,
# (P/rho)(d rho/dP)_T, DIEL - 1, CONDUCT, VISC, THDIFF, PRANDTL.
DERIVATIVE_ROWS = tuple(
    DerivativeRow(*values)
    for values in (
        (3.600, 0.2005, 1.372, 0.7510e-1, 0.5839e-1, 0.2029e-1, 4.533, 0.4906e-7, 0.6211),
        (3.900, 0.2534, 1.374, 0.8450e-1, 0.5733e-1, 0.2104e-1, 4.363, 0.4648e-7, 0.6425),
        (4.200, 0.3171, 1.378, 0.9667e-1, 0.5612e-1, 0.2164e-1, 4.193, 0.4429e-7, 0.6617),
        (4.500, 0.3958, 1.379, 0.1128, 0.5475e-1, 0.2209e-1, 4.026, 0.4212e-7, 0.6847),
        (4.800, 0.4958, 1.372, 0.1348, 0.5319e-1, 0.2239e-1, 3.862, 0.3975e-7, 0.7163),
        (5.000, 0.5795, 1.360, 0.1543, 0.5203e-1, 0.2251e-1, 3.755, 0.3800e-7, 0.7444),
        (5.100, 0.6281, 1.353, 0.1660, 0.5140e-1, 0.2255e-1, 3.701, 0.3707e-7, 0.7613),
        (5.300, 0.7429, 1.333, 0.1950, 0.5005e-1, 0.2259e-1, 3.594, 0.3509e-7, 0.8017),
        (5.500, 0.8889, 1.308, 0.2339, 0.4856e-1, 0.2258e-1, 3.487, 0.3295e-7, 0.8537),
        (6.000, 1.489, 1.214, 0.4155, 0.4389e-1, 0.2227e-1, 3.210, 0.2688e-7, 1.065),
        (6.500, 2.563, 1.082, 0.8359, 0.3738e-1, 0.2114e-1, 2.922, 0.2142e-7, 1.426),
        (7.000, 3.094, 0.9645, 1.252, 0.3004e-1, 0.1967e-1, 2.700, 0.2247e-7, 1.561),
        (8.000, 2.432, 0.8604, 1.339, 0.2060e-1, 0.1882e-1, 2.567, 0.3846e-7, 1.262),
        (9.000, 1.894, 0.8157, 1.235, 0.1600e-1, 0.1917e-1, 2.600, 0.6011e-7, 1.052),
        (10.00, 1.606, 0.7888, 1.159, 0.1331e-1, 0.1983e-1, 2.683, 0.8296e-7, 0.9444),
        (12.00, 1.333, 0.7565, 1.077, 0.1021e-1, 0.2137e-1, 2.892, 0.1301e-6, 0.8463),
        (15.00, 1.170, 0.7304, 1.027, 0.7732e-2, 0.2376e-1, 3.230, 0.2053e-6, 0.7903),
        (20.00, 1.070, 0.7087, 0.9979, 0.5610e-2, 0.2759e-1, 3.779, 0.3455e-6, 0.7567),
        (25.00, 1.032, 0.6975, 0.9885, 0.4438e-2, 0.3122e-1, 4.292, 0.5055e-6, 0.7424),
        (30.00, 1.013, 0.6907, 0.9852, 0.3683e-2, 0.3468e-1, 4.772, 0.6850e-6, 0.7339),
        (40.00, 0.9982, 0.6831, 0.9843, 0.2758e-2, 0.4121e-1, 5.653, 0.1100e-5, 0.7227),
        (50.00, 0.9931, 0.6789, 0.9854, 0.2208e-2, 0.4733e-1, 6.456, 0.1587e-5, 0.7145),
        (60.00, 0.9914, 0.6764, 0.9869, 0.1843e-2, 0.5314e-1, 7.202, 0.2142e-5, 0.7078),
        (80.00, 0.9911, 0.6734, 0.9894, 0.1385e-2, 0.6403e-1, 8.576, 0.3442e-5, 0.6975),
        (100.0, 0.9919, 0.6718, 0.9913, 0.1110e-2, 0.7418e-1, 9.842, 0.4981e-5, 0.6900),
        (120.0, 0.9928, 0.6707, 0.9927, 0.9266e-3, 0.8378e-1, 10.85, 0.6746e-5, 0.6732),
        (140.0, 0.9936, 0.6700, 0.9937, 0.7951e-3, 0.9293e-1, 12.00, 0.8723e-5, 0.6707),
        (160.0, 0.9942, 0.6695, 0.9946, 0.6962e-3, 0.1017, 13.09, 0.1091e-4, 0.6687),
        (180.0, 0.9948, 0.6691, 0.9952, 0.6193e-3, 0.1102, 14.15, 0.1328e-4, 0.6672),
        (200.0, 0.9953, 0.6688, 0.9957, 0.5576e-3, 0.1184, 15.18, 0.1585e-4, 0.6659),
        (220.0, 0.9957, 0.6686, 0.9961, 0.5071e-3, 0.1264, 16.18, 0.1860e-4, 0.6649),
        (240.0, 0.9961, 0.6684, 0.9965, 0.4650e-3, 0.1341, 17.15, 0.2153e-4, 0.6641),
        (260.0, 0.9964, 0.6683, 0.9968, 0.4294e-3, 0.1417, 18.10, 0.2464e-4, 0.6634),
        (280.0, 0.9967, 0.6681, 0.9970, 0.3988e-3, 0.1491, 19.03, 0.2792e-4, 0.6629),
        (300.0, 0.9969, 0.6680, 0.9973, 0.3723e-3, 0.1564, 19.95, 0.3136e-4, 0.6625),
    )
)

# Appendix B, PRESSURE = 0.600 [MPa], p. 64, below 3.600 K: the mark at the left margin,
# TEMP, DENSITY, Cp. The marks 1, 2 and 3 are the lambda temperature -+ 0.1, 0.01, 0.001 K.
LOW_ROWS = (
    ("", 2.000, 155.5, 5.731),
    ("1", 2.015, 155.5, 6.043),
    ("2", 2.105, 156.1, 9.754),
    ("3", 2.114, 156.2, 12.44),
    ("3", 2.116, 156.2, 7.438),
    ("2", 2.125, 156.2, 4.569),
    ("1", 2.215, 156.2, 2.409),
    ("", 2.400, 155.7, 1.926),
    ("", 2.700, 154.5, 1.922),
    ("", 3.000, 153.0, 2.090),
    ("", 3.300, 151.1, 2.438),
)

# Appendix B at 0.500 MPa (p. 62) and 0.800 MPa (p. 66): TEMP, DENSITY, PV/RT, Cp.
NEIGHBOUR_ROWS = {
    0.5e6: (
        (4.500, 136.8, 0.3910, 3.955),
        (6.000, 102.1, 0.3930, 10.04),
        (8.000, 41.34, 0.7279, 8.505),
        (10.00, 27.76, 0.8672, 6.635),
        (20.00, 12.05, 0.9991, 5.472),
        (50.00, 4.756, 1.012, 5.231),
        (100.0, 2.390, 1.007, 5.199),
        (300.0, 0.8005, 1.002, 5.193),
    ),
    0.8e6: (
        (4.500, 144.3, 0.5931, 3.480),
        (6.000, 123.6, 0.5194, 5.582),
        (8.000, 75.55, 0.6372, 9.324),
        (10.00, 47.80, 0.8057, 7.558),
        (20.00, 19.25, 1.000, 5.630),
        (50.00, 7.554, 1.020, 5.254),
        (100.0, 3.807, 1.012, 5.203),
        (300.0, 1.279, 1.004, 5.192),
    ),
}

# Appendix A, p. 18: TEMP, PRESSURE in MPa, then DENSITY, ENTHALPY and Cp of the liquid and
# of the vapour.
SATURATION_ROWS = (
    (4.200, 0.9923e-1, 125.4, 9.901, 5.170, 16.49, 30.74, 9.033),
    (4.250, 0.1040, 124.4, 10.17, 5.369, 17.31, 30.73, 9.291),
)
# Appendix B at 0.101325 MPa, p. 34, rows L and V at 4.222 K: DENSITY, ENTHALPY and Cp of
# the liquid and of the vapour.
BOILING_ISOBAR_ROW = (124.9, 10.02, 5.255, 16.84, 30.74, 9.144)
SATURATION_NAMES = (
    "rho liquid, kg/m^3",
    "h liquid, J/g",
    "c_p liquid, J/(g K)",
    "rho vapour, kg/m^3",
    "h vapour, J/g",
    "c_p vapour, J/(g K)",
)


def half_unit(printed: float) -> float:
    """Return half a unit of the fourth significant digit of a printed number."""
    return 0.5 * 10.0 ** (math.floor(math.log10(abs(printed))) - 3)


def relative_half_unit(printed: float) -> float:
    """Return the half unit of the fourth significant digit relative to the number."""
    return half_unit(printed) / abs(printed)


def heat_capacity_per_volume(density: float, cp: float) -> float:
    """Return ``rho c_p`` in J/(m^3 K) from the density in kg/m^3 and ``c_p`` in J/(g K)."""
    return 1.0e3 * density * cp


def row_deviations(state: StateRow, derivative: DerivativeRow) -> tuple[Deviation, ...]:
    """Return each column of a row computed from the other columns of the same row."""
    density, temperature = state.density, state.temperature
    rho = relative_half_unit(density)
    work = PRESSURE / density / 1.0e3  # p / rho in J/g
    factor = PRESSURE * MOLAR_MASS / (density * GAS_CONSTANT * temperature)
    diffusivity = derivative.conductivity / heat_capacity_per_volume(density, state.cp)
    expansivity, compressibility = derivative.expansivity, derivative.compressibility
    slope = relative_half_unit(expansivity)
    stiffness = relative_half_unit(compressibility)
    difference = work / temperature * expansivity**2 / compressibility
    gruneisen = work / temperature * expansivity / (compressibility * state.cv)
    prandtl = 1.0e3 * state.cp * 1.0e-6 * derivative.viscosity / derivative.conductivity
    ratio = relative_half_unit(state.cp) + relative_half_unit(state.cv)
    sound_speed = math.sqrt(state.cp / state.cv * PRESSURE / (density * compressibility))
    transport = relative_half_unit(derivative.conductivity) + relative_half_unit(state.cp)
    return (
        Deviation(
            "PV/RT",
            factor,
            state.compressibility_factor,
            factor * rho + half_unit(state.compressibility_factor),
        ),
        Deviation(
            "h = u + p/rho",
            state.energy + work,
            state.enthalpy,
            half_unit(state.energy) + half_unit(state.enthalpy) + work * rho,
        ),
        Deviation(
            "THDIFF",
            diffusivity,
            derivative.diffusivity,
            diffusivity * (transport + rho) + half_unit(derivative.diffusivity),
        ),
        Deviation(
            "c_p - c_v",
            difference,
            state.cp - state.cv,
            difference * (rho + 2.0 * slope + stiffness)
            + half_unit(state.cp)
            + half_unit(state.cv),
        ),
        Deviation(
            "Grueneisen",
            gruneisen,
            derivative.gruneisen,
            gruneisen * (rho + slope + stiffness + relative_half_unit(state.cv))
            + half_unit(derivative.gruneisen),
        ),
        Deviation(
            "VSOUND",
            sound_speed,
            state.sound_speed,
            0.5 * sound_speed * (ratio + rho + stiffness) + half_unit(state.sound_speed),
        ),
        Deviation(
            "PRANDTL",
            prandtl,
            derivative.prandtl,
            prandtl * (transport + relative_half_unit(derivative.viscosity))
            + half_unit(derivative.prandtl),
        ),
    )


def product_lines() -> list[str]:
    """Return the rows with the heat capacity per volume in J/(m^3 K)."""
    lines = [
        "1. rows of p. 64 and rho c_p = 1000 * DENSITY * Cp",
        "T/K rho/(kg/m^3) c_p/(J/(g K)) rho c_p/(J/(m^3 K))",
    ]
    for state in STATE_ROWS:
        product = heat_capacity_per_volume(state.density, state.cp)
        lines.append(
            f"{state.temperature:7.3f} {state.density:8.4g} {state.cp:7.4g} {product:12.5g}"
        )
    return lines


def self_consistency_lines() -> list[str]:
    """Return, for each check, the largest difference between computed and printed."""
    worst: dict[str, tuple[float, float]] = {}
    largest: dict[str, float] = {}
    failures = []
    for state, derivative in zip(STATE_ROWS, DERIVATIVE_ROWS, strict=True):
        if state.temperature != derivative.temperature:
            failures.append(f"rows of pp. 64 and 65 do not pair at {state.temperature} K")
        for deviation in row_deviations(state, derivative):
            difference = abs(deviation.computed - deviation.printed)
            ratio = difference / deviation.bound
            if ratio > worst.get(deviation.name, (0.0, 0.0))[0]:
                worst[deviation.name] = (ratio, state.temperature)
            largest[deviation.name] = max(
                largest.get(deviation.name, 0.0), difference / abs(deviation.printed)
            )
            if ratio > 1.0:
                failures.append(f"{deviation.name} at {state.temperature} K: {ratio:.2f} bounds")
    lines = [
        "2. each row against its other columns, 3.6 K to 300 K",
        "check; largest |computed - printed| / rounding bound and where; "
        "largest |computed / printed - 1| in %",
    ]
    for name, (ratio, temperature) in worst.items():
        lines.append(
            f"{name:14s} {ratio:5.2f} at {temperature:6.1f} K  {100.0 * largest[name]:6.3f}"
        )
    lines.append("rows outside the rounding bound: " + ("; ".join(failures) or "none"))
    return lines


def cubic_integral(index: int) -> float:
    """Return the integral of ``c_p`` from row ``index`` to the next, in J/g.

    ``c_p`` is the cubic through the four rows around the interval, or through the four
    nearest rows at either end of ``STATE_ROWS``. Simpson's rule is exact for a cubic.
    """
    first = min(max(index - 1, 0), len(STATE_ROWS) - 4)
    nodes = STATE_ROWS[first : first + 4]

    def cubic(temperature: float) -> float:
        total = 0.0
        for node in nodes:
            term = node.cp
            for other in nodes:
                if other is not node:
                    term *= (temperature - other.temperature) / (
                        node.temperature - other.temperature
                    )
            total += term
        return total

    lower, upper = STATE_ROWS[index].temperature, STATE_ROWS[index + 1].temperature
    middle = 0.5 * (lower + upper)
    return (upper - lower) / 6.0 * (cubic(lower) + 4.0 * cubic(middle) + cubic(upper))


def enthalpy_lines() -> list[str]:
    """Return the enthalpy differences against the integral of the interpolated ``c_p``."""
    lines = [
        "3. enthalpy difference of neighbouring rows against the integral of c_p",
        "T/K from, to; dh/(J/g); linear/dh - 1 in %; cubic/dh - 1 in %; rounding of dh in %; "
        "mean c_p/(J/(g K)); whether linear, cubic are outside the rounding",
    ]
    total_trapezoid = 0.0
    for index, (lower, upper) in enumerate(itertools.pairwise(STATE_ROWS)):
        step = upper.temperature - lower.temperature
        trapezoid = 0.5 * (lower.cp + upper.cp) * step
        rise = upper.enthalpy - lower.enthalpy
        rounding = (half_unit(lower.enthalpy) + half_unit(upper.enthalpy)) / rise
        excess = trapezoid / rise - 1.0
        cubic_excess = cubic_integral(index) / rise - 1.0
        flags = "".join(
            f" {name}" if abs(value) > rounding else ""
            for name, value in (("linear", excess), ("cubic", cubic_excess))
        )
        if lower.temperature >= 4.2:
            total_trapezoid += trapezoid
        lines.append(
            f"{lower.temperature:6.1f} {upper.temperature:6.1f} {rise:8.3f} "
            f"{100.0 * excess:+6.2f} {100.0 * cubic_excess:+6.2f} {100.0 * rounding:5.2f} "
            f"{rise / step:7.3f} {flags}"
        )
    total_rise = STATE_ROWS[-1].enthalpy - STATE_ROWS[2].enthalpy
    lines.append(
        f"4.2 K to 300 K: dh = {total_rise:.1f} J/g, trapezoid = {total_trapezoid:.1f} J/g, "
        f"ratio - 1 = {100.0 * (total_trapezoid / total_rise - 1.0):+.2f} %"
    )
    return lines


def temperature_at_density(density: float) -> float:
    """Return the temperature in K at which the isobar has ``density``, in kg/m^3.

    The density falls with the temperature, and is interpolated linearly between two rows.
    """
    for lower, upper in itertools.pairwise(STATE_ROWS):
        if upper.density <= density <= lower.density:
            weight = (lower.density - density) / (lower.density - upper.density)
            return lower.temperature + weight * (upper.temperature - lower.temperature)
    return math.nan


def peak_lines() -> list[str]:
    """Return where the peaks lie and each row near them predicted from its neighbours."""
    highest_cp = max(STATE_ROWS, key=lambda state: state.cp)
    highest = max(STATE_ROWS, key=lambda state: state.density * state.cp)
    lines = [
        "4. the peak",
        f"largest c_p: {highest_cp.cp} J/(g K) at {highest_cp.temperature} K",
        f"largest rho c_p: {heat_capacity_per_volume(highest.density, highest.cp):.4g} "
        f"J/(m^3 K) at {highest.temperature} K",
        "T/K; rho c_p of the row; linear prediction from its two neighbours; difference in %",
    ]
    for before, state, after in zip(STATE_ROWS[:-2], STATE_ROWS[1:-1], STATE_ROWS[2:], strict=True):
        if not 5.5 <= state.temperature <= 10.0:
            continue
        weight = (state.temperature - before.temperature) / (after.temperature - before.temperature)
        first = heat_capacity_per_volume(before.density, before.cp)
        last = heat_capacity_per_volume(after.density, after.cp)
        predicted = first + weight * (last - first)
        actual = heat_capacity_per_volume(state.density, state.cp)
        lines.append(
            f"{state.temperature:6.1f} {actual:10.4g} {predicted:10.4g} "
            f"{100.0 * (predicted / actual - 1.0):+6.1f}"
        )
    lines.append(
        "density within 20 % of the critical density from "
        f"{temperature_at_density(1.2 * CRITICAL_DENSITY):.2f} K to "
        f"{temperature_at_density(0.8 * CRITICAL_DENSITY):.2f} K"
    )
    return lines


def ideal_gas_lines() -> list[str]:
    """Return the rows at 100, 200 and 300 K against the ideal gas."""
    ideal_cp = 2.5 * GAS_CONSTANT / MOLAR_MASS
    lines = [
        "5. ideal gas",
        f"5 R / (2 M) = {ideal_cp:.1f} J/(kg K)",
        "T/K; rho/ideal - 1 in %; c_p/ideal - 1 in %; rho c_p/(5p/2T) - 1 in %; "
        "implied B in cm^3/mol and what the rounding of rho allows",
    ]
    for state in STATE_ROWS:
        if state.temperature not in (100.0, 200.0, 300.0):
            continue
        ideal_density = PRESSURE * MOLAR_MASS / (GAS_CONSTANT * state.temperature)
        factor = ideal_density / state.density
        virial = (factor - 1.0) * MOLAR_MASS / state.density
        virial_rounding = factor * relative_half_unit(state.density) * MOLAR_MASS / state.density
        product = heat_capacity_per_volume(state.density, state.cp)
        ideal_product = 2.5 * PRESSURE / state.temperature
        lines.append(
            f"{state.temperature:5.0f} {100.0 * (state.density / ideal_density - 1.0):+6.3f} "
            f"{100.0 * (1.0e3 * state.cp / ideal_cp - 1.0):+6.3f} "
            f"{100.0 * (product / ideal_product - 1.0):+6.3f} "
            f"{1.0e6 * virial:6.2f} +/- {1.0e6 * virial_rounding:.2f}"
        )
    return lines


def neighbour_lines() -> list[str]:
    """Return ``rho c_p`` at 0.500 and 0.800 MPa against 0.600 MPa."""
    at_pressure = {
        state.temperature: heat_capacity_per_volume(state.density, state.cp) for state in STATE_ROWS
    }
    lines = ["6. rho c_p in J/(m^3 K) at 0.500, 0.600 and 0.800 MPa, and the ratios to 0.600 MPa"]
    lower_rows, upper_rows = NEIGHBOUR_ROWS[0.5e6], NEIGHBOUR_ROWS[0.8e6]
    for lower_row, upper_row in zip(lower_rows, upper_rows, strict=True):
        temperature = lower_row[0]
        lower = heat_capacity_per_volume(lower_row[1], lower_row[3])
        upper = heat_capacity_per_volume(upper_row[1], upper_row[3])
        middle = at_pressure[temperature]
        lines.append(
            f"{temperature:6.1f} {lower:10.4g} {middle:10.4g} {upper:10.4g} "
            f"{lower / middle:6.3f} {upper / middle:6.3f}"
        )
    for pressure, rows in NEIGHBOUR_ROWS.items():
        worst = 0.0
        for temperature, density, printed, _cp in rows:
            factor = pressure * MOLAR_MASS / (density * GAS_CONSTANT * temperature)
            bound = factor * relative_half_unit(density) + half_unit(printed)
            worst = max(worst, abs(factor - printed) / bound)
        lines.append(
            f"PV/RT of the rows at {pressure / 1.0e6:.1f} MPa: largest difference / rounding "
            f"bound {worst:.2f}"
        )
    return lines


def saturation_lines() -> list[str]:
    """Return Appendix A at the normal boiling point against the 0.101325 MPa isobar."""
    below, above = SATURATION_ROWS
    weight = (BOILING_TEMPERATURE - below[0]) / (above[0] - below[0])
    pressure = below[1] + weight * (above[1] - below[1])
    lines = [
        "7. Appendix A interpolated to 4.2221 K against the L and V rows at 0.101325 MPa",
        f"saturation pressure: {pressure:.5f} MPa against 0.101325 MPa",
    ]
    for name, low, high, isobar in zip(
        SATURATION_NAMES, below[2:], above[2:], BOILING_ISOBAR_ROW, strict=True
    ):
        interpolated = low + weight * (high - low)
        lines.append(
            f"{name:20s} {interpolated:8.4g} against {isobar:8.4g} "
            f"({100.0 * (interpolated / isobar - 1.0):+.2f} %)"
        )
    return lines


def read_webbook() -> tuple[dict[float, tuple[float, float, float]], list[str]]:
    """Return the saved WebBook tables by temperature, and notes.

    A value is the density in kg/m^3, ``c_p`` in J/(g K) and the enthalpy in kJ/kg. A row
    whose pressure is not 0.6 MPa is left out and named in the notes.
    """
    table: dict[float, tuple[float, float, float]] = {}
    notes = []
    for path in WEBBOOK_PATHS:
        if not path.exists():
            notes.append(f"not found: {path.relative_to(REPOSITORY_ROOT)}")
            continue
        header, *rows = [line.split("\t") for line in path.read_text().splitlines() if line]
        temperature_column = header.index("Temperature (K)")
        pressure_column = header.index("Pressure (MPa)")
        density_column = header.index("Density (kg/m3)")
        cp_column = header.index("Cp (J/g*K)")
        enthalpy_column = header.index("Enthalpy (kJ/kg)")
        for row in rows:
            if float(row[pressure_column]) != 0.6:
                notes.append(
                    f"{path.name}: left out a row at {row[temperature_column]} K and "
                    f"{row[pressure_column]} MPa, labelled {row[-1]}"
                )
                continue
            table[float(row[temperature_column])] = (
                float(row[density_column]),
                float(row[cp_column]),
                float(row[enthalpy_column]),
            )
    return table, notes


def interpolate(temperature: float, logarithmic: bool) -> float:
    """Return ``rho c_p`` in J/(m^3 K) between the rows of the Technical Note.

    The interpolation is linear in the temperature, or linear in the logarithms of both.
    """
    for lower, upper in itertools.pairwise(STATE_ROWS):
        if lower.temperature <= temperature <= upper.temperature:
            first = heat_capacity_per_volume(lower.density, lower.cp)
            last = heat_capacity_per_volume(upper.density, upper.cp)
            if logarithmic:
                weight = math.log(temperature / lower.temperature) / math.log(
                    upper.temperature / lower.temperature
                )
                return first * math.pow(last / first, weight)
            weight = (temperature - lower.temperature) / (upper.temperature - lower.temperature)
            return first + weight * (last - first)
    return math.nan


def trapezoid(temperatures: list[float], values: list[float]) -> float:
    """Return the trapezoidal integral of ``values`` over ``temperatures``."""
    return sum(
        0.5 * (first + last) * (upper - lower)
        for lower, upper, first, last in zip(
            temperatures[:-1], temperatures[1:], values[:-1], values[1:], strict=True
        )
    )


def webbook_node_lines(table: dict[float, tuple[float, float, float]]) -> list[str]:
    """Return the rows of the Technical Note against the WebBook at the same temperature."""
    lines = [
        "8a. Technical Note against WebBook at the rows of the Technical Note",
        "T/K; rho TN, WebBook, TN/WebBook - 1 in %; c_p likewise; rho c_p/(J/(m^3 K)) likewise",
    ]
    for state in STATE_ROWS:
        if state.temperature not in table:
            continue
        density, cp, _ = table[state.temperature]
        product = heat_capacity_per_volume(state.density, state.cp)
        reference = heat_capacity_per_volume(density, cp)
        lines.append(
            f"{state.temperature:6.1f} {state.density:7.4g} {density:8.5g} "
            f"{100.0 * (state.density / density - 1.0):+6.2f}  {state.cp:6.4g} {cp:7.5g} "
            f"{100.0 * (state.cp / cp - 1.0):+6.2f}  {product:10.4g} {reference:10.5g} "
            f"{100.0 * (product / reference - 1.0):+6.2f}"
        )
    return lines


def webbook_between_lines(table: dict[float, tuple[float, float, float]]) -> list[str]:
    """Return the Technical Note interpolated between its rows against the WebBook."""
    lines = [
        "8b. between the rows: TN interpolated / WebBook - 1 in %, linear and log-log",
        "T/K; rho c_p WebBook/(J/(m^3 K)); linear; log-log",
    ]
    nodes = {state.temperature for state in STATE_ROWS}
    for temperature in sorted(table):
        if temperature in nodes or not 4.2 < temperature < 300.0:
            continue
        reference = heat_capacity_per_volume(*table[temperature][:2])
        linear = interpolate(temperature, logarithmic=False)
        logarithmic = interpolate(temperature, logarithmic=True)
        if temperature < 30.0 or temperature % 10.0 == 0.0:
            lines.append(
                f"{temperature:7.2f} {reference:10.5g} {100.0 * (linear / reference - 1.0):+6.2f} "
                f"{100.0 * (logarithmic / reference - 1.0):+6.2f}"
            )
    return lines


def webbook_grid_lines(table: dict[float, tuple[float, float, float]]) -> list[str]:
    """Return what the temperatures of the Technical Note cost on the WebBook curve itself."""
    grid = [4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 9.0, 10.0]
    fine = [temperature for temperature in sorted(table) if 4.5 <= temperature <= 10.0]
    if any(temperature not in table for temperature in grid) or len(fine) < 23:
        return ["8c. the WebBook table from 4 K to 10 K in steps of 0.25 K is not there"]
    lines = [
        "8c. WebBook sampled at 4.5, 5, 5.5, 6, 6.5, 7, 8, 9 and 10 K and interpolated "
        "linearly, against the WebBook itself, in %",
    ]
    coarse = [heat_capacity_per_volume(*table[temperature][:2]) for temperature in grid]
    for temperature in fine:
        if temperature in grid:
            continue
        index = max(i for i, node in enumerate(grid) if node < temperature)
        weight = (temperature - grid[index]) / (grid[index + 1] - grid[index])
        linear = coarse[index] + weight * (coarse[index + 1] - coarse[index])
        reference = heat_capacity_per_volume(*table[temperature][:2])
        lines.append(f"{temperature:7.2f} {100.0 * (linear / reference - 1.0):+6.2f}")
    (_, lower_cp, lower_enthalpy), (_, upper_cp, upper_enthalpy) = table[6.5], table[7.0]
    lines.append(
        "WebBook from 6.5 K to 7.0 K, trapezoid of c_p over the enthalpy rise - 1: "
        f"{100.0 * (0.25 * (lower_cp + upper_cp) / (upper_enthalpy - lower_enthalpy) - 1.0):+.2f} %"
    )
    fine_integral = trapezoid(fine, [heat_capacity_per_volume(*table[t][:2]) for t in fine])
    coarse_integral = trapezoid(grid, coarse)
    own_nodes = [s.temperature for s in STATE_ROWS if 4.5 <= s.temperature <= 10.0]
    own = [interpolate(temperature, logarithmic=False) for temperature in own_nodes]
    common = [interpolate(temperature, logarithmic=False) for temperature in grid]
    lines += [
        "integral of rho c_p of helium alone from 4.5 K to 10 K, in J/m^3 (not the quench "
        "integral):",
        f"WebBook, trapezoid in steps of 0.25 K: {fine_integral:.4g}",
        f"WebBook at the nine temperatures above: {coarse_integral:.4g} "
        f"({100.0 * (coarse_integral / fine_integral - 1.0):+.2f} %)",
        f"Technical Note at the same nine temperatures: {trapezoid(grid, common):.4g} "
        f"({100.0 * (trapezoid(grid, common) / fine_integral - 1.0):+.2f} %)",
        f"Technical Note at its twelve rows: {trapezoid(own_nodes, own):.4g} "
        f"({100.0 * (trapezoid(own_nodes, own) / fine_integral - 1.0):+.2f} %)",
    ]
    return lines


def webbook_lines() -> list[str]:
    """Return the comparison with the saved tables of the NIST Chemistry WebBook."""
    table, notes = read_webbook()
    lines = ["8. NIST Chemistry WebBook at 0.6 MPa", *notes]
    if not table:
        return lines
    for section in (webbook_node_lines, webbook_between_lines, webbook_grid_lines):
        lines += ["", *section(table)]
    return lines


def low_lines() -> list[str]:
    """Return the rows below 3.6 K with the lambda line and the overlap of p. 2."""
    lines = [
        "9. below 3.6 K at 0.600 MPa",
        "mark; T/K; rho c_p/(J/(m^3 K)); T_A/K and T_M/K of p. 2 at the density of the row; "
        "whether the row lies between them",
    ]
    nearest = [temperature for mark, temperature, _, _ in LOW_ROWS if mark == "3"]
    for mark, temperature, density, cp in LOW_ROWS:
        shift = 0.0056 * (density - 140.0) + 0.035 * max(0.0, density - 180.0)
        averaged = 2.53 - shift < temperature < 2.98 - shift
        lines.append(
            f"{mark:1s} {temperature:6.3f} {heat_capacity_per_volume(density, cp):10.4g} "
            f"{2.53 - shift:6.3f} {2.98 - shift:6.3f} {'averaged' if averaged else ''}"
        )
    smallest = min(LOW_ROWS, key=lambda row: row[3])
    lines += [
        f"lambda temperature, the mean of the two rows marked 3: {sum(nearest) / 2.0:.3f} K",
        f"smallest c_p: {smallest[3]} J/(g K) at {smallest[1]} K",
    ]
    return lines


def main() -> None:
    """Print the checks and write them to ``OUTPUT_PATH``."""
    sections = (
        product_lines,
        self_consistency_lines,
        enthalpy_lines,
        peak_lines,
        ideal_gas_lines,
        neighbour_lines,
        saturation_lines,
        webbook_lines,
        low_lines,
    )
    report = "\n\n".join("\n".join(section()) for section in sections) + "\n"
    sys.stdout.write(report)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report)


if __name__ == "__main__":
    main()
