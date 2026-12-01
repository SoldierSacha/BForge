"""Eqs. (1) and (2) and Tables 2 and 3 of White and Collocott (1984), as printed.

The sheet is ``validation/audits/white_collocott_1984.md``. This module holds the one
transcription of each printed number of the heat capacity of copper; the other scripts of
this folder import it. Run it from the repository root to print what it holds::

    uv run python validation/audits/white_collocott_1984_checks/printed_values.py

It is plain Python and takes nothing from ``bforge``. Every number was read from the crops
that ``crop_regions.py`` cuts out of the pages at 600 dpi, since the file has no text layer.

- Eq. (1), p. 1253: ``C_p = sum_{i=1}^{6} A_i T^(2i-1)`` in mJ/(mol K), "where (1 mol =
  63.54 g)", the "copper reference equation" of Osborne et al., which "gives values in Table
  2 (T<25/K)". Each ``A_i`` is printed with five significant digits.
- Eq. (2), p. 1253: ``C_p = sum_{n=0}^{8} a_n (T/100)^n`` in J/(mol K), the "eighth-order
  interpolating polynomial" of Section 2.2, "25-300 K". Each ``a_n`` is printed with seven
  significant digits, ``a_0`` with six.
- Table 2, p. 1252: "Heat capacity of copper (J mol^-1 K^-1) (m.p. 1356 K)", ``C_p`` at 50
  temperatures from 1 to 1300 K and ``C_v`` from 40 K. The values are kept as text so that
  the number of printed digits is not lost.
- Table 3, p. 1254: "Spline coefficients of copper for C_p (J mol^-1 K^-1) as a function of
  T/100", with the footnote ``C_p(T/100) = a_0 + a_1 t + a_2 t^2 + a_3 t^3`` "for the range
  T_min/100 <= T/100 < T_max/100 and t = (T - T_min)/100".
- Section 2.5, p. 1254: "The molar volume V = 7.09 cm^3 at 300 K, increasing to 7.53 cm^3
  at 1300 K."
"""

import sys

MOLAR_MASS_PRINTED = 63.54e-3  # kg/mol, p. 1253: "(1 mol = 63.54 g)"
MOLAR_VOLUME_300_K = 7.09e-6  # m^3/mol, p. 1254
MOLAR_VOLUME_1300_K = 7.53e-6  # m^3/mol, p. 1254

# Eq. (1), A_1 to A_6, in mJ/(mol K^(2i)).
EQUATION_1_COEFFICIENTS = (6.9434e-1, 4.7548e-2, 1.6314e-6, 9.4786e-8, -1.3639e-10, 5.3898e-14)
# One unit of the last printed digit of each A_i.
EQUATION_1_LAST_DIGITS = (1e-5, 1e-6, 1e-10, 1e-12, 1e-14, 1e-18)
EQUATION_1_UPPER_LIMIT = 25.0  # K

# Eq. (2), a_0 to a_8, in J/(mol K).
EQUATION_2_COEFFICIENTS = (
    4.89287,
    -57.51701,
    238.2039,
    -345.4283,
    275.8975,
    -132.5425,
    38.17399,
    -6.07962,
    0.4118687,
)
# One unit of the last printed digit of each a_n.
EQUATION_2_LAST_DIGITS = (1e-5, 1e-5, 1e-4, 1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-7)
EQUATION_2_LOWER_LIMIT = 25.0  # K
EQUATION_2_UPPER_LIMIT = 300.0  # K

# Table 3: T_min/100, T_max/100, a_0, a_1, a_2, a_3 of the eight cubics.
SPLINE_SEGMENTS = (
    (0.2500, 0.2900, 0.96297, 12.4259, 39.90450, 64.76260),
    (0.2900, 0.4473, 1.528, 15.9290, 47.67600, -89.74840),
    (0.4473, 0.6920, 4.864, 24.2660, 5.32370, -29.05100),
    (0.6920, 1.3946, 10.695, 21.6530, -16.00300, 5.24250),
    (1.3946, 2.0000, 19.827, 6.9300, -4.95240, 1.87360),
    (2.0000, 3.3000, 22.623, 2.9936, -1.54960, 0.37240),
    (3.3000, 12.3750, 24.714, 0.8526, -0.09737, 0.00873),
    (12.3750, 13.0000, 30.960, 1.2433, 0.14040, 1.50800),
)
SPLINE_LOWER_LIMIT = 25.0  # K
SPLINE_UPPER_LIMIT = 1300.0  # K

# Table 2: T in K, C_p and C_v in J/(mol K), as printed. No C_v is printed below 40 K.
TABLE_2 = """
1 0.000743 -
2 0.00177 -
3 0.00337 -
4 0.00582 -
5 0.00943 -
6 0.0145 -
7 0.0213 -
8 0.0301 -
9 0.0414 -
10 0.0555 -
12 0.0936 -
14 0.149 -
16 0.225 -
18 0.328 -
20 0.462 -
25 0.963 -
30 1.693 -
35 2.64 -
40 3.74 3.74
50 6.15 6.14
60 8.595 8.58
70 10.86 10.83
80 12.85 12.80
90 14.56 14.49
100 16.01 15.91
120 18.25 18.11
140 19.87 19.65
160 21.05 20.78
180 21.94 21.59
200 22.63 22.23
220 23.17 22.72
240 23.60 23.07
260 23.94 23.36
280 24.22 23.58
300 24.45 23.74
350 24.88 24.02
400 25.25 24.23
450 25.61 24.44
500 25.91 24.58
550 26.21 24.70
600 26.48 24.79
650 26.73 24.87
700 26.99 24.94
800 27.48 25.03
900 28.04 25.15
1000 28.66 25.30
1100 29.48 25.57
1200 30.53 25.98
1250 31.12 26.22
1300 32.16 26.80
"""


def table_2_rows() -> list[tuple[float, str, str]]:
    """Return the rows of Table 2: T in K, then C_p and C_v as printed, in J/(mol K)."""
    rows = []
    for line in TABLE_2.split("\n"):
        if line:
            temperature, at_constant_pressure, at_constant_volume = line.split()
            rows.append((float(temperature), at_constant_pressure, at_constant_volume))
    return rows


def last_digit(printed: str) -> float:
    """Return one unit of the last printed digit of a tabulated value."""
    return 10.0 ** -len(printed.split(".")[1])


def equation_1(temperature: float) -> float:
    """Return C_p of Eq. (1) in J/(mol K) at a temperature in K."""
    return 1e-3 * sum(a * temperature ** (2 * i + 1) for i, a in enumerate(EQUATION_1_COEFFICIENTS))


def equation_1_slope(temperature: float) -> float:
    """Return dC_p/dT of Eq. (1) in J/(mol K^2) at a temperature in K."""
    return 1e-3 * sum(
        (2 * i + 1) * a * temperature ** (2 * i) for i, a in enumerate(EQUATION_1_COEFFICIENTS)
    )


def equation_2(temperature: float) -> float:
    """Return C_p of Eq. (2) in J/(mol K) at a temperature in K."""
    return sum(a * (temperature / 100) ** n for n, a in enumerate(EQUATION_2_COEFFICIENTS))


def equation_2_slope(temperature: float) -> float:
    """Return dC_p/dT of Eq. (2) in J/(mol K^2) at a temperature in K."""
    return 1e-2 * sum(
        n * a * (temperature / 100) ** (n - 1)
        for n, a in enumerate(EQUATION_2_COEFFICIENTS)
        if n > 0
    )


def spline_segment(temperature: float) -> tuple[float, ...]:
    """Return the row of Table 3 that holds a temperature in K from 25 to 1300 K."""
    for segment in SPLINE_SEGMENTS:
        if segment[0] <= temperature / 100 < segment[1]:
            return segment
    if temperature == SPLINE_UPPER_LIMIT:
        return SPLINE_SEGMENTS[-1]
    message = f"{temperature} K is outside Table 3"
    raise ValueError(message)


def spline(temperature: float, segment: tuple[float, ...] | None = None) -> float:
    """Return C_p of the splines of Table 3 in J/(mol K) at a temperature in K."""
    lower, _, a_0, a_1, a_2, a_3 = segment or spline_segment(temperature)
    offset = temperature / 100 - lower
    return a_0 + a_1 * offset + a_2 * offset**2 + a_3 * offset**3


def spline_slope(temperature: float, segment: tuple[float, ...] | None = None) -> float:
    """Return dC_p/dT of the splines of Table 3 in J/(mol K^2) at a temperature in K."""
    lower, _, _, a_1, a_2, a_3 = segment or spline_segment(temperature)
    offset = temperature / 100 - lower
    return 1e-2 * (a_1 + 2 * a_2 * offset + 3 * a_3 * offset**2)


def spline_curvature(temperature: float, segment: tuple[float, ...] | None = None) -> float:
    """Return d2C_p/dT2 of the splines of Table 3 in J/(mol K^3) at a temperature in K."""
    lower, _, _, _, a_2, a_3 = segment or spline_segment(temperature)
    offset = temperature / 100 - lower
    return 1e-4 * (2 * a_2 + 6 * a_3 * offset)


def main() -> None:
    """Print the coefficients and the tables as they are held here."""
    sys.stdout.write("Eq. (1), A_1 to A_6, mJ/(mol K): ")
    sys.stdout.write(", ".join(f"{a:.4e}" for a in EQUATION_1_COEFFICIENTS) + "\n")
    sys.stdout.write("Eq. (2), a_0 to a_8, J/(mol K): ")
    sys.stdout.write(", ".join(repr(a) for a in EQUATION_2_COEFFICIENTS) + "\n")
    sys.stdout.write("Table 3: T_min/100, T_max/100, a_0, a_1, a_2, a_3\n")
    for segment in SPLINE_SEGMENTS:
        sys.stdout.write("  " + "  ".join(f"{entry:10.5f}" for entry in segment) + "\n")
    sys.stdout.write("Table 2: T (K), C_p, C_v in J/(mol K)\n")
    for temperature, at_constant_pressure, at_constant_volume in table_2_rows():
        sys.stdout.write(f"  {temperature:6g}  {at_constant_pressure:>9s}  {at_constant_volume}\n")


if __name__ == "__main__":
    main()
