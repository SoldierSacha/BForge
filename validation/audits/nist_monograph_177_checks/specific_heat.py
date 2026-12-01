"""Eq. (7-1) of NIST Monograph 177 against its own Tables 7.2 and 7.3, and Table 7.1.

The sheet is ``validation/audits/nist_monograph_177.md``. Run it from the repository root
with the system Python, which has NumPy and SciPy::

    python3 -I validation/audits/nist_monograph_177_checks/specific_heat.py

``TABLE_7_3`` is Table 7.3, pp. 7-12 and 7-13, "Calculated Specific Heat Values [Equation
(7-1)] (4-300 K)", one value for each kelvin from 4 K to 300 K, in J/(kg K). It was read from
the page images of the Internet Archive scan (leaves n241 and n242 of the item
``propertiesofcopp177simo``), because the page images inside the NIST PDF have digits of
these tables replaced by other digits, and compared with the text layer of the PDF, which
differs in three cells (71, 288 and 290 K) where the image is clear. ``TABLE_7_2`` holds the
rows of Table 7.2, pp. 7-2 to 7-11, at the temperatures of the sheet: the measured values,
with that of Ref. 7.13 apart because it lies off the others, and the "Predicted" value
printed beside them.

It prints (1) Eq. (7-1) with the printed coefficients beside Table 7.3 and the number of rows
that it reproduces to the three figures the table prints, (2) the same with the coefficient
of (log T)^2 moved within the rounding of its last printed digit, and with a least-squares
fit of all five coefficients bounded by the rounding of each, (3) the measured values of
Table 7.2 beside Eq. (7-1), Table 7.3 and the polynomial of Table 7.1, as printed and with the
sign of A_6 reversed. It takes nothing from ``bforge``.
"""

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.optimize import lsq_linear

TABLE_7_3 = """
0.112 0.149 0.214 0.309 0.442 0.622 0.855 1.15 1.52 1.97 2.5 3.13 3.86 4.69 5.64 6.7 7.88
9.18 10.6 12.2 13.8 15.6 17.5 19.6 21.7 24 26.3 28.8 31.4 34.1 36.9 39.7 42.7 45.7 48.9 52.1
55.3 58.6 62 65.5 68.9 72.5 76 79.6 83.3 86.9 90.6 94.3 98 102 106 109
113 117 120 124 128 132 135 139 143 146 150 154 157 161 164 168 171 175 178 181 185 188 191
195 198 201 204 207 210 213 216 219 222 225 228 230 233 236 238 241 244 246 249 251 253 256
258 260 263 265 267 269
271 273 276 278 279 281 283 285 287 289 291 292 294 296 297 299 301 302 304 305 307 308 309
311 312 314 315 316 317 319 320 321 322 323 324 325 327 328 329 330 331 332 333 333 334 335
336 337 338 339 339 340
341 342 343 343 344 345 345 346 347 347 348 349 349 350 350 351 351 352 352 353 353 354 354
355 355 356 356 357 357 358 358 358 359 359 359 360 360 361 361 361 362 362 362 362 363 363
363
364 364 364 364 365 365 365 365 366 366 366 366 367 367 367 367 367 368 368 368 368 368 369
369 369 369 369 369 370 370 370 370 370 370 370 371 371 371 371 371 371 371 372 372 372 372
372
372 372 372 373 373 373 373 373 373 373 373 373 374 374 374 374 374 374 374 374 374 374 375
375 375 375 375 375 375 375 375 376 376 376 376 376 376 376 376 376 376 377 377 377 377 377
377
"""
FIRST_TEMPERATURE = 4

# Temperature in K: (measured values of the other references, measured value of Ref. 7.13,
# "Predicted" value), J/(kg K), Table 7.2.
TABLE_7_2 = {
    4.0: ((0.092, 0.092, 0.091), None, 0.112),
    4.2: ((), 0.100, 0.117),
    10.0: ((0.920, 0.880, 0.872), 0.810, 0.855),
    20.0: ((7.49, 7.27, 7.45, 7.27), 7.20, 7.88),
    30.0: ((26.7, 26.5, 26.7, 26.6, 26.6), 29.5, 26.3),
    50.0: ((96.9, 96.8, 96.6), 89.1, 90.6),
    77.0: ((196.0,), None, 188.0),
    100.0: ((252.0, 253.0, 256.0, 251.0, 252.0), 237.0, 253.0),
    150.0: ((322.0, 323.0, 323.0), None, 333.0),
    200.0: ((356.0, 356.0, 360.0, 356.0, 356.0), 345.0, 362.0),
    250.0: ((374.0, 374.0, 374.0), None, 372.0),
    300.0: ((386.0, 385.0, 386.0, 385.0, 385.0), 380.0, 377.0),
}
ROUNDING = np.array([0.0005, 0.0005, 0.005, 0.0005, 0.00005])  # half the last printed digit
PRINTED_TEMPERATURES = (4, 5, 6, 10, 20, 30, 50, 77, 100, 150, 200, 250, 273, 293, 300)


def load_equations() -> ModuleType:
    """Return the module ``equations.py`` of this folder."""
    spec = importlib.util.spec_from_file_location(
        "equations", Path(__file__).with_name("equations.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def three_figures(value: float) -> float:
    """Return a value rounded to three significant figures."""
    return round(value, 2 - math.floor(math.log10(abs(value))))


def evaluate(coefficients: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    """Return Cp of the form of Eq. (7-1), in J/(kg K), at temperatures in K."""
    return 10.0 ** (np.vander(np.log10(temperatures), 5, increasing=True) @ coefficients)


def rows_reproduced(values: np.ndarray, table: np.ndarray) -> int:
    """Return how many values equal the table when rounded to three figures."""
    return sum(1 for value, row in zip(values, table, strict=True) if three_figures(value) == row)


def print_against_table_7_3(
    printed: np.ndarray, temperatures: np.ndarray, table: np.ndarray
) -> None:
    """Print Eq. (7-1) with the printed coefficients beside Table 7.3."""
    values = evaluate(printed, temperatures)
    deviation = values / table - 1.0
    sys.stdout.write("(1) Eq. (7-1) as printed against Table 7.3\n")
    sys.stdout.write("T [K]  Table 7.3  Eq. (7-1)  Eq./Table - 1\n")
    for temperature in PRINTED_TEMPERATURES:
        index = temperature - FIRST_TEMPERATURE
        sys.stdout.write(
            f"{temperature:5d}  {table[index]:9g}  {values[index]:9.4g}  "
            f"{100.0 * deviation[index]:+6.2f} %\n"
        )
    sys.stdout.write(
        f"rows reproduced to three figures: {rows_reproduced(values, table)} of {table.size}; "
        f"deviation from {100.0 * deviation.max():+.2f} % at {temperatures[deviation.argmax()]} K "
        f"to {100.0 * deviation.min():+.2f} % at {temperatures[deviation.argmin()]} K\n"
    )


def print_within_rounding(printed: np.ndarray, temperatures: np.ndarray, table: np.ndarray) -> None:
    """Print how well coefficients within the rounding of the printed ones give Table 7.3."""
    sys.stdout.write("(2) coefficients within the rounding of the printed digits\n")
    best_count, best_coefficient = 0, printed[2]
    for step in range(-500, 500):
        trial = printed.copy()
        trial[2] = printed[2] + step * 1.0e-5
        count = rows_reproduced(evaluate(trial, temperatures), table)
        if count > best_count:
            best_count, best_coefficient = count, trial[2]
    trial = printed.copy()
    trial[2] = best_coefficient
    worst = np.abs(evaluate(trial, temperatures) / table - 1.0).max()
    sys.stdout.write(
        f"(log T)^2 coefficient {best_coefficient:.5f} alone: {best_count} of {table.size} rows, "
        f"largest deviation {100.0 * worst:.2f} %\n"
    )
    design = np.vander(np.log10(temperatures), 5, increasing=True)
    fit = lsq_linear(design, np.log10(table) - design @ printed, bounds=(-ROUNDING, ROUNDING))
    bounded = printed + fit.x
    values = evaluate(bounded, temperatures)
    sys.stdout.write(
        f"all five within their rounding: {np.array2string(bounded, precision=6)}: "
        f"{rows_reproduced(values, table)} of {table.size} rows, "
        f"largest deviation {100.0 * np.abs(values / table - 1.0).max():.2f} %\n"
    )
    for position, half_width in enumerate(ROUNDING):
        reach = 10.0 ** (half_width * math.log10(300.0) ** position) - 1.0
        sys.stdout.write(
            f"rounding of coefficient {position} moves Cp(300 K) by +-{100.0 * reach:.2f} %\n"
        )


def print_against_table_7_2(equations: ModuleType, table: np.ndarray) -> None:
    """Print the measured values of Table 7.2 beside the monograph's representations."""
    reversed_sign = list(equations.TABLE_7_1_COEFFICIENTS)
    reversed_sign[6] = -reversed_sign[6]
    sys.stdout.write("(3) measured values of Table 7.2 beside the representations, J/(kg K)\n")
    sys.stdout.write(
        "T [K]  measured (Ref. 7.13)  'Predicted'  Table 7.3  Eq. (7-1) (against the mean "
        "measured)  Table 7.1 as printed  Table 7.1 with -A_6\n"
    )
    for temperature, (measured, reference_13, predicted) in TABLE_7_2.items():
        printed = equations.specific_heat(temperature, equations.SPECIFIC_HEAT_COEFFICIENTS)
        index = round(temperature) - FIRST_TEMPERATURE
        tabulated = f"{table[index]:g}" if temperature == round(temperature) else "none"
        polynomial = equations.specific_heat_table_7_1(
            temperature, equations.TABLE_7_1_COEFFICIENTS
        )
        corrected = equations.specific_heat_table_7_1(temperature, tuple(reversed_sign))
        values = measured or (reference_13,)
        against = 100.0 * (printed * len(values) / sum(values) - 1.0)
        span = f"{min(measured):g} to {max(measured):g}" if measured else "none"
        sys.stdout.write(
            f"{temperature:5.1f}  {span} ({reference_13})  {predicted:g}  {tabulated}  "
            f"{printed:.4g} ({against:+.1f} %)  {polynomial:.4g}  {corrected:.4g}"
            f"{'' if temperature >= 30.0 else ' (below its 30 K)'}\n"
        )


def main() -> None:
    """Print the three comparisons."""
    equations = load_equations()
    table = np.array([float(cell) for cell in TABLE_7_3.split()])
    temperatures = np.arange(FIRST_TEMPERATURE, FIRST_TEMPERATURE + table.size)
    sys.stdout.write(f"Table 7.3: {table.size} rows, {temperatures[0]} K to {temperatures[-1]} K\n")
    printed = np.array(equations.SPECIFIC_HEAT_COEFFICIENTS)
    print_against_table_7_3(printed, temperatures, table)
    print_within_rounding(printed, temperatures, table)
    print_against_table_7_2(equations, table)


if __name__ == "__main__":
    main()
