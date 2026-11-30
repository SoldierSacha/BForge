"""Curve of Fig. 3.9 of Gade (2019) against the printed fit, for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself", "Figs. 3.8 and 3.9 against Fig. 5.9", and "Table 3.3 against the fit"). Fig. 3.9
is read from its embedded raster, PDF p. 56, which ``gade_figures.py`` extracts into
``output/audits/rebco_gade/`` if it is not there yet; its axes are calibrated by
``ticks39.py``. It takes nothing from ``bforge``. Run it from the repository root::

    uv run python validation/audits/rebco_gade_checks/fig39.py

It traces the black I_c(T) curve and prints its ends and the temperature at which it crosses
50 kA. Then, at 13.27 and 13.5 T and with T_c0 = 90 and 92 K, it prints the REBCO area that
the curve implies, I_c over the J_c of Eq. (5.18), at seven temperatures and its spread, and,
for the areas 1.46 and 1.826 mm^2 at 50 kA and 4.5 K, the fit's J_c, I_c, I_op/I_c, the
current sharing temperature (the nearest of 200001 temperatures from 4.5 to 60 K) and the
margin.
"""

import sys

import numpy as np
from gade_figures import A_FIT, ALPHA, B_IRR0, BETA, P_EXP, Q_EXP, FloatValues, read_figure
from numpy.typing import NDArray

# Fig. 3.9: column of 0 K, pixels per K, row of 0 kA and pixels per kA.
FIG_3_9_ZERO_TEMPERATURE_COLUMN = 95.3
FIG_3_9_PIXELS_PER_KELVIN = (563 - 95.3) / 50.0
FIG_3_9_ZERO_CURRENT_ROW = 379.0
FIG_3_9_PIXELS_PER_KILOAMPERE = (379.0 - 24.0) / 80.0

READ_FIELDS = (13.27, 13.5)  # T
ZERO_FIELD_CRITICAL_TEMPERATURES = (90.0, 92.0)  # K
SAMPLE_TEMPERATURES = (10, 16.4, 20, 30, 40, 50)  # K
REBCO_AREAS_MM2 = (1.46, 1.826)
OPERATING_CURRENT = 50e3  # A
OPERATING_TEMPERATURE = 4.5  # K


def critical_current_density(
    peak_coil_field: float,
    conductor_temperature: FloatValues,
    zero_field_critical_temperature: float,
) -> FloatValues:
    """Return J_c(B, T) of Eq. (5.18), with 1 - T/T_c0 clipped at 0, in A/m^2.

    Parameters
    ----------
    peak_coil_field : float
        Field B, in T.
    conductor_temperature : FloatValues
        Temperature T, in K.
    zero_field_critical_temperature : float
        T_c0, in K.

    Returns
    -------
    FloatValues
        J_c, in A/m^2.
    """
    irreversibility_field = (
        B_IRR0
        * np.clip(1 - conductor_temperature / zero_field_critical_temperature, 0, None) ** ALPHA
    )
    reduced_field = peak_coil_field / irreversibility_field
    return (
        A_FIT
        / peak_coil_field
        * irreversibility_field**BETA
        * reduced_field**P_EXP
        * (1 - reduced_field) ** Q_EXP
    )


def trace_curve(image: NDArray[np.int_]) -> NDArray[np.float64]:
    """Return the black curve of Fig. 3.9, one point for each column in which it is found.

    A column is kept when its dark grey pixels (sum of RGB below 400, channels within 40)
    in rows 20 to 149 (before column 200) or 20 to 344 span fewer than 12 rows. The point
    is at their median row.

    Parameters
    ----------
    image : NDArray[np.int_]
        RGB raster of Fig. 3.9, of shape ``(rows, columns, 3)``.

    Returns
    -------
    NDArray[np.float64]
        Temperature in K and I_c in kA of each point, of shape ``(points, 2)``.
    """
    brightness = image.sum(axis=2)
    points = []
    for column in range(132, 562):
        last_row = 150 if column < 200 else 345
        dark = (brightness[20:last_row, column] < 400) & (
            np.ptp(image[20:last_row, column], axis=1) < 40
        )
        rows = np.where(dark)[0] + 20
        if rows.size and rows.max() - rows.min() < 12:
            points.append(
                (
                    (column - FIG_3_9_ZERO_TEMPERATURE_COLUMN) / FIG_3_9_PIXELS_PER_KELVIN,
                    (FIG_3_9_ZERO_CURRENT_ROW - np.median(rows)) / FIG_3_9_PIXELS_PER_KILOAMPERE,
                )
            )
    return np.array(points)


def print_implied_areas(
    curve: NDArray[np.float64], peak_coil_field: float, zero_field_critical_temperature: float
) -> None:
    """Print the REBCO area I_c / J_c that the curve implies at several temperatures.

    Parameters
    ----------
    curve : NDArray[np.float64]
        Temperature in K and I_c in kA of each point of the curve.
    peak_coil_field : float
        Field of the fit, in T.
    zero_field_critical_temperature : float
        T_c0 of the fit, in K.
    """
    area = (
        curve[:, 1]
        * 1e3
        / critical_current_density(peak_coil_field, curve[:, 0], zero_field_critical_temperature)
    )
    samples = ", ".join(
        f"T={temperature:.0f} {area[np.argmin(np.abs(curve[:, 0] - temperature))] * 1e6:.3f}"
        for temperature in SAMPLE_TEMPERATURES
    )
    sys.stdout.write(
        f"B={peak_coil_field} T Tc0={zero_field_critical_temperature:.0f}: "
        f"implied REBCO area Ic/Jc_fit (mm2): at T~{curve[0, 0]:.1f} {area[0] * 1e6:.3f}, "
        f"{samples}; spread {100 * (area.max() / area.min() - 1):.1f} %\n"
    )


def print_fit_at_operating_point(
    peak_coil_field: float, zero_field_critical_temperature: float, rebco_area_mm2: float
) -> None:
    """Print the fit's I_c, I_op/I_c and current sharing temperature at 50 kA and 4.5 K.

    Parameters
    ----------
    peak_coil_field : float
        Field of the fit, in T.
    zero_field_critical_temperature : float
        T_c0 of the fit, in K.
    rebco_area_mm2 : float
        Area of REBCO, in mm^2.
    """
    superconductor_current_density = OPERATING_CURRENT / (rebco_area_mm2 * 1e-6)
    temperatures = np.linspace(4.5, 60, 200001)
    densities = critical_current_density(
        peak_coil_field, temperatures, zero_field_critical_temperature
    )
    tcs = temperatures[np.argmin(np.abs(densities - superconductor_current_density))]
    density = critical_current_density(
        peak_coil_field, OPERATING_TEMPERATURE, zero_field_critical_temperature
    )
    sys.stdout.write(
        f"   fit B={peak_coil_field} T Tc0={zero_field_critical_temperature:.0f}, "
        f"area {rebco_area_mm2} mm2: Jc(4.5 K) {density:.4e} A/m2, "
        f"Ic(4.5 K) {density * rebco_area_mm2 * 1e-6 / 1e3:.2f} kA, "
        f"Iop/Ic {superconductor_current_density / density:.3f}, Tcs {tcs:.2f} K, "
        f"margin {tcs - OPERATING_TEMPERATURE:.2f} K\n"
    )


def main() -> None:
    """Print the curve of Fig. 3.9, the areas it implies and the fit at the operating point."""
    curve = trace_curve(read_figure("3.9"))
    sys.stdout.write(
        f"curve traced from T={curve[0, 0]:.2f} K, Ic={curve[0, 1]:.1f} kA "
        f"to T={curve[-1, 0]:.2f} K, Ic={curve[-1, 1]:.1f} kA ({len(curve)} cols)\n"
    )
    crossing = np.argmin(np.abs(curve[:, 1] - 50.0))
    sys.stdout.write(f"curve crosses 50 kA at T = {curve[crossing, 0]:.2f} K\n")
    for peak_coil_field in READ_FIELDS:
        for zero_field_critical_temperature in ZERO_FIELD_CRITICAL_TEMPERATURES:
            print_implied_areas(curve, peak_coil_field, zero_field_critical_temperature)
        for zero_field_critical_temperature in ZERO_FIELD_CRITICAL_TEMPERATURES:
            for rebco_area_mm2 in REBCO_AREAS_MM2:
                print_fit_at_operating_point(
                    peak_coil_field, zero_field_critical_temperature, rebco_area_mm2
                )


if __name__ == "__main__":
    main()
