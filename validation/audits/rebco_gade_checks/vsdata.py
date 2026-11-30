"""Printed fit of Gade (2019) against the data markers of Fig. 5.9, for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself": the fit against the data markers rather than the lines). Fig. 5.9 is read from its
embedded raster, PDF p. 100, which ``gade_figures.py`` extracts into
``output/audits/rebco_gade/`` if it is not there yet. It takes nothing from ``bforge``. Run
it from the repository root::

    uv run python validation/audits/rebco_gade_checks/vsdata.py

The markers are the blobs of ``markers59.py`` above 0.3 T, without those more than 36 px
high or wide. It prints, for each temperature and with T_c0 = 90 and 92 K, the rms of log10 of
the fit of Eq. (5.18) over the data, the fit over the data at the highest-field marker and
the number of markers at which the fit is zero; then the rms over all temperatures.
"""

import sys

import numpy as np
from gade_figures import (
    A_FIT,
    ALPHA,
    B_IRR0,
    BETA,
    FIG_5_9_SERIES,
    P_EXP,
    Q_EXP,
    box_centre,
    box_size,
    fig_5_9_field,
    fig_5_9_log_density,
    fig_5_9_marker_boxes,
    read_figure,
)
from numpy.typing import NDArray

ZERO_FIELD_CRITICAL_TEMPERATURES = (90.0, 92.0)  # K
# Largest height or width in px of a blob kept as a single marker.
LARGEST_MARKER_SIZE = 36


def critical_current_density(
    peak_coil_field: NDArray[np.float64],
    conductor_temperature: float,
    zero_field_critical_temperature: float,
) -> NDArray[np.float64]:
    """Return J_c(B, T) of Eq. (5.18), and 0 where B is not between 0 and B_irr(T).

    B / B_irr is clipped to [1e-12, 1] and 1 - B / B_irr to [0, 1] before the powers.

    Parameters
    ----------
    peak_coil_field : NDArray[np.float64]
        Field B, in T.
    conductor_temperature : float
        Temperature T, in K.
    zero_field_critical_temperature : float
        T_c0, in K.

    Returns
    -------
    NDArray[np.float64]
        J_c, in A/m^2.
    """
    irreversibility_field = (
        B_IRR0 * (1 - conductor_temperature / zero_field_critical_temperature) ** ALPHA
    )
    reduced_field = peak_coil_field / irreversibility_field
    density = (
        A_FIT
        / peak_coil_field
        * irreversibility_field**BETA
        * np.clip(reduced_field, 1e-12, 1) ** P_EXP
        * np.clip(1 - reduced_field, 0, 1) ** Q_EXP
    )
    return np.where((reduced_field > 0) & (reduced_field < 1), density, 0.0)


def marker_points(image: NDArray[np.int_], colour: tuple[int, int, int]) -> NDArray[np.float64]:
    """Return the single markers of a colour of Fig. 5.9 above 0.3 T, sorted by field.

    Parameters
    ----------
    image : NDArray[np.int_]
        RGB raster of Fig. 5.9, of shape ``(rows, columns, 3)``.
    colour : tuple[int, int, int]
        Palette colour of a series, in RGB.

    Returns
    -------
    NDArray[np.float64]
        Field in T and log10 of J_c in A/m^2 of each marker, of shape ``(markers, 2)``.
    """
    points = []
    for box in fig_5_9_marker_boxes(image, colour):
        if max(box_size(box)) > LARGEST_MARKER_SIZE:
            continue
        row, column = box_centre(box)
        field = fig_5_9_field(column)
        if field > 0.3:
            points.append((field, fig_5_9_log_density(row)))
    return np.array(sorted(points))


def describe_fit(
    points: NDArray[np.float64],
    conductor_temperature: float,
    zero_field_critical_temperature: float,
) -> tuple[str, NDArray[np.float64]]:
    """Return the agreement of the fit with the markers of a temperature, and its residuals.

    Parameters
    ----------
    points : NDArray[np.float64]
        Field in T and log10 of J_c in A/m^2 of each marker.
    conductor_temperature : float
        Temperature of the markers, in K.
    zero_field_critical_temperature : float
        T_c0 of the fit, in K.

    Returns
    -------
    tuple[str, NDArray[np.float64]]
        The rms, the ratio at the last marker and the markers where the fit is zero, as
        text; and log10 of the fit over the data at each marker, ``nan`` where the fit is 0.
    """
    model = critical_current_density(
        points[:, 0], conductor_temperature, zero_field_critical_temperature
    )
    residuals = np.where(model > 0, np.log10(np.where(model > 0, model, 1)) - points[:, 1], np.nan)
    zero_count = int(np.isnan(residuals).sum())
    last_ratio = 10 ** residuals[-1] if np.isfinite(residuals[-1]) else 0
    zeros = f", fit zero at {zero_count} data points" if zero_count else ""
    text = (
        f"  Tc0={zero_field_critical_temperature:.0f}: "
        f"rms {np.sqrt(np.nanmean(residuals**2)):.3f} dex, "
        f"last point ratio fit/data {last_ratio:.2f}{zeros}"
    )
    return text, residuals


def main() -> None:
    """Print the rms of the fit against the markers of each temperature and of all of them."""
    image = read_figure("5.9")
    finite_residuals: dict[float, list[float]] = {
        zero_field_critical_temperature: []
        for zero_field_critical_temperature in ZERO_FIELD_CRITICAL_TEMPERATURES
    }
    for conductor_temperature, colour in FIG_5_9_SERIES.items():
        points = marker_points(image, colour)
        line = f"{conductor_temperature:4} K ({len(points)} pts):"
        for zero_field_critical_temperature in ZERO_FIELD_CRITICAL_TEMPERATURES:
            text, residuals = describe_fit(
                points, conductor_temperature, zero_field_critical_temperature
            )
            finite_residuals[zero_field_critical_temperature] += [
                residual for residual in residuals if np.isfinite(residual)
            ]
            line += text
        sys.stdout.write(f"{line}\n")
    for zero_field_critical_temperature, residuals_list in finite_residuals.items():
        sys.stdout.write(
            f"all series Tc0={zero_field_critical_temperature:.0f}: "
            f"rms {np.sqrt(np.mean(np.square(residuals_list))):.3f} dex "
            f"over {len(residuals_list)} finite points\n"
        )


if __name__ == "__main__":
    main()
