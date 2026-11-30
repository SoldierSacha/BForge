"""Fit lines of Fig. 5.9 of Gade (2019) from thin segments, for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself": the table of median |fit - line| and the line ends). ``track.py`` extracts the
lines by following each one; this script extracts them again from the thin connected
segments of each colour alone.
Fig. 5.9 is read from its embedded raster, PDF p. 100, which ``gade_figures.py`` extracts
into ``output/audits/rebco_gade/`` if it is not there yet. It takes nothing from ``bforge``.
Run it from the repository root::

    uv run python validation/audits/rebco_gade_checks/segments.py

It prints, for each temperature and with T_c0 = 90 and 92 K, the columns of the line, its
range of fields, the median and 90th percentile of |fit - line| in px, the share of columns
within 2 px, and the columns where the fit is zero, above B_irr. Then, at the line's last
column, its field, its J_c and the fit with T_c0 = 90 and 92 K, in A/m^2.
"""

import sys

import numpy as np
from gade_figures import (
    FIG_5_9_SERIES,
    critical_current_density_below_irreversibility,
    fig_5_9_field,
    fig_5_9_line_pixels,
    fig_5_9_log_density,
    fig_5_9_row,
    fit_irreversibility_field,
    read_figure,
)
from numpy.typing import NDArray
from scipy import ndimage

ZERO_FIELD_CRITICAL_TEMPERATURES = (90.0, 92.0)  # K


def thin_segments(line: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return the components of a line that are thin segments.

    A component, connected through edges and corners, is kept when it has at least 15
    pixels, its bounding box is at least 10 px long, and it has at most 4.5 pixels per px of
    that length.

    Parameters
    ----------
    line : NDArray[np.bool_]
        Pixels of the line.

    Returns
    -------
    NDArray[np.bool_]
        Pixels of the components kept.
    """
    labels, _ = ndimage.label(line, structure=np.ones((3, 3)))
    kept = np.zeros_like(line)
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        component = labels[box] == i
        extent = max(component.shape)
        if component.sum() >= 15 and extent >= 10 and component.sum() <= 4.5 * extent:
            kept[box] |= component
    return kept


def print_against_fit(
    fields: NDArray[np.float64],
    rows: NDArray[np.float64],
    conductor_temperature: float,
    zero_field_critical_temperature: float,
) -> None:
    """Print how far, in px, the line is from the fit of Eq. (5.18).

    Parameters
    ----------
    fields : NDArray[np.float64]
        Field of each column of the line, in T.
    rows : NDArray[np.float64]
        Median row of the line in each column.
    conductor_temperature : float
        Temperature of the line, in K.
    zero_field_critical_temperature : float
        T_c0 of the fit, in K.
    """
    irreversibility_field = fit_irreversibility_field(
        conductor_temperature, zero_field_critical_temperature
    )
    model = critical_current_density_below_irreversibility(fields, irreversibility_field)
    positive = model > 0
    distances = fig_5_9_row(np.log10(np.where(positive, model, 1.0))) - rows
    absolute_distances = np.abs(distances[positive])
    sys.stdout.write(
        f"T={conductor_temperature:4} K Tc0={zero_field_critical_temperature:.0f}: "
        f"{len(fields)} cols, B {fields.min():.2f}-{fields.max():.2f} T, "
        f"|d| median {np.median(absolute_distances):6.2f} px, "
        f"90th {np.percentile(absolute_distances, 90):6.2f} px, "
        f"share within 2 px {np.mean(absolute_distances <= 2):.2f}; "
        f"model zero on {int((~positive).sum())} cols "
        f"(B > {irreversibility_field:.2f} T)\n"
    )


def print_line_end(
    columns: NDArray[np.intp],
    fields: NDArray[np.float64],
    rows: NDArray[np.float64],
    conductor_temperature: float,
) -> None:
    """Print the field and J_c of the line's last column and the fit with T_c0 = 90 and 92 K.

    Parameters
    ----------
    columns : NDArray[np.intp]
        Columns of the line.
    fields : NDArray[np.float64]
        Field of each column, in T.
    rows : NDArray[np.float64]
        Median row of the line in each column.
    conductor_temperature : float
        Temperature of the line, in K.
    """
    last = np.argmax(columns)
    last_field = np.array([fields[last]])
    fits = [
        float(
            critical_current_density_below_irreversibility(
                last_field,
                fit_irreversibility_field(conductor_temperature, zero_field_critical_temperature),
            )[0]
        )
        for zero_field_critical_temperature in (90, 92)
    ]
    sys.stdout.write(
        f"      line's last column: B {fields[last]:.3f} T, "
        f"Jc {10 ** fig_5_9_log_density(rows[last]):.3e}; "
        f"fit(90) there {fits[0]:.3e}, fit(92) {fits[1]:.3e}\n"
    )


def main() -> None:
    """Print the lines of Fig. 5.9 against the fit with T_c0 = 90 and 92 K."""
    image = read_figure("5.9")
    for conductor_temperature, colour in FIG_5_9_SERIES.items():
        line, _ = fig_5_9_line_pixels(image, conductor_temperature, colour, 7)
        kept = thin_segments(line)
        columns = np.where(kept.any(axis=0))[0]
        rows = np.array([np.median(np.where(kept[:, column])[0]) for column in columns])
        fields = fig_5_9_field(columns)
        for zero_field_critical_temperature in ZERO_FIELD_CRITICAL_TEMPERATURES:
            print_against_fit(fields, rows, conductor_temperature, zero_field_critical_temperature)
        print_line_end(columns, fields, rows, conductor_temperature)


if __name__ == "__main__":
    main()
