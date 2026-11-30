"""Fit lines of Fig. 5.9 of Gade (2019) followed by continuity, for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself": the B_irr fitted to each line, the T_c0 it implies, and T_c0, B_irr0 and alpha
fitted together). Each line is followed column by column from a seed near its middle, and
compared with the printed fit of Eq. (5.18); ``segments.py`` extracts the lines another way.
Fig. 5.9 is read from its embedded raster, PDF p. 100, which ``gade_figures.py`` extracts
into ``output/audits/rebco_gade/`` if it is not there yet. It takes nothing from ``bforge``.
Run it from the repository root::

    uv run python validation/audits/rebco_gade_checks/track.py

It prints, for each temperature: the range of fields of the line followed and its J_c at
its last column; with T_c0 = 90 and 92 K, the median, 95th percentile and largest
|fit - line| in px and the columns where the fit is zero; the B_irr that fits the line best
and the T_c0 that it implies with the printed B_irr0 and alpha; the line and the fit with
T_c0 = 90 and 92 K at six fields; and the number, fields and widths of the marker blobs.
Then it prints the B_irr0 and alpha that fit the eight B_irr with T_c0 held at 90 K, and
T_c0, B_irr0 and alpha fitted together.
"""

import sys
from dataclasses import dataclass

import numpy as np
from gade_figures import (
    ALPHA,
    B_IRR0,
    FIG_5_9_PIXELS_PER_DECADE,
    FIG_5_9_SERIES,
    box_centre,
    box_size,
    critical_current_density_below_irreversibility,
    fig_5_9_field,
    fig_5_9_line_pixels,
    fig_5_9_log_density,
    fig_5_9_row,
    fit_irreversibility_field,
    read_figure,
)
from numpy.typing import NDArray
from scipy import ndimage, optimize

ZERO_FIELD_CRITICAL_TEMPERATURES = (90.0, 92.0)  # K
# Number of columns without a match after which a line is no longer followed.
MAXIMUM_GAP = 45
# Lowest field of the columns compared with the fit, in T.
LOWEST_COMPARED_FIELD = 0.25

# First and last row of a run of pixels of a line in one column.
Run = tuple[np.intp, np.intp]
# Median, 95th percentile and largest |fit - line| in px, columns where the fit is zero, and
# columns compared.
FitAgreement = tuple[float, float, float, int, int]


@dataclass
class LineSummary:
    """What is found for the line and markers of one temperature of Fig. 5.9.

    Attributes
    ----------
    field_range : tuple[float, float]
        Lowest field above 0.25 T and highest field of the line followed, in T.
    end_density : float
        J_c of the line at its last column, in A/m^2.
    markers : list[tuple[float, float, int]]
        Field in T, J_c in A/m^2 and width in px of each marker blob.
    against_fit : dict[float, FitAgreement]
        Agreement of the line with the fit, keyed by T_c0 in K.
    best_irreversibility_field : float
        B_irr that fits the line best, in T.
    samples : list[tuple[float, float, float, float]]
        Field in T, then J_c of the line and of the fit with T_c0 = 90 and 92 K in A/m^2.
    """

    field_range: tuple[float, float]
    end_density: float
    markers: list[tuple[float, float, int]]
    against_fit: dict[float, FitAgreement]
    best_irreversibility_field: float
    samples: list[tuple[float, float, float, float]]


def marker_blobs(blobs: NDArray[np.bool_]) -> list[tuple[float, float, int]]:
    """Return the field, J_c and width of each marker blob, at the centre of its box.

    Parameters
    ----------
    blobs : NDArray[np.bool_]
        Pixels of the marker blobs.

    Returns
    -------
    list[tuple[float, float, int]]
        Field in T, J_c in A/m^2 and width in px of each blob, sorted by field.
    """
    labels, _ = ndimage.label(blobs)
    markers = []
    for box in ndimage.find_objects(labels):
        row, column = box_centre(box)
        markers.append((fig_5_9_field(column), 10 ** fig_5_9_log_density(row), box_size(box)[1]))
    return sorted(markers)


def column_runs(line: NDArray[np.bool_]) -> dict[int, list[Run]]:
    """Return the runs of consecutive rows of the line in each column that has any.

    Parameters
    ----------
    line : NDArray[np.bool_]
        Pixels of the line.

    Returns
    -------
    dict[int, list[Run]]
        First and last row of each run, keyed by column.
    """
    runs = {}
    for column in range(line.shape[1]):
        rows = np.where(line[:, column])[0]
        if rows.size == 0:
            continue
        splits = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
        runs[column] = [(split[0], split[-1]) for split in splits]
    return runs


def seed_column(runs: dict[int, list[Run]]) -> int:
    """Return the column nearest the middle that has a single run of at most 6 rows.

    Parameters
    ----------
    runs : dict[int, list[Run]]
        Runs of the line, keyed by column.

    Returns
    -------
    int
        Column from which the line is followed.
    """
    columns = sorted(runs)
    middle = columns[len(columns) // 2]
    return min(
        (
            column
            for column in columns
            if len(runs[column]) == 1 and runs[column][0][1] - runs[column][0][0] <= 5
        ),
        key=lambda column: abs(column - middle),
    )


def matching_run_centre(runs: list[Run], predicted_row: float, tolerance: float) -> float | None:
    """Return the centre of the run of a column nearest a predicted row, within a tolerance.

    A run that reaches within 2 rows of the prediction is at distance 0; any other is at the
    distance from the prediction to its nearer end.

    Parameters
    ----------
    runs : list[Run]
        Runs of the column.
    predicted_row : float
        Row at which the line is expected.
    tolerance : float
        Largest distance accepted, in rows.

    Returns
    -------
    float | None
        Centre of the nearest run, or None if no run is within the tolerance.
    """
    best = None
    for first_row, last_row in runs:
        centre = (first_row + last_row) / 2
        if first_row - 2 <= predicted_row <= last_row + 2:
            distance = 0
        else:
            distance = min(abs(predicted_row - first_row), abs(predicted_row - last_row))
        if distance <= tolerance and (best is None or distance < best[0]):
            best = (distance, centre)
    return None if best is None else best[1]


def local_slope(history: list[tuple[int, float]]) -> float:
    """Return the slope of the line over its last three matched columns, or 0 before that.

    Parameters
    ----------
    history : list[tuple[int, float]]
        Column and row of each match, in the order found.

    Returns
    -------
    float
        Rows per column.
    """
    if len(history) < 3:
        return 0.0
    (first_column, first_row), (last_column, last_row) = history[-3], history[-1]
    return (last_row - first_row) / (last_column - first_column)


def follow(
    runs: dict[int, list[Run]],
    seed: int,
    width: int,
    direction: int,
    track: dict[int, float],
) -> None:
    """Follow the line from its seed in one direction, adding each match to ``track``.

    Each step predicts the row from the slope of the last matches and accepts the nearest
    run within 6 + 1.5 |slope| (1 + gap / 4) rows. Following stops at the edge of the image
    or after 45 columns without a match.

    Parameters
    ----------
    runs : dict[int, list[Run]]
        Runs of the line, keyed by column.
    seed : int
        Column from which the line is followed.
    width : int
        Number of columns of the image.
    direction : int
        1 to follow to the right, -1 to the left.
    track : dict[int, float]
        Row of the line, keyed by column; it holds the seed and is extended in place.
    """
    column, history, gap = seed, [(seed, track[seed])], 0
    while 0 < column < width - 1 and gap < MAXIMUM_GAP:
        column += direction
        slope = local_slope(history)
        predicted_row = history[-1][1] + slope * (column - history[-1][0])
        tolerance = 6 + 1.5 * abs(slope) * (1 + abs(column - history[-1][0]) / 4)
        centre = matching_run_centre(runs.get(column, []), predicted_row, tolerance)
        if centre is None:
            gap += 1
            continue
        gap = 0
        track[column] = centre
        history.append((column, centre))


def follow_line(line: NDArray[np.bool_]) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
    """Return the columns and rows of the line, followed both ways from its seed.

    Parameters
    ----------
    line : NDArray[np.bool_]
        Pixels of the line.

    Returns
    -------
    tuple[NDArray[np.int_], NDArray[np.float64]]
        Columns, in increasing order, and the row of the line in each.
    """
    runs = column_runs(line)
    seed = seed_column(runs)
    track = {seed: np.mean(runs[seed][0])}
    for direction in (1, -1):
        follow(runs, seed, line.shape[1], direction, track)
    columns = sorted(track)
    return np.array(columns), np.array([track[column] for column in columns])


def agreement_with_fit(
    fields: NDArray[np.float64],
    rows: NDArray[np.float64],
    conductor_temperature: float,
    zero_field_critical_temperature: float,
) -> FitAgreement:
    """Return how far, in px, the line is from the fit of Eq. (5.18).

    Parameters
    ----------
    fields : NDArray[np.float64]
        Field of each column compared, in T.
    rows : NDArray[np.float64]
        Row of the line in each of these columns.
    conductor_temperature : float
        Temperature of the line, in K.
    zero_field_critical_temperature : float
        T_c0 of the fit, in K.

    Returns
    -------
    FitAgreement
        Median, 95th percentile and largest |fit - line| in px (``nan`` if the fit is zero
        everywhere), the columns where the fit is zero, and the columns compared.
    """
    model = critical_current_density_below_irreversibility(
        fields, fit_irreversibility_field(conductor_temperature, zero_field_critical_temperature)
    )
    distances = np.where(
        model > 0, fig_5_9_row(np.log10(np.where(model > 0, model, 1.0))) - rows, np.inf
    )
    finite = np.isfinite(distances)
    zero_count = int((~finite).sum())
    if not finite.any():
        return np.nan, np.nan, np.nan, zero_count, len(fields)
    absolute_distances = np.abs(distances[finite])
    return (
        np.median(absolute_distances),
        np.percentile(absolute_distances, 95),
        absolute_distances.max(),
        zero_count,
        len(fields),
    )


def best_irreversibility_field(
    fields: NDArray[np.float64],
    log_densities: NDArray[np.float64],
    compared: NDArray[np.bool_],
    conductor_temperature: float,
) -> float:
    """Return the B_irr with which Eq. (5.18) fits the line best, in T.

    The fit minimises the soft-L1 loss, with scale 0.004, of log10 of the fit over the line
    at the columns compared, with B_irr above the line's highest field and below 500 T.

    Parameters
    ----------
    fields : NDArray[np.float64]
        Field of each column of the line, in T.
    log_densities : NDArray[np.float64]
        log10 of the J_c of the line in A/m^2 in each column.
    compared : NDArray[np.bool_]
        Columns compared.
    conductor_temperature : float
        Temperature of the line, in K.

    Returns
    -------
    float
        B_irr, in T.
    """

    def residuals(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        model = critical_current_density_below_irreversibility(fields[compared], parameters[0])
        return np.log10(np.maximum(model, 1e-30)) - log_densities[compared]

    solution = optimize.least_squares(
        residuals,
        x0=[max(fit_irreversibility_field(conductor_temperature, 91), fields.max() + 0.2)],
        bounds=([fields.max() + 1e-3], [500]),
        loss="soft_l1",
        f_scale=0.004,
    )
    return solution.x[0]


def line_samples(
    fields: NDArray[np.float64],
    log_densities: NDArray[np.float64],
    compared: NDArray[np.bool_],
    conductor_temperature: float,
) -> list[tuple[float, float, float, float]]:
    """Return the line and the fit with T_c0 = 90 and 92 K at six fields along the line.

    Parameters
    ----------
    fields : NDArray[np.float64]
        Field of each column of the line, in T.
    log_densities : NDArray[np.float64]
        log10 of the J_c of the line in A/m^2 in each column.
    compared : NDArray[np.bool_]
        Columns compared; the six fields run from the lowest of them to the highest field.
    conductor_temperature : float
        Temperature of the line, in K.

    Returns
    -------
    list[tuple[float, float, float, float]]
        Field in T at the column nearest each of the six, then J_c of the line and of the fit
        with T_c0 = 90 and 92 K in A/m^2.
    """
    samples = []
    for target_field in np.linspace(fields[compared].min(), fields.max(), 6):
        k = np.argmin(np.abs(fields - target_field))
        sample_field = np.array([fields[k]])
        fits = [
            float(
                critical_current_density_below_irreversibility(
                    sample_field,
                    fit_irreversibility_field(
                        conductor_temperature, zero_field_critical_temperature
                    ),
                )[0]
            )
            for zero_field_critical_temperature in (90, 92)
        ]
        samples.append((fields[k], 10 ** log_densities[k], fits[0], fits[1]))
    return samples


def summarise_line(
    image: NDArray[np.int_], conductor_temperature: float, colour: tuple[int, int, int]
) -> LineSummary:
    """Follow the line of a temperature of Fig. 5.9 and compare it with the fit.

    Parameters
    ----------
    image : NDArray[np.int_]
        RGB raster of Fig. 5.9, of shape ``(rows, columns, 3)``.
    conductor_temperature : float
        Temperature of the line, in K.
    colour : tuple[int, int, int]
        Palette colour of the line, in RGB.

    Returns
    -------
    LineSummary
        What is found for the line and its markers.
    """
    line, blobs = fig_5_9_line_pixels(image, conductor_temperature, colour, 9)
    columns, rows = follow_line(line)
    fields, log_densities = fig_5_9_field(columns), fig_5_9_log_density(rows)
    compared = fields > LOWEST_COMPARED_FIELD
    return LineSummary(
        field_range=(fields[compared].min(), fields.max()),
        end_density=10 ** log_densities[-1],
        markers=marker_blobs(blobs),
        against_fit={
            zero_field_critical_temperature: agreement_with_fit(
                fields[compared],
                rows[compared],
                conductor_temperature,
                zero_field_critical_temperature,
            )
            for zero_field_critical_temperature in ZERO_FIELD_CRITICAL_TEMPERATURES
        },
        best_irreversibility_field=best_irreversibility_field(
            fields, log_densities, compared, conductor_temperature
        ),
        samples=line_samples(fields, log_densities, compared, conductor_temperature),
    )


def print_summary(conductor_temperature: float, summary: LineSummary) -> None:
    """Print what is found for the line and markers of one temperature.

    Parameters
    ----------
    conductor_temperature : float
        Temperature of the line, in K.
    summary : LineSummary
        What is found for the line and its markers.
    """
    lowest_field, highest_field = summary.field_range
    sys.stdout.write(
        f"T={conductor_temperature} K: traced line B {lowest_field:.2f}-{highest_field:.2f} T, "
        f"end Jc {summary.end_density:.3g} A/m2\n"
    )
    decade_per_pixel = 1 / FIG_5_9_PIXELS_PER_DECADE
    for zero_field_critical_temperature in ZERO_FIELD_CRITICAL_TEMPERATURES:
        median, percentile_95, largest, zero_count, count = summary.against_fit[
            zero_field_critical_temperature
        ]
        sys.stdout.write(
            f"   Tc0={zero_field_critical_temperature:.0f}: |model-line| median {median:.2f} px, "
            f"95th pct {percentile_95:.2f} px, max {largest:.2f} px; "
            f"columns where model is zero: {zero_count}/{count}   "
            f"(1 px = {decade_per_pixel:.4f} dex = {100 * (10**decade_per_pixel - 1):.2f} %)\n"
        )
    implied_critical_temperature = conductor_temperature / (
        1 - (summary.best_irreversibility_field / B_IRR0) ** (1 / ALPHA)
    )
    sys.stdout.write(
        f"   per-line best B_irr {summary.best_irreversibility_field:.3f} T "
        f"-> Tc0 {implied_critical_temperature:.2f} K at printed B_irr0, alpha\n"
    )
    for sample_field, line_density, fit_90, fit_92 in summary.samples:
        sys.stdout.write(
            f"     B={sample_field:6.2f} T line {line_density:.3e}  "
            f"printed fit (90 K) {fit_90:.3e} [{fit_90 / line_density:.3f}]  "
            f"with 92 K {fit_92:.3e} [{fit_92 / line_density:.3f}]\n"
        )
    markers = summary.markers
    sys.stdout.write(
        f"   markers: {len(markers)} blobs, B {markers[0][0]:.2f}..{markers[-1][0]:.2f} T; "
        f"last marker Jc {markers[-1][1]:.3g}; "
        f"widths {sorted({marker[2] for marker in markers})}\n"
    )


def print_irreversibility_fits(summaries: dict[float, LineSummary]) -> None:
    """Print B_irr0 and alpha fitted to the lines' B_irr with T_c0 = 90 K, then all three.

    Parameters
    ----------
    summaries : dict[float, LineSummary]
        What is found for each line, keyed by its temperature in K.
    """
    temperatures = np.array(list(summaries))
    line_fields = np.array([summary.best_irreversibility_field for summary in summaries.values()])

    def held_residuals(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        model = fit_irreversibility_field(temperatures, 90.0, parameters[0], parameters[1])
        return np.log(model) - np.log(line_fields)

    held = optimize.least_squares(held_residuals, x0=[132.5, 1.5])
    sys.stdout.write(
        f"\nTc0 held at 90 K, best (B_irr0, alpha) to the line B_irr: {held.x}, "
        f"residual ln {np.abs(held.fun).max():.3f} max\n"
    )
    for temperature, line_field, fitted_field in zip(
        temperatures, line_fields, np.exp(held.fun) * line_fields, strict=True
    ):
        sys.stdout.write(
            f"   T={temperature}: line {line_field:.2f} T, that fit {fitted_field:.2f} T\n"
        )

    def free_residuals(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        model = fit_irreversibility_field(temperatures, parameters[0], parameters[1], parameters[2])
        return np.log(model) - np.log(line_fields)

    free = optimize.least_squares(free_residuals, x0=[91, 132.5, 1.5])
    sys.stdout.write(
        f"all three free: Tc0 {free.x[0]:.2f} K, B_irr0 {free.x[1]:.2f} T, "
        f"alpha {free.x[2]:.4f}, max ln resid {np.abs(free.fun).max():.4f}\n"
    )


def main() -> None:
    """Print each line of Fig. 5.9 against the fit, then the fits to the lines' B_irr."""
    image = read_figure("5.9")
    summaries = {
        conductor_temperature: summarise_line(image, conductor_temperature, colour)
        for conductor_temperature, colour in FIG_5_9_SERIES.items()
    }
    for conductor_temperature, summary in summaries.items():
        print_summary(conductor_temperature, summary)
    print_irreversibility_fits(summaries)


if __name__ == "__main__":
    main()
