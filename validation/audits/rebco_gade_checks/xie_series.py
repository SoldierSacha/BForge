"""The series of Xie et al. (2009) and the fit of Gade (2019) beyond 20 T, for section 8.5.

Section 8.5 of ``docs/validation.md`` has the case and its tolerance, and the sheet
``validation/audits/rebco_gade.md`` the fit and the measurements of the thesis. Slide 5 of
``.reference/papers/xie_2009_mt21_slides.pdf`` draws its plot in the page, so its markers are
read from the drawing, which ``pdftocairo -svg`` writes to ``output/audits/rebco_gade/``. The
measurements of the thesis are the markers of its Fig. 5.9, as ``markers59.py`` has them. It
takes nothing from ``bforge``: the fit is that of ``gade_figures.py``, with 90 K. Run it from
the repository root::

    uv run python validation/audits/rebco_gade_checks/xie_series.py

It prints the largest residuals of the two axes; then, for each series of a field along the
c axis, its factor, the spread of the factor, and for every point beyond the measurements of
the thesis the field in T, the ratio of the slide, the scaled point in A/m^2 and the fit over
that point. The slide has two branches at 4.2 K, of which the second goes beyond 16 T.
It ends with that branch: the factor at each measurement of the thesis, and the fit over its
points with the median factor of the seven other series.
"""

import re
import subprocess
import sys

import numpy as np
from gade_figures import (
    FIG_5_9_SERIES,
    OUTPUT_DIRECTORY,
    REPOSITORY_ROOT,
    box_centre,
    box_size,
    critical_current_density_below_irreversibility,
    fig_5_9_field,
    fig_5_9_log_density,
    fig_5_9_marker_boxes,
    fit_irreversibility_field,
    read_figure,
)
from numpy.typing import NDArray

SLIDES_PDF = REPOSITORY_ROOT / ".reference" / "papers" / "xie_2009_mt21_slides.pdf"
SLIDE_PAGE = "5"
BLACK = "rgb(0%, 0%, 0%)"
# Temperature in K of each series of a field along the c axis, by the colour of its key.
SERIES_COLOURS = {
    "rgb(100%, 0%, 0%)": 4.2,
    "rgb(100%, 50.196838%, 0%)": 14.0,
    "rgb(50.196838%, 0%, 0%)": 22.0,
    "rgb(100%, 0%, 100%)": 33.0,
    "rgb(0.392151%, 100%, 0%)": 50.0,
    "rgb(0%, 0%, 100%)": 65.0,
    "rgb(100%, 0%, 50.196838%)": 72.0,
    BLACK: 77.0,
}
TICK_FIELDS = np.arange(0.0, 36.0, 5.0)  # T
TICK_LOG_RATIOS = np.array([1.0, 0.0, -1.0, -2.0, -3.0])
MAJOR_TICK_LENGTH = (5.5, 6.5)  # points of the page
# Field in T at which the keys of the legend lie, one beside each name.
LEGEND_KEY_FIELD = 21.69
# Last measurement of the thesis in T, by the temperature in K.
LAST_MEASUREMENTS = {
    4.2: 20.0,
    14.0: 20.0,
    22.0: 15.0,
    33.0: 15.0,
    50.0: 20.0,
    65.0: 14.4,
    72.0: 11.5,
    77.0: 7.5,
}
FIELD_SLACK = 0.25  # T
LARGEST_MARKER_SIZE = 36  # px, as in vsdata.py
ZERO_FIELD_CRITICAL_TEMPERATURE = 90.0  # K

FloatArray = NDArray[np.float64]
Shape = tuple[str, str, FloatArray]


def slide_shapes() -> list[Shape]:
    """Return the shapes that slide 5 draws.

    Returns
    -------
    list[Shape]
        The colour of the filling, the sequence of path commands and the points of each
        shape, in points of the page, in the order of drawing.
    """
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    drawing = OUTPUT_DIRECTORY / "xie_slide_5.svg"
    page = ["-f", SLIDE_PAGE, "-l", SLIDE_PAGE]
    subprocess.run(["pdftocairo", "-svg", *page, str(SLIDES_PDF), str(drawing)], check=True)
    shapes = []
    for attributes in re.findall(r"<path ([^>]*)/>", drawing.read_text()):
        values = dict(re.findall(r'([a-z-]+)="([^"]*)"', attributes))
        transform = [
            float(number) for number in re.findall(r"-?[\d.]+", values.get("transform", ""))
        ]
        a, b, c, d, e, f = transform or (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        pairs = re.findall(r"(-?[\d.]+) (-?[\d.]+)", values["d"])
        points = np.array(pairs, dtype=np.float64) @ np.array([[a, b], [c, d]]) + [e, f]
        shapes.append((values.get("fill", ""), re.sub("[^A-Z]", "", values["d"]), points))
    return shapes


def calibrate(shapes: list[Shape]) -> tuple[FloatArray, FloatArray]:
    """Fit the two axes to their labelled ticks, and print the largest residuals.

    Parameters
    ----------
    shapes : list[Shape]
        The shapes of the slide.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Slope and intercept of the field in T against the horizontal coordinate, and of
        the decimal logarithm of the ratio against the vertical one.
    """
    columns, rows = set(), set()
    for _, commands, points in shapes:
        if commands != "ML":
            continue
        width, height = np.ptp(points, axis=0)
        if height < 0.1 and MAJOR_TICK_LENGTH[0] < width < MAJOR_TICK_LENGTH[1]:
            rows.add(round(points[0, 1], 2))
        if width < 0.1 and MAJOR_TICK_LENGTH[0] < height < MAJOR_TICK_LENGTH[1]:
            columns.add(round(points[0, 0], 2))
    tick_columns, tick_rows = sorted(columns), sorted(rows)
    field_axis = np.polyfit(tick_columns, TICK_FIELDS, 1)
    ratio_axis = np.polyfit(tick_rows, TICK_LOG_RATIOS, 1)
    field_residual = np.max(np.abs(np.polyval(field_axis, tick_columns) - TICK_FIELDS))
    ratio_residual = np.max(np.abs(np.polyval(ratio_axis, tick_rows) - TICK_LOG_RATIOS))
    sys.stdout.write(f"axes: {field_residual:.4f} T, {ratio_residual:.5f} of a decade\n")
    return field_axis, ratio_axis


def slide_series() -> dict[str, FloatArray]:
    """Return the points of each series of a field along the c axis.

    Returns
    -------
    dict[str, FloatArray]
        The field in T and the ratio of each point, one row for each, by the temperature
        in K. The two branches at 4.2 K are the keys ``4.2`` and ``4.2 first``.
    """
    shapes = slide_shapes()
    field_axis, ratio_axis = calibrate(shapes)
    series: dict[str, list[tuple[float, float]]] = {}
    for colour, commands, points in shapes:
        if commands != "MCCCCZM" or colour not in SERIES_COLOURS:
            continue
        column, row = 0.5 * (np.min(points, axis=0) + np.max(points, axis=0))
        field = float(np.polyval(field_axis, column))
        if abs(field - LEGEND_KEY_FIELD) > 0.05:
            name = f"{SERIES_COLOURS[colour]:g}"
            series.setdefault(name, []).append((field, float(10 ** np.polyval(ratio_axis, row))))
    # The first branch is drawn first, and the field falls where the second begins.
    both = series["4.2"]
    start = next(i for i in range(1, len(both)) if both[i][0] < both[i - 1][0])
    series["4.2 first"], series["4.2"] = both[:start], both[start:]
    return {name: np.array(sorted(points)) for name, points in series.items()}


def thesis_measurements(conductor_temperature: float, smallest_field: float = 1.0) -> FloatArray:
    """Return the single markers of Fig. 5.9 from a field on.

    Parameters
    ----------
    conductor_temperature : float
        Temperature in K, one of ``FIG_5_9_SERIES``.
    smallest_field : float
        Field in T below which a marker is left out.

    Returns
    -------
    FloatArray
        The field in T and J_c in A/m^2 of each marker, one row for each.
    """
    markers = []
    for box in fig_5_9_marker_boxes(read_figure("5.9"), FIG_5_9_SERIES[conductor_temperature]):
        row, column = box_centre(box)
        if max(box_size(box)) <= LARGEST_MARKER_SIZE and fig_5_9_field(column) >= smallest_field:
            markers.append((fig_5_9_field(column), 10 ** fig_5_9_log_density(row)))
    return np.array(sorted(markers), dtype=np.float64)


def factor_at_measurements(points: FloatArray, conductor_temperature: float) -> FloatArray:
    """Return the current density of the thesis over the ratio of the slide.

    Parameters
    ----------
    points : FloatArray
        The field in T and the ratio of each point of a series, in the order of the field.
    conductor_temperature : float
        Temperature of the series in K.

    Returns
    -------
    FloatArray
        The field in T and the factor in A/m^2 at each measurement that the series spans,
        one row for each.
    """
    field, ratio = points.T
    measured = thesis_measurements(conductor_temperature)
    spanned = (measured[:, 0] > field[0] - 0.05) & (measured[:, 0] < field[-1] + 0.05)
    measured_field, density = measured[spanned].T
    log_ratio = np.interp(measured_field, field, np.log10(ratio))
    return np.stack([measured_field, density / 10**log_ratio], axis=1)


def fit_over_slide(points: FloatArray, conductor_temperature: float, factor: float) -> FloatArray:
    """Return the fit over each scaled point beyond the measurements of the thesis.

    Parameters
    ----------
    points : FloatArray
        The field in T and the ratio of each point of a series.
    conductor_temperature : float
        Temperature of the series in K.
    factor : float
        Current density in A/m^2 of a ratio of one.

    Returns
    -------
    FloatArray
        The field in T, the ratio, the scaled point in A/m^2 and the fit over it, one row
        for each point.
    """
    last_measurement = LAST_MEASUREMENTS[conductor_temperature]
    field, ratio = points[points[:, 0] > last_measurement + FIELD_SLACK].T
    irreversibility_field = fit_irreversibility_field(
        conductor_temperature, ZERO_FIELD_CRITICAL_TEMPERATURE
    )
    fit = critical_current_density_below_irreversibility(field, irreversibility_field)
    return np.stack([field, ratio, factor * ratio, fit / (factor * ratio)], axis=1)


def main() -> None:
    """Print the factor of each series and the fit over its points beyond the thesis."""
    other_factors = []
    series = {name: points[points[:, 0] > 0.1] for name, points in slide_series().items()}
    for name, points in sorted(series.items()):
        temperature = float(name.split()[0])
        factors = factor_at_measurements(points, temperature)[:, 1]
        factor = float(np.median(factors))
        spread = factors / factor - 1.0
        if temperature != 4.2:
            other_factors.append(factor)
        sys.stdout.write(
            f"{name} K: factor {factor:.4g} A/m^2 from {len(factors)} measurements, "
            f"{np.min(spread):+.3f} to {np.max(spread):+.3f}; last point {points[-1, 0]:.1f} T\n"
        )
        for field, ratio, scaled, quotient in fit_over_slide(points, temperature, factor):
            sys.stdout.write(f"    {field:.2f} T  {ratio:.4g}  {scaled:.4g}  {quotient:.3f}\n")

    second_branch = series["4.2"]
    for field, factor in factor_at_measurements(second_branch, 4.2):
        sys.stdout.write(f"4.2 K, factor at {field:.2f} T: {factor:.3g} A/m^2\n")
    common_factor = float(np.median(other_factors))
    quotients = fit_over_slide(second_branch, 4.2, common_factor)[:, 3]
    sys.stdout.write(
        f"4.2 K with the factor {common_factor:.4g} A/m^2 of the other series: "
        f"{', '.join(f'{quotient:.3f}' for quotient in quotients)}\n"
    )


if __name__ == "__main__":
    main()
