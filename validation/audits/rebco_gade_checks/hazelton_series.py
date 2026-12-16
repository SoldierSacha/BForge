"""The critical currents of Hazelton (2011) at 4.2 K and the fit of Gade (2019), for section 8.5.

Section 8.5 of ``docs/validation.md`` has the case and its tolerance. The right plot of page 7
of ``.reference/papers/hazelton_2011_mt22_slides.pdf`` is an image, which ``pdfimages`` writes
to ``output/audits/rebco_gade/``. Its markers are found with the keys of the legend as
templates. Each is moved over the colour of its series, and where nearly all of what can be
seen of it is there, it is shifted by fractions of a pixel to the place where it fits best,
from the last marker drawn to the first. The place of a marker is the centre of the line that
runs through its key. It takes nothing from
``bforge``: the fit is that of ``gade_figures.py``, with 90 K, and the slide of 2009 and the
markers of the thesis are those of ``xie_series.py``. Run it from the repository root::

    uv run python validation/audits/rebco_gade_checks/hazelton_series.py

For each tape in a field perpendicular to the wire it prints the field in T, the critical
current of 4 mm of width in A, the misfit of each marker and the share of it that can be
seen. Then it prints, for the undoped tape, the fit over each point beyond the measurements of
the thesis, with the two thicknesses of the layer, and the current over the ratio of the slide
of 2009 with the factors that follow from it. It ends with the thickness by which the current
of each tape would be the current density of the thesis.
"""

import itertools
import subprocess
import sys

import numpy as np
from gade_figures import (
    OUTPUT_DIRECTORY,
    REPOSITORY_ROOT,
    critical_current_density_below_irreversibility,
    fit_irreversibility_field,
)
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage
from xie_series import (
    FIELD_SLACK,
    LAST_MEASUREMENTS,
    ZERO_FIELD_CRITICAL_TEMPERATURE,
    slide_series,
    thesis_measurements,
)

SLIDES_PDF = REPOSITORY_ROOT / ".reference" / "papers" / "hazelton_2011_mt22_slides.pdf"
SLIDE_PAGE = "7"
IMAGE_NUMBER = 3
# Labelled and unlabelled ticks: fields in T with their columns, currents in A with their rows.
TICK_FIELDS = np.concatenate([np.arange(0.4, 0.95, 0.1), np.arange(1.0, 9.5), [10, 20, 30, 40]])
TICK_COLUMNS = np.array(
    [434, 454, 471, 485, 497, 508, 518, 581, 618, 645, 665, 682, 696, 708, 719, 728, 792, 829, 855]
)
TICK_CURRENTS = np.concatenate([np.arange(80.0, 95.0, 10.0), np.arange(100.0, 1050.0, 100), [2000]])
TICK_ROWS = np.array([330, 318, 308, 242, 203, 175, 154, 136, 122, 109, 97, 87, 21])
# The keys of the three series in a perpendicular field: their colour, and the row of the line
# of each. All have the centre of their line in one column.
SERIES_KEYS = {
    "undoped": ((255, 0, 255), 221),
    "FY'09 Zr-doped": ((0, 255, 255), 257),
    "FY'10 Zr-doped": ((0, 0, 255), 293),
}
KEY_COLUMN = 463
# The line of a key is two pixels high and an even number of pixels long, so that its centre
# is half a pixel before the pixel given above, in the row and in the column.
KEY_LINE_OFFSET = 0.5
# Pixels from the place of a marker to the edge of its template.
TEMPLATE_REACH = 8
MARKER_REACH = 6
# The plot inside its frame, and the keys of the legend in it, as (rows, columns).
PLOT = np.s_[22:330, 435:855]
LEGEND = np.s_[208:322, 440:500]
# A marker is taken where less than this is missing of what can be seen of it. Ink beyond the
# marker, of its line or of a neighbour, counts with a small weight.
LARGEST_LACK = 0.3
EXCESS_WEIGHT = 0.1
# The series in a field parallel to the wire have a paler or another colour, which covers half
# of a pixel or two thirds by the measure of `coverage`.
SMALLEST_SOLID_COVERAGE = 0.8
# Another series lies over a pixel of which it covers this share. The colours of the three
# series cover up to 0.29 of one another by the measure of `coverage`.
HIDING_COVERAGE = 0.35
SMALLEST_DISTANCE = 5  # px
TAPE_WIDTH = 4.0e-3  # m
LAYER_THICKNESSES = (1.0e-6, 1.1e-6)  # m
CONDUCTOR_TEMPERATURE = 4.2  # K
# Two fields are taken to be the same within this share: a pixel of the plot is 1.1%.
FIELD_READING = 0.01
# The factors in A/m^2 that bring the slide of 2009 to a current density at 4.2 K, as
# ``xie_series.py`` has them.
SLIDE_FACTORS = {
    "the median of the thesis": 2.175e10,
    "the other series": 2.471e10,
    "the first branch": 1.989e10,
}
SHIFTS = np.arange(-1.5, 1.51, 0.1)  # px

FloatArray = NDArray[np.float64]


def read_plot() -> FloatArray:
    """Return the image of page 7 that holds its two plots.

    Returns
    -------
    FloatArray
        Red, green and blue from 0 to 255, of shape ``(rows, columns, 3)``.
    """
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    prefix = OUTPUT_DIRECTORY / "hazelton_page_7"
    page = ["-f", SLIDE_PAGE, "-l", SLIDE_PAGE]
    subprocess.run(["pdfimages", "-png", *page, str(SLIDES_PDF), str(prefix)], check=True)
    image = Image.open(OUTPUT_DIRECTORY / f"{prefix.name}-{IMAGE_NUMBER:03d}.png")
    return np.asarray(image.convert("RGB")).astype(np.float64)


def coverage(image: FloatArray, colour: tuple[int, int, int]) -> FloatArray:
    """Return how much of each pixel has a colour, on white.

    Parameters
    ----------
    image : FloatArray
        Red, green and blue from 0 to 255, of shape ``(rows, columns, 3)``.
    colour : tuple[int, int, int]
        Red, green and blue of the colour.

    Returns
    -------
    FloatArray
        From 0, as far from the colour as white is or farther, to 1, the colour itself.
    """
    distance = np.linalg.norm(image - np.array(colour), axis=2)
    share: FloatArray = np.clip(1.0 - distance / np.linalg.norm(255.0 - np.array(colour)), 0.0, 1.0)
    return share


def key_template(image: FloatArray, name: str) -> FloatArray:
    """Return the marker of a key of the legend.

    Parameters
    ----------
    image : FloatArray
        The image of the page.
    name : str
        Name of the series, one of ``SERIES_KEYS``.

    Returns
    -------
    FloatArray
        The coverage of each pixel of the marker, without the line of the key on its two
        sides, with the pixel of ``SERIES_KEYS`` and ``KEY_COLUMN`` in the middle.
    """
    colour, row = SERIES_KEYS[name]
    reach = TEMPLATE_REACH
    template = coverage(image, colour)[
        row - reach : row + reach + 1, KEY_COLUMN - reach : KEY_COLUMN + reach + 1
    ].copy()
    template[:, np.abs(np.arange(-reach, reach + 1)) > MARKER_REACH] = 0.0
    return template


def window_at(row: int, column: int) -> tuple[slice, slice]:
    """Return the pixels that the template of a marker covers.

    Parameters
    ----------
    row : int
        Row of the place of the marker.
    column : int
        Column of the place of the marker.

    Returns
    -------
    tuple[slice, slice]
        The rows and the columns.
    """
    return np.s_[
        row - TEMPLATE_REACH : row + TEMPLATE_REACH + 1,
        column - TEMPLATE_REACH : column + TEMPLATE_REACH + 1,
    ]


def series_pixels(image: FloatArray, name: str) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Return what the plot shows of a series, and where another series hides it.

    Parameters
    ----------
    image : FloatArray
        The image of the page.
    name : str
        Name of the series, one of ``SERIES_KEYS``.

    Returns
    -------
    tuple[FloatArray, NDArray[np.bool_]]
        The coverage of each pixel by the colour of the series, 0 outside the plot and in the
        legend, and whether no other series lies over the pixel.
    """
    inside = np.zeros(image.shape[:2])
    inside[PLOT] = coverage(image, SERIES_KEYS[name][0])[PLOT]
    inside[LEGEND] = 0.0
    is_free = np.ones(image.shape[:2], dtype=bool)
    for other, (colour, _) in SERIES_KEYS.items():
        if other != name:
            is_free &= coverage(image, colour) < HIDING_COVERAGE
    return inside, is_free


def find_markers(image: FloatArray, name: str) -> list[tuple[int, int]]:
    """Return the pixels at which the markers of a series lie.

    Parameters
    ----------
    image : FloatArray
        The image of the page.
    name : str
        Name of the series, one of ``SERIES_KEYS``.

    Returns
    -------
    list[tuple[int, int]]
        The row and the column of each marker, to a pixel or two, in the order of the columns.
    """
    template = key_template(image, name)
    inside, is_free = series_pixels(image, name)
    lack = np.full(image.shape[:2], np.inf)
    misfit = np.full(image.shape[:2], np.inf)
    for row in range(PLOT[0].start, PLOT[0].stop - TEMPLATE_REACH + 2):
        for column in range(PLOT[1].start, PLOT[1].stop - TEMPLATE_REACH):
            window = window_at(row, column)
            difference = is_free[window] * (template - inside[window])
            size = max(float(np.sum(is_free[window] * template**2)), 1e-9)
            lack[row, column] = np.sum(np.maximum(difference, 0.0) ** 2) / size
            excess = np.sum(np.minimum(difference, 0.0) ** 2) / size
            misfit[row, column] = lack[row, column] + EXCESS_WEIGHT * excess
    is_lowest = misfit == ndimage.minimum_filter(misfit, size=SMALLEST_DISTANCE)
    places = []
    for row, column in np.argwhere(is_lowest & (lack < LARGEST_LACK)):
        window = window_at(row, column)
        solid = inside[window][(template > 0.95) & is_free[window]]
        if np.median(solid) > SMALLEST_SOLID_COVERAGE:
            places.append((int(row), int(column)))
    return sorted(places, key=lambda place: place[1])


def fit_markers(image: FloatArray, name: str) -> FloatArray:
    """Return the places of the markers of a series to a fraction of a pixel.

    A marker is opaque, its white inside included, and lies over those drawn before it, which
    are those at lower fields. So the markers are fitted from the last to the first, each on
    the pixels that neither a later one nor another series covers.

    Parameters
    ----------
    image : FloatArray
        The image of the page.
    name : str
        Name of the series, one of ``SERIES_KEYS``.

    Returns
    -------
    FloatArray
        The row, the column, the misfit and the visible share of each marker, one row for
        each, in the order of the columns. The misfit is the sum of the squared differences
        from the key over that of the key, on the visible pixels: 0 for a marker like its key.
    """
    template = key_template(image, name)
    footprint = ndimage.binary_fill_holes(template > 0.1).astype(np.float64)
    inside, is_free = series_pixels(image, name)
    markers = []
    for row, column in reversed(find_markers(image, name)):
        window = window_at(row, column)
        fits = []
        for shift in itertools.product(SHIFTS, SHIFTS):
            marker = ndimage.shift(template, shift, order=1)
            covered = ndimage.shift(footprint, shift, order=1)
            difference = marker - inside[window]
            # Ink beyond the marker may be that of its line or of an earlier marker.
            weight = np.where(
                difference > 0.0, 1.0, EXCESS_WEIGHT + (1.0 - EXCESS_WEIGHT) * covered
            )
            size = float(np.sum(is_free[window] * marker**2))
            misfit = float(np.sum(is_free[window] * weight * difference**2)) / max(size, 1e-9)
            fits.append((misfit, *shift, size / float(np.sum(marker**2))))
        misfit, down, right, visible = min(fits)
        markers.append((row + down, column + right, misfit, visible))
        is_free[window] &= ndimage.shift(footprint, (down, right), order=1) < 0.5
    return np.array(markers[::-1]) - [KEY_LINE_OFFSET, KEY_LINE_OFFSET, 0.0, 0.0]


def calibrate() -> tuple[FloatArray, FloatArray]:
    """Fit the two logarithmic axes to their ticks, and print the largest residuals.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Slope and intercept of the decimal logarithm of the field in T against the column,
        and of that of the current in A against the row.
    """
    field_axis = np.polyfit(TICK_COLUMNS, np.log10(TICK_FIELDS), 1)
    current_axis = np.polyfit(TICK_ROWS, np.log10(TICK_CURRENTS), 1)
    for axis, ticks, values in (
        (field_axis, TICK_COLUMNS, TICK_FIELDS),
        (current_axis, TICK_ROWS, TICK_CURRENTS),
    ):
        residual = np.max(np.abs(np.polyval(axis, ticks) - np.log10(values))) / abs(axis[0])
        sys.stdout.write(
            f"axis: {10 ** abs(axis[0]) - 1.0:.4f} of the value for each px, "
            f"ticks within {residual:.2f} px\n"
        )
    return field_axis, current_axis


def fit_over_points(points: FloatArray, layer_thickness: float) -> FloatArray:
    """Return the fit over each point beyond the measurements of the thesis.

    Parameters
    ----------
    points : FloatArray
        The field in T and the current of 4 mm of width in A of each point.
    layer_thickness : float
        Thickness of the layer of REBCO in m.

    Returns
    -------
    FloatArray
        The field in T and the current of the fit over that of the point, one row for each.
    """
    last_measurement = LAST_MEASUREMENTS[CONDUCTOR_TEMPERATURE]
    field, current = points[points[:, 0] > last_measurement + FIELD_SLACK].T
    irreversibility_field = fit_irreversibility_field(
        CONDUCTOR_TEMPERATURE, ZERO_FIELD_CRITICAL_TEMPERATURE
    )
    fit = critical_current_density_below_irreversibility(field, irreversibility_field)
    return np.stack([field, fit * TAPE_WIDTH * layer_thickness / current], axis=1)


def current_over_ratio(points: FloatArray) -> FloatArray:
    """Return the current of each point over the ratio of the slide of 2009 at 4.2 K.

    Parameters
    ----------
    points : FloatArray
        The field in T and the current of 4 mm of width in A of each point.

    Returns
    -------
    FloatArray
        The field in T and the current at 77 K without a field in A by which the two would
        be one measurement, one row for each point that the second branch spans.
    """
    branch_field, ratio = slide_series()[f"{CONDUCTOR_TEMPERATURE:g}"].T
    field, current = points[
        (points[:, 0] > (1.0 - FIELD_READING) * branch_field[0])
        & (points[:, 0] < (1.0 + FIELD_READING) * branch_field[-1])
    ].T
    log_ratio = np.interp(field, branch_field, np.log10(ratio))
    return np.stack([field, current / 10**log_ratio], axis=1)


def thickness_of_the_thesis(points: FloatArray) -> FloatArray:
    """Return the thickness by which a series has the current density of the thesis.

    Parameters
    ----------
    points : FloatArray
        The field in T and the current of 4 mm of width in A of each point.

    Returns
    -------
    FloatArray
        The field in T and the thickness in m at each measurement of the thesis at 4.2 K
        that the series spans, one row for each.
    """
    field, current = points.T
    measured = thesis_measurements(CONDUCTOR_TEMPERATURE, 0.0)
    spanned = (measured[:, 0] > (1.0 - FIELD_READING) * field[0]) & (
        measured[:, 0] < (1.0 + FIELD_READING) * field[-1]
    )
    measured_field, density = measured[spanned].T
    log_current = np.interp(np.log10(measured_field), np.log10(field), np.log10(current))
    return np.stack([measured_field, 10**log_current / (TAPE_WIDTH * density)], axis=1)


def describe(values: FloatArray) -> str:
    """Return the median of some values and how far they scatter about it.

    Parameters
    ----------
    values : FloatArray
        The values.

    Returns
    -------
    str
        The median, the smallest and the largest value over it less 1, and their number.
    """
    median = np.median(values)
    return (
        f"median {median:.4g}, {np.min(values) / median - 1.0:+.3f} to "
        f"{np.max(values) / median - 1.0:+.3f}, {len(values)} values"
    )


def print_points(image: FloatArray) -> dict[str, FloatArray]:
    """Print the points of the three tapes in a perpendicular field.

    Parameters
    ----------
    image : FloatArray
        The image of the page.

    Returns
    -------
    dict[str, FloatArray]
        The field in T and the current of 4 mm of width in A of each point, one row for each,
        by the name of the series.
    """
    field_axis, current_axis = calibrate()
    series = {}
    for name in SERIES_KEYS:
        rows, columns, misfits, visible = fit_markers(image, name).T
        field, current = 10 ** np.polyval(field_axis, columns), 10 ** np.polyval(current_axis, rows)
        series[name] = np.stack([field, current], axis=1)
        sys.stdout.write(f"{name}, in a field perpendicular to the wire\n")
        for point in zip(field, current, misfits, visible, strict=True):
            sys.stdout.write(
                "    {:.2f} T  {:.1f} A  misfit {:.2f}  visible {:.2f}\n".format(*point)
            )
    return series


def print_scale(undoped: FloatArray) -> None:
    """Print the factor that brings the slide of 2009 to the level of the undoped tape.

    Parameters
    ----------
    undoped : FloatArray
        The field in T and the current of 4 mm of width in A of each point.
    """
    single_current = current_over_ratio(undoped)
    sys.stdout.write("undoped tape over the ratio of the slide of 2009, second branch, in A\n")
    for field, current in single_current:
        sys.stdout.write(f"    {field:.2f} T  {current:.1f}\n")
    sys.stdout.write(f"  {describe(single_current[:, 1])}\n")
    beyond = single_current[
        single_current[:, 0] > LAST_MEASUREMENTS[CONDUCTOR_TEMPERATURE] + FIELD_SLACK, 1
    ]
    # Both end at 31 T, and without that point another factor is the nearest.
    for label, currents in (("beyond the thesis", beyond), ("without 31 T", beyond[:-1])):
        sys.stdout.write(f"  {label}: {describe(currents)}\n")
        for thickness in LAYER_THICKNESSES:
            factor = np.median(currents) / (TAPE_WIDTH * thickness)
            ratios = ", ".join(
                f"{name} has {other / factor:.3f} of it" for name, other in SLIDE_FACTORS.items()
            )
            sys.stdout.write(f"    with {thickness * 1e6:.1f} um {factor:.4g} A/m^2: {ratios}\n")


def print_thicknesses(series: dict[str, FloatArray]) -> None:
    """Print the thickness by which each tape has the current density of the thesis.

    Parameters
    ----------
    series : dict[str, FloatArray]
        The field in T and the current of 4 mm of width in A of each point, by the name of the
        series.
    """
    for name, points in series.items():
        thicknesses = thickness_of_the_thesis(points)
        sys.stdout.write(f"{name}: thickness by which it is the measurement of the thesis, in m\n")
        for field, thickness in thicknesses:
            sys.stdout.write(f"    {field:.2f} T  {thickness:.4g}\n")
        sys.stdout.write(f"  {describe(thicknesses[:, 1])}\n")


def main() -> None:
    """Print the points of the plot and what section 8.5 compares them with."""
    series = print_points(read_plot())
    undoped = series["undoped"]
    for thickness in LAYER_THICKNESSES:
        sys.stdout.write(f"fit over the undoped tape, with {thickness * 1e6:.1f} um\n")
        for field, quotient in fit_over_points(undoped, thickness):
            sys.stdout.write(f"    {field:.2f} T  {quotient:.3f}\n")
    print_scale(undoped)
    print_thicknesses(series)


if __name__ == "__main__":
    main()
