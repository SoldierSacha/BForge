"""Inputs shared by the checks of Gade (2019), for ``rebco_gade.md``.

The scripts of ``validation/audits/rebco_gade_checks/`` import this module; it is not run on
its own. It holds the constants of Eq. (5.18) as Table 5.2 of the thesis prints them (p. 83),
the pixel calibrations of Figs. 3.8 and 5.9, the palette colours of the lines of Fig. 5.9 and
the helpers that find blobs in the figures. The figures are read from their embedded rasters
(PDF pp. 55, 56 and 100 of ``.reference/papers/gade_2019_thesis.pdf``), which ``pdfimages
-png`` extracts into ``output/audits/rebco_gade/`` the first time a script asks for one.
"""

import subprocess
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
THESIS_PDF = REPOSITORY_ROOT / ".reference" / "papers" / "gade_2019_thesis.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "rebco_gade"

# Figure: first and last PDF page given to pdfimages, and the number of its image there.
FIGURE_RASTERS = {"3.8": (55, 56, 0), "3.9": (55, 56, 1), "5.9": (100, 100, 0)}

# Eq. (5.18) with Table 5.2: A in N m^-3 T^-beta, B_irr0 in T, p, q, alpha, beta without unit.
A_FIT = 1.82962e8
B_IRR0 = 132.5
P_EXP = 0.5875
Q_EXP = 1.7
ALPHA = 1.54121
BETA = 1.96679

# Fig. 3.8: column of 0 T, pixels per T, row of 0 kA and pixels per kA.
FIG_3_8_ZERO_FIELD_COLUMN = 91.0
FIG_3_8_PIXELS_PER_TESLA = (656.0 - 91.0) / 20.0
FIG_3_8_ZERO_CURRENT_ROW = 422.0
FIG_3_8_PIXELS_PER_KILOAMPERE = (422.0 - 10.0) / 200.0
# Fig. 3.8: the box of the plot and that of its legend, as (rows, columns).
FIG_3_8_PLOT = np.s_[12:420, 93:654]
FIG_3_8_LEGEND = np.s_[15:245, 515:654]

# Fig. 5.9: column of 0 T, pixels per T, row of 1e11 A/m^2 and pixels per decade.
FIG_5_9_ZERO_FIELD_COLUMN = 291.8
FIG_5_9_PIXELS_PER_TESLA = (1794.5 - 667.5) / 15.0
FIG_5_9_ROW_OF_1E11 = 134.5
FIG_5_9_PIXELS_PER_DECADE = (976.5 - 134.5) / 3.0
# Fig. 5.9: temperature in K of each line and markers, and their palette colour in RGB.
FIG_5_9_SERIES = {
    77.0: (0, 0, 0),
    72.0: (255, 0, 0),
    65.0: (0, 0, 255),
    50.0: (0, 132, 132),
    33.0: (255, 0, 255),
    22.0: (132, 132, 0),
    14.0: (0, 0, 132),
    4.2: (132, 0, 0),
}
# Fig. 5.9: the box of the legend, the box searched for markers and those searched for lines.
FIG_5_9_LEGEND = np.s_[690:1165, 1395:1975]
FIG_5_9_MARKER_REGION = np.s_[17:1255, 295:1979]
FIG_5_9_LINE_REGION = np.s_[20:1250, 298:1975]
FIG_5_9_77_K_LINE_REGION = np.s_[40:1236, 300:900]

Box = tuple[slice, ...]
# A scalar or an array of values.
FloatValues = float | NDArray[np.float64]


def figure_raster(figure: str) -> Path:
    """Return the embedded raster of a figure of the thesis, extracting it if it is missing.

    Parameters
    ----------
    figure : str
        Number of the figure: ``"3.8"``, ``"3.9"`` or ``"5.9"``.

    Returns
    -------
    Path
        PNG that ``pdfimages -png`` wrote into ``output/audits/rebco_gade/``.
    """
    first_page, last_page, image_number = FIGURE_RASTERS[figure]
    prefix = OUTPUT_DIRECTORY / f"pages_{first_page}_{last_page}"
    raster = OUTPUT_DIRECTORY / f"{prefix.name}-{image_number:03d}.png"
    if not raster.exists():
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        pages = ["-f", str(first_page), "-l", str(last_page)]
        subprocess.run(["pdfimages", "-png", *pages, str(THESIS_PDF), str(prefix)], check=True)
    return raster


def read_figure(figure: str) -> NDArray[np.int_]:
    """Return the raster of a figure as integer RGB values.

    Parameters
    ----------
    figure : str
        Number of the figure: ``"3.8"``, ``"3.9"`` or ``"5.9"``.

    Returns
    -------
    NDArray[np.int_]
        Red, green and blue from 0 to 255, of shape ``(rows, columns, 3)``.
    """
    return np.asarray(Image.open(figure_raster(figure)).convert("RGB")).astype(int)


def rectangle_mask(shape: tuple[int, ...], box: Box) -> NDArray[np.bool_]:
    """Return a mask that is true inside a box of pixels.

    Parameters
    ----------
    shape : tuple[int, ...]
        Number of rows and of columns of the image.
    box : Box
        Rows and columns of the box, as ``numpy.s_`` gives them.

    Returns
    -------
    NDArray[np.bool_]
        True inside the box, of shape ``shape``.
    """
    mask = np.zeros(shape, bool)
    mask[box] = True
    return mask


def box_centre(box: Box) -> tuple[float, float]:
    """Return the centre of the bounding box of a blob.

    Parameters
    ----------
    box : Box
        Rows and columns of the box, as ``scipy.ndimage.find_objects`` gives them.

    Returns
    -------
    tuple[float, float]
        Row and column of the centre, in pixels.
    """
    return (box[0].start + box[0].stop - 1) / 2, (box[1].start + box[1].stop - 1) / 2


def box_size(box: Box) -> tuple[int, int]:
    """Return the height and width of the bounding box of a blob.

    Parameters
    ----------
    box : Box
        Rows and columns of the box, as ``scipy.ndimage.find_objects`` gives them.

    Returns
    -------
    tuple[int, int]
        Height and width, in pixels.
    """
    return box[0].stop - box[0].start, box[1].stop - box[1].start


def fit_irreversibility_field(
    conductor_temperature: FloatValues,
    zero_field_critical_temperature: float,
    zero_temperature_irreversibility_field: float = B_IRR0,
    alpha: float = ALPHA,
) -> FloatValues:
    """Return B_irr(T) = B_irr0 (1 - T/T_c0)^alpha of Eq. (5.18), in T.

    Parameters
    ----------
    conductor_temperature : FloatValues
        Temperature T, in K.
    zero_field_critical_temperature : float
        T_c0, in K: 90 as Table 5.2 prints it, or 92.
    zero_temperature_irreversibility_field : float
        B_irr0, in T.
    alpha : float
        Exponent alpha, without unit.

    Returns
    -------
    FloatValues
        B_irr(T), in T.
    """
    return (
        zero_temperature_irreversibility_field
        * (1.0 - conductor_temperature / zero_field_critical_temperature) ** alpha
    )


def critical_current_density(
    peak_coil_field: float, conductor_temperature: float, zero_field_critical_temperature: float
) -> float:
    """Return J_c(B, T) of Eq. (5.18) with the constants of Table 5.2, in A/m^2.

    Parameters
    ----------
    peak_coil_field : float
        Field B, in T.
    conductor_temperature : float
        Temperature T, in K.
    zero_field_critical_temperature : float
        T_c0, in K: 90 as Table 5.2 prints it, or 92.

    Returns
    -------
    float
        J_c, in A/m^2.
    """
    irreversibility_field = fit_irreversibility_field(
        conductor_temperature, zero_field_critical_temperature
    )
    reduced_field = peak_coil_field / irreversibility_field
    return (
        A_FIT
        / peak_coil_field
        * irreversibility_field**BETA
        * reduced_field**P_EXP
        * (1 - reduced_field) ** Q_EXP
    )


def critical_current_density_below_irreversibility(
    peak_coil_field: NDArray[np.float64], irreversibility_field: float
) -> NDArray[np.float64]:
    """Return J_c of Eq. (5.18) for a given B_irr, and 0 where B is not between 0 and B_irr.

    Parameters
    ----------
    peak_coil_field : NDArray[np.float64]
        Field B, in T.
    irreversibility_field : float
        B_irr, in T.

    Returns
    -------
    NDArray[np.float64]
        J_c, in A/m^2.
    """
    reduced_field = peak_coil_field / irreversibility_field
    with np.errstate(invalid="ignore", divide="ignore"):
        density = (
            A_FIT
            / peak_coil_field
            * irreversibility_field**BETA
            * reduced_field**P_EXP
            * (1.0 - reduced_field) ** Q_EXP
        )
    return np.where((reduced_field > 0) & (reduced_field < 1), density, 0.0)


def fig_3_8_point(row: float, column: float) -> tuple[float, float]:
    """Return the field and current of a pixel of Fig. 3.8.

    Parameters
    ----------
    row : float
        Row of the pixel.
    column : float
        Column of the pixel.

    Returns
    -------
    tuple[float, float]
        Field in T and critical current I_c in kA.
    """
    return (
        (column - FIG_3_8_ZERO_FIELD_COLUMN) / FIG_3_8_PIXELS_PER_TESLA,
        (FIG_3_8_ZERO_CURRENT_ROW - row) / FIG_3_8_PIXELS_PER_KILOAMPERE,
    )


def fig_3_8_markers(mask: NDArray[np.bool_]) -> list[tuple[float, float]]:
    """Return the markers of one colour of Fig. 3.8, sorted by field.

    A marker is a blob that survives an opening with a 4 x 4 square and whose bounding box is
    4 to 12 px high and wide. Its position is the centre of that box.

    Parameters
    ----------
    mask : NDArray[np.bool_]
        Pixels of the colour, with the legend and any text removed.

    Returns
    -------
    list[tuple[float, float]]
        Field in T and critical current I_c in kA of each marker.
    """
    blobs = ndimage.binary_opening(mask, structure=np.ones((4, 4)))
    labels, _ = ndimage.label(blobs)
    markers = []
    for box in ndimage.find_objects(labels):
        height, width = box_size(box)
        if 4 <= height <= 12 and 4 <= width <= 12:
            markers.append(fig_3_8_point(*box_centre(box)))
    markers.sort()
    return markers


def format_fig_3_8_markers(markers: list[tuple[float, float]]) -> str:
    """Return the markers of Fig. 3.8 as text.

    Parameters
    ----------
    markers : list[tuple[float, float]]
        Field in T and critical current I_c in kA of each marker.

    Returns
    -------
    str
        ``(B, I_c)`` pairs, separated by commas.
    """
    return ", ".join(f"({field:.2f}, {current:.1f})" for field, current in markers)


def fig_5_9_field(column: FloatValues) -> FloatValues:
    """Return the field of a column of Fig. 5.9.

    Parameters
    ----------
    column : FloatValues
        Column of the pixel.

    Returns
    -------
    FloatValues
        Field, in T.
    """
    return (column - FIG_5_9_ZERO_FIELD_COLUMN) / FIG_5_9_PIXELS_PER_TESLA


def fig_5_9_log_density(row: FloatValues) -> FloatValues:
    """Return the decimal logarithm of the critical current density of a row of Fig. 5.9.

    Parameters
    ----------
    row : FloatValues
        Row of the pixel.

    Returns
    -------
    FloatValues
        log10 of J_c in A/m^2.
    """
    return 11.0 - (row - FIG_5_9_ROW_OF_1E11) / FIG_5_9_PIXELS_PER_DECADE


def fig_5_9_row(log_density: FloatValues) -> FloatValues:
    """Return the row of Fig. 5.9 at which a critical current density is drawn.

    Parameters
    ----------
    log_density : FloatValues
        log10 of J_c in A/m^2.

    Returns
    -------
    FloatValues
        Row of the pixel.
    """
    return FIG_5_9_ROW_OF_1E11 + (11.0 - log_density) * FIG_5_9_PIXELS_PER_DECADE


def fig_5_9_colour_mask(
    image: NDArray[np.int_], colour: tuple[int, int, int], region: Box
) -> NDArray[np.bool_]:
    """Return the pixels of Fig. 5.9 that have a colour, inside a box and outside the legend.

    Parameters
    ----------
    image : NDArray[np.int_]
        RGB raster of Fig. 5.9, of shape ``(rows, columns, 3)``.
    colour : tuple[int, int, int]
        Palette colour of a line, in RGB.
    region : Box
        Rows and columns of the box searched.

    Returns
    -------
    NDArray[np.bool_]
        True at the pixels found, of shape ``(rows, columns)``.
    """
    shape = image.shape[:2]
    inside = rectangle_mask(shape, region)
    legend = rectangle_mask(shape, FIG_5_9_LEGEND)
    return np.all(image == colour, axis=2) & inside & ~legend


def fig_5_9_line_region(conductor_temperature: float) -> Box:
    """Return the box of Fig. 5.9 searched for the line of a temperature.

    Parameters
    ----------
    conductor_temperature : float
        Temperature of the line, in K.

    Returns
    -------
    Box
        Rows and columns of the box: a narrower one for the black 77 K line.
    """
    if conductor_temperature == 77.0:
        return FIG_5_9_77_K_LINE_REGION
    return FIG_5_9_LINE_REGION


def fig_5_9_marker_boxes(image: NDArray[np.int_], colour: tuple[int, int, int]) -> list[Box]:
    """Return the bounding boxes of the blobs of a colour of Fig. 5.9 that are markers.

    A marker is a blob of the colour, outside the legend, that survives an opening with an
    11 x 11 square. Markers that touch are found as one blob.

    Parameters
    ----------
    image : NDArray[np.int_]
        RGB raster of Fig. 5.9, of shape ``(rows, columns, 3)``.
    colour : tuple[int, int, int]
        Palette colour of a series, in RGB.

    Returns
    -------
    list[Box]
        Rows and columns of the bounding box of each blob.
    """
    mask = fig_5_9_colour_mask(image, colour, FIG_5_9_MARKER_REGION)
    blobs = ndimage.binary_opening(mask, structure=np.ones((11, 11)))
    labels, _ = ndimage.label(blobs)
    return ndimage.find_objects(labels)


def fig_5_9_line_pixels(
    image: NDArray[np.int_],
    conductor_temperature: float,
    colour: tuple[int, int, int],
    opening_size: int,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return the pixels of the line of a temperature of Fig. 5.9 and the blobs of its markers.

    The blobs are the pixels of the colour that survive an opening with a square of
    ``opening_size`` px. The line is the pixels of the colour outside the blobs dilated by a
    5 x 5 square.

    Parameters
    ----------
    image : NDArray[np.int_]
        RGB raster of Fig. 5.9, of shape ``(rows, columns, 3)``.
    conductor_temperature : float
        Temperature of the line, in K.
    colour : tuple[int, int, int]
        Palette colour of the line, in RGB.
    opening_size : int
        Side of the square of the opening, in px.

    Returns
    -------
    tuple[NDArray[np.bool_], NDArray[np.bool_]]
        Pixels of the line and pixels of the blobs, each of shape ``(rows, columns)``.
    """
    mask = fig_5_9_colour_mask(image, colour, fig_5_9_line_region(conductor_temperature))
    blobs = ndimage.binary_opening(mask, structure=np.ones((opening_size, opening_size)))
    near = ndimage.binary_dilation(blobs, structure=np.ones((5, 5)))
    return mask & ~near, blobs
