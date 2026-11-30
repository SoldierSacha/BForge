"""Markers and operating point of Fig. 3.8 of Gade (2019), for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself", "Figs. 3.8 and 3.9 against Fig. 5.9"). Fig. 3.8 is read from its embedded raster,
PDF p. 55, which ``gade_figures.py`` extracts into ``output/audits/rebco_gade/`` if it is not
there yet. It takes nothing from ``bforge``. Run it from the repository root::

    uv run python validation/audits/rebco_gade_checks/fig38.py

It prints, for the 4.2, 14, 22 and 33 K colours, the markers found, as (B in T, I_c in kA),
and at the markers above 0.5 T the I_c over the J_c of Eq. (5.18) with T_c0 = 92 and 90 K,
in mm^2. ``fig38b.py`` reads the 14, 22, 33 and 50 K markers with other colour thresholds.
Then it prints the black objects near 13.5 T and 50 kA, where the operating-point star is,
and the columns of a green dotted vertical line, if any.
"""

import sys

import numpy as np
from gade_figures import (
    FIG_3_8_LEGEND,
    FIG_3_8_PIXELS_PER_TESLA,
    FIG_3_8_PLOT,
    FIG_3_8_ZERO_FIELD_COLUMN,
    box_centre,
    box_size,
    critical_current_density,
    fig_3_8_markers,
    fig_3_8_point,
    format_fig_3_8_markers,
    read_figure,
    rectangle_mask,
)
from numpy.typing import NDArray
from scipy import ndimage

# Box of the text inside the plot of Fig. 3.8, as (rows, columns).
FIG_3_8_TEXT = np.s_[300:390, 290:470]
# Box searched for the green dotted line, as (rows, columns).
GREEN_LINE_BOX = np.s_[60:300, 93:654]


def colour_masks(
    red: NDArray[np.int_], green: NDArray[np.int_], blue: NDArray[np.int_]
) -> dict[float, NDArray[np.bool_]]:
    """Return the pixels of the colour of each temperature of Fig. 3.8.

    Parameters
    ----------
    red : NDArray[np.int_]
        Red channel, from 0 to 255.
    green : NDArray[np.int_]
        Green channel, from 0 to 255.
    blue : NDArray[np.int_]
        Blue channel, from 0 to 255.

    Returns
    -------
    dict[float, NDArray[np.bool_]]
        Pixels of each colour, keyed by the temperature of its curve in K.
    """
    return {
        4.2: (red < 70) & (green < 70) & (blue < 70),
        14.0: (red > 190) & (green < 90) & (blue < 90),
        22.0: (blue > 180) & (red < 80) & (green < 110),
        33.0: (green > 90) & (blue > 90) & (red < 60) & (np.abs(green - blue) < 40),
    }


def area_ratios(
    markers: list[tuple[float, float]],
    conductor_temperature: float,
    zero_field_critical_temperature: float,
) -> str:
    """Return the I_c of the markers above 0.5 T over the J_c of Eq. (5.18), as text.

    Parameters
    ----------
    markers : list[tuple[float, float]]
        Field in T and critical current I_c in kA of each marker.
    conductor_temperature : float
        Temperature of the markers, in K.
    zero_field_critical_temperature : float
        T_c0 of the fit, in K.

    Returns
    -------
    str
        Ratios in mm^2, separated by commas.
    """
    ratios = []
    for field, current in markers:
        if field > 0.5:
            density = critical_current_density(
                field, conductor_temperature, zero_field_critical_temperature
            )
            ratios.append(f"{current * 1e3 / density * 1e6:.3f}")
    return ", ".join(ratios)


def print_operating_point_objects(black: NDArray[np.bool_]) -> None:
    """Print the black objects of the plot whose centre is near 13.5 T and 50 kA.

    Parameters
    ----------
    black : NDArray[np.bool_]
        Black pixels of the plot, outside the legend.
    """
    labels, _ = ndimage.label(black)
    for box in ndimage.find_objects(labels):
        field, current = fig_3_8_point(*box_centre(box))
        if 12 < field < 15 and 40 < current < 60:
            height, width = box_size(box)
            sys.stdout.write(
                f"black object near operating point: centre B={field:.2f} T, "
                f"I={current:.1f} kA, size {height}x{width}\n"
            )


def print_green_line(
    red: NDArray[np.int_], green: NDArray[np.int_], blue: NDArray[np.int_]
) -> None:
    """Print the columns in which more than 15 pixels of the plot are green.

    Parameters
    ----------
    red : NDArray[np.int_]
        Red channel, from 0 to 255.
    green : NDArray[np.int_]
        Green channel, from 0 to 255.
    blue : NDArray[np.int_]
        Blue channel, from 0 to 255.
    """
    green_pixels = (green > 120) & (red < 120) & (blue < 120)
    columns = np.where(green_pixels[GREEN_LINE_BOX].sum(axis=0) > 15)[0] + GREEN_LINE_BOX[1].start
    fields = [
        round((column - FIG_3_8_ZERO_FIELD_COLUMN) / FIG_3_8_PIXELS_PER_TESLA, 2)
        for column in columns
    ]
    sys.stdout.write(f"green dotted vertical line columns: {columns.tolist()} -> B {fields}\n")


def main() -> None:
    """Print the markers of Fig. 3.8, the objects near its operating point and its green line."""
    image = read_figure("3.8")
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    masks = colour_masks(red, green, blue)
    plot = rectangle_mask(red.shape, FIG_3_8_PLOT)
    legend = rectangle_mask(red.shape, FIG_3_8_LEGEND)
    text = rectangle_mask(red.shape, FIG_3_8_TEXT)
    for conductor_temperature, colour_mask in masks.items():
        markers = fig_3_8_markers(colour_mask & plot & ~legend & ~text)
        sys.stdout.write(
            f"{conductor_temperature} K markers (B T, Ic kA): {format_fig_3_8_markers(markers)}\n"
        )
        sys.stdout.write(
            f"   Ic / Jc_fit(Tc0=92) in mm2: {area_ratios(markers, conductor_temperature, 92.0)}"
            f"  | with Tc0=90: {area_ratios(markers, conductor_temperature, 90.0)}\n"
        )
    print_operating_point_objects(masks[4.2] & plot & ~legend)
    print_green_line(red, green, blue)


if __name__ == "__main__":
    main()
