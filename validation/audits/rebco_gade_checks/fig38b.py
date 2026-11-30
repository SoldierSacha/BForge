"""Markers of the 14 to 50 K curves of Fig. 3.8 of Gade (2019), for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself", "Figs. 3.8 and 3.9 against Fig. 5.9"). It reads the markers of ``fig38.py`` again
with other colour thresholds, which find those of the 14, 22, 33 and 50 K curves. Fig. 3.8
is read from its embedded raster, PDF p. 55, which ``gade_figures.py`` extracts into
``output/audits/rebco_gade/`` if it is not there yet. It takes nothing from ``bforge``. Run
it from the repository root::

    uv run python validation/audits/rebco_gade_checks/fig38b.py

It prints, for each of these temperatures, the markers found, as (B in T, I_c in kA), and at
the markers above 0.5 T and 3 kA the I_c over the J_c of Eq. (5.18) with T_c0 = 92 and 90 K,
in mm^2.
"""

import sys

import numpy as np
from gade_figures import (
    FIG_3_8_LEGEND,
    FIG_3_8_PLOT,
    critical_current_density,
    fig_3_8_markers,
    format_fig_3_8_markers,
    read_figure,
    rectangle_mask,
)
from numpy.typing import NDArray

# Box of the text inside the plot of Fig. 3.8, as (rows, columns).
FIG_3_8_TEXT = np.s_[325:385, 290:470]


def colour_masks(image: NDArray[np.int_]) -> dict[float, NDArray[np.bool_]]:
    """Return the pixels of the colour of each temperature of Fig. 3.8.

    Parameters
    ----------
    image : NDArray[np.int_]
        RGB raster of Fig. 3.8, of shape ``(rows, columns, 3)``.

    Returns
    -------
    dict[float, NDArray[np.bool_]]
        Pixels of each colour, keyed by the temperature of its curve in K.
    """
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    return {
        14.0: (red > 130) & (green < 80) & (blue < 80),
        22.0: (blue > 110) & (red < 70) & (green < 70),
        33.0: (green > 50) & (blue > 50) & (red < 70) & (np.abs(green - blue) < 30) & (green < 160),
        50.0: (red > 130) & (blue > 130) & (green < 110),
    }


def area_ratios(
    markers: list[tuple[float, float]],
    conductor_temperature: float,
    zero_field_critical_temperature: float,
) -> str:
    """Return the I_c of the markers above 0.5 T and 3 kA over the J_c of Eq. (5.18), as text.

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
        if field > 0.5 and current > 3:
            density = critical_current_density(
                field, conductor_temperature, zero_field_critical_temperature
            )
            ratios.append(f"{current * 1e3 / density * 1e6:.3f}")
    return ", ".join(ratios)


def main() -> None:
    """Print the 14, 22, 33 and 50 K markers of Fig. 3.8 and their ratios to the fit."""
    image = read_figure("3.8")
    shape = image.shape[:2]
    plot = rectangle_mask(shape, FIG_3_8_PLOT)
    legend = rectangle_mask(shape, FIG_3_8_LEGEND)
    text = rectangle_mask(shape, FIG_3_8_TEXT)
    for conductor_temperature, colour_mask in colour_masks(image).items():
        markers = fig_3_8_markers(colour_mask & plot & ~legend & ~text)
        sys.stdout.write(
            f"{conductor_temperature} K markers (B T, Ic kA): {format_fig_3_8_markers(markers)}\n"
        )
        sys.stdout.write(
            f"   Ic/Jc_fit(Tc0=92) mm2: {area_ratios(markers, conductor_temperature, 92.0)} \n"
            f"   Ic/Jc_fit(Tc0=90) mm2: {area_ratios(markers, conductor_temperature, 90.0)}\n"
        )


if __name__ == "__main__":
    main()
