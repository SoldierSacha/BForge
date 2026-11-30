"""Data markers of Fig. 5.9 of Gade (2019), for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Where the data stop"). Fig. 5.9
is read from its embedded raster, PDF p. 100, which ``gade_figures.py`` extracts into
``output/audits/rebco_gade/`` if it is not there yet. It takes nothing from ``bforge``. Run
it from the repository root::

    uv run python validation/audits/rebco_gade_checks/markers59.py

It prints, for each temperature, the number of marker blobs, the range of their fields in T
and of their J_c in A/m^2, then the field and J_c of each blob, at the centre of its
bounding box. A blob 36 px or more high or wide is flagged "merged", as holding markers that
touch, with its height and width.
"""

import sys

from gade_figures import (
    FIG_5_9_SERIES,
    box_centre,
    box_size,
    fig_5_9_field,
    fig_5_9_log_density,
    fig_5_9_marker_boxes,
    read_figure,
)

# Height or width in px from which a blob is flagged as merged.
MERGED_SIZE = 36

Marker = tuple[float, float, int, int]


def describe_marker(marker: Marker) -> str:
    """Return the field and J_c of a marker, flagged if its blob holds several markers.

    Parameters
    ----------
    marker : Marker
        Field in T, J_c in A/m^2, and height and width of the blob in px.

    Returns
    -------
    str
        Field and J_c, with the size of the blob if it is merged.
    """
    field, density, height, width = marker
    merged = "" if max(height, width) < MERGED_SIZE else f" [merged {height}x{width}]"
    return f"{field:.2f} T {density:.3g}{merged}"


def main() -> None:
    """Print the markers of each temperature of Fig. 5.9."""
    image = read_figure("5.9")
    for conductor_temperature, colour in FIG_5_9_SERIES.items():
        markers = []
        for box in fig_5_9_marker_boxes(image, colour):
            row, column = box_centre(box)
            density = 10 ** fig_5_9_log_density(row)
            markers.append((fig_5_9_field(column), density, *box_size(box)))
        markers.sort()
        densities = [marker[1] for marker in markers]
        sys.stdout.write(
            f"{conductor_temperature:4} K: {len(markers)} blobs; "
            f"B from {markers[0][0]:.2f} to {markers[-1][0]:.2f} T; "
            f"Jc from {min(densities):.3g} to {max(densities):.3g}\n"
        )
        sys.stdout.write(f"       {'; '.join(describe_marker(marker) for marker in markers)}\n")


if __name__ == "__main__":
    main()
