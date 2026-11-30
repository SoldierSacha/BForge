"""Draw a log grid on a crop of a plot of Sudo et al. (1990), for ``sudo_1990.md``.

The source is S. Sudo et al., Nucl. Fusion 30, 11 (1990), and the sheet is
``validation/audits/sudo_1990.md`` (section "Checked against the source itself", the points of
Figs. 7 to 9). It draws grid lines at given data values, and circles at given points, on the
600 dpi render of a PDF page (made by ``calib.page_render``), crops it, scales it, saves it into
``output/audits/sudo_1990/`` for reading the points by eye, and prints the size of the image in
pixels. Run it from the repository root, with ``pdftoppm`` of Poppler on the path::

    uv run python validation/audits/sudo_1990_checks/overlay.py PAGE CONFIG IMAGE_NAME

CONFIG is a JSON object: ``xcal`` and ``ycal`` are the pixels and the values of the tick marks
of each axis (``ticks.py``), ``crop`` the left, top, right and bottom edges of the crop in
pixels, ``xgrid`` and ``ygrid`` the values of the grid lines, ``dots`` a list of points
[x, y, [red, green, blue]] to circle, and ``scale`` the factor of the size of the saved image
(1 by default). The audit read the top of Fig. 7 with::

    uv run python validation/audits/sudo_1990_checks/overlay.py 7 '{
        "xcal": [[2759, 3170.5, 3585.5, 3769, 4185, 4367], [0.02, 0.1, 0.5, 1, 5, 10]],
        "ycal": [[2236, 1987.5, 1798.5, 1364.5, 1181.5, 768, 583.5],
                 [0.02, 0.05, 0.1, 0.5, 1, 5, 10]],
        "crop": [3720, 1000, 3960, 1260],
        "xgrid": [0.9, 1.0, 1.1, 1.2, 1.3, 1.6, 1.7, 1.8, 1.9],
        "ygrid": [0.9, 1.0, 1.1, 1.2, 1.3, 1.6, 1.7, 1.8, 1.9], "scale": 3.0}' fig7_top.png

and drew six other crops of Figs. 7 and 9 in the same way.
"""

import argparse
import json
import sys

from calib import OUTPUT_DIRECTORY, log_axis, page_render
from PIL import Image, ImageDraw

GRID_COLOUR = (0, 160, 255)
# Radius of the circle drawn at a point, in pixels of the render.
DOT_RADIUS = 4


def parse_arguments() -> argparse.Namespace:
    """Return the page, the configuration and the name of the image given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("page", type=int, help="page of the PDF, counted from 1")
    parser.add_argument(
        "config", type=json.loads, help="JSON object with xcal, ycal, crop, xgrid, ygrid"
    )
    parser.add_argument("image_name", help="file name of the image in output/audits/sudo_1990/")
    return parser.parse_args()


def main() -> None:
    """Draw the grid and the points, then save the crop and print its size."""
    arguments = parse_arguments()
    config = arguments.config
    image = Image.open(page_render(arguments.page)).convert("RGB")
    _, x_to_pixel = log_axis(*config["xcal"])
    _, y_to_pixel = log_axis(*config["ycal"])
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = config["crop"]
    for x_value in config["xgrid"]:
        column = float(x_to_pixel(x_value))
        draw.line([(column, top), (column, bottom)], fill=GRID_COLOUR, width=1)
    for y_value in config["ygrid"]:
        row = float(y_to_pixel(y_value))
        draw.line([(left, row), (right, row)], fill=GRID_COLOUR, width=1)
    for x_value, y_value, colour in config.get("dots", []):
        column, row = float(x_to_pixel(x_value)), float(y_to_pixel(y_value))
        draw.ellipse(
            [column - DOT_RADIUS, row - DOT_RADIUS, column + DOT_RADIUS, row + DOT_RADIUS],
            outline=tuple(colour),
            width=2,
        )
    cropped = image.crop((left, top, right, bottom))
    scale = config.get("scale", 1.0)
    if scale != 1.0:
        cropped = cropped.resize(
            (int(cropped.width * scale), int(cropped.height * scale)), Image.Resampling.LANCZOS
        )
    cropped.save(OUTPUT_DIRECTORY / arguments.image_name)
    sys.stdout.write(f"{cropped.size}\n")


if __name__ == "__main__":
    main()
