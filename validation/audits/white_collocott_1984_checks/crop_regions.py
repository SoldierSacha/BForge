"""The tables and equations of White and Collocott (1984), cut out of the 600 dpi pages.

The sheet is ``validation/audits/white_collocott_1984.md``. Run ``render_pages.py`` first,
then, from the repository root::

    uv run python validation/audits/white_collocott_1984_checks/crop_regions.py

It needs Pillow, takes nothing from ``bforge`` and writes one image for each region into
``output/audits/white_collocott_1984/``. The boxes are in pixels of the 600 dpi page, left,
upper, right, lower. Every coefficient and every tabulated value of the sheet was read from
these crops, not from the 200 dpi pages.
"""

import sys
from pathlib import Path

from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "white_collocott_1984"

# Name of the crop, page of the PDF and box in pixels of the 600 dpi render.
REGIONS = (
    ("eq1_coefficients", 3, (620, 2600, 2700, 3320)),
    ("eq1_text_after", 3, (620, 3280, 2700, 4000)),
    ("eq2_coefficients", 3, (2680, 3380, 4700, 4260)),
    ("eq2_text_before", 3, (2680, 2600, 4700, 3440)),
    ("section_2_1_end_and_2_2", 3, (620, 4900, 2700, 6300)),
    ("fig2", 3, (2680, 560, 4700, 2560)),
    ("fig3", 3, (2680, 4240, 4700, 6200)),
    ("section_2_1_start", 3, (620, 1500, 2700, 2640)),
    ("section_2_1_middle", 3, (620, 3900, 2700, 4950)),
    ("table1", 2, (620, 2440, 4700, 3480)),
    ("table2_left_upper", 2, (620, 3560, 2700, 4780)),
    ("table2_left_lower", 2, (620, 4700, 2700, 6000)),
    ("table2_right_upper", 2, (2680, 3560, 4700, 4900)),
    ("table2_right_lower", 2, (2680, 4800, 4700, 6000)),
    ("fig1", 2, (1400, 620, 3900, 2400)),
    ("table3", 4, (620, 520, 4700, 1680)),
    ("table3_left", 4, (620, 520, 2700, 1680)),
    ("table3_right", 4, (2500, 520, 4700, 1680)),
    ("error_statement", 4, (620, 1880, 2700, 2640)),
    ("molar_volume", 4, (2680, 1880, 4700, 2480)),
    ("section_2_3_and_2_4", 4, (620, 2640, 2700, 5500)),
    ("section_2_5", 4, (620, 5400, 2700, 6300)),
)


def main() -> None:
    """Cut each region out of its page and print the name of the image."""
    for name, page, box in REGIONS:
        with Image.open(OUTPUT_DIRECTORY / f"page_600-{page}.png") as page_image:
            crop_path = OUTPUT_DIRECTORY / f"crop_{name}.png"
            page_image.crop(box).save(crop_path)
        sys.stdout.write(f"{crop_path.relative_to(REPOSITORY_ROOT)}\n")


if __name__ == "__main__":
    main()
