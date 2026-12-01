"""The pages of White and Collocott (1984) that the sheet ``white_collocott_1984.md`` read.

Run it from the repository root, with ``pdftoppm`` of Poppler on the path::

    uv run python validation/audits/white_collocott_1984_checks/render_pages.py

It writes into ``output/audits/white_collocott_1984/`` and takes nothing from ``bforge``.
The file is a scan of 7 pages without a text layer, journal pages 1251 to 1257, so every
page was read as an image:

- all 7 pages at 200 dpi (``page-1.png`` to ``page-7.png``);
- pages 2 to 4, journal pages 1252 to 1254, at 600 dpi (``page_600-2.png`` to
  ``page_600-4.png``): Tables 1, 2 and 3, Eqs. (1) and (2) with their coefficients, Figs. 1
  and 2 and the statements of error and of the molar volume. The scan itself is at 424 to
  436 pixels per inch, so 600 dpi loses none of it.

``crop_regions.py`` cuts the tables and the equations out of the 600 dpi pages, and every
digit of the sheet was read from those crops.
"""

import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PAPER = REPOSITORY_ROOT / ".reference" / "papers" / "white_collocott_1984_heat_capacity_cu_w.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "white_collocott_1984"

# First page, last page, resolution in dpi and the prefix of the images.
RENDERS = (
    (1, 7, 200, "page"),
    (2, 4, 600, "page_600"),
)


def main() -> None:
    """Render the pages and print the name of each image."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for first, last, resolution, prefix in RENDERS:
        subprocess.run(
            [
                "pdftoppm",
                "-r",
                str(resolution),
                "-f",
                str(first),
                "-l",
                str(last),
                "-png",
                str(PAPER),
                str(OUTPUT_DIRECTORY / prefix),
            ],
            check=True,
        )
    for image in sorted(OUTPUT_DIRECTORY.glob("page*-*.png")):
        sys.stdout.write(f"{image.relative_to(REPOSITORY_ROOT)}\n")


if __name__ == "__main__":
    main()
