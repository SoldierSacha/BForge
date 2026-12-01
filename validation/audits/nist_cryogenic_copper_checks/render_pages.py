"""The pages of the sources of the sheet ``nist_cryogenic_copper.md`` that were read as images.

Run it from the repository root, with ``pdftoppm`` of Poppler on the path::

    uv run python validation/audits/nist_cryogenic_copper_checks/render_pages.py

It writes into ``output/audits/nist_cryogenic_copper/`` and takes nothing from ``bforge``:

- Marquardt, Le and Radebaugh (2000), pages 3 and 4 at 300 dpi: Eq. (2), Fig. 1, Table 2
  and Fig. 2;
- Bradley, Radebaugh and Lewis (2006), page 5 at 200 dpi: Table 2, the cross-references;
- White and Collocott (1984), pages 1 to 3 at 300 dpi, journal pages 1251 to 1253: Table 2
  and Eqs. (1) and (2). The file has no text layer, so these pages were read as images only.
"""

import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PAPERS = REPOSITORY_ROOT / ".reference" / "papers"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "nist_cryogenic_copper"

# File, first page, last page, resolution in dpi and the prefix of the images.
RENDERS = (
    ("marquardt_2000_cryogenic_material_properties.pdf", 3, 4, 300, "marquardt_2000_page"),
    ("bradley_2006_cryogenic_material_properties_update.pdf", 5, 5, 200, "bradley_2006_page"),
    ("white_collocott_1984_heat_capacity_cu_w.pdf", 1, 3, 300, "white_collocott_1984_page"),
)


def main() -> None:
    """Render the pages and print the name of each image."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for file_name, first, last, resolution, prefix in RENDERS:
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
                str(PAPERS / file_name),
                str(OUTPUT_DIRECTORY / prefix),
            ],
            check=True,
        )
    for image in sorted(OUTPUT_DIRECTORY.glob("*_page-*.png")):
        sys.stdout.write(f"{image.relative_to(REPOSITORY_ROOT)}\n")


if __name__ == "__main__":
    main()
