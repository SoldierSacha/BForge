"""Render the pages of NIST Monograph 177 and NBSIR 84-3007 that the sheet was read from.

The sheet is ``validation/audits/nist_monograph_177.md``. Run it from the repository root
with the system Python, which has Pillow, and with ``pdftotext`` and ``pdftoppm`` on the
path::

    python3 -I validation/audits/nist_monograph_177_checks/render_pages.py

It writes into ``output/audits/nist_monograph_177/``:

- the text layer of both PDFs of ``.reference/papers/`` (``pdftotext -layout``);
- the pages of ``PDF_PAGES`` at 150 dpi. In the monograph the PDF page is the printed page
  7-n plus 230, 8-n plus 296 and 1-n plus 10; in NBSIR 84-3007 it is the printed page plus 6,
  but for pp. 9 to 12, which the scan has in the order 10, 9, 12, 11 (PDF pages 15 to 18);
- ``table_7_3_pdf_image.png``, the first column of Table 7.3 as the NIST PDF shows it, at
  350 dpi. Its image layer has digits replaced by other digits in the small type of the tables
  (row 11 reads 13, row 12 reads 72), so the tables were read from the page images of the
  Internet Archive scan of the same book instead;
- crops of those page images, kept in
  ``.reference/papers/simon_1992_nist_monograph_177_ia_pages/`` as ``n<leaf>_w2000.jpg``
  (the leaf is the PDF page minus one), fetched from
  ``https://archive.org/download/propertiesofcopp177simo/page/n<leaf>_w2000.jpg``.

It takes nothing from ``bforge``.
"""

import subprocess
import sys
from pathlib import Path

from PIL import Image

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PAPERS = REPOSITORY_ROOT / ".reference" / "papers"
ARCHIVE_PAGES = PAPERS / "simon_1992_nist_monograph_177_ia_pages"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "nist_monograph_177"
MONOGRAPH = "simon_1992_nist_monograph_177.pdf"
NBSIR = "hust_lankford_1984_nbsir_84_3007.pdf"
PDF_PAGES = {
    MONOGRAPH: (13, 231, 232, 242, 243, 244, 245, 246, 300, 301, 319, 321, 322, 323),
    NBSIR: (13, 14, 17, 28, 60, 63, 64),
}
# Name of the crop: (leaf, left, top, right, bottom) in pixels of the page image.
ARCHIVE_CROPS = {
    "p1-3_table_1_1": (12, 0, 200, 2728, 1500),
    "p7-1_eq_7_1": (230, 1300, 380, 2772, 1750),
    "p7-2_table_7_1": (231, 250, 1250, 1500, 1920),
    "p7-2_table_7_2": (231, 120, 2000, 1560, 3560),
    "p7-3_table_7_2_10_K": (232, 120, 2020, 1560, 3560),
    "p7-5_table_7_2_20_to_36_K": (234, 120, 480, 1560, 3560),
    "p7-6_table_7_2_39_to_72_K": (235, 120, 480, 1560, 3560),
    "p7-7_table_7_2_73_to_110_K": (236, 120, 480, 1560, 3560),
    "p7-8_table_7_2_110_to_158_K": (237, 120, 480, 1560, 3560),
    "p7-9_table_7_2_159_to_213_K": (238, 120, 480, 1560, 3560),
    "p7-10_table_7_2_214_to_278_K": (239, 120, 480, 1560, 3560),
    "p7-11_table_7_2_280_to_300_K": (240, 120, 480, 1560, 3560),
    "p7-12_table_7_3": (241, 0, 400, 2792, 3600),
    "p7-13_table_7_3": (242, 0, 300, 2772, 3500),
    "p7-16_rho_273_K": (245, 1350, 380, 2792, 1300),
    "p8-4_eq_8_1": (299, 1350, 420, 2792, 1700),
    "p8-23_eq_8_7": (318, 1350, 2000, 2772, 3000),
}


def write_text_layers() -> None:
    """Write the text layer of both PDFs."""
    for pdf in PDF_PAGES:
        target = OUTPUT_DIRECTORY / Path(pdf).with_suffix(".txt").name
        subprocess.run(["pdftotext", "-layout", str(PAPERS / pdf), str(target)], check=True)


def render_pages() -> None:
    """Render the pages of ``PDF_PAGES`` at 150 dpi."""
    for pdf, pages in PDF_PAGES.items():
        for page in pages:
            prefix = OUTPUT_DIRECTORY / f"{Path(pdf).stem}_page_{page:03d}"
            options = ["-r", "150", "-f", str(page), "-l", str(page), "-png", "-singlefile"]
            subprocess.run(["pdftoppm", *options, str(PAPERS / pdf), str(prefix)], check=True)


def render_substituted_digits() -> None:
    """Write the first column of Table 7.3 as the image layer of the NIST PDF shows it."""
    prefix = OUTPUT_DIRECTORY / "table_7_3_pdf_image"
    options = ["-r", "350", "-f", "242", "-l", "242", "-png", "-singlefile"]
    window = ["-x", "280", "-y", "480", "-W", "1100", "-H", "1500"]
    subprocess.run(
        ["pdftoppm", *options, *window, str(PAPERS / MONOGRAPH), str(prefix)], check=True
    )


def crop_archive_pages() -> None:
    """Write the crops of the Internet Archive page images that are present."""
    for name, (leaf, left, top, right, bottom) in ARCHIVE_CROPS.items():
        source = ARCHIVE_PAGES / f"n{leaf}_w2000.jpg"
        if not source.exists():
            sys.stdout.write(f"missing {source.name}: {name} not written\n")
            continue
        image = Image.open(source)
        box = (left, top, min(right, image.width), min(bottom, image.height))
        image.crop(box).save(OUTPUT_DIRECTORY / f"archive_{name}.png")


def main() -> None:
    """Write the text layers, the page renders and the crops."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    write_text_layers()
    render_pages()
    render_substituted_digits()
    crop_archive_pages()
    sys.stdout.write(f"written to {OUTPUT_DIRECTORY}\n")


if __name__ == "__main__":
    main()
