"""Render the pages of Guritanu et al. (2004) that the source sheet quotes.

The sheet is ``validation/audits/guritanu_2004.md``. Run it from the repository root with the
system Python alone::

    python3 -I validation/audits/guritanu_2004_checks/render_pages.py

It renders, with ``pdftoppm -r 150 -png``, the pages of
``.reference/papers/guritanu_2004_nb3sn_specific_heat.pdf`` that print what the sheet takes
into ``output/audits/guritanu_2004/`` as ``page-NN.png``: p. 3 (the mass of a gram-atom), p. 4
(the sample, its density and lattice parameter), pp. 5 to 7 (the calorimetry, the normal-state
fit and its constants), p. 17 (Table I) and pp. 21 to 25 (Figs. 1, 2a, 2b, 3 and 4). It prints
the SHA-256 of the PDF and the files it wrote. It takes nothing from ``bforge``.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "guritanu_2004_nb3sn_specific_heat.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "guritanu_2004"
PAGES = (3, 4, 5, 6, 7, 17, 21, 22, 23, 24, 25)


def main() -> None:
    """Render the quoted pages and print the checksum of the PDF."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()
    sys.stdout.write(f"{PDF_PATH.name} SHA-256 {digest}\n")
    for page in PAGES:
        subprocess.run(
            [
                "pdftoppm",
                "-r",
                "150",
                "-f",
                str(page),
                "-l",
                str(page),
                "-png",
                str(PDF_PATH),
                str(OUTPUT_DIRECTORY / "page"),
            ],
            check=True,
        )
    for path in sorted(OUTPUT_DIRECTORY.glob("page-*.png")):
        sys.stdout.write(f"wrote {path.relative_to(REPOSITORY_ROOT)}\n")


if __name__ == "__main__":
    main()
