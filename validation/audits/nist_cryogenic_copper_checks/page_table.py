"""The tables of the NIST page on OFHC copper, read cell by cell from its HTML.

The sheet is ``validation/audits/nist_cryogenic_copper.md``. Run it from the repository
root::

    uv run python validation/audits/nist_cryogenic_copper_checks/page_table.py

It parses ``.reference/papers/nist_2010_cryogenic_ofhc_copper.html`` with the HTML parser of
the standard library and takes nothing from ``bforge``. It prints

- the SHA-256 of the file and of its part up to the end of the content, which is what stays
  the same between two downloads: the host appends a script with a request number;
- every table of the page, one line for each column, so that the column of each coefficient
  is read from the table and not from a text extraction;
- the specific heat column beside the column "OFCH copper" of Table 2 of Marquardt, Le and
  Radebaugh (2000), p. 4 of the PDF, typed in below from the page rendered at 150 dpi;
- the thermal conductivity column for RRR = 100 beside Eq. (2) of the same paper, p. 3;
- the text of the page outside its tables, with the line that states its revision, and
  whether the words "density" or "resistivity" occur in the page;
- the entry "Copper OFHC" of ``.reference/papers/nist_2025_cryogenic_references.html``, the
  page of references that the copper page links to, and whether it has the anchor
  ``CopperOFHC`` of that link.
"""

import hashlib
import sys
from html.parser import HTMLParser
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PAGE_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "nist_2010_cryogenic_ofhc_copper.html"
REFERENCES_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "nist_2025_cryogenic_references.html"
END_OF_CONTENT = b"</div><!-- end of content -->"
REFERENCES_ANCHOR = 'name="ofhccopper"'
LINKED_ANCHOR = "CopperOFHC"

COEFFICIENT_NAMES = ("a", "b", "c", "d", "e", "f", "g", "h", "i")
# Table 2, column "OFCH copper", of Marquardt, Le and Radebaugh (2000), p. 4 of the PDF.
PAPER_SPECIFIC_HEAT = (
    "-1.91844",
    "-0.15973",
    "8.61013",
    "-18.99640",
    "21.96610",
    "-12.73280",
    "3.54322",
    "-0.37970",
    "0",
)
# Eq. (2) of the same paper, p. 3: log k = (a + c T^0.5 + e T + g T^1.5 + i T^2) /
# (1 + b T^0.5 + d T + f T^1.5 + h T^2), in the order a to i.
PAPER_CONDUCTIVITY = (
    "2.2154",
    "-0.47461",
    "-0.88068",
    "0.13871",
    "0.29505",
    "-0.020430",
    "-0.048310",
    "0.001281",
    "0.003207",
)


class TableReader(HTMLParser):
    """Collect the text of every cell of every table, and the text outside tables."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self.loose_text: list[str] = []
        self._cell: list[str] | None = None
        self._skipped_tag = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Open a table, a row or a cell, and skip scripts and styles."""
        del attrs
        if tag in ("script", "style"):
            self._skipped_tag = tag
        elif tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
        elif tag == "td" and self.tables and self.tables[-1]:
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        """Close a cell and store its text with single spaces."""
        if tag == self._skipped_tag:
            self._skipped_tag = ""
        elif tag == "td" and self._cell is not None:
            self.tables[-1][-1].append(" ".join("".join(self._cell).split()))
            self._cell = None

    def handle_data(self, data: str) -> None:
        """Add text to the open cell, or to the text outside tables."""
        if self._skipped_tag:
            return
        if self._cell is not None:
            self._cell.append(data)
        elif data.strip():
            self.loose_text.append(" ".join(data.split()))


def print_hashes(page_bytes: bytes) -> None:
    """Print the SHA-256 of the page and of its part up to the end of the content."""
    stable_length = page_bytes.index(END_OF_CONTENT) + len(END_OF_CONTENT)
    sys.stdout.write(f"file: {PAGE_PATH.relative_to(REPOSITORY_ROOT)}, {len(page_bytes)} bytes\n")
    sys.stdout.write(f"SHA-256 of the file: {hashlib.sha256(page_bytes).hexdigest()}\n")
    sys.stdout.write(
        f"SHA-256 of its first {stable_length} bytes, up to the end of the content: "
        f"{hashlib.sha256(page_bytes[:stable_length]).hexdigest()}\n\n"
    )


def print_tables(tables: list[list[list[str]]]) -> None:
    """Print each table that has a row of units, one line for each of its columns."""
    for number, table in enumerate(tables, start=1):
        labels = [row[0] for row in table if row]
        if "UNITS" not in labels:
            sys.stdout.write(f"table {number}: text only: {table[0][0][:70]}...\n\n")
            continue
        sys.stdout.write(f"table {number}: rows {labels}\n")
        column_count = len(table[0])
        for column in range(1, column_count):
            cells = [row[column] for row in table]
            sys.stdout.write(f"  column {column}: {cells}\n")
        sys.stdout.write("\n")


def column_of(tables: list[list[list[str]]], heading: str) -> dict[str, str]:
    """Return the cells of the column with the given heading, keyed by their row label."""
    for table in tables:
        if table and heading in table[0]:
            column = table[0].index(heading)
            return {row[0]: row[column] for row in table[1:]}
    raise ValueError(heading)


def print_comparison(title: str, page_column: dict[str, str], paper: tuple[str, ...]) -> None:
    """Print the coefficients of a column of the page beside those of the paper."""
    sys.stdout.write(f"{title}\n  coeff.  page           paper          equal as numbers\n")
    for name, paper_value in zip(COEFFICIENT_NAMES, paper, strict=True):
        page_value = page_column[name]
        is_equal = float(page_value) == float(paper_value)
        sys.stdout.write(f"  {name}       {page_value:13s}  {paper_value:13s}  {is_equal}\n")
    others = {label: cell for label, cell in page_column.items() if label not in COEFFICIENT_NAMES}
    sys.stdout.write(f"  other rows of the page: {others}\n\n")


def print_references() -> None:
    """Print the entry "Copper OFHC" of the page of references, one line for each line."""
    references = REFERENCES_PATH.read_bytes().decode("utf-8")
    start = references.index(REFERENCES_ANCHOR)
    end = references.index("<h2>", start)
    reader = TableReader()
    reader.feed(references[references.rindex("<h2>", 0, start) : end])
    sys.stdout.write(
        f"\npage of references: anchor '{LINKED_ANCHOR}', to which the copper page links, is "
        f"there: {LINKED_ANCHOR in references}; entry with the anchor 'ofhccopper':\n"
    )
    for line in reader.loose_text:
        sys.stdout.write(f"  {line}\n")


def main() -> None:
    """Print the tables of the page and compare two columns with the paper of 2000."""
    page_bytes = PAGE_PATH.read_bytes()
    print_hashes(page_bytes)
    reader = TableReader()
    reader.feed(page_bytes.decode("utf-8"))
    print_tables(reader.tables)
    print_comparison(
        "Specific heat: page against Table 2 of Marquardt et al. (2000)",
        column_of(reader.tables, "Specific Heat"),
        PAPER_SPECIFIC_HEAT,
    )
    print_comparison(
        "Thermal conductivity, RRR = 100: page against Eq. (2) of Marquardt et al. (2000)",
        column_of(reader.tables, "Thermal Conductivity RRR = 100"),
        PAPER_CONDUCTIVITY,
    )
    cell_text = [cell for table in reader.tables for row in table for cell in row]
    all_text = " ".join(reader.loose_text + cell_text).lower()
    sys.stdout.write(f"text outside the tables: {reader.loose_text}\n\n")
    for word in ("revised", "density", "resistiv", "plot"):
        sys.stdout.write(f"'{word}' occurs in the text of the page: {word in all_text}\n")
    print_references()


if __name__ == "__main__":
    main()
