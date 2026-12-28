"""What a bar of the optimizer keeps between its runs, below ``output/optimizer_kept/``.

``optimizer_left_results.py`` refines every start with the module of a revision and with the
module that is checked out, and judges what became of each result. The results of the
revision do not change from one run to the next, and neither does what the judge finds beside
a result that it has judged before. They are kept here, so that a run judges only what has
changed since the run before it: validation-the-judge-after-issue-101 of
``docs/validation.md`` has what that saves.

What is kept of a start is a record, a dictionary that `json` can write, in a file with the
records of a hundred seeds. The files of a family and a state of the module are in a folder of
their own, named after the module: `folder_of`. A record is used only where it is marked with
the fingerprint of what it was made from (`fingerprint`), which the script that keeps it
checks, so that a record of another problem, or of another state of the judge, is made again
and never read as this one's.
"""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output" / "optimizer_kept"
# The records of this many seeds are in one file.
SEEDS_IN_A_FILE = 100
MODULE = "src/bforge/_active_set.py"
# The scripts that decide what the judge finds beside a point: the two of the bars and
# every script that they take a function from, but for this one and the one that loads the
# module of a revision, which decide nothing of a judgement.
JUDGE_FILES = (
    "optimizer_oracle.py",
    "optimizer_problems.py",
    "optimizer_exact_bound.py",
    "optimizer_degenerate_starts.py",
    "optimizer_turned_results.py",
    "optimizer_left_results.py",
)


def fingerprint(*parts: Any) -> str:
    """Return the SHA-256 of some values, each with its type, its shape and its bytes.

    An array counts with its type and shape, so that two arrays of the same bytes and another
    shape differ. Anything else counts as ``json`` writes it, which is exact for a float.
    """
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            digest.update(f"{part.dtype.str}{part.shape}".encode())
            digest.update(np.ascontiguousarray(part).tobytes())
        else:
            digest.update(json.dumps(part, sort_keys=True).encode())
        digest.update(b"\x00")
    return digest.hexdigest()


def judge_state() -> str:
    """Return the fingerprint of the scripts of the judge as they are checked out."""
    return fingerprint(*[(Path(__file__).parent / name).read_text() for name in JUDGE_FILES])


def folder_of(revision: str, family: str) -> Path:
    """Return the folder of what is kept of a family against the module of a revision.

    It is named after the module itself, by the name that git gives the file at the revision:
    two revisions with the same module share what is kept.
    """
    name = subprocess.run(
        ["git", "rev-parse", f"{revision}:{MODULE}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return OUTPUT / name[:16] / family


def shown(folder: Path) -> str:
    """Return a folder of what is kept as it is named in an output: from ``output`` on."""
    return str(Path(*folder.parts[-4:]))


class Store:
    """The records of the seeds of one folder, read and written a file at a time."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.first = -1
        self.records: dict[str, list[dict[str, Any]]] = {}
        self.read_text = ""

    def _file(self, first: int) -> Path:
        """Return the file of the seeds from ``first`` on."""
        return self.folder / f"{first:08d}.json"

    def open_at(self, seed: int) -> None:
        """Write the file that is open if it changed, and open the file of a seed."""
        first = seed - seed % SEEDS_IN_A_FILE
        if first == self.first:
            return
        self.write()
        self.first = first
        path = self._file(first)
        self.read_text = path.read_text() if path.is_file() else "{}"
        self.records = json.loads(self.read_text)

    def of(self, seed: int) -> list[dict[str, Any]]:
        """Return the records of the starts of a seed, none if nothing is kept of it."""
        self.open_at(seed)
        return self.records.get(str(seed), [])

    def keep(self, seed: int, records: list[dict[str, Any]]) -> None:
        """Take the records of the starts of a seed, for the file that is open."""
        self.open_at(seed)
        self.records[str(seed)] = records

    def write(self) -> None:
        """Write the file that is open, if what it holds has changed since it was read."""
        text = json.dumps(self.records)
        if self.first < 0 or text == self.read_text:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._file(self.first)
        scratch = path.with_suffix(".part")
        scratch.write_text(text)
        scratch.replace(path)
        self.read_text = text
