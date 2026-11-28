"""Tests that the notebooks in ``examples/`` run.

A notebook is not a physics function, so the field invariants CLAUDE.md lists do not
apply. What must hold is that every cell executes against the current library: a
notebook states its own checks as assertions in its cells, and a failing assertion
fails the execution.
"""

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.mark.parametrize(
    "notebook_path", sorted(EXAMPLES.glob("*.ipynb")), ids=lambda path: path.name
)
def test_notebook_executes(notebook_path: Path) -> None:
    # `jupyter execute` is the command of nbclient. It runs every cell in a fresh
    # kernel, stops at the first error and does not write the notebook back.
    execution = subprocess.run(
        [sys.executable, "-m", "jupyter", "execute", "--timeout=600", str(notebook_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert execution.returncode == 0, execution.stderr


def test_examples_holds_the_sensitivity_notebook() -> None:
    # Guards the parametrization above against an empty directory.
    assert (EXAMPLES / "net_electric_power_sensitivities.ipynb").is_file()
