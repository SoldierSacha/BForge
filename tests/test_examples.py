"""Tests that the notebooks in ``examples/`` run, and show what is committed.

A notebook is not a physics function, so the field invariants CLAUDE.md lists do not
apply. Two things must hold. Every cell executes against the current library: a
notebook states its own checks as assertions in its cells, and a failing assertion
fails the execution. And the run shows the tables that the committed notebook shows:
the text of a notebook is about its committed tables, and a change of the library
could otherwise leave both wrong while every cell still runs.
"""

import difflib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"
MARKDOWN_OBJECT = "<IPython.core.display.Markdown object>"


def shown_text(cell: dict[str, Any]) -> str:
    """Give the text that a code cell shows: what it prints, and each table it returns.

    A table is the Markdown of a result, or its plain text where it has no Markdown. A
    picture is left out, with the plain text that stands for it, because its bytes
    depend on the versions of the libraries that draw it. What a cell writes to the
    standard error is left out too: a warning of one version of Python is no table.
    The texts are joined as they stand, so that it does not matter in how many pieces
    a run hands over what a cell prints.
    """
    shown = []
    for output in cell["outputs"]:
        if output["output_type"] == "stream":
            if output["name"] == "stdout":
                shown.append("".join(output["text"]))
            continue
        representations = output.get("data", {})
        if any(kind.startswith("image/") for kind in representations):
            continue
        table = representations.get("text/markdown", representations.get("text/plain", ""))
        shown.append("".join(table))
    return "".join(shown)


def differing_cells(committed: dict[str, Any], executed: dict[str, Any]) -> list[str]:
    """Describe each code cell that shows one text in a notebook and another in its run.

    A description names the cell by its place among the cells of the file, counted from
    0, and by the first line of its code, and has the lines that differ.
    """
    differences = []
    cells = zip(committed["cells"], executed["cells"], strict=True)
    for place, (committed_cell, executed_cell) in enumerate(cells):
        if committed_cell["cell_type"] != "code":
            continue
        committed_text = shown_text(committed_cell)
        executed_text = shown_text(executed_cell)
        if committed_text != executed_text:
            first_line = "".join(committed_cell["source"]).splitlines()[0]
            changed_lines = difflib.unified_diff(
                committed_text.splitlines(),
                executed_text.splitlines(),
                "committed",
                "this run",
                lineterm="",
            )
            differences.append(
                f"Cell {place}, counted from 0, which begins `{first_line}`:\n"
                + "\n".join(changed_lines)
            )
    return differences


def markdown_cell(source: str) -> dict[str, Any]:
    """Make a cell of text, as a notebook file holds it."""
    return {"cell_type": "markdown", "source": source}


def code_cell(source: str, *outputs: dict[str, Any]) -> dict[str, Any]:
    """Make a code cell with its outputs, as a notebook file holds it."""
    return {"cell_type": "code", "source": source, "outputs": list(outputs)}


def table_output(markdown: str | list[str]) -> dict[str, Any]:
    """Make the output of a cell that returns a table of Markdown."""
    return {
        "output_type": "execute_result",
        "data": {"text/markdown": markdown, "text/plain": MARKDOWN_OBJECT},
    }


def printed_output(text: str, stream: str = "stdout") -> dict[str, Any]:
    """Make the output of a cell that prints to one of the two standard streams."""
    return {"output_type": "stream", "name": stream, "text": text}


def picture_output(encoded_picture: str, plain_text: str) -> dict[str, Any]:
    """Make the output of a cell that draws a figure."""
    return {
        "output_type": "display_data",
        "data": {"image/png": encoded_picture, "text/plain": plain_text},
    }


def notebook_of(*cells: dict[str, Any]) -> dict[str, Any]:
    """Make a notebook, as `json.loads` gives it from a file."""
    return {"cells": list(cells)}


@pytest.mark.parametrize(
    "notebook_path", sorted(EXAMPLES.glob("*.ipynb")), ids=lambda path: path.name
)
def test_notebook_executes_and_shows_its_committed_tables(
    notebook_path: Path, tmp_path: Path
) -> None:
    # `jupyter execute` is the command of nbclient. It runs every cell in a fresh
    # kernel and stops at the first error. It joins `--output` to the directory of the
    # notebook, so an absolute path puts the executed copy outside the repository, and
    # the notebook itself is not written back.
    executed_path = tmp_path / notebook_path.name
    execution = subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "execute",
            "--timeout=600",
            f"--output={executed_path}",
            str(notebook_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert execution.returncode == 0, execution.stderr

    differences = differing_cells(
        json.loads(notebook_path.read_text(encoding="utf-8")),
        json.loads(executed_path.read_text(encoding="utf-8")),
    )
    assert not differences, (
        f"{notebook_path.name} no longer shows what is committed. If the library changed "
        "on purpose, run the notebook again with `jupyter execute --inplace`, and read "
        "its text about each table that changed.\n\n" + "\n\n".join(differences)
    )


def test_examples_holds_the_sensitivity_notebook() -> None:
    # Guards the parametrization above against an empty directory.
    assert (EXAMPLES / "net_electric_power_sensitivities.ipynb").is_file()


def test_differing_cells_names_the_cell_whose_table_differs() -> None:
    # The second code cell shows 21.01 m in the committed notebook and 21.02 m in the
    # run. The description has to name that cell and no other, with both lines.
    text = markdown_cell("The smallest plant.")
    unchanged = code_cell("limits = table(...)", table_output("Limit | Value\nbeta | 5%"))
    committed = code_cell(
        "optimum = smallest_plant(limits)\ntable(...)",
        table_output("At the optimum | Value\nmajor radius | 21.01 m"),
    )
    executed = code_cell(
        "optimum = smallest_plant(limits)\ntable(...)",
        table_output("At the optimum | Value\nmajor radius | 21.02 m"),
    )

    differences = differing_cells(
        notebook_of(text, unchanged, committed), notebook_of(text, unchanged, executed)
    )

    assert differences == [
        "Cell 2, counted from 0, which begins `optimum = smallest_plant(limits)`:\n"
        "--- committed\n"
        "+++ this run\n"
        "@@ -1,2 +1,2 @@\n"
        " At the optimum | Value\n"
        "-major radius | 21.01 m\n"
        "+major radius | 21.02 m"
    ]


@pytest.mark.parametrize(
    ("committed_output", "executed_output"),
    [
        (printed_output("21.01 m\n"), printed_output("21.02 m\n")),
        (
            {"output_type": "execute_result", "data": {"text/plain": "21.01"}},
            {"output_type": "execute_result", "data": {"text/plain": "21.02"}},
        ),
    ],
    ids=["printed", "plain result"],
)
def test_differing_cells_reads_what_a_cell_prints_and_returns(
    committed_output: dict[str, Any], executed_output: dict[str, Any]
) -> None:
    committed = notebook_of(code_cell("show()", committed_output))
    executed = notebook_of(code_cell("show()", executed_output))

    (difference,) = differing_cells(committed, executed)

    assert difference.startswith("Cell 0, counted from 0, which begins `show()`:\n")
    assert "21.01" in difference
    assert "21.02" in difference


@pytest.mark.parametrize(
    ("committed_outputs", "executed_outputs"),
    [
        # A file holds a text of several lines as a list of its lines.
        (
            [table_output(["Limit | Value\n", "beta | 5%"])],
            [table_output("Limit | Value\nbeta | 5%")],
        ),
        # The bytes of a picture, and the plain text that stands for it.
        (
            [picture_output("iVBORw0KGgo=", "<Figure size 800x420 with 1 Axes>")],
            [picture_output("iVBORw0KGgp=", "<Figure size 640x480 with 1 Axes>")],
        ),
        # A warning, which goes to the standard error.
        (
            [printed_output("21.01 m\n")],
            [printed_output("21.01 m\n"), printed_output("DeprecationWarning\n", "stderr")],
        ),
        # What a cell prints, handed over in one piece and in two.
        (
            [printed_output("major radius | 21.01 m\nbeta | 5%\n")],
            [printed_output("major radius | 21.01 m\n"), printed_output("beta | 5%\n")],
        ),
    ],
    ids=["lines", "picture", "standard error", "pieces"],
)
def test_differing_cells_passes_what_is_no_other_table(
    committed_outputs: list[dict[str, Any]], executed_outputs: list[dict[str, Any]]
) -> None:
    committed = notebook_of(code_cell("show()", *committed_outputs))
    executed = notebook_of(code_cell("show()", *executed_outputs))

    assert differing_cells(committed, executed) == []


def test_differing_cells_refuses_notebooks_of_different_lengths() -> None:
    # The run of a notebook has the cells of the notebook. Two files that do not are
    # not a notebook and its run, and comparing them cell by cell would say nothing.
    notebook = notebook_of(code_cell("show()", printed_output("21.01 m\n")))

    with pytest.raises(ValueError, match="zip"):
        differing_cells(notebook, notebook_of())
