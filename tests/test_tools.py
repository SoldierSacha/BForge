"""Tests of the checks in ``tools/``.

Two of them run as pre-commit hooks. A check that cannot fail protects nothing, so each
one is shown a sample that breaks its rule and a sample that keeps it, and is then run on
the repository itself. The third checks the parts in which GitHub runs the tests, and is
shown parts that hold every test once and parts that do not. No physics is involved, so
none of the invariants CLAUDE.md lists applies.
"""

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

import pytest

REPOSITORY = Path(__file__).resolve().parent.parent


def load_tool(name: str) -> ModuleType:
    """Import one script of ``tools/``, which is not a package, by its file name."""
    specification = importlib.util.spec_from_file_location(
        name, REPOSITORY / "tools" / f"{name}.py"
    )
    assert specification is not None
    assert specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


quantity_names = load_tool("check_quantity_names")
tolerances = load_tool("check_tolerances")
test_parts = load_tool("check_test_parts")

NAMES_TEXT = """
# Names

Text with a `stray_name` outside a table.

| Quantity | Name in code | Units |
|---|---|---|
| Coil current | `coil_current` | A |
| Two radii | `major_radius`, `minor_radius` | m |
| Described with a `word_in_the_first_column` | `step_length` | m |
"""

MODULE_SOURCE = """
def public_function(coil_current, reference_major_radius, *, step_length=1.0):
    return coil_current


def other_public_function(coil_current, mystery_number):
    return mystery_number


def _private_function(anything_at_all):
    return anything_at_all


def not_exported(anything_at_all):
    return anything_at_all
"""


def test_names_are_read_from_the_second_column_of_table_rows_only() -> None:
    assert quantity_names.listed_names(NAMES_TEXT) == {
        "coil_current",
        "major_radius",
        "minor_radius",
        "step_length",
    }


def test_exported_names_are_those_of_the_all_list() -> None:
    init_source = 'from package.module import first, second\n\n__all__ = ["first", "second"]\n'

    assert quantity_names.exported_names(init_source) == {"first", "second"}
    assert quantity_names.exported_names("import os\n") == set()


def test_a_parameter_that_is_not_listed_is_reported_with_its_function() -> None:
    names = quantity_names.listed_names(NAMES_TEXT)
    exported = {"public_function", "other_public_function"}
    unlisted = quantity_names.unlisted_parameters(MODULE_SOURCE, exported, names)

    assert [(function, parameter) for _, function, parameter in unlisted] == [
        ("other_public_function", "mystery_number")
    ]


def test_reference_in_front_of_a_listed_name_is_accepted() -> None:
    names = {"major_radius"}

    assert quantity_names.is_listed("reference_major_radius", names)
    assert not quantity_names.is_listed("reference_minor_radius", names)
    assert not quantity_names.is_listed("reference_", names)


@pytest.mark.parametrize(
    "call",
    [
        "assert_allclose(result, 1.5)",
        "assert_allclose(result, 1.5, atol=1e-9)",
        "assert_allclose(result, [0.0, 1.0, 0.0], atol=1e-14)",
        "np.testing.assert_allclose(result, expected, atol=1e-9)",
    ],
)
def test_a_comparison_without_a_relative_tolerance_is_reported(call: str) -> None:
    assert tolerances.calls_without_tolerance(f"\n{call}\n") == [2]


@pytest.mark.parametrize(
    "call",
    [
        "assert_allclose(result, 1.5, rtol=1e-12)",
        "assert_allclose(result, expected, rtol=0.0, atol=1e-9)",
        "assert_allclose(result, 0.0, atol=1e-9)",
        "assert_allclose(result, 0, atol=1e-9)",
        "assert_allclose(result, np.zeros(3), atol=1e-9)",
        "assert_allclose(result, jnp.zeros_like(result), atol=1e-9)",
        "assert_allclose(actual=result, desired=0.0, atol=1e-9)",
        "some_other_function(result, 1.5)",
    ],
)
def test_a_comparison_that_states_its_tolerance_is_accepted(call: str) -> None:
    assert tolerances.calls_without_tolerance(f"\n{call}\n") == []


def test_a_comparison_with_zero_still_needs_a_tolerance() -> None:
    assert tolerances.calls_without_tolerance("assert_allclose(result, 0.0)\n") == [1]


@pytest.mark.parametrize("tool", [quantity_names, tolerances])
def test_the_repository_passes_its_own_checks(
    tool: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPOSITORY)

    assert tool.main() == 0


def test_parts_that_hold_every_test_once_have_no_fault() -> None:
    whole = ["a.py::one", "a.py::two", "b.py::three"]

    assert test_parts.faults(whole, [["a.py::one", "a.py::two"], ["b.py::three"]]) == []


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        ([["a.py::one"], ["b.py::three"]], ["in no part: a.py::two"]),
        ([["a.py::one", "a.py::two"], ["a.py::two", "b.py::three"]], ["in 2 parts: a.py::two"]),
        (
            [["a.py::one", "a.py::two", "b.py::three"], ["c.py::four"]],
            ["in a part alone: c.py::four"],
        ),
    ],
)
def test_a_test_in_no_part_in_two_or_in_a_part_alone_is_a_fault(
    parts: list[list[str]], expected: list[str]
) -> None:
    whole = ["a.py::one", "a.py::two", "b.py::three"]

    assert test_parts.faults(whole, parts) == expected


def test_a_collection_that_pytest_refuses_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Passed over, a part that pytest refuses would count as a part without tests.
    monkeypatch.chdir(tmp_path)

    with pytest.raises(RuntimeError, match="no-such-option"):
        test_parts.collected(["--no-such-option"])


LOSING_CONFTEST = """
def pytest_addoption(parser):
    parser.addoption("--part")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--part") is not None:
        del items[1:]
"""


@pytest.mark.parametrize(("holds_every_test", "expected_status"), [(True, 0), (False, 1)])
def test_parts_are_checked_by_collecting_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    holds_every_test: bool,
    expected_status: int,
) -> None:
    # Three files of two tests each, with the ``conftest.py`` of the repository, whose
    # parts hold every test once, or with one that leaves each part the first test alone:
    # that test is then in both parts, and the five others in none.
    for name in ("first", "second", "third"):
        (tmp_path / f"test_{name}.py").write_text(
            "def test_one():\n    pass\n\n\ndef test_two():\n    pass\n"
        )
    if holds_every_test:
        shutil.copy(REPOSITORY / "conftest.py", tmp_path / "conftest.py")
    else:
        (tmp_path / "conftest.py").write_text(LOSING_CONFTEST)
    monkeypatch.chdir(tmp_path)

    status = test_parts.main([2])

    assert status == expected_status
    printed = capsys.readouterr().out
    if holds_every_test:
        assert printed == "2 parts: 4 + 2 of 6 tests\n"
    else:
        assert printed.startswith("2 parts: 1 + 1 of 6 tests\n")
        assert printed.count("in no part: ") == 5
        assert "in 2 parts: test_first.py::test_one\n" in printed
