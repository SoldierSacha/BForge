"""Check that the parameters of public functions are names of ``docs/quantities.md``.

A model's parameter names connect it to the other models of an assembly, so a
quantity must have one name everywhere. This check reads the names from the tables of
``docs/quantities.md`` and reports every parameter of a function that ``bforge``
exports whose name is not among them. It is the ``quantity-names`` hook of
``.pre-commit-config.yaml`` and runs from the root of the repository.
"""

import ast
import re
import sys
from pathlib import Path

NAMES_FILE = Path("docs/quantities.md")
PACKAGE_DIRECTORY = Path("src/bforge")
REFERENCE_PREFIX = "reference_"


def listed_names(names_text: str) -> set[str]:
    """Collect the names in the second column of every table of a Markdown text.

    Parameters
    ----------
    names_text : str
        The text of ``docs/quantities.md``.

    Returns
    -------
    set[str]
        Every identifier in backticks in the second column of a table row.
    """
    names: set[str] = set()
    for line in names_text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) > 1:
            names.update(re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", cells[1]))
    return names


def exported_names(init_source: str) -> set[str]:
    """Read the names that a package lists in ``__all__``.

    Parameters
    ----------
    init_source : str
        The source of the ``__init__.py`` of the package.

    Returns
    -------
    set[str]
        The strings of its ``__all__`` list, or no names if it has none.
    """
    for node in ast.parse(init_source).body:
        is_all = isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        )
        if is_all and isinstance(node.value, ast.List | ast.Tuple):
            return {
                element.value
                for element in node.value.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            }
    return set()


def is_listed(parameter: str, names: set[str]) -> bool:
    """Say whether a parameter name is a listed name, with or without ``reference_``.

    Parameters
    ----------
    parameter : str
        The name of a parameter.
    names : set[str]
        The listed names.

    Returns
    -------
    bool
        True if the name is listed, or is ``reference_`` in front of a listed name.
    """
    return parameter in names or (
        parameter.startswith(REFERENCE_PREFIX) and parameter[len(REFERENCE_PREFIX) :] in names
    )


def unlisted_parameters(
    module_source: str, exported: set[str], names: set[str]
) -> list[tuple[int, str, str]]:
    """Find the parameters of exported functions of a module that are not listed.

    Parameters
    ----------
    module_source : str
        The source of one module of the package.
    exported : set[str]
        The names that the package exports.
    names : set[str]
        The listed names.

    Returns
    -------
    list[tuple[int, str, str]]
        The line, the function and the parameter of each parameter that is not listed.
    """
    unlisted = []
    for node in ast.parse(module_source).body:
        if not isinstance(node, ast.FunctionDef) or node.name not in exported:
            continue
        arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        unlisted.extend(
            (argument.lineno, node.name, argument.arg)
            for argument in arguments
            if not is_listed(argument.arg, names)
        )
    return unlisted


def main() -> int:
    """Check every module of the package and report what is not listed.

    Returns
    -------
    int
        0 if every parameter is listed, and 1 otherwise.
    """
    names = listed_names(NAMES_FILE.read_text())
    exported = exported_names((PACKAGE_DIRECTORY / "__init__.py").read_text())
    failures = [
        f"{path}:{line}: parameter `{parameter}` of `{function}` is not in {NAMES_FILE}"
        for path in sorted(PACKAGE_DIRECTORY.glob("*.py"))
        for line, function, parameter in unlisted_parameters(path.read_text(), exported, names)
    ]
    if failures:
        sys.stderr.write("\n".join(failures) + "\n")
        sys.stderr.write(
            f"Use the name that {NAMES_FILE} has for the quantity, or add a row for a new one.\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
