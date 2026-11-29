"""Check that every ``assert_allclose`` of the tests states its relative tolerance.

``numpy.testing.assert_allclose`` has a default ``rtol`` of 1e-7, which a call that
gives ``atol`` alone still applies to every expected value that is not zero. A test
must therefore say which relative tolerance it means. The one exception is a
comparison with zero, written as a literal zero or as an array of zeros, where a
relative tolerance has no meaning and ``atol`` is the tolerance. This check is the
``explicit-tolerance`` hook of ``.pre-commit-config.yaml`` and runs from the root of
the repository.
"""

import ast
import sys
from pathlib import Path

TESTS_DIRECTORY = Path("tests")
ZERO_ARRAY_FUNCTIONS = ("zeros", "zeros_like")


def called_name(call: ast.Call) -> str:
    """Give the name of the function that a call calls, without its module.

    Parameters
    ----------
    call : ast.Call
        The call.

    Returns
    -------
    str
        ``f`` for ``f(...)`` and for ``module.f(...)``, and an empty string otherwise.
    """
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def is_zero(expected: ast.expr | None) -> bool:
    """Say whether an expected value is written as zero.

    Parameters
    ----------
    expected : ast.expr or None
        The second argument of an ``assert_allclose`` call, if it has one.

    Returns
    -------
    bool
        True for the literals ``0`` and ``0.0`` and for a call of ``zeros`` or
        ``zeros_like``.
    """
    if isinstance(expected, ast.Constant):
        return isinstance(expected.value, int | float) and expected.value == 0
    return isinstance(expected, ast.Call) and called_name(expected) in ZERO_ARRAY_FUNCTIONS


def calls_without_tolerance(test_source: str) -> list[int]:
    """Find the ``assert_allclose`` calls of a test file that state no relative tolerance.

    Parameters
    ----------
    test_source : str
        The source of one test file.

    Returns
    -------
    list[int]
        The line of each call that gives no ``rtol``, unless it compares with zero and
        gives ``atol``.
    """
    lines = []
    for node in ast.walk(ast.parse(test_source)):
        if not isinstance(node, ast.Call) or called_name(node) != "assert_allclose":
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        if "rtol" in keywords:
            continue
        expected = node.args[1] if len(node.args) > 1 else keywords.get("desired")
        if not ("atol" in keywords and is_zero(expected)):
            lines.append(node.lineno)
    return sorted(lines)


def main() -> int:
    """Check every test file and report the calls that state no relative tolerance.

    Returns
    -------
    int
        0 if every call states its tolerance, and 1 otherwise.
    """
    failures = [
        f"{path}:{line}: assert_allclose without rtol"
        for path in sorted(TESTS_DIRECTORY.glob("*.py"))
        for line in calls_without_tolerance(path.read_text())
    ]
    if failures:
        sys.stderr.write("\n".join(failures) + "\n")
        sys.stderr.write(
            "Give rtol. Give atol alone only where the expected value is a literal zero or"
            " an array of zeros.\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
