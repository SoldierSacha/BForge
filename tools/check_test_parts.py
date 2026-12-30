"""Check that the parts of the tests hold every test exactly once.

    uv run python tools/check_test_parts.py 2 3

GitHub runs the tests of one Python in several jobs side by side, each with the option
``--part K/N`` of ``conftest.py``. This script collects the tests once without the
option and once for each part, for every number of parts that it is given, and fails if
a test is in no part, in two, or in a part alone. It fails too if it is given no number
of parts or finds no test, so that it cannot pass without having checked anything.
"""

import os
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence

# Exit statuses of pytest after which its list of tests is whole: it collected tests, or
# it found none, as for a part without a file.
COLLECTED = (0, 5)


def collected(arguments: Sequence[str]) -> list[str]:
    """Collect the tests with pytest and return their names.

    Parameters
    ----------
    arguments : Sequence[str]
        Further arguments for pytest.

    Returns
    -------
    list[str]
        The name of each test that pytest would run, as ``tests/test_curve.py::test_circle``.

    Raises
    ------
    RuntimeError
        If pytest fails for another reason than that it found no test.
    """
    # The tests compile programs where they are imported, so a collection would read and
    # fill the store of compiled programs: it is turned off here, for a check that
    # leaves nothing behind. Options that the caller has set for pytest are left out,
    # since a second ``-q`` makes pytest list numbers of tests in place of their names.
    environment = {name: value for name, value in os.environ.items() if name != "PYTEST_ADDOPTS"}
    environment["BFORGE_COMPILED_PROGRAMS"] = ""
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--no-cov", *arguments],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode not in COLLECTED:
        raise RuntimeError(run.stdout + run.stderr)
    return [line for line in run.stdout.splitlines() if "::" in line]


def faults(whole: Sequence[str], parts: Sequence[Sequence[str]]) -> list[str]:
    """Say what keeps the parts from holding every test exactly once.

    Parameters
    ----------
    whole : Sequence[str]
        The names of all tests.
    parts : Sequence[Sequence[str]]
        The names of the tests of each part.

    Returns
    -------
    list[str]
        One line for each test that is in no part, in more than one, or in a part and
        not among all tests. Empty if every test is in exactly one part.
    """
    times = Counter(name for part in parts for name in part)
    lines = [f"in no part: {name}" for name in whole if name not in times]
    lines += [f"in {count} parts: {name}" for name, count in times.items() if count > 1]
    known = set(whole)
    lines += [f"in a part alone: {name}" for name in times if name not in known]
    return lines


def main(part_counts: Sequence[int]) -> int:
    """Check the parts for each number of parts, and print what was found.

    Parameters
    ----------
    part_counts : Sequence[int]
        The numbers of parts to check.

    Returns
    -------
    int
        0 if every test is in exactly one part for each number of parts, and 1 if not,
        or if there is no number of parts or no test.
    """
    whole = collected([])
    if not part_counts or not whole:
        sys.stdout.write(
            f"nothing checked: {len(part_counts)} numbers of parts, {len(whole)} tests\n"
        )
        return 1
    status = 0
    for part_count in part_counts:
        parts = [collected(["--part", f"{part}/{part_count}"]) for part in range(1, part_count + 1)]
        found = faults(whole, parts)
        sizes = " + ".join(str(len(part)) for part in parts)
        sys.stdout.write(f"{part_count} parts: {sizes} of {len(whole)} tests\n")
        for line in found:
            sys.stdout.write(f"  {line}\n")
        if found:
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main([int(argument) for argument in sys.argv[1:]]))
