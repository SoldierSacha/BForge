"""Keep the programs that JAX compiles between runs of the tests.

Much of the time of a run of the tests goes into compiling. JAX can write a compiled
program into a folder and read it back in a later run, which this file turns on for a
run of pytest on a developer's machine:

- The programs are kept in one store for every checkout of the repository on the
  machine, outside the repository: ``$BFORGE_COMPILED_PROGRAMS`` if that is set, and
  otherwise ``bforge/compiled-programs`` under ``$XDG_CACHE_HOME`` or ``~/.cache``.
  Setting the variable to nothing turns the store off.
- Where ``CI`` is set, as on GitHub, there is a store only if the variable names one.
  A program is compiled for the processor that it is compiled on, and the machines
  there may differ in theirs, so nothing is kept from one job to another: a job names
  a folder of its own, which is gone with the job. Within a job the store still saves
  the programs that the tests ask for more than once.
- Programs of another JAX, another Python or another processor are kept apart, in a
  shelf of the store for each. Linux describes its processor in a file. macOS does
  not, and a shelf there is for the architecture alone: a store that is copied to a
  Mac with an older processor may hold programs that it cannot run, and has to be
  deleted there.
- Two runs never share a folder. JAX writes a program in place, and a run that read
  one that another run had half written would warn, which pytest takes as an error.
  Each run has a folder of its own, filled at its start with links to the programs
  of its shelf, and moves the programs that it has compiled onto the shelf when it
  ends, one by one. A run that was interrupted moves nothing, because a program of
  its own may be half written. The folder of a run that was killed is removed by a
  later run.
- The store does not grow without end. A program is removed `_KEPT_SECONDS` after
  it was written, and the oldest ones are removed where the store holds more than
  `_STORE_BYTES`. A program that was still in use is then compiled again.

Deleting the store is always safe.

The file also adds the option ``--part K/N``, which runs the K-th of N parts of the
tests. GitHub runs the tests of one Python in several jobs side by side with it. A part
is made of whole files, so that the tests of a file compile the programs that they share
in one of those jobs alone, and the files are dealt out so that the parts take about the
same time. Every test is in exactly one part: `tools/check_test_parts.py` collects the
parts and says so.
"""

import argparse
import contextlib
import hashlib
import importlib.metadata
import os
import platform
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import jax
import pytest

# Environment variable that names the store, or turns it off when it is empty.
_STORE_VARIABLE = "BFORGE_COMPILED_PROGRAMS"
# Suffix of the files that JAX writes, one for each compiled program.
_PROGRAM_SUFFIX = "-cache"
# How long a program is kept after it was written, in s: 30 days.
_KEPT_SECONDS = 30 * 24 * 3600.0
# Largest size of the programs of the store, in bytes.
_STORE_BYTES = 4 * 1024**3
# Age beyond which the folder of a run is taken for that of a killed run, in s.
_ABANDONED_SECONDS = 24 * 3600.0
# Where Linux describes the processor. Other systems have no such file.
_PROCESSOR_FILE = Path("/proc/cpuinfo")
# Exit statuses of pytest after which every program of the run is whole: all tests
# passed, some failed, or none was collected.
_FINISHED = (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED, pytest.ExitCode.NO_TESTS_COLLECTED)
# Seconds that the tests of a file took in one run on a Mac, without the store, for the
# files that took longest. The parts are dealt out by these weights, and a wrong weight
# costs balance alone. `pytest --durations=0 --durations-min=0.2` gives the times to
# sum by file.
_FILE_SECONDS: Mapping[str, float] = {
    "tests/test_edge_derivatives.py": 398.0,
    "tests/test_clearance.py": 318.0,
    "tests/test_fidelity.py": 249.0,
    "tests/test_coils.py": 202.0,
    "tests/test_active_set.py": 98.0,
    "tests/test_validation_scripts.py": 88.0,
    "tests/test_winding_pack.py": 55.0,
    "tests/test_axis.py": 54.0,
    "tests/test_coil_set.py": 52.0,
    "tests/test_examples.py": 46.0,
    "tests/test_quench.py": 43.0,
    "tests/test_deviation.py": 38.0,
    "tests/test_bend_radius.py": 21.0,
    "tests/test_coil_force.py": 19.0,
    "tests/test_tape.py": 17.0,
    "tests/test_curve.py": 17.0,
    "tests/test_surface.py": 16.0,
    "tests/test_optimization.py": 16.0,
    "tests/test_inductance.py": 15.0,
    "tests/test_field_line.py": 14.0,
}
# Weight of a file that is not listed, in s.
_OTHER_FILE_SECONDS = 3.0
_RUN_FOLDER = pytest.StashKey[Path]()
_RUN_IS_WHOLE = pytest.StashKey[bool]()
# `jax.config.update` has no type annotations, so its signature is stated here.
_update_jax_config: Callable[[str, str | float], None] = jax.config.update


def store_folder(environment: Mapping[str, str], home: Path) -> Path | None:
    """Folder that keeps the compiled programs of every checkout on this machine.

    Parameters
    ----------
    environment : Mapping[str, str]
        The environment variables.
    home : Path
        The home folder of the user.

    Returns
    -------
    Path or None
        The store, or ``None`` where no program is kept: the variable of the store
        is set to nothing, or it is not set and ``CI`` is.
    """
    store = environment.get(_STORE_VARIABLE)
    if store is not None:
        return Path(store) if store else None
    if environment.get("CI"):
        return None
    cache = environment.get("XDG_CACHE_HOME") or str(home / ".cache")
    return Path(cache) / "bforge" / "compiled-programs"


def shelf_name(processor: str) -> str:
    """Name of the shelf for the programs of this JAX, this Python and one processor.

    A program is machine code, and JAX gives the same name to a program whatever the
    processor. Python 3.14 also compresses a program in another way than 3.12 does.

    Parameters
    ----------
    processor : str
        What the system says of its processor: the model and what it can do. Empty
        where the system does not say.

    Returns
    -------
    str
        The name, which differs where one of these differs.
    """
    processor_digest = hashlib.sha256(processor.encode()).hexdigest()[:12]
    return "-".join(
        [
            f"jax-{importlib.metadata.version('jax')}",
            f"jaxlib-{importlib.metadata.version('jaxlib')}",
            f"python-{sys.version_info.major}.{sys.version_info.minor}",
            platform.machine(),
            processor_digest,
        ]
    )


def processor_description(processor_file: Path) -> str:
    """Read what the system says of its processor.

    Parameters
    ----------
    processor_file : Path
        The file in which Linux describes each core.

    Returns
    -------
    str
        The lines of the file that name the model and list what a core can do, each
        once. Empty where there is no such file, as on macOS.
    """
    try:
        lines = processor_file.read_text().splitlines()
    except OSError:
        return ""
    return "\n".join(
        sorted({line for line in lines if line.startswith(("model name", "flags", "Features"))})
    )


def remove_old_programs(store: Path, now: float) -> None:
    """Remove the programs that are too old, and the oldest beyond the size of the store.

    Parameters
    ----------
    store : Path
        The store, with the programs of each shelf in its folder ``programs``.
    now : float
        The time, in s since the epoch.
    """
    programs = []
    for program in store.glob(f"*/programs/*{_PROGRAM_SUFFIX}"):
        # Another run may remove a program between the listing and this line.
        with contextlib.suppress(FileNotFoundError):
            status = program.stat()
            programs.append((status.st_mtime, status.st_size, program))
    programs.sort(reverse=True)
    kept_bytes = 0
    for written, size, program in programs:
        kept_bytes += size
        if now - written > _KEPT_SECONDS or kept_bytes > _STORE_BYTES:
            program.unlink(missing_ok=True)


def remove_abandoned_runs(store: Path, now: float) -> None:
    """Remove the folders that killed runs have left in the store.

    Parameters
    ----------
    store : Path
        The store, with a folder for each run in the folder ``runs`` of its shelf.
    now : float
        The time, in s since the epoch.
    """
    for run in store.glob("*/runs/*"):
        with contextlib.suppress(FileNotFoundError):
            if now - run.stat().st_mtime > _ABANDONED_SECONDS:
                shutil.rmtree(run, ignore_errors=True)


def open_run(shelf: Path, now: float) -> Path:
    """Make the folder of a run, with a link to every program of its shelf.

    Parameters
    ----------
    shelf : Path
        The shelf, a folder of the store.
    now : float
        The time, in s since the epoch.

    Returns
    -------
    Path
        The folder for JAX to read and write the programs of this run in.
    """
    (shelf / "programs").mkdir(parents=True, exist_ok=True)
    (shelf / "runs").mkdir(exist_ok=True)
    remove_abandoned_runs(shelf.parent, now)
    remove_old_programs(shelf.parent, now)
    run = Path(tempfile.mkdtemp(dir=shelf / "runs"))
    for program in (shelf / "programs").glob(f"*{_PROGRAM_SUFFIX}"):
        # Another run may remove a program between the listing and this line.
        with contextlib.suppress(FileNotFoundError):
            os.link(program, run / program.name)
    return run


def close_run(run: Path, keep: bool) -> None:
    """Move the programs that a run has compiled onto its shelf, and remove its folder.

    Parameters
    ----------
    run : Path
        The folder of the run, as `open_run` returned it.
    keep : bool
        Whether every program of the run is whole. Where it is not, none is moved.
    """
    if keep:
        for program in run.glob(f"*{_PROGRAM_SUFFIX}"):
            kept = run.parent.parent / "programs" / program.name
            if not kept.exists():
                # A rename puts the whole program in place at once, so that no other
                # run can link to a part of it.
                program.replace(kept)
    shutil.rmtree(run, ignore_errors=True)


def part_and_count(text: str) -> tuple[int, int]:
    """Read which part of the tests a run is to take, and of how many.

    Parameters
    ----------
    text : str
        The part and the number of parts, as ``"2/3"`` for the second of three.

    Returns
    -------
    tuple[int, int]
        The part, counted from 1, and the number of parts.

    Raises
    ------
    argparse.ArgumentTypeError
        If `text` is not two whole numbers with a stroke between them, or the part is
        not one of the parts.
    """
    try:
        part, count = (int(number) for number in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a part as 2/3") from None
    if not 1 <= part <= count:
        raise argparse.ArgumentTypeError(f"{text!r} names a part that is not one of {count}")
    return part, count


def parts_of_files(files: Iterable[str], part_count: int) -> dict[str, int]:
    """Deal the files of the tests out to parts that take about the same time.

    The files are taken from the one that takes longest down, by `_FILE_SECONDS`, and
    files of one weight by their names. Each goes to the part that is lightest so far,
    and of several such to the first.

    Parameters
    ----------
    files : Iterable[str]
        The files, each as the tests of it are named: ``tests/test_curve.py``. A file
        may be given more than once.
    part_count : int
        The number of parts.

    Returns
    -------
    dict[str, int]
        The part of each file, counted from 1.
    """
    seconds = [0.0] * part_count
    parts = {}
    for file in sorted(set(files), key=lambda file: (-_file_seconds(file), file)):
        lightest = seconds.index(min(seconds))
        parts[file] = lightest + 1
        seconds[lightest] += _file_seconds(file)
    return parts


def _file_seconds(file: str) -> float:
    """Return the weight of a file, in s."""
    return _FILE_SECONDS.get(file, _OTHER_FILE_SECONDS)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option that runs one part of the tests.

    Parameters
    ----------
    parser : pytest.Parser
        The parser of the options of pytest.
    """
    parser.addoption(
        "--part",
        type=part_and_count,
        default=None,
        metavar="K/N",
        help="run the K-th of N parts of the tests, each part of whole files",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Leave the tests of the part that was asked for, and deselect the others.

    Parameters
    ----------
    config : pytest.Config
        The configuration of the run.
    items : list[pytest.Item]
        The tests that were collected. Those of the other parts are taken out of it.
    """
    chosen = config.getoption("--part")
    if chosen is None:
        return
    part, part_count = chosen
    files = [item.nodeid.split("::", maxsplit=1)[0] for item in items]
    parts = parts_of_files(files, part_count)
    selected: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item, file in zip(items, files, strict=True):
        if parts[file] == part:
            selected.append(item)
        else:
            deselected.append(item)
    config.hook.pytest_deselected(items=deselected)
    items[:] = selected


def pytest_configure(config: pytest.Config) -> None:
    """Point JAX at the folder of this run, where the programs are kept.

    Parameters
    ----------
    config : pytest.Config
        The configuration of the run.
    """
    store = store_folder(os.environ, Path.home())
    if store is None:
        return
    try:
        run = open_run(store / shelf_name(processor_description(_PROCESSOR_FILE)), time.time())
    except OSError:
        # A store that cannot be written, as in a sandbox: the run compiles everything.
        return
    config.stash[_RUN_FOLDER] = run
    _update_jax_config("jax_compilation_cache_dir", str(run))
    # JAX keeps a program only above a compile time and a size. Both limits are zero
    # here, because most programs of the tests are small and compile in less than 1 s.
    _update_jax_config("jax_persistent_cache_min_compile_time_secs", 0.0)
    _update_jax_config("jax_persistent_cache_min_entry_size_bytes", 0)


def pytest_report_header(config: pytest.Config) -> str:
    """Say in the header of the run where the compiled programs are kept.

    Parameters
    ----------
    config : pytest.Config
        The configuration of the run.

    Returns
    -------
    str
        The line of the header.
    """
    run = config.stash.get(_RUN_FOLDER, None)
    if run is None:
        return "compiled programs: not kept"
    return f"compiled programs: kept in {run.parent.parent.parent}"


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Note whether the run ended in a way that leaves every program of it whole.

    Parameters
    ----------
    session : pytest.Session
        The run.
    exitstatus : int
        The exit status of the run.
    """
    session.config.stash[_RUN_IS_WHOLE] = exitstatus in _FINISHED


def pytest_unconfigure(config: pytest.Config) -> None:
    """Move the programs of this run onto its shelf, and remove its folder.

    Parameters
    ----------
    config : pytest.Config
        The configuration of the run.
    """
    run = config.stash.get(_RUN_FOLDER, None)
    if run is not None:
        close_run(run, config.stash.get(_RUN_IS_WHOLE, False))
