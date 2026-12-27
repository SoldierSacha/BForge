"""Tests of ``conftest.py``, which keeps the programs that JAX compiles between runs.

No physics is involved, so none of the invariants CLAUDE.md lists applies. The functions
are called on folders of their own, and two runs of pytest in a process each show that a
program which the first run compiled is read by the second.
"""

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest

REPOSITORY = Path(__file__).resolve().parent.parent
DAY = 24 * 3600.0


def load_conftest() -> ModuleType:
    """Import ``conftest.py`` a second time, apart from the copy that this run uses."""
    specification = importlib.util.spec_from_file_location(
        "conftest_under_test", REPOSITORY / "conftest.py"
    )
    assert specification is not None
    assert specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


programs = load_conftest()


def write_program(folder: Path, name: str, content: bytes = b"program", age: float = 0.0) -> Path:
    """Write a file as JAX names a compiled program, last changed `age` seconds ago."""
    program = folder / f"{name}-cache"
    program.write_bytes(content)
    written = time.time() - age
    os.utime(program, (written, written))
    return program


def test_store_is_the_folder_of_the_variable(tmp_path: Path) -> None:
    store = programs.store_folder({"BFORGE_COMPILED_PROGRAMS": str(tmp_path)}, Path("/home"))
    assert store == tmp_path


def test_store_is_in_the_cache_folder_of_the_user_without_the_variable() -> None:
    in_home = programs.store_folder({}, Path("/home/someone"))
    assert in_home == Path("/home/someone/.cache/bforge/compiled-programs")
    elsewhere = programs.store_folder({"XDG_CACHE_HOME": "/caches"}, Path("/home/someone"))
    assert elsewhere == Path("/caches/bforge/compiled-programs")


def test_no_store_on_ci_or_with_an_empty_variable(tmp_path: Path) -> None:
    assert programs.store_folder({"CI": "true"}, tmp_path) is None
    on_ci = {"CI": "true", "BFORGE_COMPILED_PROGRAMS": "/store"}
    assert programs.store_folder(on_ci, tmp_path) is None
    assert programs.store_folder({"BFORGE_COMPILED_PROGRAMS": ""}, tmp_path) is None


def test_shelf_is_named_by_the_versions_and_by_the_processor(tmp_path: Path) -> None:
    # Programs of another JAX, Python or processor are kept apart: a program is machine
    # code, and Python 3.14 compresses it in another way than 3.12 under the same name.
    name = programs.shelf_name("")
    python = f"python-{sys.version_info.major}.{sys.version_info.minor}"
    for part in ("jax-", "jaxlib-", python):
        assert part in name
    assert programs.shelf_name("") == name
    assert programs.shelf_name("model name : another") != name

    # Linux describes each core. The model and what it can do are taken, each once.
    cores = "processor : 0\nmodel name : A\nflags : fpu avx\nbogomips : 1\n"
    described = tmp_path / "cpuinfo"
    described.write_text(cores + cores.replace("processor : 0", "processor : 1"))
    assert programs.processor_description(described) == "flags : fpu avx\nmodel name : A"
    described.write_text(cores.replace("avx", "avx avx512f"))
    assert programs.processor_description(described) == "flags : fpu avx avx512f\nmodel name : A"
    assert programs.processor_description(tmp_path / "no such file") == ""


def test_run_folder_links_to_every_program_of_its_shelf(tmp_path: Path) -> None:
    shelf, other_shelf = tmp_path / "shelf", tmp_path / "other shelf"
    first_run = programs.open_run(shelf, time.time())
    assert first_run.parent == shelf / "runs"
    assert list(first_run.iterdir()) == []
    kept = write_program(shelf / "programs", "one")
    write_program(programs.open_run(other_shelf, time.time()).parent.parent / "programs", "two")
    second_run = programs.open_run(shelf, time.time())
    assert second_run != first_run
    # A link, and not a copy: the program is on the disk once. A program of another
    # shelf, which is for another processor or another JAX, is not linked.
    assert [entry.name for entry in second_run.iterdir()] == [kept.name]
    assert (second_run / kept.name).samefile(kept)


def test_closing_a_run_moves_its_new_programs_onto_the_shelf(tmp_path: Path) -> None:
    shelf = tmp_path / "shelf"
    kept = write_program(programs.open_run(shelf, time.time()).parent.parent / "programs", "old")
    run = programs.open_run(shelf, time.time())
    write_program(run, "new", b"compiled in this run")
    programs.close_run(run, keep=True)
    assert not run.exists()
    assert (shelf / "programs" / "new-cache").read_bytes() == b"compiled in this run"
    assert kept.read_bytes() == b"program"


def test_two_runs_at_once_keep_the_programs_of_both(tmp_path: Path) -> None:
    shelf = tmp_path / "shelf"
    first_run = programs.open_run(shelf, time.time())
    second_run = programs.open_run(shelf, time.time())
    write_program(first_run, "of-the-first")
    write_program(second_run, "of-the-second")
    write_program(first_run, "of-both", b"compiled by the first")
    write_program(second_run, "of-both", b"compiled by the second")
    programs.close_run(first_run, keep=True)
    # The second run still reads its own copy, whatever the first has put on the shelf.
    assert (second_run / "of-both-cache").read_bytes() == b"compiled by the second"
    programs.close_run(second_run, keep=True)
    kept = {entry.name: entry.read_bytes() for entry in (shelf / "programs").iterdir()}
    assert sorted(kept) == ["of-both-cache", "of-the-first-cache", "of-the-second-cache"]
    assert kept["of-both-cache"] == b"compiled by the first"
    assert list((shelf / "runs").iterdir()) == []


def test_closing_an_interrupted_run_moves_nothing(tmp_path: Path) -> None:
    shelf = tmp_path / "shelf"
    run = programs.open_run(shelf, time.time())
    write_program(run, "half", b"half writ")
    programs.close_run(run, keep=False)
    assert not run.exists()
    assert list((shelf / "programs").iterdir()) == []


def test_programs_beyond_their_age_are_removed_on_every_shelf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(programs, "_KEPT_SECONDS", 30 * DAY)
    shelf, other_shelf = tmp_path / "shelf", tmp_path / "shelf of an older JAX"
    programs.open_run(shelf, time.time())
    programs.open_run(other_shelf, time.time())
    young = write_program(shelf / "programs", "young", age=29 * DAY)
    old = write_program(shelf / "programs", "old", age=31 * DAY)
    old_elsewhere = write_program(other_shelf / "programs", "old", age=31 * DAY)
    run = programs.open_run(shelf, time.time())
    assert young.exists()
    assert not old.exists()
    # A shelf that no run uses any more would otherwise keep its programs for ever.
    assert not old_elsewhere.exists()
    assert [entry.name for entry in run.iterdir()] == [young.name]


def test_the_oldest_programs_beyond_the_size_of_the_store_are_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(programs, "_STORE_BYTES", 25)
    shelf, other_shelf = tmp_path / "shelf", tmp_path / "other shelf"
    programs.open_run(shelf, time.time())
    programs.open_run(other_shelf, time.time())
    newest = write_program(shelf / "programs", "newest", b"ten bytes!", age=10.0)
    middle = write_program(other_shelf / "programs", "middle", b"ten bytes!", age=20.0)
    oldest = write_program(shelf / "programs", "oldest", b"ten bytes!", age=30.0)
    programs.remove_old_programs(tmp_path, time.time())
    # Three programs of 10 bytes are 30, and the store holds 25: the oldest goes.
    assert newest.exists()
    assert middle.exists()
    assert not oldest.exists()


def test_folder_of_a_killed_run_is_removed_by_a_later_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(programs, "_ABANDONED_SECONDS", DAY)
    shelf = tmp_path / "shelf"
    killed = programs.open_run(shelf, time.time())
    write_program(killed, "half", b"half writ")
    running = programs.open_run(shelf, time.time())
    two_days_ago = time.time() - 2 * DAY
    os.utime(killed, (two_days_ago, two_days_ago))
    programs.open_run(shelf, time.time())
    assert not killed.exists()
    assert running.exists()
    assert list((shelf / "programs").iterdir()) == []


def test_run_without_a_store_keeps_nothing_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Neither case reaches the settings of JAX, which belong to the run of these tests.
    not_a_folder = tmp_path / "file"
    not_a_folder.write_text("in the way")
    in_the_way = ("BFORGE_COMPILED_PROGRAMS", str(not_a_folder / "store"))
    for variable, value in (("CI", "true"), in_the_way):
        monkeypatch.delenv("CI", raising=False)
        monkeypatch.setenv(variable, value)
        config = cast(pytest.Config, SimpleNamespace(stash=pytest.Stash()))
        programs.pytest_configure(config)
        assert programs.pytest_report_header(config) == "compiled programs: not kept"
        programs.pytest_unconfigure(config)


@pytest.mark.parametrize(
    ("exit_status", "is_kept"),
    [
        (pytest.ExitCode.OK, True),
        (pytest.ExitCode.TESTS_FAILED, True),
        (pytest.ExitCode.NO_TESTS_COLLECTED, True),
        (pytest.ExitCode.INTERRUPTED, False),
        (pytest.ExitCode.INTERNAL_ERROR, False),
        (None, False),
    ],
)
def test_only_a_run_that_ended_keeps_its_programs(
    tmp_path: Path, exit_status: pytest.ExitCode | None, is_kept: bool
) -> None:
    # An interrupted run may have a program half written, and a run that never began
    # its tests, which has no exit status here, has none worth keeping.
    shelf = tmp_path / "shelf"
    run = programs.open_run(shelf, time.time())
    write_program(run, "new")
    config = cast(pytest.Config, SimpleNamespace(stash=pytest.Stash()))
    config.stash[programs._RUN_FOLDER] = run
    if exit_status is not None:
        session = cast(pytest.Session, SimpleNamespace(config=config))
        programs.pytest_sessionfinish(session, exit_status)
    programs.pytest_unconfigure(config)
    assert (shelf / "programs" / "new-cache").exists() == is_kept
    assert not run.exists()


INNER_TEST = """
import jax
import jax.numpy as jnp
from jax import monitoring


def test_one_program() -> None:
    events = []
    monitoring.register_event_listener(lambda event, **_: events.append(event))
    assert float(jax.jit(lambda angle: 2.0 * jnp.sin(angle))(0.0)) == 0.0
    was_read = "/jax/compilation_cache/cache_hits" in events
    print("the program was", "read" if was_read else "compiled")
"""


def run_pytest(folder: Path, store: Path) -> str:
    """Run pytest in `folder` with ``conftest.py`` as a plugin, and return its output."""
    environment = {name: value for name, value in os.environ.items() if name != "CI"}
    environment |= {"BFORGE_COMPILED_PROGRAMS": str(store), "PYTHONPATH": str(REPOSITORY)}
    plugins = ["-p", "conftest", "-p", "no:cacheprovider"]
    run = subprocess.run(
        [sys.executable, "-m", "pytest", *plugins, "-s", "--rootdir", str(folder)],
        cwd=folder,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


def test_second_run_reads_the_program_that_the_first_run_compiled(tmp_path: Path) -> None:
    folder, store = tmp_path / "tests", tmp_path / "store"
    folder.mkdir()
    (folder / "test_inner.py").write_text(INNER_TEST)
    first = run_pytest(folder, store)
    assert "the program was compiled" in first
    assert f"compiled programs: kept in {store}\n" in first
    (shelf,) = store.iterdir()
    kept = sorted(entry.name for entry in (shelf / "programs").iterdir())
    assert kept
    assert list((shelf / "runs").iterdir()) == []
    second = run_pytest(folder, store)
    assert "the program was read" in second
    assert sorted(entry.name for entry in (shelf / "programs").iterdir()) == kept
    assert list((shelf / "runs").iterdir()) == []
