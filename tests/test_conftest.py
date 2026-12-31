"""Tests of ``conftest.py``, which keeps the programs that JAX compiles between runs.

No physics is involved, so none of the invariants CLAUDE.md lists applies. The functions
are called on folders of their own, and two runs of pytest in a process each show that a
program which the first run compiled is read by the second. The option that runs one
part of the tests is shown on files of its own as well.
"""

import argparse
import importlib.util
import json
import os
import random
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


def test_no_store_on_ci_without_the_variable_or_with_an_empty_one(tmp_path: Path) -> None:
    assert programs.store_folder({"CI": "true"}, tmp_path) is None
    assert programs.store_folder({"CI": "true", "BFORGE_COMPILED_PROGRAMS": ""}, tmp_path) is None
    assert programs.store_folder({"BFORGE_COMPILED_PROGRAMS": ""}, tmp_path) is None


def test_store_that_the_variable_names_is_used_on_ci_too(tmp_path: Path) -> None:
    # A job on GitHub names a folder of its own, which is gone with the job.
    on_ci = {"CI": "true", "BFORGE_COMPILED_PROGRAMS": str(tmp_path)}
    assert programs.store_folder(on_ci, Path("/home")) == tmp_path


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
    programs.open_run(other_shelf, time.time())
    write_program(other_shelf / "programs", "two")
    second_run = programs.open_run(shelf, time.time())
    assert second_run != first_run
    # A link, and not a copy: the program is on the disk once. A program of another
    # shelf, which is for another processor or another JAX, is not linked.
    assert [entry.name for entry in second_run.iterdir()] == [kept.name]
    assert (second_run / kept.name).samefile(kept)


def test_closing_a_run_moves_its_new_programs_onto_the_shelf(tmp_path: Path) -> None:
    shelf = tmp_path / "shelf"
    programs.open_run(shelf, time.time())
    kept = write_program(shelf / "programs", "old")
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
        monkeypatch.delenv("BFORGE_COMPILED_PROGRAMS", raising=False)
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


def run_pytest(folder: Path, store: Path | str, *arguments: str) -> str:
    """Run pytest in `folder` with ``conftest.py`` as a plugin, and return its output."""
    environment = {name: value for name, value in os.environ.items() if name != "CI"}
    environment |= {"BFORGE_COMPILED_PROGRAMS": str(store), "PYTHONPATH": str(REPOSITORY)}
    plugins = ["-p", "conftest", "-p", "no:cacheprovider"]
    run = subprocess.run(
        [sys.executable, "-m", "pytest", *plugins, "-s", "--rootdir", str(folder), *arguments],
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


@pytest.mark.parametrize(
    ("text", "expected"), [("1/1", (1, 1)), ("2/3", (2, 3)), ("3/3", (3, 3)), (" 1 / 2 ", (1, 2))]
)
def test_part_is_read_with_the_number_of_parts(text: str, expected: tuple[int, int]) -> None:
    assert programs.part_and_count(text) == expected


@pytest.mark.parametrize("text", ["0/3", "4/3", "-1/3", "1/0", "2", "2/3/4", "two/3", "1.5/3", ""])
def test_a_part_that_is_none_of_the_parts_is_refused(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        programs.part_and_count(text)


# Forty files without a weight of their own in ``conftest.py``.
OTHER_FILES = [f"tests/test_other_{index}.py" for index in range(40)]


def weights_of_parts(parts: dict[str, int], part_count: int) -> list[float]:
    """Sum the weights that ``conftest.py`` gives the files of each part."""
    weights = [0.0] * part_count
    for file, part in parts.items():
        weights[part - 1] += programs._FILE_SECONDS.get(file, programs._OTHER_FILE_SECONDS)
    return weights


@pytest.mark.parametrize("part_count", [1, 2, 3, 5])
def test_every_file_is_in_one_part_and_the_parts_weigh_nearly_alike(part_count: int) -> None:
    # The files with a weight of their own and forty without. Each file goes to the part
    # that is lightest when it is dealt, so that when the last file of the heaviest part
    # came to it no part was lighter: the heaviest part is above the lightest by no more
    # than that file, and so by no more than the heaviest file.
    files = [*programs._FILE_SECONDS, *OTHER_FILES]

    parts = programs.parts_of_files(files, part_count)

    assert sorted(parts) == sorted(files)
    assert set(parts.values()) == set(range(1, part_count + 1))
    weights = weights_of_parts(parts, part_count)
    assert max(weights) - min(weights) <= max(programs._FILE_SECONDS.values())


def test_parts_do_not_depend_on_the_order_of_the_files_or_on_a_file_named_twice() -> None:
    # pytest hands the name of a file once for each of its tests, and the jobs of a run
    # must agree on the parts whatever the order in which they collect.
    files = [*programs._FILE_SECONDS, *(f"tests/test_other_{index}.py" for index in range(7))]
    mixed = [*files, *files[::3]]
    random.Random(5).shuffle(mixed)

    assert programs.parts_of_files(mixed, 3) == programs.parts_of_files(files, 3)


PARTS_IN_ANOTHER_PROCESS = """
import importlib.util, json, sys
specification = importlib.util.spec_from_file_location("conftest_under_test", sys.argv[1])
module = importlib.util.module_from_spec(specification)
specification.loader.exec_module(module)
print(json.dumps(module.parts_of_files(json.loads(sys.argv[2]), 3)))
"""


def test_parts_are_the_same_in_every_process() -> None:
    # The jobs of a run each deal the files out for themselves, in processes whose sets
    # of names are in another order: most of the files weigh alike, and only their names
    # put them in one order everywhere.
    files = [*programs._FILE_SECONDS, *OTHER_FILES]
    parts = []
    for seed in ("1", "2", "3"):
        run = subprocess.run(
            [
                sys.executable,
                "-c",
                PARTS_IN_ANOTHER_PROCESS,
                str(REPOSITORY / "conftest.py"),
                json.dumps(files),
            ],
            env=os.environ | {"PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        )
        parts.append(json.loads(run.stdout))

    assert parts[0] == parts[1] == parts[2] == programs.parts_of_files(files, 3)


@pytest.mark.parametrize("part_count", [2, 3])
def test_parts_of_the_files_with_a_weight_of_their_own_are_within_a_tenth(
    part_count: int,
) -> None:
    # The numbers of parts that GitHub's jobs use. Dealt out from the heaviest file down,
    # the files of the table come to parts that weigh within a tenth of each other, which
    # is what keeps the slowest job near the others.
    weights = weights_of_parts(
        programs.parts_of_files(programs._FILE_SECONDS, part_count), part_count
    )

    assert max(weights) <= 1.1 * min(weights)


@pytest.mark.parametrize("part_count", [2, 3])
def test_files_without_a_weight_of_their_own_are_spread_over_the_parts(part_count: int) -> None:
    # Forty such files weigh 120 s together, more than the parts of the table differ by,
    # so each part takes some of them: at least ten here.
    parts = programs.parts_of_files([*programs._FILE_SECONDS, *OTHER_FILES], part_count)

    in_each_part = [
        sum(parts[file] == part for file in OTHER_FILES) for part in range(1, part_count + 1)
    ]
    assert min(in_each_part) >= 10


def test_the_heaviest_files_are_in_parts_of_their_own() -> None:
    heaviest = sorted(programs._FILE_SECONDS, key=programs._FILE_SECONDS.__getitem__)[-3:]

    parts = programs.parts_of_files(programs._FILE_SECONDS, 3)

    assert sorted(parts[file] for file in heaviest) == [1, 2, 3]


def collected_tests(output: str) -> list[str]:
    """Return the names of the tests that a run of pytest with ``--collect-only -q`` lists."""
    return [line for line in output.splitlines() if "::" in line]


def test_parts_of_a_run_hold_every_test_once_and_no_file_in_two(tmp_path: Path) -> None:
    folder = tmp_path / "tests"
    folder.mkdir()
    for name in ("first", "second", "third", "fourth", "fifth"):
        (folder / f"test_{name}.py").write_text(
            "def test_one() -> None:\n    pass\n\n\ndef test_two() -> None:\n    pass\n"
        )
    whole = collected_tests(run_pytest(folder, "", "--collect-only", "-q"))
    assert len(whole) == 10

    parts = [
        collected_tests(run_pytest(folder, "", "--collect-only", "-q", "--part", f"{part}/3"))
        for part in (1, 2, 3)
    ]

    assert sorted(name for part in parts for name in part) == sorted(whole)
    assert all(parts)
    files_of_parts = [{name.split("::")[0] for name in part} for part in parts]
    assert sum(len(files) for files in files_of_parts) == 5


def test_a_part_that_is_none_of_the_parts_stops_the_run(tmp_path: Path) -> None:
    folder = tmp_path / "tests"
    folder.mkdir()
    (folder / "test_one.py").write_text("def test_one() -> None:\n    pass\n")
    environment = os.environ | {"BFORGE_COMPILED_PROGRAMS": "", "PYTHONPATH": str(REPOSITORY)}

    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "conftest", "--rootdir", str(folder), "--part=4/3"],
        cwd=folder,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert run.returncode == pytest.ExitCode.USAGE_ERROR
    assert "names a part that is not one of 3" in run.stderr
