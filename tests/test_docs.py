"""Tests that the reference of the site has a place for every public name.

``tools/reference_topics.py`` writes the pages of the reference by topic from
``docs/reference/topics.toml``, and its check fails where a public name is on no page or
on two. Each of its functions is shown a sample that it must read or reject, and the
check is then run on the repository itself. No physics is involved, so none of the
invariants CLAUDE.md lists applies.
"""

import importlib.util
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


reference_topics = load_tool("reference_topics")

TOPICS_TEXT = """
[[topic]]
page = "fields"
title = "Magnetic fields"
modules = ["loop", "wire"]

[[topic]]
page = "constants"
title = "Constants"
modules = ["constants"]
"""

INIT_SOURCE = """
import jax

from bforge.constants import MU_0
from bforge.loop import loop_field, loop_potential
from bforge.wire import wire_field

__all__ = ["MU_0", "loop_field", "loop_potential", "wire_field"]
"""

CONSTANTS_SOURCE = '''
"""Physical constants in SI units."""

from typing import Final

MU_0: Final = 1.25663706127e-6
"""Vacuum permeability in H/m.

A measured quantity.
"""

_PRIVATE: Final = 2.0

TWICE_MU_0 = 2.0 * MU_0
"""Twice the vacuum permeability, in H/m."""

UNDOCUMENTED = 3.0
'''

LOOP_SOURCE = '''
"""Field and potential of a loop."""


def loop_field(position):
    """Field of a loop."""


def loop_potential(position):
    """Potential of a loop."""
'''


def test_topics_are_read_in_the_order_of_the_file() -> None:
    topics = reference_topics.read_topics(TOPICS_TEXT)

    assert [(topic.page, topic.title, topic.modules) for topic in topics] == [
        ("fields", "Magnetic fields", ("loop", "wire")),
        ("constants", "Constants", ("constants",)),
    ]


def test_each_public_name_has_the_module_it_is_imported_from() -> None:
    assert reference_topics.public_name_modules(INIT_SOURCE) == {
        "MU_0": "constants",
        "loop_field": "loop",
        "loop_potential": "loop",
        "wire_field": "wire",
    }
    assert reference_topics.public_name_modules("import os\n") == {}


def test_a_public_name_that_no_module_gives_has_no_module() -> None:
    init_source = 'from bforge.loop import loop_field\n\n__all__ = ["loop_field", "stray"]\n'

    assert reference_topics.public_name_modules(init_source) == {
        "loop_field": "loop",
        "stray": None,
    }


def test_topics_that_give_every_public_name_one_page_have_no_problem() -> None:
    topics = reference_topics.read_topics(TOPICS_TEXT)
    name_modules = reference_topics.public_name_modules(INIT_SOURCE)

    assert reference_topics.topic_problems(name_modules, topics) == []


@pytest.mark.parametrize(
    ("topics_text", "name_modules", "problem"),
    [
        (
            TOPICS_TEXT,
            {"coil_length": "curve"},
            "the module `curve` has public names and is in no topic",
        ),
        (
            TOPICS_TEXT + '\n[[topic]]\npage = "more"\ntitle = "More"\nmodules = ["loop"]\n',
            {"loop_field": "loop"},
            "the module `loop` is in more than one topic: Magnetic fields, More",
        ),
        (
            TOPICS_TEXT,
            {"loop_field": "loop", "MU_0": "constants"},
            "the module `wire` of the topic Magnetic fields gives the package no public name",
        ),
        (
            TOPICS_TEXT + '\n[[topic]]\npage = "fields"\ntitle = "More"\nmodules = ["curve"]\n',
            {"coil_length": "curve"},
            "more than one topic has the page `fields`",
        ),
        (
            TOPICS_TEXT,
            {"stray": None},
            "`stray` is in `__all__` but is imported from no module of the package",
        ),
    ],
)
def test_what_keeps_a_public_name_from_one_page_is_reported(
    topics_text: str, name_modules: dict[str, str | None], problem: str
) -> None:
    topics = reference_topics.read_topics(topics_text)

    assert problem in reference_topics.topic_problems(name_modules, topics)


def test_the_summary_of_a_module_is_the_first_line_of_its_docstring() -> None:
    assert reference_topics.module_summary(LOOP_SOURCE) == "Field and potential of a loop"
    assert reference_topics.module_summary("import os\n") == ""


def test_a_constant_has_its_written_value_and_the_docstring_that_follows_it() -> None:
    names = ["MU_0", "TWICE_MU_0", "UNDOCUMENTED"]

    assert reference_topics.constant_entries(CONSTANTS_SOURCE, names) == {
        "MU_0": ("1.25663706127e-6", "Vacuum permeability in H/m.\n\nA measured quantity."),
        "TWICE_MU_0": ("", "Twice the vacuum permeability, in H/m."),
        "UNDOCUMENTED": ("3.0", ""),
    }
    assert reference_topics.constant_entries(LOOP_SOURCE, ["loop_field"]) == {}


def test_a_topic_page_lists_the_names_of_each_module_under_its_summary() -> None:
    topic = reference_topics.Topic(page="all", title="Everything", modules=("constants", "loop"))
    name_modules = {"MU_0": "constants", "loop_potential": "loop", "loop_field": "loop"}
    sources = {"constants": CONSTANTS_SOURCE, "loop": LOOP_SOURCE}
    page = reference_topics.topic_page(topic, name_modules, sources)

    assert page.splitlines()[3:] == [
        "Everything",
        "==========",
        "",
        ".. currentmodule:: bforge",
        "",
        "Physical constants in SI units",
        "------------------------------",
        "",
        ".. py:data:: MU_0",
        "   :value: 1.25663706127e-6",
        "",
        "   Vacuum permeability in H/m.",
        "",
        "   A measured quantity.",
        "",
        "Field and potential of a loop",
        "-----------------------------",
        "",
        ".. autosummary::",
        "   :toctree: api",
        "   :nosignatures:",
        "",
        "   loop_potential",
        "   loop_field",
    ]


def test_the_pages_of_the_repository_are_written(tmp_path: Path) -> None:
    topics_file = REPOSITORY / "docs" / "reference" / "topics.toml"
    reference_topics.write_topic_pages(REPOSITORY / "src" / "bforge", topics_file, tmp_path)
    topics = reference_topics.read_topics(topics_file.read_text())

    assert sorted(page.name for page in tmp_path.iterdir()) == sorted(
        f"{topic.page}.rst" for topic in topics
    )
    assert "   loop_magnetic_field\n" in (tmp_path / "fields.rst").read_text()
    assert ".. py:data:: MU_0\n" in (tmp_path / "constants.rst").read_text()


def test_pages_are_not_written_where_a_public_name_has_no_topic(tmp_path: Path) -> None:
    package = tmp_path / "bforge"
    package.mkdir()
    (package / "__init__.py").write_text(
        'from bforge.curve import coil_length\n\n__all__ = ["coil_length"]\n'
    )
    topics_file = tmp_path / "topics.toml"
    topics_file.write_text(TOPICS_TEXT)

    with pytest.raises(ValueError, match="the module `curve` has public names"):
        reference_topics.write_topic_pages(package, topics_file, tmp_path)


def test_the_repository_gives_every_public_name_one_page(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPOSITORY)

    assert reference_topics.main() == 0


def test_the_check_fails_where_a_module_is_in_no_topic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "docs" / "reference").mkdir(parents=True)
    (tmp_path / "docs" / "reference" / "topics.toml").write_text(TOPICS_TEXT)
    (tmp_path / "src" / "bforge").mkdir(parents=True)
    (tmp_path / "src" / "bforge" / "__init__.py").write_text(
        'from bforge.curve import coil_length\n\n__all__ = ["coil_length"]\n'
    )
    monkeypatch.chdir(tmp_path)

    assert reference_topics.main() == 1
    assert "the module `curve` has public names and is in no topic" in capsys.readouterr().err
