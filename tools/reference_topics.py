"""Write the pages of the reference by topic, and check that every public name is on one.

The reference of the site lists the public names of ``bforge`` by topic.
``docs/reference/topics.toml`` says which modules of the package belong to which topic.
From it this script writes one page for each topic: under the summary line of each
module, the public names that the package takes from that module. Sphinx makes a table
and a page for each function and class of them, from the docstrings, and a constant is
written out with the docstring that follows it in the source.

The check reports a public name whose module is in no topic or in more than one, so that
a name cannot be added to the package without a place in the reference. A test runs it,
and ``docs/conf.py`` writes the pages when the site is built. The script reads the
source and imports nothing of the package. It runs from the root of the repository.
"""

import ast
import inspect
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

TOPICS_FILE = Path("docs/reference/topics.toml")
PACKAGE_DIRECTORY = Path("src/bforge")
PACKAGE = "bforge"

# Where Sphinx puts the page of each function and class, relative to the topic pages.
NAME_PAGES_DIRECTORY = "api"

GENERATED_NOTICE = (
    ".. This page is written by tools/reference_topics.py from docs/reference/topics.toml.\n"
    "   It is not committed, and an edit of it is lost at the next build.\n"
)


@dataclass(frozen=True)
class Topic:
    """One page of the reference.

    Attributes
    ----------
    page : str
        The name of the file of the page, without its extension.
    title : str
        The title of the page.
    modules : tuple of str
        The modules of the package whose public names the page holds, in the order of
        the page.
    """

    page: str
    title: str
    modules: tuple[str, ...]


def read_topics(topics_text: str) -> list[Topic]:
    """Read the topics from the text of the topics file.

    Parameters
    ----------
    topics_text : str
        The text of ``docs/reference/topics.toml``: a ``[[topic]]`` table for each page,
        with its ``page``, its ``title`` and its ``modules``.

    Returns
    -------
    list[Topic]
        The topics, in the order of the file.
    """
    return [
        Topic(page=entry["page"], title=entry["title"], modules=tuple(entry["modules"]))
        for entry in tomllib.loads(topics_text)["topic"]
    ]


def public_name_modules(init_source: str) -> dict[str, str | None]:
    """Find the module from which a package takes each of its public names.

    Parameters
    ----------
    init_source : str
        The source of the ``__init__.py`` of the package.

    Returns
    -------
    dict[str, str | None]
        For each name of its ``__all__`` list, in the order of the list, the module of
        the package that a ``from`` statement imports it from, without the name of the
        package, or None for a name that no such statement imports.
    """
    tree = ast.parse(init_source)
    imported_from = {
        alias.asname or alias.name: node.module.removeprefix(f"{PACKAGE}.")
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.startswith(f"{PACKAGE}.")
        for alias in node.names
    }
    for node in tree.body:
        is_all = isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        )
        if is_all and isinstance(node.value, ast.List | ast.Tuple):
            return {
                element.value: imported_from.get(element.value)
                for element in node.value.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            }
    return {}


def topic_problems(name_modules: dict[str, str | None], topics: list[Topic]) -> list[str]:
    """Say what keeps the topics from giving every public name one page.

    Parameters
    ----------
    name_modules : dict[str, str | None]
        The module of each public name, as `public_name_modules` returns it.
    topics : list[Topic]
        The topics.

    Returns
    -------
    list[str]
        One sentence for each public name that no module of the package gives, for each
        module of a public name that is in no topic or in more than one, for each module
        of a topic that gives the package no public name, and for each page that two
        topics share. No sentences if every public name is on exactly one page.
    """
    problems = [
        f"`{name}` is in `__all__` but is imported from no module of the package"
        for name, module in name_modules.items()
        if module is None
    ]
    topics_of_module: dict[str, list[str]] = {}
    for topic in topics:
        for module in topic.modules:
            topics_of_module.setdefault(module, []).append(topic.title)
    for module in dict.fromkeys(module for module in name_modules.values() if module is not None):
        titles = topics_of_module.get(module, [])
        if not titles:
            problems.append(f"the module `{module}` has public names and is in no topic")
        elif len(titles) > 1:
            problems.append(f"the module `{module}` is in more than one topic: {', '.join(titles)}")
    problems.extend(
        f"the module `{module}` of the topic {titles[0]} gives the package no public name"
        for module, titles in topics_of_module.items()
        if module not in name_modules.values()
    )
    pages = [topic.page for topic in topics]
    problems.extend(
        f"more than one topic has the page `{page}`"
        for page in dict.fromkeys(pages)
        if pages.count(page) > 1
    )
    return problems


def module_summary(module_source: str) -> str:
    """Read the summary line of a module.

    Parameters
    ----------
    module_source : str
        The source of the module.

    Returns
    -------
    str
        The first line of its docstring without the full stop at its end, or an empty
        string for a module without a docstring.
    """
    docstring = ast.get_docstring(ast.parse(module_source)) or ""
    return docstring.partition("\n")[0].removesuffix(".")


def constant_entries(module_source: str, names: list[str]) -> dict[str, tuple[str, str]]:
    """Read the value and the docstring of the constants of a module.

    Parameters
    ----------
    module_source : str
        The source of the module.
    names : list[str]
        The public names that the package takes from the module.

    Returns
    -------
    dict[str, tuple[str, str]]
        For each of the names that the module assigns at its top level, the value as the
        source writes it where that is one number and an empty string otherwise, and the
        docstring: the string that follows the assignment, or an empty string.
    """
    statements = ast.parse(module_source).body
    entries: dict[str, tuple[str, str]] = {}
    for statement, following in zip(statements, [*statements[1:], None], strict=True):
        if not isinstance(statement, ast.Assign | ast.AnnAssign):
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        assigned = [target.id for target in targets if isinstance(target, ast.Name)]
        is_number = isinstance(statement.value, ast.Constant) and isinstance(
            statement.value.value, int | float
        )
        value = ast.get_source_segment(module_source, statement.value) if is_number else None
        is_docstring = (
            isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
            and isinstance(following.value.value, str)
        )
        docstring = inspect.cleandoc(following.value.value) if is_docstring else ""
        entries.update({name: (value or "", docstring) for name in assigned if name in names})
    return entries


def _underlined(title: str, underline: str) -> list[str]:
    """Write a title of reStructuredText with the line under it.

    Parameters
    ----------
    title : str
        The title.
    underline : str
        The character of the line, which sets the level of the title.

    Returns
    -------
    list[str]
        The title, the line and an empty line.
    """
    return [title, underline * len(title), ""]


def _module_section(summary: str, names: list[str], constants: dict[str, tuple[str, str]]) -> str:
    """Write the part of a topic page that holds the public names of one module.

    Parameters
    ----------
    summary : str
        The summary line of the module, which is the title of the part.
    names : list[str]
        The public names that the package takes from the module.
    constants : dict[str, tuple[str, str]]
        The value and the docstring of those of the names that are constants.

    Returns
    -------
    str
        The part in reStructuredText: each constant with its docstring, and a table of
        the other names for Sphinx's autosummary.
    """
    lines = _underlined(summary, "-")
    for name, (value, docstring) in constants.items():
        lines.append(f".. py:data:: {name}")
        if value:
            lines.append(f"   :value: {value}")
        lines.append("")
        lines.extend(f"   {line}".rstrip() for line in docstring.splitlines())
        lines.append("")
    documented_by_sphinx = [name for name in names if name not in constants]
    if documented_by_sphinx:
        lines.extend(
            [".. autosummary::", f"   :toctree: {NAME_PAGES_DIRECTORY}", "   :nosignatures:", ""]
        )
        lines.extend(f"   {name}" for name in documented_by_sphinx)
        lines.append("")
    return "\n".join(lines)


def topic_page(
    topic: Topic, name_modules: dict[str, str | None], module_sources: dict[str, str]
) -> str:
    """Write the page of one topic.

    Parameters
    ----------
    topic : Topic
        The topic.
    name_modules : dict[str, str | None]
        The module of each public name, as `public_name_modules` returns it.
    module_sources : dict[str, str]
        The source of each module of the topic, by the name of the module.

    Returns
    -------
    str
        The page in reStructuredText: its title, and one part for each module of the
        topic, in the order of the topic. A part holds the constants of its module in
        the order of the source, then its other names in the order of ``__all__``.
    """
    lines = [GENERATED_NOTICE, *_underlined(topic.title, "="), f".. currentmodule:: {PACKAGE}", ""]
    for module in topic.modules:
        names = [name for name, origin in name_modules.items() if origin == module]
        source = module_sources[module]
        lines.append(
            _module_section(module_summary(source), names, constant_entries(source, names))
        )
    return "\n".join(lines)


def write_topic_pages(package_directory: Path, topics_file: Path, pages_directory: Path) -> None:
    """Write the page of every topic.

    Parameters
    ----------
    package_directory : Path
        The directory of the package, which holds its ``__init__.py`` and its modules.
    topics_file : Path
        The topics file.
    pages_directory : Path
        The directory into which the pages go, each as ``<page>.rst``.

    Raises
    ------
    ValueError
        If the topics do not give every public name exactly one page.
    """
    topics = read_topics(topics_file.read_text())
    name_modules = public_name_modules((package_directory / "__init__.py").read_text())
    problems = topic_problems(name_modules, topics)
    if problems:
        raise ValueError(f"{topics_file}: " + "; ".join(problems))
    for topic in topics:
        module_sources = {
            module: (package_directory / f"{module}.py").read_text() for module in topic.modules
        }
        page = topic_page(topic, name_modules, module_sources)
        (pages_directory / f"{topic.page}.rst").write_text(page)


def main() -> int:
    """Check that every public name of the package is on exactly one page.

    Returns
    -------
    int
        0 if it is, and 1 otherwise.
    """
    topics = read_topics(TOPICS_FILE.read_text())
    name_modules = public_name_modules((PACKAGE_DIRECTORY / "__init__.py").read_text())
    problems = topic_problems(name_modules, topics)
    if problems:
        sys.stderr.write("".join(f"{TOPICS_FILE}: {problem}\n" for problem in problems))
        sys.stderr.write(f"List each module with public names under one topic of {TOPICS_FILE}.\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
