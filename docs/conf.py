"""Configuration of the documentation site, which Sphinx builds from this directory.

Build the site from the root of the repository, with every warning an error::

    uv run --group docs sphinx-build --fail-on-warning docs output/docs

The build writes three kinds of page into this directory before it reads it, and git
ignores them: the pages of the reference by topic, which ``tools/reference_topics.py``
writes from ``reference/topics.toml``; a page for each function and class, which
Sphinx's autosummary writes from those; and a copy of each notebook of ``examples/``
that the site shows. The notebooks are shown with the outputs that are committed with
them, and the build runs none of them: the tests do.
"""

import importlib.util
import shutil
from importlib.metadata import version as installed_version
from pathlib import Path
from types import ModuleType

from sphinx.application import Sphinx
from sphinx.config import Config

DOCS = Path(__file__).parent
REPOSITORY = DOCS.parent

project = "BForge"
author = "Sacha Baniassad"
copyright = "2026 Sacha Baniassad"
release = installed_version("bforge")
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "numpydoc",
    "myst_nb",
    "sphinx_design",
]

# A name in single backticks is a name of Python, as the docstrings write the names of
# other functions. With `nitpicky`, a name that no longer exists is a warning.
default_role = "py:obj"
nitpicky = True

# The docstrings give the type of every argument, so the signatures need not repeat it.
autodoc_typehints = "none"
autosummary_generate = True
numpydoc_show_class_members = False
templates_path = ["_templates"]

# Notebooks are shown with their committed outputs. The tests run them, not the build.
nb_execution_mode = "off"
# The colon fence writes the cards, buttons and tabs of sphinx-design in Markdown.
myst_enable_extensions = ["colon_fence", "dollarmath"]
# A link can then open a page at one of its headings, down to the third level.
myst_heading_anchors = 3

# The style guide is for the writers of the pages and is not a page of the site.
exclude_patterns = ["style-guide.md"]

html_theme = "shibuya"
html_title = "BForge"
html_favicon = "assets/bforge-icon.svg"
html_static_path = ["assets"]
# Two corrections of the theme: the title of a card is its link and covers the whole
# card, and the text of a sidebar entry stops short of the arrow that opens it.
html_css_files = ["bforge.css"]
html_theme_options = {
    "accent_color": "orange",
    "light_logo": "_static/bforge-logo-light.svg",
    "dark_logo": "_static/bforge-logo-dark.svg",
    "github_url": "https://github.com/SoldierSacha/BForge",
    "nav_links": [
        {"title": "Install", "url": "install"},
        {"title": "Quickstart", "url": "quickstart"},
        {"title": "Tutorials", "url": "tutorials/index"},
        {"title": "Concepts", "url": "concepts/index"},
        {"title": "Reference", "url": "reference/index"},
    ],
    # These links hand the address of a page to an assistant, and the site has none yet.
    "open_in_chatgpt": False,
    "open_in_claude": False,
}

# The notebooks of `examples/` that the site shows, and the page that each becomes.
NOTEBOOK_PAGES = {
    "quickstart.ipynb": "quickstart.ipynb",
    "fields_and_field_lines.ipynb": "tutorials/fields_and_field_lines.ipynb",
    "coil_buildability.ipynb": "tutorials/coil_buildability.ipynb",
}

# The records of the project, which the site shows as they stand in the repository.
RECORD_PAGES = (
    "validation",
    "investigation",
    "proposal",
    "decisions/release-1",
    "decisions/release-3",
    "decisions/docs",
)
RECORD_BANNER = """
```{admonition} A record, not a guide
:class: note

This page is a record of the project, shown as it stands in the repository. It is kept
as a log and is not rewritten for readers. [](/records.md) says what each record is,
and the guides start at the [home page](/index.md).
```
"""


def _load_tool(name: str) -> ModuleType:
    """Import one script of ``tools/``, which is not a package, by its file name.

    Parameters
    ----------
    name : str
        The name of the script, without its extension.

    Returns
    -------
    ModuleType
        The script as a module.
    """
    specification = importlib.util.spec_from_file_location(
        name, REPOSITORY / "tools" / f"{name}.py"
    )
    if specification is None or specification.loader is None:
        raise ImportError(name)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def write_generated_pages(app: Sphinx, _config: Config) -> None:
    """Write the topic pages of the reference and copy the notebooks that the site shows.

    Parameters
    ----------
    app : Sphinx
        The application, which gives the directory of the sources.
    _config : Config
        The configuration, which this function does not use.
    """
    sources = Path(app.srcdir)
    _load_tool("reference_topics").write_topic_pages(
        REPOSITORY / "src" / "bforge", sources / "reference" / "topics.toml", sources / "reference"
    )
    for notebook, page in NOTEBOOK_PAGES.items():
        shutil.copyfile(REPOSITORY / "examples" / notebook, sources / page)


def add_record_banner(_app: Sphinx, docname: str, source: list[str]) -> None:
    """Put the banner of a record under the title of each record page.

    Parameters
    ----------
    _app : Sphinx
        The application, which this function does not use.
    docname : str
        The name of the page that is being read.
    source : list[str]
        The text of the page, as the one item of a list that Sphinx reads back.
    """
    if docname in RECORD_PAGES:
        title, line_break, rest = source[0].partition("\n")
        source[0] = f"{title}{line_break}{RECORD_BANNER}{rest}"


def hide_class_signature(_app: Sphinx, what: str, *_rest: object) -> tuple[str, str] | None:
    """Show a class without the arguments of its constructor.

    Every class of the library is made by one of its functions, which the docstring
    of the class names, and the fields of the class are in the "Attributes" section.

    Parameters
    ----------
    _app : Sphinx
        The application, which this function does not use.
    what : str
        The kind of the object whose signature autodoc is about to write.
    *_rest : object
        The other arguments of the event, which this function does not use.

    Returns
    -------
    tuple of str or None
        An empty signature and an empty return annotation for a class, and None, which
        keeps the signature that autodoc found, for anything else.
    """
    if what == "class":
        return "", ""
    return None


def setup(app: Sphinx) -> None:
    """Connect the handlers above to the build.

    Parameters
    ----------
    app : Sphinx
        The application. The pages are written as soon as the configuration is read,
        before Sphinx lists the sources and before autosummary reads them.
    """
    app.connect("config-inited", write_generated_pages)
    app.connect("autodoc-process-signature", hide_class_signature)
    app.connect("source-read", add_record_banner)
