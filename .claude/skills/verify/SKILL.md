---
name: verify
description: Run all lint, type, and test checks for BForge and fix any failures. Use before every commit.
---
Run from the repo root, on the tree as it will be committed:

`uv run pre-commit run --all-files --hook-stage manual` (ruff format, ruff check,
mypy, pylint duplicate-code and disallowed-name, silenced-check ban, pytest,
numpydoc validation, gitleaks on staged changes and on the git history; defined
in `.pre-commit-config.yaml`)

`git commit` then runs the hooks again without the tests and without the scan of the
history. Both are in the manual stage, because this run has just made them on the same
tree.

## When the tests are left out

A check runs here when the commit can change its result. Every check but the tests is
quick, so it runs for every commit. The tests run unless the commit cannot change their
result, and the command is then
`SKIP=pytest uv run pre-commit run --all-files --hook-stage manual`.

A commit cannot change the result of the tests when every file that it adds, changes or
removes is prose that nothing runs and no test opens, such as a document, a skill or an
agent file. It can when one of its files is code, configuration or data, when one holds
an example that pytest runs (a docstring, or a file that the doctest settings of
`pyproject.toml` collect), and when a test opens one, itself or through a tool that it
runs, as `docs/quantities.md` is opened. If you cannot tell, run the tests.

Leaving the tests out silences nothing. CI runs every check on each push, the tests on
every supported Python, and a pull request cannot merge before that run has passed. The
report of /review-pr names the last commit on which the tests ran here.

## When a check fails

If ruff format reports that it modified files, re-run the command so the
remaining hooks check the formatted code.

If a check fails, fix the root cause and re-run all checks until they pass.
Never silence a failure with `# noqa`, `# type: ignore`, skipped tests, or
config changes unless I approve it.

Finish by showing the final output of each check.
