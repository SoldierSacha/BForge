---
name: verify
description: Run all lint, type, and test checks for BForge and fix any failures. Use before every commit.
---
Run from the repo root:

`uv run pre-commit run --all-files --hook-stage manual` (ruff format, ruff check,
mypy, pylint duplicate-code and disallowed-name, silenced-check ban, pytest,
numpydoc validation, gitleaks on staged changes and on the git history; defined
in `.pre-commit-config.yaml`)

If ruff format reports that it modified files, re-run the command so the
remaining hooks check the formatted code.

If a check fails, fix the root cause and re-run all checks until they pass.
Never silence a failure with `# noqa`, `# type: ignore`, skipped tests, or
config changes unless I approve it.

Finish by showing the final output of each check.
