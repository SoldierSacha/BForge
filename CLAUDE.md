# BForge

Python platform for designing and optimizing fusion reactors, built on JAX and
starting with stellarators. This is a public repository: every commit must be
clean, documented, tested, and consistent. The long-term vision is in
`docs/proposal.md`; the chosen direction, the roadmap, which says what each release
delivers, and the decisions that hold for every release are in
`docs/investigation.md`. What a release decided is in `docs/decisions/`, and
"Decisions" below says how it is recorded there.

# Commands

- Install: `uv sync`
- Test: `uv run pytest`. Add `--no-cov` when running a subset, which cannot reach
  the coverage threshold. A run keeps the programs that JAX compiles in a store
  outside the repository, `~/.cache/bforge/compiled-programs`, and a later run in any
  checkout of the machine reads them from there: `conftest.py` says how. To time a
  run as a first one, turn the store off with `BFORGE_COMPILED_PROGRAMS=`.
- All checks (ruff format, ruff check, mypy, pylint duplicate-code and
  disallowed-name, silenced-check ban, pytest, numpydoc validation, gitleaks):
  `uv run pre-commit run --all-files --hook-stage manual`. The manual stage adds
  the tests and the gitleaks scan of the git history; without it the tests do not
  run and gitleaks sees only staged changes. A `git commit` runs the hooks without
  that stage, because /verify has just run it on the same tree.
  `.pre-commit-config.yaml` is the single source of truth for these; CI runs the
  same hooks. It runs the tests of each Python in parts, in jobs side by side, and
  asks the coverage of the parts together: `uv run pytest --part 2/3 --no-cov` runs
  one such part here, and `conftest.py` says how the parts are made.

# Before every commit

1. Run /verify. It runs every check on the tree as it will be committed. The tests
   are the one check that it leaves out, and only for a commit that cannot change
   their result: the skill says how to tell. CI runs every check on each push.
2. Never silence a failing check (`# noqa`, `# type: ignore`, `# pragma: no cover`,
   skipped tests, config changes) without asking me first. Fix the root cause.
   The `no-silenced-checks` hook rejects these; once I approve an exception, add
   its file to that hook's `exclude`.

# Before every PR

I look PRs over but do not review them line by line, so the review has to happen
before the PR is opened.

Run /review-pr on the committed branch. It runs the code-simplifier agent once on
the branch's Python files, reviews the branch, fixes the findings that must be fixed, and
opens or updates the PR with its report as the description. It also says how a branch
takes in `main`, how my answers are recorded and when a session merges the PR.

# Workflow

- For new or changed library behaviour in `src/`, run /feature-dev with a
  description of the task. It stops once, for my approval of the plan. For tooling,
  documentation and small fixes, implement directly.
- /feature-dev, /verify and /review-pr are this repo's process. Where a plugin's
  process skill overlaps with them (brainstorming, TDD, code review, finishing a
  branch), follow these and do not also run that skill.
- Before writing a helper, search src/ for an existing one and reuse it.
- Ask before adding any dependency. NumPy, JAX and SciPy are already approved.

# Code style

- Supports Python >=3.12: no newer syntax or stdlib features.
- Type hints on everything. NumPy-style docstrings on all public modules,
  functions, and classes, including units for every physical argument and return.
- Descriptive names only: no `data`, `tmp`, `val`, `res`, `arr`, `x2`.
  Loop indices `i, j, k` are fine.
- Constants are UPPER_SNAKE_CASE.
- Small, single-purpose functions. Prefer vectorized array operations over Python
  loops.
- No dead code, commented-out code, debug prints, or TODOs in commits.
- A docstring says what the function computes: the equation and its source, each
  argument and return with its unit, what a value outside the domain gives, and in
  one sentence the range in which the source holds. A definition or a balance (energy
  conservation, `L I^2 / 2`, a sum of loads) needs no such sentence. Where a function
  takes a fit or a scaling and its source states no range, the docstring says that the
  source states none. How a source came by its numbers, how it compares with other
  sources and what a validation found are said once, in `docs/validation.md`, and the
  docstring points there. This holds for a docstring that is new or changed. An older
  one is brought in line when it is next changed.

# Physics conventions

- SI units everywhere, inside and outside the library: W, m^-3, J, not MW, 1e20 m^-3
  or keV. A plasma temperature is the energy `k_B T` in J; write `15 * KEV`. The
  temperature of a conductor is in K. A cost is in US dollars of 2010, a cost of
  energy in dollars per J (multiply by `MEGAWATT_HOUR` for dollars per MWh), and a
  rate per year is given per s: write `0.078 / YEAR`.
- Points and vectors are arrays of shape `(N, 3)` in Cartesian `(x, y, z)`.
  A single point is `(1, 3)`, not `(3,)`.
- Library code computes with `jax.numpy`, so that JAX can differentiate, vectorize
  and compile every public function that computes a quantity. Such a function accepts
  NumPy or JAX arrays and returns JAX arrays. The rule is for those functions alone.
  It does not cover a function that reads a file, as `read_makegrid_coils` does, one
  that makes an object for another function to take, as `assemble` and the constraint
  functions `at_least`, `at_most` and `equal_to` do, or one that runs the optimizer,
  as `optimize` does. An assembly computes its quantities under the rule, in its
  `evaluate`.
- The names of quantities are in `docs/quantities.md`. Read it before naming a
  quantity, use its names in every file, and add a row when introducing a new one. A
  model's parameter names are these names: `assemble` connects models through them.
  The `quantity-names` hook rejects a parameter of a public function that is not
  listed there.
- `MU_0` is the CODATA 2022 value, 1.25663706127e-6 H/m
  (DOI 10.1103/RevModPhys.97.025002), not `4e-7 * pi`.
- Every physics function's docstring cites its equation and source (textbook with
  equation number, or DOI) in a `References` section.
- Array inputs are converted to `float64` and results are returned as `float64`.
  JAX computes in 32-bit unless 64-bit mode is on, so `bforge` enables it on import.
- Plasma and plant quantities (temperatures, densities, powers, sizes) are scalars.
  Functions broadcast over arrays of them and do not validate their shape.
- Every public function validates its point and vector arguments, and the arrays of
  a coil set, through the shared validation helpers in `src/bforge/_validation.py`,
  which raise `ValueError` on a wrong shape. Never validate inline.
- Scalar arguments are not validated. The docstring says what a non-physical
  value (a negative `coil_radius`) gives.
- Where a field diverges (a field point on a conductor), return `nan` or `inf`
  for that point. Never raise or emit a warning.
- A point of the right shape that lies outside a function's domain (an off-axis
  point given to an on-axis formula) returns `nan` for that point.
- Overflow or underflow of an intermediate value must not spoil a result when
  every input is zero or has a magnitude between 1e-30 and 1e30 in SI units.
  Outside that range, overflow, underflow and NumPy's floating-point warnings are
  acceptable: do not handle them, test them or report them in a review.
- Where a value is finite at the edge of a domain, its derivative is the slope from
  inside, or zero where there is no finite one, and the docstring says which. An
  output that is `nan` makes no derivative of another output `nan`, in forward or in
  reverse mode. The rule on overflow is for values and does not cover derivatives.
- Public names are re-exported from `bforge/__init__.py` and listed in `__all__`.
  Anything not exported there is private.

# Tests

- Every new function gets tests in `tests/`, mirroring the `src/` layout. pytest
  fails below 100% line and branch coverage of `bforge`.
- Validate physics against analytic results where possible (e.g. the on-axis
  field of a circular loop, the field of an infinite straight wire).
- Expected values come from the cited reference or an independent derivation,
  stated in the test. Never copy them from the output of the code under test.
- Test invariants as well as point values: zero divergence, linearity in
  `coil_current`, symmetry, and the far-field limit. Test every one that applies
  to the function, and state in the tests which do not and why (zero divergence
  cannot be tested for a field known only on a line). Include a case that a wrong
  prefactor or sign would fail.
- Compare floats with `numpy.testing.assert_allclose` and an explicit `rtol`. Where the
  expected value is zero, written as `0.0` or as an array of zeros, give `atol`
  instead. The `explicit-tolerance` hook rejects a comparison that does neither.
- Docstring examples run as doctests, so keep them correct.

# Reference codes and sources

- SIMSOPT, PROCESS and cfspopcon are references, not dependencies.
  `tools/setup_reference.sh` installs them at their pinned versions into `.reference/`,
  which git ignores.
- A source that was read is kept in `.reference/papers/`, and `validation/papers.md`
  lists it with where it came from. Look there before fetching a source, and add a
  row for a new one.
- A script that runs a reference code is committed under `validation/`, and
  `docs/validation.md` names it. Write the tolerance of a comparison into
  `docs/validation.md` before the script is run: `validation/README.md` has the
  steps.
- A section of `docs/validation.md` is cited by a label and not by its number,
  because a number moves when another branch adds a section first. A new section,
  and every new numbered subsection, has one line above its heading:
  `(validation-words-about-the-subject)=`. A label is lowercase words, begins with
  `validation-`, holds no section number, and is never changed or given to another
  section once it is in use. A docstring cites it with the `ref` role
  (``:ref:`The validation record <validation-words-about-the-subject>` ``), a
  Markdown file with a link to it
  (``[`validation-words-about-the-subject`](#validation-words-about-the-subject)``),
  and a file that the documentation does not show, such as a test or a script, with
  the label as plain text. A section that has no label yet is still cited by its
  number.

# Decisions

- A decision is recorded in a file of its own, which the branch that records it
  creates. Two branches that each record a decision then write two files, and
  cannot conflict there.
- The file is `docs/decisions/<folder>/<date>-<subject>.md`. The folder is the
  release that the decision belongs to, as `release-3`, or its subject when it
  belongs to no release, as `workflow`. The date is the day of the decision, as
  `2026-12-19`. The subject is a few lowercase words, after `issue-<number>-` or
  `pull-request-<number>-` when the decision came with one.
- The file has a title. Its text opens as an entry of the earlier records does, with
  who decided and when: "Decided `<date>`, by the maintainer", or "Added `<date>`,
  with pull request `<number>`" for what a pull request settled itself. Then it says
  what was decided and why.
- What comes later about the same decision is added to its file, dated: my answer to
  a question that it records, a confirmation, a correction.
- A file keeps its name and its folder once it is on `main`, because other files cite
  a decision by its path.
- `docs/decisions/release-1.md` and `docs/decisions/release-3.md` hold what was
  decided before decisions had a file each, as dated entries. No entry is added to
  them. An entry of theirs is still corrected where it stands.

# Git

- Work on a branch and open a PR. Never commit to `main`.
- A branch takes in `main` by a merge, never by a rebase once a review has read it.
  /review-pr says how a conflict is resolved and when a session merges a PR.
- One logical change per commit. Imperative-mood messages ("Add loop field solver").
- Sign a commit only with a key that is on my GitHub account, and leave it unsigned
  otherwise. Where a machine signs by default with a key of its own, as a cloud
  workspace does, turn that off in the clone: `git config commit.gpgsign false`.
- Never commit secrets, `.env` files, or generated output (write it to `output/`).
  The one exception is the cell outputs of the notebooks in `examples/`, which are
  committed so that the notebooks can be read without running them.