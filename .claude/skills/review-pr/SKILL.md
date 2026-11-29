---
name: review-pr
description: Use when a BForge branch is committed and about to become a pull request, or when an open PR's branch has new commits. Required before opening or updating any PR.
---
The maintainer looks PRs over but does not review them line by line, so this is
the only real review the change gets. Its output is a short report the maintainer
can trust at a glance, which becomes the PR description.

## 1. Fix the range

Review commits, not the working tree. If files that belong to this task are
uncommitted, commit them first as "Before every commit" in CLAUDE.md requires.

Run `git fetch origin main`. The range is `origin/main...HEAD`, also when the PR
is already open; list it with `git diff --stat origin/main...HEAD`.

If the range changes Python files, run the `code-simplifier` agent on those files
once, now, and commit what it changes. The reviewers then see the simplified code.
Do not run it again in follow-up rounds.

## 2. Run the reviewers with fresh context

Launch these agents in parallel. Give each only the range and one sentence on what
the change is for. Do not give them your reasoning, your design or what you
believe is correct: a reviewer that is handed your conclusion returns it confirmed.

- `physics-reviewer`: whenever the range touches `src/` or `tests/`.
- `code-reviewer`: always.

A verdict of `PASS WITH NOTES` from the physics-reviewer means that it confirmed the
physics. Its notes are findings like any other and get one of the outcomes of
step 3.

## 3. Check every finding yourself

A reviewer's report is a claim, not a result. For each finding, reproduce it: run
the numerical check, or read the lines it cites. Each finding then has exactly one
of four outcomes:

- **Not reproduced:** keep it for the report with the evidence that refutes it. A
  physics finding is only refuted by a number or a cited source, never by argument
  alone.
- **By design:** it reproduces, but the approved plan or CLAUDE.md says the
  behaviour is intended. This covers an input whose magnitude is outside the range
  CLAUDE.md requires. Keep it for the report with the line that says so.
- **Must fix:** it reproduces, it is not by design, and at least one of these holds:
  - a result is wrong, or the code raises, for inputs in the range CLAUDE.md
    requires;
  - a CLAUDE.md rule is broken;
  - a docstring or comment states something false;
  - a test would still pass with wrong physics, or an expected value has no stated
    source;
  - an instruction for agents (CLAUDE.md, a skill, an agent file) contradicts
    another or cannot be carried out as written.

  Fix the root cause, then commit as "Before every commit" in CLAUDE.md requires.
  For a finding about behaviour in `src/`, first add a test that would have caught
  it.
- **Minor:** it reproduces, it is not by design, and none of the must-fix
  conditions holds. Do not fix it. Keep it for the report.

A statement about a source is fixed by saying less. Where a reviewer shows that a
sentence is wrong about where a source's numbers come from, when or by whom
something was measured, or how one source relates to another, delete the sentence
or attribute it ("the thesis says"). Do not put another account in its place,
unless you have read that account in the source yourself, and then cite the page
or the figure. Say a thing once: where the same statement stands in a docstring
and in a document, keep it in the document.

If you fixed anything, the fix is unreviewed. Which follow-up round it gets depends
on what the commits added since the previous round change:

- code under `src/`, or an expected value or a tolerance in `tests/`: repeat step 2
  on those commits. Tell each reviewer that this is a follow-up round on fixes: it
  checks what those commits change and does not re-derive what they leave
  untouched.
- prose alone (docstrings, comments, documents, test names): launch the
  `fix-checker` on those commits, and no other reviewer.
- nothing but deleted text and attributions: no round. Name the commit under
  "Review rounds" as one that only deletes.

What a reviewer reports outside the commits of its round is not a finding of that
round. Do not fix it in this pull request: list it under "Needs your attention" as
work to follow.

Run at most three rounds. After the third, fix no further finding: a must-fix
finding from that round stays unfixed and the verdict is `Not ready`.

## 4. Write the report

The final commit must have passed /verify. Every commit on the branch is made
after one, so run it again only if you cannot point to that run. If /verify
changes a file, commit the change. Review that commit in a follow-up round if
fewer than three rounds have run. Otherwise list it under "Needs your attention"
as a commit no round reviewed.

The report has exactly these parts, in this order:

```markdown
## Review

**Verdict:** Ready to merge | Needs your decision | Not ready

**Needs your attention**
- One bullet per item only the maintainer can settle: a design choice the approved
  plan did not cover, anything a reviewer could not verify, a must-fix finding
  left unfixed after the third round, a commit no round reviewed, any check
  exclusion added. A citation the maintainer accepted with the plan is not an
  item. Write "Nothing." if none.
- For your decision: one sub-bullet per finding of a source audit that would change
  a number of the code (a constant, a unit, a range, an input or a model choice),
  with how much it changes the result. A source sheet lists them under "Would
  change a number". Put each one here also when `docs/validation.md` records it: a
  finding recorded only there is one the maintainer does not see. Leave this bullet
  out if no audit ran.

**What changed**
- Two or three bullets in plain language.

**Physics checked**
- One bullet per physics function: the source it cites and whether a reviewer
  opened it or the maintainer accepted it with the plan, what was checked
  independently, and the numbers ("on-axis at z = 0.5 m: expected 4.4959e-07 T,
  got 4.4959e-07 T"). Write "No physics in this change." if none.

**Review rounds**
- One bullet per round: the commits it covered and which reviewers reported
  findings.

**Findings fixed**
- One bullet per must-fix finding, with the commit. Write "None." if none.

**Findings left**
- One bullet per minor finding, with why no must-fix condition holds. Write
  "None." if none.

**Findings rejected**
- One bullet per finding that was not reproduced or is by design, with the
  evidence or the line that says so. Write "None." if none.

**Checks**
- The result of /verify on the final commit, with that commit's short hash. A pass
  means 100% coverage, because the pytest hook fails below that; do not quote any
  other figure.
```

The verdict follows from the parts:

| Verdict | When |
|---|---|
| `Ready to merge` | "Needs your attention" is "Nothing.", every physics function was independently confirmed, and /verify passes. |
| `Needs your decision` | The work is sound but "Needs your attention" has at least one item. |
| `Not ready` | A must-fix finding is unfixed, physics could not be verified, or /verify cannot be made to pass. |

When more than one row applies, the lowest one wins: unverified physics is always
`Not ready`, and it is also listed under "Needs your attention". Physics is
verified when a reviewer derived the result independently and its numbers agree
with the code; a citation accepted with the plan does not make it unverified.
Minor findings do not change the verdict.

## 5. Open or update the PR

Push the branch. If the branch has no PR, open one with `gh pr create`, using the
report as the description, followed only by the attribution line if your
instructions require one. If it has one, replace the description with
`gh pr edit`.

Draft status follows the verdict. A `Not ready` PR is a draft (`--draft` on create,
`gh pr ready --undo` on an open PR); with any other verdict it is not
(`gh pr ready`).

Do not wait for CI, and do not make the draft status depend on it: a run takes
about ten minutes, and the checks of the pull request decide whether it can merge.
Read the state of CI once after the push and report it as it is: passed, failed or
still running.
