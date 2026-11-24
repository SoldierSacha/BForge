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
The range is `main...HEAD`; list it with `git diff --stat main...HEAD`.

## 2. Run the reviewers with fresh context

Launch these agents in parallel. Give each only the range and one sentence on what
the change is for. Do not give them your reasoning, your design or what you
believe is correct: a reviewer that is handed your conclusion returns it confirmed.

- `physics-reviewer`: whenever the range touches `src/` or `tests/`.
- `code-reviewer`: always.

## 3. Check every finding yourself

A reviewer's report is a claim, not a result. For each finding, reproduce it: run
the numerical check, or read the lines it cites.

- **Confirmed:** fix the root cause and add a test that would have caught it, then
  commit the same way.
- **Not reproduced:** keep it for the report with the evidence that refutes it. A
  physics finding is only refuted by a number or a cited source, never by argument
  alone.

If you fixed anything, repeat step 2 on only the commits added since the previous
round, since a fix is unreviewed code. Stop after three rounds: if confirmed
findings are still appearing, the verdict is `Not ready`.

## 4. Write the report

Run /verify on the final commit first. The report has exactly these parts, in this
order:

```markdown
## Review

**Verdict:** Ready to merge | Needs your decision | Not ready

**Needs your attention**
- One bullet per item only the maintainer can settle: a design choice, anything a
  reviewer could not verify, any check exclusion added. Write "Nothing." if none.

**What changed**
- Two or three bullets in plain language.

**Physics checked**
- One bullet per physics function: the source it cites, what was checked
  independently, and the numbers ("on-axis at z = 0.5 m: expected 4.4959e-07 T,
  got 4.4959e-07 T"). Write "No physics in this change." if none.

**Findings fixed**
- One bullet each, with the commit. Write "None." if none.

**Findings rejected**
- One bullet each, with the evidence. Write "None." if none.

**Checks**
- The result of that /verify run. A pass means 100% coverage, because the pytest
  hook fails below that; do not quote any other figure.
```

The verdict follows from the parts:

| Verdict | When |
|---|---|
| `Ready to merge` | "Needs your attention" is "Nothing.", every physics function was independently confirmed, and /verify passes. |
| `Needs your decision` | The work is sound but "Needs your attention" has at least one item. |
| `Not ready` | A confirmed finding is unfixed, physics could not be verified, or /verify fails. |

When more than one row applies, the lowest one wins: unverified physics is always
`Not ready`, and it is also listed under "Needs your attention".

## 5. Open the PR

Push the branch and open the PR with `gh pr create`, using the report, unedited, as
the description. Add `--draft` when the verdict is `Not ready`. When the branch
later gets new commits, run this skill again and replace the description with
`gh pr edit`.
