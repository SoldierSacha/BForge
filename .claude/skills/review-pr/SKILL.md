---
name: review-pr
description: Use when a BForge branch is committed and about to become a pull request, or when an open PR's branch has new commits, has to take in main, has an answer of the maintainer to record, or can merge. Required before opening, updating or merging any PR.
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
round. Do not fix it in this pull request. List it under "Work to follow", unless it
says that a result of the library is wrong or would change a number: that is an item of
"Needs your attention", whoever found it and wherever.

The limit on rounds counts the session's own attempts to fix what a review found. A
review is the first round on its commits and the follow-up rounds on their fixes, and
it has at most three rounds. After the third, fix no further finding: a must-fix
finding from that round stays unfixed and the verdict is `Not ready`. Only the
maintainer allows a fourth.

Each thing that the maintainer asks for has a review of its own. The task is one. A
change that the maintainer asks for after a report is another: its commits are
reviewed by what they change, as the list above says of a fix, and their rounds are
counted from one.

A commit that fixes no finding uses no round, and is still checked by what it changes:
a merge of `main` as step 6 says, a record of an answer as step 7 says.

## 4. Write the report

The final commit must have passed /verify. Every commit on the branch is made
after one, so run it again only if you cannot point to that run. If /verify
changes a file, commit the change. Review that commit in a follow-up round if
its review has had fewer than three. Otherwise list it under "Needs your attention"
as a commit no round reviewed.

The report has exactly these parts, in this order:

```markdown
## Review

**Verdict:** Ready to merge | Needs your decision | Not ready

**Needs your attention**
- One bullet per item that the maintainer has to settle before the pull request
  merges, because the session cannot or may not settle it. That is whatever says
  that a result of the library is wrong or would change a number; a choice that the
  approved plan did not make; whatever the report states and no reviewer could
  verify; and every departure from this process: a must-fix finding left unfixed
  after the third round, a commit no round reviewed, any check exclusion added, a
  conflict the session did not resolve, a pushed merge commit that fails a check. A
  hold that the maintainer put on the pull request is an item until what it waits for
  has happened. A citation the maintainer accepted with the plan is not an item. Write
  "Nothing." if none.
- For your decision: one sub-bullet per finding of a source audit that would change
  a number of the code (a constant, a unit, a range, an input or a model choice),
  with how much it changes the result. A source sheet lists them under "Would
  change a number". Put each one here also when `docs/validation.md` records it: a
  finding recorded only there is one the maintainer does not see. Leave this bullet
  out if no audit ran.

**Work to follow**
- One bullet per thing that is work for another pull request and needs no decision
  before this one merges: what a reviewer reported outside its round, a refinement,
  a wider comparison. Say what it is and where it was found, so that an issue can
  be opened from the bullet alone. Write "None." if none.

**What changed**
- Two or three bullets in plain language.

**Physics checked**
- One bullet per physics function: the source it cites and whether a reviewer
  opened it or the maintainer accepted it with the plan, what was checked
  independently, and the numbers ("on-axis at z = 0.5 m: expected 4.4959e-07 T,
  got 4.4959e-07 T"). Write "No physics in this change." if none.

**Review rounds**
- One bullet per round: the commits it covered and which reviewers reported
  findings. Where the maintainer asked for a change after a report, say which
  review each round belongs to.
- One bullet per commit that used no round, with how it was checked: a merge of
  `main`, a record of an answer, a commit that only deletes.

**Findings fixed**
- One bullet per must-fix finding, with the commit. Write "None." if none.

**Findings left**
- One bullet per minor finding, with why no must-fix condition holds. Write
  "None." if none.

**Findings rejected**
- One bullet per finding that was not reproduced or is by design, with the
  evidence or the line that says so. Write "None." if none.

**Checks**
- The result of /verify on the final commit, with that commit's short hash. If
  /verify left the tests out for that commit, the short hash of the last commit on
  which it ran them. A pass of the tests means 100% coverage, because the pytest
  hook fails below that; do not quote any other figure.
- The state of CI on the final commit, as step 5 reads it: passed, failed or
  still running.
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
Minor findings and work to follow do not change the verdict.

## 5. Open or update the PR

Push the branch. If the branch has no PR, open one with `gh pr create`, using the
report as the description. If it has one, replace the description with
`gh pr edit`.

The description is the report and nothing else. No line follows it that says who or
what wrote it: `.claude/settings.json` turns that line off, and a session that does
not read the settings leaves it out all the same. Read the description back after
writing it. If the tool that wrote it added such a line and the session cannot take
it out, say so in the last lines of the session, so that the maintainer removes it.

Draft status follows the verdict. A `Not ready` PR is a draft (`--draft` on create,
`gh pr ready --undo` on an open PR); with any other verdict it is not
(`gh pr ready`). A pull request that the maintainer has put on hold is a draft too,
whatever its verdict, until what it waits for has happened: a draft cannot be
merged by mistake.

Do not wait for CI, and do not make the draft status depend on it: a run takes
longer than a session should sit idle, and the checks of the pull request decide
whether it can merge. Read the state of CI once after the push and write it into
"Checks" as it is: passed, failed or still running.

## 6. Take in `main` when the branch needs it

A branch takes in `main` when it conflicts with it, or needs a change that landed
there. Run `git fetch origin main`, save the output of
`git diff -U0 origin/main...HEAD`, and merge `origin/main` into the branch. Do not
rebase a branch that a review has read: a rebase gives every reviewed commit a new
hash, and the report names commits that no longer exist.

Resolve a conflict yourself only where the resolution decides nothing: both sides
added lines, and the result keeps every line of both, those of `main` first, with
no line reworded, moved or dropped. The numbers in the headings of a section that
the branch adds to `docs/validation.md` are no decision: a new section is cited by
its label, so its headings take the next free numbers. Every other conflict is the
maintainer's. Stop before committing the merge, and say where it fell and what each
side holds.

A merge without a conflict can still fail a check, because `main` changed something
that the branch relies on. What the branch then needs in order to pass goes into the
merge commit, so that every commit passes: make the adaptation before the merge is
committed (`git merge --no-commit origin/main`), or amend the merge commit while it
has not been pushed. The adaptation is unreviewed. Have it read as step 3 has a fix
read, by what it changes: the reviewers read what the merge commit changes beyond its
two parents, which `git show --remerge-diff` prints for it.

A merge commit that has been pushed is made again only at the maintainer's word.
Until then, what the branch needs in order to pass is a commit of its own, and the
report names the merge commit and the check that it fails, as an item of "Needs your
attention".

The merge is a commit, and it is checked like one:

- Run /verify before pushing it. What the merge commit changes on the branch is all
  that `main` brought in, and the adaptation if it holds one, so the tests run unless
  every file of that is prose.
- Run `git diff -U0 origin/main...HEAD` again and compare its added and removed
  lines (those that begin with `+` or `-`) with the output saved before the merge.
  If they are the same and the merge commit holds no adaptation, the merge changed
  nothing of what the branch adds, and no reviewer reads it. If they differ, the
  difference is unreviewed: have it read as step 3 has a fix read, by what it changes.
- Write the report again from step 4, and update the PR as step 5 says: the range,
  the final commit and its checks have changed.

## 7. Record the maintainer's answers

An answer of the maintainer is a decision. Record it as CLAUDE.md says under
"Decisions", in the pull request that asked, so that it reaches `main` with what it
is about.

- An answer that asks for a change is recorded in the commit that makes the change.
  The change is a new thing that the maintainer asked for, so step 3 gives its
  commits a review of their own.
- Answers that change nothing else are recorded together, in one commit of
  documents alone. That commit is new text, so the `fix-checker` reads it.
- No pull request is opened only to record an answer, or to confirm one.

Then write the report again from step 4, and update the PR as step 5 says. An
answered item leaves "Needs your attention", and "Review rounds" names the commit
that records the answer.

A session answers in the maintainer's place only when the maintainer has said that
it may, and only an item that bears on no result. An item that says a result of the
library is wrong, or whose answer would change a number, waits for the maintainer,
and the pull request stays open with its verdict. An answer given in the
maintainer's place is recorded as one, and stands as the maintainer's, for step 8
too, until the maintainer confirms or changes it. That is then added to the same
file by the pull request that is open at the time, or by the next one. Such an answer
is never the word that step 6 asks for before a pushed merge commit is made again:
that word is the maintainer's own.

## 8. Merge

A session merges a pull request only when nothing waits for the maintainer: the
verdict is `Ready to merge`, or the maintainer has answered every item of "Needs
your attention" and step 7 has recorded the answers. After the answers the verdict
can still be `Not ready`, where the maintainer accepted an item as it stands. The
pull request is then a draft, and `gh pr ready` comes before the merge. A pull
request on hold does not merge.

Merging is one act, and how it is done follows from the state of the pull request
at that moment. Read it with
`gh pr view --json isDraft,mergeable,mergeStateStatus,statusCheckRollup`, then:

- The checks are still running: `gh pr merge --auto --merge`. GitHub merges the
  pull request when the required check passes.
- The checks have passed: `gh pr merge --merge`. GitHub refuses auto-merge on a
  pull request that has nothing left to wait for, and merging it directly is the
  same act.
- A check has failed: do not merge. Fix the cause as step 3 fixes a must-fix
  finding.
- The branch conflicts with `main`: step 6, then read the state again.

A merge commit is the method in each case, as for every pull request on `main`. The
required check decides whether a pull request can merge, so never wait for a run,
and never merge in a way that passes over that check.

A pull request with auto-merge armed stays open when `main` moves into conflict
with it, and nothing reports that. Read the state again whenever the session is
back on the task, and end by saying what the pull request waits for.

Auto-merge stays armed only while nothing waits for the maintainer. When an item of
"Needs your attention" arises after it was armed, such as a pushed merge commit that
fails a check, disarm it with `gh pr merge --disable-auto` before pushing anything
else, so that GitHub cannot merge the pull request before the maintainer has seen the
item.
