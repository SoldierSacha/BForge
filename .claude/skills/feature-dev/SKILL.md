---
name: feature-dev
description: Use when adding or changing library behaviour in src/ of BForge, such as a new field solver or a change to an existing public function. Not for tooling, documentation or small fixes.
argument-hint: Feature description
---
Build one library feature, from request to pull request. The maintainer approves the
plan once and later looks the PR over without reviewing it line by line, so the
plan is the one point where a wrong formula or design is cheap to catch.

Feature request: $ARGUMENTS

## 1. Understand

Work on a descriptively named branch off `main`. Create one even if the session
starts on an auto-named worktree branch. Read the request, the code it touches
and the decisions of the release it belongs to, in `docs/decisions/`. `src/bforge` is small, so read it directly and search it for helpers to
reuse before planning new ones. Launch one `Explore` agent only if the answer
needs a search across more files than you can read yourself.

## 2. Specify the physics

For each physics function the feature adds or changes, write down before any code:

- the equation, and its source (textbook with equation number, or DOI). Prefer a
  source that can be opened from a session. Mark one that cannot, such as a
  textbook, as "citation to confirm";
- every argument and return value, with SI unit and array shape;
- the reference cases the tests will check, each with its expected value and where
  that value comes from. Include at least one closed-form or limiting case that a
  wrong prefactor or sign would fail, and each invariant CLAUDE.md lists that
  applies. Name any that does not apply, and why;
- the behaviour at singular points.

If you cannot find a citable source for an equation, stop and say so. Do not
derive one silently.

A fit, a correlation or a table of constants is audited before it is planned. For
each such source, launch the `source-auditor` agent with the citation and what the
feature takes from it. It reads the source and returns a source sheet: where each
constant is printed, whether the printed constants reproduce the source's own
figures and examples, where its data stop and what the quantity is per. It saves the
sheet in `validation/audits/` and the scripts it names in
`validation/audits/<source>_checks/`, which are committed with the feature. Take the
constants, the range and the reference cases of the plan from the sheet. If the
sheet says `INCONSISTENT` or `CANNOT OPEN`, or lists a finding under "Would change a
number", put that to the maintainer as a question of the plan. An identity that
follows from a law (Ampère's law, the Biot-Savart law) needs no audit.

## 3. Get the plan approved

Present one plan, not alternatives:

- the public names and signatures to add or change;
- the physics specification from step 2, with the source sheet of each audited
  source;
- the files to create or change, and the existing helpers to reuse;
- any new dependency the feature needs;
- any question only the maintainer can answer, each with your recommended answer.

Then stop and wait. This is the only approval gate for the design: do not ask
about it again unless the plan itself has to change. Listing a dependency in the
plan is how you ask for it, as CLAUDE.md requires. A dependency the plan did not
list, and any silenced check, still need their own ask when they come up.

Approving the plan also accepts each citation marked "citation to confirm". Say
so when you present the plan, so the maintainer checks those against the source
then: no reviewer can.

## 4. Build test-first

1. Write the tests from the reference cases in step 2, taking each expected value
   from its source. Run them and watch them fail.
2. Implement until they pass. Never change an expected value to make a test pass:
   when the code and the reference disagree, the code is wrong until shown
   otherwise.
3. Record what the feature decided as CLAUDE.md says under "Decisions", each
   decision in a file of its own: a choice the plan made, a limit of the model, what
   a validation found.
4. Commit as "Before every commit" in CLAUDE.md requires.

## 5. Review and hand over

Follow "Before every PR" in CLAUDE.md, which runs /review-pr and opens the PR.
Finish with two lines for the maintainer: the verdict and the PR link, with what the
PR waits for if it has not merged.
