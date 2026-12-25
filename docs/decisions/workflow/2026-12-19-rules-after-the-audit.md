# The rules of the workflow after its audit

Decided 2026-12-19, by the maintainer, who had named the proposals on 2026-12-15: the
process files take eight rules from an audit of the workflow, in one pull request,
because the files have to change together. The audit covered the 25 pull requests merged
from 59 to 102, between 2026-12-06 and 2026-12-15, and proposed nine changes. Each rule
is written as a principle and not as a list of cases, so that a case nobody foresaw falls
under a rule that exists. `CLAUDE.md`, the three skills and the agent files hold the
rules. This file holds what was decided and why.

1. **A decision has a file of its own.** A branch records a new decision in a file
   that it creates, so that two branches that each record one cannot conflict there.
   Of the 25 pull requests, 23 added to `docs/decisions/release-3.md`, and 21 of those
   at its end. The audit counted ten conflicts in those ten days, on nine merges of
   `main` and one rebase, and nine of the ten fell in that file. The records that
   exist stay as they are.
2. **A new section of the validation record is cited by a label.** A number moved
   when another branch added a section first, and three branches had to renumber
   theirs, two of them down to a docstring and the tests. The label has the form that
   the decisions on the documentation fixed on 2026-12-15, which are on the branch
   `docs-site`: one line above the heading, `(validation-words-about-the-subject)=`.
   The sections that the record had before this rule keep their citations by number.
   The documentation converts them all at once, as those decisions say.
3. **A branch takes in `main` by a merge, and the merge is checked.** A rebase gives
   reviewed commits new hashes. A session resolves a conflict itself only where the
   resolution decides nothing, and every other conflict is the maintainer's. No file
   said any of this, and by the audit's count eight of the ten resolutions merged
   with no review.
4. **A session merges only when nothing waits for the maintainer.** How it merges
   follows from the state of the pull request at that moment, because GitHub refuses
   auto-merge on a pull request that has nothing left to wait for. The required check
   decides in every case.
   A pull request that the maintainer has put on hold is a draft and does not merge.
5. **Work that can follow does not stop a merge.** It has a part of its own in the
   report. Whatever says that a result of the library is wrong, or would change a
   number, still needs the maintainer, wherever it was found.
6. **An answer of the maintainer is recorded in the pull request that asked.** A record
   is new text and is checked as such, and no pull request is opened only to record or
   to confirm an answer. A session answers in the maintainer's place only where the
   maintainer has allowed it, and only an item that bears on no result. Anything that
   would change a number waits for the maintainer.
7. **A check runs when the commit can change its result, and once.** The tests are the
   one check that takes long, so they are the one that /verify leaves out, for a commit
   of prose that nothing runs and no test opens. A commit no longer runs them a second
   time, and the code reviewer does not run them a third. CI is unchanged: it runs every
   check on each push, and nothing merges before it has passed.
8. **The limit of three rounds counts a session's own fixes.** Each thing that the
   maintainer asks for has a review of its own with its own count, as the maintainer
   ruled at pull request 71. A merge of `main` and a record of an answer are checked
   and use no round.

Four statements of the process files were wrong and are corrected with these rules. The
review skill said that a CI run takes about ten minutes: the 21 runs that GitHub records
on pull requests from 2026-12-15 to 2026-12-19 took 21 to 40 minutes. It asked for the
state of CI in a report that had no place for it. Its limit of three rounds contradicted
the ruling at pull request 71. And `CLAUDE.md` described the project by its first
release, magnetic field calculations, while release 3 is under way. That sentence is
removed, and the paragraph points to the roadmap of `docs/investigation.md`, which says
what each release delivers.

One proposal of the audit is not decided: to run the tests in parallel with
`pytest-xdist`. It would add a dependency, and the maintainer asked first for one run of
the tests with `--durations` and a report of where the time goes.

Two changes of the workflow are planned and are not part of this pull request. The
labels of the validation record get a check when the documentation site lands: its build
for the files that the site shows, and a script for the others. A contributing guide is
written once there are contributors from outside.

## What the maintainer answered at pull request 111

- Decided 2026-12-19, by the maintainer: a figure in a process file goes stale, as
  "about ten minutes" did. The review skill therefore gives no run time of CI, and says
  only that a run takes longer than a session should sit idle. This record keeps its
  dated figures.
- Decided 2026-12-19, by the maintainer: `README.md` is corrected in the same pull
  request, because it described the project by its first release as `CLAUDE.md` did.
  Its sentence is removed, and it points to the roadmap too.
- Decided 2026-12-19, by the maintainer: `CLAUDE.md` says which functions its rule on
  JAX covers. It said that every public function can be differentiated, vectorized and
  compiled by JAX, which is not true of `read_makegrid_coils`, `optimize`, `assemble`
  or the constraint functions. The rule is for the public functions that compute a
  quantity, and the README says the same of its functions.
- Decided 2026-12-19, by the maintainer: the description of a pull request is the report
  and nothing else, with no line that says what generated it. `.claude/settings.json`
  turns that line off, and the review skill now says so too, where every session reads
  it.
- Decided 2026-12-19, by the maintainer: step 8 of the review skill stands as written.
  A session merges on `Ready to merge` with no further word from the maintainer, and on
  the maintainer's answers otherwise.
- Decided 2026-12-19, by the maintainer: the two rules that go beyond the audit stand.
  A pull request that the maintainer put on hold is a draft, and its hold is an item of
  the report. An answer that a session gives in the maintainer's place stands for the
  merge step until the maintainer confirms or changes it.
- Decided 2026-12-19, by the maintainer: pull request 111 stays on hold until the pull
  request of issue 84 has merged. The maintainer set the hold earlier that day, with the
  request for the pull request, so that the reviews under way finish under the process
  that they started with.
- Decided 2026-12-19, by the maintainer: a commit is signed only with a key that is on
  the maintainer's GitHub account, and is otherwise left unsigned. `CLAUDE.md` says so
  in its rules on Git. The 16 commits that this pull request had were signed with a key
  of the cloud workspace that made them, which is not on that account, so GitHub marked
  them Unverified, while the maintainer's own commits are unsigned. They were made
  again unsigned, each with the tree, the message, the author and the dates that it
  had. The maintainer allowed that rewrite as an exception to the rule that a branch is
  not rebased once a review has read it.
- Decided 2026-12-19, by the maintainer: the derivative that the second review found to
  be `nan` is not corrected in this pull request, which changes no code. Issue 112
  records it, in the maintainer's words. `jax.grad` of `curve_set_coil_distance` and of
  `winding_pack_set_coil_clearance` with respect to `smoothing_length` returned `nan`.
  The maintainer's answer: "The cause is in the smooth functions, not in clearance.py,
  and a fix there covers every caller." Added 2026-12-25: pull request 127 corrected
  the derivative of the smooth minimum, and issue 112 is closed.
- Decided 2026-12-20, by the maintainer: where a merge of `main` has no conflict but
  fails a check, because `main` changed something that the branch relies on, the
  adaptation goes into the merge commit, so that every commit passes, and the reviewers
  read what the merge commit changes beyond its two parents. Step 6 of the review skill
  says so.
- Decided 2026-12-20, by the maintainer: a merge commit that has been pushed is made
  again only at the maintainer's word. Until then the fix is a commit of its own, and
  the report names the merge commit and the check that it fails, as an item for the
  maintainer. Step 6 of the review skill says so, and the form of the report lists
  such a merge commit among its items.
- Decided 2026-12-20, by the maintainer: two rules beside the one above, which a
  reviewer found missing and the session put to the maintainer. Auto-merge stays armed
  only while nothing waits for the maintainer, and a session disarms it when an item
  arises after it was armed. An answer that a session gives in the maintainer's place
  is not the maintainer's word to make a pushed merge commit again. Steps 8 and 7 of
  the review skill say so.
- Decided 2026-12-25, by the maintainer: the hold on pull request 111 is over, since
  pull request 126, of issue 84, has merged. The branch takes in `main` by a merge, as
  step 6 of the review skill says, and its statements are checked against the `main` of
  that day.
- Decided 2026-12-25, by the maintainer: the session marks pull request 111 ready and
  merges it itself, with a merge commit, when GitHub's checks are green. That is the
  maintainer's word for the merge. The session does not wait for the line that a tool
  adds below the description, which is taken out afterwards. It stops only if a check
  fails that the merge of `main` does not explain, or if a rule has to change. The
  report still listed, as an item, a command of step 8 that no reviewer could run. The
  word was given with it listed, and the report now has it under "Work to follow".
