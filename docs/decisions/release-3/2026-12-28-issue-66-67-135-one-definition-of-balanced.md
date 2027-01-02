# Issues 66, 67 and 135: one definition of "balanced"

Decided 2026-12-28, by the maintainer: rule 4 of the plan for issues 66, 67, 76, 77, 129, 135
and 136, which was put to the maintainer on 2026-12-27, is approved with the answers below, and
is a pull request of its own, from `main` once the pull request of the other five rules is
merged. That one has its file,
`docs/decisions/release-3/2026-12-28-issue-76-77-129-136-what-ends-a-run-of-the-refinement.md`.
[`validation-one-definition-of-balanced`](#validation-one-definition-of-balanced) has the
record of every entry below.

**The definition.** A point is balanced if some point within the tolerance of it has valid
multipliers that balance the gradient there. As a program, the unknowns are the multipliers
`m` of the working set and a move `d` of the free variables, in scaled variables, with

- `|d_j| <= 1e-7` for a free variable, within its limits, and no move of a variable that a
  limit holds;
- `m_i >= 0` for an inequality;
- for a free variable `j`: `|g_j + (L d)_j - (J^T m)_j| <= rho_j`;
- for a variable `j` that a limit holds: the same expression, with the sign of its limit,
  `>= -rho_j`.

`g` and `J` are the gradients at the point, `L` the second derivatives of the Lagrangian
there with the multipliers that the refinement reports, and `rho_j` what row `j` may be off.
Every coefficient is a derivative as it is computed: none comes from a factorization.

**Where it is asked.**

1. The ranges of the multipliers are the ends of each multiplier over the program. A point
   that is not balanced has `nan`.
2. Where `refine` is about to report a point as converged, as the answer to question 3 below
   has it.
3. The multipliers that are reported: where those of the model are not valid and the program
   has a point, those of that point which differ least from the model's.

**How it is computed.** In exact rational arithmetic on those rows. The plan had it "with no
solver of linear programs, as the decision of 2026-12-06 has it" (`docs/decisions/release-3.md`):
that decision took the ends of the ranges away from a solver that works in floating point,
and the simplex method below is a solver in rationals. In three steps, the first that
settles it. The multipliers alone, with no move: where today's test passes that is today's
program, and the search that exists (`_furthest`) gives its ends, as it does today. Then
the certificate that the refinement has at hand, its multipliers with a step, checked
against every row: one pass over the rows at any size. Then the whole program by a rational
simplex with Bland's rule, where it is small. Beyond a size it is not asked. The plan had
every range that is a number stay that number: the entries below have the two cases in
which one does not, the second case of issue 66 and a converged point that is not balanced.

**The maintainer's answers to the questions of the plan that are of this rule.**

- Question 1, whether the move may leave the constraints and must leave a held variable on its
  limit: yes to both.
- Question 2, what a row may be off: the larger of 64 roundings of the row's own terms and 64
  roundings of the value of the minimized quantity and of its terms, which is the measure of
  rule 1 for a slope.
- Question 3, what becomes of a point that passes the second-order test and is not balanced.
  The plan had it not converged. The maintainer: it is no veto. As issue 101 decided for its
  proof, a point is left only with a lower one in hand. The refinement tries the move that
  the program lacks. If that lowers the quantity, it goes on. If not, the point stays
  converged as today, its ranges are `nan`, and the docstring says what that means.
  Otherwise, in the maintainer's words, start 4 of `tangled` 82 would be a right result lost.
- Question 4, where the working set gives another curvature for other multipliers, with which
  the program is not linear: the ranges are `nan` there. As built, it is the program that is
  not asked there, and the ends that the search gives at such a working set stay: the entry
  of 2026-12-31 below has why.
- Question 7, whether the search for the ends gives way to the rational simplex: not in this
  release. `_furthest` stays, and its retirement is a line of issue 39.
- The size beyond which the exact program is not asked is a number of variables and of rows,
  never a time, so that a result does not depend on the machine.
- The bar is that of the pull request of the other five rules, with lines 4 to 7 of the plan:
  the validation record has it as it was written before any case was run.

**Added 2026-12-31, with pull request 147.** What the build settled itself, each with its
numbers in the validation record.

- *The size.* The exact program is asked where it has at most 16 unknowns, which are the
  multipliers of the working set and the moves of the free variables, and at most 64
  conditions. The families of the bars have at most 12 and 36. On programs made for the
  timing, a solve takes 0.19 s at 15 unknowns and 51 conditions, 0.88 s at 20 and 68, 7.4 s
  at 30 and 102, and did not end in 17 minutes at 61 and 241, which is a kept expansion of a
  coil problem.
- *The certificate.* The multipliers that the refinement has at hand are checked with the
  move that they ask for: the move of the free variables that leaves the least pull along
  them, found by least squares in floating point and then checked against every condition in
  rationals. The plan had named the step to the stationary point of the model, which keeps
  the constraints and is another step: the multipliers at hand pass with it at fewer of the
  converged results. The plan had the certificate at any size. With no veto nothing follows
  from it beyond the size at which the program is asked, and it is not made there. Whether
  gradients that count as independent depend on one another to the letter is not asked
  beyond that size either: the
  first round of the review found that rank asked at any size, at a cost of 26 s for 60
  gradients along 400 variables.
- *The move that the program lacks* is the shortest move with which the program has a point,
  by its largest component, within the limits: one more solve, with the reach of the move as
  an unknown in the place of the tolerance. It is tried as a move of the model of the working
  set, whole or in part, with the constraints restored at its end as after any move.
- *"If that lowers the quantity"* is asked of the trial to the letter: the quantity at its
  end is lower by more than 8 roundings of its two values. A trial of the refinement also
  takes a move whose fall its model cannot see, if the quantity does not rise along it,
  which would leave a verified point with no lower one in hand.
- *The multipliers that are reported* are replaced only where the ends are those of the
  program. Where the search gives the ends, the multipliers are today's to the last digit,
  and so is every end, unless the point is not balanced: every end is then `nan`. "Differ
  least" is by the largest difference over the multipliers of the working set.
- *An end that the search does not resolve stays `nan`.* The program could give it where it
  is small. It takes every derivative to the letter, and where a rate is the rounding of a
  difference it bounds, at some very large value, a multiplier that nothing bounds: the
  search counts such a rate as zero, which is why it was written, and leaves the end open
  where it cannot tell. The program is asked for the ends only where the search is not
  made: where the multipliers at hand do not pass its test, where it cannot be told which
  gradients depend on which, and where gradients that count as independent depend on one
  another to the letter.
- *Another curvature for other multipliers.* The plan had every range that is a number
  stay that number, and the answer to question 4 has the ranges `nan` at such a working
  set. The search gives every end as a number there at `74bb98b`, at 49 of 56 converged
  results on the seeds tried. Those numbers stay, and the program is not asked: the other reading turns
  them to `nan`. This was put to the maintainer with the pull request, and the entry of
  2027-01-01 below has the answer.
- *A curved constraint.* The program has the second derivatives of the Lagrangian with the
  multipliers that the refinement reports, as the plan wrote it. Where a constraint of the
  working set has a second derivative along a free variable, the ends over that program
  depend on which multipliers were given: the first round of the review of the pull request
  found them 1e4 times too narrow in a case by hand. The program is not asked for the ends
  there, nor for the multipliers to report: the ends are `nan`, or what the search gives, or
  the multiplier given where gradients count as independent. The entry of 2027-01-01 below
  changes the last of the three.
  That is the answer to question 4 taken further than the test of rule 2 takes it. Whether a
  point is balanced is still asked of the program there.
- *Gradients that depend on one another to the letter* where the refinement counts them
  independent, the second case of issue 66: the ranges ask it in rational arithmetic, and are
  those of the program there, where the program is asked for the ends. Elsewhere the
  question is not asked, and each range is the multiplier given, as before. The entry of
  2027-01-01 below changes where the question is asked. The refinement
  keeps its own test, as the decision of 2026-12-07 has it.

**Decided 2027-01-01, by the maintainer**, on what pull request 147 put to them. The missing
move and one case of the curved constraints change, and the rest stays as it was built.

1. *The allowance for the ends of the ranges: as built.* The larger allowance of question 2
   decides whether a point is balanced, which is what `refine` asks, and the ends of the
   ranges are found with the roundings of each pull's own terms alone. Where only the larger
   allowance gives the program a point, and the ends are those of the program, the point is
   balanced and those ends are `nan`. One argument of `_balance_program` holds the
   difference. The maintainer: the answer of 2026-12-28 was wrong for the ends. In the first
   case of issue 66 the first end is -204800 with each pull's own terms, whatever the cost
   is, and with the larger allowance it goes from -2.6e11 to -3.2e16 when the cost is 1e15.
   Computed again with the pull request: the value there and its terms come to 1.6e10, where
   the terms of a pull come to 2.5e-10, and with the larger allowance the first end is
   -2.58e11 as the test writes the case, -1.29e11 with a cost that is zero at the point, and
   -1.6e16 with 1e15 added to the cost. It is -3.2e16 where the terms of the cost come to
   1e15 as well as its value.
2. *The missing move: its direction first, as far as the limits allow.* In the place of the
   answer to question 3 of 2026-12-28, which had the refinement try the move that the program
   lacks: the direction of that move is first tried as far as the limits of the variables
   allow, in the parts in which any move is tried, and then the move itself. The rest of that
   answer stands: it is no veto, a point is left only with a lower one in hand, and one that
   stays is converged with ranges that are `nan`. With the move alone, two results that were
   converged at `74bb98b` are lost on the seeds of issue 135, on seed 10000145 of `tangled`.
   Each run passes the test nine and ten times, is not balanced each time, and takes the
   missing move. The quantity falls from one such point to the next by 4e-13 to 2e-10, down a
   slope that the ordinary step does not see, until the limit on the steps of the search of
   issue 101 ends the run, not converged, lower than where it was converged before. The
   maintainer built the variant on Linux and ran 7,600 starts: 3,600 of `tangled`, on seeds
   10000000 to 10000149, 30000000 to 30000149 and 40000000 to 40000299, and 4,000 of the
   other ten families. The maintainer's numbers: the rule as it was built loses two, starts
   0 and 5 of `tangled` 10000145, the variant loses none, and those two converge after 21
   and 23 steps, 9.4e-8 and 3.5e-8 lower than on `main`. Run again with the pull request, on
   macOS on arm64, on those 3,600 starts of `tangled`: the rule as it was built loses starts
   0 and 4 of that seed and no other, the variant loses none, and those two converge after
   18 and 14 steps, 4.5e-8 and 8.5e-8 lower. The validation record has that run.
3. *Another curvature for other multipliers: as built.* The numbers that the search gives at
   such a working set stay, in the place of the `nan` of the answer to question 4, and the
   program is not asked there. The maintainer: a range is over the multipliers that balance
   the gradient, and curvature has no part in that.
4. *A curved constraint: as built, and `nan` in the case that was left.* Where a constraint
   of the working set has a second derivative along a free variable, the program is not
   asked for the ends. Gradients that count as independent were not asked there whether they
   depend on one another to the letter, and each range was the multiplier given. They are
   now asked wherever the program is asked, `_is_asked` in the place of `_are_ends_asked` in
   `_multiplier_ranges`, and where they depend on one another beside such a constraint every
   end is `nan`. The maintainer: a range of a single number is wrong there. In the test of
   the case a curvature of 1e-9 turned "up to 3, from -1, from 0" into "exactly -1, 3 and
   4".
5. *Issue 66 is closed with the pull request.* Two things are left of it. Ends of the
   search that are off by parts in a million are issue 148, which is accepted:
   `docs/decisions/release-3/2027-01-01-issue-148-ends-of-the-search-where-units-are-far-apart.md`.
   And beyond the size at which the program is asked, or where the working set gives another
   curvature for other multipliers, gradients that count as independent are not asked whether
   they depend on one another to the letter: the second case of the issue keeps the
   multiplier given as each range there. The validation record has it among the limits that
   are known.
6. *Issue 149 is cured in the same pull request.* `_multiplier_ranges` raised an error of
   the singular value decomposition for a chain of gradients with entries of 1e-30 and 1e30.
   The maintainer: the cause is in `_scaling`, whose decomposition is given rates that have
   overflowed. It is given zeros for a set with a rate that is not finite, and that set a
   ratio of 0, so that it counts as not solved. The case of the issue then returns 0 for
   every lower end, and 1e60, 1e120, 1e180, 1e240, 1e300 and `nan` for the upper ones.
7. *The bar is run once more, on new seeds.* Lines 1 to 6 and line 8 are as before. In line 2,
   "ten gained for each one lost" cannot be met by a rule that gains none by its design. In
   its place: at most 1 in 1,000 is lost, each lost run ends lower than before, and the
   judge finds a lower point beside each old result. Line 7 has only the recoveries. The
   case of 60 variables and the coils of section 19.2 are beyond the size at which the
   program is asked, and the cure of issue 149 changes nothing where the rates are finite:
   the record says so in the place of running them.
8. *How it ends.* One review of the new commits, and up to three more rounds for findings
   that must be fixed. The session merges the pull request when the bar holds, the review is
   through and the checks are green, and stops for the maintainer only if line 2 fails in
   this form, or if the end of a range is a wrong number.

Three issues were decided the same day without a change of the code, each in a file of its
own in this folder: 145, 146 and 148.

**Added 2027-01-01, with pull request 147.** What the build of those answers settled itself.

- *Where the rates of issue 149 are not finite.* The rates that `_scaling` is given are
  finite in the case of the issue, and in the call that raised so are the units of each
  unknown and of each condition. In one set of that call the product of the units of an
  unknown and of a condition underflows to zero, and a rate of zero over it is not a
  number. The zeros and the ratio of 0 are
  for a set with a rate that is not finite in its units. No rate is infinite in its units in
  this case.
- *The warnings of that case.* On its way the case raised NumPy's warnings of an overflow,
  of a division by zero and of an invalid value from four functions of the search, which
  the tests turn into errors. `_multiplier_ranges` now finds which gradients depend on
  which, and the ends, with those three flags ignored, as the search of `feasible_point`
  runs. A flag changes no number. The first commit of the answers had the two calls of the
  search for the ends under them alone: the review found the same warnings where the
  dependence is found.
- *How line 2 of the bar is read.* `optimizer_gained_and_lost.py total` decides line 2 in
  its first form, 1 in 200 and ten gained for each one lost, and is not changed: it fails
  for any loss while none is gained. Where it counts a loss, the three things of the new
  form are read from its output: the count, and for each lost result the line that the
  script prints, which has what the cost changes by and what the judge finds beside the old
  result.

**Put to the maintainer on 2027-01-01, after the review of those answers.** The maintainer
had asked to be told, before the pull request merges, if the end of a range is a wrong
number. The physics review of the commit of the answers found one. Chains of 8 to 10
equalities with entries of 1e-30 and 1e30, of 9 and 10 with 1e-25 and 1e25, and of 10 with
1e-20 and 1e20 raised the error of issue 149 at `74bb98b`. With the cure they return, with a
lower end of 0 for the first multipliers, where nothing bounds them from below. With entries
of 1e-20 and 1e20, chains of 8 to 10 equalities and of 8 inequalities that raised it as well
return with an upper end of `inf` where the exact one is 1e320, beyond the floats. The
validation record has the table, the trace and the two variants that the review tried
without curing it. The pull request waits for the answer, and the bar has not been run again.

**Decided 2027-01-01, by the maintainer**, on those wrong ends, in a second answer of the
day. The cure of item 6 above was wrong: it let the search go on without a set that it
could not solve, and the search then trusted shares that had underflowed to zero.

1. *The rule.* Where a set of conditions has a rate that is not finite in the units that it
   is solved in, the search stops, and the ranges are those of `_program_ranges`, as they are
   where the gradients cannot be told apart. The cure is taken out of `_scaling`, which
   raises a private error for such a set in its place. `_multiplier_ranges` catches it around
   the dependence and the ends, and returns the ranges of the program. The flags of NumPy
   stay ignored. `74bb98b` raises `LinAlgError` for every such set, so that no result that
   `main` gives can change.
2. *What the maintainer tried*, on a copy of `84d788b`, judged by an exact elimination of
   their own. 72 chains like that of issue 149, with 3 to 10 margins and entries of 1e-20
   and 1e20, 1e-25 and 1e25, and 1e-30 and 1e30: all equalities, all inequalities, or a first
   inequality with equalities after it. `84d788b` has the wrong lower ends in 9 of them, and
   `inf` for an end beyond the floats in 7. With the rule no end is wrong: 66 chains have
   every end right, and the 6 with 9 or 10 inequalities are `nan` as on `main`, because they
   have too many sets to try. And 236 random chains that return on `main` have the same ends
   as at `84d788b` in every bit.
3. *The tests.* Three tests held the cure and get other expectations: such a set raises the
   private error, the last upper end of the chain of issue 149 is the largest float, which
   `_balanced_ranges` gives for an end beyond it, and the chain along free variables has the
   ends of the program, which knows each pull within 64 roundings, so that its second
   multiplier goes from 0 to 5.7e46. A test of the chain of 10 equalities with entries of
   1e-30 and 1e30 is added: every lower end is `-inf`, and the upper ends are 1e60, 1e120,
   1e180, 1e240, 1e300 and then the largest float.
4. *The bar is not run again.* The run on `84d788b` is let finish, and it holds for the
   commit of the rule too. The rule acts only where `74bb98b` raises an error, and the script
   of the bar lists each start at which that module raises. If it lists none, every result
   that stays where it was has the same ranges by construction. For the results that moved,
   the new module is called at their new ends and compared. The record has both.
5. *What stays as recorded.* The ignored flags, and the size limit that leaves case 2 of
   issue 66 with ranges of a single number. Where the maintainer's numbers differ from those
   of the pull request, those of the pull request stand. The seeds of the bar do not collide
   with the maintainer's: their other 4,000 starts were on seeds 30000000 to 30000099, and
   the trial for issue 145 within 50000000 to 50000299.
6. *Issue 153 stays open and gets no rule here.* It joins the line of issue 39 on the
   retirement of `_furthest`. The maintainer: it can wait, since 1,350 random chains of 4 to
   6 margins, with entries from 1e-2 and 1e2 to 1e-30 and 1e30, showed no wrong end on
   `main`.
7. *How it ends.* The rule is a commit of its own, and the open corrections are in the
   commit that records the bar. One review round on these commits, and one more if a finding
   must be fixed. A wrong end that `74bb98b` gives as well goes into issue 153 and does not
   stop the merge. The session merges when the bar holds, the review is through and the
   checks are green, and stops for the maintainer only if line 2 of the bar fails, or if a
   call that raised on `74bb98b` now gives a wrong end.

**Added 2027-01-02, with pull request 147.** What the build of the rule settled itself, and
what it found, on 2027-01-01 and the night after it. The validation record has the numbers.

- *The error of the decomposition, on macOS.* The rule changes no result of `74bb98b` where
  the decomposition raises its error for every set with a rate that is not finite, which
  item 1 has from the maintainer. With NumPy 2.5.5 on Accelerate it raised for each of 9,504
  stacks of matrices with such an entry that were tried here.
- *The chains, run again.* The 72 chains give the maintainer's counts on macOS, judged by an
  elimination in rationals of the session's own. Of 560 chains drawn here, the 84 that raise
  the error at `74bb98b` have every end right with the rule, and the 476 others have the
  bits of `84d788b`.
- *Along free variables the ends of the program are wide.* Of six chains along free
  variables that raised the error at `74bb98b`, four had ends of the search at `84d788b`
  and have the ends of the program with the rule, as the test has them: a multiplier that
  was given as 0, with 0 to 0 as its range, goes from 0 to 1e38 or more there, since a pull
  is known within 64 roundings of its terms. They are the ends of the ranges as the
  docstring of `multiplier_ranges` defines them in exact arithmetic.
- *Ends that are wrong at `74bb98b` too* were found among the chains that return there. In
  three chains an end of the search is outside the range of the program: `inf` for an upper
  end that is 1.19e7, `-inf` for a lower end that is 0, and `inf` for six upper ends that are
  finite. In four an upper end that is finite and beyond the floats is given as `inf`. Issue
  153 has them, by item 7.
- *The review of the rule* found nothing wrong in what the rule computes: of 663 inputs of
  its own that raised the error at `74bb98b`, none has an end that is a wrong number. Its one
  finding was in the test of the chain along free variables, whose tolerance could not tell
  four of its values from 1, and which compares them by their distance from 1 now. It found
  three more inputs with ends that are wrong at `74bb98b` too, which issue 153 has, and that
  the docstring of `multiplier_ranges` does not say what an end beyond the floats is given
  as, which is issue 154.
