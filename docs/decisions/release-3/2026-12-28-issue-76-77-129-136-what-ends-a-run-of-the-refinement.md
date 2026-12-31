# Issues 76, 77, 129 and 136: the rules for what ends a run of the refinement

Decided 2026-12-28, by the maintainer: the plan for issues 66, 67, 76, 77, 129, 135 and 136,
which was put to the maintainer on 2026-12-27, is approved with changes, and becomes two pull
requests in place of one. The first has rules 1, 2, 3, 5 and 6 below, for issues 76, 77, 129
and 136. The second starts from `main` once the first is merged and has rule 4, the one
definition of "balanced", for issues 66, 67 and 135: what was decided of it has a file of its
own. [`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement)
has the record of every entry below. The numbers of this entry are the maintainer's, from runs
on Linux at `5123edc`: that section has what the same runs give on the machine of the pull
request.

**The three rules of the plan that the maintainer set for this pull request.**

- Rule 1, for issue 77. A move along which the model falls, all the way to where the limits or
  the model stop it, by no more than `_CURVATURE_NOISE` times the terms of the value is a
  landing and no way down: it may be taken, and its refusal says nothing against the point.
  The half of the rule that asks the same of a direction before `_falling_moves` searches it,
  which is part 1 of issue 136, is built only if no result gets worse with it.
- Rule 2, for issue 76. Each coefficient that `solve_triangular` gives `_has_other_curvature`
  is known to the rounding of its own solve, and the difference that the test looks for is
  compared with the rounding of its sums and with those doubts times the second derivatives
  that they multiply. Of the 60 problems of the plan on which a real difference of 1e-3 was
  looked for, 7 did not show it: they are looked at, and the record says why.
- Rule 3, for issue 129. The allowance of a margin that `_try_move` restores has one rounding
  of each scaled variable times the gradient of the margin added, as `_restored` has it for
  the search, with one helper for both.

**What rule 3 does, as the maintainer traced it.** The plan had found that the line of
issue 129 loses three right results and reports six results as converged beside which the
judge finds a lower point, on seeds 100000 to 100299 of `plain`, `box`, `saddle` and `two`, and
had put rule 3 off until their causes were known.

- The six are right. The judge finds nothing lower within 3e-6 of any of them. The first lower
  point comes within 1e-5 (`plain` 100148, `saddle` 100136) or within 1e-4 (the other four), in
  the valley on the other side of the start, which is another minimum.
- `saddle` 100115 crawls. In `_assess` a whole step goes before a part of a step, whatever
  each gains. There a part lowers the value by 6e-10 and the whole step by 5e-13, and the run
  goes on like that to the limit of 300 steps. Rule 5 cures it: 8 steps, and an end lower than
  that of `main`.
- `box` 100007 and `saddle` 100088 end at a minimum beside the start that the test does not
  verify. With a weakly held constraint released, the model first rises there, for 8.8e-7 and
  7.7e-7 of the move, and falls only behind that. The quantity refuses the move, and the
  refusal counts against the point.
- Kind C of line 3 of the bar of issue 101 has the same cause: at `shared` 1947 the model first
  rises for 2.2e-4. Counting such a move as no way down is no cure. The maintainer tried it:
  almost 500 more starts converge, and the saddle of
  `test_a_saddle_on_a_weakly_held_bound_is_not_verified` is then verified too. It stays a known
  limit, recorded with its cause.

**Two more rules.**

- Rule 5. A part of a step goes before a whole step if it ends lower and is a real step. In
  `_assess`, where a whole step is found after a part, the part is the step where the
  minimized quantity is lower at its end than at the end of the whole step and the part moves
  a variable by more than `POINT_TOLERANCE`. `_try_move` returns the value that it has at hand.
- Rule 6. A point that only a refused way keeps from passing is searched as well. The search of
  issue 101 ran only where the test passes. In `_conclusion`, where
  `_multipliers_of_a_minimum` gives none, `_point_below` is asked for each candidate, and the
  refinement goes to a lower point that it finds, as after any search. It verifies nothing
  that the test did not verify.

**What the maintainer's runs gave** with rules 3, 5 and 6 together, on `plain`, `box`, `saddle`
and `two`, seeds 100000 to 100299 and 200000 to 200299, and on the seven older families, seeds 0
to 99 and 5000 to 5099:

| | `main` | With rules 3, 5 and 6 |
|---|---|---|
| Converged, the four families, of 2,400 | 1,455 | 1,897 |
| Converged, the older families, of 8,400 | 7,319 | 7,599 |
| Steps in all | 54,631 | 32,569 |
| Runs at the limit of 300 steps | 71 | 17 |
| Ends lower, and higher, than at `main` by more than 1e-9 | | 506 and 39 |
| Converged at `main` and no longer | | 15 of 8,774 |

- Of the 358 newly converged results of the first seeds, judged with the judge of issue 137 at
  a smaller effort, 336 have nothing lower within 1e-4. Of a sample of 244 results that
  converge at `main` in the four families, 205 have nothing.
- No saddle is verified at its start. The example of issue 129 converges, and the seven
  examples of issue 101 hold.
- With rule 1 added, the run of section 18.2 with the bound converges after 27 iterations, and
  the case of 60 variables of section 13.6 ends at the same digits after the same 213.
- 561 of the 569 tests of `tests/test_active_set.py` pass. One of the other eight has a
  stand-in for `_try_move` that returns no value. In the other seven the start is now left for
  a lower place, and the tests are changed to ask for that:
  `test_a_point_with_lower_ground_past_a_weakly_held_bound_is_not_verified` and
  `test_a_slope_along_a_level_direction_is_not_verified_beside_a_weak_bound`.

**Issue 136 closes with this pull request.** Each of its parts is settled or is a known limit
in the record. Kind C and part 2 get no issue: both are known limits in the record.

**The bar**, for both pull requests. Lines 4 to 7 of the plan stay: the ranges, the examples,
the recoveries with the problem of section 19.2, and the time. In the place of its lines 1 to 3:

- A result is judged only if it was converged and now is not, or if it ends more than 1e-7
  away in a scaled variable. The others are counted. In the maintainer's runs that is 106 of
  768 results that changed, so that the bar takes well under two hours.
- Of the results that were converged, at most 1 in 200 is lost, over all families together,
  with at least ten gained for each one lost. The five that end highest are traced. A loss is a
  fault if one of the new rules ends the run there, and none if the run took another way and
  stopped at something that the code of `main` has too.
- The share of converged results with a lower point within 1e-4 is not larger than that of
  `main`.
- No start that is a saddle by the numbers drawn is verified at the start.

The seeds are moved off those of the plan and off the maintainer's.

**When it is enough.** A converged result promises a minimum to within 1e-7. A lower point
that the quantity first has to rise for is another minimum and no finding. The rest of the
rule of 2026-12-26 stands: a converged result with a lower point beside it, a crash and a
right result lost are faults, and a difference below the tolerance of 1e-7 in the scaled
variables, or below the rounding of the minimized quantity, is not. What a review finds
outside the plan gets an issue and no rule.

**How it goes on.** If rule 5 or rule 6 does not meet the bar and the cause is not simple, it
is left out, an issue is opened with the numbers, and the work goes on. Both pull requests
are merged by the session that makes them once CI has passed, after the three rounds of
/review-pr and up to three more where a finding must be fixed.

**Of the two pull requests before.** The answers that were given in the maintainer's place
on pull requests 140 and 142 stand
(`2026-12-26-issue-53-109-122-what-a-search-of-optimize-meets.md`,
`2026-12-26-issue-137-the-judge-of-the-optimizers-bars.md`). The cost of the ten further
searches with hundreds of variables, which was not measured, goes to issue 123, and
`polynomial` 2127 and 5135 go into the record as a known limit. Neither gets an issue.

- Added 2026-12-28, with the change for these issues: what the build settled.
  - Rule 2 has 64 roundings of the terms of a solve, as the plan words it. The prototype
    of the plan had the rounding of a sum of as many terms as the solve has unknowns, which
    is less. On the 60 problems of the plan both take the copies for no other curvature, and
    both see a change of 1e-3 and of 1e-6 in 53. A change of 1e-9 is seen in 51 with the
    rule and in 53 with the prototype. The 7 problems in which no change is seen have as
    many constraints as variables: no direction keeps them all, and the test has nothing to
    look along.
  - Rule 1 was not in the change on that day, and was put to the maintainer. As it was
    approved, it verifies five of the counterexamples that the tests keep of the rule of
    issue 84, and their tests failed: `hunt-5550-5`, `wilder-2055-1`, `wilder-2071-0`,
    `wilder-2400-3` and start 1 of `tangled` 1004958. Beside the first the judge finds a lower
    point within 3e-7. At four of the five, and at the 5 results of the maintainer's seeds
    that converge with it, the move that it sets aside is the step to where the model is
    least, 1.7e-7 to 1.5e-3 long. Kept to the moves that the model does not stop, it verifies
    `wilder-2071-0` alone of the five, and the recovery of section 18.2 with the bound still
    converges after 27 iterations. Without the rule that recovery ends as at `5123edc`, which
    the bar asks otherwise. This entry gave as the reason for `wilder-2071-0` that the fall
    which is kept, 6.9e-15, is less than the cost is known to. That was wrong, and the entry
    of 2026-12-30 below has the reason.
  - The half of rule 1 that asks its measure of a direction before the search follows it is
    not built, whatever becomes of rule 1. On the maintainer's seeds, with the five rules,
    11 of 10,800 results change with it, all of `tangled`, and 10 of them end higher, by up
    to 6.9e-4.
  - The numbers of the maintainer's table, made again on macOS on arm64, are in the record
    beside the maintainer's. With rules 3, 5 and 6: 1,898 and 7,597 results converge where
    1,456 and 7,322 did, in 33,666 steps where there were 51,994, and 13 of 8,778 are lost.
  - The bar is run by a script of its own, `validation/optimizer_gained_and_lost.py`, and
    by a comparison `moved:` of `validation/optimizer_before_after.py`. Its seeds are
    300000 to 300599 of the four families and 600000 to 600199 of the seven older ones.
- Answered 2026-12-28, in the maintainer's place: how the share of the third line of the
  bar is taken. The maintainer's words are that the share of converged results with a lower
  point within 1e-4 is not larger than that of `main`, after comparing the newly converged
  results with a sample of those that converge at `main`. The line is taken so: on the
  first 100 seeds of each of the four families and the first 20 of each of the older ones,
  in the four and in the older apart, the share among the results that are gained is not
  larger than among those that were converged. The share among all the results that are
  converged now is reported beside it. A rehearsal on seeds that the bar does not use met
  the line, and had the reported share larger in the older families, 16 of 761 where it
  was 14 of 714, by two results that rule 5 leads to another end. If the bar gives a larger
  reported share in a group, the change is not merged before the maintainer has seen it.
- Decided 2026-12-30, by the maintainer, who had tried the branch on Linux at `05d5331`.
  1. Rule 1 goes in, kept to the moves that are not the model's step to its least. A move
     that is not that step, and along which the model falls, all the way to the limits, by
     no more than the quantity is known to, is tried and is no way down. The step to the
     least stays a way down. The half for the search stays out. The pull request then
     closes issue 77 too, and the bar's line on the recovery with the bound can be met. In
     the maintainer's runs that recovery converges after 27 iterations, the move that is set
     aside falls by 8.9e-14 and the quantity is known to 2.6e-13. 593 of the 594 tests of
     `tests/test_active_set.py` pass, and the other one takes four lists from `_ways_down`,
     which now returns five. Of the 63 kept counterexamples 18 converge, against 16 without
     the rule, and the judge finds nothing that counts beside any of the 18. Of the results
     that this pull request kept on the maintainer's 10,800 starts 20 change, none of them
     in whether it converged.
  2. `wilder-2071-0` may be verified, and not for the reason that the entry of 2026-12-28
     gave. The fall of 6.9e-15 that the file keeps is in the units of the problem, whose
     scale is 0.01, and the cost is known to 1.2e-15 there, not to 1.2e-13. The reason is
     that in exact arithmetic the lowest cost within the limits is only 3.8e-15 lower, half
     the range of two variables away, and the judge counts a fall from 5.4e-15 on.
  3. One test fails on Linux, also without rule 1: that of the counterexample `wild-384-4`.
     Its start is now left for a lower place, and the run converges there by the test
     alone, which is right. The fault is in `refined_with_proof`, which takes the last call
     of `_held_point` for the proof, where the search of issue 101 calls that function too.
     It notes a point only where `_multipliers_once_held` returns multipliers, and forgets it
     at each new call of `_conclusion`. Where a result converged without a proof, the test
     asks the judge, so that it still asks something.
  4. Line 3 of the bar. If the share among all the converged results comes out larger in a
     group, the change does not wait for the maintainer, provided that for each result that
     makes it larger the quantity first rises on the straight way to the lower point. That
     is so for the two of the rehearsal: `coupled` 5014, start 5, first rises by 1.3e-14,
     and `tangled` 5003, start 5, by 1.9e-13. Each is another minimum and no finding. This
     takes the place of the last sentence of the answer of 2026-12-28 above.
  5. The order: the fix of the second review, `main` with pull request 143, rule 1 with
     these corrections, and the pull request as a draft, so that GitHub tests it on Linux
     while the bar runs on the commit with rule 1.
  6. What these answers add gets a review of its own, of three rounds and up to three more
     where a finding must be fixed. The rest stands as on 2026-12-28.
- Added 2026-12-30, with the commits that follow those answers: the same runs on macOS on
  arm64, which the record has in full.
  - The recovery with the bound converges after 27 iterations, two moves are set aside in
    that run, the model falls along them by 8.9e-14, and the quantity is known to 2.6e-13:
    the maintainer's numbers. Of the results that are kept here on the maintainer's 10,800
    starts, 20 change and none in whether it is converged, as the maintainer counted.
  - Of the 63 kept counterexamples 17 converge with the rule here, where the maintainer has
    18 on Linux, and 16 without it in both.
  - At `wilder-2071-0` the cost is known to 1.2e-15 in the units of the problem. The cost is
    3.85e-15 lower, in exact arithmetic, with the fourth and fifth variables on their upper
    limits and the sixth at 1/4, and the judge counts a fall from 5.4e-15 on.
  - With the proof taken as point 3 has it and the judge asked, the form of rule 1 that was
    approved on 2026-12-28 fails the test of one counterexample, `hunt-5550-5`, which it
    verifies without a proof and beside which the judge finds a point 3.7e-9 lower within
    1e-4. The form that is built fails none.
  - On the straight way to its lower point the cost first rises by 4.3e-14 at `coupled`
    5014, start 5, where the maintainer has 1.3e-14, and by 1.9e-13 at `tangled` 5003,
    start 5.
  - The script of the bar lists that rise for each sampled result that is converged with a
    lower point within 1e-4 where the result of `b1fc89f` was not converged or had none,
    and counts those for which the cost is not shown to rise first. That is how point 4 is
    held to: it was added before any case of the bar was run.
- Added 2026-12-30, with the commit that has the results of the bar. The record has each
  point in full.
  - The review that point 6 asks for had three rounds. The first found a test of
    `rise_before` that passed without a part of its formula, a reason for rule 1 that was
    too strong in three docstrings and in the record, and a docstring that told what a
    validation found: `757aae3` has the corrections, which change no code of the module. The
    second found one sentence of that commit too strong, and that its message calls the
    second run on GitHub the first: the record has both right. The third read the prose of
    the commit of this entry.
  - The first two runs of the tests on GitHub, which the branch had on 2026-12-30 with its
    pull request, failed one test, whose bound was that of before rule 3. `757aae3` has the
    bound that rule 3 gives, and the record the numbers of GitHub's Linux and of the Mac.
  - The bar is met in every line, on `757aae3`. 8 of the 25,443 results that were converged
    are lost, where 127 are allowed, and 792 are gained. The share of converged results
    with a lower point within 1e-4 is smaller than it was in the four families and in the
    older ones, so that point 4 above is not called on. No saddle is verified at its start.
    The refinement of the batteries takes 0.972 times as long as it did.
  - How the eight lost results were read, by the measure that the maintainer set on
    2026-12-28. Five of `saddle` are lost with rule 3 and end where the module of `b1fc89f`
    stops as well. Three are lost with rule 5, by which the run goes another way: two of
    `coupled` then end by the count of steps that get nowhere, which `b1fc89f` has, and one
    of `tangled` ends 0.24 lower than before, where either module stops. None was taken for
    a fault.
  - Reported with the bar, and asked by none of its lines. Four sampled results of `saddle`
    are converged with a lower point within 1e-4 to which the cost is not shown to rise
    first on the straight way, in a group whose share is not larger: on that way a margin
    is below zero. And 29 of the 85 results of the families that moved end converged at a
    point that is higher than the one before by more than 1e-9, as 15 of the 42 calls of
    the batteries that moved do, by 0.081 to 1.7.
  - What was found outside the plan got an issue each and no rule, as the maintainer set on
    2026-12-26. The trace of the lost results found a run that the count of steps which get
    nowhere ends where a fresh start goes on (issue 145). The review found the two bounds of
    rule 1 that the record has (issue 146).
