# Issue 101: saddles that the refinement verified as minima

- Decided 2026-12-24, by the maintainer, for issue 101: the judge of the bars of section 13
  of `docs/validation.md` counts the rounding of the margin of every inequality that a move
  of 1e-7 reaches from the point of a proof, at the multiplier that the proof gives it plus
  the most that such a move changes that by, whether the proof gives it one or not. It counted
  the multiplier of the proof alone, and reported a fall that was none where a proof left out
  a constraint that holds the minimum: seed 8008992, start 4, of `weak`, which failed the
  rehearsal of 2026-12-22 for issue 84 and was settled in exact arithmetic. With the
  correction a fall counts there from 2.1e-16 on, and the judge finds nothing lower within
  1e-4. The correction was made and reviewed before the first rehearsal of issue 101, and the
  runs of section 13.7 are not made again for it.
- Added 2026-12-24, with issue 101: the review of that correction found that the multiplier
  which it counts has no bound. Where two gradients that a move of 1e-7 reaches all but
  coincide, or one all but vanishes, the noise hides a fall that is real: a saddle of curvature
  -1 under two inequalities whose gradients differ by 1e-14 is judged to have nothing lower
  within 1e-4. At the nice points of 80,000 problems of `weak`, `coupled`, `tangled` and
  `sloped` no multiplier counts above 100, and the correction adds at most 3.1e-12 to the
  noise. The form is kept as decided, section 13.7 of `docs/validation.md` states the limit,
  and the script of the bar of issue 101 prints the largest fall that it counted as none.
- Changed 2026-12-24, with issue 101: no test of `validation/optimizer_turned_results.py`
  needs the refinement of a seeded problem to end where it did on one machine any more. The
  last that did asserted that five refinements of seed 22589 of `weak` converge. It reads
  those results from `tests/data/refined_results.json`, which the command `keep` of the script
  now makes again on the machine of the bar. Made again at `77b1b34`, the 22 results that the
  file held are the same in every digit.
- Decided 2026-12-24, by the maintainer, for issue 101: a point that passes the test of the
  second-order conditions is left only with a lower one in hand. The refinement asks the proof
  of issue 84 of the working set by which the test passed. Where it does not hold, it follows
  the directions along which the Lagrangian of that proof falls beyond its errors, from the
  point of the proof, to the lowest point that meets the constraints and is lower than every
  feasible point before. Where it finds none, the point is verified as before. Asking the
  proof alone was the maintainer's first prototype and is too strict: it refuses 852 of 6,575
  results that samples of `shared`, `curved` and `mixed` verify, of which 244 of 280 that were
  judged have nothing lower within 1e-4. [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) has the rule,
  what each part of the search is for, and its bar.
- Decided 2026-12-24, by the maintainer, at the approval of that plan: two kinds of direction
  are followed that the plan left out. A multiplier of an inequality or a pull on a limit that
  is negative within its tolerance counts as zero, and what it leaves of the gradient as a
  slope: without it `z - 9e-8 q + z q` over `z >= 0` stays converged at zero with `q` on a
  limit. And a slope along a direction that curves upward is followed to the least of the
  model, where a step of 1e-9 would not take it off: without it the rule took results of
  `tangled` to converged points that are no minima, 12 of the 18 that it left on the
  maintainer's seeds. The first is built as a slope along the principal directions of the
  curvature, as the others, and not as the steepest descent of its own that the plan named: on
  1,800 starts of `tangled` both leave 72 results, the first in 135 steps of the search and
  the second in 284.
- Decided 2026-12-24, by the maintainer, for issue 101: the message of a converged result reads
  "the test of the second-order conditions for a local minimum passed". It read "the
  second-order conditions for a local minimum hold", which the test cannot prove. The scripts
  of the bars read the earlier text of a revision as the new one.
- Decided 2026-12-24, by the maintainer, for issue 101: the moves of the model do not get the
  allowance for the rounding of the scaled variables that the search has, in this change. The
  second example of the issue therefore leaves its saddle and ends lower without being
  converged, and its tests ask for no more than that. With the allowance in every move it
  converges at its least, -1.105e-8, and 362 of 1,200 results of the four families change, 50
  of them to a higher end. It is issue 129
  (<https://github.com/SoldierSacha/BForge/issues/129>).
- Decided 2026-12-24, by the maintainer, for issue 101: the bar of [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) lets two kinds
  of right result leave, each listed apart: one that ends lower by as much as counts as a
  fall, and one that ends converged with no lower point within 1e-4 of it either. Every new
  end that is converged is judged with the constraints moved to it, and so are the results
  that stay converged on a sample, which the bar sets at the first 100 seeds of each seeded
  case. Both counts are recorded with their largest falls, and are no condition.
- Added 2026-12-24, with issue 101: issues 76 and 77 are not settled by its change, and are
  left. Issue 76 is in `_has_other_curvature`, which the rule asks nothing of. Issue 77 is the
  threshold at which `_tangent_moves` reads rounding as a curvature below zero and refuses a
  minimum, the opposite error. The search uses the same 64 rounding errors for what counts as
  a fall.
- Added 2026-12-24, with issue 101: the problems of the validation scripts can count their
  variables from a centre (`QuadraticProblem.centre`), with floors for the rounding of a cost
  and of margins that are the model of another problem. The four families of issue 101, whose
  start is zero in every variable, are judged so by the judge of section 13, and a call of the
  batteries that leaves is judged as it is made, on the quadratic model of its problem at the
  old result (`judged_call` of `validation/optimizer_left_results.py`). For a problem that is
  not quadratic a fall of third order within 1e-4 is then not judged, and the call says so.
- Changed 2026-12-24, with issue 101: the points that the reviews of issue 84 left for the
  script of its bar, as the third comment of issue 101 lists them. (1) The docstring of the
  script says of which search "each of them failed" is meant: of the whole problem. (2) A
  result that violates a constraint is judged a second time, with the constraints moved to it,
  where its search failed or had no feasible point, or found a lower point with no feasible
  point at hand. A lower point that was found from a feasible point at hand stands, also where
  the result fails by it: it was judged again before, and the fall could count no more on the
  moved problem. (3) A kept problem with no exactly feasible point is read as a search of it
  that failed, and a comment and a test case say why that is "nothing lower" where the whole
  problem has nothing lower. (4) The labels of two kinds say what is shown: that no point
  lower by as much as counts was found, and that no feasible point is proven to be lower by
  as much. (5) The test of the 93,312 paths is named for their number, and three comments that
  read two ways are reworded. (7) The test of a saddle along a curved constraint looks for its
  proof from the first start alone, and takes 5 s where it took 50. (9) The last test that
  needed a refinement to converge reads kept results, as the entry above says. Points 6 and 8
  are of the library: the tolerance of the test of products that cancel is as wide as its
  rounding, and the first example of the issue from `b = -1/4` ends at its least with the
  multiplier 1.5.
- Changed 2026-12-24, by the review of the change for issue 101 and before any case of its bar
  was run: two parts of the rule that the maintainer approved with the plan. Both are for the
  maintainer to confirm, and are listed for that in the pull request. (1) A part of a move was
  no trial if restoring the constraints took back more than half of it. What restoring the
  start of the move itself takes is now not charged to a part (`_trial`): charged, it ended
  the search with its first part wherever the start was off a constraint that the move keeps
  to, within the tolerance, or beside a margin that is known only coarsely, and such a point
  stayed converged at a saddle of the kinds of the issue. Two reviews found it independently.
  (2) Where a Lagrangian has several directions that curve upward with a slope, the step to
  where the model is least along all of them is made before the steps along each
  (`_principal_moves`): one at a time, each was taken back by the ordinary step that followed
  it on a problem that the review found, which had not ended after 300 steps. [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima)
  has both, with the counts.
- Changed 2026-12-24, by the same review: `judged_call` of
  `validation/optimizer_left_results.py` measures the new end of a call of the batteries from
  the lowest exactly feasible point within 1e-7 of it, on the quadratic model of the problem at
  that end, as line 2 of the bar of [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) asks. It took the cost of the end itself, and
  a new end that violates a constraint within the tolerance was credited with the fall that
  the violation buys. No line of the bar changes: the paragraph that says how a call is judged
  does, and says so. The script also prints the most that the new end of a result that left
  is above the old one, so that a rise which a large noise of the judge counts as none shows.
- Added 2026-12-24, with issue 101: what the same review found and the change does not settle.
  A fall between the principal directions is not followed, of which [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) has an
  example that is two inequalities away from the first example of the issue. A result that was
  right can end lower and not converged, which kind A of line 3 allows. And nothing bounds the
  number of steps that come from a search but the limit of steps of the refinement.
- Changed 2026-12-24, with issue 101 and before any case of its bar was run: between the two
  ends of a result that left, a feasible point that the judge finds beside one end counts
  beside the other as well, where it is within 1e-7 of that end and exactly feasible there
  (`fall_between` of `validation/optimizer_left_results.py`). Line 2 of the bar compares the
  lowest exactly feasible point within 1e-7 of each end, and the script took what two
  separate searches found for them: on three results of the family `box` that had moved by
  less than 1e-7 it read the difference of those searches, 6e-22 to 2e-17, as a rise. The
  verdict of the judge now has the point that it measures from (`Verdict.measured_from` of
  `validation/optimizer_oracle.py`). No line of the bar changes.
- Changed 2026-12-24, with issue 101 and before any case of its bar was run: where a new end
  violates a constraint within the tolerance and the judge finds no exactly feasible point
  beside it, the script moves every constraint that the end violates to it and measures both
  ends on that problem (`measured_on` of `validation/optimizer_left_results.py`), as the bar
  already does for an old result that violates one. Three results of the family `box` failed
  as not to be measured, each with a new end that violates a bound by 2e-17 or less. No line
  of the bar changes.
- Changed 2026-12-24, by the second review of the change for issue 101 and before any case of
  its bar was run: the script moves the constraints to a new end only where that end violates
  them by no more than rounding, one rounding error of each variable times the gradient of the
  margin and eight of its terms (`is_off_by_rounding` of
  `validation/optimizer_left_results.py`). As the entry above had it, any violation within
  1e-7 was moved to, which credited a new end below a weak bound with what its violation
  buys. What is beside the old result is taken from the problem before the move, and a call
  of the batteries is measured as a result is (`measured_on`). A new end that violates a
  constraint by more than rounding and has no feasible point beside it fails as not to be
  measured, and is worked by hand.
- Added 2026-12-24, with issue 101: what the second review found and the change does not
  settle. The first move of a search that gives a lower point is taken, however little lower,
  and on problems that the review made the refinement then takes steps that each lower the
  cost by rounding, to its limit of steps: taking the lowest point over all moves, or the
  steps to the least first, would end those runs, and is proposed to the maintainer with a
  limit on the steps that come from a search. A search ends with its first part where the
  start of the move itself is not restored, which the review counted in 12% to 75% of the
  searches of five seeded families. And the second example of the issue is
  left only where its variables are zero at the start.
- Added 2026-12-24, with issue 101: the third review of its change found no fault in what the
  script of the bar computes, and left one question open. Where the script moves a
  constraint to a new end that violates it by rounding, the move adds the multiplier times
  the move to what the end is credited with. On the seeds of the third review, at 29 of 157
  such ends of the four families of the issue, the cost of the end itself is below the
  lowest exactly feasible point within two spacings of it by more than counts, by 9e-23 to
  4e-20: that is what the violation may have bought, whatever is moved. The move is kept:
  the old result is measured on the same moved problem, and no result was shown to be sorted
  wrongly. Having the judge try the neighbouring floats of a point that it cannot step onto
  a constraint, which the third review proposed, could take the place of the move on those
  seeds, and is left to the maintainer with the other proposals for the judge.
- Added 2026-12-24, with issue 101: the first rehearsal of its bar, at `bfc8424` on seeds from
  10,000,000 on, failed on five results of 399,630, one each of `box` and `saddle` and three
  of `shared`, each by a move of the search that is shorter than 1e-7. [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima)
  has every case and the five worked by hand. No case of the bar had
  been run.
- Changed 2026-12-24, by the maintainer after that rehearsal and with its first two failures
  at hand: (1) a step to the least of the model along the directions that curve upward is a
  move only where it moves a scaled variable by more than 1e-7, from which a step of `refine`
  counts, whatever the slope comes from. The maintainer's change of the same day had made
  that 1e-9. (2) A point counts as lower from the lowest feasible point that is known within
  1e-7: the point, the point of the proof, and the end of the step that (1) no longer makes.
  (3) At each part of a move that is longer than 1e-7, one Newton step along the directions
  that curve upward, with the second derivatives and multipliers of the proof and the
  gradients at the part, kept if it is lower: the second example of the issue, with every
  variable from 0 to 1, stayed converged at its saddle without it. (4) The lowest point over
  all the moves is taken, with the step along all the directions that curve upward first,
  and `refine` takes 30 steps that come from a search and no more, ending then with the
  message of its limit of steps. The maintainer's own version of the rule lost the same two
  results and keeps both with (1).
- Added 2026-12-24, with issue 101: one part of the search that the decision above does not
  have, for what the rehearsal showed after it. A point within 1e-7 of the given one is no
  point to move to where it takes a variable off its limit, whatever steps that get nowhere
  are allowed: two results of `shared` took such a step, the ordinary step put the variable
  back, and the end was 2.3e-8 from where it had been and 1.4e-15 higher by the feasible
  points beside it, which fails line 2. It is not among what the maintainer decided, and is
  put to the maintainer with the pull request. A second part was tried and left out: to pass
  over a part of a move that takes a variable off its limit by less than 1e-9, which
  `_on_limits` puts back, where the search now ends. Six results of `tangled` that left their
  saddle for a point with a slope of 0.016 along their constraint showed the gap, and the
  Newton step of (3) settles them without it. Of five other results that it changes among
  the new ends of that case, four end lower and one goes to the 30 steps of a search. On
  10,000 sample starts it changes three: it moves one right result 1.3e-10, and it leaves a
  result of `curved` and of `mixed` that has a lower point within 1e-4 for a converged point
  2.2 lower. It is proposed to the maintainer for a change of its own.
- Changed 2026-12-24, by the maintainer after the first rehearsal: what the judge finds
  beside one end of a result counts beside the other at every radius, and not only within
  1e-7, where it is within 1e-4 of the point that the other end is measured from and exactly
  feasible on its problem (`with_the_points_of` of `validation/optimizer_left_results.py`).
  The verdict of the judge keeps the lowest point that it found within each radius
  (`Verdict.found`). The second example with every variable from 0 to 1 is a seventh row of
  the table of line 5, and a family of it, `bent` (`bent_way_problem` of
  `validation/optimizer_problems.py`), is run for the record: a saddle of it that is verified
  at its start is counted and fails no line. No line of the bar is worded otherwise.
- Added 2026-12-24, with issue 101: what the first rehearsal showed and the change does not
  settle. `_tangent_moves` takes a point for stationary where a coupling of rounding size to
  a level direction hides the curvature and the slope of the direction beside it: `b879d2a`
  verifies such a point with a slope of 0.016 left, and the search of this change is what
  leaves it. Of 7,045 converged results of 9,000 starts of `tangled`, 147 have more than
  1e-4 of the gradient unbalanced at the end itself at `b879d2a`, and 152 of 6,995 with the
  change as it was rehearsed. It is proposed to the maintainer as an issue of its own.
- Corrected 2026-12-24, with issue 101: [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) gave the second review's counts of
  searches that end at once as searches whose start is not restored. They are the searches
  whose first part is no trial, whatever the reason, and on the fewer seeds where the review
  asked why, the start is not restored in 321 of 521. The counts are in a comment on issue
  129, as the maintainer asked.
- Corrected 2026-12-25, by the sixth review of the change for issue 101: the second minimum of
  the seventh example of [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima), for `u` above zero, has `w` on its limit and `v` 6.4e-7
  short of its own, at a cost 1.4e-14 above the least. The table, a comment of the script and
  two of the tests put it where `v` is on its limit too, 2.2e-13 above the least, which is
  the minimum of the example without its coupling and no minimum of the example. The test of
  the example now takes either minimum, and the script holds the example to one multiplier.
- Changed 2026-12-25, with issue 101 and before any case of its bar was run: no line of the bar
  is asked of the family `bent`, which the maintainer had asked to have counted for the
  record. As it was first committed the script held the starts of that family that are no
  saddles to lines 1 to 3. The refinement is told that the variables of the family run from
  0 to 1 and takes the rounding of a margin from terms of that size, a thousand times and
  more those of the problem, from which the judge takes it: one result of 400 sample seeds,
  and two of 240 that the sixth review drew, end at the cost of the closed form, off their
  bound by more than the judge takes for rounding, and are not to be measured. Such a result
  is listed, and the case does not fail. The same question for the four families, where one
  result of the samples is not to be measured, is with the maintainer.
- Changed 2026-12-25, by the sixth review of the change for issue 101 and before any case of
  its bar was run: whether a step to the least of the model moves a scaled variable by more
  than 1e-7 is asked of the step as the model gives it, before a limit cuts it
  (`_principal_moves`). As it was committed at `8639c6b` the step was cut first, and the
  sixth example of [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) with the limit of one variable 5e-8 beyond its start was
  converged at the start again, where the change as it was rehearsed leaves it. A step that
  a limit cuts short puts a variable on its limit and is no polish. This is a reading of the
  maintainer's point (1), and is put to the maintainer with the pull request.
- Added 2026-12-25, with issue 101: what the sixth review measured of the maintainer's points
  (3) and (4), which stay as decided. Against the change as it was rehearsed, on 11,800
  starts of eight families, 10 results lose their convergence and 2 gain it, each of the 10
  where `b879d2a` had a lower point; the 30 steps of a search end one problem of the review
  at its least, not converged. And a right result is lost on two of 150 more starts of one
  problem of `weak`, with the change as it was rehearsed too: a step of the search to a
  point that is lower by less than counts, after which the moves are refused as issue 129
  has it. That is put to the maintainer, who asked to be asked of a right result that is
  lost for another reason than those of the first rehearsal.
- Changed 2026-12-25, by the seventh review of the change for issue 101 and before any case
  of its bar was run: the step to the least of the model is asked for its 1e-7 without what
  would take a variable that is on a limit past it, and as before without the cut of a limit
  further along (`_principal_moves`, `_inward`). As it was committed at `fff6b88` the step
  was counted with those components, which no move has: a result 1.6e-8 from its least,
  converged at `b879d2a` and at `8639c6b`, was left for a point 1.2e-8 away, which the
  script of the bar fails by line 3. This completes the reading of the maintainer's point
  (1) that the sixth review began, two entries above, and is put to the maintainer with the
  pull request.
- Added 2026-12-25, with issue 101: two things that the seventh review found outside its
  commit, which are left as they are and listed for the maintainer. What a limit leaves of
  the model's step is not the least of the model with that variable held, so that a result
  within 1e-7 of its least can still be left for a nearer point: 1,160 of 10,000 starts of a
  generator made for it, at `8639c6b`. And the judge measures each of two ends from a
  feasible point of its own, and where the cost is of 1e-16 it found a lower point beside
  the end that is nearer to the least: one start of that generator fails line 3 so.
- Added 2026-12-25, with issue 101: the eighth review found no fault in the code at
  `86e2d18`. The test of what a limit forbids of a step had its variable on the lower limit
  only, and has it on the upper limit too now. Outside its commit the review found that a
  step to the least which a limit further along cuts short can end as polish, where the
  search takes a short part of the move and not its end:
  [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) has
  the case. The docstring of `_principal_moves` said that such a step is no polish, and now
  says that it is a move all the same, because its end puts a variable on its limit. The
  case is listed for the maintainer with the pull request.
- Decided 2026-12-25, by the maintainer, for issue 101: a tenth review round is allowed, for
  the fixes of the ninth and for the changes of the script of the bar together, and an
  eleventh if the tenth asks for a fix. Both read the new commits only. From here on, a
  finding that needs a generator built to break the search goes into the record or into an
  issue, and does not change the library.
- Changed 2026-12-25, by the ninth review of the change for issue 101 and before any case of
  its bar was run: the test of what a limit forbids of a step has two cases in which a limit
  forbids one component and what is left still counts. A copy of the code that took a step
  with any forbidden component for no move had passed all 558 tests of
  `tests/test_active_set.py`. And
  [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) gave a
  split of 49 starts as 27, 21 and 1 from figures printed to three digits, which is 33, 15
  and 1 in full precision. A comment of a test loses "which is no polish", as the
  maintainer asked. No code of the library changes.
- Decided 2026-12-25, by the maintainer, for issue 101 and before any case of its bar was
  run: line 3 of the bar has a kind C. The old result is right, the search takes a step
  to a point that is not higher by what counts, and the run ends not converged because the
  ordinary moves are refused there. At most three such results are allowed in the whole
  bar, each listed and worked by hand, and a fourth fails. It is the right result that the
  sixth review found lost on two of 150 more starts of one problem of `weak`, which an
  entry above put to the maintainer. The cure is issue 129
  (<https://github.com/SoldierSacha/BForge/issues/129>). The script of the bar knows the
  kind by the message of the result (`ends_refused` of
  `validation/optimizer_left_results.py`), and prints how many a run has.
  The second rehearsal met none in its 399,630 results.
- Decided 2026-12-25, by the maintainer, for issue 101 and before any case of its bar was
  run: the script of the bar takes for rounding, at a new end, what the refinement itself
  allows a margin to be off, with the terms as the refinement counts them
  (`refined_allowances` of `validation/optimizer_left_results.py`), where that is more than
  what the script took. This settles the question that the entry on the family `bent`,
  above, left with the maintainer for the four families: seed 100153 of `box`, which failed
  as not to be measured, passes as a result that had a lower point, 9.1e-3 lower. The
  second rehearsal, which was running, stays valid. After the change only the results that
  failed as not to be measured are judged again, and those whose new end violates a
  constraint by more than the script took for rounding before. If that fails on something
  that kind C or this allowance covers, the work goes on, and anything else is put to the
  maintainer.
- Decided 2026-12-25, by the maintainer, for issue 101 and before any case of its bar was
  run: the coil cases of line 6 of the bar are held to the `main` that the branch took in,
  `6ce2832`. Where a digit differs from what `b879d2a` gives, the same case is run on that
  `main` before it is called a failure. On the maintainer's machine the recovery of order 1
  and the pinned one give the same digits at `b879d2a` and at `6ce2832`, and the problem of
  section 19.2 of `docs/validation.md` was not run there. `main` is not merged again before
  the bar. A later merge does not ask for the bar again unless it changes
  `src/bforge/_active_set.py` or `src/bforge/optimization.py`.
- Confirmed 2026-12-25, by the maintainer: what the entries above put to the maintainer of
  the rule and of its records. The 1e-7 of a step to the least is asked of the step as the
  model gives it, without what a limit forbids. A trial within 1e-7 that takes a variable
  off its limit is passed over. The family `bent` is a record only. The entry on issue 123
  is in a file of its own, where the task had asked for it in
  `docs/decisions/release-3.md`. And the docstring of `_principal_moves` is as the eighth
  review left it. The costs of the maintainer's points (3) and (4), which the sixth review
  measured, are accepted.
- Decided 2026-12-25, by the maintainer, for issue 101: a limit of 16 moves searched at a
  point stays out of this change, and so does the part that passes over what a limit
  takes back of a move. Two issues are opened when the pull request is ready. One is for
  the ordinary step, which verifies points with a slope left because a coupling of
  rounding size hides it, or issue 66 if that has the same cause. The other is for what
  the search still leaves: that limit with the times at the kept end of the problem of
  section 19.2, the part that was dropped with its figures, a step that a limit cuts
  short and that ends as polish, and the saddles that stay.
- Decided 2026-12-25, by the maintainer, for issue 101: the branch is pushed before its
  pull request is opened, and the pull request is merged by the maintainer.
- Added 2026-12-25, with issue 101: the second rehearsal of its bar, at `078e09e` on the
  seeds of the first, failed on no case. Of its 399,630 results, 381,486 are the same in
  every number as in the first rehearsal and were passed by, as the maintainer had set, and
  the 16,830 calls of the batteries and 1,314 other results were run again and sorted.
  None is of kind C.
  After the script took the allowance of the refinement, 434 results of the seeded cases were
  judged again, among them the 100 whose new end violates a constraint by more than the script
  took for rounding before: none fails, and none is of kind C. Of the 20 results of `bent`
  that were not to be measured, 19 are measured now.
  [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) has the cases.
- Changed 2026-12-25, by the tenth review of the change for issue 101 and before any case of
  its bar was run: the test of what a limit forbids of a step has its case with the two
  variables exchanged, at either limit. A copy of the code that left what a limit forbids
  out of the count for the last variable alone had passed it. The review read the three
  commits after `078e09e` alone and found no fault in the script of the bar. Sentences of
  the validation record that kind C and the allowance of the refinement had left stale or
  imprecise are corrected. No code of the library and none of the scripts changes.
- Added 2026-12-25, with issue 101: the bar of
  [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) was run
  once, at `673c44c`, with every case made to its end. Two of its 399,630 results fail line
  2, both of `shared 8000 40000`, and every other line is met: no right result is lost, two
  results are of kind C of the three that the bar allows, and no start of the four families
  that is a saddle is verified at its start. The two that fail were worked by hand twice,
  as the bar asks, and are put to the maintainer. One ends higher on the problem that the
  script moves to an old result which is off two equalities within the tolerance, and not
  on the problem as posed, where its new end is the lowest point that the judge finds
  beside the old result. The other ends at the cost of its old result and 1.4e-7 from it,
  after a step of the search and a step that puts a variable back on its limit, and the
  lowest feasible point within 1e-7 of it is 1.4e-14 above that beside the old result. Of
  what the coil cases of line 6 print, three quantities of the plant differ from what
  `b879d2a` gives, and `main` at `6ce2832` prints them as the branch does. The section has
  the cases.
- Decided 2026-12-26, by the maintainer, for issue 101 and with the two results at hand:
  both results that fail line 2 of the bar are accepted as they are recorded. Neither the
  library nor the script of the bar is changed for them, and the bar is not run again. The
  maintainer had both run again on another processor, with the numbers of the record. For
  `shared` 15554, start 3, that run has the nearest feasible point 1.23e-7 from the old
  result, and nothing within 1e-3 of the new end lower by more than rounding. On seeds from
  40,000,000 on, with 6,000 problems of the four families and 5,220 starts of the seven
  older ones, it has this: all 93 saddles that `b879d2a` verifies at their start are left,
  no right result is lost, and no result that was not converged changed. These figures are
  the maintainer's.
- Decided 2026-12-26, by the maintainer, for issue 101: what else the report of the pull
  request had put to the maintainer.
  - The false clause of the docstring of `_lowest_point` is corrected now, as prose: the
    start of the moves with the constraints restored is not always within 1e-7 of the point
    that the search is made for. The field `to_beat` of `_SearchStart` was called the
    lowest value known within 1e-7 of the point, and the value at that start is among those
    that it is the lowest of: it is reworded with it, which the maintainer did not name. So
    is the same clause in step 3 of the rule, in
    [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima).
    Without its docstrings, the syntax tree of `src/bforge/_active_set.py` is that of
    `673c44c`, at which the bar ran.
  - The five more calls of the unit test that the eleventh review wrote out are left out:
    no line of the rule picks a variable by its position.
  - The count of the review rounds stands as the report gave it. The messages of `62cf23e`
    and `c8a08ae`, which have one imprecise sentence each, stay as they are, because the
    record names commits by their hashes.
  - Three issues are opened now, so that the record names them. Issue 135
    (<https://github.com/SoldierSacha/BForge/issues/135>) is the ordinary step that
    verifies a point with a slope left. Issue 136
    (<https://github.com/SoldierSacha/BForge/issues/136>) is what the search still leaves,
    with `shared` 23693, start 4, and its cause, and with a cure that the maintainer tried
    and that is no repair: passing over every trial that takes a variable off its limit by
    1e-7 or less, however far the others move, gives that start its old result back, but on
    seeds 15000 to 15999 and 23000 to 26999 of `shared`, 30,000 starts, it changes 38
    results, and 22 of them then keep a lower point beside them where the change ends
    converged with nothing lower. The script of that is not in the repository. Issue 137
    (<https://github.com/SoldierSacha/BForge/issues/137>) is the judge: what the reviews
    found of it, and `shared` 15554, start 3, where moving the equalities to the old result
    fails a better end. The next change of the optimizer uses the same judge and begins
    with that issue.
  - One commit holds the docstring, the numbers of the issues and this record. The checker
    of prose reads it, what it finds may be corrected without another round, and the code
    has no further review.
  - The pull request is merged by the session, and no longer by the maintainer: once
    GitHub's checks are green on the last commit, the draft mark is taken off and it is
    merged. Where `main` has moved it is merged in first, and the bar stays valid unless
    `main` changed `src/bforge/_active_set.py` or `src/bforge/optimization.py`. `main` had
    moved, to `559840a`, which changes no file of `src/`, and was merged in before this
    entry.
