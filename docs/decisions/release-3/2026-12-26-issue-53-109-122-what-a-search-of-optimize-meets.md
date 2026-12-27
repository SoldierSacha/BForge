# Issues 53, 109 and 122: what a search of `optimize` meets

[`validation-further-starts-and-undefined-constraints`](#validation-further-starts-and-undefined-constraints)
has the record of every entry below.

- Decided 2026-12-26, by the maintainer, for issue 122: SLSQP is given minus infinity for the
  margin of a constraint that is not finite. `optimize` handed the margin on as it was, and
  SLSQP counts an inequality whose margin is `nan` as met, so that a search could walk out of
  the domain of a constrained quantity and end there. A large finite number in its place is
  not enough. SLSQP multiplies a violation by a weight that is zero until the constraint has
  had a multiplier (`slsqp.c` of SciPy 1.18.1, lines 89, 187 and 238), and a large number
  times zero is zero, where infinity times zero is `nan`, for which the step is shortened. Of
  150 problems whose constraint has no value past an edge, 150 reach the right optimum with
  minus infinity, 65 with -1e100 and 31 with the margin as it is. The maintainer's own runs,
  on problems of another make that are not in the repository, had 150 of 150, 73 of 150 and
  15 of 60.
- Decided 2026-12-26, by the maintainer, for issue 109: where SciPy's `least_squares` raises
  `ValueError`, the search that brings a point back to the constraints goes on with its
  Newton steps from the point that it was given. The six starts of the issue then converge,
  each at a cost that another start of its problem reaches too.
- Decided 2026-12-26, by the maintainer, for issue 53: where the refinement ends because it
  cannot bring its point back to the constraints, a feasible point is looked for from further
  starts: the start that was given, the middle of the limits, and eight points of the Halton
  sequence. From the first that reaches one, both stages are run again. `iteration_limit`
  holds for all of it together, and the docstring of `optimize` says that the message is no
  proof that there is no feasible point. The bar of the change: every result that did not
  have the message is the same in every number.
- Added 2026-12-26, with issues 53, 109 and 122: what the change settled within those
  decisions.
  - The searches for a feasible point count as no iteration, as the one of the refinement
    counts as none unless its point is taken. A second run is made only if the first left an
    iteration, and it has what the first left, SLSQP again with half of that. Its minimized
    quantity has the scale of its own start, and the multipliers are converted with that.
  - A further start that is the same point as an earlier one, bit for bit, is not tried
    again: the first point of the sequence, 1/2, with one variable, and the middle of the
    limits where the start is exactly that. Without a start the scaled start is the middle but
    for the rounding of the limits. It is 0.4999999999999999 for the limits 0.1 and 0.7, and
    the search is then made from both. The code review of the pull request found it.
  - The sequence is the plain one of Halton (1960), from its first point and not from the
    origin. With many variables its first eight points do not fill the limits: in a variable
    whose prime is above eight, the `k`-th point is `k / p` of the way from the lower limit,
    which is less than 0.12 from the twentieth variable on. What ten more searches cost on a
    problem of hundreds of variables was not measured. The paper was not open at its
    publisher's. The physics review of the pull request found its scan at the library of
    Göttingen, and its page 85 was read then: equation (9) is the fraction with the digits
    reversed, and equation (11) the sequence from the number 1 on. `validation/papers.md`
    has the copy.
  - Where the second run ends off the constraints as the first did, its result is the result.
    No further start is tried then, and the refinement is not started from the feasible point
    itself. Of the 850 results of the batteries of section 13.2 that happens in three, each
    with a variable that doubles cannot resolve.
  - A start at which a constraint has no value is returned as it is, not converged, and SLSQP
    is not run from it. Given minus infinity for the margin and a derivative that is finite,
    SLSQP used every iteration that it had from such a start, with an equality. The strength
    of the field of coils without a magnetic axis is `nan` with derivatives of zero, and the
    docstring of `stellarator_coils` says that `optimize` ends at once there.
  - A search can still end where a constraint has no value: SLSQP shortens a step ten times,
    to 1e-10 of itself, and takes it then.
  - The docstring of `stellarator_coils` said that a search with `at_least` or `at_most` on
    the strength of the field counts a strength of `nan` as meeting the constraint. It now
    says what the search does with it. `validation/axis_from_circles.py` gives the results of
    section 20.7 of `docs/validation.md` as they stand, with `equal_to` on the strength. No
    search with `at_least` or `at_most` on the strength of coils was run.
- Added 2026-12-26, with issues 53, 109 and 122: the two results that the maintainer asked to
  have looked into, `polynomial` 2127 and 5135. In the maintainer's runs, on Linux, they
  converged where the battery finds a lower point. Here, on macOS on arm64, they keep the
  message: a further start reaches a feasible point, SLSQP leaves it in the second run, and
  the refinement cannot bring its end back. Started from that feasible point itself, the
  refinement verifies it at once, with no step, in both problems, and the battery then marks
  the result as converged where a lower point is near. The point is no minimum: slopes of
  0.99 and of 0.81 of the scale of the gradient are left of the Lagrangian there.
  Each problem has a variable whose limits are 1e-9 apart at -1e6, which can take about nine
  values, and whose size is 9.5e14 times the distance between its limits. The refinement takes
  the rounding of the minimized quantity from the sizes of the variables, which makes it
  1.6e15 and 1.1e15 of the scale of the quantity, and every slope is below that. Told that
  every variable is of the size of its limits, it leaves the point and does not converge. So
  the two are of the kind that section 13.2 sets aside, a verdict on a problem that doubles
  cannot pose, and nothing was changed for them. Why the second run ends otherwise on the two
  machines was not looked into.
- Added 2026-12-26, with issues 53, 109 and 122: two questions of issue 53 that are left as
  they were. The battery still marks a result with the message where SLSQP finds a feasible
  point in the scaled variables, also for a problem with a variable that doubles cannot
  resolve: seven of the 22 marks are left, all of that kind. And why the search of the
  refinement stops where it does in `smooth` 2093 was not looked into: a further start
  reaches a feasible point there, as in `polynomial` 5006.
- Answered 2026-12-26, in the maintainer's place, on the maintainer's word of that day that
  this pull request merges when its checks have passed, without waiting for the maintainer.
  The report of the pull request named four choices that the maintainer's message did not
  make. Each stands as it is built, until the maintainer confirms or changes it.
  - SLSQP is not run from a start at which a constraint has no value, and the start is returned
    as it is. The message asked for minus infinity where a margin is not finite. With that
    alone, and `log(1.5 - x)` held by `equal_to` from the start 1.6, where the logarithm has
    no value and its derivative is finite, SLSQP used all 250 of its iterations and moved the
    start by 1.1e-7. `97a5a03` returned `nan` for the variable there, after two iterations.
  - Where the second run ends without a feasible point, as the first did, its result is the
    result. That is "run both stages again" to the letter. With it `polynomial` 2127 and 5135
    keep the message here. The maintainer's run had them converge, and why the two machines
    differ was not looked into.
  - A search for a feasible point counts as no iteration, and a second run is made only if the
    first left one.
  - A further start is left out only where it is an earlier one bit for bit.
