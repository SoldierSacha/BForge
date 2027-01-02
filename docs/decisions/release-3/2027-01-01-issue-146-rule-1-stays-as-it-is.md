# Issue 146: rule 1 of the refinement stays as it is

Decided 2027-01-01, by the maintainer, for issue 146: the rule stays as it is, and no code
is changed for the issue.

Rule 1 of
[`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement)
sets aside a move that is not the model's step to its stationary point and along which the
model falls by no more than the minimized quantity is known to. Issue 146 names two places
that the rule does not reach: a working set with more than 10 members that may be released,
where a move that the rule sets aside still keeps the point from passing the test, and a
rescued move, of which the measure of the rule is not asked.

The maintainer's reason: a point there is reported as not converged, and never as a wrong
optimum. The issue has the example of the first place, whose point ends with "no step that
the derivatives point to lowers the minimized quantity" where the rule would have let it
pass, and says of the second that no case is known in which it keeps a point from being
verified.
