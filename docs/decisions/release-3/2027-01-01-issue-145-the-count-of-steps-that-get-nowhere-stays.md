# Issue 145: the count of steps that get nowhere stays

Decided 2027-01-01, by the maintainer, for issue 145: the count stays as it is, and no code
is changed for the issue.

`refine` counts the steps in a row that get nowhere, and after as many as the problem has
variables it takes no further such step. A run can end so, not converged, with "no step that
the derivatives point to lowers the minimized quantity", at a point from which a fresh call
goes on and converges, since the fresh call begins the count again. Issue 145 has two such
runs of the family `coupled`, which the bar of
[`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement)
counts among its eight lost results.

The maintainer tried a count that starts again as long as the run has fallen since the last
time, and gives these numbers for it: on 4,920 starts of the eleven families of
`validation/optimizer_gained_and_lost.py` it gains 8 results and loses none, but the starts
of `box` take 4.6 times as long and those of `saddle` 6.1 times. With a coil set every
further step takes minutes. The session that records this did not run that trial again.

What is done in the place of a change: the docstring of `OptimizationResult.converged` says
that `optimize` can be called again from a result that is not converged, with the values
that it has for the variables as the start. The two runs of the issue are left as they are.
