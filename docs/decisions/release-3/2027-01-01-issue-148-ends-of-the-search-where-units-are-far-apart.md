# Issue 148: ends of the search that are off by parts in a million are accepted

Decided 2027-01-01, by the maintainer, for issue 148: accepted, and no code is changed for
the issue.

The ends of `OptimizationResult.multiplier_ranges` that the search gives are measured from
the multipliers that `refine` ends with. Where the variables are in units very far apart,
those multipliers can be off by some parts in a million and still pass the test that lets
the search start from them, and the ends are then off by as much. The review of pull request
147 found two such draws of 4,200, with units 2**35 and 2**36 apart and ends off by 1 to 9
parts in a million, and a third in which a multiplier that is zero is reported as 1.1e-15
with that number as its range:
[`validation-one-definition-of-balanced`](#validation-one-definition-of-balanced) has the
battery, and the issue the three draws. They are the same numbers before pull request 147
and with it. Issue 66 had counted ends of this kind as wrong, and is closed with pull
request 147 by the decision of the same day, which is in
`docs/decisions/release-3/2026-12-28-issue-66-67-135-one-definition-of-balanced.md`.

What is done in the place of a change: the docstring of
`OptimizationResult.multiplier_ranges` says that an end which the search gives can be off by
some parts in a million where the units of the variables are more than 1e10 apart.
