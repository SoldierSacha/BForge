# Lines between the points of a centre line: issue 128

Decided 2026-12-28, by the maintainer, with the plan for issue 128.
`curve_set_coil_distance`, and with it `coil_coil_distance` of `stellarator_coils`, took
the distance from each point of a centre line to the tangent segments of the other
coils, and missed centre lines that cross between their points: two circles that touch
midway between two points of each were half the spacing of their points apart.

1. **The straight line from each point of a centre line to the next is counted,** by the
   rule that `winding_pack_set_coil_clearance` has since pull request 127. With `g*` the
   lowest gap of a line to the tangent segments of another coil, `X = exp(-g* / l)` and
   `E` the sum of the same exponentials of its two ends, the line adds
   `max(X - E, 0)^2 / X` to the sum of the smooth minimum. It counts only where it is
   lower than its two ends, and its share rises from zero without a jump of the
   derivative. The result is at most `g* + l ln(4 / 3)`.
2. **`curve_set_plasma_distance` stays as it is,** and so do `coil_plasma_distance` and
   the two clearances. The plasma is known at its points alone.
3. **The lowest gap of a line to a tangent segment is the closest approach of two
   straight segments,** a closed form. The docstring cites V. J. Lumelsky, Information
   Processing Letters 21, 55 (1985), for it. No session has opened the paper: the
   maintainer checked its title, journal, volume, pages and DOI in two bibliographies,
   and the derivation in the docstring carries the statement.
4. **The docstring says when a line counts:** only where its lowest gap is more than
   `l ln 2` below the mean of the gaps of its two ends. Where two coils cross at the
   distance `g`, halfway between points with the spacing `ds`, that needs `l` below about
   `ds^2 / (8 g ln 2)`, which is 1.4 times `ds^2 / (8 g)`. The bound `l ln(4 / 3)` is
   said beside it.
5. **The optimization of section 19.2 runs once on `main` before the change,** after
   pull request 139 has merged, as the "before" of the comparison. If the run with the
   change ends at other digits, it is recorded as the result of that section, provided
   its three tolerances hold and `optimize` reports that it converged, and sections 19.3
   and 19.4 are made again on its coils.
6. **It is built at once, beside the session on issues 66, 67, 76, 77, 129, 135 and
   136,** whose bar must not overlap the run of section 19.2.

Decided 2026-12-30, by the maintainer, when the build went on after pull requests 139, 141
and 143 had merged:

- **The "before" run of section 19.2 stays on `main` at b1fc89f,** the merge of pull request
  139. Pull requests 141 and 143, which merged after it, change nothing that the run uses.
  The branch takes in `main` before its pull request is opened.
- **It merges when CI is green, if the three tolerances of section 19.2 hold and `optimize`
  reports that it converged.** If they do not, the work stops and the numbers go to the
  maintainer.
- **The maintainer had the change tried on another machine,** half built as it was, on 400
  pairs of coils drawn at random.
  [`validation-lines-between-the-points-of-a-centre-line`](#validation-lines-between-the-points-of-a-centre-line)
  records the trial.

Added 2026-12-29, with the pull request of issue 128:

- **How it is built.** For each coil and each other coil the smooth minimum of the
  distances of the points is taken as before, and what the lines take off it is a term
  of its own: the smooth minimum of zero and of the heights of the lines above that
  value. The term is exactly zero where the lines add less than rounding, so that the
  result is then the one of before in every bit. That is so where no line is lower than
  its ends, and where the lines that are lie many smoothing lengths above the smallest
  distance.
- **The ends of a line are left to the points.** The closed form takes the place where
  both derivatives of the squared distance vanish, if it lies on the line and on the
  segment, and the two ends of the segment against the line. A line whose lowest place is
  one of its own ends has a share of exactly zero, since the distance of that end is
  among those of the points.
- **The derivative of a line goes through the one segment that holds its lowest gap,** as
  that of a line of the clearance goes through one piece.

Added 2026-12-31, with the same pull request: what the runs found.
[`validation-lines-between-the-points-of-a-centre-line`](#validation-lines-between-the-points-of-a-centre-line)
and section 19.2 of `docs/validation.md` have the numbers.

- **The optimization of section 19.2 ends where it ended.** With the change it converges,
  its three tolerances hold, and it keeps in every bit the coils that the run on `main` at
  b1fc89f keeps. That is so with the change on that commit, and with the change on
  74bb98b, the merge of pull request 144: that pull request changes the refinement and
  merged while the runs were made, so the change was carried onto it and the run made
  again. No line counts at the end of the run or at the published optimum, and sections
  19.3 and 19.4 are not made again.
- **Lines count at points that the refinement tries on its way.** At 125 of the points at
  which both refinements evaluate the margins the distance is lower with the lines, by up
  to 0.043 m, and the refinement with the change makes two more evaluations of the margins
  and of their first derivatives.
- **The margins take longer.** With 160 points on a coil an evaluation of the four margins
  takes 0.026 to 0.029 s where it took 0.009 to 0.016 s, and the optimization of section
  19.2 took 2,413 s where it took 1,992 s.
- **Two recorded cases end elsewhere in their last digits.** The last call of section 20.7
  converges after 99 iterations where it took 97, at the same digits of its table, and
  the table has the 99 now. The case of 63 variables of `validation/optimizer_coil_size.py`
  is not converged with or without the lines, and ends after 231 iterations where it took
  234, with a bend radius of 0.250997 m where it had 0.251073 m.
- **`coil_coil_distance` of the coils of W7-X** in section 20.4 is 0.27879 m where it was
  0.279112 m.
