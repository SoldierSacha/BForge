# Field lines that turn back in their toroidal angle: issue 138

Decided 2026-12-26, by the maintainer, with issue 138. `poincare_section` went on past a
place where a field line turns back in its toroidal angle, and returned finite positions
that are not on the line, where its docstring promised `nan` or `inf`.

1. **A line that turns back ends.** A line ends, with `nan` from there on, in a step in
   which one of two conditions fails at the four places at which the step takes the field.
   The toroidal field has the sign there that it has at the start of the line. And the
   directions of the field at any two of the places, in its parts along R, phi and z, are
   no more than 45 degrees apart. The maintainer found the two in a trial on coils, which
   the issue reports, and left another rule open if it does better on the cases of the
   issue.
2. **A line that has ended is `nan` alone.** The second pass, in which the lines were
   followed again without being held so that a line that had ended gave what the method
   gives at a place that is not finite, is gone. This settles item 7 of issue 134.
3. **The docstring says what else the conditions end.** A line that passes close to a
   point without field is ended too while the steps are too coarse for it, although it
   returns. In the case with a closed form the line that passes the point at 2 cm ends
   with 16 to 128 steps a turn and goes on with 256.
4. **The 45 degrees come from the trial** and from no source, and the docstring says so.
   [`validation-field-lines-that-turn-back`](#validation-field-lines-that-turn-back)
   records the trial as the issue gives it, and the case with a closed form.

Added 2026-12-26, with the pull request of issue 138:

- **A third condition: the radius of the line is positive at the four places.** On the
  case with a closed form the two conditions of the maintainer end every line that was
  tried and turns back with a start on the x axis out to 30 times the scale of the field
  and 16 to 1024 steps a turn, for both signs of the current. They do not on others. For one sign of the current, 141
  of 6,000 lines that turn back pass both at some number of steps above 2, up to 248,
  with starts from 13 to 185,000 times that scale. The method takes each of them to a
  radius that is not positive at a place of a step. The third condition ends every one
  of them, and no line that comes round. It is the other rule that the
  maintainer left open, and the maintainer's trial on coils was made without it. The
  fix-checker found the lines before the first commit, in a reading of the staged text.
- **With 2 steps a turn the conditions hold nothing:** a third of the lines that turn back
  pass all three. The record says it, the docstring gives 3 steps as the fewest, and no
  test holds it, since it is no behaviour to keep.
- **How it is built.** The step of the method hands what it knows of its four places to
  a function that says whether a line goes on. `trace_field_line` asks, as before, that
  the slope be finite at each. `poincare_section` asks for the three conditions. The
  conditions take no further value of the field in a step. The sign of the toroidal field
  at the start of each line takes one, once for each call.
- **A slope that is not finite still ends a line**, as before: at a place where the
  toroidal field is zero, where the field is not finite, and in the first step of a line
  that starts where the toroidal field is zero.
- **The lines that go on are the same to rounding, and not bit for bit.** The maintainer
  had asked to be told if a position of a line that goes on changes. Of 1,968 numbers,
  those of five sections each without and with compilation, 137 differ from `main` at
  `97a5a03`, by up to 2.9e-15 of the largest coordinate of their case. The session that
  made the change tried nine other ways of forming the first two conditions, and none
  left every number as it was. On `main` itself a position has no fixed last bits:
  followed alone in place of together with the other lines of its section, up to 62 of
  120 numbers differ, by up to 3.4e-14 of the largest coordinate. The question is before
  the maintainer.

Added 2026-12-27, with the first and the second review round of that pull request:

- **The three conditions still miss lines.** The physics reviewer found it in the first
  round, on the case with a closed form. The numbers are for one sign of the current,
  and for the other they are alike. Of 11,065 lines that turn back and start within 5 cm
  of the point without field, off the x axis, 345 have a finite point with 16 steps a
  turn, 56 with 64 and none with 1024. With a uniform part along the wire added to the
  field, of the strength of the field across, 2,115 of them have one with 64 steps and
  346 with 1024, and of the 540 lines of the x axis as many pass with 16, 32 and 64
  steps as with the sign alone: 257, 188 and 82. `main` returns a finite point for every
  one of these lines, so the fix ends most of them and makes none worse, and the
  docstring and the record say what is missed. The reviewer tried the 45 degrees in the
  plane of R and phi and in that of Z and phi separately, in NumPy and not on coils, and
  reports fewer lines missed with the part along the wire. That would be another rule
  than the one of the maintainer's trial, and it is left to the maintainer.
- **Not every start with S above the limit turns back.** The second round found that
  the first count of those lines took in 3,813 that run to infinity without turning,
  since their starts are beyond the point without field. The script now tells the three
  kinds of line apart, and `poincare_section` ends every one that runs to infinity.

Decided 2026-12-28, by the maintainer, on the report of pull request 141:

- **The 45 degrees are asked in two planes, and no longer in space:** in the plane of R
  and phi and in the plane of z and phi, each for itself. The maintainer's reason: "A
  uniform part along z changes neither the radius nor the angle of a line, so it must
  not change which lines end. With the angle in space it does." That is so in a field
  whose parts along R and phi do not depend on z, as in the case with a closed form. The
  maintainer put the
  change into `_turns_little` at `de51750` and ran `validation/field_line_turning.py
  around`, for one sign of the current. Of the 11,065 lines beside the point without
  field that turn back, with a part along z of the strength of the field across, 2,115
  had a point with 64 steps a turn and 346 with 1024, and now 56 and none have one, as
  without that part. With 16 steps it is 36 in place of 234. Of the 540 lines on the
  x axis, 257, 188 and 82 had a point with 16, 32 and 64 steps and that part along z,
  and now none has, with a part along z of 0.3, 1 or 10 times the field across. Without
  a part along z every
  count is the one that the record had. The 73 tests of `tests/test_field_line.py`
  passed with either form, and the maintainer asked for a test that tells the two apart.
  This supersedes what item 1 above and the entry of 2026-12-27 say of the directions
  in space and of the lines that a part along the wire lets pass.
- **The maintainer's trial on coils, repeated.** On the 169 poses, with the third
  condition, with up to 60 turns a line and with both forms of the 45 degrees. A turn is
  right if it ends within 1 mm of the same line followed along its length. With 64
  steps a turn both forms end all 51 turns that have no next point and none of 77,791
  right ones. With 96 steps they end all 53 and none of 78,043. It is recorded as the
  maintainer's trial, which no script of the repository repeats.
- **The third condition stays.**
- **The same to rounding is enough** for the positions of the lines that go on. The
  record gains one sentence: beside a point without field the same rounding grows, on
  `main` as well. It gives no figures.
- **The fix merges as this filter.** That it also ends lines beside a point without
  field which `main` followed well is accepted.
- **The nine other ways of forming the conditions**, which no reviewer could verify, can
  stay unverified.
- **The `nan` in reverse mode** from a line that starts on the z axis, which both
  reviewers found outside the change, goes into issue 134, and point 7 of that issue is
  settled.
- **The change has a review of its own:** one round, and up to two more if a finding must
  be fixed.

Added 2026-12-28, with the change to the two planes:

- **In the field of a loop and a wire** that `validation/field_line_turning.py` compares
  bit for bit with `main`, four of eight lines now end with the 32 steps a turn of that
  section. The rule in space and `main` followed them. `main` has them 0.13 to 0.53 m
  from where 4,096 steps a turn put them after four turns, so no line that was right is
  lost there. The script has a mode `finer` that prints it.
- **The script runs with the package of `main` again.** Since `de51750` the tests that it
  loads imported `_turns_little` by its name, which `main` does not have, so that `bits`
  and `alone` could not be run for `main`. The tests reach the function through its
  module now.
- **The test of the lines that the sign alone ends has a part along z.** In a field
  without one, two directions are 0 or 180 degrees apart in the plane of z and phi, so
  that the directions end those lines too.

Added 2026-12-29, in the review of the change to the two planes: what its first two
rounds found.

- **The tests did not hold on which side of the toroidal direction a direction is.** With
  the angle from that direction taken without its side in the plane of R and phi, every
  test passed, and so with the size of the cosine in place of the cosine. The physics
  reviewer found both. A test now has directions on the two sides, 44, 46 and 140
  degrees apart, in each plane.
- **The mode `alone` of the script printed `nan` for the branch,** since four lines of
  its section of a loop and a wire end there. It compares the numbers that are finite
  in both of its sets now, as `compare` does, and says how many are finite in one
  alone. The code reviewer found it.
- **A line that winds closely about a conductor around the axis is ended too while the
  steps are too coarse for it,** as the four of the loop and the wire are, and the
  docstring names that kind beside the line that passes close to a point without field.
- **The side of the radial part was held where the directions are compared, and not where
  they are formed.**
  The second round found that every test still passed with the radial part of a
  direction taken without its sign in `poincare_section` itself. A test now follows a
  line of a field that turns from one side of the toroidal direction to the other in
  the plane of R and phi, 43.8, 46.0 and 84.9 degrees apart.

