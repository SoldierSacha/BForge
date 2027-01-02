# What the reviews of pull requests 131, 132 and 141 left: issue 134

Decided 2027-01-01, by the maintainer, with issue 134, whose points these are. One pull
request settles them with issue 152, with one commit for each point:

- **Point 1.** The derivative of `winding_pack_set_coil_clearance` in the width at a
  width of zero is the slope from above. Adding 1e-30 m to a width of zero gives it,
  -0.425988 and -0.431877 in the two cases of the issue, with the value unchanged.
- **Point 2.** A set without a coil, or without a point of the plasma, returns a constant
  `inf` from `winding_pack_set_plasma_clearance`, known from the shapes. Its derivatives
  are then zero in both modes.
- **Points 3 and 8.** The docstring sentences are corrected.
- **Point 6.** `fusion_power` gives `nan` at a negative temperature for every peaking.
- **Point 7** was settled by pull request 141.
- **Point 10.** The test that fails with ten times the bound is added.
- **Point 11.** A `ValueError` that names `winding_pack_rotation`, through
  `_validation.py`, in the three functions.
- **Point 12.** One shared helper in `_guard.py`.
- **Point 13.** A line of `poincare_section` that starts on the z axis, or at `nan` or
  `inf`, is known before the field is asked. The field is asked for it at the start of a
  line that can be followed, and `nan` is returned for it as before.
- **Points 4, 5 and 9.** No change, because none of them makes a result wrong.
- A point that needs more than a small change is left out, with the reason in the report.

Added 2027-01-01, with the pull request of issues 152 and 134: how each point was built.

- **Point 1.** `_first_coils_clearance`, which `winding_pack_set_coil_clearance` and
  `stellarator_coils` both take their clearance between coils from, gives a piece half
  sides of 1e-30 m where they are zero, each with a derivative of one. The place of a
  piece that is nearest to a point is held between two bounds, which are equal at a side
  of zero, and the mean of two slopes came from there. The 1e-30 m is added to the two
  half sides and not to the width, as the maintainer's words have it: the other side is
  the width over the ratio, and with a ratio of 1e-30, which is within the range of
  inputs that `CLAUDE.md` asks a result for, a width of 1e-30 m would be a side of 1 m.
  For a ratio of the order of one the results are the same. Half a side that is not a
  number, as at a width and a ratio of zero, is left as it is. The value at a width of
  zero is that of a piece with sides of 2e-30 m, which is the value without sides to
  rounding for a coil set larger than 1e-14 m and not for a smaller one. The first review
  round of the pull request measured it on the two coils of the test of the slope, with
  8 points, a ratio of 1.5, a rotation of 0.2 rad, two places on a side and a smoothing
  length of a hundredth of the size: scaled with their smoothing length to 1e-20 m,
  1e-27 m and 1e-28 m, the value over the scale is lower than at the size as given by a
  relative 1.6e-10, 1.6e-3 and 1.5e-2, where it was the same to 6e-16 before the point.
  The 1e-30 m is the maintainer's number and is kept.
- **Point 2.** `winding_pack_set_plasma_clearance` returns a constant `inf` where its
  arguments say that there is no gap: no coil or no point of the plasma, which the
  shapes say, and also no point on the coils, a `point_count` below 1, which gave `inf`
  in the same way. Its derivatives are zero in every argument, the smoothing length
  included, in both modes. As a constant it no longer depends on the smoothing length:
  the smooth minimum of no gaps was `nan` at a length of zero and `-inf` at a negative
  one, and is `inf` at both now. The three other functions that give `inf` where they
  have nothing to compare, `winding_pack_set_coil_clearance`, `curve_set_coil_distance`
  and `curve_set_plasma_distance`, are as they were. The docstring of the first says
  that the derivative of that `inf` in the smoothing length is `nan` or `inf`, those of
  the two distances say nothing of it, and the point names the clearance to the plasma
  alone.
- **Point 3.** The docstring of `winding_pack_width` says in both clearances that the
  derivative at a width of zero is the slope from above. For
  `winding_pack_set_plasma_clearance` that had to be made so first: it takes the gap to
  the same pieces and returned the same mean of two slopes, -0.448052 where the slopes
  from above and from below are -0.444697 and -0.451407 in the case of its test. It
  gives its pieces the half sides of point 1. The other sentence of the point, on the
  derivative of a result of `inf` in the smoothing length, went with point 2: a result
  of `inf` is now a constant there.
- **Point 6.** `fusion_power` itself gives `nan` for a negative temperature on the axis,
  and no longer leaves that to its formula, which gave 0 from a temperature peaking of
  5e5 at -15 keV, the case of the issue. The derivatives there are zero, as they were
  where it gave `nan`. `bremsstrahlung_power` is not changed: its `nan` comes from the
  root of the temperature on the axis, outside the integral over the profiles, and it
  gives `nan` at the six peakings from 0 to 1e30 that the test of `fusion_power` takes.
- **Point 8.** The docstring of `surface_element_area` says that an area which is zero in
  exact arithmetic is zero or a rounding error as it is computed, no larger than the
  bound of `surface_normal` times the two steps of the grid, that the derivatives of an
  area computed as zero are returned as zero, and that those of a rounding error are
  finite and without meaning. It said that the area was zero with derivatives of zero. A
  test holds the flat ring of the issue: 0 at its outer edge, 1.2e-15 m^2 at its inner
  edge, with derivatives of 6.0e-16 m there.
- **Point 10.** `test_frame_is_nan_where_its_numerator_is_within_the_bound_of_the_docstring`
  now holds the value of `winding_pack_bend_radius` just beyond the bound too. There the
  frame turns about the tangent so fast that each corner of the winding pack moves on a
  circle about the centre line. The four corners of that cross-section then have half the
  diagonal for their radius, the other cross-sections have radii many smoothing lengths
  above it, and the smooth minimum is half the diagonal less `l ln 4`, 4.623e-3 m in the
  test. The test compares with it to a relative 1e-2. On the machine that ran it first,
  26 of its curves were just beyond the bound, and the result was below that value by a
  relative 1.3e-3 at the most and above it by 6.2e-6. With ten times the bound handed to
  `_frame_rate` alone the test fails, with 0.26 m at the first of those curves, and the
  289 other tests of `tests/test_winding_pack.py`, `tests/test_bend_radius.py`,
  `tests/test_tape.py` and `tests/test_coils.py` pass. The issue had found that every
  test of five files passed with it, on the curves that the test drew then.
- **Point 11.** `as_scalar_grid` of `_validation.py` takes a scalar, or an array of a
  shape that broadcasts to one value for each point of each coil, and raises a
  `ValueError` that names the argument otherwise. `winding_pack_set_coil_clearance`,
  `winding_pack_set_plasma_clearance` and `winding_pack_set_peak_field` take their
  `winding_pack_rotation` through it, and so does `stellarator_coils`, which broadcast it
  in the same way and raised the same error of JAX. What a rotation may be is not
  changed: a shape that broadcast before does now.
- **Point 12.** `every_entry_is_finite` of `_guard.py` is the reduction that
  `flux._is_finite` and `clearance._has_a_result` both wrote. The first is gone, and the
  second calls it beside its own condition on the smoothing length.
- **Point 13.** `poincare_section` finds the lines that cannot be followed before their
  first step: those that start on the z axis, at a distance from it that is not finite,
  or where the field is not finite, as at a height that is `nan` or `inf` in a field that
  reads the height. Each of them ended in its first step before: the slope is not finite
  at a distance that is not finite, and where the field is not finite at the start there
  is no sense of the toroidal field for the steps to keep. The first two are known from
  the start, and the third from the field at
  the starts, which is asked once for its value alone, where it was asked once before
  for the sense of its toroidal part. Where `steps_per_turn` is 1 or more and another
  line can be followed from a finite place, the steps ask the field for such a line at
  the start of the first line that does, and not at its own: at that one place in every
  step, where the line that starts there asks the field in its first step. As the point
  was first built, such a line began every step at the distance from the axis and the
  height of that start, at the toroidal angle of the step, and the field was asked at the
  four places of a step from there. The first of the four is on the circle about the z
  axis through that start. The first review round of the pull request found a field whose
  derivative in a parameter is not finite on a part of that circle to which no line that
  is followed comes: reverse mode then gave `nan` for the derivative of the other line,
  where it had given zero before the point. The points of a line that cannot be followed
  are those that its own start gave before: `nan` throughout on the z axis, and otherwise
  `nan` from its first step, with its first point as it was. No value changes by more than a rounding
  error: a start whose height alone is not finite is still followed by a field that does
  not read the height. In a comparison made for that review round, of 280 sections of five
  fields with one to eleven lines, of which some cannot be followed, the points were
  those of `main` in every bit as the point was first built. With the line held at that
  one place they are in 270, and within 4.4e-16 m of them in the ten others. In the
  case of the issue the derivative of the second line in the current is zero to rounding
  in both modes, where reverse mode gave `nan`.
