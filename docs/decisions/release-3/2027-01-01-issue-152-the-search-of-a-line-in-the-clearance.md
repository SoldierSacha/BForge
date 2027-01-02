# The search of a line in the clearance of winding packs: issue 152

Decided 2027-01-01, by the maintainer, in answer to the two items that pull request 150
(issue 128) had listed under "Needs your attention", both in
`winding_pack_set_coil_clearance` as it was on `main` since pull request 127:

1. Pull request 150 merges as it is. The two items go to one issue, 152, which one pull
   request settles at once, from the merged `main`.
2. **The line that is not counted at a width of zero.** The cause is in
   `_part_between_ends`: for a line that lies in the plane of an end, the distance of its
   first end beyond the plane and the change of that distance to its other end are both
   rounding, and their quotient cuts the line at a random place. The cure: the change is
   taken as zero where it is no more than 64 roundings of the sum of its terms, which are
   `|plane[0]|` and, for each end of the line, `|place[0]|`, `|plane[1] * place[1]|` and
   `|plane[2] * place[2]|`. A test fails without it.
3. **The place that the search finds on a line.** Only the statement is wrong. The place
   is the nearest across the piece, but the gap also has a part beyond the end of the
   piece, so the gap found can lie above the lowest one. The statement is corrected in
   the docstring and in section 12.1 of `docs/validation.md`, with the size and the order
   measured without sides and with them. The search stays as it is.

Added 2027-01-01, with the pull request of issue 152: the cure as it was built.

- A rounding is read as half the machine epsilon, which is `_ROUNDING_UNIT` of the
  library: the bound is `32 ε` of the sum of the terms.
- [`validation-a-line-in-the-plane-of-an-end`](#validation-a-line-in-the-plane-of-an-end)
  has the cases. On crossing circles without sides, taken as they are, moved, turned and
  scaled, the result left its closed form at 396 of 4,608 clearances on `main` and leaves
  it at one with the cure.
- The one is a set that is turned and 37 m from the origin. The sum of the cure has the
  rounding of the terms and not that of the positions that the offsets come from, which
  grows with the distance from the origin. The cure is kept as the maintainer set it, and
  the case is recorded there.
- A line whose change is within the bound is treated as a line whose change is zero was
  before: that plane does not cut it. On 120 coil sets drawn at random one clearance changes, by
  2.2e-16 m.

Added 2027-01-01, with the pull request of issue 152: the statement as it was corrected.

- The bound of section 12.1 is one on the distance across the piece of the place that is
  found, and is zero without twist. The gap of a place beside a piece also has the part
  beyond the end of the piece as that end is at the nearest edge, which is up to
  `tan(beta)` times the distance across, with `beta` the angle by which the plane of an
  end leans against the cross-section. Where the pack does not twist, the gap found, at
  the distance `eta` across, is above the lowest gap of the line in that piece by up to
  `eta (sec(beta) - 1)`, which is `eta (kappa ds)^2 / 8` to the leading order: of the
  second order of the spacing. Where it twists, the bound of the search comes on top.
- [`validation-the-gap-found-on-a-line-beside-a-piece`](#validation-the-gap-found-on-a-line-beside-a-piece)
  has the size in closed form, without sides and with sides of 0.1 and 0.2 m: 7.2e-4,
  6.0e-4 and 4.8e-4 m with 64 points on the two circles of the issue, and a quarter of
  that with 128. Three tests hold it. The measurements are closed forms that the tests
  hold the library to, and not runs of a script: beside the long runs of another session
  the machine ran tests alone.

Added 2027-01-01, with the pull request of issue 152: the maintainer also asked, with the
same answer, for the three stale sentences that the report of pull request 150 listed
under "Work to follow".

- The lengths of a piece and of a tangent segment differ in the second order of the step
  where the speed along the centre line changes, and in the third where it is even, as on
  a circle. The docstrings of the two clearances and section 12.8 of `docs/validation.md`
  said the third order.
- The docstring of the test helper `circles_crossing_at_a_point` says that the crossing
  lies `second_offset` steps before the first point of the second coil, where it said
  after.
- The entry of 2026-12-23 in `docs/decisions/release-3.md` on a width of zero has a dated
  correction where it stands.
