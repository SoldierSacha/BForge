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
