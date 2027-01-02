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
  number, as at a width and a ratio of zero, is left as it is.
