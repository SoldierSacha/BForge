# Promises that the code did not keep: what was left of issue 118

Decided 2026-12-24, by the maintainer, with issue 118, for what pull request 119 had
left of it:

1. **Directions made of rounding (item 6).** `winding_pack_normal`,
   `winding_pack_binormal`, `curve_torsion` and `surface_normal` give `nan` where the
   vector that they take a direction from is no longer than the rounding error of the
   terms it comes from. The bound is derived, and the docstrings give it.
2. **Arguments with one entry for each point (item 7).** A `winding_pack_rotation` or a
   `magnetic_field` of another length raises a `ValueError` that names the argument,
   through `_validation.py`, as `tape.py` does, and the "Raises" sections say so.
3. **The small ones (item 8).** `blanket_volume` and `structure_volume` are evaluated as
   a product in place of a difference of two tori. Section 17.3 of `docs/validation.md`
   says that its sampled figures depend on the processor. `validation/README.md` no
   longer says that nothing of the folder runs in the tests.
4. **The record.** The entries of `docs/decisions/release-3.md` that items 1 and 4 and
   the row on the self-force of item 8 name are corrected where they stand, and so are
   the places of the comment of 2026-12-22 on the issue and the docstring of the comment
   of 2026-12-25. Item 3, a sentence of the notebook, is left to the session that is
   changing the notebook.

Added 2026-12-25, with the pull request of issue 118: the bounds of item 6, each to first
order in the machine epsilon `ε`, 2.2e-16. One rounded operation is wrong by `ε / 2` of
its result at the most.

- A coordinate of a derivative of a curve is a sum of the `M` terms of its series. A term
  is right to 6 of those units: three for its angle, two for the cosine or the sine and one
  for the product with the order. The sum adds one unit for each term. With `σ` the length
  of the vector of the sums of the magnitudes of the terms, the error of the derivative is
  at most `(M + 6) ε σ / 2`.
- A cross product has the error of each factor times the length of the other, and
  `3 ε / 2` of the product of the two lengths for its own products and differences.
  `curve_torsion` is `nan` where `r' × r''` is no longer than that.
- The normal of a winding pack is along `δ - (δ · t) t`, with `δ` the vector from the
  centroid and `t` the tangent. Its error is at most
  `(M + 6) ε (σ_0 + |δ| σ_1 / |r'|) + 8 ε |δ|`: twice the error of `δ`, twice `|δ|` times
  that of `t`, and three epsilons of `|δ|` for the scalar product, the product and the
  difference. The centre of a coil far from the origin enters through `σ_0`.
- A term of a derivative of a surface, with the orders `m` and `n`, is right to
  `5 (m θ + |n| N_p φ) + 4 + T` units of its amplitude, with `T` the number of terms. The
  amplitude is the size of its coefficient times the order that the derivative multiplies
  it by, and not its value at the point: the angles of the surface are floating-point
  numbers, so that the sine of an angle that should be `π` is 1.2e-16 and not zero. For a
  curve the phases are counted in whole numbers, a term that should be zero is zero, and
  the bound takes the values of the terms. The cosine and the sine of the toroidal angle
  add `4 φ + 3` units of a radial component. `surface_normal` is `nan` where the cross
  product of the two derivatives is no longer than the bound of a cross product with
  these errors.
- The bounds are sufficient and not sharp. On curves whose numerator is zero in exact
  arithmetic, every one of the 399 of the script of the issue and of the 200 of the tests
  gets `nan`. On curves moved off that case, a normal is returned wherever the exact
  numerator is longer than twice the bound, and it is then off by at most the bound over
  what is left of the length: the tests hold both.

Added 2026-12-25, with the pull request of issue 118: what else it settled.

- `as_scalar_or_scalar_set` and `as_counted_or_uniform_vectors` are the two checks in
  `_validation.py`. A `magnetic_field` of shape `(1, 3)` stays a uniform field, as the
  docstrings of `curve_force_per_length` and `winding_pack_peak_field` say. A rotation of
  shape `(5, 8)` for 8 points, which gave 5 frames, is now refused.
- The functions of a coil set (`winding_pack_set_coil_clearance`,
  `winding_pack_set_plasma_clearance`, `winding_pack_set_peak_field`) already raise a
  `ValueError` for a rotation that does not broadcast to one for each point of each coil.
  It is JAX's and does not name the argument. Issue 118 did not list them, and they are
  left as they are.
- The third entry of item 4 describes the solver of the magnetic axis as it was on
  2026-12-15. Since pull request 124 a closed line whose residue is zero is no axis, and
  the correction says so beside the figure of the issue, which was measured before.
- The sampled figures of section 17.3 are those of an Apple processor: the script printed
  them again there on 2026-12-25. The figures for three processors of the x86 family are
  those of the script of the issue and were not made again.

Added 2026-12-25, in the review of the pull request of issue 118: what the first round
found, and what was done.

- Three tests now hold the inequality itself, one for `curve_torsion`, one for the frame
  and one for `surface_normal`. Each makes curves or surfaces whose vector is of the size of
  its bound, within it for some and beyond it for others, writes the right-hand side out
  from the Notes, and asks that the points that are `nan` be those within it. The curves
  have that vector at a point of the grid that is not the first. The test of the frame asks
  the same of `tape_bending_strain` and of `winding_pack_bend_radius`, which take the frame
  with its bound.
- The test of a normal that is returned allowed twice what this file says, the bound over
  what is left of the length. It now allows that, which the reviewers measured to hold with
  a margin of more than ten.
- The Notes of `surface_normal` and this file said that a term of a surface is right to a
  fraction "of its magnitude", where the bound takes the amplitude of the term. Both say
  so now.
- One more test holds what `_across_rounding` says of a curve without a speed, that its
  bound is infinite: no test had held it.

Decided 2026-12-26, by the maintainer, on the report of the pull request of issue 118: the
three items of "Needs your attention" are accepted as they stand.

- The branch starts from that of issue 116 and not from `main`. After the pull request of
  issue 116 has merged, the branch takes in `main` and its base becomes `main`. If the
  lines that the branch adds are then the same as before, it needs no new review round.
- Commit 2529277 was read by no round to its end, and commit e996548 deleted what it wrote.
- No reviewer verified the figures of section 17.3 of `docs/validation.md` for three
  processors of the x86 family, or the rounding bounds on the processors of CI.

What the report listed under "Work to follow" is in issue 134, with what the pull request
of issue 116 left.
