# Derivatives at the edge of a domain

Decided 2026-12-24, by the maintainer, with issue 116: a rule on derivatives at the edge
of a domain, which `CLAUDE.md` has under "Physics conventions". Where a value is finite at
the edge of a domain, its derivative is the slope from inside, or zero where there is no
finite one, and the docstring says which. An output that is `nan` makes no derivative of
another output `nan`, in forward or in reverse mode. The rule on overflow is for values
and does not cover derivatives: `iss04_loss_power`, `loop_magnetic_field` and
`loop_vector_potential` at magnitudes near 1e30 keep the derivatives they had.

The maintainer decided with it how the cases of the issue are settled:

1. **The field on a face of a winding pack.** The derivative of
   `winding_pack_magnetic_field` at a place on a face is the slope from inside. The
   arctangent of a zero denominator has its limit from inside the conductor, and a place
   that rounding has put past a face, within the four machine epsilons that the function
   allows, is put on the face with its derivative kept. At a corner only the docstring
   changes: the number that is returned there for the derivative with respect to an
   offset is finite and is no slope, where the rule would have zero, and the derivative
   at a place that moves with the corner is right.
2. **One undefined point among others.** It is fixed and not only documented, by a
   guard before the division, the root or the logarithm, through one shared helper, and
   wherever a sweep over the public functions finds the fault. A coil whose current
   reaches zero matters most, since an optimizer can take it there.
3. **A bending strain of zero.** Its derivative is zero, as the docstring of
   `tape_bending_strain` said.
4. **The resistivity of copper in a weak field.** `copper_resistivity` no longer steps
   where the fit of the magnetoresistance begins. Below the smallest value of the fit
   the rise falls as the square of the field times `S`, as in the limit of a weak field,
   and is no longer zero. That is the choice of this package and not that of NIST
   Monograph 177. It changes the resistivity in a weak field, by up to the 0.2% of the
   step, and what is computed from it, `quench_current_density_limit` and
   `hot_spot_temperature`. At 12 T nothing changes. Sections 11.1 and 11.2 of
   `docs/validation.md` have the sizes.
5. **The smaller cases.** A quotient is written as a product where that removes the
   division, as in `operating_cost` and in `superconductor_current_density`, whose values
   move by rounding. The norm of a zero vector has a derivative of zero, in `curve_length`,
   `curve_speed_variance`, `surface_element_area` and the two radii of the coils of
   `stellarator_coils`. The derivative of `curve_set_deviation_sensitivity` with respect to
   an infinite `correlation_angle` is zero. The digits that reverse mode loses in the
   self-field of a thin conductor are stated in the docstrings and not recovered.
6. **One test walks every public function that computes a quantity**, and holds the rule
   at the edges that its docstring names, in both modes: `tests/test_edge_derivatives.py`.
7. **No value changes by more than rounding**, except `copper_resistivity` in a weak
   field and what is computed from it, and the gradient of `stellarator_coils` takes at
   most 5% longer.

Added 2026-12-25, with the pull request of issue 116: how the rule is kept. The helper is
`guarded` of `src/bforge/_guard.py`. It evaluates an operation where it is defined and gives
another value elsewhere: a constant, or the value of the operation itself, each with a
derivative of zero, or a quantity with finite derivatives of its own, as the limit beside
which `quench_current_density_limit` puts its slope from above. It either replaces the
arguments by 1 there, or, with `hold`, leaves them their values and cuts their derivatives, for an
operation that has no value at arguments of 1, as one of the shape of a coil. A result
that is `nan` or `inf` is put in by a choice between two values and not by a product,
because the derivative of a product with `nan` is `nan`: a product that follows a guard is
inside it. `guarded_formula` holds a cheap formula of scalars wherever its own value is not
finite, which it takes first.

Added 2026-12-25, with the pull request of issue 116: what the sweep found beyond the
scripts of the issue, and how each was settled.

- About forty functions of scalars had the fault at an argument of zero or below. Each has
  the guard, and its docstring says what the derivative is where the value is finite.
- A plant gives the result of one model to the next as an argument. A function of scalars
  therefore keeps the rule for an argument that is `nan`, and for one that is `inf` where
  the value is then not finite. A value that stays finite at an infinite argument is held
  only where another model can compute that argument: an infinite net electric power in
  `cost_of_electricity`, an infinite discharge time in `quench_current_density_limit`. An
  infinite argument that only a caller can give is outside the magnitudes that `CLAUDE.md`
  covers, and its derivative is as it was.
- `quench_current_density_limit` has its slope from above with respect to the copper
  fraction where there is neither copper nor helium, and zero where there is helium, whose
  slope is infinite.
- A result that a guard gives as `nan` has derivatives of zero, where some had `nan`. Where a
  sum only adds a `nan` to finite terms, as on the diagonal of the inductance matrix of
  conductors without a cross-section, the derivative is that of the finite terms, and means
  nothing either. The magnetic axis of `stellarator_coils` returned its `nan` by a product
  since pull request 124, so that its derivatives were `nan` too, and in reverse mode that
  product made the derivatives of every other result `nan` whenever they were taken
  together. A value that is `nan` cannot have a derivative of `nan` and pass none on in
  reverse mode, because both go by the same product. `optimize` gives a point up by its
  values, which are unchanged.
- The distances and the clearances of a coil set are `nan` for a coil with a point without
  a tangent or a frame, and for a smoothing length of zero, through many products. They
  find such a set from the segments or the pieces that stand for it, and give the result
  without a derivative. A pass of the search for the magnetic axis that meets a field that
  is not finite, or without a toroidal part, is worked out from zeros and set to `nan` at
  its end.
- A field line that meets a place without a field, or without a toroidal part in
  `poincare_section`, ends there. It is held at its last place while the other lines go on,
  so that the field is not asked for at a place that is not finite, and its points are set
  at the end. What `poincare_section` returned for such a line, `nan`, `inf` or a number
  that depends on the field function at places that are not finite, is kept: when a line
  has ended, the lines are followed a second time for it, as before and without
  derivatives. Returning `nan` alone for such a line would save that second pass and would
  change those values, which the decisions above do not allow.
- A field function of the caller that itself turns a derivative of zero into `nan` at the
  place where it has no field, as a product of its `nan` with one of its own parameters
  does, still passes that on: the docstrings of `trace_field_line` and of
  `poincare_section` say so. The fields of this package do not.

Added 2026-12-25, in the review of the pull request of issue 116: what the reviewers found
in the first round, and how each was settled.

- A conductor whose size is zero or below has no field, no force and no stress. Its `nan`
  came through a logarithm and quotients whose derivatives are not finite, so that in ten
  public functions and in three results of `stellarator_coils` a design of such a size made
  the reverse-mode derivatives of the results beside it `nan`, as on `main`. The field of a
  conductor and the regularization length are now given as they come out for such a size,
  with `hold`, and pass no derivative on. A ratio of zero, at which a winding pack has no
  second side, is held in the same way in the places on a winding pack, in the clearance
  between winding packs and in `winding_pack_bend_radius`, none of which has a value there.
- `quench_current_density_limit` without copper, helium or superconductor is `nan`. Its
  slope with the copper fraction was a product with the limit of copper alone, which is
  infinite without superconductor, and made the slope of a cable beside it `nan` in reverse
  mode, where `main` had a zero that was wrong. The `nan` is now put in by a choice.
- The inductance that `stellarator_coils` takes from the stored energy passes no derivative
  on where that energy is infinite, as for two coils on one centre line.
- `copper_resistivity` at a residual resistivity ratio of minus zero is minus infinity, as
  on `main`: the guard of this pull request had put plus infinity there. The docstring
  says that the result has the sign of the zero.
- Not covered: a coil set whose coefficients or currents, or a conductor whose size, are `nan`
  or infinite as the caller gives them, and a field of 1e30 T, at which the fit of the
  magnetoresistance overflows.
  The finite results beside them can have derivatives of `nan` in reverse mode, as on `main`.
  No model computes such a coil set, `CLAUDE.md` asks nothing of an input that is no number,
  and its rule on overflow does not cover derivatives.

Added 2026-12-25, in the review of the pull request of issue 116: what the reviewers found
in the second round, on the fixes of the first.

- The first fix had held the places on a winding pack for every size that is not above zero.
  A width of zero has places, at the centre of each cross-section, and so has a negative
  side: the clearance between winding packs is a number there, and lost the part of its
  slope that goes through the places, while its value stayed.
  The places are now held at a ratio of zero alone. The derivatives of the functions that
  take a size were then compared with `main` at every size inside and outside the domain,
  in both modes: none that was finite on `main` has changed, but for results that are `nan`.
- `winding_pack_set_plasma_clearance` is finite at a ratio of zero and a width above zero:
  it is the limit as the ratio goes to zero from above, because the second side is then
  beyond every point of the plasma. Its derivatives are now the slopes from inside, as the
  rule asks, and not zero as after the first fix or `nan` as on `main`: the one quotient by
  the ratio is guarded.
- The condition on the sizes in `winding_pack_set_stress` did nothing, because the force is
  `nan` at such a size, and is gone. Each case of a size in `tests/test_edge_derivatives.py`
  now returns its sizes beside its results, so that a result without a value that passed a
  derivative on to its own size would show.

Added 2026-12-25, in the review of the pull request of issue 116: what the reviewers found
in the third round, on the fixes of the second.

- With the quotient alone guarded, `winding_pack_set_plasma_clearance` again passed a
  derivative on from sizes at which it is `nan` or `inf`: a ratio of minus zero at a width
  of zero or above, and a ratio of zero at a width of zero or below. It is now held wherever
  its second side, the width over the ratio, is no number or is minus infinity. Where that
  side has no end, at a ratio of zero and a width above zero, it has its limit from above
  with its slopes, as before.
- The thirteen functions of the size cases of `tests/test_edge_derivatives.py` were then
  called at each pair of a width of 0.06 m, zero, minus zero and -0.06 m with a ratio of 1.5,
  zero, minus zero and -1.5 but the good one, of 0.06 m with 1.5, and those of a round
  conductor at a radius of zero, minus zero and -0.03 m, each beside a good size and with its
  sizes among its results: 159 cases, in both modes, of which 150 are the fifteen pairs for
  each of ten functions. No finite result has a derivative that is not finite. Against
  `main`, at the same sizes, no value is of another kind, and no derivative that was finite
  has changed but on results that are `nan`.

Added 2026-12-25, in the review of the pull request of issue 116: the fourth round, on the
fix of the third, found the code right and two things beside it. A sentence of the docstring
of `winding_pack_set_plasma_clearance` said that a ratio of minus zero gives `nan`. It
gives `nan` or `inf` for a width of zero or above: a negative width over a ratio of minus
zero is a side without an end, and gives a number without a meaning, as on `main`. And no
test held the slopes of that clearance at a width of zero, where a guard on sides above zero
would have kept the value and lost them: two cases of `tests/test_edge_derivatives.py` now
compare them with the slope from inside.

Added 2026-12-25, with the pull request of issue 116: what was measured against `main` at
6ce2832, on one machine, with scripts that are not committed.

- **The values.** The public functions were called at ordinary arguments and at edges, with
  and without compilation, and the results compared number by number. Apart from
  `copper_resistivity` in a weak field and what is computed from it, a value differs by at
  most 1.5e-14 of itself, and a derivative that was finite by at most 1e-12 of the largest
  entry of its array. The exceptions are results that rounding makes: a Poincaré section
  of lines in a field without a toroidal part, whose radii of 1e17 m and beyond differ from
  the last bit up and already move by factors of 8 to 3.6e20 on `main` when a start moves
  by one unit in its last place, and `curve_set_deviation_sensitivity` for two coils on one
  centre line with opposite currents, which its docstring says has no meaning.
- **The time.** The compiled gradient of a sum of every finite result of
  `stellarator_coils`, in reverse mode, with `main` and the branch called in turn in one
  process and the median taken of the ratios of a turn, over 60 turns, with the fixes of
  the first review round in. For 50 coils of 64 points without a magnetic axis it takes
  1.0% longer by the wall clock and 0.5% by the processor time. For the 8 coils with an
  axis of `tests/test_coils.py`, -0.1% and 2.0%. The quarters of each run are between
  -1.2% and +2.7%. Before those fixes the four figures were 0.6%, 0.8%, 0.7% and 1.3%, on
  a machine that other work was loading, where two processes called one after the other
  differed by far more than that.

Decided 2026-12-26, by the maintainer, on the report of the pull request of issue 116: the
wording of a sentence that the fifth round of the review, the last that was allowed, found
still wrong. For a width above zero over a ratio of minus zero, and for a width below zero
over a ratio of zero, `winding_pack_set_plasma_clearance` gives `nan` or `inf`, as on
`main`. The physics reviewer found `inf` for 43 of 12,473 random sets of coils. The
maintainer found it in 18 of 151,200 random cases, with `nan` in all others and a number in
none. The sentence of the docstring now reads, in the maintainer's words: "A ratio of minus
zero gives ``nan`` or ``inf`` for a width of zero or above, and so does a ratio of zero for
a width of zero or below." The two sentences above that said `nan` alone are changed where
they stand. So is the list of the sizes of the 159 cases, which named sixteen pairs where
the count is of the fifteen beside the good one. The maintainer allowed a sixth round for
this change, read by the fix-checker alone. The message of commit 346b038 says `nan` alone,
and stays as it is.

Decided 2026-12-26, by the maintainer, on the report of the pull request of issue 116: what
else the report asked.

- A derivative of zero for a result that is `nan` is accepted, and with it the changed row
  of section 20.1 of `docs/validation.md`. The maintainer tried it on coils that lose their
  magnetic axis: `main` gives `nan` for the derivative of every other result, even of
  `coil_set_length`, and the branch gives the values of a central difference. In the example
  of issue 122, `optimize` still refuses such a point by its value.
- The results that rounding makes and that differ from `main` are accepted: the Poincaré
  sections with radii of 1e17 m and beyond, and `curve_set_deviation_sensitivity` for
  opposite currents on one centre line. So is the running time. On the maintainer's machine
  the gradient takes the same time as on `main`.
- What else the reports of this pull request and of that of issue 118 listed under "Needs
  your attention" and "Work to follow" is in issue 134, which was opened before the merge:
  the kink of `winding_pack_set_coil_clearance` in the width at a width of zero, the
  derivatives of a plasma clearance that is `inf`, and ten more. On the `inf` beside a
  finite clearance the maintainer remarked that a set without a coil or without a point of
  the plasma is known from the shapes of the arrays, so that a constant `inf` there may
  settle both points at once.
- The branch takes in `main`, which has pull request 130. The one conflict is in
  `validation/papers.md`, and the rows of both sides are kept. The tables of the notebook do
  not change: the maintainer ran it with `main` and the branches of issues 116 and 118
  together.

Added 2026-12-26, with the pull request of issue 138: the second pass of
`poincare_section`, which an entry above kept, is gone. With issue 138 the maintainer
decided that a line that has ended is `nan` alone:
`docs/decisions/release-3/2026-12-26-issue-138-field-lines-that-turn-back.md`.
