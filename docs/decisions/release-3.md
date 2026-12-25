# Decisions of release 3: magnet depth

Decided 2026-11-27: release 3 is ten pull requests, each with its own approved plan.
Below the list, each pull request added what it decided, dated, until decisions got a
file each. A later decision of release 3 is a file of its own, as `CLAUDE.md` says under
"Decisions". `docs/investigation.md` has the direction of the project and, in its
section 13, the decisions that hold for every release.

1. Coil centre lines as Fourier curves: position, tangent, curvature, torsion,
   length and the closed polyline for the filament functions. Validated against
   the circle and the ellipse in closed form.
2. Self-field and self-force of a coil with a circular cross-section, by the
   regularized Biot-Savart integral of Hurwitz, Landreman and Antonsen
   ([arXiv 2310.09313](https://arxiv.org/abs/2310.09313)), and the force from the
   other coils. Validated against the hoop force of a circular loop and the force
   between two coaxial loops.
3. Rectangular winding packs: the frame of the winding pack, the field inside the
   conductor and its peak
   ([arXiv 2310.12087](https://arxiv.org/abs/2310.12087)). Validated against a
   straight bar, a thick circular coil and a bundle of filaments. The frame must
   stay defined where the curvature of the centre line is zero, as the centroid
   frame does. The Frenet frame does not: its normal is undefined at a straight
   point and turns abruptly near one.
4. Inductance and stored magnetic energy, with the plant's model of the stored
   energy. Validated against the mutual inductance of coaxial loops and the long
   solenoid.
5. Forces on a coil set and the stress in the coils, with the plant's model of the
   stress. Validated against the hoop stress of a thin solenoid.
6. Critical current of a high-temperature superconductor, its temperature margin
   and the strain of a wound tape. Validated against the published fit and the
   strain of a circular coil.
7. Protection against a quench: the time to discharge the stored energy, the
   hot-spot temperature and the current density they allow, with the plant's
   model of that limit. Validated against an exponential discharge in closed form
   and against PROCESS.
8. Clearances between coils and from coils to the plasma, and the smallest bend
   radius, in forms an optimizer can differentiate.
9. Coil optimization: stellarator symmetry, the normal field on a given plasma
   boundary, the results of 2 to 8 as constraints, the sensitivity to
   manufacturing tolerances and the import of MAKEGRID coil files.
10. The fidelity loop: the results for a coil set correct the plant's models of
    the peak field, the coil current, the largest force per length and the
    distance to the plasma near the design.

- The plant's models of the stored energy, the stress and the quench limit, which
  release 1 deferred, come with pull requests 4, 5 and 7, so the tenth is the
  fidelity loop alone.
- SIMSOPT is a reference from pull request 2 on, as PROCESS was in release 1: run
  at a pinned version outside the tests, with tolerances written into
  `docs/validation.md` before its results are read. It is not a dependency.
- The coefficients of a curve are stored in the order of SIMSOPT's
  `CurveXYZFourier`, and every integral along a curve is a sum over a uniform grid
  of the curve parameter.
- Added 2026-11-27, with pull request 2: the self-field is evaluated as Eq. (26)
  of Hurwitz, Landreman and Antonsen, with the integral of the subtracted term
  in its limit for a small conductor, Eq. (25), as SIMSOPT does. It differs from
  the regularized integral, Eq. (17), by the order of the squared ratio of the
  conductor radius to the scale of the coil, which the model neglects in any
  case, and the net force of a coil on itself is zero only to that order.
- Added 2026-11-27, with pull request 2: the field of the other coils at a coil
  is that of the polylines of `curve_filament_vertices`, with an error of second
  order in the number of segments, and not a second field function that sums
  over the smooth curve. The force functions take a field at the points of the
  coil and return a force per length, `curve_self_force_per_length` being the
  force in `curve_self_magnetic_field`. The radius of the conductor is
  `conductor_radius`.
- Added 2026-11-27, with pull request 3: the frame is the centroid frame, and the
  two sides of a winding pack are given by the plant's `winding_pack_width`, along
  the normal of the frame, and `winding_pack_ratio`. The self-field of a round and
  of a rectangular conductor are one expression, in the length whose square
  regularizes the Biot-Savart integral, which for a rectangle is Maxwell's
  geometric mean distance of the rectangle from itself.
- Added 2026-11-27, with pull request 3: the model of the field in the conductor
  has the current along the tangent of the centre line, as its source has. The
  turns of a wound conductor keep their place in the winding pack, and where the
  frame twists they add a field along the tangent that the model lacks. No source
  was found for that field, so it is left out and its effect is measured instead:
  section 5.2 of `docs/validation.md`. It does not enter the self-force at the
  order of the model, and changes the largest field strength of the coil of the
  tests by 2.4e-5 at most.
  - Pointer added 2026-12-12, with issue 86: the model has a field along the tangent of
    its own, and 2.4e-5 is `f² / 2` of the bundle, not what the largest field strength
    changes, which is 6.8e-6 at the most. The entry "Decided 2026-12-12, by the
    maintainer, for issue 86", below, has the correction.
- Added 2026-11-27, with pull request 3: `winding_pack_peak_field` takes the field
  of the other coils on the centre line and holds it uniform over a cross-section,
  as the force functions do. Its error is about that field times the width of the
  pack over the distance to those coils. The field of a coil set at the surface of
  each conductor waits for pull request 5. The largest field of a straight bar is
  at the middle of its narrow faces, not of its wide ones.
- Added 2026-11-27, with pull request 3: a bundle of filaments that fills the
  conductor, summed by `filament_magnetic_field`, checks the self-force of a
  rectangular and of a round conductor on a curve that does not lie in a plane.
  For the round conductor of pull request 2 this is a check that does not rest on
  the paper it follows: the two agree within 0.1%. The tolerances of the
  comparisons with the bundle were set after the results were known, so they are
  consistency checks, as the comparison with Stellaris is, and not validations.
- Added 2026-11-27, with pull request 4: a coil set is one array of shape
  `(C, M, 3)`, `coil_set_coefficients`, with one `curve_coefficients` for each
  coil and rows of zeros for a coil of lower order. All its coils share
  `point_count` and the conductor. One array can be differentiated and mapped
  over, which a list of arrays cannot. Pull requests 5 and 9 take a coil set in
  the same form.
- Added 2026-11-27, with pull request 4: the inductance matrix has the
  self-inductances on its diagonal and the mutual inductances elsewhere, so the
  self-inductance of one coil is the matrix of a set of one. The self-inductance
  adds back the integral of the term it subtracts, a complete elliptic integral,
  and not its limit for a thin conductor, which is what pull request 2 adds back
  for the field. The sum then converges to the regularized integral itself. On the
  curve of the tests the limit would leave it 6e-5 away.
- Added 2026-11-27, with pull request 4: the plant's inductance has the form of
  PROCESS, the reference value times the square of the coil minor radius over the
  major radius, without the factor of PROCESS for the number of coils, which
  PROCESS sets to one. With the same current in every coil it is the sum of all
  entries of the inductance matrix, which is how pull request 10 will correct it.
  The stored energy is an output only, until pull request 7 uses it.
- Added 2026-11-27, with pull request 4: the long solenoid of this list is a
  solenoid of thin tape against the current sheet of Lorenz. The matrix has the
  mutual inductance of two turns as that of filaments at their centres, so its sum
  is below the current sheet by Rosa's correction for a winding, 1.2% for 40 turns
  in a length of four radii. The tolerance fixed in the plan, 1%, came from an
  estimate that counted neighbouring turns alone and from a prototype with too few
  points, and was not met. The comparison is now with Lorenz's value less Rosa's
  correction, at a tolerance set after the result was known, so it is a
  consistency check: section 6.2 of `docs/validation.md`. The comparison with
  SIMSOPT in section 6.1 is the validation.
- Added 2026-11-28, with pull request 5: the force on every coil of a coil set is
  that of its own field and of the field of the other coils on its centre line.
  For a coil set that field is summed over the uniform grid of each other coil,
  and no longer taken from a polyline, as pull request 2 decided for two coils: the
  sum converges geometrically where the polyline is of second order, it is the sum
  of the inductance matrix, so that the net force on a coil is the gradient of the
  energy to the error of the sums, and SIMSOPT takes the same sum. It is not a
  public field function. The functions of pull request 2 are unchanged.
- Added 2026-11-28, with pull request 5: the peak field of a coil set has the
  field of the other coils at each sampled place of the surface of a conductor,
  which pull request 3 had left for this one. The other coils are filaments on
  their centre lines, so the result is not to be trusted where two conductors
  nearly touch.
- Added 2026-11-28, with pull request 5: the stress of a coil is the pressure
  with which the force on its winding pack presses on the ground insulation, the
  force per length over the side of the winding pack along its binormal, as Lion
  et al. state it (Nucl. Fusion 61, 126021 (2021), Eq. (44)). No other stress has
  a source that holds for a coil of any shape: the two papers of 2026 named in
  section 3 of `docs/investigation.md` compute it by finite elements. There is no function for a hoop
  stress. A coil that a case and a structure hold in place has no hoop stress
  that its own load determines, and the stress in that structure needs its
  design.
- Added 2026-11-28, with pull request 5: the thin solenoid of this list is a
  stack of 81 turns of thin tape. Its force per length is within 1e-5 of the sum
  of the closed forms of its turns. In a thin solenoid the pressure on the winding
  is the magnetic pressure and the hoop stress is that pressure times the radius
  over the thickness. The stack is 0.65% below both for a current sheet of its
  length, because its turns are filaments at their centres, and that sheet is 5.4%
  below an infinitely long one: section 7.2 of `docs/validation.md`.
- Added 2026-11-28, with pull request 5: the plant has the largest force per
  length on its coils and the stress it puts on the insulation, in the form of
  PROCESS: the force follows the coil current and the peak field from a reference
  value, and the stress is that force over the toroidal width of the winding pack.
  PROCESS stores a force per volume and the area of a winding pack and uses only
  their product, so the plant takes that product as one input. The stress is an
  output, which a design limits with a constraint. With the critical current it
  is the second limit on the current density of the coils; protection against a
  quench, the third, comes with pull request 7. The comparison with PROCESS is a
  consistency check, because its numbers were read before the tolerance was
  written: section 7.3 of `docs/validation.md`.
- Added 2026-11-28, with pull request 5: the form of PROCESS takes the largest
  force per length to follow the peak field. That is exact for a coil set resized
  as a whole. It fails where the winding pack alone is resized: the peak field
  follows the width of the winding pack and the force hardly does, so the plant's
  stress is too high for a winding pack narrower than the reference one and too
  low for a wider one. Section 7.4 of `docs/validation.md` measures it. The
  review of pull request 5 found it. Decided 2026-11-28: the plant keeps the form
  of PROCESS for now, and the fidelity loop of pull request 10 corrects it from
  the results of a coil set.
- Added 2026-11-28, with pull request 6: the strain of a wound tape is that of
  Paz-Soldan ([arXiv 2003.02154](https://arxiv.org/abs/2003.02154), Eqs. (1) to (3))
  at the edge of the tape: from bending in the plane of the tape, from twisting, and
  their sum, which that paper limits to 0.4%. The tape is wound flat on the winding
  pack of pull request 3, its wide face perpendicular to the normal of the pack, as
  a pancake on a bobbin, which is the convention of that paper and of SIMSOPT. A
  tape stacked the other way has a quarter turn added to its rotation. The strain
  from bending out of the plane of the tape is left out, as in that paper: it is
  smaller by the ratio of the thickness of the tape to its width, and it depends on
  where the superconducting layer sits in the tape, for which no source was found.
- Added 2026-11-28, with pull request 6: the twist of a tape needs the rate at which
  the rotation of the winding pack changes along the coil. A rotation given at each
  point is differentiated as the trigonometric polynomial through its samples, so
  the functions of pull request 3 keep their argument, and the points must resolve
  the rotation. The frame is differentiated along the curve by JAX, as SIMSOPT does.
  On the circular coil of this list a tape at a constant angle to the centroid frame
  does not twist and bends in its plane with the sine of that angle: a tape of 4 mm
  on its side reaches 0.4% at a radius of 0.5 m. The comparison with SIMSOPT is
  section 8.1 of `docs/validation.md`.
- Added 2026-11-28, with pull request 6: the critical current of a
  high-temperature superconductor is the fit of P. V. Gade's thesis (KIT, 2019,
  DOI 10.5445/IR/1000098163, Eq. (5.18) and Table 5.2) to a tape of REBCO of
  SuperPower of 2011 or earlier, in a field perpendicular to the tape. Its seven constants are
  those of `jcrit_rebco` of PROCESS, which names no source for them. The current
  density is that in the layer of REBCO, which the thesis does not say and its own
  conductor shows: section 8.3 of `docs/validation.md`. The measurements behind
  the fit stop at 20 T at 4.2, 14 and 50 K, at 15 T at 22 and 33 K and at lower
  fields from 65 K on. Beyond them it is an extrapolation, and it cannot validate
  the coils of Stellaris, which are at 24.9 T. It also understates the tapes
  made since, mostly because their layers are thicker. Section 8.4 of that document
  has the numbers.
- Added 2026-11-28, with the review of pull request 6: the thesis prints a
  critical temperature of 90 K for its fit and plots the fit of 92 K. PROCESS has
  the printed 90 K. So has the function, which is then lower by 1.6% at 20 K and
  15 T and by 8% at 50 K and 10 T: section 8.3 of `docs/validation.md`. Decided
  2026-11-28: the function keeps the printed 90 K.
- Added 2026-11-28, with pull request 6: the other fits were set aside for these
  reasons. Senatore et al. (2016 and 2024) give their parameters in figures and in
  tables for single fields. The two other fits of REBCO in PROCESS have constants
  that PROCESS chose or fitted itself. The scaling law of Succi et al. (2025) is of
  tapes of today and was compared with measurements up to 31 T at 4.2 K, but its
  own measurements stop at 15 T, and neither the paper nor the thesis could be read:
  their repositories turn automated readers away. It is the fit to take up if a
  later release needs the tapes of today.
- Added 2026-11-28, with the review of pull request 6: a task to follow, in a
  pull request of its own, is to check the fit against measurements of
  SuperPower above 20 T. A talk of SuperPower at MT-21 of October 2009 plots the
  series of the thesis and carries the one at 4.2 K on to about 31 T. The review
  reads the function as 24 to 42% high against the points at 50 K between 24 and
  33 T, which would make a margin of REBCO optimistic there. That reading has not
  been reproduced. Until the check is made the fit is unverified above 20 T, as
  the docstrings of the two functions say.
- Added 2026-11-28, with pull request 6: the temperature margin is the current
  sharing temperature less the conductor temperature, with the current sharing
  temperature that at which the fit has fallen to the current density of the tape.
  The fit has no closed inverse, so the root is found by eight Newton steps in the
  logarithm of the reduced field over its complement, where the equation is concave
  and four steps suffice over the range of the fit. The derivatives are those of the
  root, by the implicit function theorem through `jax.custom_jvp`, and not those of
  the steps. Beyond the critical current the margin is negative, so that a
  constraint on it has a gradient there.
- Added 2026-11-28, with pull request 6: the plant keeps Nb3Sn. The two functions
  of REBCO take the plant's names, so a design passes them as `extra_models`, with
  `superconductor_fraction` the fraction of the winding pack that is REBCO.
- Added 2026-12-01, with pull request 7: the coils are discharged after a quench
  with the time constant `dump_time`, twice the stored energy over the number of
  coils, the largest voltage across a coil and the current of the conductor (Lion et
  al. 2021, Eqs. (50) and (52)). The current is that of one turn, as in Kovari et al.
  (2016), Eq. (24), and in the code of PROCESS, where the second form of Eq. (50) of
  Lion et al. has the current of the coil. The voltage and the current of a turn are
  inputs of the plant, so that `stored_magnetic_energy` of pull request 4 now has a
  use. PROCESS takes the time constant as an input and computes the voltage.
- Added 2026-12-01, with pull request 7: the current density that a quench allows,
  `quench_current_density_limit`, is that at which the place of the quench reaches a
  given temperature when no heat leaves it: Eq. (B.14) of Lion et al. without the
  term of the superconductor, with the current constant for a detection time before
  it decays. It is given as a current density in the superconductor, to compare with
  `superconductor_current_density`. With the critical current and the stress it is
  the third limit on the current density of the coils, and a design states it as
  `at_most("superconductor_current_density", "quench_current_density_limit")`. The
  interim cap that `release-1.md` asked for is no longer needed.
  `hot_spot_temperature` is its inverse. It takes the plant's names and is passed as
  one of the `extra_models`: it is not a model of the plant, because it is `nan` for a
  hot spot above 300 K, which an iterate of an optimization can reach.
- Added 2026-12-01, with pull request 7: the resistivity of copper is Eq. (8-1) of
  NIST Monograph 177 with its magnetoresistance, Eq. (8-7), the heat capacity of
  copper that of White and Collocott (1984), and the heat capacity of helium that of
  the 0.600 MPa isobar of NIST Technical Note 1334. PROCESS has two tables without a
  source in its stellarator model, which were not taken. Each source was audited
  before the code was written. Decided by the maintainer on 2026-12-01, from the
  audits: the exponent of Eq. (8-1) is `P2 - 1.14`, where the monograph and the report
  behind it print a plus; the residual resistivity is 15.53 nΩ m over the ratio, as in
  the monograph; the magnetoresistance is applied down to the smallest value of its
  fit and is zero below; the heat capacity of copper is not that of Eq. (7-1) of the
  monograph nor that of the NIST page of cryogenic properties, which do not give their
  own tables; the superconductor takes up no heat, because no source that could be
  opened prints the specific heat of Nb3Sn from 22 K to 300 K. Section 11.1 of
  `docs/validation.md` has the numbers.
- Added 2026-12-01, with pull request 7: the helium is counted at a constant pressure
  of 0.6 MPa, where a design gives a `helium_fraction`. That is optimistic: in a
  quench its pressure rises and drives it out of the conductor. A fraction of zero
  gives the conservative limit, that of the copper alone, and the docstrings say so.
  Decided by the maintainer on 2026-12-01.
- Added 2026-12-01, with pull request 7: the model of the quench leaves out the heat
  that the steel and the insulation take up, the fall of the field during the
  discharge, and the rise of the resistivity of copper under neutrons, for which the
  `residual_resistivity_ratio` is to be that at the end of the life of the coil. It
  also leaves out the third limit of Lion et al., their Eq. (54): the stress on the
  vacuum vessel during a fast discharge, which they scale from one calculation for
  W7-X. Nothing therefore limits the dump time from below but the voltage that a
  design gives. Section 11.4 of `docs/validation.md` lists these.
- Added 2026-12-01, with pull request 7: the integral of the heat balance is a sum of
  eight Gauss-Legendre points in the logarithm of the temperature on each interval
  between two temperatures at which a property changes its polynomial, which agrees
  with an adaptive quadrature to 1e-12. The hot spot is found by halving its interval
  sixty times, and its derivatives are those of the root, by the implicit function
  theorem through `jax.custom_jvp`, as for the temperature margin of pull request 6.
  Section 11.2 of `docs/validation.md` compares both with independent integrations.
- Added 2026-12-01, with pull request 7, after its first run of CI failed on Linux:
  `hot_spot_temperature` takes a heating as reaching 300 K when it is above the heating
  that reaches 300 K by at most 512 machine epsilons of it, and returns 300 K. Without
  the allowance the limit for 300 K gave `nan` in about a quarter of designs. The
  allowance is sized from two bounds: the integral is a sum of 304 terms, which is
  taken in another order for another shape of the arguments, so that the two functions
  can differ by 303 epsilons in it, and the six operations from the heating to the
  limit and back add 4.5. A first allowance of 8 epsilons left out the order of the
  sum, and the physics review found a design whose limit, taken alone, gave `nan` in
  an array of 16. A current density above the limit by 512 epsilons or more still
  gives `nan`. Where no halving moved an end of the interval, the root is that end
  itself, so that no current gives `conductor_temperature` exactly and the root never
  lies outside the range of the properties. The inputs are not given an allowance: a
  `conductor_temperature` or a `hot_spot_temperature_limit` one float outside 3.6 K to
  300 K gives `nan`.
- Added 2026-12-01, with pull request 7, from the same review: in the sum that takes
  the integral of the heat balance, the first piece begins at the lower temperature
  itself and the last one ends at the upper temperature itself. They were cut against
  3.6 K and 300 K, as the temperatures between the pieces are cut against the two
  ends, and JAX halves the derivative of a cut where it ties: the derivatives of
  `quench_current_density_limit` and of `hot_spot_temperature` with respect to a
  temperature at exactly 3.6 K or 300 K were wrong.
  The root of the hot spot takes the derivative with respect to
  `conductor_temperature` from the integrand there, so that without a current the hot
  spot follows the conductor temperature one to one. A first repair, which gave the
  integral the derivatives of its ends through `jax.custom_jvp`, was dropped after
  the review found that it left second derivatives wrong and gave a `nan` gradient
  for a temperature limit below 3.6 K.
- Added 2026-12-01, after pull request 7, for issue 47, which its review left: three
  inputs that are not physical. A `hot_spot_temperature_limit` at or below
  `conductor_temperature` gives a limit of zero with a zero gradient, also at 0 K and
  below, where it gave a `nan` gradient or `nan`, unless the times sum to zero, where
  it is `nan` as before: the integral then ends where it begins, and the logarithm of
  that limit is not taken. Without copper and without a current
  `hot_spot_temperature` gives `conductor_temperature`, follows it one to one and has
  no other slope, where its gradients were `nan`.
- Added 2026-12-01, with pull request 7: the comparison with PROCESS is a
  validation: its tolerances were committed before PROCESS was run. On `helias_5b`
  the dump time agrees to rounding, and the limit without a field is 0.2% below what
  PROCESS prints, with a temperature limit of 154.2 K and a residual resistivity
  ratio of 100 assumed, where the tolerance was 10%. Against the tokamak model of
  PROCESS, the resistivity of copper agrees within 0.24% and the limit of a cable
  without superconductor at 12 T within 1.7%. The plant takes the limit at its peak
  field, where it is 21.5% below what PROCESS prints, because the tables of the
  stellarator model of PROCESS have no magnetoresistance. Section 11.3 of
  `docs/validation.md` has the numbers.
- Added 2026-12-01, with pull request 7: no design in this repository carried the cap
  that `release-1.md` asked for, and the notebook of `examples/` has none to replace.
  Its design point is the HELIAS 5-B point as PROCESS solves it, from an input that
  does not apply the quench limit of PROCESS. There the superconductor carries
  3.7e8 A/m², where `quench_current_density_limit` allows 2.2e8 A/m² for a conductor
  of 180 kA discharged at 3 kV, in 9.8 s, after 3 s, to 150 K. Reported only, from a
  copy of the notebook's cells that is not in the repository and that no reviewer
  checked: with the limit as a seventh requirement, at the fixed size of the plasma,
  the optimizer finds no design within the notebook's bounds that meets all seven at
  3, 4.5 and 6 kV, and the most net electric power is 309 MW at 8 kV and 450 MW at
  10 kV, where the six requirements give 1104 MW.
- Decided 2026-12-01, by the maintainer: the notebook keeps its six requirements in
  pull request 7. It is given the inputs of the quench model and its numbers do not
  change. The limit becomes a requirement of the notebook only after issue 45 is
  answered: whether the `helias_5b` design of PROCESS meets PROCESS's own quench
  constraint, what the optimum is with `copper_fraction` and the winding pack free to
  vary, and a dump voltage from a published design.
- Added 2026-12-02, with pull request 8: the clearances and the bend radius are each
  one length for a whole coil set, which a design bounds with `at_least`: the smooth
  minimum of the Kreisselmeier-Steinhauser function, as G. A. Wrenn writes it (NASA
  Contractor Report 4220 (1989), Eqs. (3), (4) and (6)), over the gaps or the radii that
  a function samples. It is at most the smallest of them and below it by at most
  `smoothing_length` times the logarithm of their number, which grows with the samples.
  The penalties of SIMSOPT were not taken: each has its threshold built in and is no
  distance. The paper of Kreisselmeier and Steinhauser (1979) was not opened: the
  function is cited from Wrenn, a scan whose equations were read from rendered pages.
- Added 2026-12-02, with pull request 8: a winding pack stands as one straight box for
  each cross-section, with the frame and the sides of pull request 3, and a centre line
  as its tangent segments. A gap is the distance from a point to a box, and negative
  inside it, by the depth below the nearest side, so that a constraint has a gradient
  where two winding packs overlap, as the margin of pull request 6 has. No source was
  found for a gap between winding packs: the boxes and the sign are choices of this
  pull request. The distance between sampled points alone was not taken: its error is
  the square of their spacing over twice the gap, which is useless for winding packs a
  few centimetres apart.
- Added 2026-12-02, with pull request 8, after the plan was approved and before any
  code: a box is longer than the plan had it. The plan gave it half the spacing of the
  cross-sections to either side. On the outside of a bend the cross-sections are
  farther apart, and such boxes leave a wedge between them, half of which is
  `a kappa ds / 4` wide: a gap there is too large at first order in the spacing. The
  half-length is now half that spacing at the corner on the outside of the bend, by the
  factor of Eq. (9) of arXiv:2310.12087, so that neighbouring boxes meet. On a coil of
  radius 2 m with 32 points and a winding pack 0.3 m wide, a point of the outer face
  itself, midway between two cross-sections, is 4.8 mm outside boxes of the length of
  the plan and 10.3 mm inside the boxes as they are, by the loop of the tests: the
  second is within the bound of the next entry but one, and on the side on which a
  clearance is too small.
- Decided 2026-12-02, by the maintainer, at the approval of the plan: the docstrings do
  not call a clearance conservative without saying of what. A result is a lower bound
  of the smallest gap of the sampled points to the boxes, and not of the gap between
  the winding packs. They state by how much a box leaves the winding pack, that a
  larger `point_count` reduces it, and that the offset of the smooth minimum grows
  with the number of samples.
- Added 2026-12-02, with pull request 8: the plan said that a box lies within
  `ds^2 kappa / 8` of the winding pack. That holds for the bend alone, and with the
  sign that the derivation gave: the winding pack reaches beyond its boxes on the
  inside of a bend, where the plasma is, so a gap there is too large by up to that, and
  the boxes reach beyond the winding pack on the outside, by up to
  `(ds^2 kappa / 8) (1 + kappa D)^2`, so a gap there is too small. The plan left out
  the twist of the frame: between two cross-sections a corner of the winding pack
  reaches beyond the boxes by up to `|omega| ds / 4` times the shorter side, and the
  corners of the boxes beyond the winding pack by that times the longer side, at first
  order in the spacing. Sections 12.1 and 12.3 of `docs/validation.md` have the bounds
  and test them on a circle, on a twisting winding pack and on a curve that does not
  lie in a plane.
- Added 2026-12-02, with pull request 8: the plasma is given as points of its surface,
  `plasma_surface_position`, and a result knows it at those points alone. Pull request
  9, which needs the normal of that surface as well, decides how a surface is
  represented.
- Added 2026-12-02, with pull request 8: the bend radius is the smallest radius of
  curvature of the centre line, `curve_bend_radius`, and of the turns at the four
  corners of the winding pack, `winding_pack_bend_radius`, whose curves are
  differentiated twice along the coil by JAX. On the curve of the tests a winding pack
  of 0.1 m by 0.2 m, turned by the rotation of section 8.1 of `docs/validation.md`,
  lowers it from 0.381 m to 0.329 m. For a tape wound flat on the
  winding pack the limit that applies is the strain of pull request 6:
  `tape_bending_strain` is at most `tape_width` over twice the bend radius of the
  centre line, whatever the rotation, so a bend radius of at least `tape_width` over
  twice a strain is sufficient for that strain, and not necessary. Eq. (46) of Lion et
  al. (2021), which estimates the effect of a winding pack on the largest curvature,
  prints the size of the device as `R` over its reference value, which would have the
  curvature grow with the device. Nothing is taken from it here: pull request 10 is to
  check it before it does.
- Added 2026-12-02, with pull request 8: left out. A coil is not compared with itself.
  The gap is that of the winding packs, without the insulation and the case of the
  plant's `coil_thickness`. The plant has no model of a clearance or of a bend radius.
  The results of pull requests 2 to 7 that are given at each point of a coil, such as a
  force or a strain, have no smooth maximum yet: pull request 9 needs one, and the
  smooth minimum of `bforge._smooth` is there for it. Every pair of coils is taken, at
  a cost that grows as the square of the number of coils and of points, until pull
  request 9 brings the symmetry of a stellarator. SIMSOPT is not run for this pull
  request: it has the smallest distance between the points of two centre lines, which a
  test computes itself, and neither a finite build nor a smooth minimum.
- Added 2026-12-02, with pull request 8: the comparisons are validations. The cases and
  the tolerances of sections 12.2 to 12.4 of `docs/validation.md` were committed before
  the functions and their tests were written, and every one is met. Two of them were
  amended while the tests were written and before any was run: the `l ln 2` of a point
  that is equally near two boxes, and an allowance of 1e-6 for the differences from
  which the radii of the corner curves come. One printed bound of section 12.3 was
  corrected in its last digit after the tests had run, to the value of the expression
  beside it. The error of the sampled points, in
  section 12.6, was measured after the functions existed and is a consistency check.
  Between coils that cross, the points along the coils must be no farther apart than
  the gap for the gap to be known to an eighth of itself.
- Added 2026-12-04, before pull request 9, for issues 13 and 38, which pull request 12
  of release 1 left open on the optimizer: `optimize` gives SLSQP half of
  `iteration_limit`, rounded down but at least one, and the refinement the rest. Where
  the constraints, taken to first order at a start that violates them, are met only
  outside the limits, SLSQP can make no progress, and it then uses every iteration it
  is given. The refinement, which then needs one step, was left none: that was seed
  201 of the second optimizer battery. On the 2,430 problems of the twelve batteries of pull
  request 12 that call `optimize`, no result that converged before fails to converge,
  two more converge, and one that converges neither way has another message (section
  13.2 of `docs/validation.md`).
- Added 2026-12-04, for issue 13: the seven results that the degenerate-start
  batteries flagged are minima. The judge of those batteries allowed a violation of
  1e-9, which lowers the cost it finds by that times a multiplier. A judge without
  that slack finds nothing lower within 1e-7 of any of the seven, and the nearest lower
  point between 3e-7 and 1e-4 away. The batteries and both judges are committed under
  `validation/`, as scripts whose names begin with `optimizer_`.
- Added 2026-12-04, for issue 13: the curved two-equality case is not verified and
  will not be. Its start is the only feasible point, and no multipliers give the
  Lagrangian a curvature there that is not negative along a direction the constraints
  allow to first order. The refinement still leaves that point, by up to 4.9e-4, through
  the points where the rounding error of a margin hides a violation that is the square
  of a distance, and takes 593 steps over it. No rule was adopted to end that sooner:
  the one tried, which lets a Newton correction leave alone a margin already within its
  rounding error, ends the case in 19 steps and makes 17 results of the differential
  fuzz that converge end not converged. The docstring of `optimize` says to write an
  equality whose gradient vanishes where it holds without its square.
- Added 2026-12-04, for issue 13: the factor of one half in the stall rule of
  `_restore` stays, and a test now holds it from both sides, between 0.39 and 0.78. It
  is not what makes Newton steps that lead nowhere stop, which any factor below 1
  does: it decides how soon a start that is slow is given up for a shorter move.
- Added 2026-12-04, for issue 38: the three rules that commit `7ab42bd` removed stay
  removed. On problems where constraints share a gradient at a stationary point, each
  of them changes results, and for each a case in which the code without it is right
  and the code with it is not is now a test. Each also has results where it did
  better, none of them checked by hand: they are listed with issue 51.
- Added 2026-12-04, for issue 38: the derivations of the 21 tests of
  `tests/test_active_set.py` that were added or changed since commit `6050022` were
  made again, without `bforge`, by two reviewers. Every asserted value holds. Two
  wrong numbers, one wrong sentence and ten loose or incomplete statements of their
  comments are corrected, and so are the docstrings of five functions of
  `_active_set.py` that did not state a rule on which a test relies.
- Added 2026-12-04: left open, as issue 51. The refinement reports a point 1e-7 from a
  saddle as converged where an equality and an inequality have the same gradient and
  the inequality is 1e-9 from its bound. It is to be fixed in a pull request of its
  own before pull request 9, which is also to check the 30 converged results of the
  same family for which a judge without slack found a lower point within 3e-7.
- Added 2026-12-05, for issue 51: a released limit or inequality whose gradient depends
  on those the model follows, within the tolerance on a step, no longer stops a move by
  the sign of its rate, which is zero within that doubt. Such a move is rescued if,
  followed to second order on the members the model follows, it keeps that member
  feasible for further than 1e-7, and it then counts as a way down but is tried only
  once no other move is taken. Seed 7962 of the differential fuzz, where the way down
  needs a variable to rise by less than the 1e-9 within which it is put on its limit,
  now ends not converged. The second order is needed: without it, seeds 301/1 and 301/3,
  where an inequality isolates a point of an equality, end not converged. Trying the
  rescued moves with the others changes where the refinement goes. On 48,000 starts of
  the fuzz the fix turns 5 converged results into results that are not: 7962/0 to 3,
  and 6826/5, a saddle whose falls the first radius of the judge does not see. It makes
  5 more converge and moves 8 to a point with nothing lower within 3e-7. All 16,830
  calls of `refine` of the other batteries give the same result (section 13.5 of
  `docs/validation.md`).
- Added 2026-12-05, for issue 51: two kinds of the 30 flagged results stay as they are
  and the docstring of `optimize` states them. An inequality counts as holding the
  point from within 1e-7 along the move that reaches it soonest, and along the way down
  it may be 2.4 to 3 times further (seeds 466, 710 and 1059). The rule that would count
  its room, `released_by_reach`, turns 10 converged minima into results that are not,
  and still 5 with the condition that the fall must be seen. And an inequality within
  1e-7 of its bound can turn a fall of third order into one of first order at a rate as
  small as its margin (seed 111). The other 19 are minima within the tolerances.
- Added 2026-12-05, for issue 51: the scratch batteries of pull request 12 of release 1
  are committed as `validation/optimizer_generic.py`, `optimizer_end_to_end.py`,
  `optimizer_stress.py` and `optimizer_before_after.py`, the last making every call of
  a battery two ways. Rerun against commit `887ab08`, they give each of the 2,430 lines
  of section 13.2 as the scratch scripts did.
- Decided 2026-12-05, by the maintainer, at the approval of the plan of pull request 9:
  it is six pull requests, 9a to 9f, since coil optimization is too large for one. 9a
  brings `optimize` to the size of a coil set, with issue 55. 9b has the plasma boundary
  as Fourier coefficients, the symmetry of a stellarator, the field of a coil set and
  the normal field. 9c reads MAKEGRID coil files. 9d assembles the results of pull
  requests 2 to 8 for a coil set and recovers circular coils from an axisymmetric
  target. 9e compares with the stage-two result of Wechsung et al. (PNAS 119,
  e2202084119 (2022)) and makes the two checks on optimized coils that pull requests 3
  and 5 left. 9f is the sensitivity to manufacturing tolerances. The plans of 9c to 9f
  are confirmed again when each starts.
- Added 2026-12-08: the plan of pull request 9 that the maintainer approved on
  2026-12-05 was kept in the record of the planning session alone, and this file had the
  entry above for it. The four entries that follow have its parts for pull requests 9d, 9e
  and 9f and what the approval decided, so that the sessions that build them read them
  here. The names, the cases, the numbers and the tolerances are those of the plan as it
  was approved. Its sentences are recast: where it said "I", these entries say "the plan".
  They are a plan and no results: the functions of 9d, 9e and 9f did not exist when it
  was written, and each part is confirmed again when its pull request starts, with what
  the earlier ones changed. In the table of the plan, 9d needs 9a and 9b, 9e needs 9d
  and 9f needs 9b.
- Added 2026-12-08, the plan of pull request 9d as approved on 2026-12-05: the assembly
  of a coil set.

  ```python
  stellarator_coils(field_period_count, point_count, side_point_count, plasma_surface_coefficients,
                    poloidal_point_count, toroidal_point_count, target_normal_field=None,
                    extra_models=None) -> Assembly
  curve_speed_variance(curve_coefficients, point_count) -> Array   # dimensionless
  ```

  `stellarator_coils` is to a coil set what `stellarator_plant` is to the plant. Its
  inputs are the coils of half a field period. Its outputs carry the names of the plant,
  so that the constraints read the same and pull request 10 can join the two.

  | From | Quantity | How |
  |---|---|---|
  | 9b | `squared_flux`, `relative_squared_flux` | Whole surface: `2 Np` times the sum over half a field period |
  | Pull request 1 | `coil_set_length`, `speed_variance` | Sum of the lengths; mean squared relative deviation of the speed |
  | Pull requests 2 and 5 | `peak_force_per_length`, `peak_winding_pack_stress` | Smooth maximum; the stress function of the plant |
  | Pull requests 3 and 5 | `peak_coil_field` | Smooth maximum over every sampled place |
  | Pull request 4 | `stored_magnetic_energy` | `coil_set_magnetic_energy` |
  | Pull request 6 | `peak_tape_strain` | Smooth maximum |
  | Pull requests 6 and 7 | Margin, dump time, quench limit | The functions of the plant as `extra_models`, from `peak_coil_field` and the energy |
  | Pull request 8 | Four clearances, `bend_radius`, `turn_bend_radius` | As in pull request 8, for the coils of half a field period against all coils |

  The smooth maximum is the Kreisselmeier-Steinhauser function of `_smooth` (Wrenn,
  Eqs. (3), (4) and (6)), with a scale in the units of each quantity. For the origin of
  the curve parameter, the docstring says to hold one coefficient of the first harmonic
  of each coil, with equal limits.

  The validation is an axisymmetric target that must recover circular coils, and it runs
  in the tests. The target is a torus of major radius 1 m and minor radius 0.3 m, and its
  target normal field is that of two coaxial circular loops of radius 1 m at
  `z = ±0.8 m` with 1e5 A, from `loop_magnetic_field`. The unknown is one coil of order 1
  and its current, with one field period: the symmetry supplies the second loop. The
  start is a shifted, tilted ellipse with 0.8 of the current. The plan gives as the
  reason why the case is exact that a field without sources inside a torus, with a given
  normal field and no current through the hole, is unique.

  | Quantity | Tolerance | Where the plan takes it from |
  |---|---|---|
  | Every point of the coil from the reference circle | 1e-6 m | 16 times the stopping step of the refinement for these limits |
  | Current | 1e-6, relative | The same |
  | Flux over its starting value | 1e-9 | The square of that step over the starting error |
  | `converged` | True | "The pinned problem has no flat direction" |

  A second case, of order 2, has the same tolerances. Its `converged` is reported and not
  required: the plan says that two directions are level at the solution.
- Added 2026-12-08, the plan of pull request 9e as approved on 2026-12-05: the published
  result, and the two checks on optimized coils. It changes nothing in the library:
  scripts go under `validation/` and results into `docs/validation.md`. The plan's
  preparation found that the published result is that of Wechsung et al. (PNAS 119,
  e2202084119 (2022)), four coils in half a field period, of order 16, on the boundary of
  Landreman and Paul, that its optimized coils exist only in a Git LFS archive of a
  repository with no licence, and that in its case of 18 m all eight starts reach the same
  minimiser with the length constraint alone active.

  At the published optimum of 18 m, which is 399 numbers read from `.reference/`:

  | Quantity | Reference | Tolerance |
  |---|---|---|
  | Relative flux | 4.761e-06, the published log | 3e-4 |
  | Relative flux | SIMSOPT 1.11.1 | 1e-9 |
  | Sum of the lengths | 18.009728971755838 m | 1e-12 |
  | Largest curvature of each coil | The published log | 1e-10 |

  BForge's own optimization of that case starts from the published starting circles. It
  minimizes `relative_squared_flux` with the sum of the lengths at most 18.009729 m,
  `bend_radius` at least 0.2 m, the distance between coils at least 0.1 m and
  `speed_variance` at most 1e-6. It has 396 variables and runs for hours offline: the
  plan says that one set of second derivatives of the flux took about 95 s.
  `converged`, the mean squared curvature and the distance between the two coil sets are
  reported and not required.

  | Quantity | Tolerance |
  |---|---|
  | Flux against 4.761e-06 | 5% |
  | Each coil length | 1% |
  | Each free current | 1% |

  The 5% is an estimate of the plan: it says that the flux varies as the 19th power of
  the length between the published cases of 18 m and 20 m, so that 5% is 0.26% in length.

  The plan's deferred item 2: on those optimized coils, with winding packs of 0.06 m by
  0.04 m, the peak field with the other coils as bundles of filaments is compared with
  the peak field with them as filaments on their centre lines. The plan expects at most
  1% of the peak field, from the quadrupole term `(a² − b²)/(12 d²)`, and calls it a
  consistency check. Its deferred item 3: `f` of section 5.2 of `docs/validation.md` is
  measured where the field of each coil peaks, and the bound of pull request 3,
  `f < 0.01`, is the stated expectation.
- Added 2026-12-08, the plan of pull request 9f as approved on 2026-12-05: the
  sensitivity to manufacturing tolerances.

  ```python
  curve_set_deviation_sensitivity(coil_set_coefficients, point_count, coil_currents, field_period_count,
                                  plasma_surface_coefficients, poloidal_point_count, toroidal_point_count,
                                  correlation_angle) -> Array   # dimensionless
  ```

  Every coil of the torus deviates independently. Each Cartesian component of a deviation
  is a Gaussian process in the curve parameter, with the standard deviation `σ` and the
  periodic kernel of Wechsung et al. (Nucl. Fusion 62, 076034, Eqs. (2) and (3)). The
  result is `S`, such that the expected relative squared flux is `f + σ² S` to second
  order: `S = ½ tr(H K)` (JCGM 100:2008, Eq. (H.10)). The tolerance of a design is then
  `σ = sqrt(Δf / S)`. The plan says that the kernel is diagonal in the Fourier
  coefficients, so that only the diagonal of the Hessian is needed, and that the flux is
  taken over the whole torus, because one displaced coil breaks the symmetry.

  | Reference case | Expected | Tolerance |
  |---|---|---|
  | Infinite correlation angle, which is rigid shifts, on the coaxial pair | Half the Laplacian of the flux in the shift of each loop, from `loop_magnetic_field` | 1e-8 |
  | Seeded sampling with the kernel as printed | `f + σ² S` | Four standard errors |

  At a constrained optimum one realization also varies at first order. The function does
  not return that, and the plan has its docstring say so.
- Added 2026-12-08: what the approval of 2026-12-05 decided. The plan put six questions,
  each with a recommended answer, and asked for approval "with the recommended answers to
  the six questions". The maintainer answered "Approve the plan".
  1. How the six plans are approved: 9a and 9b as written, and the scope, the names, the
     cases and the tolerances of 9c to 9f, each of which is confirmed again when it
     starts, with what the earlier ones changed.
  2. The axisymmetric case of 9d is a manufactured target that circular loops produce
     exactly. The other reading, circular coils around a torus with no normal field, has
     no exact answer for a finite number of coils.
  3. The comparisons with SIMSOPT count as validations, with it stated in
     `docs/validation.md` that the reference side was read during planning and partly
     computed by a research agent: the plan says that every tolerance is still at risk,
     because the side of BForge is unknown.
  4. Data of other projects may be committed, with notices, for the boundary coefficients
     of the configuration of Landreman and Paul (SIMSOPT, MIT licence) and for one coil of
     STELLOPT (MIT licence). The 399 numbers of the published coils, which have no
     licence, are not committed: they stay in `.reference/` with a pinned SHA-256, so that
     their comparison is offline.
  5. Equal limits hold an entry of a variable of `optimize` fixed. An entry of pull
     request 9a below records it.
  6. For issue 55, `optimize` reports the ranges of the multipliers, and which set
     `multipliers` reports is left unchanged. An entry of pull request 9a below records
     it.

  The plan named no new dependency. It said that no source audit was run, because nothing
  in it takes a fit, a correlation or a table of constants. Its one citation marked to
  confirm, which the approval accepted, was Nocedal and Wright, Theorem 12.1, for pull
  request 9a.
- Added 2026-12-05, with pull request 9a: a variable of `optimize` is a number or an
  array, with the shape to which its two limits broadcast, and the varied entries of
  all variables are optimized as one vector. A start broadcasts to that shape and does
  not set it, so that a start of another shape is refused as before. One array can be
  differentiated and mapped over, as the entry of pull request 4 says of a coil set.
- Decided 2026-12-05, by the maintainer, at the approval of the plan: an entry whose two
  limits are equal is held at that value, where equal limits were refused. Shifting the
  origin of the curve parameter of a coil changes its coefficients and not the coil, so
  that the minimized quantity has no curvature along that direction but what the sums
  over the grid leave, and the refinement cannot verify a minimum there. Holding one
  coefficient of each coil removes the direction. It also fixes one current of an array
  of currents, and keeps at zero the rows that pad a coil of lower order. Section 13.6
  of `docs/validation.md` has the numbers.
- Added 2026-12-05, with pull request 9a: beyond 32 varied entries the first
  derivatives of the constraints are taken in reverse mode, one pass for each
  constraint, and every second derivative forward over reverse, 32 directions at a
  time. Up to 32 the derivative code is unchanged, so that no result of a problem that
  size changes: the largest of the committed batteries has 12 variables. SLSQP asks for
  each constraint in turn at one point, and all of them now read one evaluation.
- Decided 2026-12-05, by the maintainer, for issue 55: `optimize` reports, for each
  constraint, the smallest and the largest multiplier among the sets that balance the
  gradient at the optimum, `multiplier_ranges`. A multiplier whose two ends are the
  same is the only one. The ranges are found after the point is verified, by linear
  programs over the members of the working set whose gradients the refinement counts as
  depending on the others, so that no result of the refinement changes. Which set of
  multipliers `multipliers` reports where there are several is left as it was: changing
  it would change which results the second-order test verifies.
- Decided 2026-12-06, in the review of the pull request: two ends of a range that are
  closer together than twice the tolerance within which the multiplier is known are
  both given as the multiplier. A member of the working set whose gradient depends on
  the others has no tolerance of its own, since the refinement gives it no multiplier.
  It is given the smallest change of its multiplier that moves another multiplier, or
  the pull on a limit, by the tolerance of that one. Without it a constraint that is
  given twice and holds nothing at the optimum had ends that differed, by the error
  left in the multiplier of its other copy.
- Decided 2026-12-06, by the maintainer, after the review of that pull request found
  ranges with an infinite end where two constraints that share a gradient differ in
  length by 1e8: the ends of a range are found without a solver of linear programs.
  HiGHS drops a coefficient below 1e-9 and accepts a row that is broken by 1e-7,
  whatever the other numbers of a program are. Scaling the programs first, which was
  tried and reviewed, mends the constraints of different lengths and breaks another
  case: beside one condition that is far looser than the others, the scaled rooms of
  the others are within 1e-7 of one another, and at a corner of x >= 1, y >= 1,
  z >= 1 and x + y + 1e-8 z >= 2 + 1e-8 a multiplier that goes from 0 to 1 was given
  as 0 to 3. The presolve of HiGHS (SciPy 1.18.1) also ended as infeasible six
  programs, of those of 206 random problems with a degenerate optimum, that zero
  meets and that nothing bounds.
- Decided 2026-12-06, by the maintainer: an end is the least bound that a set of
  conditions puts on the multiplier, over every set of conditions that puts one (the
  basic solutions of the dual program), found by trying the sets. An end is infinite
  where no set bounds it. It is `nan` where there are more than 100,000 sets to try:
  the end is then not looked for, and `nan` says so where a number would be a guess.
- Decided 2026-12-06, by the maintainer, after the fourth round of the review of that
  change: an end is a number only where the search resolves it, and `nan` where it does
  not. Until then a set of conditions counted as bounding a multiplier where its
  shares gave the rates of the multiplier within 1e-10. A part of those rates below
  that went unseen, and beside two nearly opposite conditions a part as large as the
  rest: the search gave 0 where exact arithmetic gives 3e6. On random programs made
  the way the ranges are it gave wrong numbers from spans of 1e3 either way of 1
  (section 13.6 of `docs/validation.md`). Now every rate is taken as known within 64
  roundings of itself, which leaves each share of a set with a doubt and each bound
  with a lower and an upper end. The bound of a set is certain where its shares give
  the rates to rounding and are clear of zero by their doubt, and a set may bound the
  multiplier where they give them within 1e-10. The end is the least certain bound.
  It is resolved where how far a set that may bound the multiplier reaches lower,
  and how far a set that holds the one giving it reaches higher (the entry of the
  fifth round below), come together to no more than the larger of 1e-6 of the
  distance from the multiplier to the end and the tolerance within which the
  multiplier is known. The bar of that change was no wrong number, with `nan`
  allowed, on such programs with spans up to 1e8.
- Decided 2026-12-06, with that change: conditions count as depending on one another
  to rounding alone, where the smallest singular value of their rates is below 64
  roundings of the largest in both scalings (and, since the fifth round, where
  rational arithmetic does not show them to be further than that from dependent:
  the entry below), and no rule counts them as dependent beyond that. Between
  rounding and where their shares are known well enough, an end that needs them is
  `nan`. The review found three earlier rules wanting. The first read dependence
  from the singular values of a set after scaling it, with a tolerance of 1e-10, and
  gave a program of four conditions and three unknowns the value 30/13 in one set of
  units and 8/3 in another. The second read it from shares that cancel one another
  for every unknown, and an unknown that the nearly dependent conditions do not feel
  switched it off. The third read it from a spectral radius of the rates (S. M. Rump,
  SIAM Review 41 (1999) 102-112), which no units change for as many conditions as
  unknowns: it counted conditions that are opposite to 2.9e-11 as opposite, where
  exact arithmetic bounds the multiplier, and beside them the shares hid a part of
  the rates.
- Decided 2026-12-06, with that change: a set is solved in the better of two scalings.
  Scaled until the largest rate of each unknown and of each condition is 1, a set of
  independent rates can be left with singular values that are rounding apart where the
  units are far apart: a program of small integers in units up to 2**86 apart gave
  infinity for 178/5. Scaled by the least squares of the logarithms of its rates,
  which no units change, a set whose rates are far apart can: a program of the battery
  of the bar gave 4e10 for 15000.1. And every set is solved a second time with each
  sum in the unit of its own terms: least squares gave up a sum of small terms for
  sums of large ones, and the search gave infinity for 1.308 on a program of two
  conditions at a span of 1e8.
- Added 2026-12-06, with that change: what `nan` costs is measured in section 13.6.
  Through `optimize`, where each end is sought within the tolerance of its multiplier,
  no end is `nan` on the 206 random degenerate optima nor on the 1,900 random corners
  of that section. The search itself, asked for a resolution of zero, gives `nan` for
  one program in sixteen of the battery of the bar, whatever the span: a value of
  zero that cannot be told from what rounding could hide.
- Added 2026-12-06, with that change: the maintainer was first offered exact
  rational arithmetic for the search, and chose it. It takes the rates to the
  letter, and they come from a factorization and carry its rounding: on the 206
  random problems it gave 5 wrong sets of ranges, where a rate that is one rounding
  off made a bound vanish or appear. With the tolerance all 206 agree with linear
  programs solved from the multipliers themselves.
- Decided 2026-12-07, after the fifth round of the review of that change, which the
  maintainer had asked on 2026-12-06 to be carried past the limit of three rounds: the
  table of the
  battery of the bar, with three seeds, had no wrong number, and the reviewer ran the
  same draws with 150 other seeds and found 6 in 2,158,699 programs, at spans of 1e6
  and 1e8. A condition outside the set that gives an end can hold a part of the
  rates that rounding hides and have no room itself, and still move the share of a
  condition that has room. Two nearly opposite conditions can hold such a part
  together where neither can alone. And a set whose rates are far apart in a pattern
  that neither scaling takes was left out as if its rates depended on one another,
  whether it held such a part or was the set that bounds the multiplier lowest. So
  the search now takes, for every set that holds the one giving the end, the upper
  end of its bound with the shares of all its conditions, and solves in rational
  arithmetic the sets that neither scaling takes. A set may bound the multiplier
  where no share is below zero by more than its doubt, and a set of as many
  conditions as unknowns always may: what its shares miss of the rates is the
  rounding of their solve. With the 150 seeds of the reviewer and 400 more, no value
  of 7.9 million is a wrong number (section 13.6 of `docs/validation.md`).
- Decided 2026-12-07, with that change: rational arithmetic decides only what the
  scalings cannot. A set that neither scaling takes is solved there where the
  spectral radius of the magnitudes of its inverse times those of its rates is below
  the inverse of 64 roundings: no change of each rate within 64 roundings of itself
  then makes the rates dependent (S. M. Rump, SIAM Review 41 (1999) 102-112,
  equation 4), so that they are further from dependent than they are taken to be
  known. Otherwise its rates count as dependent, as the scalings found. That costs a
  `nan`: a set of three conditions of which one is the sum of the others in the
  problem as it was drawn, with a rate that the factorization left 201 roundings
  off, is solved, and the two ends of a multiplier that goes from 0.0084 to 0.0625
  are `nan` in one of 325 problems of the battery with scaled constraints of section
  13.6. Asking for a radius below that inverse over the number of conditions, which
  a bound on the two condition numbers
  suggests and which keeps that end, was tried and dropped: it left out a set of
  four conditions of which two are opposite to 2**-40, and gave infinity for a
  multiplier that exact arithmetic bounds at 12.
- Added 2026-12-07, with that change: the rules of the search are not a proof, and
  the documents no longer say that a number is never wrong. Three things are outside
  them, the first two by decision. Rates within rounding of dependent count as
  dependent, so that
  the end is that of the program with those rates dependent and not that of the
  program to the letter: the ranges need it, for the rates of a constraint given
  twice come out of the factorization equal to rounding only, and taken to the
  letter they gave 5 wrong sets of ranges of 206 (the entry above). And where a set
  gives the rates of the multiplier to the letter they are taken as given, as the
  rates of an end are: they are a row of the factorization and no rounded sum.
  The third is what the review of that change found: each rate of a multiplier is
  taken as known within 64 roundings of itself, and one that is the rounded
  difference of far larger terms is not. Section 13.6 has how many values of
  programs built against the search fall under each.
- Decided 2026-12-06, with that change: a rate that is rounding counts as zero. A
  coefficient of one scaled gradient along another counts as zero below 1e-10, and
  so does a change of the pull on a limit below that fraction of the magnitudes of
  the terms it is the sum of. A condition with such a rate would bound, at some very
  large value, a multiplier that nothing bounds. The lower end of an inequality is
  zero where the multiplier falls by itself within 1e-6: its own condition says that
  it falls by no more.
- Decided 2026-12-07, by the maintainer: the three things that the search for an end
  does not see stand as section 13.6 of `docs/validation.md` states them, and the pull
  request of the search was merged with them.
- Decided 2026-12-07, by the maintainer, for the pull request that follows it: the
  ranges had wrong ends where the variables are in units far apart, which section 13.6
  counts, and the bar for them is that of the search. No end is a wrong number, and an
  end may be `nan`. The same pull request takes up the changes of the pulls on the
  limits that cancel, which the third of those three things reaches, and the cost of
  the search. If three rounds of review do not bring it to that bar, it stops there.
- Decided 2026-12-07, with that change: the refinement is left as it is. It counts
  gradients as depending on one another with each gradient over its length and the
  variables as they are, and for a step within its tolerance that is the test it
  needs: a gradient that differs from the others only along variables that it
  depends on by less than 1e-10 of its length is no guide to such a step. The ranges
  ask another question, which multipliers balance the gradient along every
  variable, and they now test each gradient that the refinement does not follow with
  every variable in its own unit. Putting that test into `_factor_gradients` would
  have changed which gradients the refinement follows, its steps with them, and the
  2,430 calls of the batteries.
- Decided 2026-12-07, with that change: where a gradient that the refinement did not
  follow is independent of those it followed, the multipliers were found without it,
  and the ranges are given only where those multipliers balance the gradient along
  every free variable within 16 roundings of the terms. Otherwise both ends of every
  constraint that holds at the point are `nan`. Through `optimize` that is the
  common case: with margins whose gradients are (1, s) and (1, 3 s), s of 2**-40, and
  a cost whose gradient is 3 times the first plus 2 times the second, the refinement
  verifies the point with the multipliers 5 and 0, which miss the gradient by 4 s
  along the second variable, and the ranges were 0 to 5 for both where the only
  multipliers are 3 and 2. Giving the ranges around the multipliers that do balance
  was not taken up: the refinement verified the point with the others, and
  `multipliers` would not lie in its own range.
- Decided 2026-12-07, with that change: every rate that the ranges give the search
  comes with how far it may be from the number given. The doubt of a coefficient is
  what 64 roundings of every component of the gradients do to it. The doubt of a
  change of a pull is 64 roundings of the magnitudes of its terms plus what the
  doubts of the coefficients do to it, which is far more than 64 roundings of the
  change where the terms cancel. An end that such a pull sets is then `nan` once 64
  roundings of the terms are more than a part in a million of the change, at terms
  about 2**26 times the change, whether or not the rounding of the sum was that
  large: section 13.6 has the counts.
- Decided 2026-12-07, with that change: a rate counts as zero where it is no larger
  than its doubt and comes from a solve in floating point, of which it is then the
  rounding. This takes the place of the two rules of 2026-12-06 with 1e-10, which
  were in the unit of the lengths of the gradients and of the terms of a sum, and
  gave wrong ends: a coefficient of 4e-11 that was no rounding was left out, and so
  was a change of a pull that was 2e-11 of its terms (section 13.6 has both).
- Decided 2026-12-07, with that change: where a gradient is a combination of the
  others to the letter, its coefficients and the changes of the pulls are found in
  rational arithmetic. Such a rate counts as zero only where it is no larger than
  a 64th of its doubt, which is what one rounding of each gradient does to it,
  where the doubt is what 64 roundings do. Between that and its doubt it goes to the
  search as it is, and the ends that it could set are `nan`. And where the
  gradients give a coefficient along more free variables that they depend on than
  there are independent gradients, it is zero only if it is zero: the other
  variables then show that the gradient is made of those gradients. A variable that
  no independent gradient depends on shows nothing of that and is not counted,
  which the first round of review found it was. With as many variables as
  gradients every gradient is a combination to the letter, whatever it is, and the
  64th is what tells a coefficient from the rounding of gradients that depend to
  rounding: on the 206 degenerate optima of section 13.6, the 29 coefficients of
  that kind that are within their doubts are all below a 200th of them, and
  without the rule 20 of those optima have an end that is `nan`. Before these
  rules, with every coefficient from the solve in floating point and zero within
  its doubt, 7 of 3,016 points whose coefficients are up to 2**20 apart in size had
  a wrong end (section 13.6). In one, a coefficient that is 1e-13 came out of the
  solve as 6e-17, within its doubt, and counted as zero: a multiplier that cannot
  move was given as going from 0 to 2.
- Added 2026-12-07, with that change, and widened after the first round of review:
  one rule gives wrong ends, and it is for the maintainer to accept or not. A rate
  that rational arithmetic finds, and that is no larger than what one rounding of
  the gradients does to it, counts as zero also where exact arithmetic has it,
  since nothing in the gradients tells the two apart. It is so for a coefficient
  with as many independent gradients as free variables, and for a change of the
  pull on a limit whatever the variables. One of those 3,016 points has a wrong end
  for the first: the range of a multiplier that has no upper end is given as one
  number. So has one example of the review, whose end the state before the change
  gave as infinite (section 13.6). The review found the second, which the state
  before the change has too:
  with the gradients (1, 1, 2) and (1, 1, 2 + 2**-51), the last variable on a limit
  that the cost does not pull it onto, the two multipliers are given as sharing
  their sum where the second cannot rise. Giving `nan` instead would give it for
  20 of the 206 degenerate optima of section 13.6 for the coefficients, as above,
  and for 45 of them for the changes of the pulls, or for 9 if that were done only
  where the gradients give the combination along more variables than it takes.
  Section 13.6 has the counts of the wrong ends.
- Decided 2026-12-07, with that change, and corrected after the first round of
  review: a set of conditions is certain to bound a function only where its shares
  give the function to rounding, whatever the doubts of its rates and of the gains,
  as on the state that was merged with the search. A set of fewer conditions than
  unknowns bounds a function only if the function is made of its conditions, which
  rates or gains in doubt do not show: within doubts that are more than rounding
  the set may bound the function, and the value is not resolved unless another set
  settles it. The first state of this change took such a set for certain within
  the doubts, but for a gain along an unknown that no condition of the set feels.
  The review found that it then gave a number where the exact end is infinite, and
  where the state before the change gave it as infinite: with an equality whose
  gradient is (1, 1, 1), an inequality 2**-30 from it with the multiplier 0, and
  two equalities that are the first plus 2**-6 and 2**-6 + 2**-16 of the second,
  the multiplier of the first has no end either way and its lower end came out as
  the multiplier itself. With sets of as many conditions as unknowns certain within
  the doubts instead, every battery gave the same counts, and the simpler rule was
  kept.
- Decided 2026-12-07, after the first round of review: the test of whether a
  gradient is a combination of the others has three outcomes. It is one where the
  coefficients that are larger than their doubts give it within what its components
  are known within. It is independent where no coefficients within their doubts
  give it. Between the two it cannot be told, and both ends of every constraint
  that holds at the point are `nan`. The first state of this change, like the state
  before it, took the gradient for a combination there: with two gradients that are
  2**-30 apart, a third that is 2**-36 off their sum, which makes the three
  independent and the multipliers the only ones, left its multiplier without an
  end. A coefficient that is no larger than its doubt is left out of the first
  test, as it is left out of the programs: that takes the place of allowing the
  doubt of every coefficient in it, which a coefficient of zero needed where another
  gradient has a component in a far larger unit.
- Decided 2026-12-07, after the first round of review: the ranges are measured
  from the multipliers that the refinement returns, and they are given only where
  those leave no more of the gradient along a free variable, and no more of a pull
  that points away from its limit, than a part in a million of the terms plus what
  a move of twice the tolerance on the point changes with the multipliers as they
  are. A pull on a limit is allowed besides the tolerance that the model of the
  whole working set gives it: a move of the point changes the multipliers too, and
  the second round of review found that without it the ranges of a point that the
  refinement verifies with that model, with a limit pulled the wrong way within
  that tolerance, were `nan`. Otherwise both ends of every
  constraint that holds at the point are `nan`. Where the variables are in units
  2**30 or more either way of 1, the refinement can verify a point with multipliers
  that leave a seventh of the gradient along a variable, since it counts gradients
  with the variables as they are, and the ranges around them were wrong ends on
  the state before this change and on its first state. The refinement is still
  left as it is. This does not reach every such point: multipliers that balance
  within a part in a million and no better leave ends that are off by about as
  much, and section 13.6 has the counts.
- Decided 2026-12-08, by the maintainer, after the third round of review: the rule
  that a rate no larger than one rounding of the gradients counts as zero is kept.
  The third round found that the balance asked of the multipliers still refuses
  points that the refinement verifies, where it verified them with a limit released
  or reports as zero a multiplier that its model has below zero within tolerance.
  One more round was allowed, as the last, to hand the model that verified the
  point to the ranges and to test the multipliers as that model gives them, with
  the state of the third round to be kept if its review found anything that must
  be fixed. It did: the multipliers of the model have their zeros at the rounding
  of its factorization, of which `refine` had hidden those below zero by reporting
  them as zero, and the ranges of other verified points became `nan`. The commit
  was reverted. The ranges of a point that the refinement verifies are therefore
  `nan` in the two cases above and in a third that the same review showed, a zero
  that the model has at a rounding above zero along a variable that nothing else
  acts on. Section 13.6 counts the three, and making the balance that of the
  refinement is work to follow with the refinement itself.
- Decided 2026-12-07, with that change: what the second derivatives can change a
  gradient by, over the move within which two constraints that touch count as
  dependent, sets the unit of each variable in the solve for a coefficient and what
  the sum may miss, and is no part of the doubt of the coefficient. Two margins that
  touch within the tolerance on the point then keep the ranges that the refinement's
  count of them implies, which the first state of this change lost. And a
  constraint given twice has the coefficient 1 wherever the point is: with the
  second derivatives in its doubt, its ranges would be `nan` for any curved
  constraint.
- Decided 2026-12-07, with that change: the searches for the ends of one problem
  share what the function has no part in, the units of each set and what rational
  arithmetic finds of the sets that floating point does not solve, and the ranges
  take the working set that the refinement found. A set that floating point does
  not solve is not put to rational arithmetic where it has more than 1,000 choices of
  unknowns to solve it from: the end is then `nan`. Whether a set gives a function to
  the letter is found by elimination and no longer by trying those choices in turn,
  which the automated review of the pull request of the search found could take
  186 thousand million tries for eight conditions in 100 unknowns.
- Added 2026-12-07, with pull request 9b: the boundary of a plasma is given by Fourier
  coefficients, `plasma_surface_coefficients`, of shape `(M + 1, 2N + 1, 2)`: the cosine
  coefficients of the distance from the axis and the sine coefficients of the height, of
  Eqs. (1) and (2) of Lion et al. (2021). This is the representation that the entry of
  pull request 8 left to this one. It holds a surface with the symmetry of a stellarator
  and no other. Entry `[m, n + N]` is that of the arrays `rc` and `zs` of SIMSOPT, and a
  term of the poloidal order 0 and a negative toroidal order is summed like any other.
  The clearances of pull request 8 keep `plasma_surface_position` and take the points of
  `surface_position`.
- Added 2026-12-07, with pull request 9b: the points of a boundary are those of half a
  field period, at every poloidal angle and at the middles of equal parts of the
  toroidal angle, which is the range `"half period"` of SIMSOPT. `surface_position`,
  `surface_normal` and `surface_element_area` each return one row for each point, with
  the toroidal angle changing fastest, where SIMSOPT has a grid with the toroidal angle
  first. An area is that of the element of a point, the two steps of the grid included,
  so that a sum over the points needs no other weight, and the sum for the whole
  boundary is `2 Np` times that over the points. A grid of the whole torus, which pull
  request 9f needs for coils that break the symmetry, is left to it.
- Added 2026-12-07, with pull request 9b: the normal is along the derivative with
  respect to the toroidal angle crossed with that with respect to the poloidal angle
  (Landreman and Paul, arXiv:1803.03187, Eq. (16)), as in SIMSOPT. It points out of the
  boundary where the poloidal angle turns counter-clockwise in the plane of `R` and `Z`,
  and the functions do not turn it where it does not.
- Added 2026-12-07, with pull request 9b: the symmetry of a stellarator gives each coil
  of half a field period the images `R_k r` with its current and `Q R_k r` with its
  current reversed, `R_k` a turn by `2 pi k / Np` about the `z` axis and `Q` the half
  turn about the `x` axis, in the order of `coils_via_symmetries` of SIMSOPT.
  `symmetric_coil_set` maps the coefficients, which a linear map of the position takes
  as it takes a point, and `symmetric_coil_currents` gives the currents. The cosine
  and the sine of a turn are the points of a unit circle on the grid of
  `curve_position`, so that a turn by whole quarter turns is exact.
- Added 2026-12-07, with pull request 9b: `curve_set_magnetic_field` is the field of a
  coil set at given points, the sum of the forces of pull request 5 with no coil left
  out. Its arguments are in the order of the other functions of a coil set, with the
  points last, where `loop_magnetic_field` and `filament_magnetic_field` of release 0
  take the points first. It holds the kernel of every coil at every point at once: for
  the 1024 points and the sixteen coils of 160 points of section 14.2 of
  `docs/validation.md` that is 63 MB for each array of vectors.
- Added 2026-12-07, with pull request 9b: `squared_flux` is half the sum over the points
  of the squared normal field less a target, times the area of each point, and
  `relative_squared_flux` the same with the normal field over the field strength and no
  target (Zhu et al. 2018, Eq. (4)). Both have the factor of one half, as SIMSOPT has
  and Eq. [1] of Wechsung et al. (PNAS 2022) has not. They sum over the points given:
  with the points of half a field period the result is one part in `2 Np` of what
  `SquaredFlux` of SIMSOPT returns.
- Added 2026-12-07, with pull request 9b: the comparisons of section 14 of
  `docs/validation.md` are validations. Their cases and tolerances, those of the plan
  that the maintainer approved on 2026-12-05, were committed before the functions and
  their tests were written and before the script of section 14.2 was run. Every one is
  met. The closed forms of section 14.1 are met to rounding. Against SIMSOPT 1.11.1, on
  the boundary of Landreman and Paul at the starting coils of Wechsung et al., the
  points, the normals, the areas and the order of the coils agree to rounding, the field
  to 1.3e-10 and the squared flux to 2.6e-10, which is the 1e-7 H/m that SIMSOPT has for
  `mu_0 / (4 pi)`, and the relative squared flux to rounding. The two numbers that the
  log of the published optimization prints at its start, 0.2416 and 1.476, are met to
  the four digits it prints. Section 14.2 states what of the reference side a research
  agent had computed while the plan was written. Decided by the maintainer on
  2026-12-05, at the approval of the plan: they count as validations with that stated.
- Added 2026-12-07, with pull request 9b: four rows were added to those of the plan
  before the code, each said to be added where it stands: the volume of a rotating
  ellipse, the area and the volume of the whole boundary against SIMSOPT, the order of
  the coils against SIMSOPT, and the second number of the published log. The boundary is
  read from `validation/data/input.LandremanPaul2021_QA`, the file of SIMSOPT 1.11.1
  unchanged, with the licence of SIMSOPT beside it: the maintainer decided on 2026-12-05
  that this file may be committed with its notice. The tests read it themselves, in a
  few lines, so that the reference code and BForge take the boundary from the same
  bytes.
- Added 2026-12-07, with pull request 9b: three things were corrected after the tests
  had run, and none is a tolerance of section 14. The theorem of Trefethen and Weideman
  on the error of a sum over a period was cited as their Theorem 3.2, from memory: in
  the preprint, which is the copy that was read, it is Theorem 4.2. The description of
  the circular coil said that the turned field has no vanishing component at any point:
  it has one in the plane of the coil and on its axis, and the sentence now says so. And
  the test that the summed field has no curl was first written with 64 points on a coil
  and a bound of 1e-9, from a guess of what the sum leaves at 0.79 m from a coil. It
  failed at 2.5e-9. It takes 128 points now, and section 14.3 of `docs/validation.md`
  has what was then measured: the error of the sum in three arrangements, with the
  alignment of the grid scanned for a circular coil.
- Added 2026-12-07, with the review of pull request 9b: the docstring of
  `surface_element_area` said that a sum over the points is exact for a quantity that is
  a trigonometric polynomial of a low enough order. It is exact where the quantity times
  the magnitude of the normal vector is one, which is what is summed: the area of the
  rotating ellipse of the tests, whose quantity is 1, is 9.2e-4 off on 4 by 2 points.
  The physics review found it, the docstring is corrected and a test holds both sides.
- Added 2026-12-07, with the review of pull request 9b, for the maintainer to decide:
  `CLAUDE.md` asks that a function return `nan` or `inf` where a field diverges, at a
  field point on a conductor. `curve_set_magnetic_field` does so at a point of the grid
  of a coil, which is what the plan had, and what the three functions of pull request 5
  that take the same sum say in their docstrings. At a point of a centre line between
  two points of its grid, where the field of a filament is infinite as well, the sum is
  finite and no field: on a circle of radius `R` it is
  `mu_0 I (ln(8 N / pi) + gamma) / (4 pi R)` midway between two of `N` points, with
  `gamma` the constant of Euler, 0.064 T, 0.085 T and 0.106 T with 16, 64 and 256 points
  for 300 kA and 2 m. The physics review raised it. The docstring now says what such a
  point gets, and a test holds that value. Whether the convention is to be read, for a
  sum over the grid of a coil, as these four functions have it, or whether they are to
  give `nan` near a centre line, is not decided here: the second needs a rule for how
  near, and changes three functions that are merged.
- Decided 2026-12-08, by the maintainer, for the entry above: `curve_set_magnetic_field`
  keeps `nan` at a point of the grid of a coil alone, as the plan had it. Near a centre
  line the sum is not a field, and its docstring says so and names the functions of a
  winding pack for a point near or inside a conductor: `winding_pack_magnetic_field`
  and `winding_pack_set_peak_field`. The three functions of pull request 5 are left as
  they are.
- Added 2026-12-08, with pull request 9b: the entries above and section 14 of
  `docs/validation.md` gave the day on which the maintainer approved the plan of pull
  request 9 as 2026-12-06, which is the day of the planning session's record in
  universal time. It was 2026-12-05 where the repository is kept, as the entry of that
  day on the six pull requests has it, and they now say so. The message of the first
  commit of this pull request still has the other day.
- Added 2026-12-07, with pull request 9b: left out. A boundary without the symmetry of
  a stellarator. The field inside a conductor or at its surface, which
  `winding_pack_set_peak_field` has. The relative squared flux has no target. The
  results of pull requests 2 to 8 for a coil set of a stellarator, and the smooth
  maximum that they need, are pull request 9d.
- Added 2026-12-07, with pull request 9c: `read_makegrid_coils` reads a coils file of
  MAKEGRID as STELLOPT reads it (`parse_coils_file` and `read_coils_pass2` of
  `LIBSTELL/Sources/Modules/biotsavart.f`, commit `8f29271`), and not as the page of
  MAKEGRID describes it, which is an example and leaves most of this open. The first
  line has `periods` and the number of field periods, and the two lines after it are
  not read. A line with a group number and a name ends a coil. The current of a coil is
  that of its first line, the point of its last line is left out whatever it is, and
  the coil is closed to its first point. A line that begins with `end` ends the file,
  and a file may stop without one after a coil. What is before a line with
  `** coils_dot_starts_below **` is not read: the plan did not name that line, and the
  parser has it. The points are in m and the currents in A, because STELLOPT takes
  `mu_0 / (4 pi)` as 1e-7 H/m: neither the page nor the parser states a unit for
  them.
- Added 2026-12-07, with pull request 9c: the `filament_vertices` of a coil are its
  closed polyline, the points of the file with the last left out and the first
  repeated, where the plan counted the four points of the example of the page. That
  is what `filament_vertices` means in `filament_magnetic_field` and in
  `curve_filament_vertices`: a coil of the reader goes into the field functions and
  into the fit as it is. The coils of a file have different numbers of points, so
  `MakegridCoils` holds one array for each coil and not one array for the set.
- Added 2026-12-07, with pull request 9c: the reader returns the group number and the
  name of each coil, where MAKEGRID keeps one name for a group, that of its last coil.
  It returns the number of field periods and does nothing with it, and it applies no
  symmetry: a coils file lists every coil of the torus, and MAKEGRID sums the coils as
  they are listed.
- Added 2026-12-07, with pull request 9c: the reader raises `ValueError` for three kinds
  of file. The plan had the first for coils of one and of two lines alone.
  - *A coil that is no closed polyline.* STELLOPT reads a coil of one line as a
    circular coil about the `z` axis. `bsc_construct_coil` of
    `LIBSTELL/Sources/Modules/bsc_T.f` leaves out every point that repeats the one
    before it and a last point that repeats the first, and closes a coil only if three
    points or more are left: with two it is one straight segment. The reader counts
    the points the same way and refuses a coil with fewer than three. It keeps the
    repeated points of a coil that it accepts, which change no field and which the fit
    takes as points of the curve, as SIMSOPT does.
  - *A file on which STELLOPT goes on without what it needs.* A line of a coil that
    does not start with four numbers, a blank line among them: STELLOPT does not check
    that it read the numbers. Points after the last coil that no line ends: STELLOPT
    drops them. A first line without `periods` or without a whole number as its second
    field: STELLOPT stops on the first and does not check the second.
  - *A form of list-directed input that no coils file was found to use.* A repeat
    count, an empty field between two commas, a name in quotes, a slash right after
    the four numbers or after the group number, where Fortran stops reading and
    leaves its variables as they were, and a number that is not decimal (`INF`,
    `NaN`, a hexadecimal number). Fortran reads each of them. The reader refuses them
    and does not guess.
- Added 2026-12-07, with pull request 9c: the file is read as text in UTF-8, and a line
  is read whole, where STELLOPT reads its first 200 characters. A tab separates fields
  and a carriage return before a line feed is dropped, as the compiler of section 15.2
  of `docs/validation.md` does with them: the rules of list-directed input of the
  standard of Fortran name neither. A file of more than 1000 groups is read, where
  STELLOPT stops.
- Added 2026-12-07, in the review of pull request 9c: the reader took any white space
  of Python between two fields, and any line boundary of Python as the end of a line.
  The reviewers ran the statements of STELLOPT on such lines, compiled with the
  compiler of section 15.2 into programs of their own, which are not in the
  repository, and report that the statements read nothing, or less, where the reader
  read a point: a no-break space between two numbers, a form feed within a line. A
  blank, a tab and a comma now separate fields and nothing else does, and a line ends
  at a line feed, at a carriage return or at the two together. A semicolon in the
  fifth field of a line or in a name is refused: the reviewers report that the
  compiler fails the read there, so that the line ends no coil, where the rules of
  list-directed input take a semicolon as a character of a name (J3/18-007r1,
  sections 13.10.2 and 13.10.3.1). A repeat count or a semicolon in the first two
  fields of the first line is refused too. The fit said that the curve passes through
  the points from the order `N / 2`: it does from `(N - 1) / 2` for an odd number of
  points, where the series has as many coefficients as there are points, and the
  docstring says so now.
- Added 2026-12-07, with pull request 9c: `filament_curve_coefficients` gives the series
  through the points of a closed polyline that oscillates least between them (S. G.
  Johnson, "Notes on FFT-based differentiation", section 2), cut at `curve_order`. The
  parameter of a point is its index, whatever the distances between the points, which
  is the convention of SIMSOPT. For an even number of points the cosine of half that
  number has the coefficient of that series, and not twice it as in SIMSOPT, so that
  the curve passes through the points at that order. An order above half the number of
  points adds rows of zeros, where sums over the points alone would repeat the lower
  orders. Below half the number of points the result is the closest curve of its order
  to the points, each at its parameter. The last vertex of the polyline is left out
  whatever it is, as STELLOPT leaves out the last point of a coil. The harmonics are
  those of `curve_position`, counted in whole numbers of quarter turns, so that the
  fit of the polyline of a curve gives its coefficients back to rounding.
- Added 2026-12-07, with pull request 9c: the comparisons of section 15 of
  `docs/validation.md` are validations. Their cases and tolerances, those of the plan
  that the maintainer approved on 2026-12-05, were committed before the reader, the fit
  and their tests were written and before either reference was run. Every one is met,
  to rounding. A set of coefficients is within a tolerance where its largest difference
  is within that fraction of its largest coefficient: the plan did not say, and the
  section fixed it before the script of SIMSOPT was run. Taken one by one, the 123
  coefficients of the coil of STELLOPT differ from those of SIMSOPT by up to 3.7e-12 of
  themselves, which the 1e-12 of the plan would not have allowed.
- Added 2026-12-07, with pull request 9c: the forms of a coils file "as the Fortran
  parser reads them" are held to the statements of STELLOPT themselves, which the plan
  did not ask for. `validation/stellopt_coils_reader.f90` has the statements that read
  a file, and `validation/stellopt_coils_reader.py` compiles them with gfortran and runs
  them on nine texts, the five forms of the plan and four more. It is not MAKEGRID:
  STELLOPT was not built, and which coils STELLOPT leaves open is read from its source.
  Section 15.2 says what the program read and what it does not decide.
- Added 2026-12-07, with pull request 9c: `validation/data/coils.COIL_OPT_FREE_first_coil`
  is the first coil of a coils file of STELLOPT, 132 of its lines, each unchanged, with
  the licence of STELLOPT in `validation/data/README.md`. The maintainer decided on
  2026-12-05, at the approval of the plan, that one coil of STELLOPT may be committed
  with its notice. The reference
  codes and the tests read the same file. The statements of
  `validation/stellopt_coils_reader.f90` are under the same licence.
- Decided 2026-12-08, by the maintainer, at pull request 62: a coils file without a
  coil raises `ValueError`. As first built, the reader gave such a file an empty set of
  coils. STELLOPT stops on it unless a line of `end` follows the three lines of its
  header, and then goes on with one group of no coil (`parse_coils_file` and
  `read_coils_pass1` of `biotsavart.f`). A file with fewer than three lines of header
  raises too: STELLOPT stops on such a file or fails to read it.
- Decided 2026-12-08, by the maintainer, at pull request 62: three choices that the
  plan did not cover are accepted as built. The `filament_vertices` of a coil are its
  closed polyline. The reader raises `ValueError` for the three kinds of file that its
  entry of 2026-12-07 lists. And a set of coefficients is within a tolerance where its
  largest difference is within that fraction of its largest coefficient. What the
  review of that pull request left is issue 65: the reader takes digits that are not
  ASCII and a first field in quotes that holds a blank, where the statements of
  STELLOPT read otherwise, and one message of an error says of Fortran what the
  docstrings no longer say.
- Added 2026-12-08, with pull request 9c: section 15 of `docs/validation.md` and two
  entries above gave 2026-12-06 as the day on which the maintainer approved the plan of
  pull request 9. That is the day of the planning session's record in universal time.
  Where the repository is kept it was 2026-12-05, which is what the entry of that day
  on the six pull requests has, and they say so now. The message of the first commit
  of this pull request still has the other day.
- Added 2026-12-09, with pull request 9f: the plan of 2026-12-05 was confirmed against
  what pull requests 9a to 9c merged, before any code. Its name, its signature, its
  model, its result and its two reference cases with their tolerances stand. The
  functions of pull request 9b that it builds on have the names it assumed. The coils
  that `curve_set_deviation_sensitivity` takes are those of half a field period, as
  `symmetric_coil_set` takes them, which is why it takes the number of field periods,
  and every coil of the torus deviates on its own. The grid of the whole torus, which
  the entry of pull request 9b left to this one, is the points of `surface_position`
  with their images under the two symmetries, and stays private. The flux `f` of
  `f + sigma^2 S` is the relative squared flux of the whole boundary, `2 Np` times what
  the points of half a field period give. The plan named no boundary for its first
  case and no coil set, angle, standard deviation or number of samples for its second:
  section 17 of `docs/validation.md` fixes them, and was committed before the function
  and its tests.
- Added 2026-12-09, with pull request 9f, for the maintainer to decide: the plan has
  the kernel of Wechsung et al. (Nucl. Fusion 62, 076034 (2022), Eqs. (2) and (3)) as
  printed, calls `sigma` the standard deviation, and takes an infinite correlation angle
  as rigid shifts. The three do not hold together. The kernel as printed is a Gaussian
  summed over whole turns of the curve parameter, and the sum adds to the variance at a
  point: it is `sigma^2 c(l)` with `c(l) = sum_j exp(-2 pi^2 j^2 / l^2)`, which is
  `1 + 7.5e-6` at the angle `0.4 pi` of the source, 1.2713 at `pi` and without limit as
  the angle grows, so that the first case of the plan has no value. The function
  divides the kernel by its value at zero. `sigma` is then the standard deviation of
  each component of a deviation at every point, at every angle, and an infinite angle
  is a rigid shift, as the first case has it. What it costs: with the kernel as printed
  the expected flux is `f + sigma^2 c(l) S`, and the docstring says so. The sampling of
  the second case draws from the kernel as printed and is compared with that. The other
  choice, the kernel as printed, would leave `sigma` as the source has it, 11% below
  the standard deviation at the angle `pi`, and would make the first case a limit of
  `S sqrt(2 pi) / l`.
- Added 2026-12-09, with pull request 9f: the plan says that the kernel is diagonal in
  the Fourier coefficients, and names no highest order. The series of a deviation is not
  that of its coil: a circular coil has the order 1, and at the angle `0.4 pi` a
  deviation has 4% of its variance in the orders above 1. The function cuts the series
  of a deviation at the order `(N - 1) // 2` for `N` points on a coil, the orders that
  the points tell apart, and divides the variances by their sum over those orders.
  The cut follows `point_count` alone, which sets the shapes of the arrays, so that the
  angle may be a traced value. What is cut off is `2 exp(-n^2 l^2 / 2)` of the variance
  for each order `n` beyond it.
- Added 2026-12-09, with pull request 9f: one row is added to the two of the plan, in
  section 17.1 of `docs/validation.md`, at the tolerance of the closed form: `S` from
  the second derivatives of the flux with respect to the positions and the tangents at
  the points of each coil and the covariance of Eq. (5) of the source with the kernel as
  printed, in which no Fourier series enters. It holds the variances of the orders and
  the division by the value at zero to 1e-8, where the sampling of the plan holds them
  to a few per cent.
- Added 2026-12-09, with pull request 9f: the comparisons of sections 17.1 and 17.2 of
  `docs/validation.md` are validations. Their cases and tolerances were committed before
  the function and its tests were written, and every one is met. `S` of the coaxial
  pair at an infinite angle and `c(l) S` of a coil set of two field periods at the
  angles `0.4 pi` and `pi` agree with their expected values to rounding, at a tolerance
  of 1e-8. The mean flux of 2,000 pairs of sampled coil sets is at 0.05 standard errors
  from `f + sigma^2 c S`, at a tolerance of four, with a standard error of 0.59% of the
  growth.
- Added 2026-12-09, with pull request 9f: `S` can be negative, which the plan did not
  say. Where the field crosses much of the boundary nearly along its normal, the
  relative squared flux is near its largest value, half the area, and deviations lower
  it on average. A probe found it after the first results, for the coaxial pair above
  a torus flattened to 0.02 m, and a second case of the closed form was added to
  section 17.1 at the tolerance of the first, before its comparison was run: `S` is
  -29.69 there, to rounding. The docstring gives the tolerance `sqrt(Delta f / S)`
  where `S` is positive.
- Added 2026-12-09, with pull request 9f: two things were corrected after the tests had
  run, and neither is a tolerance of section 17. A test of the value at zero of the
  kernel as printed took `1 + 2 exp(-2) + 2 exp(-8)` for it at the angle `pi`, by hand:
  the term of three whole turns, `2 exp(-18)`, is 2.4e-8 of the sum, and the test now
  has it. And no test held where the series of a deviation is cut: with the cut at a
  quarter of the number of points every test passed, because at the angles of section
  17 the orders beyond it have no variance to speak of.
  `test_series_of_a_deviation_has_the_orders_below_half_the_number_of_points` now holds
  the cut, at eight points and an angle of 0.3 rad, against the same equation with the
  Fourier coefficients of a deviation as its quantities and the sums of the test.
- Added 2026-12-09, in the review of pull request 9f: the test of the cut held it for an
  even number of points alone. With the cut one order lower for an odd number, every
  test passed. The physics review found it, and the test now takes eight points and
  nine. The table of results of section 17.1 of `docs/validation.md` named two rows
  `c(l) S` and gave `S` in them: at the angle `pi` the two differ by 27%, and the rows
  now give both. And the docstring said that a point of the boundary at which the field
  is zero gives `nan`, which the review could confirm for currents that are all zero
  alone, as the docstring says of the currents. The sentence now says what a test
  holds: a point of the boundary that is a point of the grid of a coil gives `nan`.
- Added 2026-12-09, with pull request 9f: the second derivatives are taken by JAX, one
  coefficient of a deviation at a time and forward twice, with the field of the other
  coils held. That is `3 (2 K + 1)` second derivatives for each coil given, `K` being
  `(N - 1) // 2`, whatever the correlation angle, since the cut follows the number of
  points alone. For four coils with 128 points and 1024 points of the boundary one call
  takes about 4 s. The currents and the lengths need no scaling: with the lengths of a
  case multiplied by 1e30 and its currents by 1e-30, and the other way round, the
  result is the same to rounding, which a test holds.
- Added 2026-12-09, with pull request 9f: what the function does not give, and section
  17.3 of `docs/validation.md` measures for one coil set. The flux of one coil set as
  built differs from that of the design at first order in its deviations, wherever the
  design is no minimum of the flux in every deviation: its spread is 22 times the
  growth of its mean at 1 mm and follows `sigma`. The terms of fourth order are
  `(sigma / 0.2 m)^2` of the growth for coils that pass 0.2 m from the boundary. And
  the result is that of the sums over the points of a coil, which resolve a deviation
  as they resolve the coil.
- Added 2026-12-09, with pull request 9f: left out. Deviations that keep the symmetries
  of the coil set, which Wechsung et al. (arXiv:2203.10164) add as a systematic error
  beside the independent one. Deviations of the currents. Any quantity but the relative
  squared flux: the sensitivity of the squared flux with a target, or of a property of
  the plasma. The first-order spread of one coil set. And the grid of a whole torus as
  a public function: it is built privately, from the points of half a field period.
- Decided 2026-12-09, by the maintainer, at pull request 69: the kernel over its value
  at zero and the cut of the series of a deviation at the orders that the points of a
  coil tell apart are accepted as built. The docstring of
  `curve_set_deviation_sensitivity` gains a sentence on what a negative `S` means: the
  coils are not at a minimum of the flux with respect to such deviations, so that random
  errors lower it on average, and at an optimized coil set it should be positive. What
  the review of that pull request found outside its change is issue 70:
  `relative_squared_flux` gives a finite number where the fields of the coils cancel to
  rounding only, and `curve_set_deviation_sensitivity` with it.
- Added 2026-12-09, with the merge of `main` into pull request 9f: pull request 72 had
  given `docs/validation.md` a section 16, on the values of cfspopcon that a test of
  the reactivity holds, while this pull request was open with a section 16 of its own.
  The section on the deviations of the coils is now section 17. The entries above, the
  docstring of `curve_set_deviation_sensitivity`, its tests, `validation/README.md` and
  `validation/deviation_sampling.py` say 17 where they said 16. Its cases, its
  tolerances and its results are as they were committed.
- Added 2026-12-09, at the start of pull request 9d: its plan, as the entry of
  2026-12-08 above has it, was confirmed against what pull requests 9a, 9b and 9c and
  pull requests 60 and 63, on the ranges of the multipliers, left. Nothing of them
  changes its scope, a name, a case or a tolerance. They supply what it needs: a
  variable that is an array and an entry that equal limits hold (9a), the boundary, the
  symmetry, the field of a coil set and the two squared fluxes (9b), and
  `multiplier_ranges`. It takes nothing from 9c. The eight arguments of
  `stellarator_coils` and the two of `curve_speed_variance` are names of
  `docs/quantities.md` as they stand. Of the quantities of the assembly, eleven have
  their names there, and four are new with the plan: `coil_set_length`,
  `speed_variance`, `peak_tape_strain` and `turn_bend_radius`, the last for the bend
  radius of the turns at the corners of a winding pack, which
  `winding_pack_bend_radius` returns and which had the name `bend_radius` of the
  centre line.
- Added 2026-12-09, with pull request 9d, before any code: what the plan left open is
  read as follows, and the maintainer has not been asked.
  - *The scales of the smooth maxima.* The plan gives each "a scale in the units of
    each quantity" and no name. They are inputs of the assembly beside
    `smoothing_length`: `smoothing_force_per_length`, in N/m, `smoothing_field_strength`,
    in T, and `smoothing_strain`.
  - *The length.* `coil_set_length` is the sum of the lengths of the coils given, which
    are those of half a field period, and not that of the `2 Np` times as many coils of
    the torus. The plan says "sum of the lengths", and the plan of 9e gives that sum as
    18.0097 m for the four coils of the published result.
  - *The variance of the speed of a set.* `speed_variance` is the mean of
    `curve_speed_variance` over the coils given. A limit on it then allows one coil of
    `C` as many times that limit.
  - *The cross-section.* The coils have rectangular winding packs throughout: the force
    is that of `winding_pack_set_force_per_length`, the energy that of
    `winding_pack_inductance_matrix`. The winding pack of an image has the rotation of
    that of its coil, since the centroid frame turns with a coil.
  - *The target.* It is given at the points of half a field period and applies to
    `squared_flux` alone: `relative_squared_flux` has none, as pull request 9b left it.
    The squared flux of the whole boundary is `2 Np` times the sum over those points
    where the target has the symmetry of the normal field of a stellarator.
  - *Half a field period against all coils.* The plan says it of the clearances. The
    largest force and the largest field are taken the same way, on the coils given in
    the field of all, by functions of `coil_set` that stop at the first coils. The
    energy is that of all the coils, from the whole inductance matrix: its rows for the
    coils given would do, at one part in `2 Np` of the cost, and that is left out.
- Added 2026-12-09, with pull request 9d, before any code: the cases and the tolerances
  are in section 18 of `docs/validation.md`. Section 18.2 has the case of the plan with
  its four tolerances, at both orders. The plan left the numbers of points, the limits
  and the start open, and they are fixed there. The limits of a coefficient are 0.625 m
  apart, and those of the current 62.5 kA, so that the 1e-6 m and the 1e-6 of the plan
  are 16 times the 1e-7 of that distance at which the refinement stops, as the plan
  says they are. Two things are added to the plan. Section 18.1 compares every quantity
  of the assembly with the functions of pull requests 1 to 9b, called on every coil of
  the torus, and with closed forms on the two loops. And the recovery has five
  constraints, none of which holds at the loops: the plan named none, and without one
  the case that validates the assembly would put none of its constraints through
  `optimize` and would have no multiplier to report.
- Added 2026-12-09, with pull request 9d: `stellarator_coils` is in `bforge.coils` and
  joins fifteen models: the plant's `peak_winding_pack_stress`, and fourteen private
  functions of that module, each of which calls the functions of an earlier pull
  request with the numbers of points and the boundary bound to it. The inputs are
  those of the coils of half a field period, and
  `plasma_surface_coefficients`, the grids and the target are arguments of
  `stellarator_coils` and no inputs: they set the shapes, and the points, the normals
  and the areas of the boundary are computed once. The smooth maximum is
  `smooth_maximum` of `bforge._smooth`, minus the smooth minimum of the negated values.
  `coil_set` and `clearance` each have two private functions that give a force, a field
  strength or a gap on the first coils of a set, in the field or among the boxes of
  all of them, and their public functions call these with every coil: the code of the
  public functions is moved and not changed.
- Added 2026-12-09, with pull request 9d: `peak_coil_field` is the smooth maximum over
  every sampled place, as the plan has it, and not over the largest of each
  cross-section, which `winding_pack_set_peak_field` returns. `peak_winding_pack_stress`
  is the plant's function of `peak_force_per_length`, which is
  `winding_pack_set_stress` where the force is largest. The margin against the
  critical current, the dump time and the quench limit are no models of the assembly:
  they are the plant's functions, added as `extra_models`, and a test adds them.
- Added 2026-12-09, with pull request 9d: `curve_speed_variance` is the variance of the
  speed over the points of the grid, over the square of its mean. The supporting
  information of Wechsung et al. (PNAS 2022) names the variance of the incremental arc
  length before its Eq. [4] and then takes it over `2 NF` intervals, as the
  `ArclengthVariation` of SIMSOPT does. With one interval for each point that is the
  numerator here for a parameter from 0 to 1, read from the source of SIMSOPT 1.11.1:
  SIMSOPT was not run, and no comparison with it is claimed.
- Added 2026-12-09, with pull request 9d: without a field period the stellarator has
  no coil, and the quantities are those of no coil, where the first state of the code
  raised an error of shapes. Without a point on a coil the squared flux is that of no
  field and every other quantity is `nan` or infinite.
- Added 2026-12-09, with pull request 9d: what section 18 of `docs/validation.md`
  found. Every quantity of the assembly agrees with the functions it joins to 6e-16,
  and with the closed forms on two loops within the tolerances fixed before the code.
  At the order 1 `optimize` recovers the loops to 3.4e-13 m, with the minimum verified
  and every multiplier and both ends of its range zero. At the order 2 the plan's
  tolerance on the points, 1e-6 m, is not met: they end 1.10e-6 m from the circle, and
  between 1.01e-6 m and 1.27e-6 m from seven starts that differ by roundings or by 1%.
  The current and the flux are within their tolerances. The plan had said that two
  directions are level at the loop and had not required `converged`. Along them the
  coil drifts to a variance of its speed of 2e-3 before the search stops, and where it
  stops turns on rounding. No tolerance is set in the place of the plan's: the test of
  that case asserts the current and the flux and not the points. It is for the
  maintainer to say whether that stands.
- Added 2026-12-09, with pull request 9d, after that result: the same case with
  `speed_variance` at most 1e-6 as a sixth constraint ends 4.7e-12 m from the circle,
  within the three tolerances of the plan, and is a consistency check. The docstring of
  `stellarator_coils` tells a design of a higher order to bound `speed_variance`, and
  says that `optimize` does not verify a minimum there: `converged` is false in that
  run too. Pull request 9e, whose coils have the order 16, has `speed_variance` at most
  1e-6 among its constraints and does not require `converged`.
- Added 2026-12-09, with pull request 9d, after the tests had first run: thirty rules of
  the code were changed one at a time, and two changes passed every test. With the
  scales that section 18.1 fixes, a smooth maximum is its largest sample to rounding,
  so that the tests could not tell the maximum over every place from one over the
  largest of each cross-section, nor the rotation of one coil from that of the other.
  The two coils are now taken a second time, with scales of the size of the differences
  between the samples and a rotation that differs from point to point, at the same
  tolerance. Section 18.1 says so where it stands.
- Added 2026-12-09, with pull request 9d: left out. The length and the energy of the
  rows of the inductance matrix for the coils given alone. A target of the relative
  squared flux. A boundary or coils without the symmetry of a stellarator, which pull
  request 9f needs. The number of coils, the conductor and the current of a turn, which
  the plant has and pull request 10 is to join. And a search that follows a direction
  along which a coil hardly changes: the refinement of `optimize` is left as it is.
- Added 2026-12-09, in the review of pull request 9d: five statements were corrected,
  and no number of the code or of the tests changes.
  - The closed form of the mutual inductance of two coaxial circles was credited to
    Art. 701 of Maxwell's Treatise and to a problem of Jackson. The first edition of the
    Treatise, which is the copy that is saved, prints the double integral and beside it
    a closed form with another prefactor, sign and modulus (p. 306). The physics review
    found it. The expression of the tests is that integral in complete elliptic
    integrals, and the tests and section 18.1 now say so. The problem of Jackson was
    not opened and is no longer named. `tests/test_inductance.py`,
    `tests/test_coil_force.py` and `tests/test_coil_set.py` have the earlier wording and
    are left to a pull request of their own.
  - Section 18.2 cited a section of Jackson for the potential whose normal derivative
    vanishes. It was not opened, and the first identity of Green is written out in its
    place.
  - The docstring of `stellarator_coils` gave Eq. (4) of Zhu et al. for the squared
    flux. It is the relative squared flux, as `flux.py` has it.
  - The docstring of `curve_speed_variance` said how it compares with the
    `ArclengthVariation` of SIMSOPT. That is now in section 9.10 of
    `docs/validation.md`, and the file of SIMSOPT that was read is saved and listed in
    `validation/papers.md`. The physics reviewer ran SIMSOPT 1.11.1 for the review and
    reports that the two agree to 16 digits on a curve of order 3: that run is not in
    the repository.
  - Section 18 said that the whole of it was committed before the code. Its cases and
    tolerances were.
- Added 2026-12-09, in the review of pull request 9d: left as it is. The docstring of
  `stellarator_coils` says that the derivative of the largest force is `nan` where a
  point of a coil bears no force. The physics review found that those of
  `peak_winding_pack_stress` and of `peak_coil_field` are `nan` without a current too,
  which the docstring does not say.
- Decided 2026-12-09, by the maintainer, at pull request 71: the case of the order 2
  stands as it is recorded. The tolerance of the plan on the points of the coil is not
  met and stays so, the test asserts the current and the flux of that case, and the run
  with the variance of the speed bounded stays a consistency check. Four readings of
  what the plan left open are accepted: the names `smoothing_force_per_length`,
  `smoothing_field_strength` and `smoothing_strain`, `coil_set_length` as the sum over
  the coils given, `speed_variance` of a set as the mean over its coils, and the target
  on `squared_flux` alone.
- Added 2026-12-09, at pull request 71, at the maintainer's request: why the run with
  the variance of the speed bounded is not verified. `optimize` ends it with "no step
  that the derivatives point to lowers the minimized quantity". Nothing holds the point:
  the variance is 5% inside its bound, whose gradient vanishes at an even parameter. The
  two level directions of the case without the bound remain, the parameter running
  unevenly by its first harmonic, and the bound only limits how far along them the coil
  may lie. The second derivatives of the squared flux along them are zero and come out
  as rounding, -2.9e-13 and -1.4e-14 beside thirteen from 2.0e-2 to 4.4: the refinement
  takes the first for a negative curvature, and the way down that its model then has is
  one that the squared flux does not confirm. Section 18.2 of `docs/validation.md` has
  the numbers, and `validation/coil_recovery.py` prints them.
- Added 2026-12-09, at pull request 71, reported only: with two equalities in the place
  of the bound, the means of the speed times the cosine and times the sine of the curve
  parameter held at zero, the minimum of the coil of order 2 is verified, 4.1e-13 m from
  the circle, with the multipliers of the two equalities at rounding and unique. No test
  asserts it and nothing of the library changes for it.
- Added 2026-12-09, at pull request 71, for pull request 9e, whose plan is confirmed
  when it starts: a circle written as a coil of the order 16 has 30 such directions, and
  the coils of 9e, which are no circles, are to be expected to have directions that are
  nearly as level. With `speed_variance` at most 1e-6, as its plan has it, the coils are
  held near where an even parameter would have them, the limit being on the mean over
  the four coils, so that one of them may have four times it. `optimize` is not to be
  expected to report the result as converged, which the plan does not require. Every
  multiplier and range
  then comes back as zero, that of the length included. Multipliers, or a verified
  minimum, would need the parameter of each coil held by equalities whose gradients do
  not vanish, which the plan does not have.
- Added 2026-12-09, in the review of the commit that the entries above came with: three
  statements of section 18.2 were corrected. The step on which the run without the
  bound ends has a largest component of 5.2e-4, where the section gave 1.1e-3, the
  figure of a run with a limit of 1 on the variance that is not in the repository. The
  distance of 0.25 m times the
  square of the variance was measured with the limit at 1e-4, and with the limit at
  1e-6 the distance is what rounding leaves. And the limit of 9e is on the mean over
  its four coils, so that it holds one coil only to four times it. The script now
  prints that largest component with three digits.
- Added 2026-12-09, with the merge of `main` into pull request 71: pull requests 72 and
  69 had given `docs/validation.md` its sections 16 and 17 while this pull request was
  open with a section 16 of its own. The section on the assembly of a coil set is now
  section 18. The entries above, the docstring of `stellarator_coils`, its tests,
  `validation/README.md` and `validation/coil_recovery.py` say 18 where they said 16.
  Its cases, its tolerances and its results are as they were committed.
- Decided 2026-12-09, by the maintainer, at pull request 71: three more things stand as
  they are recorded. Two further readings of what the plan left open: the coils have
  rectangular winding packs throughout, and the largest force and the largest field are
  taken over the coils given, in the field of all. The review of the commit that the
  maintainer asked for after the first report of the pull request counts as a second
  review with its own rounds. And the run times of section 18.2 of
  `docs/validation.md` and the rounding-level differences of section 18.1 are as they
  were reported, without a reviewer having measured them again. What the review of the
  pull request found outside its change is issue 74
  (<https://github.com/SoldierSacha/BForge/issues/74>): three test files credit the
  closed form of the mutual inductance of two coaxial circles to Art. 701 of Maxwell's
  Treatise, whose first edition prints another, and the docstring of
  `symmetric_coil_set` cites a file of SIMSOPT that `validation/papers.md` does not
  list.
- Decided 2026-12-09, by the maintainer, after pull request 72: the plant's Sudo density
  limit keeps the absorbed power, as the entry of 2026-11-29 in
  `docs/decisions/release-1.md` has it. Section 2.3 of `docs/validation.md` compares it
  with the ratios of the volume-averaged density to the Sudo limit that Lion et al.
  (2025) print for the design points A and B of Stellaris, in their Table 5. With the
  published density, the plant's ratios are 12.6% and 25.4% below the published ones:
  the plant's limit is 14% and 34% above the limit that those ratios imply. The paper
  does not say which power its limit takes. On the plant's power lost by transport, which
  is the power that the code of PROCESS gives its limit, the ratios would be within 2.5%
  of the published ones. That comparison was found after the result, and no test asserts
  it. A user who compares the plant's limit with one from the literature should check
  which power each takes: the conventions differ, and at these points the difference is
  of that size.
- Added 2026-12-11, with issue 78, reported only, for pull request 9e: the memory and
  the time of the second derivatives at 396 variables, on the problem of
  `validation/optimizer_coil_size.py` at 4 coils of order 16. One evaluation of the
  second derivatives of the five margins takes 82 to 90 s and holds 13 GB, of which a
  machine of 18 GB kept at most 7.4 GB in memory. That of the squared flux takes 1.4 s
  and 1.8 GB. Memory limits the time of an evaluation and not the length of a run: what
  a run holds does not grow with its steps. `refine`, stopped after four hours, had made
  135 evaluations with every coefficient free and 137 with one coefficient of each coil
  held at its starting value, and had ended in neither: holding the starts does not
  change the count. Every step slid the points along the coils, by a millimetre or so
  where the coils moved by a micrometre or so, along the directions of an uneven
  parameter that the entry of 2026-12-09 expects. The refinement does not read them as
  negative curvature: it counts their curvatures as none and follows their slopes.
  Holding the starts takes 4 of some 120 nearly level directions away. That problem has
  no bound on `speed_variance`, which 9e has, and what the bound does to the count at
  the order 16 was not measured. The time of 9e's refinement is bounded by its iteration
  limit and by nothing else that these runs show, at one evaluation of the second
  derivatives a step: 105 s a step here, 44 hours for 1,500 steps. Section 13.6 of
  `docs/validation.md` has the figures.
- Added 2026-12-11, with issue 78, for the maintainer to decide: whether the second
  derivatives of the constraints are taken one constraint at a time. The issue asked for
  a change of cost only, with every result the same in every number, and no way of
  taking fewer reverse passes at once is one. One constraint at a time and 8 directions
  at once takes 17.5 s and 2.8 GB where the library takes 85 s and 13 GB, and its
  second derivatives differ from the library's by at most 5.6e-15 of the largest of
  their constraint at 396 variables. From the same starting point `refine` then takes
  the same steps and ends with the same message in the three cases that were tried,
  with a point and multipliers that differ in their last digits in some. The library is
  as it was.
- Decided 2026-12-11, by the maintainer, at pull request 79: the second derivatives of
  the constraints are taken one constraint at a time, in that pull request. The bar is
  that every decision in the batteries stays what it was, which is `converged`, the
  message, the number of steps, the working sets and which ends of the ranges of the
  multipliers are `nan`, and that every number agrees within a rounding tolerance that
  is written into `docs/validation.md` before the batteries are run. If a decision
  differs, the work stops and the difference is reported. The maintainer also asked for
  the case of order 16 to be run as 9e has it, with `speed_variance` at most 1e-6 and
  one coefficient of each coil held: SLSQP anew, then the refinement with the new second
  derivatives, stopped after four hours.
- Added 2026-12-11, with pull request 79: beyond 32 variables `optimize` takes the
  second derivatives of the constraints one constraint at a time, forward over reverse
  along 8 directions at once, and those of the minimized quantity as before, along 32.
  Up to 32 variables nothing changes. No battery has more than 12 variables, so that
  the batteries as they are do not reach the change. The comparison of the bar
  therefore also runs them with every second derivative taken as beyond 32 variables,
  in the package as it was and in the package with the change
  (`validation/optimizer_before_after.py`, `derivatives:89c05e2`), and runs
  `optimizer_coil_size.py` at 60, 63 and 128 variables. The tolerances were written
  before those runs: 1e-9 of the distance between the limits on a coordinate of the
  point, and 1e-9 of the larger magnitude plus 1e-12 on a multiplier or an end of a
  range, in the scaled variables. Section 13.6 of `docs/validation.md` has them, and
  what was known of each case beforehand.
- Added 2026-12-11, with pull request 79, the result of that comparison: the bar is
  met. In the 2,430 calls of the batteries with every second derivative taken as beyond
  32 variables, both ways, every decision is the same and every number too, to its last
  digit. The three runs of the coils decide the same, and the one of 128 variables
  differs in its numbers, by at most 8.0e-14 of the distance between the limits in the
  point and by 1.2e-5 of the tolerance in the multipliers. The batteries as they are
  give the same in every number, as they must. Reported only, outside the cases of the
  bar: at 396 variables the refinement with the change decides at each of its first 17
  points as the library did, and an evaluation of the second derivatives of the
  constraints takes 18.6 s and a run 4.4 GB, where they took 90 s and 14.6 GB.
- Added 2026-12-11, with pull request 79, reported only, for pull request 9e: the case
  of order 16 of issue 78 with `speed_variance` at most 1e-6 and one coefficient of each
  coil held, 392 variables. SLSQP ends by itself after 396 of its 1,500 iterations, and
  the refinement makes one evaluation of the second derivatives, takes no step and
  verifies the minimum, in 21 s, where without the bound it had not ended after four
  hours and 137 evaluations. `speed_variance` is at its bound at the end, in the
  working set with the total length and the bend radius, with a multiplier of its own.
  Every curvature along the directions that keep the working set is then positive, the
  lowest 4.9e-3 where the largest is 47.6: the bound, with its multiplier, gives the
  directions of an uneven parameter their curvature. This differs from the recovery of
  a circle at the order 2 (the entries of 2026-12-09), where the variance ends inside
  the bound, nothing holds the point along the level directions and the minimum is not
  verified. Which of the two 9e's own problem is like was not run, so that the entry of
  2026-12-09 that expects 9e not to be reported as converged stands as an expectation
  for the case where its bound does not hold. Section 13.6 of `docs/validation.md` has
  the figures.
- Decided 2026-12-11, by the maintainer, at the start of pull request 9e: its plan is
  confirmed as the entry of 2026-12-08 has it, with one amendment. For each coil, one
  coefficient is held at its starting value, by equal limits: one that is zero on the
  published starting circles and that sliding the starting point of the coil changes at
  first order. That fixes where the parameter of each coil starts and does not restrict
  its shape. `converged` stays reported and not required. The maintainer asked for three
  things before the optimization is run: this amendment recorded here, whether the
  currents are variables settled, and with it the number of variables, and the worst
  case of the run bounded, with how it is bounded written down. And for the run to be
  timed with nothing else running on the machine. The seven entries that follow were
  committed before the optimization, or its first stage alone, was run.
- Added 2026-12-11, with pull request 9e: the coefficient that is held is the z
  component of the first cosine row of each coil, `coil_set_coefficients[i, 2, 2]`,
  which `validation/optimizer_coil_size.py` holds too. It was checked on the starting
  coefficients, with `validation/stage_two_optimization.py start`. Each starting circle
  has its height as 0.6 m times the sine of the curve parameter and nothing else: the z
  component of its first sine row is 0.6 m and that of every other row is zero, the held
  one among them. Moving the origin of the parameter of a coil changes the held
  coefficient by 0.6 m for each radian: with every origin moved by 0.3 rad the four are
  0.177 m, and the relative squared flux is the same number. Every closed curve has an
  origin of its parameter at which that component vanishes, so that no shape is left
  out.
- Added 2026-12-11, with pull request 9e: the starting circles have the sense of the
  published optimization, a height of plus 0.6 m times the sine of the curve parameter.
  The first sine rows of the published optimum have z components of 0.53 m to 0.77 m,
  and the SIMSOPT commit that the repository of Wechsung et al. pins, `615d5e9`, which
  is dated after the archived run, sets `zs(1)` to `R1` in its
  `create_equally_spaced_curves`. SIMSOPT 1.11.1 sets `-R1`, which is the sense of the
  starting coils of section 14.2 of `docs/validation.md`: the current then runs the
  other way around each coil. The relative squared flux is the same for both, 0.2415737
  m^2.
- Added 2026-12-11, with pull request 9e: the currents of the second, the third and the
  fourth coil are variables, between 50 kA and 150 kA, and that of the first is held at
  100 kA, by equal limits. The published optimization has it so: `create_curves` of its
  `objective.py` fixes the current of the first coil, because with no target field every
  current at zero would be a solution, and leaves the three others free; its optimum is
  399 numbers, three currents and four times 99 coefficients; and its log ends with 100
  kA, 99.454 kA, 97.432 kA and 93.901 kA. The plan's own table has a tolerance for "each
  free current". The relative squared flux does not change when all the currents are
  multiplied by one number, so that a fourth free current would be a direction along
  which nothing changes, as the origin of the parameter of a coil is. And with all four
  held at 100 kA the published optimum, whose currents differ by up to 6%, would be out
  of reach. The variables are therefore 395: the 396 coefficients less the 4 that are
  held, and 3 currents. The plan's "396 variables" counted the coefficients alone.
- Added 2026-12-11, with pull request 9e: what else the plan left open, which section
  19.2 of `docs/validation.md` fixes before the run. A coefficient of the harmonic `n`
  may leave its start by `1 / n` m either way, and a constant by 1 m: the published
  problem has no limits, and its optimum is at most 0.38 of the way to one, which was
  read from the published coefficients before the limits were chosen. `smoothing_length`
  is 1e-3 m, so that the smooth minima that the bounds of the plan are on lie at most
  6.5 mm and 14 mm below the least bend radius and the least distance. The published
  problem also bounds the mean squared curvature of each coil, which the plan reports
  and does not constrain.
- Added 2026-12-11, with pull request 9e, before its optimization was run: the published
  optimum does not meet the plan's bound on `speed_variance`. The published problem
  holds the parameter of each coil by the means of the speed over 32 intervals of 5
  points, where the plan bounds the variance of the speed at the 160 points, at 1e-6. By
  NumPy alone on the published coefficients, the variance of the speed of the four coils
  is 2.2e-5, 7.2e-6, 7.7e-6 and 4.5e-6, a mean of 1.05e-5: ten times the bound. The
  critique of section 19 before it was committed found it, from the least speeds that
  the published log prints. The plan had the bound without this, and the maintainer
  confirmed the plan so, on this day. The run keeps the bound of the plan. Its optimum
  is then another point than the published one, and the tolerances on the flux, the
  lengths and the currents are at risk for that reason, which section 19.2 says before
  the run. A tolerance that is missed is recorded as missed, and a run with another
  bound would be a consistency check.
- Added 2026-12-11, with pull request 9e, before its optimization was run: the cost of
  9e's own problem, and the bound of its run. `validation/stage_two_optimization.py
  cost` evaluates what `optimize` calls, at the start of the problem and without
  optimizing. One evaluation of the second derivatives of the flux took 18 minutes
  (1,180 s with its compilation, then 1,094 s and 1,085 s) and held 26.1 GB, on the
  machine of 18 GB of section 13.6 of `docs/validation.md`, and one expansion of the
  refinement took 1,196 s. The flux has ten times the kernels of the problem of issue
  78, and `optimize` takes the second derivatives of the minimized quantity along 32
  variables at once: pull request 79 changed those of the constraints alone, which took
  13 s here. A step of the refinement is therefore 20 minutes, where the plan had about
  95 s for one set of second derivatives of the flux, from a prototype whose log is not
  kept, and the maintainer's message reckoned with the 35 s of that other problem. Three
  quarters of the processor time were the system's: the time is that of a machine that
  swaps. The iteration limit of `optimize` is shared: SLSQP may use half of it and the
  refinement gets the limit less the iterations of SLSQP, so that a limit that lets
  SLSQP end by itself gives the refinement at least as many steps as SLSQP took
  iterations, which is days at this cost. The run is therefore `optimize 6000 5`: an
  iteration limit of 6000, which leaves SLSQP 3,000 iterations of about 0.1 s, and at
  most 5 steps of the refinement, which the script passes to `refine` in the place of
  the limit less the iterations of SLSQP. That is at most 6 expansions, 2 hours, and
  about two and a half hours for the whole run. The maintainer's message left the number
  of hours open. Four hours, after which the two long runs of issue 78 were stopped,
  would be 11 steps here, where those runs made about 135: the bound was set lower
  because that many more steps would say little. Section 19.2 of `docs/validation.md`
  has the table and the reasons.
- Added 2026-12-11, with pull request 9e, for the maintainer to decide: whether
  `optimize` takes the second derivatives of the minimized quantity along fewer
  variables at once, as it takes those of the constraints since pull request 79.
  Reported only, from a scratch script that is not in the repository: along 8 at once,
  the second derivatives of 9e's flux took 26 s to 29 s at the start of its problem and
  the process held 8.1 GB, where along the library's 32 they take 18 minutes and 26.1
  GB. A step of 9e's refinement would be about 40 s in the place of 20 minutes, which is
  the cost that the maintainer's message reckoned with. The two sets of values were not
  compared. Beyond 32 variables the results of `optimize` would change in their last
  digits, as with the change of pull request 79, whose bar was that no decision of a
  battery differs. The library is as it was, and 9e's run uses it as it is, with the
  bound of the entry above.
- Added 2026-12-11, with pull request 9e: what section 19 of `docs/validation.md` found
  at the published optimum and in the optimization. At the published coils `bforge` has
  the flux of SIMSOPT 1.11.1 within 1.5e-14 and that of the published log within 9.8e-5,
  the sum of the lengths of the log within 2.2e-16 and its largest curvatures within
  1.2e-15: the four tolerances of the plan are met. Its own optimization of the case
  meets the three tolerances of the plan: a flux of 4.7612e-06 m^2, which is 4.7e-5
  above the log's and 1.4e-4 above that of the published coils, lengths within 6.4e-4
  and currents within 2.2e-3 of the published ones, with coils that are the published
  coils within about a millimetre, although the bound on the variance of the speed is a
  tenth of what the published coils have. `speed_variance` and the length end at their
  bounds. `converged` is false, with "no step that the derivatives point to lowers the
  minimized quantity", so that every multiplier and range comes back as zero, as the
  entry of 2026-12-09 expected. SLSQP used the 3,000 iterations it had without ending by
  itself, in 22 minutes, and the refinement took one step of the five that the bound of
  the run gave it, with two expansions, in 49 minutes: the run took 71 minutes of the
  two and a half hours of its bound, with a largest footprint of 26.0 GB.
- Added 2026-12-11, with pull request 9e, reported only: the multipliers that `optimize`
  does not give for that result, by least squares from the gradients of the flux, of the
  length and of the variance of the speed at the end point
  (`validation/stage_two_coils.py balance`). That of the length is -4.73e-06 m^2 per m
  and that of the variance -6.7e-04 m^2, and the two leave 1.7e-8 of the gradient of the
  flux: the point is stationary to first order. The flux falls as the 18th power of the
  length. In the scaled problem the multiplier of the variance is 8e-6 of that of the
  length. The refinement releases an inequality whose multiplier is not clearly
  positive, and the 41 moves that it tried at its last point, of which it took none, are
  those of its model with the bound of the variance released: directions of negative
  curvature of a few parts in 1e9 of the largest. That is why the minimum is not
  verified although the variance is at its bound, which the entry of 2026-12-11 on the
  case of order 16 of issue 78 left open for 9e.
- Added 2026-12-11, with pull request 9e: the two checks on optimized coils that pull
  requests 3 and 5 left, on the coils found, with winding packs of 0.06 m by 0.04 m.
  With the fifteen other coils as bundles of filaments in the place of filaments on
  their centre lines, the peak field of each coil changes by 4e-4 of itself at the most:
  within the 1% that the plan expected. The field along the tangent of a coil's own
  winding, `f` of section 5.2 of `docs/validation.md`, is 0.028, 0.023, 0.019 and 0.0098
  of the field of that winding where the field of each coil peaks: the plan's
  expectation, the 0.01 of pull request 3, is not met on three of the four coils. The
  peak field that `winding_pack_set_peak_field` gives is off by 7.6e-4 of itself at the
  most for it. That is of first order in `f`, and of either sign, because the field of
  the other coils has a component along the tangent of a coil, where the docstring of
  that function takes over the second order of a coil alone. No tolerance is set in the
  place of the plan's, and nothing of the library is changed. It is for the maintainer
  to say whether the result stands as recorded, and whether that docstring is to be
  corrected in a pull request of its own.
  - Pointer added 2026-12-12, with issue 86: the 7.6e-4 counts the whole tangential
    field of the bundle as left out, and the function has a part of it. The entries
    "Added 2026-12-11, in the review of issue 83" and "Decided 2026-12-12, by the
    maintainer, for issue 86", below, correct it to 5.1e-4.
- Decided 2026-12-11, by the maintainer, at pull request 81: what pull request 9e
  recorded is accepted as it is recorded, and the two entries that it left for the
  maintainer are answered. Accepted: the bound of the run, an iteration limit of 6000
  with the refinement held to 5 steps by the script; what the plan had left open and
  section 19.2 of `docs/validation.md` fixed before the run; the bound of the plan on
  `speed_variance`, which the published optimum does not meet; `converged` reported as
  false, with the multipliers from the gradients reported only; and the expectation of
  section 19.4 recorded as not met, with no tolerance in its place. Answered: the second
  derivatives of the minimized quantity are to be taken along fewer variables at once,
  through /feature-dev with the bar of pull request 79, which is issue 82
  (<https://github.com/SoldierSacha/BForge/issues/82>); and the docstring of
  `winding_pack_set_peak_field` is to be corrected in a pull request of its own, which
  is issue 83 (<https://github.com/SoldierSacha/BForge/issues/83>). A third issue, 84
  (<https://github.com/SoldierSacha/BForge/issues/84>), has that `optimize` returns no
  multipliers on 9e because the refinement releases the bound on `speed_variance`, whose
  multiplier is 8e-6 of that of the length, with the two routes: holding the parameter
  of each coil with equalities whose gradients do not vanish, since section 19 shows
  that limits on the parameter move the flux only at the level of 1e-4 there, or
  changing when the refinement releases a bound. The choice between the two waits for
  the speedup of the second derivatives of the flux and for a rerun of 9e. Issue 39
  lists the three.
- Added 2026-12-11, with issue 83: the docstring of `winding_pack_set_peak_field` no
  longer says that what `winding_pack_magnetic_field` says of the field along the
  tangent holds for it. It says that the field of a coil in its own conductor lacks the
  field along the tangent that the turns of a wound conductor add where the frame
  twists, and that the second order of `winding_pack_magnetic_field` does not hold for
  the function: with `b t` a field left out along the tangent `t` of the coil, and `B`
  the field that the function has, the field strength changes by `b t . B / |B|` to
  first order in `b`, with either sign, because `B` has a component along `t`, that of
  the field of the other coils and that which the coil's own field has where its centre
  line does not lie in a plane. It points to section 19.4 of `docs/validation.md` for
  the measurement and repeats none of its figures. Nothing of what the function
  computes is changed. The last paragraph of section 19.4 said that the docstring takes
  the second order over and that the correction was for the maintainer to decide: it now
  says that this was so when the measurement was made, and what was decided, and no
  longer that the second order is so for a coil alone. The docstring of
  `winding_pack_magnetic_field` is left as it is.
- Added 2026-12-11, in the review of issue 83, for the maintainer to decide: what
  replaces the last column of section 19.4 of `docs/validation.md` and the `f² / 2` of
  its sections 5.2 and 19.4, and whether the docstrings of `winding_pack_magnetic_field`
  and `winding_pack_peak_field` are to be corrected. Sections 5.2 and 19.4 take the
  model of a coil in its own conductor to have no field along the tangent, so that a
  coil alone would be off by `f² / 2` and a coil of a set by what the whole tangential
  field of the bundle changes, and issue 83 repeats both. Reported only, from scratch
  scripts that are not in the repository, on the four coils that the run of 9e kept, at
  the places of section 19.4. The field of `winding_pack_magnetic_field` has
  -9.4e-3, -7.9e-3, -6.4e-3 and -3.0e-3 T along the tangent there, all of it from its
  regularized field, where the bundle has -2.29e-2, -1.82e-2, -1.50e-2 and -7.5e-3 T.
  With the difference of the two as what `winding_pack_set_peak_field` leaves out, its
  peak field is too low by 5.1e-4, 1.9e-4 and 8.1e-5 of itself on the first three coils
  and too high by 5.8e-5 on the fourth, where section 19.4 has 7.6e-4, 2.7e-4, 9.4e-5
  and 1.1e-4: the signs stand, and so does "below a part in a thousand". For each coil
  alone, the term of first order in the field left out is larger than that of second
  order, 1.9e-4 against 1.4e-4 of the field strength on the first coil, and the change
  is 3.3e-4 where `f² / 2` is 4.0e-4. A bundle whose frame is turned so that it does not
  twist at the cross-section keeps -1.93e-2, -1.48e-2, -1.24e-2 and -6.1e-3 T along the
  tangent at those places: the twist gives 16% to 19% of the tangential field of the
  bundle there, and the model has about half of the rest. `validation/stage_two_coils.py
  tangential` takes out the whole tangential component of the bundle. The docstring of
  `winding_pack_peak_field` has the sentence that issue 83 corrected in that of
  `winding_pack_set_peak_field`, for a coil that is given the field of other coils. The
  docstring of `winding_pack_set_peak_field` says only what holds whichever of these is
  taken out, and nothing else of the repository is changed.
- Added 2026-12-11, with the pull request of issue 82, before any of its comparisons was
  run: how the second derivatives of the minimized quantity are taken along fewer
  variables at once, which the maintainer decided at pull request 81. Beyond 32
  variables `optimize` takes them along 8 variables at a time, where it took them along
  32, with the one number, `_DIRECTION_BATCH`, that it now has for the minimized
  quantity and for each constraint. 8 and 32 are the two numbers that were measured on
  9e's problem, and a smaller one would not lower the largest footprint there by more
  than 0.2 GB, most of which the process reaches before the first evaluation. The bar is
  that of pull request 79 with its tolerances as they are, written into section 13.6 of
  `docs/validation.md` first. The plan that the maintainer approved adds two things to
  it. The comparison of pull request 79, which makes both packages take every second
  derivative forward over reverse, reaches this change in 99 of the 2,430 calls of the
  batteries only, 83 of them with another width: `jax.lax.map` makes one pass over all
  the directions when they are fewer than a batch, so that 8 at a time and 32 at a time
  are the same computation below 8 variables. A second comparison, `split:23b989f`,
  therefore replaces the numbers by an eighth of them in the two copies, 4 and 1 for the
  minimized quantity and 1 for the constraints of both, and is under the bar although
  these are not the numbers of the library. And the two sets of second derivatives of
  9e's flux at the start of its problem are compared, each entry within 1e-12 of the
  largest, which takes one evaluation along 32 variables at a time: 18 to 24 minutes and
  26 GB. `validation/stage_two_optimization.py cost` is run after the change, with
  nothing else running on the machine, and `optimize` is not run again on 9e's problem:
  whether it is, with more steps of the refinement, is for the maintainer to say.
  - Pointer added 2026-12-12, with issue 86: the reason given here for the number 8
    holds for a process that evaluates the second derivatives of the flux and nothing
    else, and not for an expansion of the refinement. The entry "Added 2026-12-11, with
    the same pull request, from its review", below, corrects it, and "Decided
    2026-12-12, by the maintainer, at pull request 87" settles the number.
- Added 2026-12-11, with the same pull request and before its comparisons were run:
  what the batteries can show of this change, which two readers of the bar found before
  it was committed. Most of the problems of the batteries have a quadratic form for
  their minimized quantity, 1,730 of the 2,430 calls, the 99 of 8 variables or more
  among them. The second derivatives of a quadratic form are a few products and one
  sum of the same factors whichever directions are taken together, so that the two
  packages are expected to hand their refinements the same numbers there. Only the 300
  calls of `optimizer_stress.py convex` and `nonconvex` have second derivatives that
  are sums of several terms. The two comparisons of the batteries are therefore mostly
  consistency checks, which section 13.6 says row by row, and each line of them now
  keeps whether the two packages hand their refinements the same second derivatives
  bit for bit. The evidence on the change is in the three runs of the coils, of 60, 63
  and 128 variables, and in the two matrices of 9e's flux. The plan is carried out as
  approved all the same, and the comparison at an eighth stays under the bar.
- Added 2026-12-11, with the same pull request: what its comparisons and its
  measurements found, after the commit that holds the bar (`8e9df47`). The bar is met.
  In the three comparisons of the batteries, 2,430 calls each, every decision is the
  same and every result is the same in every number. In the three runs of the coils
  every decision is the same: the runs of 63 and of 128 variables are the same in every
  number, and the run of 60 ends at a point that differs by at most 7.0e-15 of the
  distance between the limits of a coordinate. The two sets of second derivatives of
  9e's flux at the start of its problem, taken along 32 and along 8 variables at a
  time, are the same in every entry. `validation/stage_two_optimization.py cost`, run
  with nothing else started on the machine, gives 23.9 s to 27.8 s for one evaluation
  of the second derivatives of the flux where the library had 1,085 s to 1,180 s, 44.7 s
  for one expansion of the refinement where it had 1,196 s, and a largest footprint of
  10.3 GB where it had 26.1 GB. The 10.3 GB are those of an expansion, which takes the
  second derivatives of the constraints after those of the flux: through the
  evaluations of the flux by themselves the footprint stays at the 7.9 GB that the
  process reaches at its start. What the result is worth is limited, and section 13.6
  says how. In every call of the batteries, at 128 variables and on 9e's flux the two
  packages hand the refinement the same second derivatives bit for bit, so that those
  cases show that the two ways agree there and nothing of what a difference does. The
  two ways differ in the runs of 60 and of 63 variables alone, by 1.4e-16 of the
  largest second derivative, and only the first of the two takes a step. `optimize` was
  not run again on 9e's problem. A step of its refinement is now 45 s and the trial of
  its moves, where it was 20 minutes, so that the bound of 5 steps of the run of
  section 19.2 is no longer needed for the time: whether the run is made again with
  more steps is for the maintainer to say, and issue 84 waits for that run.
- Added 2026-12-11, with the same pull request, from its review, for the maintainer to
  decide: whether the number is to be 8. The reason recorded above for it, that a
  smaller number would not lower the largest footprint by more than 0.2 GB, holds for a
  process that evaluates the second derivatives of the flux and nothing else, and not
  for an expansion of the refinement, which takes those of the constraints after them.
  The reviewer of the physics found it and measured it, and the measurement was made
  again: reported only, from scratch scripts that are not in the repository, one run of
  `cost` each on 9e's problem. With 8 for the minimized quantity and for each
  constraint, as the library has them, an expansion took 44.6 s and the largest
  footprint was 10.0 GB. With 4 for the minimized quantity and 8 for the constraints
  it took 37.5 s and 7.9 GB, with 4 for both 39.4 s and 7.9 GB, and with 2 for both
  40.7 s and 7.9 GB. The 7.9 GB are what the process reaches at its start, whatever
  the number. The library is as the approved plan has it. Another number is a change
  of the library beyond 32 variables, and would be held to the bar of section 13.6
  anew. Section 19.2 of `docs/validation.md` has the table.
- Decided 2026-12-12, by the maintainer, at pull request 87: what the pull request of
  issue 82 recorded is accepted as it stands, with 8 variables at a time for the
  minimized quantity and for each constraint. No pull request is made for 4, which
  saves memory and not time: its figures are added to issue 80
  (<https://github.com/SoldierSacha/BForge/issues/80>), where the 7.9 GB that the
  process holds at its start is the larger target. A pointer from the text written
  before the runs to its correction goes to issue 86
  (<https://github.com/SoldierSacha/BForge/issues/86>). The first report of the pull
  request had also listed older figures of the swap in use, in sections 13.6 and 19.2
  of `docs/validation.md`, as about 5% low. Checked afterwards against the harness of
  issue 78 and the readings that are kept, they are in units of 1e9 bytes as they
  stand, and nothing of them is to be changed.
- Added 2026-12-12, with issue 74: the three test files that the entry of 2026-12-09 on
  the review of pull request 9d left to a pull request of their own,
  `tests/test_inductance.py`, `tests/test_coil_force.py` and `tests/test_coil_set.py`,
  now credit the closed form of the mutual inductance of two coaxial circles as
  `tests/test_coils.py` does: it is the double integral of Art. 701 of the first edition
  of Maxwell's Treatise, times `mu_0 / (4 pi)` for SI units, written in complete elliptic
  integrals, and the closed form that this edition prints beside the integral is another.
  The problem of Jackson is no longer named there: the book is not among the saved
  sources, and the problem was not opened. A comment of `tests/test_inductance.py` that
  called the closed form Maxwell's formula names the function of the tests that has it.
  The file of SIMSOPT 1.11.1 that the docstring of `symmetric_coil_set` cites for the
  order of the coils, `src/simsopt/field/coil.py`, is saved as `simsopt_2026_coil.py`
  and has its row in `validation/papers.md`. It has the loops, over the field periods
  `k`, then over the flip `f`, then over the coils `i`, which give the index
  `2 C k + C f + i` of the docstring, and the sign of the currents. What a flipped coil
  is, it leaves to the class `RotatedCurve` of `src/simsopt/geo/curve.py`, which the
  docstring does not name: the coil turned about the `z` axis and then
  `diag(1, -1, -1)`, the half turn about the `x` axis after the turn, as the docstring
  has it. The physics review of the pull request found that, and the file is saved as
  `simsopt_2026_curve.py` in the same row. With three field periods or more a half turn
  before the turn gives other coils, and the comparison with SIMSOPT that is committed,
  section 14.2 of `docs/validation.md`, has two, where it gives the same. Reported only,
  from scripts that are not in the repository, which the review wrote and which were run
  again: `coils_via_symmetries` of SIMSOPT 1.11.1 and `symmetric_coil_set` give the same
  coils within 7e-16 of the largest coordinate, and the same currents, for random coils
  with 1, 2, 3 and 5 field periods. No number of the code or of the tests changes, and
  nothing of `src/` is changed.
- Decided 2026-12-12, by the maintainer, at pull request 88: the two things that the
  review of the pull request of issue 74 left for the maintainer are answered. The
  sentence of section 6.2 of `docs/validation.md` stays reworded in that pull request,
  although the review reported it outside the change. And a comparison of the order of
  the coils of `symmetric_coil_set` with SIMSOPT at three field periods, committed as
  that of section 14.2 is, is issue 89
  (<https://github.com/SoldierSacha/BForge/issues/89>), to be taken after issue 34.
- Added 2026-12-12, with issue 65: a digit of the reader of coils files is one of the
  ten of Fortran, 0 to 9 (J3/18-007r1, section 6.1.3). Its three patterns had the class
  of digits of Python, which holds the digits of every script, and `float` and `int` of
  Python take those digits too. The line `１.５ 2 5 3`, in full-width digits, was read as
  the point (1.5, 2, 5) m with 3 A, and `periods ３` as three field periods, where issue
  65 reports that the statements of STELLOPT, compiled by
  `validation/stellopt_coils_reader.py` with GNU Fortran 15.2.0, read no number. A
  coordinate or a current written with such a digit is now no decimal number, and a
  number of field periods written with one is no whole number: the reader raises
  `ValueError` for both, as the entry of 2026-12-07 has it for a file on which STELLOPT
  goes on without what it needs. Reported only, from the program that the script
  compiles, run for this pull request on files that are not in the repository: for the
  first line it prints a point of zeros with a current of zero, and for the second a
  number of field periods that the file does not have, which is what variables that the
  statements did not set held.
- Added 2026-12-12, with issue 65: two forms with such a digit are read, where the issue
  asked that each case be a refused file. A fifth field written with one is no whole
  number, so that its line is a point, as any line whose fifth field is no whole number.
  And the count before an asterisk is an unsigned integer constant (J3/18-007r1, section
  13.10.2), so that a field which begins with such a digit and an asterisk is no repeat
  count: it was refused as one, and it is now the name, or the first field of the first
  line, that it is for Fortran. The maintainer decided on 2026-12-12, at the approval of
  the plan, that the reader reads these as the standard says, and that a tenth text of
  section 15.2 of `docs/validation.md`, `digits_of_another_script`, holds it to the
  compiled statements of STELLOPT. The script of that section writes and reads UTF-8
  for it, where it took ASCII. The expected values were written into that section from
  the standard before the program was run on the text, and the program printed them:
  two field periods, and one coil of three points with 5 A, the group 7 and the name as
  the file has it. Reported only, from the same program on a file that is not in the
  repository: with a full-width digit for the group number of the line that would end
  a coil, no coil ends, and the four lines are points of no coil, for which the reader
  raises `ValueError`.
- Added 2026-12-12, with issue 65: a first line whose first field begins with a quote
  raises `ValueError`. Fortran reads a value of characters that begins with a quote up
  to the quote that closes it, with the blanks, the commas and the slashes between them
  (J3/18-007r1, section 13.10.3.1), where the reader splits a line at its blanks and its
  commas. Of the first line `'periods 5 ' 7` the reader made five field periods, and
  issue 65 reports seven from the compiled statements, which the program gave again for
  this pull request, reported only. A name in quotes was refused on
  the line that ends a coil, and a first field in quotes was not. The maintainer decided
  on 2026-12-12, at the approval of the plan, that any first field that begins with a
  quote is refused, `"periods" 3` too, of which the reader made three, as the same
  section has Fortran read it and as the program printed.
- Added 2026-12-12, with issue 65: the error for a slash before the group number or the
  name said that Fortran "keeps those of an earlier line". It says, as the docstrings
  and the entry of 2026-12-07 do, that Fortran leaves its variables as they were, which
  need not be the values of an earlier line. No other message or docstring of `src/`
  had the earlier wording.
- Added 2026-12-12, with issue 65: the five files of STELLOPT that the planning of pull
  request 9 saved without a row have their rows in `validation/papers.md`, each written
  from the file. Each saved copy has the git blob hash of its path at the commit
  `8f292717e0eb54c5f9c605bbf797b5e5dd8de141` on GitHub, read again on 2026-12-12. No
  code and no document of the repository cites any of the five. The row of the document
  of Fortran names section 6.1.3 with the sections that were read before.
- Added 2026-12-12, in the review of the pull request of issue 65: three things were
  corrected, and nothing that the reader does changes. No test had a first line whose
  quote follows a blank, so that a check of the line in the place of its first field
  passed every test: the first line ` 'periods 5 ' 7` is now a refused file of the tests.
  Section 15.2 of `docs/validation.md` still said that `FORMS` has nine texts. And the
  row of `write_mgrid.f` in `validation/papers.md` said that `compute_bfield` calls
  `bfield` at each point of the grid, which holds without stellarator symmetry alone:
  it says that the routine fills the grid from `bfield`.
- Answered 2026-12-12, on the maintainer's behalf, at the pull request of issue 65. The
  maintainer was away and had asked that what the pull requests of that night leave for
  the maintainer be answered for them: this answer is not the maintainer's, and it waits
  to be confirmed. What the review found outside the change is issue 90
  (<https://github.com/SoldierSacha/BForge/issues/90>), left to a pull request of its
  own as issue 65 was: the reader takes a whole number that a default integer of Fortran
  does not hold, for the field periods and for the group, and it returns a name of more
  than 100 characters whole, where the compiled statements of STELLOPT read no number
  and keep 100 characters.
- Answered 2026-12-12, on the maintainer's behalf: the plan of issue 50 is approved.
  The maintainer was away and had asked that the plans and the questions of that night
  be answered for them: this answer is not the maintainer's, and it waits to be
  confirmed. The plan: with fewer than two places on a side, `_surface_fractions` of
  `bforge.winding_pack` gives the four corners of a cross-section, each once, in one
  sense around it, where it gave one corner twice and one never. For two places and
  more the places and their order are as they were: of the lines that make them, one
  changed, in which the number of places on a side was the larger of the value and 1 and
  is the value. The issue proposes to run along the four sides in one sense for every
  number of places, which gives the same places from 2 upwards in another order. That
  was not taken: a smooth minimum sums over the places in their order, so that a
  clearance from 2 upwards could change in its last digits, and with the order kept
  every result from 2 upwards is the same number as before.
- Added 2026-12-12, with issue 50: what the change does to results. With fewer than two
  places on a side, `winding_pack_peak_field`, `winding_pack_set_peak_field`,
  `winding_pack_set_coil_clearance` and `stellarator_coils`, for the peak field of its
  coils and for the clearance between them, sample the four corners. Section 12.7 of
  `docs/validation.md` has the cases: a clearance that was 16% too large is the closed
  form within 1e-4, and a peak field that was too low at every cross-section, by up to
  6.0%, which the issue had not measured, equals the result with two places a side. The
  docstrings of the four functions said that a value below 2 takes one corner of each
  side, and say that it takes the four corners, each once.
- Added 2026-12-12, with issue 50: two printed figures of the tests of the clearances,
  9.64e-3 m and 1.145e-2 m, are asserted to half a unit of their last digit, 5e-4 and
  4e-4 of themselves, where 1e-3 let 1.146e-2 m pass, the figure that section 12.4 of
  `docs/validation.md` records as corrected.
- Added 2026-12-12, in the review of the pull request of issue 50: three statements were
  corrected, and no code, no assertion and no tolerance changes. The peak field before
  the change was said to be 6.0% too low at every cross-section. It was too low at every
  cross-section, by 0.4% to 6.0% for the coil of the tests and by 1.0% to 6.0% for their
  set of two coils: 6.0% is the largest shortfall. The lines for two places and more
  were said to be untouched, where one of them changed without changing what it gives
  from 2 upwards. And a comment of `tests/test_winding_pack.py` still said that a count
  below 2 samples a corner of each side.
- Answered 2026-12-12, on the maintainer's behalf, at the pull request of issue 50. The
  maintainer was away and had asked that what the pull requests of that night leave for
  the maintainer be answered for them: these answers are not the maintainer's, and they
  wait to be confirmed. The comment above was reported as outside the change and is
  corrected in it, because it has the wording that the change replaced in the four
  docstrings. Two other things that the review reported outside the change are left as
  they are, without an issue. Docstrings write the number of places of a cross-section
  as `4 S`, which holds for one place a side and more, and the entry of
  `side_point_count` says what a value below 2 gives. And from two places a side a
  corner is a place of two sides, so that a smooth minimum or maximum is offset by
  `l ln 2` more than with one place: that is inside the bound `l ln K` of the
  docstrings and older than this change.
- Answered 2026-12-12, on the maintainer's behalf, with issue 70. The maintainer was
  away and had asked that the questions of that night be answered for them: this answer
  is not the maintainer's, and it waits to be confirmed. The issue left open whether
  `relative_squared_flux` and `curve_set_deviation_sensitivity` are to tell a field that
  has cancelled from a small field, or whether their docstrings are to say what they
  give. The docstrings say it, and no threshold is added. `relative_squared_flux` is
  given the summed field and not its sources, its result does not change with the size
  of the field, and the rules of the project ask for a right result for any input down
  to 1e-30: a threshold on the field that it sees would break one or the other.
  `curve_set_deviation_sensitivity` has the coils, and could compare the field with the
  sum of the magnitudes of what it adds. That needs a multiple of rounding, which issue
  77 shows to be a typical figure and no bound where the optimizer has one, and it would
  only move the edge of a region in which the result loses its digits one by one as the
  fields cancel: the result is as large as the inverse square of what is left of the
  field.
- Added 2026-12-12, with issue 70: the docstring of `relative_squared_flux` says that a
  field which is exactly zero at a point gives `nan`, that a field which is what
  rounding leaves of sources that cancel gives the relative flux of that rounding, and
  that its second derivatives with respect to the field grow as the inverse square of
  the field strength. That of `curve_set_deviation_sensitivity` says that coils whose
  fields cancel at a point of the boundary give `nan` or a number of any size. Section
  17.4 of `docs/validation.md` has the case of the issue, run again and reported only.
  Nothing that either function computes is changed.
- Added 2026-12-15, in the review of the pull request of issue 70: sentences were
  corrected, and no code and no test. The docstring of `relative_squared_flux` says that
  what rounding leaves can also be exactly zero, which gives `nan`. Section 17.4 of
  `docs/validation.md` laid a number of the issue that was not reproduced to another
  commit, and has two more rows that show the sign. And the answer above gave two more
  reasons, which are deleted: a cost that the check would not have, and a statement on
  useful coil sets that has no source. The review also derived a closed form for two
  coils on one centre line with the currents `I` and `-(1 - e) I`: the sensitivity is that
  of one coil times `(1 + (1 - e)^2) / e^2`, which the function gives within 5e-16 at
  `e = 0.1` and within 2e-8 at `e = 1e-8`, reported only.
- Decided 2026-12-12, by the maintainer, for issue 86
  (<https://github.com/SoldierSacha/BForge/issues/86>), before anything was changed: the
  six choices that the entry of 2026-12-11 on the review of issue 83 left, each as the
  session that took the issue up proposed it.
  1. The last column of the table of section 19.4 of `docs/validation.md` stays, as the
     third number that the section fixed before its run, and is said to be the change
     without the whole tangential field of the bundle and not the error of
     `winding_pack_set_peak_field`. A second table has the tangential field of the
     bundle, of the library's own field and of the bundle with no twist at the
     cross-section, and what the difference of the first two changes of the peak field.
     "Too low by 7.6e-4" becomes too low by 5.1e-4.
  2. `(f² - g²) / 2` replaces `f² / 2` for a coil alone, with `g` the tangential
     fraction of the field of the model, and the measured change stands beside it. The
     coil of section 5.2 is measured in the same way, by a script of its own.
  3. The docstring of `winding_pack_magnetic_field` states the rule once. Of its four
     terms the regularized field alone has a component along the tangent, where the
     centre line does not lie in a plane. A field `b t` left out along the tangent
     changes the field strength by `b t . B / |B|` to first order in `b`, with either
     sign, and where the centre line lies in a plane the change is `b² / (2 |B|)`.
  4. The docstring of `winding_pack_peak_field` points to that of
     `winding_pack_magnetic_field`, and says that `magnetic_field` has a component
     along the tangent also where the centre line lies in a plane. That of
     `winding_pack_set_peak_field` no longer says that what is said there does not hold
     for it.
  5. The bound `f < 0.01` of
     `test_field_along_a_twisting_coil_is_small_where_the_field_peaks` stays and its
     comment is corrected. The test also asserts `g < 0.01`, a bound set after `g` had
     been measured, as that on `f` was, so that it holds `(f² - g²) / 2` within 5e-5
     either way.
  6. The summary at the top of `docs/validation.md` names the bundle where it named the
     winding, and has the corrected cost.

  And how a later correction is pointed to from text that is not rewritten, which the
  entry of 2026-12-12 on pull request 87 left to this issue: by added lines alone.
  Below a paragraph that was written before a run, a paragraph is added that opens with
  its date. Below an entry of this file, an indented line is added that opens "Pointer
  added" with its date and names the later entries. No line of this file was changed or
  removed with issue 86. The reason given for the number 8 before the runs of pull
  request 87 has such a pointer in section 13.6 of `docs/validation.md` and under the
  entry of 2026-12-11 here.
- Added 2026-12-12, with issue 86: what was corrected, with nothing of what a function
  computes changed. `validation/stage_two_coils.py tangential` now also prints the
  tangential field of the library's own field, what the difference of the two changes of
  the peak field and of the field of the coil alone, the bundle with its frame turned so
  that it does not twist at the cross-section, and one filament on the centre line. Run
  on the coils that 9e's run kept, it gives what the entry of 2026-12-11 on the review
  of issue 83 reported from scratch scripts. Where the field of each coil peaks the
  bundle has -2.29e-2, -1.82e-2, -1.50e-2 and -7.53e-3 T along the tangent and the
  library's own field -9.41e-3, -7.92e-3, -6.40e-3 and -3.03e-3 T, and the peak field of
  `winding_pack_set_peak_field` is too low by 5.07e-4, 1.89e-4 and 8.12e-5 of itself on
  the first three coils and too high by 5.75e-5 on the fourth, which that entry gave to
  two digits. The twist gives 0.154 to 0.186 of the tangential field of the bundle
  there, and 0.156 to 0.189 with 32 by 32 filaments. A new script,
  `validation/winding_pack_tangential.py`, measures the coil of section 5.2 in the same
  way. Where the field of that coil peaks the model is too low by 2.0e-7 of the field
  strength, and on any cross-section by 6.8e-6 at the most, where section 5.2 and the
  entry of 2026-11-27 on the model of pull request 3 had 3e-7 and 2.4e-5. On four of its
  64 cross-sections it is too high, by 2.6e-7 at the most. Sections 5.2 and 19.4 are
  rewritten from what the two scripts print, as consistency checks whose results were
  known before, and the part of section 19.4 that was committed before its run is as it
  was. Three things outside the list of the issue were corrected with the maintainer's
  approval. The entries of 2026-11-27 and of 2026-12-11 that state 2.4e-5 and 7.6e-4
  have pointers. The comment of
  `test_divergence_vanishes_to_first_order_in_the_curvature` said that the model has no
  field along the tangent: at the point of that test it has -1.0e-2 T, whose derivative
  along the coil is 1.6e-3 T/m where the smallest term that the test bounds is 8.0e-2
  T/m, reported only, from a scratch script, so that the test stands as it is. And
  section 5.2 no longer says that `f` grows with the rate at which the frame twists
  times the size of the pack.
- Added 2026-12-12, in the review of issue 86: four things were corrected, none of them
  in what a function computes. The script of section 19.4 measured the rate at which a
  frame turns about the tangent with the turn of each step taken against the frame at
  the start of the step, which is of first order in the step. It gave 1.65, 1.55, 1.18
  and 0.69 rad/m at the four cross-sections, where the rate is 1.64, 1.53, 1.17 and 0.67
  rad/m, and it left 0.015 to 0.017 rad/m in the frame that was to have no twist there.
  The turn is now taken against the mean of the frames at the two ends of a step. The
  share of the twist with 16 by 16 filaments was 0.155 to 0.189 and is 0.154 to 0.186,
  and the bundle of the fourth coil with no twist has -6.13e-3 T along the tangent where
  it had -6.11e-3 T. The bundle of the script of section 5.2 had 512 segments, with
  which the change of the field strength was not converged: 6.7e-6 at point 44 and
  6.9e-6 at the most, where 4096 segments give 6.6e-6 and 6.8e-6. Both scripts now print
  what another number of segments changes. No test told the model from one whose field
  has no component along the tangent: with that component taken out of the regularized
  field where the field in the conductor is put together, all 187 tests of
  `tests/test_winding_pack.py` and `tests/test_coil_set.py` passed. Two tests are added.
  The field along the tangent is that of SIMSOPT's regularized field at four places of
  each of eight cross-sections, at the tolerance of section 5.1 of `docs/validation.md`,
  and it vanishes on a coil in a plane. And the docstring of
  `winding_pack_magnetic_field` writes `β` for the field that is left out, where the
  choice as approved has `b`, which is a side of the cross-section in that docstring.
- Decided 2026-12-15, by the maintainer, at pull request 92: the four things that the
  review of the pull request of issue 86 reported outside the commits of its rounds are
  accepted as they stand. The docstring of `winding_pack_magnetic_field` says that the
  winding adds a field along the tangent of the order of `mu_0 I` times the rate of the
  twist. That is its size on the axis of the winding pack, and not where the field
  peaks. The sentence stays in that pull request, and is issue 94
  (<https://github.com/SoldierSacha/BForge/issues/94>), which issue 39 lists. The three
  others have no issue. The strength of the whole field of a bundle at a place of its
  surface moves by 1.0e-3 of itself from 16 by 16 to 32 by 32 filaments, in what
  `validation/stage_two_coils.py tangential` prints, and the review found no figure of
  the pull request that depends on it. The 2.0e-7 of section 5.2 of
  `docs/validation.md`, at point 3, is 2.02e-7 with 16 filaments a side and 2.08e-7 with
  64, which is within what that section gives for doubling them. And the `f` of 0.0069
  and the `f^2 / 2` of 2.4e-5 of that section, at point 44, are on a rounding boundary:
  the largest `f` is 6.862e-3 with 16 filaments a side and 6.848e-3 with 64.
- Added 2026-12-15, with issue 37: the sources that `src/` and `tests/` cited without a
  saved copy are saved, and `validation/papers.md` lists them. The maintainer saved
  eleven: the report of Kraft, the books of Nocedal and Wright, of Jackson, of Griffiths,
  of Press et al. and of do Carmo, chapter 23 of Lawson and Hanson, the Bulletin of Rosa
  and Grover in its printing of 1912, and the papers of Fritsch and Butland, of Hegna et
  al. and of Slack, Kerns and Miller. Four source files of SIMSOPT 1.11.1 and one of
  cfspopcon 9.0.2 are copied from the installed packages, four equations of the DLMF are
  fetched, and the clone of PROCESS at its commit has a row for the files that are cited.
  Every equation, theorem, section, table and page that is cited of them was read in its
  source by four readers, one for each group of sources, and the rows say where each is.
  Fifteen files and folders that were saved on 2026-12-05 without a row have one, and
  nothing in the repository cites them.
- Added 2026-12-15, with issue 37: what the reading corrected. No number of the code or of
  the tests changes.
  - `winding_pack_peak_field` cited section 1.8 of Jackson for the statement that a
    harmonic function has no maximum inside its domain. That section is Green's theorem,
    and the statement was not found in the book. Section 3.1.4 of Griffiths has it, and
    the docstring cites that.
  - The entry of Kraft's report in `optimize` had the institution, the institute and the
    place of the reference of SciPy. The title page prints the Deutsche Forschungs- und
    Versuchsanstalt für Luft- und Raumfahrt, its Institut für Dynamik der Flugsysteme and
    Oberpfaffenhofen. `optimize` also called SLSQP "sequential least-squares quadratic
    programming", which is neither the name that SciPy gives it nor a name of the report.
  - `surface_position` cited the file of the class `SurfaceRZFourier` for the range
    `"half period"` of the grid, which `src/simsopt/geo/surface.py` defines.
  - `_second_order_reach` listed Eq. (15.36) of Nocedal and Wright without a mark in its
    text.
  - A comment of `tests/test_plant_validation.py` named a function `calculate` of PROCESS,
    which has none of that name: the cable space is in `calculate_winding_pack_geometry`.
    The docstring of the grid of `tests/test_magnets.py` called 0.05 to 15 T at 4.2 to
    72 K the range that PROCESS gives its fit of REBCO, which is up to 15 T below 65 K and
    up to 11.5 T from there on, as section 8.4 of `docs/validation.md` has it.
  - The docstring of Rosa's term B in `tests/test_inductance.py` credited Table VIII of
    Rosa and Grover with the weight `n - m`. The heading of the table prints the weight
    `m`, with which the sum is 0.1051 for three turns, and the values of the table up to
    15 turns are those of `n - m`: 0.1663.
  - The citations of do Carmo and of Slack, Kerns and Miller name the edition and the
    theorem, and the table.
  - The row of Maxwell's Treatise names Art. 706 and the examples of Art. 692 that the
    tests cite, and the row of the copy of 1916 of Rosa and Grover, which was read online,
    points to the printing of 1912 that is saved.
- Added 2026-12-15, with issue 37: found in the reading and left as it is. Section 5.16 of
  Jackson states the force as the derivative of the energy at fixed currents, Eq. (5.151),
  for a body in the field of fixed currents, and the statement for two circuits is its
  problem 5.33. Algorithm 16.3 of Nocedal and Wright is for a convex quadratic program:
  the moves along negative curvature and the release of members in every combination,
  which the docstrings of the refinement describe beside its mark, are the library's own.
  Theorem 12.1 assumes that the gradients of the active constraints are independent, and
  the ranges of the multipliers use its conditions where they are not. The book says on
  the same page that many multipliers may then satisfy them, and the library starts from
  multipliers that it has checked. Kraft prints the step of Problem LDP without the minus sign
  of Lawson and Hanson, whom the library follows. Fritsch and Butland credit the formula
  of the derivative to Brodlie, and the rule at the two ends is that of SciPy. The saved
  Bulletin of Rosa and Grover prints no number of a Scientific Paper, which the row of
  the copy of 1916 has. And Jackson's problem 5.34, which three tests cited until issue
  74, has two loops of one radius, an integral of Bessel functions and two series: it
  does not give the closed form in elliptic integrals.
- Added 2026-12-15, with issue 34: the fit of REBCO above 20 T is compared with slide 5
  of the talk of SuperPower at MT-21, section 8.5 of `docs/validation.md`. The case and
  the tolerance were committed before any point was read. The scale of each series is
  taken from the measurements of the thesis and not from the function: a first draft
  took one factor from the function, and a critic showed from the thesis alone that this
  would have decided most of the result. At 4.2 K the fit is within the tolerance up to
  31 T, and within 4% of the slide by the scale that was fixed. By the two other scales
  that the slide allows it is 10% to 15% below it and 6% to 12% above it. At 50 K it is
  too high, by 17% at 22 T and 45% at 33 T, beyond the tolerance of a factor of 1.16:
  26% to 45% from 24 T on, where the review of pull request 6 had read 24% to 42%. At
  14, 22 and 33 K the slide ends at 15 T and shows nothing. The points at 50 K above 20
  T are drawn under the legend of the slide and cannot be seen on it.
- Answered 2026-12-15, on the maintainer's behalf, with issue 34, which leaves the
  choice to the maintainer if the fit is high. The maintainer was away and had asked
  that such questions be answered for them: this answer is not the maintainer's, and it
  waits to be confirmed. The constants of `rebco_critical_current_density` stay those
  that the thesis prints, and the docstrings of the two functions say how far the fit is
  off. A correction would be a fit of this library to seven points of one series, which
  its own source covers with a legend and for which it names no sample and no
  uncertainty. At 4.2 K, the one other temperature with points above 20 T, the fit is
  within the tolerance, and the side of its error depends on the scale of the slide.
  Between the two temperatures, where the coils of Stellaris are, there is nothing to
  fit to. The error at 50 K is on the unsafe side and is 0.7 K to 1.4 K of margin, which
  a design at that temperature and above 20 T has to allow for.
- Added 2026-12-15, in the review of the pull request of issue 34: the reviewer read the
  points of the slide from the page's own drawing operators and confirmed every number.
  What changed is how the result at 4.2 K is stated. The factor that brings the slide to
  the thesis rises with the field there, so that "within 4%" holds for its median alone:
  the docstrings and section 8.5 of `docs/validation.md` now name the other scales
  beside it. A first correction called the error at 4.2 K small or on the safe side,
  which left out the scale of the first branch. The verdict by the rule that was fixed
  stands. A second source that could settle the level at 4.2 K, page 7 of the talk of
  Hazelton of 2011, is issue 97 (<https://github.com/SoldierSacha/BForge/issues/97>),
  opened on the maintainer's behalf.
- Added 2026-12-15, with issue 89: the order of the coils of `symmetric_coil_set` is
  compared with `coils_via_symmetries` of SIMSOPT 1.11.1 at three and at five field
  periods, section 14.4 of `docs/validation.md`, by a script that is committed and with a
  test. They agree. It is a consistency check, since the result was known from the review
  of pull request 88. The entry of 2026-12-12 on issue 74 says that with three field
  periods or more a half turn before the turn "gives other coils". It gives the same set
  of coils in another order, so that the field of the whole set is the same and the coil
  at an index is not.
- Decided 2026-12-15, by the maintainer: the four answers of 2026-12-12 that were given
  on the maintainer's behalf, and that waited to be confirmed, are confirmed, and are
  the maintainer's. At the pull request of issue 65: what the review found outside the
  change is issue 90, left to a pull request of its own. The approval of the plan of
  issue 50: with fewer than two places on a side `_surface_fractions` gives the four
  corners, each once, and the places and their order from 2 upwards are kept as they
  were. At the pull request of issue 50: the comment of `tests/test_winding_pack.py` is
  corrected in that pull request, and the `4 S` of the docstrings and the offset of
  `l ln 2` of a smooth minimum or maximum are left as they are, without an issue. And
  with issue 70: the docstrings of `relative_squared_flux` and
  `curve_set_deviation_sensitivity` say what they give for a field that has cancelled,
  and no threshold is added.
- Decided 2026-12-15, by the maintainer: the answer of 2026-12-15 that was given on the
  maintainer's behalf with issue 34, and that waited to be confirmed, is confirmed, and
  is the maintainer's. The constants of `rebco_critical_current_density` stay those that
  the thesis prints, and the docstrings of that function and of
  `rebco_temperature_margin` say how far the fit is off. The opening of issue 97, on the
  maintainer's behalf, is confirmed with it.
- Added 2026-12-15, with issue 90: a whole number of the reader of coils files is one that
  a default integer of Fortran holds, from -2147483648 to 2147483647. The reader took one
  of any size. The statements of STELLOPT read the number of field periods and the number
  of a group into default integers, and the standard leaves their range to the compiler
  (J3/18-007r1, section 7.4.3.1), so that the range is that of the compiler of section 15.2
  of `docs/validation.md`, and the docstring says so. `periods 2147483648` now raises
  `ValueError`, as a file on which STELLOPT goes on without what it needs. A line whose
  fifth field is beyond the range is a point, as any line whose fifth field is no whole
  number, so that two coils with such a line between them are read as one, which is what
  the statements read. A number of more than 4300 digits raised the error of Python's own
  conversion, and is now treated the same way. The maintainer approved the plan on
  2026-12-15. An eleventh text of that section, `default_integers`, holds the range to the
  compiled statements, and the tests hold the two gaps that the issue names, a quote after
  a tab on the first line and a line that begins with a tab. Reported only, from the same
  program on files that are not in the repository: for 439 other fields, most of them whole
  numbers near the ends of the range, the reader and the statements agree, each tried as a
  fifth field and as the number of field periods.
- Added 2026-12-15, with issue 90: the name of a coil is returned whole, and the docstring
  of `read_makegrid_coils` says so. The issue left open whether to cut it to the 100
  characters that the statements read. Those 100 are not what STELLOPT keeps: it copies
  them into the name of the group, which has 30 (`read_coils_pass2` of `biotsavart.f`, and
  `bsc_coilcoll` of `bsc_T.f`). A cut could make two names equal. Counted in bytes, as the
  compiler counts the characters of a file in UTF-8, it could also split a character that
  is not ASCII, and without a cut that question does not arise. The names of the two coils
  files of STELLOPT that were read have at most 15 characters.
- Added 2026-12-15, in the review of the pull request of issue 90: two things were
  corrected, and nothing that the reader does changes. No test had the number 0, for the
  field periods or for a group, so that a reader which took it for no number passed every
  test: a test has both. And section 15.2 of `docs/validation.md` said that the
  differences from which STELLOPT finds the group of a coil can overflow for a number near
  the two ends of the range. They can for two numbers that are far apart, and STELLOPT
  stops on the eleventh text for its group 2147483647: the section says that the text shows
  what the statements read, and no more.
- Added 2026-12-15, with issue 94: the docstring of `winding_pack_magnetic_field` gave the
  field that the twist of the winding pack adds along the tangent the order of `mu_0 I`
  times the rate of the twist, without saying where. It now says that the field is
  `mu_0 I / (2 pi)` times the rate on the axis of a straight bar that twists uniformly, and
  that on the surface it can have either sign. The issue asked for "much smaller" at the
  place of the surface where the field peaks. That holds for a straight bar with the
  winding pack of the four coils of section 19.4 of `docs/validation.md`, where it is 14
  times smaller, and not for every winding pack: on the surface of one of 0.4 m by 0.04 m
  it is as large as on the axis. The section has a closed form for a straight bar, derived
  there, and `validation/twisted_bar.py` prints its figures and those of bundles of
  filaments. The docstring of `winding_pack_set_peak_field`, which points to that
  description and gives no size, reads right and stays as it is. Nothing of what a
  function computes is changed.
- Added 2026-12-15, with issue 97: the fit of REBCO at 4.2 K is compared with a second
  slide of SuperPower, page 7 of the talk of Hazelton of 2011, section 8.5 of
  `docs/validation.md`. The case, the tolerance and the rule for the scale were
  committed before a script read the points. The slide has the critical current of 4 mm
  of tape and does not state the thickness of the layer of that tape, so that the
  verdict is open by the thickness: with 1.0 µm the fit is from 4% below to 11% above it
  and within the tolerance, and with 1.1 µm it is from 6% to 22% above it and outside
  the tolerance at 21 T, 23 T and 25 T. By the rule it does not decide which scale
  brings the slide of 2009 to the level of the fit. With both thicknesses it is farthest
  from that of the other series, by which the fit is too low. The two docstrings give
  the range beside those that they had. No number of a function is changed.
- Corrected 2026-12-15, with issue 97: two wordings on the comparison of issue 34. In
  the answer of 2026-12-15, which the maintainer has confirmed, "at 4.2 K the fit is
  within the tolerance" is by the scale that was fixed: by the scale of the slide's
  other series the points at 30 T and 31 T are outside it. Sections 8.4 and 8.5 of
  `docs/validation.md` now say so. And "the three that its source allows", in the
  docstring of `rebco_temperature_margin`, meant the scales that the slide allows, which
  it now says.
- Decided 2026-12-15, by the maintainer, at the approval of the plan of pull request 10:
  the plant keeps models of its own, three of them get another form, and a coil set gives
  them the numbers that they scale from. `optimize_with_corrections` takes those numbers
  again at each optimum until the design stays where it is. The plan asked two questions,
  and its recommended answers were approved, each with an addition.
  1. The corrected force holds for every plant, also for one without a coil set. On
     `helias_5b` the stress is then about 131 MPa where PROCESS prints 145.9 MPa. The
     addition: a script of section 7.3 of `docs/validation.md` keeps evaluating the form of
     PROCESS, so that the section shows it still giving the 145.9 MPa beside the corrected
     value.
  2. A limit on the spacing of neighbouring coils, Eq. (57) of Lion et al. (2021), is a
     model that the plant lacks and not a correction of one it has. It is issue 104
     (<https://github.com/SoldierSacha/BForge/issues/104>), for a pull request of its own,
     and issue 39 links it. The addition: this pull request reports the gap between
     neighbouring winding packs that `stellarator_coils` gives at every optimum of the
     loop, so as to know whether the missing limit affects a result here.
- Added 2026-12-15, the plan of pull request 10 as approved. The forms, the ten quantities
  and the cases are in section 20 of `docs/validation.md`. The names:

  ```python
  # changed
  peak_force_per_length(coil_current, major_radius, winding_pack_width, winding_pack_ratio,
                        reference_coil_current, reference_major_radius,
                        reference_winding_pack_width, reference_winding_pack_ratio,
                        reference_peak_force_per_length, peak_force_slope) -> Array   # N/m
  coil_set_inductance(major_radius, coil_minor_radius, winding_pack_width,
                      winding_pack_ratio, reference_major_radius,
                      reference_coil_minor_radius, reference_winding_pack_width,
                      reference_winding_pack_ratio, reference_coil_set_inductance,
                      inductance_slope) -> Array   # H
  peak_coil_field(coil_current, coil_count, major_radius, winding_pack_width,
                  winding_pack_ratio, reference_major_radius, reference_coil_major_radius,
                  reference_coil_minor_radius, reference_winding_pack_ratio,
                  peak_field_offset, peak_field_slope, peak_field_ratio_exponent) -> Array   # T
  # new
  coil_set_reference(coils, coil_values, major_radius, winding_pack_width,
                     winding_pack_ratio) -> dict[str, Array]   # 19 inputs of the plant
  optimize_with_corrections(assembly, minimize, variables, *, corrections, fixed=None,
                            constraints=(), start=None, iteration_limit=500,
                            pass_limit=10) -> OptimizationResult
  ```

  `stellarator_coils` gains ten quantities under the names of the plant. The plant loses
  the input `reference_peak_coil_field` and gains `reference_winding_pack_width`,
  `reference_winding_pack_ratio`, `peak_force_slope`, `inductance_slope` and
  `peak_field_ratio_exponent`. `coil_count` becomes a quantity of `stellarator_coils`, so
  that an assembly of coils no longer takes it as an input.
- Added 2026-12-15, with the plan of pull request 10: what was tried before it, reported
  only, from scratch scripts that are not in the repository.
  - *The forms.* A local power law of each result of a coil set, with its value and its
    derivatives at the design, settles too, and was dropped: from 0.5 to 1.8 times the width
    of the winding pack it was off by up to 6% in the peak field, where the forms taken are
    off by up to 1%.
  - *The axis.* The centre line of the plasma boundary in the place of the magnetic axis
    would put the field 2.0% too high on the coils of pull request 9e, so the axis is solved
    for.
  - *The results of the coil set inside the plant.* `optimize` finds the same optimum with
    them in the place of the models, without any loop. With 50 coils that took 27 minutes
    where the loop took 42 s.
- Added 2026-12-15, with the plan of pull request 10: Eq. (46) of Lion et al. (2021), which
  the entry of pull request 8 left to this one to check, is not used. It multiplies the
  largest curvature of the coils by the major radius over its reference value, and a
  curvature falls as a device grows. The plant still has no bend radius.
- Added 2026-12-15, with the plan of pull request 10: what it leaves out. The distance from
  the plasma to the coils stays linear in the minor radius, about the boundary that the coil
  set is given. The axis is that of the field of the coils alone, without currents of the
  plasma. The factor 1.6 of `coil_volume` for the length of a modular coil is kept, although
  a coil set gives its own. And there is no notebook on the loop.
- Added 2026-12-15, before the code: two choices of the plan of pull request 10 changed while
  its cases were reviewed. The series of the magnetic axis go to the order 24 and not 16: on
  the two coils of section 18.1 of `docs/validation.md` the harmonics of order 17 are 5e-9 m,
  half of the tolerance of the axis. And the field of a bar at the middle of its side is
  written in closed form, and not with the sum over corners that `winding_pack_peak_field`
  has, because that sum loses digits where the bar is much wider on one side.
- Added 2026-12-15, with the corrected forms of pull request 10: what they change on
  `helias_5b`. The largest force per length is 56.35 MN/m and the stress 131.0 MPa, 10.2%
  below PROCESS's 62.76 MN/m and 145.93 MPa. `validation/process_force_form.py` evaluates the
  form of PROCESS from the plant's current and peak field and gives PROCESS's two numbers,
  and a test asserts both. The inductance, the stored energy and the peak field are those
  of PROCESS as before, with an `inductance_slope` of zero and at the ratio of the preset.
  The slope of the force, which PROCESS does not have, is that of a circular coil of the
  preset's average minor radius, -0.062. Without it the stress would be 128.0 MPa.
- Added 2026-12-15, with the ten quantities of `stellarator_coils` that pull request 10 adds:
  - The magnetic axis is solved for in a private module, `bforge._axis`, and is no public
    function: `stellarator_coils` gives the mean field strength along it. Newton's method is
    damped by 1e-7 of the size of its matrix. Where every line near the axis closes, the
    matrix is singular, and the damping then keeps the line whose mean distance from the `z`
    axis is that of the centre line of the boundary.
  - `coil_current` is the largest current of any coil. The plant has one current for all its
    coils, and the largest is the one whose field and force it limits. Where the currents
    differ, the inductance is defined so that the plant stores the energy of the coil set.
  - `coil_count` is a quantity of the coils now, so that an assembly of coils with a model of
    the plant that takes it, such as `dump_time`, no longer asks for it.

- Added 2026-12-15, with the loop of pull request 10:
  - `optimize_with_corrections` takes a function, `corrections`, and knows nothing of coils: it
    is the loop for every later pair of a fast and a slow model. For the plant and a coil set
    that function is one call of `coil_set_reference`.
  - A pass that moves no variable by more than 1e-7 of the distance between its limits ends the
    loop, the distance within which `optimize` verifies a minimum. No trust region limits a
    pass, so a loop can go back and forth. It is then not converged and says how far its last
    pass moved.
  - The second-order conditions are those of the corrected plant. To have them tested for the
    coils themselves, `optimize` is run from the result on a plant with the coils in it, which
    costs what the loop saves.
- Added 2026-12-15, with the comparison of pull request 10 with Wendelstein 7-X (section 20.4
  of `docs/validation.md`): the axis, the stored energy, the current and the optimum of the
  loop are within their tolerances. Three rows are not: the plant with one calibration, at
  widths of the winding pack from 0.5 to 1.8 times the one it was calibrated at. Its force is
  up to 4.3% too low, its peak field up to 2.9% and its inductance up to 0.104%, against
  tolerances of 0.05%, 2% and 0.1% taken from coils that are nearly circular. The largest force and
  the largest field are then at another place of another coil. The tolerances are left as they
  were committed, and the forms too: the loop calibrates again at each design. A plant that
  is used without the loop, far from the winding pack of its reference point, is that far off.
- Added 2026-12-15, with the same: the gap between neighbouring winding packs at every optimum
  of the loop, which the maintainer asked for at the approval of the plan. It is 1.57, 1.55, 1.70
  and 0.65 m, where the insulation and the case of two coils take 0.156 m at the most. The
  spacing limit of issue 104 would change none of these results.
- Added 2026-12-15, at the maintainer's request after the results with Wendelstein 7-X: which coil
  bears the largest force and the largest field at every optimum of the loop, and how close the
  next one is (section 20.6 of `docs/validation.md`), and the range of widths over which one
  calibration holds, in the docstrings of the three corrected forms. Corrected 2026-12-16, in
  the review: those ranges hold at the ratio of the sides that the numbers were taken at, and
  the docstrings say so now. At that width and half that ratio the peak field is 3.2% too low
  and the force 1.3%. The percentages of the peak field also depend on the places at which a
  conductor is sampled: at 0.5 times the width the grid of the case gives 0.20%, and the largest
  field itself, which no grid samples, 0.505% (section 20.4). Corrected 2026-12-18, at the
  maintainer's request: these figures are of the coils of W7-X alone, so that the docstrings give
  none. They say in words that one calibration holds near the width and the ratio of its winding
  pack, and that the force and the peak field can be too low where the largest of them moves to
  another place, and point to section 20.4, which gives the figures. No optimum is near a
  width at which another coil takes over. Two problems made to have their optimum at such a
  width show that the loop settles where a constraint holds the design there, and goes back
  and forth, not converged, where the change of coil itself makes the least value.
- Decided 2026-12-15, by the maintainer: the case in which the loop does not settle, an optimum
  that the largest force sets by passing to another coil, is issue 105
  (<https://github.com/SoldierSacha/BForge/issues/105>), linked from issue 39, with the two
  problems of section 20.6 as its test cases. Its fix is for a later pull request. Damping
  the loop and a trust region are candidates, and how to fix it is for the plan of that issue.
- Decided 2026-12-15, by the maintainer, with issue 84: both of its routes are taken. The
  refinement is changed in what it concludes of a point that a bound holds weakly, section
  13.7 of `docs/validation.md`, and the case of section 19.2 is then run again with it. The
  same case with equalities on the parameter of each coil, in the place of the bound on
  `speed_variance`, is recorded beside the approved one and not in its place, in a pull
  request of its own.
- Added 2026-12-15, with issue 84: the rule that the maintainer chose for the refinement was
  found unsound before its bar was run, and the maintainer approved another in its place.
  It set a refused move aside where the model rises along it for more than 4e-7 before it
  falls, which says nothing of the directions between the moves that are tried, and it
  verified saddles on problems made by hand. No battery had shown it, because they draw
  gradients of whole numbers. The rule taken asks instead that no multiplier is negative
  and that the Lagrangian, with the multipliers as they are, curves downward along no
  direction that the release of the weakly held bounds opens. For a quadratic problem that
  is a proof. It is asked only of a point that the refinement does not verify otherwise, so
  that no result verified before can change.
- Added 2026-12-15, with issue 84: two conditions were added to that rule after its
  approval and before its bar was committed, and each makes it refuse more. The proof needs
  every bound that has a multiplier to be met with equality at the point it is made at. So
  the refinement takes its model to that point, and asks that it is within 1e-7: a third
  reader had found an inequality that counted as holding the point and was 1e-4 away along
  the variables that were free to reach it. And a bound that holds the point clearly only
  as long as another is kept is released with that other. A slope along a level direction,
  which the refinement otherwise takes for none where a move of 1e-7 could cancel it, makes
  the rule refuse too.
- Decided 2026-12-15, by the maintainer, with issue 84: an inequality whose multiplier is
  positive beyond its rounding error, and no more, is still released. Not releasing it
  verifies the case of section 19.2 as well, and 608 of the 48,000 results of the fuzz of
  section 13.4 with a lower point within 3e-7, and it stops at the saddle of
  `test_a_saddle_on_a_curved_constraint_beside_a_limit_all_but_reached`.
- Added 2026-12-15, with issue 84: section 19.2 called the moves that stopped its run moves
  along directions of negative curvature. The curvature of the model along them is below
  zero, the refinement counts it as none, and it follows their slope. The curvatures are no
  rounding either, so that issue 77 is not what stops that run. The 7.9 GB that the process
  holds before its first evaluation, which issue 80 asks about, are reached in
  `_margin_sizes`, which takes the first derivatives of every constraint at once. Both were
  measured on 2026-12-12 with scratch scripts.
- Added 2026-12-15, with issue 84: the refinement, before this change and after it, verifies
  some points from which the cost falls, where a curved inequality holds them with a small
  multiplier that counts as clearly positive. The curvature with the inequality held is
  below zero by less than a move of 1e-7 could cancel, and counts as none. It is issue 101
  (<https://github.com/SoldierSacha/BForge/issues/101>), which the maintainer wants fixed
  before release 3 closes.
- Added 2026-12-15, with issue 84: the bar of section 13.7 of `docs/validation.md` was run at
  the commit that holds it, and every case meets it. 3,031 results turn from not converged to
  converged, 3,026 of them in the two families that were drawn to reach the rule, and the
  judge finds none with a lower point within 3e-7. Like seed 7097, 10 have a lower point
  further out: 8 past a bound that clearly holds them, and 2 along a curved constraint, which
  are no saddles. Like seed 1259, 6 are judged with the constraints moved to them. Four of
  the 8 are a near miss, with a fall of 7.2 times the noise where one of 8 times would have
  failed them, and by hand each of the four is a minimum.
- Added 2026-12-15, with issue 84: the case of section 19.2 was run again from the published
  start, and `optimize` verifies its minimum and returns its multipliers, -4.727798e-06 m²
  per m for the length and -6.737177e-04 m² for the variance of the speed. The point and
  every value on it are those of 2026-12-11. The minimum is verified because the multiplier
  of the variance is positive, and not because of its size: with it at zero 41 curvatures
  are below zero, and 0.30% of it is enough for none to be. Section 19.2 has what says that
  it is positive without the refinement.
- Added 2026-12-16, with issue 84: the reviews of the pull request, and the searches that they
  led to, found six ways in which the rule of section 13.7 of `docs/validation.md` verified a
  point that its proof does not cover, one of them a saddle with a curvature of -1. The proof
  is as it was. How its conditions are asked is corrected, and every counterexample is a test.
  The bar had been met in its first run because none of its families is drawn to give such a
  problem. Two families were added that are.
- Decided 2026-12-16, by the maintainer, with issue 84: the slope and the curvature are
  measured along directions that cover everything that the release of the weakly held bounds
  opens, each measurement with a bound on its error, in the place of tests with blind spots.
  Where the bounds cannot decide, the point is not verified, and no further special case is
  added. Section 13.7 has why no direction goes untested.
- Added 2026-12-16, with issue 84: a reader who was asked to break that measurement found
  errors that it did not count, and the third run of the bar was stopped for it after nine
  minutes, with no result seen. Those errors are counted since. The fall that counts as none is
  held to the rounding error of the value alone, which is stricter than line 5 of the bar: that
  of the margins times their multipliers hid a saddle beside a constraint with large terms.
  That a point is on its constraints only to the rounding of their margins is a stated limit.
- Added 2026-12-16, with issue 84: the fourth run of the bar ended in its first case, on five
  results of one problem, with a limit that held the point the wrong way. The condition that no
  pull on a limit is negative had been replaced that morning by how far the cost can fall for
  it. It is back as approved, and the bar is unchanged.
- Added 2026-12-16, with issue 84: the fifth run of the bar met its first case and ended in the
  second, on a right result that the judge took for infeasible by a rounding error. The script
  had not moved the constraint to it, as the bar says, and does so now.
- Added 2026-12-16, with issue 84: the maintainer amended line 3 of the bar, after a scan of
  24,977 verified results outside it had given 13 false alarms. The script measures what holds a
  point clearly by the proof's own definition: at the point of the proof, where a limit that
  pulls with nothing holds nothing. The maintainer asked that the script be shown to flag every
  result known to be wrong, as a permanent test. It did not flag them all before the amendment
  either, so that line 3 has one more condition: that the Lagrangian falls by no more than
  rounding along what is open, in rational arithmetic. The bar is run only after every case has
  been rehearsed at its full size on other seeds.
- Added 2026-12-16, with issue 84: the maintainer amended lines 4 to 6 of the bar, after two
  rehearsals at the full size of the cases had given 6 failures among 9,033 results, all of them
  right. Line 4 compares the multipliers at the point of the proof, as line 3 does. Lines 5 and 6
  ask whether lower ground exists, and an exact proof that none exists beyond rounding within
  the radius of the line settles a result that the search cannot, so that the bar is not amended
  seed by seed. Lines 3 and 4 check the multipliers that the library returns, and no such proof
  stands in for them. A lower point that the search found is not explained away, and a saddle
  still fails line 6.
- Added 2026-12-23, with issue 84: on four of the five test jobs of the pull request, on Linux
  at `0c73c4c`, the refinement of seed 4001408, start 2, of `tangled` ended after nine steps at
  another point than on the machine of the bar and did not verify it, and the two cases of one
  test of the script that begin from that result failed. The two results of that test are now
  kept as the machine of the bar gave them, as six of `coupled` are. Nothing of the library or
  of the script is changed by it, and the bar is not run again for it.
- Added 2026-12-23, with issue 84: the bar of section 13.7 is met by the rule, the script and
  the bar as they are. Its eighth run, at `0c73c4c` and after the rehearsal of the entry
  below, made every case to its end, and none failed, so that nothing was left for the
  amendment of that entry to settle: 4,527 results turn on 370,800 starts, one call of
  16,830 of the batteries, and the case of section 19.2, which `optimize` verifies with the
  multipliers -4.727798e-06 m² per m and -6.737177e-04 m². Every count and every fall that
  the script prints is that of the seventh run. One result is settled by exact arithmetic at
  any distance, seed 16300, start 0, of `weak`. One has a lower point within the first radius
  of 3e-7, seed 38, start 2, of `tangled`, and it is proven that within 2e-7 no feasible point
  is lower by as much as counts as a fall. Section 13.7 has the table.
- Decided 2026-12-23, by the maintainer, for issue 84: a result that fails the bar of section
  13.7 is worked in exact arithmetic twice, by whoever runs the bar and by a reader who has none
  of the scripts of the first working. If both show that no feasible point within 1e-4 is lower
  than the result by more than the rounding of its constraints can buy at their multipliers, it
  counts as meeting the bar and is listed by name with the calculation. Otherwise it stays a
  failure and goes to the maintainer. Seed 8008992, start 4, of `weak` is settled so: of 4,520
  results that turned in the rehearsal on seeds from 8,000,000 on it alone failed, and no
  feasible point is lower than it by more than 1.84e-20, where one rounding error of its
  constraint buys 2.2e-19. The judge takes a point for feasible where its margins as computed
  are not negative, and the script counts the room that this leaves only for a constraint to
  which the proof gives a multiplier. The rule and the judge stay as they are for this pull
  request, and that weakness is corrected with issue 101, before its first rehearsal.
- Decided 2026-12-23, by the maintainer, for issue 84: the second case of the decision of
  2026-12-15, the case of section 19.2 with equalities on the parameter of each coil in the
  place of the bound on `speed_variance`, is moved from a pull request of its own to issue 123
  (<https://github.com/SoldierSacha/BForge/issues/123>). It is one of the large cases that the
  issue asks for, and what its bar asks of the case is for the plan of that issue. Nothing of
  the case is committed, and issue 84 is closed without it. Recorded 2026-12-24, with issue
  101, which also corrects the count of issue 109 in section 13.7 of `docs/validation.md`:
  `refine` raised the error of SciPy on 6 problems of the 200,000 of `shared` in the
  rehearsals, not on 5 of 120,000. The sixth is seed 7002108, from the rehearsal on seeds from
  7,000,000 on.
- Decided 2026-12-22, by the maintainer, for issue 84: the script of the bar of section 13.7
  looks from up to ten other random starts of the search for their multipliers for the two
  proofs that a result can fail without. Whether that search finds them depends on the machine:
  on Linux the maintainer found the proof for seed 4001408, start 2, of `tangled` within 1.02e-5
  from 7 of 20 starts and not from the one of the script. A proof is worked out in rational
  arithmetic whatever the start, so that this passes no result that is wrong. Three tests that
  failed on Linux alone were made independent of how the machine rounds its sums.
- Decided 2026-12-22, by the maintainer, after the fifth review, for issue 84: three changes to
  the script of the bar of section 13.7, and one test over 93,312 paths of its judging. The list
  of results with a lower point within the first radius has one label, and no longer says which
  of them line 5 would have passed before 2026-12-22. A result that violates a constraint is
  judged again on the problem with its constraints moved to it where it fails, as before, and
  also where the first judging finds a lower point within any radius and no feasible point is
  at hand beside the result. And a lower point that the search of the kept problem found counts
  where that search failed within another radius, once a proof has settled every such radius,
  which it has to wherever either problem has a lower point. The last two can only fail more.
  The test has lines 5 and 6 written out apart from the script and compares the two on 93,312
  paths.
- Decided 2026-12-22, by the maintainer, after the fourth review, for issue 84: `converged` says
  that the result passed the test of `optimize`: every constraint holds to within 1e-7 of its
  scale, and no move is left of those that the test tries. The test looks for the first- and
  second-order conditions of a local minimum and cannot prove them. The sentence of the entry
  of the same day on `converged`, further down, that those conditions hold at a point within
  1e-7, is false of the results of issue 101
  and is taken out, and with it "a minimum is kept however small the region around it in which
  nothing is lower". The notes of `optimize` say that a saddle can be reported as converged
  where a very small coupling hides its curvature. `message` still says of such a result that
  the second-order conditions hold. It is not changed, since line 1 of the bar compares it, and
  its docstring says that it is the verdict of the test. Both are to be looked at again once
  issue 101 is fixed.
- Decided 2026-12-22, by the maintainer, after the fourth review, for issue 84: line 5 of the
  bar fails no result for want of a radius, which the entry of the same day on line 5, further
  down, had it do. The radius within
  which nothing is proven to be lower is listed where there is one, and "none down to 1e-8"
  otherwise: the reviewer's strict local minimum on a curved constraint has a lower point 1e-8
  away. If line 5 lists more than ten results of the run apart, the maintainer sees the list
  before the pull request is opened.
- Decided 2026-12-22, by the maintainer, for issue 84: `converged` says that at a point within
  1e-7 of the result the first- and second-order conditions for a local minimum hold, within
  the tolerances that the notes of `optimize` list, and it says nothing of how near a lower
  point can be. This replaces the decision of 2026-12-17 below. The statement of that day, that
  nothing is lower within 2e-7, is false, and so is the "down to 1e-7" that the docstring had
  before it: the third review of the pull request and the maintainer found three strict local
  minima that `optimize` reports as converged, with the library of `main` too, with a lower
  point that meets every limit and constraint 6.3e-8 to 1.5e-7 away. Every such distance is
  removed from `optimize`, from `OptimizationResult` and from section 13 of
  `docs/validation.md`, and three tests of `optimize` hold the three results.
- Decided 2026-12-22, by the maintainer, for issue 84: line 5 of the bar of section 13.7 judges
  the first radius of the judge as every other. A lower point within 3e-7 passes only past a
  bound that clearly holds the result, or along a curved constraint that does where the result
  is shown to be no saddle. Each such result is listed apart with the largest radius, from 2e-7
  down to 1e-8, within which it is proven in rational arithmetic that nothing is lower by as
  much as counts as a fall, and fails if there is none. It is the fifth amendment of the bar,
  made because no distance follows from the conditions of the rule. The rule is not changed by
  it. The bar is run again from its first case, every case to its end, after a rehearsal on
  other seeds, and the review is finished before either.
- Changed 2026-12-22, with issue 84, after the third review: the errors of the first derivatives
  of the Lagrangian at the point `x` of a proof are those of their terms before the move to `x`,
  which the move may cancel. They were counted from the terms after it, and the rule verified a
  point whose Lagrangian falls, in rational arithmetic, by 14 times what counts as none. No
  error is smaller than it was, so that the rule only refuses more. On the second derivatives
  of the problem of section 19.2 that were kept on 2026-12-12 it verifies the point as before.
- Added 2026-12-18, with issue 84: the bar of section 13.7 is met. Its seventh run, at `c4acd42`
  and after a clean rehearsal of every seeded case at full size on other seeds, made every case
  to its end, and none failed: 4,527 results turn on 370,800 starts, one call of 16,830 of the
  batteries, and the case of section 19.2, which `optimize` verifies with the multipliers
  -4.727798e-06 m² per m and -6.737177e-04 m². Two results are settled by exact arithmetic and
  listed apart. Six runs before it ended early: two on results that are right and that the bar
  could not tell, three on faults of the script or of the rule that were corrected, and one on a
  distance that the rule and the bar did not share. Section 13.7 has each.
- Decided 2026-12-17, by the maintainer, for issue 84: what `converged` says of lower ground is
  stated once, in the notes of `optimize` and in section 13.7 of `docs/validation.md`. A point
  within 1e-7 of the result meets every constraint, and no point that meets them within 2e-7 of
  it is lower beyond rounding. Line 5 of the bar tests exactly that. It was amended after seed
  38 of `tangled`, whose lower ground begins 2.1e-7 away past a bound that clearly holds it: the
  distance of the rule, 2e-7, and that of line 5, 3e-7, were never the same. The rule is kept as
  approved.
- Decided 2026-12-17, by the maintainer, for issue 84: a run of the bar makes every case to its
  end and reports all failures together, after a rehearsal at full size on other seeds, and
  nothing goes forward unless every case passes.
- Decided 2026-12-16, by the maintainer, for issue 84: an approved condition of the rule is kept
  exactly as approved. If one seems wrong, the maintainer is asked before it is changed.
- Added 2026-12-16, with issue 84: where the second derivatives mix level directions with the
  others, the bounds are too wide to tell many minima from about 20 variables on with one such
  direction, and from fewer with more of them. The rule refuses them, and the library did not
  verify them before the change either. Section 13.7 has the figures.
- Decided 2026-12-16, by the maintainer, with issue 84: the bar of section 13.7 is amended
  after a failure. Its second run ended in its first case, with one result of 1,461, seed
  16300 of `weak`, at which the random search of the judge fails. The result is right, as a
  proof in rational arithmetic shows. Where a search fails and none has found a lower point,
  the script now tries that proof: what it proves passes and is listed apart with its count,
  and the rest fails as before. The proof is tested on cases with lower ground, which it
  refuses. The whole bar is then run again from its first case, and the case of section 19.2
  after it.
- Added 2026-12-16, with issue 84: the library verifies saddles in the same way where it does
  not need this rule: a coupling of 1e-8 can hide a curvature of -1 from `_tangent_moves`. It
  is added to issue 101 and not changed here.
- Decided 2026-12-22, by the maintainer, at the approval of the plan of issue 114
  (<https://github.com/SoldierSacha/BForge/issues/114>), with its four recommendations:
  1. The `magnetic_field_strength` of `stellarator_coils` is `nan` where the closed field line
     that is found near the centre line of the boundary is no magnetic axis: where the field has
     no rotational transform, and where the line is hyperbolic. The other two directions of the
     issue, a line through a held point and the closed line at the least distance, repair the
     derivative without transform and leave a finite number on a hyperbolic line.
  2. It is `nan` too where the axis is further from the centre line than the minor radius of the
     boundary. This adds to the three conditions of the comment on the issue, which are kept: a
     margin of 1e-6 at a trace of 2, the trace along the closed line itself, and a test that the
     line closes. Section 20.8 of `docs/validation.md` says how far away an axis can be without
     this limit.
  3. A solver on Gauss-Legendre points takes the place of the two series of order 24 and of their
     damping, which the entries of 2026-12-15 decided. One closed line now gives the strength, its
     derivatives and the test, and the derivatives no longer depend on how well a series follows
     the line. A field strength takes 12, 28 and 48 ms on eight coils, on sixteen and on the fifty
     of W7-X, where it took 4, 11 and 56 ms, and its gradient 23, 62 and 76 ms, where it took 6, 18
     and 66 ms, all on one machine.
  4. The plant is compared with a coil set at other winding packs on the coils and at the
     tolerances of before, with a given current in the place of the field strength, since these
     coils have no axis. The tolerance of 0.01% on the force holds for them alone.

  The maintainer added: that `optimize` counts a constraint whose quantity turns `nan` as met is
  an issue of its own, 122 (<https://github.com/SoldierSacha/BForge/issues/122>), for after issue
  84, and the docstring of `stellarator_coils` warns of it until then; the counts of a scan stand
  in `docs/validation.md` only with a committed script, and in no docstring; and a residue of
  `sin²(π ι / Np)` asks for a rotational transform only up to `Np / 2`.
- Added 2026-12-22, with issue 114: `stellarator_coils` gains `closed_line_residue`, an eleventh
  quantity beside the ten of pull request 10. It is the residue and not the transform, because it
  has a value and a slope on a hyperbolic line too, so that a constraint can take it there. A
  design that asks for an axis needs both ends, as the review found: a residue above 1 meets a
  lower bound too, and is that of a hyperbolic line. The axis is still solved for in the private
  module `bforge._axis`.
- Added 2026-12-22, with issue 114: the coils of three cases have changed, because their field had
  no axis: the two coils of section 18.1 of `docs/validation.md`, the eighteen of section 20.2 at
  the design, and the example of `coil_set_reference`. The plant around the eighteen coils has
  another optimum for it (section 20.3), with a gap of 1.04 m between neighbouring winding packs
  where the entry of 2026-12-15 has 1.70 m.
- Added 2026-12-22, with issue 114: what the test leaves open. It says what lines infinitely close
  to the closed line do, and not how far from it lines still turn about it. The search gives `nan`
  for some coils that have an axis: where a hyperbolic line is nearer to the centre line, where
  the axis passes close to a coil, and where it is far from the centre line for the minor radius.
  It missed 1 of the 230 axes of section 20.8. The margin gives up an axis whose transform is within
  `1.6e-4 Np` of a multiple of `Np`, 0 among them. Two axes that are the image of each other are not
  looked for. No finite strength without an axis is known.
- Added 2026-12-23, with issue 112: the exponent `-g / l` of the smooth minimum has a derivative
  rule of its own, which takes a value of `inf` as zero in the term `g / l^2` of the derivative in
  the smoothing length. Such a value has no weight, and zero times `inf` made the derivative in
  `smoothing_length` `nan`: that of the distance and of the clearance between coils, in which a
  coil has the value `inf` for itself, and that of the bend radius of a coil with a straight
  point. The value and the derivative in the values are those of the formula in every bit, so no
  result of the release changes. A second mask on the values was tried first and not taken: it
  changed the gradient of `bend_radius` by 9e-14 of itself, and the run of issue 84 goes on from
  those numbers.
- Added 2026-12-23, with issue 115: a winding pack stands as one straight piece for each
  cross-section, which ends in the planes of the cross-sections half a step before and after it,
  where a box had a length from the curvature and ended at a right angle to its tangent. The
  planes need no curvature and no absolute value, so the clearance of a flat coil has no kink at
  a rotation of zero, neighbouring pieces end in the same plane, and the bound stated for a gap
  that is too small at a winding pack that twists holds, which the boxes exceeded by up to 1.67
  times. The entry of
  2026-12-02 on the boxes is replaced by this one. Where the tangent of a coil turns by a right
  angle or more within half a step, and with one or two points on a coil, the planes bound no
  piece and both clearances are `nan`: the boxes gave a number there.
- Added 2026-12-23, with issue 115: the gap to a piece is one of two expressions, chosen by whether
  the point is beside the piece. For a piece with the ends of a box it has the values of the gap
  of pull request 8. Written as a root plus a minimum with zero, the derivative of that gap on a
  side was half the slope, and the multiplier that `optimize` reports for a clearance of zero
  twice too large.
- Added 2026-12-23, with issue 115: the clearance between winding packs also takes the straight
  line from each sampled place to the same place of the next cross-section, at the place on it
  that lies deepest in each piece of the other coil. Two winding packs that crossed between their
  cross-sections had a positive clearance where the cross-sections were farther apart than the
  sides: 0.072 m for an overlap of 0.025 m, with 64 points on a coil and sides of 0.05 m. A line
  counts with `max(exp(-g / l) - E_n - E_(n+1), 0)` in the sum of the smooth
  minimum, `E` being the terms of its two ends: nothing where it is no lower than its ends, so
  that every value that was right stays within the offset `l ln K`, and `K` grows from `4 S N^2`
  to `4 S N (N + 1)` for a pair of coils. Taken with its whole weight, a line would have lowered
  every clearance by up to `l ln 2`. The lines were not given to the clearance to the plasma,
  which is known at its points alone, nor to `curve_set_coil_distance`, whose values the run of
  issue 84 uses: that it misses a crossing between points is left to an issue of its own.
- Added 2026-12-23, with issue 115: what the lines leave open, each stated in the docstring. An
  overlap shallower than the sagitta of a line or of a piece can have a positive clearance.
  Winding packs that are turned against each other and overlap like a plus sign are found for
  certain only with `side_point_count` of at least 1 plus the longer side over the shorter, which
  the maintainer found in the check of the plan: lines across a side were not added for it,
  since they would be as many gaps again. The derivative of a clearance jumps where a line begins
  to count. A width of zero gives the distance of the centre lines only to the second order of
  the step where a line counts and to the third elsewhere, where the plan said the third.
- Added 2026-12-23, at the approval of the plan of issues 112 and 115: the gaps from one coil to
  one other coil, and from the plasma to one coil, are worked out again in the backward pass of a
  gradient with `jax.checkpoint` and not kept for every pair of coils, in the two clearances
  alone. It changes no value. The maintainer measured it on `main` first: for the first 5 of 50
  coils with 128 points the memory of a gradient fell from 8.75 to 0.50 GB.
- Added 2026-12-23, with issue 115: the bars of the cost were fixed before the build, against
  `main` on one machine: a call and a gradient may each take 2.5 times as long at the most, and a
  gradient of the first 5 of 50 coils with 128 points 1 GB. Measured after it, with
  `validation/clearance_lines.py cost`: a call takes 1.1 to 1.4 times as long, a gradient 1.7 to
  1.85 times, and that gradient 0.50 GB where `main` takes 8.85 GB (section 12.8 of
  `docs/validation.md`). The first build took 2.1 to 2.5 times as long for a call. Two changes
  that alter no result beyond rounding brought it down: the three numbers of an end plane are kept
  as three arrays, and the exponentials of the gaps from a place to the pieces are taken once.
- Added 2026-12-23, with issue 115: what the build found. `coil_coil_distance` and `bend_radius`
  on the starting coils of section 19.2, and their gradients, are the same in every bit as on
  `main`, by `validation/clearance_lines.py pinned`. One expected value of a test, derived by
  hand before the build, was wrong and was not kept: the clearance of winding packs that overlap
  like a plus sign with their centres 0.075 m apart, for which the derivation had left out the
  lines, 0.025 m where the line from an outer corner passes the other winding pack at 0.0044 m.
  The test has another case, with centres 0.065 m and 0.06 m apart, whose value was derived by
  hand with the lines and which the function matches to 1e-6. Of the twelve overlaps of that
  test, 5 have a positive clearance with 3 places on a side and none with 4 or 5. The derivative
  of a clearance changes by up to 0.22 between two steps of 0.2 mm where a line begins to count,
  at a smoothing length of 1 cm, where `main` has 0.006. The gap between the winding packs of the
  eighteen coils of section 20.5 is 1.033 m where the boxes gave 1.044 m with the same 64 points:
  with 128 and with 256 points both give 1.033 m and 1.032 m, so the lines find what the places
  missed. The gap of the coils of W7-X in that section and the 0.0726 m of section 19.2 need
  files of `.reference/` and are still those of the boxes.
- Added 2026-12-23, by the first review round of the pull request of issues 112 and 115: where
  the frame of a winding pack twists, a gap is too large by up to `|omega| ds / 4` times the
  longer side, and not the shorter, which the entry of 2026-12-02 on the boxes, section 12.1 of
  `docs/validation.md` and the docstrings had. The shorter side holds in the plane midway between
  two cross-sections alone. A little before that plane a corner of the winding pack is beyond its
  own piece by the longer side's share and the next piece has not begun. The physics reviewer
  measured corners of winding packs beyond the old bound. `validation/clearance_lines.py corners`
  prints two such winding packs: their corners are 1.16 and 4.1 times the old bound from the
  pieces, and 1.03 and 4.1 times from the boxes of `main`. No computed value changes. The test
  of the bound took its points on a shell that does not come near the corners: two tests on the
  corners themselves are added, one with a value derived by hand, 1.314e-2 m.
- Added 2026-12-23, by the same review round: a limit of the fading of the depth. For a place
  on a side of a piece or between its sides, the derivative of a clearance along the coil jumps
  as the place passes the plane in which that piece ends: on one side of the plane the gap to
  the piece is minus the depth, and on the other the depth fades. The jump does not fall with the
  smoothing length. It needs a place on or inside a piece. The docstrings state it, and a test
  holds it for a winding pack on a circle that does not twist. It was not removed: that would
  change the gap of a piece, which the plan fixed.
- Added 2026-12-23, by the same review round: the test of a piece with tilted ends had both ends
  2 m from the cross-section, so that the fading could take the length of the wrong end with
  every test passing. The ends are 2 m and 1.5 m from it now.
- Added 2026-12-23, by the second review round of that pull request: the sentences on that jump
  gave as its cause that a place is equally deep in the two pieces that end in a plane, and said
  that the result is lower by `l ln 2` there. Both hold on a circle without a twist, which is the
  case of the test. Where a frame twists, the two depths differ: the physics reviewer measured
  0.0379 m and 0.0474 m at one place of a winding pack of 0.2 m by 0.3 m on a circle of radius
  2 m, with no dip and with the jump that the deeper of the two gives, 1.484 for each metre. A
  place on a side has the jump too, where the sentences named only a place inside a winding
  pack. The docstrings, section 12.8 of `docs/validation.md` and the entry above are corrected.
  The first entry of that round also quoted ranges of the reviewer's measurements that the
  committed script does not print: it has the numbers of the script now.
- Added 2026-12-23, by the third review round of that pull request: the sentences on that jump
  said that it needs a place on or inside a winding pack, so that winding packs that are apart
  do not have it. It needs a place on or inside a piece, and the pieces reach beyond the winding
  pack on the outside of a bend and where the frame twists. The checker of that round took the
  winding pack of the test and a point 0.010 m outside it, on the outside of the bend, in the
  plane in which two pieces end: the point is 0.0123 m inside both pieces, and the derivative
  jumps. Winding packs that are apart by less than the pieces reach beyond them can have the
  jump. The docstrings, section 12.8 of `docs/validation.md` and the entry of the first round
  are corrected.
- Added 2026-12-24, at the approval of two changes to the plan of issues 112 and 115: a piece
  turns about its tangent with the winding pack. The maintainer found the clearance of the first
  version 0.4 to 1.8 cm too small at 13 twisting packs, and the check of section 21.4 of pull
  request 125 outside its tolerance with it. The frame turns from one cross-section to the next
  by the angle from the normal, carried over by the least turn that takes one tangent to the
  next, to the next normal, and each of the two pieces that meet there gets half. Along a piece
  the angle follows the parabola through zero at its cross-section and those values at its ends,
  and the cosine and the sine are taken from the tangent of half the angle without a
  trigonometric function. A corner then stands off a twisting pack in the second order of the
  spacing, by `|d^2 theta / d phi^2| (2 pi / N)^2 / 16` times the longer side. Section 12.1 of
  `docs/validation.md` has the bounds, which are derived there and have no source.
- Added 2026-12-24, at the same approval: a line adds `max(X - E, 0)^2 / X` to the sum of the
  smooth minimum, where it added `max(X - E, 0)`. The clearance has no kink where a line begins
  to count, at which `optimize` had stopped in 2 of 7 cases of the maintainer. The result is then
  above the gap of the place that the search finds on a line by `l ln(4 / 3)` at the most, so
  winding packs that only a line passes through, less deep than that, can have a positive result.
  The docstring states it.
- Added 2026-12-24, with those changes, and not in the approval: the search of the lowest place
  of a line takes the line as the straight line that touches its path in the turning frame in
  the middle of the part of the line between the ends of the piece. The approval had the line as
  it lies in the frame of the middle. A scan of lines past a corner of a twisting pack found
  that search above the lowest place in the first order of the spacing, 3.3e-3 m with 256
  points where this one has 3.2e-4 m, and a line along a piece was found at an end. Across a
  piece the search of the approval is the nearer one: the four crossings of the test are found
  within 6e-5 m with it and within 2.2e-4 m with this one. Section 12.8 has both, and the
  maintainer decides at the pull request.
- Added 2026-12-24, with those changes: the derivative of the lowest gap of a line is taken
  through the one piece that holds it, with a rule of its own, so that a gradient does not
  differentiate the search in every piece. Where two pieces hold it, the later one is taken.
- Added 2026-12-24, with those changes: four statements of the first version are corrected. The
  bound on the outside of a bend carries the distance from the centre line, `(ds^2 kappa / 8)
  (1 + kappa D)` to leading order, where the sagitta alone was stated. Beside a twisting pack a
  gap is too large by the factor `sqrt(1 + (omega D / (1 - kappa D))^2)`, which more points do
  not reduce. A line stands off a twisting pack by the twist as well as by the bend. The
  derivatives of a result of `inf` are zero in the coils, the winding pack and the plasma, and
  `nan` or `inf` in the smoothing length. `side_point_count` of one or less counts as one place on a
  side, which is the four corners.
- Added 2026-12-24, with those changes: what the validations found. With SIMSOPT 1.11.1 the
  clearances of 13 pairs of the coils of NCSX, HSX and W7-X that it ships, with twisting packs,
  are 3e-5 to 1.9e-3 m below the distances between the swept packs with 128 points and at most
  2.9e-4 m with 256, within tolerances written before the run. `coil_coil_distance` and
  `bend_radius` on the coils of section 19.2 are the same in every bit. The case of the
  maintainer converges with the multiplier 0.2255, which is the change of the least cost with
  the bound. The time and the memory are within the bars of 2026-12-23, which stay. Section 12.8
  of `docs/validation.md` has the numbers.
- Added 2026-12-24, before the merge of the pull request of issues 112 and 115: the two
  recorded values that need files of `.reference/` were taken on the maintainer's Mac, on the
  branch with `main` merged into it, and by the same commands with the functions of `main`.
  `validation/stage_two_coils.py compare` gives a `coil_coil_clearance` of 0.072616 m at the
  coils of section 19.2, where the boxes give 0.072608 m, so the recorded 0.0726 m stands.
  `validation/w7x_plant.py loop` gives a gap of 0.6595 m at the plant around the coils of W7-X,
  where the boxes give 0.6471 m, and section 20.5 has the new one. The only other number that
  either command prints differently is `coil_plasma_clearance` at the coils of section 19.2,
  which no section records.
- Added 2026-12-24, at the maintainer's word before that merge: the docstring of
  `winding_pack_set_coil_clearance` names one more kind of jump of the derivative. Where a place
  of one winding pack is equally deep below two sides of a piece of another, the nearest side
  changes and the slope of the gap with it: midway between the longer sides, at a depth of half
  the shorter side, and on the diagonals from the corners, at every smaller depth. The physics
  reviewer of the pull request had reported a jump of 0.19 to 0.22 where a line passed the
  middle of the other winding pack, outside the commit of its round. Two readings by the
  fix-checker changed the first wording. It left out the diagonals. And it named the place found
  on a line, whose gap the second reading measured on one piece: its slope does not jump while
  that place stays equally deep below two sides. The docstring gives no figure for the size.
  Section 12.8 of `docs/validation.md` has it among the limits.
- Corrected 2026-12-24, at the maintainer's word: three sentences of pull request 108 that the
  reviewers of pull request 124 saw outside its commits. The entry of 2026-12-15 on the solver
  of the axis said that every line near the axis closes without rotational transform, which
  says too much: it now names the case in which the matrix is singular. Section 20.4 of
  `docs/validation.md` gave the loop 41 s, where the log of that day has 43 s. The docstring of
  `validation/w7x_plant.py` said that `direct` takes the most time, where `grids` takes longer.
- Decided 2026-12-22, by the maintainer, at the approval of the plan of issue 104
  (<https://github.com/SoldierSacha/BForge/issues/104>): the plant holds the gap between two
  coils with their insulation and their cases, `coil_coil_gap`, and not the distance of their
  centre lines less a width, which is Eq. (57) of Lion et al. (2021). Where neighbouring coils
  are turned against each other the cases come closer than the centre lines say: by 13 to 21 cm
  on the coils of W7-X at four times their size, by the scratch figures of the comment of
  2026-12-22 on the issue. The plan asked three questions, and the maintainer answered them and
  changed five points.
  1. The notebook. `tests/test_examples.py` runs it, and an assembly refuses a missing input, so
     that a plant with new inputs needs them in its `design`. It gets three lines, the spacing
     of PROCESS's preset as Eq. (57) has it, and no constraint: its problem and its results
     stay as they are until it changes once, for issues 45 and 120.
  2. The line with two slopes is a stated choice. Only Eq. (57) has a source.
  3. The build ran beside the long run of issue 84, one check at a time.

  The five changes: the line has three inputs and not five, because the reference lengths enter
  in one combination, which is `reference_coil_coil_distance`; the branch is built on that of
  pull request 124; the comparison over the whole table of winding packs on W7-X has no
  tolerance, because the slopes change with the points on a coil, by the maintainer's own runs
  (section 21 of `docs/validation.md`), and those slopes are given on three grids; the runs on
  W7-X wait for the pull request of issues 112 and 115, which changes `coil_coil_clearance`; and
  the checks run one at a time at the lowest priority.
- Added 2026-12-22, the plan of issue 104 as approved. The form, the cases and the tolerances
  are in section 21 of `docs/validation.md`. The names:

  ```python
  # new
  coil_toroidal_thickness(winding_pack_width, winding_pack_ratio, coil_case_thickness,
                          winding_pack_insulation_thickness) -> Array   # m
  coil_coil_gap(major_radius, reference_major_radius, coil_thickness,
                coil_toroidal_thickness, reference_coil_coil_distance,
                coil_coil_gap_radial_slope, coil_coil_gap_toroidal_slope) -> Array   # m
  # changed
  coil_set_reference(coils, coil_values, major_radius, winding_pack_width,
                     winding_pack_ratio, coil_case_thickness,
                     winding_pack_insulation_thickness) -> dict[str, Array]   # 22 inputs of the plant
  ```

  The plant gains the two quantities and three inputs. `stellarator_coils` does not change:
  `coil_set_reference` evaluates its `coil_coil_clearance` once more, with a winding pack that
  has the insulation and the case of the design on, and differentiates it with respect to the
  two sides.
- Added 2026-12-22, with issue 104: one tolerance of the plan is not met. On two coaxial loops
  that face each other the slopes were to be 0 and -1 within 1e-8, and are -4.1e-6 and -1 +
  1.0e-6 at the smoothing length of those loops, 1e-4 m. The boxes beside the nearest one keep a
  weight in the smooth minimum there, and their gaps change with the sides. At a smoothing
  length of 1e-5 m the slopes are 0 and -1 to rounding. The tolerance stays recorded as not
  met, and the test asserts 1e-5 at the one length and 1e-8 at the other, both set afterwards
  (section 21.2 of `docs/validation.md`).
- Added 2026-12-22, with issue 104: what is left out. The winding packs are not turned from the
  frame that the coils are given. The slopes are those of the places that the grid of a coil
  finds closest, and of the smooth minimum over them. `stellarator_coils` has no quantity of its
  own for the gap with the cases on. The test of the derivative with respect to the major radius
  takes one term from differences in the smoothing length, because JAX gives `nan` for it until
  issue 112 is fixed. Section 21.4, the coils of W7-X, is not run until the pull request of
  issues 112 and 115 has merged, and the notebook has no constraint on the gap yet.
- Decided 2026-12-24, by the maintainer, after `main` with pull request 127
  (<https://github.com/SoldierSacha/BForge/pull/127>) was merged into the branch of issue 104:
  three more tolerances of the plan are recorded as not met. On the four coaxial loops of
  section 21.2 of `docs/validation.md` the gap was to be 0.5 m, its slopes -0.8 and -0.6 and the
  widest winding pack 0.3 m, each within 1e-6: the values of two rings, which the straight boxes
  gave. The pieces and the lines that stand for a winding pack since pull request 127 stand off
  a bent one, so that the gap is 0.497593 m with 64 points on a loop, 2.4e-3 m too small, which
  is the safe side. The slopes are -0.797816 and -0.602902, and the widest winding pack is
  0.298590 m. The tests hold the closed form of what is sampled, `hypot((1.5 m - t_r / 2) cos x
  - (1 m + t_r / 2) sec x, 0.6 m - t_t)` with `x` half a step about the axis, within 1e-6: the
  gap, both slopes and the widest winding pack with 64 points, and the gap with 128 points,
  0.499398 m, where the miss is a fourth. These expected values were set after the result was
  known, as those of the two loops were. The maintainer's own runs on a trial merge have the
  closed form within 7e-8 m of the function in the gap, and at its two slopes to rounding, with
  32, 64, 128 and 256 points.
- Added 2026-12-24, with issue 104: what else the merge of pull request 127 changed in the
  record of section 21. The slopes of the two loops are -3.2e-7 and -1 + 4.4e-7 at 1e-4 m, where
  the boxes gave -4.1e-6 and -1 + 1.0e-6: the tolerance of 1e-8 stays recorded as not met, and
  both tests stay. The eighteen coils with an axis are 0.939 m apart at the design, where the
  boxes gave 0.951 m, and the plant is within 2.0 mm of the coils at the sixteen other winding
  packs. The maintainer's own run against winding packs swept along the coils has 0.9404 m at
  the design and an overlap of 1.7 mm at the ratio of 0.5, where the function has 0.9389 m and
  1.6 mm. The test of the derivative with respect to the major radius takes the whole
  derivative from JAX, and no term from differences: pull request 127 gave the derivative with
  respect to the smoothing length (issue 112).
- Added 2026-12-24, with issue 104: section 21.4, the coils of W7-X, was run on the merged code,
  and its three tolerances are met. At the design the plant is within 2.5e-14 of the coils on
  each of the three grids. At the eight winding packs next to the design it is below the coils
  by 0.97 cm at the most, of the 1.5 cm allowed, and the clearance is within 0.66 cm of the
  sampling at its five packs, of the 1.5 cm allowed. Before the merge, on 2026-12-23, the
  maintainer ran the script at `f77df49` on Linux, with the boxes: the three held there too, at
  1.6e-14, 1.02 cm and 1.08 cm. The mode `table` took 4.6 GB at the most on the maintainer's
  Mac, which the script and `validation/README.md` now say in the place of an estimate of 5 GB.
  No time is recorded, because the machine had other work.
- Decided 2026-12-24, by the maintainer, for issue 101: the judge of the bars of section 13
  of `docs/validation.md` counts the rounding of the margin of every inequality that a move
  of 1e-7 reaches from the point of a proof, at the multiplier that the proof gives it plus
  the most that such a move changes that by, whether the proof gives it one or not. It counted
  the multiplier of the proof alone, and reported a fall that was none where a proof left out
  a constraint that holds the minimum: seed 8008992, start 4, of `weak`, which failed the
  rehearsal of 2026-12-22 for issue 84 and was settled in exact arithmetic. With the
  correction a fall counts there from 2.1e-16 on, and the judge finds nothing lower within
  1e-4. The correction was made and reviewed before the first rehearsal of issue 101, and the
  runs of section 13.7 are not made again for it.
- Added 2026-12-24, with issue 101: the review of that correction found that the multiplier
  which it counts has no bound. Where two gradients that a move of 1e-7 reaches all but
  coincide, or one all but vanishes, the noise hides a fall that is real: a saddle of curvature
  -1 under two inequalities whose gradients differ by 1e-14 is judged to have nothing lower
  within 1e-4. At the nice points of 80,000 problems of `weak`, `coupled`, `tangled` and
  `sloped` no multiplier counts above 100, and the correction adds at most 3.1e-12 to the
  noise. The form is kept as decided, section 13.7 of `docs/validation.md` states the limit,
  and the script of the bar of issue 101 prints the largest fall that it counted as none.
- Changed 2026-12-24, with issue 101: no test of `validation/optimizer_turned_results.py`
  needs the refinement of a seeded problem to end where it did on one machine any more. The
  last that did asserted that five refinements of seed 22589 of `weak` converge. It reads
  those results from `tests/data/refined_results.json`, which the command `keep` of the script
  now makes again on the machine of the bar. Made again at `77b1b34`, the 22 results that the
  file held are the same in every digit.
- Decided 2026-12-24, by the maintainer, for issue 101: a point that passes the test of the
  second-order conditions is left only with a lower one in hand. The refinement asks the proof
  of issue 84 of the working set by which the test passed. Where it does not hold, it follows
  the directions along which the Lagrangian of that proof falls beyond its errors, from the
  point of the proof, to the lowest point that meets the constraints and is lower than every
  feasible point before. Where it finds none, the point is verified as before. Asking the
  proof alone was the maintainer's first prototype and is too strict: it refuses 852 of 6,575
  results that samples of `shared`, `curved` and `mixed` verify, of which 244 of 280 that were
  judged have nothing lower within 1e-4. Section 13.8 of `docs/validation.md` has the rule,
  what each part of the search is for, and its bar.
- Decided 2026-12-24, by the maintainer, at the approval of that plan: two kinds of direction
  are followed that the plan left out. A multiplier of an inequality or a pull on a limit that
  is negative within its tolerance counts as zero, and what it leaves of the gradient as a
  slope: without it `z - 9e-8 q + z q` over `z >= 0` stays converged at zero with `q` on a
  limit. And a slope along a direction that curves upward is followed to the least of the
  model, where a step of 1e-9 would not take it off: without it the rule took results of
  `tangled` to converged points that are no minima, 12 of the 18 that it left on the
  maintainer's seeds. The first is built as a slope along the principal directions of the
  curvature, as the others, and not as the steepest descent of its own that the plan named: on
  1,800 starts of `tangled` both leave 72 results, the first in 135 steps of the search and
  the second in 284.
- Decided 2026-12-24, by the maintainer, for issue 101: the message of a converged result reads
  "the test of the second-order conditions for a local minimum passed". It read "the
  second-order conditions for a local minimum hold", which the test cannot prove. The scripts
  of the bars read the earlier text of a revision as the new one.
- Decided 2026-12-24, by the maintainer, for issue 101: the moves of the model do not get the
  allowance for the rounding of the scaled variables that the search has, in this change. The
  second example of the issue therefore leaves its saddle and ends lower without being
  converged, and its tests ask for no more than that. With the allowance in every move it
  converges at its least, -1.105e-8, and 362 of 1,200 results of the four families change, 50
  of them to a higher end. It is issue 129
  (<https://github.com/SoldierSacha/BForge/issues/129>).
- Decided 2026-12-24, by the maintainer, for issue 101: the bar of section 13.8 lets two kinds
  of right result leave, each listed apart: one that ends lower by as much as counts as a
  fall, and one that ends converged with no lower point within 1e-4 of it either. Every new
  end that is converged is judged with the constraints moved to it, and so are the results
  that stay converged on a sample, which the bar sets at the first 100 seeds of each seeded
  case. Both counts are recorded with their largest falls, and are no condition.
- Added 2026-12-24, with issue 101: issues 76 and 77 are not settled by its change, and are
  left. Issue 76 is in `_has_other_curvature`, which the rule asks nothing of. Issue 77 is the
  threshold at which `_tangent_moves` reads rounding as a curvature below zero and refuses a
  minimum, the opposite error. The search uses the same 64 rounding errors for what counts as
  a fall.
- Added 2026-12-24, with issue 101: the problems of the validation scripts can count their
  variables from a centre (`QuadraticProblem.centre`), with floors for the rounding of a cost
  and of margins that are the model of another problem. The four families of issue 101, whose
  start is zero in every variable, are judged so by the judge of section 13, and a call of the
  batteries that leaves is judged as it is made, on the quadratic model of its problem at the
  old result (`judged_call` of `validation/optimizer_left_results.py`). For a problem that is
  not quadratic a fall of third order within 1e-4 is then not judged, and the call says so.
- Changed 2026-12-24, with issue 101: the points that the reviews of issue 84 left for the
  script of its bar, as the third comment of issue 101 lists them. (1) The docstring of the
  script says of which search "each of them failed" is meant: of the whole problem. (2) A
  result that violates a constraint is judged a second time, with the constraints moved to it,
  where its search failed or had no feasible point, or found a lower point with no feasible
  point at hand. A lower point that was found from a feasible point at hand stands, also where
  the result fails by it: it was judged again before, and the fall could count no more on the
  moved problem. (3) A kept problem with no exactly feasible point is read as a search of it
  that failed, and a comment and a test case say why that is "nothing lower" where the whole
  problem has nothing lower. (4) The labels of two kinds say what is shown: that no point
  lower by as much as counts was found, and that no feasible point is proven to be lower by
  as much. (5) The test of the 93,312 paths is named for their number, and three comments that
  read two ways are reworded. (7) The test of a saddle along a curved constraint looks for its
  proof from the first start alone, and takes 5 s where it took 50. (9) The last test that
  needed a refinement to converge reads kept results, as the entry above says. Points 6 and 8
  are of the library: the tolerance of the test of products that cancel is as wide as its
  rounding, and the first example of the issue from `b = -1/4` ends at its least with the
  multiplier 1.5.
- Changed 2026-12-24, by the review of the change for issue 101 and before any case of its bar
  was run: two parts of the rule that the maintainer approved with the plan. Both are for the
  maintainer to confirm, and are listed for that in the pull request. (1) A part of a move was
  no trial if restoring the constraints took back more than half of it. What restoring the
  start of the move itself takes is now not charged to a part (`_trial`): charged, it ended
  the search with its first part wherever the start was off a constraint that the move keeps
  to, within the tolerance, or beside a margin that is known only coarsely, and such a point
  stayed converged at a saddle of the kinds of the issue. Two reviews found it independently.
  (2) Where a Lagrangian has several directions that curve upward with a slope, the step to
  where the model is least along all of them is made before the steps along each
  (`_principal_moves`): one at a time, each was taken back by the ordinary step that followed
  it on a problem that the review found, which had not ended after 300 steps. Section 13.8 of
  `docs/validation.md` has both, with the counts.
- Changed 2026-12-24, by the same review: `judged_call` of
  `validation/optimizer_left_results.py` measures the new end of a call of the batteries from
  the lowest exactly feasible point within 1e-7 of it, on the quadratic model of the problem at
  that end, as line 2 of the bar of section 13.8 asks. It took the cost of the end itself, and
  a new end that violates a constraint within the tolerance was credited with the fall that
  the violation buys. No line of the bar changes: the paragraph that says how a call is judged
  does, and says so. The script also prints the most that the new end of a result that left
  is above the old one, so that a rise which a large noise of the judge counts as none shows.
- Added 2026-12-24, with issue 101: what the same review found and the change does not settle.
  A fall between the principal directions is not followed, of which section 13.8 has an
  example that is two inequalities away from the first example of the issue. A result that was
  right can end lower and not converged, which kind A of line 3 allows. And nothing bounds the
  number of steps that come from a search but the limit of steps of the refinement.
- Changed 2026-12-24, with issue 101 and before any case of its bar was run: between the two
  ends of a result that left, a feasible point that the judge finds beside one end counts
  beside the other as well, where it is within 1e-7 of that end and exactly feasible there
  (`fall_between` of `validation/optimizer_left_results.py`). Line 2 of the bar compares the
  lowest exactly feasible point within 1e-7 of each end, and the script took what two
  separate searches found for them: on three results of the family `box` that had moved by
  less than 1e-7 it read the difference of those searches, 6e-22 to 2e-17, as a rise. The
  verdict of the judge now has the point that it measures from (`Verdict.measured_from` of
  `validation/optimizer_oracle.py`). No line of the bar changes.
- Changed 2026-12-24, with issue 101 and before any case of its bar was run: where a new end
  violates a constraint within the tolerance and the judge finds no exactly feasible point
  beside it, the script moves every constraint that the end violates to it and measures both
  ends on that problem (`measured_on` of `validation/optimizer_left_results.py`), as the bar
  already does for an old result that violates one. Three results of the family `box` failed
  as not to be measured, each with a new end that violates a bound by 2e-17 or less. No line
  of the bar changes.
- Changed 2026-12-24, by the second review of the change for issue 101 and before any case of
  its bar was run: the script moves the constraints to a new end only where that end violates
  them by no more than rounding, one rounding error of each variable times the gradient of the
  margin and eight of its terms (`is_off_by_rounding` of
  `validation/optimizer_left_results.py`). As the entry above had it, any violation within
  1e-7 was moved to, which credited a new end below a weak bound with what its violation
  buys. What is beside the old result is taken from the problem before the move, and a call
  of the batteries is measured as a result is (`measured_on`). A new end that violates a
  constraint by more than rounding and has no feasible point beside it fails as not to be
  measured, and is worked by hand.
- Added 2026-12-24, with issue 101: what the second review found and the change does not
  settle. The first move of a search that gives a lower point is taken, however little lower,
  and on problems that the review made the refinement then takes steps that each lower the
  cost by rounding, to its limit of steps: taking the lowest point over all moves, or the
  steps to the least first, would end those runs, and is proposed to the maintainer with a
  limit on the steps that come from a search. A search ends with its first part where the
  start of the move itself is not restored, which the review counted in 12% to 75% of the
  searches of five seeded families. And the second example of the issue is
  left only where its variables are zero at the start.
- Added 2026-12-24, with issue 101: the third review of its change found no fault in what the
  script of the bar computes, and left one question open. Where the script moves a
  constraint to a new end that violates it by rounding, the move adds the multiplier times
  the move to what the end is credited with. On the seeds of the third review, at 29 of 157
  such ends of the four families of the issue, the cost of the end itself is below the
  lowest exactly feasible point within two spacings of it by more than counts, by 9e-23 to
  4e-20: that is what the violation may have bought, whatever is moved. The move is kept:
  the old result is measured on the same moved problem, and no result was shown to be sorted
  wrongly. Having the judge try the neighbouring floats of a point that it cannot step onto
  a constraint, which the third review proposed, could take the place of the move on those
  seeds, and is left to the maintainer with the other proposals for the judge.
- Added 2026-12-24, with issue 101: the first rehearsal of its bar, at `bfc8424` on seeds from
  10,000,000 on, failed on five results of 399,630, one each of `box` and `saddle` and three
  of `shared`, each by a move of the search that is shorter than 1e-7. Section 13.8 of
  `docs/validation.md` has every case and the five worked by hand. No case of the bar had
  been run.
- Changed 2026-12-24, by the maintainer after that rehearsal and with its first two failures
  at hand: (1) a step to the least of the model along the directions that curve upward is a
  move only where it moves a scaled variable by more than 1e-7, from which a step of `refine`
  counts, whatever the slope comes from. The maintainer's change of the same day had made
  that 1e-9. (2) A point counts as lower from the lowest feasible point that is known within
  1e-7: the point, the point of the proof, and the end of the step that (1) no longer makes.
  (3) At each part of a move that is longer than 1e-7, one Newton step along the directions
  that curve upward, with the second derivatives and multipliers of the proof and the
  gradients at the part, kept if it is lower: the second example of the issue, with every
  variable from 0 to 1, stayed converged at its saddle without it. (4) The lowest point over
  all the moves is taken, with the step along all the directions that curve upward first,
  and `refine` takes 30 steps that come from a search and no more, ending then with the
  message of its limit of steps. The maintainer's own version of the rule lost the same two
  results and keeps both with (1).
- Added 2026-12-24, with issue 101: one part of the search that the decision above does not
  have, for what the rehearsal showed after it. A point within 1e-7 of the given one is no
  point to move to where it takes a variable off its limit, whatever steps that get nowhere
  are allowed: two results of `shared` took such a step, the ordinary step put the variable
  back, and the end was 2.3e-8 from where it had been and 1.4e-15 higher by the feasible
  points beside it, which fails line 2. It is not among what the maintainer decided, and is
  put to the maintainer with the pull request. A second part was tried and left out: to pass
  over a part of a move that takes a variable off its limit by less than 1e-9, which
  `_on_limits` puts back, where the search now ends. Six results of `tangled` that left their
  saddle for a point with a slope of 0.016 along their constraint showed the gap, and the
  Newton step of (3) settles them without it. Of five other results that it changes among
  the new ends of that case, four end lower and one goes to the 30 steps of a search. On
  10,000 sample starts it changes three: it moves one right result 1.3e-10, and it leaves a
  result of `curved` and of `mixed` that has a lower point within 1e-4 for a converged point
  2.2 lower. It is proposed to the maintainer for a change of its own.
- Changed 2026-12-24, by the maintainer after the first rehearsal: what the judge finds
  beside one end of a result counts beside the other at every radius, and not only within
  1e-7, where it is within 1e-4 of the point that the other end is measured from and exactly
  feasible on its problem (`with_the_points_of` of `validation/optimizer_left_results.py`).
  The verdict of the judge keeps the lowest point that it found within each radius
  (`Verdict.found`). The second example with every variable from 0 to 1 is a seventh row of
  the table of line 5, and a family of it, `bent` (`bent_way_problem` of
  `validation/optimizer_problems.py`), is run for the record: a saddle of it that is verified
  at its start is counted and fails no line. No line of the bar is worded otherwise.
- Added 2026-12-24, with issue 101: what the first rehearsal showed and the change does not
  settle. `_tangent_moves` takes a point for stationary where a coupling of rounding size to
  a level direction hides the curvature and the slope of the direction beside it: `b879d2a`
  verifies such a point with a slope of 0.016 left, and the search of this change is what
  leaves it. Of 7,045 converged results of 9,000 starts of `tangled`, 147 have more than
  1e-4 of the gradient unbalanced at the end itself at `b879d2a`, and 152 of 6,995 with the
  change as it was rehearsed. It is proposed to the maintainer as an issue of its own.
- Corrected 2026-12-24, with issue 101: section 13.8 gave the second review's counts of
  searches that end at once as searches whose start is not restored. They are the searches
  whose first part is no trial, whatever the reason, and on the fewer seeds where the review
  asked why, the start is not restored in 321 of 521. The counts are in a comment on issue
  129, as the maintainer asked.
- Corrected 2026-12-25, by the sixth review of the change for issue 101: the second minimum of
  the seventh example of section 13.8, for `u` above zero, has `w` on its limit and `v` 6.4e-7
  short of its own, at a cost 1.4e-14 above the least. The table, a comment of the script and
  two of the tests put it where `v` is on its limit too, 2.2e-13 above the least, which is
  the minimum of the example without its coupling and no minimum of the example. The test of
  the example now takes either minimum, and the script holds the example to one multiplier.
- Changed 2026-12-25, with issue 101 and before any case of its bar was run: no line of the bar
  is asked of the family `bent`, which the maintainer had asked to have counted for the
  record. As it was first committed the script held the starts of that family that are no
  saddles to lines 1 to 3. The refinement is told that the variables of the family run from
  0 to 1 and takes the rounding of a margin from terms of that size, a thousand times and
  more those of the problem, from which the judge takes it: one result of 400 sample seeds,
  and two of 240 that the sixth review drew, end at the cost of the closed form, off their
  bound by more than the judge takes for rounding, and are not to be measured. Such a result
  is listed, and the case does not fail. The same question for the four families, where one
  result of the samples is not to be measured, is with the maintainer.
- Changed 2026-12-25, by the sixth review of the change for issue 101 and before any case of
  its bar was run: whether a step to the least of the model moves a scaled variable by more
  than 1e-7 is asked of the step as the model gives it, before a limit cuts it
  (`_principal_moves`). As it was committed at `8639c6b` the step was cut first, and the
  sixth example of section 13.8 with the limit of one variable 5e-8 beyond its start was
  converged at the start again, where the change as it was rehearsed leaves it. A step that
  a limit cuts short puts a variable on its limit and is no polish. This is a reading of the
  maintainer's point (1), and is put to the maintainer with the pull request.
- Added 2026-12-25, with issue 101: what the sixth review measured of the maintainer's points
  (3) and (4), which stay as decided. Against the change as it was rehearsed, on 11,800
  starts of eight families, 10 results lose their convergence and 2 gain it, each of the 10
  where `b879d2a` had a lower point; the 30 steps of a search end one problem of the review
  at its least, not converged. And a right result is lost on two of 150 more starts of one
  problem of `weak`, with the change as it was rehearsed too: a step of the search to a
  point that is lower by less than counts, after which the moves are refused as issue 129
  has it. That is put to the maintainer, who asked to be asked of a right result that is
  lost for another reason than those of the first rehearsal.
- Changed 2026-12-25, by the seventh review of the change for issue 101 and before any case
  of its bar was run: the step to the least of the model is asked for its 1e-7 without what
  would take a variable that is on a limit past it, and as before without the cut of a limit
  further along (`_principal_moves`, `_inward`). As it was committed at `fff6b88` the step
  was counted with those components, which no move has: a result 1.6e-8 from its least,
  converged at `b879d2a` and at `8639c6b`, was left for a point 1.2e-8 away, which the
  script of the bar fails by line 3. This completes the reading of the maintainer's point
  (1) that the sixth review began, two entries above, and is put to the maintainer with the
  pull request.
- Added 2026-12-25, with issue 101: two things that the seventh review found outside its
  commit, which are left as they are and listed for the maintainer. What a limit leaves of
  the model's step is not the least of the model with that variable held, so that a result
  within 1e-7 of its least can still be left for a nearer point: 1,160 of 10,000 starts of a
  generator made for it, at `8639c6b`. And the judge measures each of two ends from a
  feasible point of its own, and where the cost is of 1e-16 it found a lower point beside
  the end that is nearer to the least: one start of that generator fails line 3 so.
