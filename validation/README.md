# Validation against reference codes

BForge is compared with SIMSOPT, with PROCESS and with cfspopcon. None is a dependency,
and no reference code runs in the tests or in CI. Of this folder the tests use what needs
none: `tests/test_makegrid.py` loads `stellopt_coils_reader.py` for the texts that it
holds, `tests/test_validation_scripts.py` loads and runs scripts of the batteries of the
optimizer, and other tests read files of `validation/data/`. `docs/validation.md` records
each comparison, and the tests hold the numbers that the reference code printed. Two kinds
of script compare with no reference code: the scripts that evaluate published numbers or
`bforge`, and the batteries of the optimizer, at the end, which run `bforge` on random
problems.

## Setting up

```bash
tools/setup_reference.sh
```

This installs SIMSOPT, PROCESS and cfspopcon at their pinned versions into
`.reference/`, which git ignores, and makes `.reference/papers/` for the sources of
`validation/papers.md`. The versions are at the top of the script and in sections 1, 4
and 16 of `docs/validation.md`.

## Running a comparison

1. Write the case and its tolerance into `docs/validation.md` first. A tolerance that is
   set after the result is known makes the comparison a consistency check, and the
   document must then call it one. A new section or numbered subsection gets its label
   with its heading, and is cited by that label from then on: `CLAUDE.md` says how, under
   "Reference codes and sources".
2. Put the script in this directory. It prints what the reference code computes and
   takes nothing from `bforge`.
3. Run it with the reference code's interpreter, for example
   `.reference/simsopt_env/bin/python validation/simsopt_tape_strain.py`.
   `stellopt_coils_reader.py` needs no reference code but gfortran, with which it
   compiles the program beside it: `python3 validation/stellopt_coils_reader.py`.
4. Copy the printed numbers into the test, with a comment that names the script and the
   section, by its label if it has one, and assert the tolerance of step 1.
5. Record the result in `docs/validation.md`.

## Data of other projects

`data/` holds a file that a comparison reads where the reference code and BForge must
read the same numbers. Each is the file of its source, or lines of it, unchanged, and
`data/README.md` names the source and carries its licence.

## Audits of sources

`audits/` holds the source sheets that the `source-auditor` agent writes, one for each
audit of a source. Section 10 of `docs/validation.md` says what they found. The scripts a
sheet names are beside it in `audits/<sheet>_checks/`, and each says in its docstring how
to run it. They pass the same checks as the scripts below. What they produce, page renders
of the sources included, goes to `output/audits/`, which git ignores.

## Scripts

| Script | Reference code | Section of `docs/validation.md` |
|---|---|---|
| `simsopt_coil_force.py` | SIMSOPT | 4 |
| `simsopt_winding_pack.py` | SIMSOPT | 5.1 |
| `simsopt_inductance.py` | SIMSOPT | 6.1 |
| `simsopt_coil_set.py` | SIMSOPT | 7.1 |
| `simsopt_tape_strain.py` | SIMSOPT | 8.1 |
| `simsopt_swept_packs.py` | SIMSOPT, on the coils of NCSX, HSX and W7-X that it ships. It writes `output/simsopt_swept_packs.json`, which `clearance_lines.py swept` reads | 12.8 |
| `process_rebco.py` | PROCESS | 8.2 |
| `process_quench.py` | PROCESS | 11.3 |
| `process_coil_spacing.py` | PROCESS | 21.1 |
| `simsopt_stage_two.py` | SIMSOPT | 14.2 |
| `simsopt_coil_order.py` | SIMSOPT | 14.4 |
| `stellopt_coils_reader.py` | The statements with which STELLOPT reads a coils file, in `stellopt_coils_reader.f90` | 15.2 |
| `simsopt_makegrid.py` | SIMSOPT | 15.3 |
| `cfspopcon_reactivity.py` | cfspopcon | 16 |
| `simsopt_surface_radii.py` | SIMSOPT | 20.1 |
| `simsopt_published_coils.py` | SIMSOPT, on the published coils of Wechsung et al., which it reads from `.reference/wechsung_2022_coils/`. Those coils are not committed, and no test holds what it prints | 19.1 |

## Scripts that evaluate published numbers or `bforge`

Twelve scripts run with the project's interpreter, from the root of the repository, and
run no reference code. `stellaris_sudo_ratios.py` evaluates the limit of Sudo
et al. with the numbers of a published table, and takes from `bforge` only the
reactivity, for the profile of the helium ash, and does not evaluate the plant.
`other_coil_sum_error.py` measures the error of a sum of `bforge` against a closed form.
`thin_conductor_derivatives.py` measures the derivatives of a field of `bforge` in reverse
mode against those in forward mode.
`winding_pack_tangential.py` measures a field of `bforge` against a bundle of filaments,
which it takes from `stage_two_coils.py`, below. `twisted_bar.py` evaluates a closed form
for a field that `bforge` leaves out, with a field of `bforge` in it, against bundles of
filaments of its own.
`process_force_form.py` evaluates the form with which PROCESS scales the force on a coil
beside that of the plant, at the point whose printed numbers the tests of the plant hold.
`w7x_plant.py` evaluates the coils of Wendelstein 7-X, which it reads from
`.reference/papers/`, against numbers of VMEC, of a paper and of PROCESS, and runs the
correction loop on a plant around them. It takes the plant and the loop from
`tests/test_fidelity.py`. Each of its modes takes a few minutes at the most, but for `direct`,
which takes about 20 minutes and 10 GB, and `grids`, which takes about 25 minutes and 5 GB.
`axis_scan.py` compares the magnetic axis of `bforge` on coil sets drawn at random with closed
field lines that SciPy finds through a field of its own, and `axis_from_circles.py` goes by
`optimize` from the starting circles of the stage-two case, which have no axis, to coils with one.
They take nine minutes and two. `clearance_lines.py` times the clearance between winding
packs and its gradient, each case in a process of its own, scans the clearance of one
coil that is moved past another for the largest change of its derivative, prints the
distance between the starting coils of section 19.2 and their bend radius with every
bit, counts the winding packs that overlap like a plus sign and have a positive
clearance, prints the gap between the eighteen coils of section 20.5 with more points on
a coil, and prints how far the corners of two twisting winding packs are from their
pieces, how much larger the gaps beside those winding packs are than the distances to
them, and how far the place that the search of a line finds in a twisting winding pack
is above the lowest place of the line. Its `in_plane` counts the gaps at which the
clearance of two crossing circles without sides leaves its closed form, where a line of
one circle lies in the plane in which two pieces of the other end. Its `swept` prints the
clearances of the coils of
NCSX, HSX and W7-X beside the distances between their swept winding packs, which
`simsopt_swept_packs.py` takes with SIMSOPT and writes to
`output/simsopt_swept_packs.json`: run that script first. Its `cost` and its `search`
call private functions of `src/bforge/clearance.py`, the first so that
the coils of a part of a set are taken against all of them, as `stellarator_coils` takes
them, and the second for the pieces of one coil and the gap of a place to them. `cost`,
`slope`, `pinned`, `finer`, `corners`, `beside`, `swept` and `in_plane` run on another
revision of
the package too, given with `PYTHONPATH`, which is how two revisions are compared. `cost`
takes three minutes, `finer` five and the other modes less.
`w7x_coil_spacing.py` evaluates the gap between the coils of Wendelstein 7-X with their cases, for
a design of four times their size, against a sampling of their surfaces in NumPy, and the plant's
`coil_coil_gap` against both. It takes the coils from `w7x_plant.py`. Its mode `table` takes
up to 4.6 GB. Its modes `notebook` and `finer` take the six numbers of those coils that
`examples/net_electric_power_sensitivities.ipynb` has, at the winding pack where the smallest
plant of that notebook ends: `notebook` on the grid of the coils that the notebook's numbers
are from, and `finer` on two finer ones. Both print each pass with the plant against the coils
themselves, and `notebook` also prints that plant from other starts and for other net powers.
Both run the code cells of the notebook, from which they take the plant and its problem.
`notebook` takes 8 to 13 minutes and up to 3.0 GB, and `finer` 28 minutes and 5.4 GB.
`field_line_turning.py` follows the field lines of a wire and a uniform field across it, which
have a closed form, with `poincare_section` and with the same method written out in NumPy, and
counts the lines that turn back in their toroidal angle and still have a point, with each of
the conditions that end a line and without them. Its `bits` and
`compare` set the sections of two revisions of the package side by side, each given with
`PYTHONPATH`, and its `alone` those of lines that are followed together and one by one. Its
`finer` follows the lines of one of those sections, in the field of a loop and a wire, with
coarser and with finer steps. It takes
the fields of `tests/test_field_line.py`, which it loads by its path. Its `coarse` follows
6,600 lines at 402 numbers of steps and takes four minutes, and its `around` follows lines that
start beside the point without field, with and without a part of the field along the wire, and
with such a part the lines of `scan` that turn back.

| Script | What it evaluates | Section of `docs/validation.md` |
|---|---|---|
| `stellaris_sudo_ratios.py` | The Sudo limit at the points of Table 5 of Lion et al. (2025), with each power that the paper prints or that its balance gives | 2.3 |
| `other_coil_sum_error.py` | The sum for the field of another coil, against the closed form of a circular loop | 9.7 |
| `thin_conductor_derivatives.py` | The derivatives of the self-field and of the self-force of a coil in reverse mode, against forward mode and a central difference, for conductors down to 1 µm | [`validation-reverse-mode-of-a-thin-conductor`](#validation-reverse-mode-of-a-thin-conductor) |
| `winding_pack_tangential.py` | The field along the tangent of one coil in its own conductor, where the field of each cross-section peaks, against that of a bundle of filaments that fills the conductor | 5.2 |
| `twisted_bar.py` | The field along its axis that a straight bar has because it twists, over its surface | 19.4 |
| `process_force_form.py` | The largest force and the stress of `helias_5b` by the form of PROCESS and by the plant, against what PROCESS prints | 7.3 |
| `w7x_plant.py` | The magnetic axis, the stored energy and the current of the coils of W7-X, the plant against them and against two sets of made-up coils at other winding packs, the optimum of the loop around them, the gaps between winding packs, which coil bears the most at each optimum, the loop where that changes, and the plant's gap between neighbouring coils on the made-up coils | 20.2, 20.4 to 20.6, 21.2, 21.3 |
| `w7x_coil_spacing.py` | The gap between the coils of W7-X with their cases at four times their size, by `coil_coil_clearance` and by a sampling in NumPy, and the plant's `coil_coil_gap` against both; and the six numbers of those coils in the notebook of `examples/`, with the smallest plant that the notebook finds | 21.4, `validation-notebook-coils-and-quench-limit` |
| `axis_from_circles.py` | `optimize` from circles to coils with a magnetic axis and a given field strength | 20.7 |
| `axis_scan.py` | The magnetic axis and the field strength along it on 800 coil sets drawn at random, against closed field lines of SciPy | 20.8 |
| `clearance_lines.py` | The time and the memory of a clearance between winding packs and of its gradient, the largest change of its derivative as one coil passes another, two quantities of the coils of section 19.2 bit for bit, the overlaps like a plus sign that have a positive clearance, the gap between the eighteen coils with more points, the gaps from the corners of twisting winding packs to their pieces, the gaps beside those winding packs against the distance to them, the clearances of the coils of NCSX, HSX and W7-X against the swept winding packs of `simsopt_swept_packs.py`, how far the place that the search of a line finds is above its lowest place, and the gaps at which the clearance of two crossing circles without sides leaves its closed form | 12.5, 12.8, 20.5, [`validation-a-line-in-the-plane-of-an-end`](#validation-a-line-in-the-plane-of-an-end) |
| `field_line_turning.py` | `poincare_section` on the lines of a wire and a uniform field across it, against their closed form and against the same method in NumPy with and without the conditions that end a line; and the sections of two revisions bit for bit | [`validation-field-lines-that-turn-back`](#validation-field-lines-that-turn-back) |

## Batteries of the optimizer

The scripts whose names begin with `optimizer_` run `optimize` and the refinement that
follows it on random problems, with the project's own interpreter and from the root of
the repository, for example
`uv run python -W ignore validation/optimizer_degenerate_starts.py curved`. Unlike the
scripts of the first table they import `bforge`. What they take from nowhere in `bforge` is the
judgement of a result, which is SciPy's SLSQP from many starts. They are consistency
checks, and section 13 of `docs/validation.md` says what each found. A seed names the
same problem only while the order of the random draws in a script is kept.
`optimizer_differential.py` builds variants of `src/bforge/_active_set.py` by replacing
text, or as the module was at a revision, into `output/optimizer_variants/`, and stops if
a text is no longer found once. `optimizer_before_after.py` runs the batteries with every
call made two ways and writes both results to `output/optimizer_before_after/`: with two
shares of the iteration limit, with the refinement of a revision, with the whole
package of a revision, which it writes there with `git archive`, or with that package
and the one checked out each taking every second derivative forward over reverse,
whatever the number of variables, after which it runs `optimizer_coil_size.py` three
times the same two ways. Its `split` comparison does the last without the coils, and
with the numbers of variables that the two packages take at once replaced by an eighth
of them: it is written for the change of issue 82, and stops for a revision or a
working tree whose texts are others.
`optimizer_further_starts.py` has a battery of its own, `edge`, for which it replaces what
`optimize` gives SLSQP where the margin of a constraint is not finite, and its `bar` reads
the pairs that `optimizer_before_after.py all` kept for a comparison: run that first.
`optimizer_turned_results.py` compares the refinement with itself at a revision on seven
families of problems, four of them drawn around points that a constraint holds weakly. It
judges every result that turns from not converged to converged, and fails if one of them
does not meet the bar of section 13.7 of `docs/validation.md` or if any other result
changes.
`optimizer_left_results.py` compares it so on those families and five more, judges every
result that leaves a point at which it was converged, and fails if one of them does not meet
the bar of [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima),
but in the family `bent`, which it runs for the record.
It keeps the result of the revision for every start, and what the judge found, in
`output/optimizer_kept/`, in a folder named after the module at the revision
(`optimizer_kept.py`): a second run reads them and asks the judge only of what has changed,
and a run against the revision that is checked out keeps that state before a change is made.
Deleting the folder makes the next run compute everything again.
`optimizer_gained_and_lost.py` compares it so on the same families for a change after which
many runs end elsewhere: it counts the results that are gained and lost, judges those that
are lost or that moved by more than 1e-7 and every converged result of its first seeds, and
keeps what it computed in a folder of its own beside those. Of those first seeds it lists
each result that has a lower point within 1e-4 where the result of the revision had none,
with what the cost first rises by on the straight way to it. Where a result is converged
both times at the same point, it compares the ends of the ranges of its multipliers one by
one. Its mode `total` adds up the
outputs of the families, and the table of a `moved:` comparison of
`optimizer_before_after.py`, and fails if they do not meet the lines that their counts decide
of the bar of
[`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement).
`optimizer_coil_size.py` is no battery: it runs `optimize` once on a set of coils, with
their coefficients as one array of variables, and takes minutes.
`optimizer_range_ends.py` runs no optimization: it calls the search for an end of the
range of a multiplier, a private function of `src/bforge/_active_set.py`, on random linear
programs, and its judgement is exact rational arithmetic. It fails if a value is a wrong
number. `optimizer_range_units.py` calls the function that writes those programs,
`_multiplier_ranges`, at points written so that every number is exact, with constraints
and variables in units far apart and with pulls on the limits that change by sums that
cancel. Its judgement is exact rational arithmetic too, and it fails if an end is a
wrong number.

`stage_two_optimization.py` is no battery: it makes one call of `optimize`, on the
published stage-two case of Wechsung et al. with `stellarator_coils`, and times it. Its
`start` takes seconds and optimizes nothing. Its `cost` optimizes nothing either and
takes 3 minutes on a machine of 18 GB, with a footprint of 10 GB: one evaluation of the
second derivatives of the flux takes 25 s there. It took 77 minutes while `optimize`
took those second derivatives along 32 variables at a time, when one evaluation held
26 GB and took 18 minutes. Its `optimize` then took 20 minutes for every step of the
refinement, whose number it therefore takes beside the iteration limit, and keeps the
coils it finds in `output/stage_two_optimization/`: section 19.2 of
`docs/validation.md` says how the time of the run was bounded, and what a step costs
since. Its `second_derivatives` evaluates the second derivatives of the flux once and
keeps them there too, and with a revision it does so with `optimize` of that revision
and compares the two: at a revision before issue 82 that one evaluation is 20 minutes
and 26 GB. Run it with
`.venv/bin/python`, not through `uv run`, where the memory of the process is to be read
by `/usr/bin/time -l` as well. `stage_two_coils.py` evaluates `bforge` on the published
coils, which it reads from `.reference/wechsung_2022_coils/` as
`simsopt_published_coils.py` does, and on the coils that the run keeps: their comparison
with the published ones, the multipliers of the two bounds that hold them, and the two
checks of sections 19.3 and 19.4 with bundles of filaments. Each of its modes takes a
minute or less.

`coil_recovery.py` is no battery either. It runs the recovery of circular coils that
`tests/test_coils.py` asserts, which it takes from that file, from other starts, with
the variance of the speed bounded and with the first harmonics of the speed held by
equalities, and prints the eigenvalues of the second derivatives of the squared flux at
the loops and where a search ends as the refinement sees it, for which it calls private
functions of `src/bforge/_active_set.py`. A run takes about half a minute.

| Script | What it runs | Section of `docs/validation.md` |
|---|---|---|
| `coil_recovery.py` | `optimize` on the recovery of circular coils from their normal field on a torus, by itself | 18.2 |
| `optimizer_assemblies.py` | `optimize` on smooth and on polynomial problems | 13.2 |
| `optimizer_generic.py` | `optimize` on random quadratic problems, one family with a steep variable | 13.2 |
| `optimizer_end_to_end.py` | `optimize` on convex problems in physical units, against an enumeration of the conditions for a minimum | 13.2 |
| `optimizer_stress.py` | `optimize` on convex, nonconvex, degenerate and larger nonlinear problems | 13.2 |
| `optimizer_before_after.py` | The batteries with every call made two ways, and the table of the pairs | 13.2, 13.5, 13.6, [`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement) |
| `optimizer_further_starts.py` | `optimize` where a constraint has no value past an edge, the starts from which SciPy's search raises, the results reported infeasible where a feasible point exists, and the bar of the change for issues 53, 109 and 122 | [`validation-further-starts-and-undefined-constraints`](#validation-further-starts-and-undefined-constraints) |
| `optimizer_coil_size.py` | `optimize` on a stage-two problem of a generic target, at the size of a coil set | 13.6 |
| `stage_two_optimization.py` | `optimize` on the published stage-two case of Wechsung et al., with the time and the memory of its two stages | 19.2 |
| `stage_two_coils.py` | `bforge` on the published coils of that case and on the coils that the script above keeps, against the published log and what `simsopt_published_coils.py` printed, the rotational transform on the axis of the published coils, and the field of bundles of filaments on the coils found | 19.1 to 19.4, 20.1 |
| `optimizer_range_ends.py` | The search for the ends of the ranges of the multipliers, on programs made the way those are, against exact rational arithmetic | 13.6 |
| `optimizer_range_units.py` | The ranges of the multipliers at points whose units are far apart or whose pulls cancel, against exact rational arithmetic | 13.6 |
| `optimizer_degenerate_starts.py` | The refinement from beside degenerate stationary points | 13.3 |
| `optimizer_turned_results.py` | The refinement against itself at a revision, with every result that turns to converged judged | 13.7 |
| `optimizer_left_results.py` | The refinement against itself at a revision, with every result that leaves its point judged, and the examples of issue 101 | [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima), [`validation-the-judge-after-issue-101`](#validation-the-judge-after-issue-101) |
| `optimizer_kept.py` | What a bar keeps between its runs | [`validation-the-judge-after-issue-101`](#validation-the-judge-after-issue-101) |
| `optimizer_gained_and_lost.py` | The refinement against itself at a revision, with the results that are gained and lost counted, those that are lost or moved judged, and the ends of the ranges compared where a result stayed at its point | [`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement), [`validation-one-definition-of-balanced`](#validation-one-definition-of-balanced) |
| `optimizer_differential.py` | The refinement against itself with one rule changed, or as at a revision | 13.4, 13.5 |
| `optimizer_oracle.py` | The judges of a result, with and without feasibility slack | 13.1 |
| `optimizer_exact_bound.py` | The proof in rational arithmetic that nothing feasible near a point is much lower than it | 13.7 |
| `optimizer_problems.py` | The random quadratic problems of the last three | 13.1 |

## Sampling of the deviations of the coils

`deviation_sampling.py` imports `bforge` too, and runs from the root of the repository:
`uv run python validation/deviation_sampling.py`. It draws coil sets whose coils deviate
from their design with the covariance that the source of the kernel prints, and sums
their fluxes, with the functions of `tests/test_deviation.py`, which it loads by its
path. It is no validation: section 17.3 of `docs/validation.md` gives what it prints as
reported only. It takes a few minutes.

| Script | What it runs | Section of `docs/validation.md` |
|---|---|---|
| `deviation_sampling.py` | The mean flux of sampled coil sets for other seeds and larger deviations, and `curve_set_deviation_sensitivity` against the number of points on a coil | 17.3 |
