# Validation of the release-1 plant model and of the release-3 coil models

Sections 1 to 3 are about the plant model of release 1. Sections 4 to 8 compare the
coil models of release 3 with SIMSOPT, with a bundle of filaments and with a solenoid.
The comparisons with SIMSOPT, in sections 4, 5.1, 6.1, 7.1 and 8.1, are validations:
their tolerances were written down before SIMSOPT was run. The comparison with a bundle of
filaments, in section 5.2, is a consistency check: its tolerances were set after the
results were known. So is the comparison with a solenoid, in section 6.2: the
tolerance fixed for it in advance was not met, and the one it has now was set after
the result was known. Section 7.2 compares a stack of turns with a thin solenoid at
tolerances fixed in advance, and says what that does and does not put at risk. The
comparison of the plant's stress with PROCESS, in section 7.3, is a consistency check, and
the plant's stress is 10% below that of PROCESS since pull request 10.
Section 8 is about a high-temperature superconductor. The comparison of the critical
current of REBCO with PROCESS, in section 8.2, is a validation of the arithmetic and
not of the fit, the comparison with the conductor of the thesis that the fit comes
from, in section 8.3, is a consistency check. That section also reports that the
thesis plots its fit with another critical temperature than it prints. Section 8.4
says what the fit does not show: it cannot validate the coils of Stellaris. Section 8.5
compares it above 20 T with two slides of the maker of the tape. At 4.2 K it is within the
tolerance of the first by the scale that was fixed, and the verdict against the second is
open. At 50 K it is too high. Section 9
holds what the docstrings point to and sections 1 to 8 do not say: where a source takes
its numbers from, how it compares with other sources and codes, the size of an error
that a docstring used to state, and what the gradient of a function is where the function
returns `nan`. Section 10 reports an audit of the sources of the fits and tables of
constants. Section 11 is about the protection of the coils against a quench: the
properties of copper and helium that it takes and those it sets aside, the heat balance
against two independent integrations, which are consistency checks, and the comparison
with PROCESS, in section 11.3, which is a validation: its tolerances were written down
before PROCESS was run. Section 12 is about the clearances between coils and to the
plasma and about the smallest bend radius: closed forms, the pieces that stand for a
winding pack against the pack itself, and the exact minimum on the same samples, all at
tolerances that were committed before the functions and their tests were written. Its
section 12.6, on the points that are sampled, is a consistency check. Section 13 is
about the optimizer of release 1: the batteries of random problems that its tests came
from, a judge of their results that has no feasibility slack, and what they settle of
issues 13 and 38. They are consistency checks. Its section 13.6 is about `optimize` at
the size of a coil set, which release 3 needs: the batteries before and after, at a
criterion fixed in advance, and a stage-two problem of a generic target, which is a
consistency check. Section 14 is about the plasma boundary, the symmetry of a
stellarator, the field of a coil set at given points and the squared flux through the
boundary: closed forms, and SIMSOPT on the boundary and at the starting coils of a
published coil optimization, all at tolerances that were committed before the functions
and their tests were written. Its section 14.2 says what of the reference side was
known when they were fixed. Section 15 is about the coils files of MAKEGRID: the fit of
a curve to the points of a coil against closed forms, the reader against the statements
with which STELLOPT reads such a file, compiled into a program of their own, and both
against the loader of SIMSOPT on a coil of STELLOPT. They are validations: their cases
and tolerances were committed before the functions and their tests were written and
before either reference was run. Section 2.3 compares the plant's Sudo density limit at
the two design points of Stellaris with the ratios that the paper prints, at tolerances
that were committed before the plant was evaluated at the second point: a validation at
that point, and a consistency check at the first, whose result was worked out before.
Section 16 checks the values of cfspopcon that a test of
the reactivity holds against cfspopcon itself, at a tolerance that was committed before
its script was run. Section 17 is about the sensitivity of the squared flux
to deviations of the coils from their design: a closed form for rigid shifts, the
covariance of the deviations as its source prints it, and the mean over sampled coil
sets. They are validations: their cases and tolerances were committed before the
function and its tests were written. Section 18 is about the assembly of a coil set of a
stellarator: each of its quantities against the functions of the sections above, called
on every coil of the torus, and against closed forms on two coaxial loops, and the
circular coils that `optimize` must recover from the normal field that they produce on a
torus. Its cases and tolerances were committed before the assembly and its tests were
written and before any of it was run. One of them is not met: a coil of order 2 ends
1.1e-6 m from the circle, where the tolerance is 1e-6 m. Section 18.2 says why, and
adds a run with the variance of the speed of the coil bounded, which is a consistency
check. Section 19 is about the published coil optimization of Wechsung et al.: the
functions of `bforge` at the published optimum against the published log and SIMSOPT,
and `optimize` on the published case from its start, at the tolerances of the plan of
pull request 9, which were committed before either was run, and two checks on the coils
that `optimize` finds, which are consistency checks. The published coils have no
licence and are not committed, so that no test holds the comparisons of that section.
Every tolerance of its sections 19.1 and 19.2 is met, with coils that are the published
ones within a millimetre, and `optimize` does not report their minimum as verified. Of
the two checks, the expectation of section 19.4 is not met: the field along the tangent
of a bundle of filaments that fills the conductor of a coil is up to 0.028 of the field
of that bundle where the field of a coil peaks, where pull request 3 had bounded it at
0.01 on another coil. The model of the conductor has a part of that field, and the peak
field of a coil is off by 5.1e-4 of itself at the most for the rest. Section 20 is
about the loop that corrects the plant's models of its magnets from a coil set: the numbers
of the coil set against closed forms, the plant against the coil set, and the loop against
optima that are found otherwise. They are consistency checks, but for two radii that are
compared with SIMSOPT. Its section 20.4 is about the coils of Wendelstein 7-X, and is a
validation: their magnetic axis is within 0.5 mm of the one in an input of VMEC, and their
stored energy within 37 MJ of a published 600 MJ. Three of its tolerances are not met: with one
calibration the plant's force, peak field and inductance are up to 4.3%, 2.9% and 0.104% too low
at other widths of the winding pack, which the loop does not need. Its section 20.8 tests on 800
coil sets drawn at random that the closed line along which the field strength is taken is a
magnetic axis. Its case and tolerances were committed before its script was run, and all are met.
Section 21 is about the gap between neighbouring coils, which the plant has since issue 104:
PROCESS on `helias_5b`, closed forms on coaxial loops, the plant against the eighteen coils of
section 20.2, and the coils of Wendelstein 7-X at four times their size. Its cases and tolerances
were committed before its functions were run on them and before PROCESS was run for it. The
comparison with PROCESS is a validation of the arithmetic, and its three tolerances are met. Four
of the five tolerances of the closed forms are not met. On two loops that face each other the
slopes of the gap are 3.2e-7 and 4.4e-7 from those of the spacing rule of Lion et al., where 1e-8
was allowed, at the smoothing length of those loops. On four loops with boxes whose nearest
corners are 0.5 m apart the gap is 2.4e-3 m below that with 64 points on a loop, where 1e-6 of
it was allowed, since a winding pack stands as straight pieces and lines in `coil_coil_clearance`
(section 12.8), and the two slopes of that gap and the widest winding pack miss their tolerances
with it. What the tests assert in the place of those four tolerances was set after the results
were known. The tolerances of its sections 21.3 and 21.4, on the eighteen coils and on the coils
of W7-X, are met. The section [`validation-notebook-coils-and-quench-limit`](#validation-notebook-coils-and-quench-limit)
is about the notebook of `examples/`: the six numbers that it takes
from the coils of Wendelstein 7-X at four times their size, the smallest plant that it finds with
them and with the dump of a published design, and the answers to the three questions of issue 45
on its quench limit. It is a record and no validation: its numbers were seen before it was
written, it has no tolerance, and no test holds the six numbers that the notebook has from the
coil files. The section [`validation-field-lines-that-turn-back`](#validation-field-lines-that-turn-back)
is about field lines that turn back in their toroidal angle, which `poincare_section` ends since
issue 138: a wire and a uniform field across it, whose lines have a closed form, and trials of the
maintainer on coils. It is a consistency check: the conditions that end such a line were chosen
on these cases.

`bforge.stellarator_plant()` assembles the release-1 models into one model of a
stellarator power plant. This document compares it end to end with two references
and says what the comparison does and does not show. Every number here is asserted
in `tests/test_plant_validation.py`, unless it is marked as reported only.

The two comparisons do not have the same standing.

- **The comparison with PROCESS is the validation.** Its tolerances were written
  down before the output of the PROCESS run was read.
- **The comparison with the Stellaris design point is a consistency check.** Its
  tolerances were set after the results were known, because the investigation of the
  thermal energy came first. Passing them shows that the model and the paper do not
  contradict each other. It is not a prediction that was put at risk. Section 2.3 adds
  a second design point, at which the comparison of the Sudo density limit is a
  validation: its tolerances were committed before the plant was evaluated there.

Each function is also tested on its own against its source, in the test file of its
module. Those tests are not repeated here.

## 1. PROCESS on `helias_5b`: the validation

**Reference.** PROCESS at commit `ab6f6ab7b19be51f7f8fab00b3c012729aa360c2` of
<https://github.com/ukaea/PROCESS>, on its input
`tests/regression/input_files/helias_5b.IN.DAT`. PROCESS optimizes that input and
reports a feasible point. To reproduce it:

```
git clone https://github.com/ukaea/PROCESS && cd PROCESS
git checkout ab6f6ab7b19be51f7f8fab00b3c012729aa360c2
pip install .
process -i tests/regression/input_files/helias_5b.IN.DAT
```

PROCESS is not a dependency of BForge, and its output is not in this repository: the
numbers are copied into the test from `helias_5b.OUT.DAT`.

**Method.** The plant is given, as inputs, what PROCESS found or was given: the
size, the field, the densities and temperatures on the axis, the confinement
enhancement, the reference configuration (the preset "Helias 5b" of PROCESS), the
winding pack, the radial build, the efficiencies and the loads of the plant. The
quantities below are then computed by the plant from those inputs alone, each from
the plant's own value of the quantities before it, and compared with what PROCESS
prints.

| Quantity | BForge | PROCESS | Difference | Tolerance fixed in advance |
|---|---|---|---|---|
| Plasma surface area | 1925.4 m² | 1925.4 m² | 0.00% | 0.1% |
| Line-averaged density | 2.3989e20 m⁻³ | 2.3989e20 m⁻³ | 0.00% | 0.1% |
| Coil current | 12.711 MA | 12.711 MA | 0.00% | 0.1% |
| Inductance of the coil set | 1.6408 mH | 1.6408 mH | 0.00% | 0.1% |
| Stored magnetic energy | 132.56 GJ | 132.56 GJ | 0.00% | 0.1% |
| First wall area, before openings | 2168.2 m² | 2168.2 m² | 0.00% | 1% |
| Peak field on the coils | 12.807 T | 12.807 T | 0.00% | 1% |
| Plasma volume | 1382.5 m³ | 1385.3 m³ | −0.20% | 2% |
| Room the radial build needs, inboard | 1.9830 m | 1.9830 m | 0.00% | 2% |
| Room between plasma and coils | 1.8819 m | 1.8819 m | 0.00% | 2% |
| Fusion power | 3160.5 MW | 3170.3 MW | −0.31% | 3% |
| Thermal energy | 1089.7 MJ | 1091.8 MJ | −0.20% | 3% |
| Thermal beta | 4.366% | 4.343% | +0.53% | 3% |
| Neutron wall load, average | 1.163 MW/m² | 1.209 MW/m² | −3.85% | 5% |
| Sudo density limit, line average, on the absorbed power | 1.7315e20 m⁻³ | 1.7273e20 m⁻³ | +0.24% | 6% |
| Thermal power | 3614.3 MW | 3503.2 MW | +3.17% | 8% |
| Gross electric power | 1528.2 MW | 1481.3 MW | +3.17% | 8% |
| Power lost by transport | 472.6 MW | 475.0 MW | −0.51% | 10% |
| Net electric power | 1040.6 MW | 1000.0 MW | +4.06% | 15% |

Two rows of this table did not pass as PROCESS prints them: the first wall area and
the Sudo density limit. They are compared after a conversion, described below. Every
other quantity is within its tolerance as printed.

**The inductance and the stored energy** were added with pull request 4 of release
3, from a second run of the same commit on the same input. Their tolerance of 0.1% was
fixed in the plan of that pull request, before the output of that run was read.
PROCESS scales the inductance of its preset, 1655.76 µH, by the expression of
`coil_set_inductance` with an `inductance_slope` of zero, as this comparison has it, and
takes the energy as half of it times the square of the
current of one coil, as `stored_magnetic_energy` does. The two codes therefore agree
to rounding wherever the coil current does. Eq. (51) of J. Lion et al., Nucl. Fusion 61,
126021 (2021), DOI 10.1088/1741-4326/ac2dbf, is that expression without the factor for the
winding pack.
PROCESS (`calculate_inductance` in `process/models/stellarator/coils/calculate.py`)
multiplies it by the square of the ratio of the number of coils to that of the
reference, which `coil_set_inductance` leaves out: PROCESS sets that ratio to one.
Eq. (50) of Lion et al. has the stored energy divided by the number of coils, as the
energy of one coil, where PROCESS (`calculate_stored_magnetic_energy` in the same file)
and `stored_magnetic_energy` take the energy of the whole set.

**Where the differences come from.**

- *Plasma volume.* The plant uses the volume of a circular torus. PROCESS scales the
  volume of the HELIAS configuration. The thermal energy follows the volume.
- *Thermal power, gross and net electric power.* The plant multiplies the energy of
  every neutron in the blanket. PROCESS multiplies only the neutrons that the blanket
  absorbs (`docs/decisions/release-1.md`). Otherwise it sums the same terms as
  `thermal_power` (`component_thermal_powers` in `process/models/power.py` and `st_fwbs`
  in `process/models/stellarator/stellarator.py`). The net electric power is the
  difference of the gross power and loads that are inputs here, so the same 47 MW are a
  larger fraction of it.
- *Neutron wall load.* The plant divides the neutron power by the area of the first
  wall. PROCESS, in the mode this input selects, divides 92% of it by the area of the
  plasma surface.
- *Thermal beta.* The thermal energy densities agree to six digits, so the pressure
  is the same. PROCESS divides it by the pressure of the total field, which includes
  an average poloidal field. `plasma_beta` uses the field strength on the axis. A
  poloidal field of (a / R) × 0.9 × 5.5 T = 0.40 T accounts for the 0.53%; that value
  is inferred from the printed numbers and was not traced through the PROCESS source
  beyond the line that adds the two fields in quadrature.

**Two quantities missed their tolerance as printed.** Compared with the value that
PROCESS prints, the first wall area was 2.0% above against a tolerance of 1%, and the
Sudo density limit 12.5% above against a tolerance of 6% (27.9% since the plant gives it
the absorbed power, below). In each case the cause was then looked for and found to be a
difference of definition. The conversion was identified after the miss was seen, not
before, so these two rows do not have the standing of the others: the tolerance was
fixed in advance, and the quantity it is applied to was not. The tolerances were not
widened. Each printed value was converted with other values that PROCESS prints:

- *First wall area.* PROCESS prints 2125.1 m², which is the wall less the fraction
  that its divertor covers, 42.16 m² out of 2125.1 m². `first_wall_area` documents
  that it does not subtract openings. The comparison is with the PROCESS area before
  the subtraction, 2125.1 / (1 − 42.16 / 2125.1) = 2168.2 m². The plant gives
  2168.2 m²: +2.0% as printed, 0.00% after the conversion.
- *Sudo density limit.* PROCESS evaluates the same scaling with its power lost by
  transport, 475.0 MW, and multiplies the result by its ratio of volume-averaged to
  line-averaged density, to print a limit on the volume average, 1.3542e20 m⁻³.
  PROCESS's documentation and its code disagree on that power:
  `documentation/source/fusion-devices/stellarator.md` and the docstring of
  `st_sudo_density_limit` in `process/models/stellarator/density_limits.py` call it the
  absorbed heating power, and `st_density_limits` in the same file passes
  `p_plasma_loss_mw`, the power lost by transport.
  `sudo_density_limit` is the limit on the line average, and since 2026-11-29 the plant
  gives it the absorbed power, as Sudo et al. define P (section 9.2), which in the plant
  is the power lost by transport plus the bremsstrahlung, 610.9 MW. The printed value is
  converted back with the two densities PROCESS prints, to 1.5268e20 m⁻³, and then to
  the absorbed power with the square root of the ratio of two powers that PROCESS
  prints, its total heating power given to the plasma, 607.9 MW, over its power lost by
  transport: ×1.1313, to 1.7273e20 m⁻³. The plant gives 1.7315e20 m⁻³: +27.9% as
  printed, +0.24% after the two conversions. The second conversion was chosen after the
  result was known. PROCESS's 607.9 MW is its transport loss plus 132.9 MW that its own
  radiation model, with tungsten among the radiators, counts inside a normalised radius
  of 0.6, where the plant's 610.9 MW holds 138.3 MW of bremsstrahlung alone, over the
  whole volume. That the two radiations are within 4% is partly chance, so this row
  checks the formula and the plant's wiring at this point, and not its radiation. On the
  power lost by transport the plant gave 1.5229e20 m⁻³, −0.25% from the first conversion
  alone.

**One thickness per layer.** PROCESS has an inboard and an outboard thickness of the
scrape-off layer, the blanket and the shield. The plant has one of each. The table
uses the average of the two, at which PROCESS places its first wall, except for the
two rows of the radial build, which use the inboard thicknesses as PROCESS does.

**One pumping fraction.** PROCESS applies a coolant pumping fraction to each of the
first wall, the blanket, the shield and the divertor (`st_fwbs` in
`process/models/stellarator/stellarator.py`). `coolant_pumping_power` applies one to all
of the heat.

**The slope of the distance to the coils.** PROCESS writes the distance of
`coil_plasma_distance` as `(R / R_ref)(d_ref + a_ref) - a + f_P (a - a_ref R / R_ref)`,
so its parameter `f_P` is `coil_plasma_distance_slope` plus one. It stores it as
`derivative_min_LCFS_coils_dist`.

**Four values formed from what PROCESS prints.** PROCESS does not print its plasma
surface area. It computes its neutron wall load as 92% of the neutron power over that
area, so the area is 0.92 × 2530.5 MW / 1.2091 MW/m² = 1925.4 m². The plasma volume
is its thermal energy over its thermal energy density. The thermal beta is its total beta less that
of the fast alpha particles, because it prints zero for the thermal beta of a
stellarator. The thermal power is its primary heat less the 200 MW of heat from the
coolant pumps.

**Not compared.**

- *Critical current density.* Not compared, because PROCESS does not print it for
  `helias_5b`. A tolerance of 25% had been fixed for it and was never used. The
  plant gives 4.66e8 A/m² at 12.81 T and 4.2 K, against 3.74e8 A/m² in the
  superconductor.
- *Neutron fluence at the coils.* Not compared, because PROCESS does not print it for
  `helias_5b`. The plant gives 1.09e20 m⁻² after 30 years at full power.
- *Radiation.* The plant computes bremsstrahlung only, 138.3 MW with the relativistic
  factor of Stott (section 9.2). PROCESS radiates 553.8 MW in all, with line and
  synchrotron radiation, of which it counts 132.9 MW in the power balance of the core,
  the part of the plasma inside a normalised radius of 0.6.
  The test asserts only that the plant radiates less than PROCESS does in all. Reported
  only: with its 138.3 MW the plant needs 3.0 MW of heating, 0.5% of the alpha heating,
  where PROCESS finds the plasma ignited. Before the relativistic factor was added, on
  2026-11-29, it radiated 128.7 MW and needed −6.5 MW. Decided 2026-11-29: the plant
  keeps the factor and the 3.0 MW. The required heating at this point, +3.0 MW with the
  relativistic factor of Stott and −0.65 MW with that of Svensson (section 10), is
  within the spread of the models of bremsstrahlung and of the line radiation that the
  plant does not model, so its sign is not a result.
- *Cost.* Not compared. The cost model is that of Sheffield and Spong and the cost
  model of PROCESS for stellarators rests on unpublished sources
  (`docs/decisions/release-1.md`).

## 2. Stellaris design points: a consistency check at point A, and the Sudo limit at point B

**Reference.** J. Lion et al., "Stellaris: A high-field quasi-isodynamic stellarator
for a prototypical fusion power plant", Fusion Eng. Des. 214, 114868 (2025),
DOI 10.1016/j.fusengdes.2025.114868, Tables 2, 4, 5 and 6 and Appendix A.

**Method.** The plant is given the published size, field, peak densities and
temperatures, profile exponents (0.35 and 1.2), alpha heating fraction (0.95), power
multiplication (1.20) and no auxiliary heating. The rotational transform at two
thirds of the radius is not published and is assumed to be 0.9, between the 0.86 on
the axis and the 0.98 at the edge.

**These tolerances were set after the results were known.**

| Quantity | BForge | Published | Difference | Tolerance |
|---|---|---|---|---|
| Plasma volume | 425.0 m³ | 425 m³ | 0.00% | 1% |
| Fusion power | 2711.6 MW | 2700 MW | +0.43% | 2% |
| Confinement time | 1.53 s | 1.46 s | +4.6% | 5% |
| Thermal power | 3144.1 MW | about 3150 MW | −0.19% | 1% |
| Heating power the plasma needs | −17.4 MW | 0 (ignited) | | within 52 MW |
| Thermal energy | 574.6 MJ | 504.65 MJ | +13.9% | see section 2.1 |

**The −17 MW of required heating.** The plant finds the plasma heated by 17 MW more
than it loses. This is largely radiation that the model does not have. The published
balance, with 95% of 540 MW of alpha power and 504.65 MJ confined for 1.46 s, needs
0.95 × 540 − 345.6 = 167 MW of radiation of all kinds. The plant computes 128 MW of
bremsstrahlung, with the relativistic factor of Stott, and no line or synchrotron
radiation, so it is short of about 39 MW of loss. Against that, it loses 376 MW by
transport where the paper has 346 MW, because of the thermal energy discussed next. The
52 MW of the tolerance are a tenth of the alpha heating. Before the relativistic factor
was added, on 2026-11-29, the plant radiated 119 MW and needed −26.2 MW.

### 2.1 The thermal energy: 575 MJ against 504.65 MJ

With the published peak values, `thermal_energy` gives 574.6 MJ. The paper prints
504.65 MJ. The difference was tracked down and not removed.

**It is not an error of `thermal_energy`.** An independent numerical integration of
the same profiles gives 573.4 MJ. The 0.2% between the two is the published peak
electron density, 5.06e20 m⁻³, against the 5.04e20 m⁻³ that neutralize the fuel and
the helium, which agree within the rounding of the published densities.

**It is the profile of the helium ash.** The plant gives every species the profile
of the fuel, as PROCESS does. In the paper the helium ash follows the reaction rate
(its Eq. A.5), which is far more peaked: there is as much helium on the axis, and
much less of it in the volume. The paper's own numbers confirm this reading. With
one profile for all species the volume-averaged electron density would be
5.06e20 / 1.35 = 3.75e20 m⁻³. With the helium on the reaction-rate profile it is
3.156e20 m⁻³. The paper prints 3.17e20 m⁻³.

**That explains 56 of the 70 MJ.** With the helium on the reaction-rate profile the
integral is 518.3 MJ.

**2.7% remain unexplained.** 518.3 MJ is still above 504.65 MJ. One thing was tried:
leaving the helium ions out of the energy while keeping their electrons gives
503.3 MJ, 0.3% below the published value. The paper does not say that it does this,
so this is a hypothesis and is not adopted anywhere.

What the tests assert, with tolerances set after these results were known:

| Statement | Result | Tolerance |
|---|---|---|
| The plant's energy equals the independent integral with helium on the fuel profile | 574.6 against 573.4 MJ | 0.5% |
| Helium on the reaction-rate profile gives the published average electron density | 3.156e20 against 3.17e20 m⁻³ | 1% |
| Helium on the reaction-rate profile gives the published thermal energy | 518.3 against 504.65 MJ | 3% |

No test compares the plant's 574.6 MJ with 504.65 MJ at a widened tolerance.

**The published beta.** The paper prints a volume-averaged beta of 2.76%. At 9 T in
425 m³ that corresponds to 567 MJ, not to 504.65 MJ, which would be 2.46%: the paper
adds the pressure of the fast particles. The plant's thermal beta is 2.80%. That it
is close to 2.76% is a coincidence of two differences of opposite sign, so it is
reported and not asserted.

### 2.2 Not checked against Stellaris

- *The coils.* They are of high-temperature superconductor at 24.9 T, outside the
  Nb3Sn model of release 1.
- *The neutron wall load.* The paper prints plasma surface areas of 940 m² (Table 2)
  and 327 m² (Table 5), and its average wall load of 2.87 MW/m² implies a wall of
  about 753 m². It does not give the area of the first wall, so there is no value to
  compare with.
- *The radial build and the cost.* The paper does not give them in the form of this
  model.

### 2.3 The Sudo density limit at points A and B

**Reference.** Table 5 of Lion et al. (2025), p. 10, prints the ratio ⟨n_e⟩_V / n_Sudo of
the volume-averaged electron density to the Sudo limit: 1.00 at point A and 1.55 at point
B. Its caption says that point B would violate the limit, and its text, p. 9, calls the
ratio at B "slightly greater than one". The paper does not say with which power it
evaluates the limit, nor on which average of the density. Sudo et al. define n as the
line-averaged electron density in the confinement scaling of their abstract, set the
coefficient of the limit by the largest density of Heliotron E (p. 16), and compare the
limit with the measured average density n̄_e of four devices (their Fig. 7, p. 16).
Lion et al. (2021), Eq. (20), print the limit without saying either.

**Standing.** At point A the results were worked out before the tolerances were written,
as said below, so the comparisons at point A are consistency checks. At point B the two
comparisons of the limit are validations: their tolerances were committed here before the
plant was evaluated at point B. The fusion power at point B is a consistency check: it
follows from a number that the script below printed before the tolerances were written,
although it was not worked out.

**Point B.** The plant is given the inputs of point A, `STELLARIS_INPUTS` of
`tests/test_plant_validation.py`, except these, from Table 5: `core_electron_density`
6.89e20 m⁻³, `core_deuterium_density` and `core_tritium_density` 2.60e20 m⁻³ each,
`core_ion_density` 6.03e20 m⁻³, which is the deuterium, the tritium and the 0.83e20 m⁻³
of helium ash, as at point A, `core_electron_temperature` 12.25 keV,
`core_ion_temperature` 11.64 keV, `effective_charge` 1.21 and `auxiliary_heating_power`
14.77 MW. The helium ash enters the plant only through the ion and the electron density.
The rotational transform is assumed to be 0.9, as at point A.

**Which density.** The comparison divides the published volume-averaged electron density,
3.17e20 m⁻³ at point A and 4.21e20 m⁻³ at point B, by the plant's `sudo_density_limit`,
and compares the ratio with that of Table 5. With the numerator of Table 5 the two ratios
differ by their limits alone, and the limit is what this section checks. The plant's own
volume average would add the profile of the helium ash: it is 3.75e20 m⁻³ at point A,
where the paper has 3.17e20 m⁻³ (section 2.1). The line average is the density that the
limit bounds, so it is the one that says whether a point is within the limit: the plant
gives its `line_averaged_density`, which a design compares with `sudo_density_limit`
through a constraint. Table 5 gives no line average. On the profiles of the paper, with
the helium ash on the profile of the reaction rate as in section 2.1, the line average is
1.193 times the volume average at point A and 1.200 times at point B, so a ratio on the
line average differs from that of Table 5 by this factor for the same limit. The plant's
line average, with every species on the profile of the fuel, is 0.835 times its peak
electron density, which is 1.333 times the published volume average at point A and 1.367
times at point B. The plant's line average over its limit exceeds the ratio of this
comparison by these factors. The factors of this paragraph, and the plant's line average
over its limit, are reported only.

**The power.** The plant gives the limit the absorbed power, the power lost by transport
plus the bremsstrahlung, as Sudo et al. define P (section 9.2).

**What Table 5 implies, known before the tolerances were written.**
`validation/stellaris_sudo_ratios.py` evaluates Eq. (17) of Sudo et al. at the field,
major radius and minor radius of Table 5 with each power that the paper prints or that
its balance gives, and divides the published volume-averaged density by it. The absorbed
power is that of Eq. (A.2) of the paper, the alpha heating and the auxiliary heating,
with 95% of the alpha power heating the plasma (its Table 4) and the alpha power a fifth
of the fusion power, as section 2 takes it: the 3.5 MeV of the alpha particle (p. 5) over
the 17.5 MeV per reaction that the tritium burn rate of Table 5 gives, 416.57 g/day at
2700 MW. The script does not evaluate the plant. Its numbers are reported only.

| Power given to the limit | Point A | Point B |
|---|---|---|
| Absorbed, f_α P_α + P_aux | 513.0 MW: 0.866 | 527.8 MW: 1.134 |
| Lost by transport, W / τ_E | 345.7 MW: 1.055 | 267.9 MW: 1.591 |
| Through the plasma surface, P / S_LCFS of Table 5 times its 327 m² | 385.9 MW: 0.998 | 297.6 MW: 1.510 |
| Table 5 | 1.00 | 1.55 |

A limit converted to one on the volume average, by multiplying it by the volume average
over the line average on the profiles of the paper, as PROCESS converts its limit
(section 1), raises each ratio by the inverse of that factor, 1.193 at point A and 1.200
at point B, to 1.033, 1.258 and 1.191 at point A and 1.361, 1.910 and 1.813 at point B. Within the rounding of the published ratios, the limit of Table 5
is at a power of 381 to 389 MW at point A and of 281 to 284 MW at point B if it is the
limit of Eq. (17), and of 542 to 553 MW and of 404 to 410 MW if it is that limit
converted to the volume average. No power that the paper prints gives both ratios on
either average of the density: the power through the plasma surface gives that of point
A and not that of point B.

**What was known of the plant.** Section 2 gives the plant's power lost by transport at
point A, 376 MW, and its bremsstrahlung, 128 MW. The plant's results at point A could
therefore be worked out before the tolerances were written, and were: a ratio of about
0.87, and a limit about 0.9% below that of Eq. (17) on 513.0 MW. The script above prints
the volume-averaged electron density at point B on the profiles of the paper, which fixes
the integral of the reaction rate over the profiles at point B, and with it the plant's
fusion power there. That product was not formed. The plant's line-averaged electron
density at point B, 0.835 times its input peak, 5.75e20 m⁻³, was worked out by hand,
above. It enters the plant's transport loss, but does not by itself give its limit. The
plant had not been evaluated at point B: its thermal energy, confinement time, transport
loss, bremsstrahlung and limit there had not been formed.

**Tolerances.** They were written here before the plant was evaluated at point B.

| Comparison | Tolerance | Standing |
|---|---|---|
| The published volume-averaged density over the plant's limit, against 1.00 at point A and 1.55 at point B | 5% | A: consistency check. B: validation |
| The plant's limit against Eq. (17) of Sudo et al. on the absorbed power of the paper's balance, 513.0 MW at point A and 527.8 MW at point B | 5% | A: consistency check. B: validation |
| The plant's fusion power at point B, against the 2700 MW of Table 5 | 2% | Consistency check |

The 5% is a choice made here, of the size of the latitude that section 2 gives the
plant's power balance at point A: its required heating within a tenth of the alpha
heating, about 10% of the absorbed power, which moves the limit, as the square root of
the power, by about 5%. A power 10% lower raises the ratio by 5.4%, and one 10% higher
lowers it by 4.7%. That latitude was set after the result at point A was known, and
carrying it to point B assumes that the plant's balance is as close there. At point B the
paper's balance needs 527.8 − 267.9 = 260 MW of radiation of all kinds, against
513.0 − 345.7 = 167 MW at point A, where the plant computes bremsstrahlung alone. The 2%
are the tolerance of the fusion power at point A in section 2, which was also set after
the result there was known.

**Expected, and what the test asserts.** From the table above, the first comparison was
expected to miss at both points, by about −13% at point A and about −27% at point B, and
the second to pass at point A. The test asserts each row of the table of tolerances at
each of its points. Where a comparison is within its tolerance, the test asserts that it
is. Where it misses, the miss is recorded here, the tolerance is not widened, and the test
asserts that the value lies outside the tolerance, on the side on which it was found. No
other power, average of the density or conversion is asserted for point B once the
plant's result there is known: such a comparison is reported only. The plant's line
average over its limit, and its confinement time, thermal energy and required heating at
point B, are reported only.

**Result.** The plant was evaluated at point B after the commit that holds the paragraphs
above.

| Comparison | Point A | Point B | Tolerance | Outcome |
|---|---|---|---|---|
| The published volume-averaged density over the plant's limit, against Table 5 | 0.874 against 1.00: −12.6% | 1.156 against 1.55: −25.4% | 5% | Missed at both points |
| The plant's limit against Eq. (17) on the absorbed power of the paper's balance | 3.629e20 against 3.661e20 m⁻³: −0.9% | 3.641e20 against 3.713e20 m⁻³: −2.0% | 5% | Within at both points |
| The plant's fusion power at point B | | 2720.1 MW against 2700 MW: +0.75% | 2% | Within |

The validation at point B therefore finds the plant's limit to be that of Eq. (17) on
the absorbed power of the paper's balance, to 2.0%, and not the limit of Table 5, which it
misses by 25.4%. The plant does not reproduce the ratios of Table 5. The difference lies
in the power that Table 5 gives its limit, which the paper does not state and which no
power that it prints reproduces at both points. `tests/test_plant_validation.py` asserts
the three rows: the second and third within their tolerance, and the first below the
published ratio by more than its tolerance.

Reported only, at point B: the plant absorbs 507.4 MW, 297.1 MW lost by transport and
210.3 MW of bremsstrahlung, against the 527.8 MW of the paper's balance, and needs
−15.8 MW of heating where the paper has 14.77 MW of auxiliary heating. Its thermal energy
is 619.2 MJ against 533.14 MJ, +16.1%, from the helium ash as at point A (section 2.1),
and its confinement time 2.08 s against 1.99 s, +4.7%. The plant's line average over its
limit is 1.165 at point A and 1.581 at point B: on the line average, which the limit
bounds, the plant puts both points above it.

Reported only, and found after the result: a check that the tests fail when the plant
gives the limit its transport loss alone, as PROCESS does, showed that on that power,
376.1 MW at point A and 297.1 MW at point B, the ratio would be 1.011 and 1.511, +1.1% and
−2.5% from Table 5. That power was not among those of the table above, and it is not the
paper's own transport loss, W / τ_E, which gives 1.055 and 1.591. Being chosen after the
result, it is asserted by no test and says nothing of the power that Lion et al. use.

## 3. Future work

- **A model of the helium ash.** The alpha particle balance of Lion et al. (2025),
  Eqs. (A.5) and (A.6), would put the helium on the reaction-rate profile and bring
  the thermal energy of the Stellaris point from 13.9% to 2.7% above the published
  value. It was left out of release 1 deliberately: it is a new model, and it makes
  the helium density depend on the confinement time, which depends on the thermal
  energy, so the plant would have a loop to be closed by a constraint.
- **Line and synchrotron radiation**, which need atomic data
  (`docs/decisions/release-1.md`).
- **The fidelity of the coils.** `examples/net_electric_power_sensitivities.ipynb`
  shows that the room between the plasma and the coils sets the size of the smallest
  plant with 1000 MW of net electric power: a centimetre of room is worth about ten of
  major radius ([`validation-notebook-smallest-plant`](#validation-notebook-smallest-plant)). Release 3 computes
  what release 1 takes from a fit.

## 4. SIMSOPT on two coils: the self-field and the forces

**Reference.** SIMSOPT 1.11.1 from PyPI (`pip install simsopt==1.11.1`), in an
environment of its own. SIMSOPT is not a dependency of BForge, and its output is not
in this repository: the numbers are copied into `tests/test_coil_force.py` from the
output of the script of this section.

**Case.** Two non-planar coils that do not touch, `GENERAL_CURVE` and `OTHER_CURVE`
of `tests/test_coil_force.py`, with currents of 300 kA and -170 kA and a conductor
radius of 0.05 m. Three quantities are compared at every eighth of 64 points of the
first coil: its self-field, the force per length it exerts on itself, and the force
per length that the second coil exerts on it.

**Tolerances.** They were written here before the script was run. Each is on the
largest difference between the two codes at a compared point, as a vector, over the
largest magnitude of the quantity at those points.

| Quantity | Tolerance | Where it comes from |
|---|---|---|
| Self-field, `curve_self_magnetic_field` against `B_regularized_pure` | 1e-8 | Both codes sum Eq. (26) of arXiv:2310.09313 over the same 64 points, so they differ by rounding, and by 7e-10 in the vacuum permeability: SciPy, from which SIMSOPT takes it, may carry the CODATA 2018 value, and BForge has that of 2022. |
| Self-force per length, `curve_self_force_per_length` | 1e-8 | The cross product of the tangent with the field above. |
| Force per length from the other coil | 1e-5 | See below. |

BForge takes the field of the other coil from a polyline through points of its
centre line, and SIMSOPT sums the Biot-Savart integral over the smooth curve, here
over 400 points, where the error of its sum is far below this tolerance. A chord of
length `h` of a curve of curvature `kappa` departs from the curve by `h^2 kappa / 8`.
With `M` segments, `h = 2 pi |r'| / M`, and `|r'|^2 kappa` is at most 2.07 m on the
second coil, so its polyline departs from it by at most `10.2 m / M^2`. The field of
a conductor displaced by that distance changes by about that distance over the
distance to the conductor, which is at least 1.35 m between these two coils. The
relative error is therefore about `7.6 / M^2`: 4.7e-5 with 400 segments, which a
tolerance of 1e-5 could not meet, and 1.9e-6 with the 2000 segments that are used.
The tolerance of 1e-5 is five times that, because the estimate is of the leading
order and not a bound.

**Script.** `validation/simsopt_coil_force.py`, run with the SIMSOPT of
`tools/setup_reference.sh`. It prints, at every eighth of the 64 points, the self-field
of the first coil, the force per length it exerts on itself and the force per length
that the second coil, summed over 400 points, exerts on it. It was moved out of this
document and run again on 2026-11-29, with SIMSOPT 1.11.1, SciPy 1.18.1 and NumPy 2.5.5,
and prints the values of `tests/test_coil_force.py` bit for bit.

**Result.** Every quantity is within its tolerance. The three tests named
`..._matches_simsopt` in `tests/test_coil_force.py` assert it.

| Quantity | Largest relative difference | Tolerance |
|---|---|---|
| Self-field | 9.7e-14 | 1e-8 |
| Self-force per length | 9.6e-14 | 1e-8 |
| Force per length from the other coil, 2000 segments | 2.3e-6 | 1e-5 |

The SciPy 1.18.1 of the run carries the CODATA 2022 vacuum permeability, so the
self-field differs by rounding alone. With 400 segments the force from the other
coil differs by 5.7e-5, reported only, against the 4.7e-5 that the estimate above
gives: the polyline sets the difference, as estimated.

## 5. Rectangular winding packs: SIMSOPT, and a bundle of filaments as a consistency check

### 5.1 SIMSOPT on one coil: the validation of the frame, the self-field and the self-force

**Reference.** SIMSOPT 1.11.1, as in section 4. SIMSOPT has the centroid frame and the
regularized field of a rectangular conductor. It has no model of the field inside the
conductor, which section 5.2 and the tests of `tests/test_winding_pack.py` check in
other ways.

**Case.** `GENERAL_CURVE` with 300 kA in a winding pack of 0.06 m by 0.04 m
(`winding_pack_width` 0.06 m, `winding_pack_ratio` 1.5) turned by 0.6 rad from the
centroid frame, at every eighth of 64 points.

**Tolerances.** They were written here before the script was run, and are on the
largest difference at a compared point, as a vector, over the largest magnitude of
the quantity at those points.

| Quantity | Tolerance | Where it comes from |
|---|---|---|
| Self-field, `winding_pack_self_magnetic_field` against `B_regularized_pure` with `regularization_rect` | 1e-8 | Both codes sum Eq. (23) of arXiv:2310.12087 over the same 64 points. BForge groups the logarithms of Eq. (13) differently, which changes the rounding alone. |
| Self-force per length, `winding_pack_self_force_per_length` | 1e-8 | The cross product of the tangent with the field above. |
| `winding_pack_normal` and `winding_pack_binormal` against `rotated_centroid_frame` | 1e-10 | The same expression of the same points. SIMSOPT takes the centroid as the mean of the 64 points, which for a Fourier series of order 2 is its constant term to rounding. |

**Script.** `validation/simsopt_winding_pack.py`, run with the SIMSOPT of
`tools/setup_reference.sh`. It prints, at every eighth of the 64 points, the self-field,
the self-force per length, and the normal and the binormal of the winding pack. It was
moved out of this document and run again on 2026-11-29, with SIMSOPT 1.11.1, SciPy
1.18.1 and NumPy 2.5.5, and prints the values of `tests/test_winding_pack.py` bit for
bit.

**Result.** Every quantity is within its tolerance. The two tests named
`..._match_simsopt` and `..._matches_simsopt` in `tests/test_winding_pack.py` assert
it.

| Quantity | Largest relative difference | Tolerance |
|---|---|---|
| Self-field | 4.4e-13 | 1e-8 |
| Self-force per length | 4.4e-13 | 1e-8 |
| Normal of the winding pack | 3.6e-16 | 1e-10 |
| Binormal of the winding pack | 3.6e-16 | 1e-10 |

### 5.2 A bundle of filaments: a consistency check of the field in the conductor and the self-force

**Reference.** A bundle of thin filaments that fills the conductor, each a closed
polyline whose field is `filament_magnetic_field`, which release 0 validated. Each
filament keeps its offsets along the normal and the binormal of the winding pack, as
a turn of a wound conductor does, and carries an equal share of the current. Nothing
in the bundle comes from arXiv:2310.12087 or arXiv:2310.09313.

**These tolerances were set after the results were known.** This is a consistency
check in the sense of section 2, as the comparison with Stellaris is. Every tolerance
of this section, the 0.5% on the self-force, the 1% and 1.5% on the field in the
conductor and the bounds of 0.01 on `f` and on `g`, was chosen once the difference it
bounds had been computed. Passing them shows that the models and a direct sum of the
Biot-Savart law do not contradict each other, and that each difference has the size
that the order of the model leads one to expect. It is not a prediction that was put at
risk.

**The self-force.** On `GENERAL_CURVE` with 300 kA, at points 0, 8, 24 and 40 of 64,
the force that the filaments exert on each other is summed, leaving out the force of
each filament on itself. What is left out falls as the inverse of the number of
filaments, so two bundles are extrapolated to an infinite number.

| Conductor | Function | Coarse bundle | Fine bundle | Extrapolated | Tolerance, set after the results were known |
|---|---|---|---|---|---|
| Round, radius 0.05 m | `curve_self_force_per_length` | 100 filaments: 1.5% to 1.7% | 200 filaments: 0.8% to 0.9% | 0.06% to 0.09% | 0.5% |
| Rectangular, 0.12 m by 0.04 m | `winding_pack_self_force_per_length` | 17 by 6 filaments: 1.3% to 1.5% | 24 by 8 filaments: 0.7% to 0.8% | 0.03% to 0.16% | 0.5% |

Each entry is the difference between the function and the bundle, as a vector, over
the size of the force, which is 28 kN/m to 47 kN/m. The round conductor is that of
pull request 2. Its self-force had been checked against the hoop force of a circle,
against Eq. (17) of arXiv:2310.09313 integrated by quadrature, and against SIMSOPT,
which follows the same paper. The bundle is the first check on a curve that does not
lie in a plane that does not rest on that paper.

**The field in the conductor.** With the winding pack of section 5.1, a bundle of 16
by 16 filaments is compared with `winding_pack_magnetic_field` at four places inside
the conductor, on several cross-sections. On a planar ellipse, whose frame does not
twist, all three components agree within 0.9% of the field strength at the place
(tolerance, set afterwards: 1%). On `GENERAL_CURVE` the two components across the
tangent agree within 1.3% (tolerance, set afterwards: 1.5%). The model is of first order in the width of the pack over the
radius of curvature, which is 0.06 m over 0.6 m to 1.7 m at the compared
cross-sections, so its own error is of the second order, about 1% and less. In a circular coil of radius 2 m, against a sum of
circular loops, the error at the same kind of place falls from 0.9% for a pack 0.3 m
wide to 0.12% for one 0.1 m wide.

**The field along the tangent, and what it does to the largest field.** On
`GENERAL_CURVE` the centroid frame twists about the tangent, and the filaments wind
around the centre line. Their field has a component along the tangent. The model, whose
current flows along the tangent, has no winding. It has a field along the tangent of its
own all the same: its regularized field, `winding_pack_self_magnetic_field`, has a
component along the tangent where the centre line does not lie in a plane, the same
everywhere in a cross-section. At the centre of the pack, where the field of a straight
bar vanishes, the tangential field of the bundle is 1% to 5% of the field strength. It
matters for the largest field strength only where that is reached, on the surface. Let
`f` be the size of the tangential component of the bundle's field over the strength of
that field, and `g` the same of the field of the model. Where the two fields are the
same across the tangent, their squared strengths differ by the difference of the squares
of their tangential components. The field strength of the model is then that of the
bundle times `sqrt((1 - f^2) / (1 - g^2))`: lower by `(f^2 - g^2) / 2` of it, and higher
where `g` is the larger.

`f` and `g` were measured at the place where `winding_pack_peak_field`, with 9 samples
on each side, finds the largest field of a cross-section, by
`validation/winding_pack_tangential.py`, with the change of the field strength of the
model when the difference of the two tangential fields is added to it:

| Cross-section | Largest field strength | `f` | `g` | `f^2 / 2` | Change of the field strength of the model |
|---|---|---|---|---|---|
| Point 3 of 64, which has the largest field of the coil | 2.39 T | 0.0008 | 0.0005 | 3.3e-7 | 2.0e-7 |
| Point 44 of 64, which has the largest `f` of the 64 | 2.20 T | 0.0069 | 0.0058 | 2.4e-5 | 6.6e-6 |

The largest field strength of this coil is therefore too low by 2.0e-7 of itself for the
field along the tangent that the model lacks. On any cross-section it is too low by
6.8e-6 at the most, at point 46, and on four of the 64 it is too high, by 2.6e-7 at the
most: there the model has more field along the tangent than the bundle. The two
tangential fields have the same sign on every cross-section, and at point 44 the model
has -1.28e-2 T where the bundle has -1.51e-2 T. The test
`test_field_along_a_twisting_coil_is_small_where_the_field_peaks` measures `f` and `g`
on point 3 and on every fourth cross-section, and asserts `f < 0.01` and `g < 0.01`,
which hold the change within 5e-5 either way. Both bounds were set after the two had
been measured: on those cross-sections `f` is 0.0069 at the most and `g` 0.0058. The
scan of all 64 cross-sections is reported only. The bundle of the script has 16 by 16
filaments of 4096 segments. Doubling the number of filaments along each side changes `f`
by 1.2e-5 at the most and the change of the field strength by 6.8e-8, and halving the
number of segments changes them by 7.7e-7 and 5.6e-9. The bundle of the test has 512
segments, with which `f` differs by 1.8e-5 at the most and the change by 1.3e-7.

These bounds are for this coil and this winding pack. A coil whose centre line is
further from a plane, whose frame twists more or whose pack is thicker should be
measured in the same way. Section 19.4 does so on four optimized coils, and `f` is
beyond 0.01 on three of them.

**Corrected 2026-12-12, with issue 86.** This section took the model to have no field
along the tangent, so that the whole tangential field of the bundle counted as left out
and all of it as that of the winding. It gave `f^2 / 2` as the error of the largest
field strength, 3e-7 for this coil and 2.4e-5 at the most on any cross-section, and the
test asserted `f < 0.01` alone, as `f^2 / 2 < 5e-5`. The review of issue 83 found the
field of the model along the tangent on the coils of section 19.4. `g` and the change
were measured here after that: they are consistency checks, and their results were
known from a scratch script before `validation/winding_pack_tangential.py` was written.

## 6. Inductance: SIMSOPT on two coils, and a solenoid against the current sheet

### 6.1 SIMSOPT on two coils: the validation of the inductance matrix

**Reference.** SIMSOPT 1.11.1, as in section 4: the function
`_coil_coil_inductances_pure` of `simsopt.field.force`, which gives the inductance
matrix of a coil set from the regularized integrals of arXiv:2310.09313 and
arXiv:2310.12087.

**Case.** `GENERAL_CURVE` and `OTHER_CURVE` of `tests/test_inductance.py`, the two
coils of section 4. Three numbers are compared: their mutual inductance, and the
self-inductance of the first with a round conductor of radius 0.05 m and with a
rectangular one of 0.06 m by 0.04 m.

**Tolerances.** They were fixed in the plan of pull request 4, before the script was
run. Each is on the relative difference between the two codes.

| Quantity | Tolerance | Where it comes from |
|---|---|---|
| Mutual inductance, both codes with 64 points on each coil | 1e-8 | Both codes take the same sum. SIMSOPT has 1e-7 H/m for `mu_0 / (4 pi)`, which is 1.3e-10 from the CODATA 2022 value, and adds 1e-10 m to each component of the separation of two points. |
| Self-inductance with the round conductor, SIMSOPT with 4096 points and BForge with 256 | 1e-5 | SIMSOPT sums the integrand of Eq. (10) of arXiv:2310.09313 as it is. Its peak has a width of 0.02 to 0.04 of the curve parameter here, which 4096 points resolve. BForge subtracts the peak and adds its integral back, and a prototype had put its error with 256 points at 2e-7. |
| Self-inductance with the rectangular conductor, the same numbers of points | 1e-5 | The same expression with another regularization. |

The plan gave 5.5e-10 for the difference in `mu_0 / (4 pi)`. That is the difference
from the CODATA 2018 value. BForge has that of 2022, and the difference is 1.3e-10.

**Script.** `validation/simsopt_inductance.py`, run with the SIMSOPT of
`tools/setup_reference.sh`. It prints the mutual inductance and then the two
self-inductances, in H. It was moved out of this document and run again on 2026-11-29,
with SIMSOPT 1.11.1, SciPy 1.18.1 and NumPy 2.5.5, and prints the values of
`tests/test_inductance.py` bit for bit.

**Result.** Every quantity is within its tolerance. The three tests named
`..._matches_simsopt` in `tests/test_inductance.py` assert it.

| Quantity | SIMSOPT | Relative difference | Tolerance |
|---|---|---|---|
| Mutual inductance | 0.11794 µH | 3.4e-11 | 1e-8 |
| Self-inductance, round conductor | 6.2269 µH | 2.2e-7 | 1e-5 |
| Self-inductance, rectangular conductor | 7.2249 µH | 1.4e-6 | 1e-5 |

The differences in the self-inductances are the error of BForge's sum over 256
points. Reported only: with 512 points they are 3e-10 and 2e-8. SIMSOPT's own sum
changes by less than 1e-12 from 2048 to 4096 points.

A check that does not rest on SIMSOPT is in the same test file: Eq. (10) of
arXiv:2310.09313 integrated for `GENERAL_CURVE` by Gauss-Legendre quadrature, which
BForge reproduces to 2.2e-7 with 256 points (tolerance 1e-6) and SIMSOPT to 1.3e-10,
the difference in the vacuum permeability.

### 6.2 A solenoid against the current sheet of Lorenz: a consistency check

**Reference.** Lorenz's formula for the self-inductance of a cylindrical current
sheet, Eq. (72) of E. B. Rosa and F. W. Grover, "Formulas and tables for the
calculation of mutual and self-inductance", Bull. Bur. Stand. 8, 1 (1912), Sci. Pap.
169, p. 118. For a length of four radii it is Nagaoka's coefficient 0.818136 (their
Table XXI, p. 224) times the inductance of a long solenoid, which the test checks.

**Case.** A solenoid of radius 1 m and length 4 m, of 40 and of 80 circular turns of
thin tape, each as wide as the pitch, so that the turns together are the current
sheet. With the same current in every turn, the inductance of the winding is the sum
of all entries of `winding_pack_inductance_matrix`.

**The tolerance fixed in advance was not met.** The plan of pull request 4 expected
the sum to be below Lorenz's value by at most 1% for 40 turns and 0.5% for 80. It is
below by 1.24% and 0.64%.

| Turns | Lorenz | BForge | Difference | Tolerance of the plan |
|---|---|---|---|---|
| 40 | 1.29195 mH | 1.27589 mH | −1.24% | 1% |
| 80 | 5.16779 mH | 5.13488 mH | −0.64% | 0.5% |

**The cause is the estimate behind that tolerance, not the function.**

- *The function computes its model.* The same sum from closed forms alone, the mutual
  inductance of two coaxial circles for each pair of turns, which is the double integral
  of Art. 701 of Maxwell's Treatise written in complete elliptic integrals as
  `tests/test_inductance.py` has it, and Eq. (12) of arXiv:2310.09313 for each turn, is
  1.2430% below Lorenz for 40 turns. BForge with 128 points on each turn gives that
  sum to 1.3e-6, which a test asserts at 1e-5.
- *The estimate counted the neighbouring turns only.* The matrix has, for two turns,
  the mutual inductance of two filaments at their centres. The current sheet has that
  of two strips, which is larger. The 0.9% of the plan is that difference for the
  pairs of turns that touch, from the geometric mean distance of two such strips.
  Every other pair of turns adds to it.
- *The prototype that seemed to confirm it was under-resolved.* It gave −0.79%.
  BForge reproduces that number with 32 points on each turn, which are twice as far
  apart as two neighbouring turns. With 128 points the sum has converged.

**The difference is Rosa's correction for a winding.** Eq. (80) of Rosa and Grover
gives the inductance of a winding as that of the current sheet less
`mu_0 a n (A + B)` in SI units, for the radius `a` and `n` turns. Its term `B` is the
difference between the mutual inductances of the strips and of filaments at their
centres, summed over all pairs of turns. Its term `A` is the same for the
self-inductance of a turn, and is zero here, where a turn is the strip itself. `B` is
`(2 / n) sum_m (n - m) ln(m / R_m)`, with `R_m` the geometric mean distance of two
strips `m` pitches apart in units of the pitch.

The tests evaluate that sum. It reproduces the printed `B` of Table VIII (p. 199) to
its four digits for 2, 3, 4, 5, 10 and 15 turns. For 20 turns and more the printed
values are above the sum, by up to 0.0011 and not evenly: 0.3148 against 0.3142 for
40 turns and 0.3257 against 0.3246 for 80. The sum is used. The difference is 2e-5 of
the inductance of these solenoids.

**This tolerance was set after the result was known.** It is a consistency check in
the sense of section 2.

| Turns | Lorenz less Rosa's correction | BForge | Difference | Tolerance, set after the result was known |
|---|---|---|---|---|
| 40, with 128 points on each | 1.27615 mH | 1.27589 mH | −2.0e-4 | 1e-3 |
| 80, with 256 points on each | 5.13516 mH | 5.13488 mH | −5.4e-5 | 2.5e-4 |

`B` takes the mutual inductance of two turns as that of two long straight strips,
which is its logarithm. What that leaves out is of second order in the pitch, and the
tolerance is a tenth of the squared pitch over the squared radius. The difference
falls by 3.8 when the number of turns doubles, where second order gives 4, and the
test asserts that ratio within 10%.

What this shows about the function: its self-inductances and its mutual inductances,
summed over a set of 40 and of 80 coils that are close together, add up to a
classical result that was derived in another way, once a classical correction is
applied. What it shows about its use: turns that are a pitch apart need points along
them that are closer than the pitch, and the matrix of a winding is that of filaments
at the centres of its turns, which for these touching turns is 1.2% and 0.6% below
the winding.

## 7. Forces and stress of a coil set: SIMSOPT, a thin solenoid and PROCESS

### 7.1 SIMSOPT on three coils: the validation of the force on a coil set

**Reference.** SIMSOPT 1.11.1, as in section 4: `B_regularized_pure` for the field of a
coil on itself, `BiotSavart` for the field of the other coils, and `LpCurveForce` of
`simsopt.field.force`, which is SIMSOPT's own sum of the forces on the coils of a set.

**Case.** `GENERAL_CURVE`, `OTHER_CURVE` and `THIRD_CURVE` of `tests/test_coil_set.py`,
with 300 kA, -170 kA and 220 kA and 64 points on each. No two of them come closer than
1.1 m. The conductors are round, of radius 0.05 m, and then rectangular, of 0.06 m by
0.04 m.

**Tolerances.** They were fixed in the plan of pull request 5 and written here before
the script was run.

| Quantity | Tolerance | Where it comes from |
|---|---|---|
| Force per length on each coil at every eighth point, round conductors | 1e-8 | Both codes sum the same integrals over the same 64 points of each coil: Eq. (26) of arXiv:2310.09313 for the coil itself and the Biot-Savart integral for the other two. They differ by rounding. The tolerance is on the largest difference at a compared point, as a vector, over the largest magnitude of the force at those points. |
| The same with rectangular conductors | 1e-8 | The same expression with another regularization. |
| `LpCurveForce` with `p = 2` and no threshold, on the first two coils in the field of all three, round conductors | 1e-8 | It is half the sum over those two coils of the integral along the coil of the squared force per length in MN/m. SIMSOPT sums the field of the other coils in a function of its own, which has 1e-7 H/m for `mu_0 / (4 pi)`, 1.3e-10 from the CODATA 2022 value, and adds 1e-10 m to each component of a separation. |

The documentation of `LpCurveForce` divides the integral over each coil by the length
of the coil. Its code, `lp_force_pure`, does not, and the comparison is with what the
code computes. This was read in the source before the script was run.

**Script.** `validation/simsopt_coil_set.py`, run with the SIMSOPT of
`tools/setup_reference.sh`. It prints the force per length on each coil at every eighth
point, with round and then with rectangular conductors, and then the value of
`LpCurveForce`. It was moved out of this document and run again on 2026-11-29, with
SIMSOPT 1.11.1, SciPy 1.18.1 and NumPy 2.5.5, and prints the values of
`tests/test_coil_set.py` bit for bit.

**Result.** Every quantity is within its tolerance. The three tests named
`..._matches_simsopt` in `tests/test_coil_set.py` assert it.

| Quantity | Difference | Tolerance |
|---|---|---|
| Force per length, round conductors | 2.2e-11 | 1e-8 |
| Force per length, rectangular conductors | 1.9e-11 | 1e-8 |
| `LpCurveForce` on the first two coils, 5.5969e-3 (MN/m)² m | 8.3e-12 | 1e-8 |

The differences are not rounding, as the first row of the tolerances expected. The
`BiotSavart` of SIMSOPT also has 1e-7 H/m for `mu_0 / (4 pi)`, so its field of the
other coils is 1.3e-10 above that of BForge, and that field is a part of the force.
With SIMSOPT's field of the other coils scaled by that ratio the two codes differ by
9e-14.

BForge sums the field of the other coils over the uniform grid of each, as SIMSOPT
does, and no longer takes it from a polyline as in section 4: the difference of 2e-6
of that section is gone.

### 7.2 A stack of turns against a thin solenoid

**Reference.** F. Toral, "Mechanical design of superconducting accelerator magnets",
CERN-2014-005, p. 293 (2014), arXiv:1501.02932, section 3.1. A thin solenoid with the
current per length `K` and the average field `B` in its winding is pushed outward with
the pressure `K B`, Eq. (15). Where it is infinitely long `B` is half the field inside
and the pressure is `B0^2 / (2 mu_0)`, Eq. (16). The equilibrium of half a turn gives
the hoop stress as the pressure times the radius over the thickness of the winding,
Eq. (17).

**Case.** A stack of 81 circular turns of radius 1 m, 0.1 m apart, of tape 5 mm thick
along the radius and 0.1 m wide along the axis, so that the turns touch. Each carries
10 kA, and has 128 points. The force is `winding_pack_set_force_per_length` and the
pressure on the winding is `winding_pack_set_stress`, which divides the force per
length by the width of the tape.

**Tolerances.** They were fixed in the plan of pull request 5, before the code
existed, from closed forms that were evaluated for that plan: the field of a circular
loop for every pair of turns, and the hoop force of a turn.

| Quantity | Tolerance | Where it comes from |
|---|---|---|
| Force per length on each turn, against the sum of those closed forms | 1e-5 | The sum over 128 points of the axial field of a turn 0.1 radius away had been measured against its closed form: 7e-6 for one turn, 9e-7 for all of them. The radial field had not been measured. |
| Pressure and hoop stress on the middle turn, against Toral's formulas with the field of a current sheet of the length of the stack | 1% | The closed forms put the stack 0.65% below that sheet, because its turns are discrete, and the sheet 5.4% below an infinite one, because of its length. |

**Result.** Both are within their tolerance.

| Quantity | Reference | BForge | Difference | Tolerance |
|---|---|---|---|---|
| Force per length on each turn | sum of closed forms | 128 points a turn | 8.7e-6 of the largest | 1e-5 |
| Pressure on the middle turn | 5945.2 Pa | 5906.4 Pa | -0.65% | 1% |
| Hoop stress of the middle turn | 1.1890 MPa | 1.1813 MPa | -0.65% | 1% |

The first row is closer to its tolerance than the plan expected. Along the radius the
sum is 1.3e-6 from the closed forms. The 8.7e-6 is in the force along the axis on the
end turns: it is the radial field of the neighbouring turns, which the plan had not
measured, and which cancels on every turn but the last ones. As a vector, the field
of the nearest turn is 3e-5 from its closed form with these 128 points.

Reported only: the pressure of an infinitely long solenoid with this current per
length, `B0^2 / (2 mu_0)`, is 6283.2 Pa. The stack is 6.0% below it, of which 5.4% is
its length.

**What this shows, and what it does not.** The closed forms of the first row are those
of the model, so that row checks that the code computes its model, and the tolerance
was at risk. The other two rows check that the model is the physics of a solenoid.
Their tolerance was fixed after the closed forms had shown 0.65%, so for the model
they are a consistency check in the sense of section 2. The 0.65% is the difference
between filaments at the centres of the turns and a current sheet, as in section 6.2.

The stress that BForge returns is the pressure. It has no function for the hoop
stress of a coil: a coil that a case and a structure hold in place has no hoop stress
that its own load determines, and the test derives the one of this solenoid from the
equilibrium of half a turn.

### 7.3 PROCESS on `helias_5b`: its form of the force, and the plant's stress 10% below it

**Reference.** The run of section 1. PROCESS prints the largest force per volume of winding
pack, 282.76 MN/m³, and its "maximal stress (approx.)", 145.93 MPa.

**The form of PROCESS.** PROCESS scales the largest force per length of its reference point by
the ratio of the coil currents and by the ratio of the peak fields, Eq. (42) of Lion et al.
(2021), and the plant did so until pull request 10. The preset "Helias 5b" gives the peak field
at its reference point, 11.44 T, and the largest force there. PROCESS stores a force per
volume, 120 MN/m³, and the area of the winding pack it belongs to, 0.48 m², which it writes as
`0.8 * 0.6`, and uses the two only as their product, 57.6 MN/m, which is what
`peak_force_per_length` takes. The two factors are not the sides of the winding pack: with the
ratio of 1.2 of the preset it is 0.759 m wide along the radius, as the paragraph on the preset
says. PROCESS (`calculate_max_force_density` in `process/models/stellarator/coils/forces.py`)
also divides the ratio of the currents by the ratio of the number of coils to that of the
reference point, which it sets to one. Its stress, `calculate_maximum_stress` in the same file,
is the expression of `peak_winding_pack_stress`. The preset also has a largest force per length
of 98 MN/m, which is not that product and which the stress of PROCESS does not use.

**The plant's form** has the square of the current over the size, and the logarithm of the size
of the winding pack (section 20.1). It takes the winding pack of the reference point, 0.759 m
wide with a ratio of 1.2, and one number that PROCESS does not have: how the force follows the
winding pack. The slope is that of a circular coil, `-μ0 I² / (4π a f)`, with the 13.06 MA, the
average minor radius of 4.76 m and the 57.6 MN/m of the preset: -0.0622.

`validation/process_force_form.py` evaluates both at the point of PROCESS, with the current and
the peak field of the plant:

| | Largest force per length | Stress on the insulation | Against PROCESS | Tolerance |
|---|---|---|---|---|
| Printed by PROCESS, the force per length from its force per volume and the area | 62.760 MN/m | 145.93 MPa | | |
| The form of PROCESS | 62.760 MN/m | 145.93 MPa | 0.00% | 0.1% |
| The plant | 56.351 MN/m | 131.03 MPa | −10.21% | None: another model |
| The plant with a slope of zero | 55.061 MN/m | 128.03 MPa | −12.27% | None |

**The first comparison is a consistency check.** The two numbers of PROCESS were read, and
reproduced by hand from its formula, while the plan of pull request 5 was written, so the
tolerance was not fixed before the result was known. It shows that the form of PROCESS, with
the plant's current and peak field, is what PROCESS evaluates. The two differ by 1.3e-10, the
difference in the vacuum permeability of the peak field.

**The second says how far the two models are apart.** The design has the field and the size of
the reference point within 2%, and a winding pack two thirds as wide, 0.516 m. The peak field
of a narrower winding pack is higher, and PROCESS has the force follow it: by 12% from the
11.44 T of the preset. The force on a coil is the current times the mean of the field over the
cross-section, which the width enters through a logarithm alone (section 7.4): by 2%. The
maintainer decided on 2026-12-15 that the plant has this form with or without a coil set
(`docs/decisions/release-3.md`).

**The preset disagrees with itself.** Its own fit of the peak field, `peak_coil_field` with its
`a_1` = 0.688 and `a_2` = 0.025, gives 10.54 T at its reference point, 7.8% below the 11.44 T
that it stores as the peak field there. That is with the winding pack of the preset, of 0.48 m²
and a ratio of its sides of 1.2, which is `sqrt(0.48 m² × 1.2)` = 0.759 m wide along the
radius. The form of PROCESS scales the force per length by the ratio of the peak field to the
stored 11.44 T, so it has 10.54 / 11.44 = 0.92 of the stored force at the reference point
itself. The plant does not take the stored peak field, and has the stored force there.

### 7.4 Where the plant's model of the force holds

`peak_force_per_length` scales the largest force per length by the square of the coil current
over the size, and by the logarithm of the size of the winding pack. The functions of a coil
set do not make that assumption, so they say where it holds. Section 20.2 has the comparison
with coil sets. In short:

- *A coil set resized as a whole.* The scaling is exact. A test asserts it at 1e-10 for three
  coils at 1.7 times their size, winding packs included, with 0.6 of their currents. Every
  field of the set then follows the current over the size.
- *A winding pack resized alone.* The peak field of a narrower winding pack is higher, about as
  the inverse of its width, while the average of the field over its cross-section changes only
  by a term in the logarithm of its size, that of the force of the coil on itself. Reported
  only: 16 circular coils of radius 2 m around a major radius of 6 m, with 5 MA each in square
  winding packs. From a side of 0.4 m to one of 0.2 m the peak field rises from 6.55 T to 11.00
  T, by 68%, and the largest force per length from 9.84 MN/m to 10.71 MN/m, by 9%. The stress
  on the insulation rises 2.2 times. The plant's form gives both with the slope of a circular
  coil, -0.127, where the scaling by the peak field gave 3.4 times the stress. The 0.87 MN/m by
  which the force rises is `mu_0 I^2 ln(2) / (4 pi R)`, the change of the hoop force of each
  coil, which a test asserts for two coaxial coils.

The plant's force is therefore as good as its reference force and its slope, and section 20.1
says how those follow from a coil set. With the form that it had until pull request 10 its
stress was too high for a winding pack narrower than that of the reference point and too low
for a wider one.

## 8. A high-temperature superconductor: the strain of a wound tape and the critical current of REBCO

### 8.1 SIMSOPT on a twisting and on a planar coil: the validation of the strain

**Reference.** SIMSOPT 1.11.1, as in section 4: `CoilStrain` of
`simsopt.geo.strain_optimization` on a `FramedCurveCentroid`, whose rotation is a
`FrameRotation`. It has the strain of a tape from bending in its plane and from
twisting, by the expressions of Paz-Soldan (arXiv:2003.02154, Eqs. (1) and (2)) at the
edge of the tape. It has no sum of the two. `tape_bending_strain` is the binormal
curvature strain of SIMSOPT, and the rate of twist of `tape_torsional_strain` is the
torsion of its frame: the class `CoilStrain` of `src/simsopt/geo/strain_optimization.py`
and the functions `binormal_curvature_pure_centroid` and `torsion_pure_centroid` of
`src/simsopt/geo/framedcurve.py` (M. Landreman et al., "SIMSOPT: A flexible framework
for stellarator optimization", J. Open Source Softw. 6, 3525 (2021),
DOI 10.21105/joss.03525).

**Cases.** `GENERAL_CURVE` and `ELLIPSE` of `tests/test_tape.py`, the first a curve
that does not lie in a plane and the second one that does, each with 64 points and a
tape 4 mm wide. The winding pack is turned from the centroid frame by
`0.6 + 0.3 sin(phi) + 0.2 cos(2 phi)` rad, so that the tape both bends in its plane and
twists on either curve. The strains are compared at every eighth point.

**Tolerances.** They were fixed in the plan of pull request 6 and written here before
the script was run. Each is on the largest difference at a compared point over the
largest value of that strain at those points.

| Quantity | Tolerance | Where it comes from |
|---|---|---|
| `tape_bending_strain` against `binormal_curvature_strain`, on each curve | 1e-9 | Both codes take the part of the curvature vector along the binormal of the same frame at the same 64 points. They differ by rounding. |
| `tape_torsional_strain` against `torsional_strain`, on each curve | 1e-9 | Both codes differentiate the same frame along the curve. SIMSOPT differentiates the series of the rotation, and BForge the trigonometric polynomial through its 64 samples, which for a series of order 2 is that series to rounding. SIMSOPT takes the centroid as the mean of the 64 points, which is the constant term of the curve to rounding. |

**Script.** `validation/simsopt_tape_strain.py`, run with the SIMSOPT of
`tools/setup_reference.sh`. It prints, for each curve, the strain from bending and
then the strain from twisting at every eighth point.

**Result.** Every quantity is within its tolerance. The test `test_strains_match_simsopt`
of `tests/test_tape.py` asserts it on both curves.

| Quantity | Curve | Largest relative difference | Tolerance |
|---|---|---|---|
| Strain from bending in the plane of the tape | `GENERAL_CURVE` | 1.4e-15 | 1e-9 |
| Strain from twisting | `GENERAL_CURVE` | 1.0e-14 | 1e-9 |
| Strain from bending in the plane of the tape | `ELLIPSE` | 1.9e-16 | 1e-9 |
| Strain from twisting | `ELLIPSE` | 1.6e-14 | 1e-9 |

The largest strain from twisting in these cases is 4e-7 and the largest from bending is
2.3e-3, so the comparison of the first rests on small numbers. The tests of
`tests/test_tape.py` check it where it is large too, against the closed form of a tape
that turns along a circular coil.

### 8.2 PROCESS on eight points: the validation of the critical current of REBCO

**Reference.** PROCESS at the commit of section 1, function `jcrit_rebco` of
`process/models/superconductors.py`, with the critical temperature and the field of its
model `CROCO_REBCO`, 90 K and 132.5 T. It evaluates the expression of
`rebco_critical_current_density` with the same seven constants, for which it names no
source. They are those of Table 5.2 of P. V. Gade's thesis (KIT, 2019,
DOI 10.5445/IR/1000098163), which fits its Eq. (5.18) to measurements of SuperPower
tape in a field along the c axis of the REBCO, which is perpendicular to the tape, and
attributes them to a talk of 2011 (D. W. Hazelton, "Application of SuperPower 2G HTS
wire to high field devices", 22nd International Conference on Magnet Technology,
Marseille (2011)). PROCESS is an independent evaluation of that expression, not an
independent source of it.

**Case.** Eight points inside the range that PROCESS gives for the fit, 4.2 to 72 K
with at most 15 T below 65 K and 11.5 T from there on: 0.5, 5 and 15 T at 4.2 K, 5 and
15 T at 20 K, 10 T at 50 K, 5 T at 65 K and 10 T at 72 K. The last is at nine tenths of
the field at which the fit vanishes at that temperature.

**Tolerance.** 1e-12 of the value at each point. It was fixed in the plan of pull
request 6 and written here before the script was run. Both codes evaluate one closed
form in double precision. BForge groups its powers differently, which changes the
rounding alone.

**Script.** `validation/process_rebco.py`, run with the PROCESS of
`tools/setup_reference.sh`. It prints the critical current density that
`jcrit_rebco` gives at each point.

**Result.** Every point is within the tolerance: the largest difference is 6.7e-16 of
the value. The test `test_rebco_critical_current_matches_process` of
`tests/test_magnets.py` asserts it.

| Temperature | Field | PROCESS | Difference | Tolerance |
|---|---|---|---|---|
| 4.2 K | 0.5 T | 1.8474e11 A/m² | below 1e-15 | 1e-12 |
| 4.2 K | 5 T | 6.7058e10 A/m² | below 1e-15 | 1e-12 |
| 4.2 K | 15 T | 3.6670e10 A/m² | below 1e-15 | 1e-12 |
| 20 K | 5 T | 4.2359e10 A/m² | below 1e-15 | 1e-12 |
| 20 K | 15 T | 2.1760e10 A/m² | below 1e-15 | 1e-12 |
| 50 K | 10 T | 6.3485e9 A/m² | below 1e-15 | 1e-12 |
| 65 K | 5 T | 3.0515e9 A/m² | below 1e-15 | 1e-12 |
| 72 K | 10 T | 3.7913e7 A/m² | below 1e-15 | 1e-12 |

This shows that BForge evaluates the fit as PROCESS does. It says nothing about how
well the fit describes a tape.

### 8.3 The conductor of the thesis: a consistency check, and the critical temperature of the fit

**Reference.** Gade's thesis sizes a conductor for a toroidal field coil of EU DEMO
that carries 50 kA at 13.27 T and 4.5 K. Its Table 3.3 gives the ratio of the operating
to the critical current as 0.7, the current sharing temperature as 16.4 K and the
temperature margin as 11.9 K. It estimates them from its Figures 3.8 and 3.9 (its
Section 3.2.6), and not from its fit, which it makes in its Section 5.3.5. The
points of its Figure 3.8 are the measurements to which the fit is made, those of
its Figure 5.9, times an area of 1.90 mm²: the review of pull request 6 read 44 of
them off both figures and found that one ratio to 0.7% (reported only). The tables
of the thesis have two other areas for the REBCO in the conductor: 1.46 mm² in its
Table 3.2, for which it says the operating point was calculated, and 1.826 mm² in
its Tables 5.3 and 6.1.

| Quantity | BForge with 1.826 mm² | BForge with 1.46 mm² | Thesis | Tolerance |
|---|---|---|---|---|
| Operating over critical current | 0.697 | 0.872 | 0.7 | 5%, with 1.826 mm² |
| Current sharing temperature | 16.05 K | 9.14 K | 16.4 K | reported only |
| Temperature margin, `rebco_temperature_margin` | 11.55 K | 4.64 K | 11.9 K | 5%, with 1.826 mm² |

**Standing.** The tolerance was set after the result was known: the numbers with
1.826 mm² were computed by hand from the fit while the plan of pull request 6 was
written, to find which area the current density of the fit is over. The thesis does not
say. The comparison settles that it is the layer of REBCO: with any of the three
areas the conductor is at a fraction of its critical current of the order of the 0.7
of the thesis (0.67 with 1.90 mm²), and the conductor has fifty times as much
Hastelloy as REBCO (Table 5.3), so over the whole tape it would be at less than a
fiftieth of that. The comparison shows no more than this. The thesis does not take
its numbers from its fit, and its areas give different answers: the numbers with
1.46 and with 1.90 mm² are reported only. The test
`test_rebco_conductor_of_the_thesis` of
`tests/test_magnets.py` asserts the first and the third row with 1.826 mm².

**The critical temperature of the fit.** Table 5.2 of the thesis prints a critical
temperature of 90 K, and the fit that its Figure 5.9 plots is that of 92 K. The review
of pull request 6 found this by reading the eight plotted lines off the figure, twice
and independently, each time at more than 5000 points (reported only: the scripts are
not in this repository).

- With the critical temperature alone left free, the plotted lines give 92.00 K both
  times, with a root mean square distance from the lines of 0.6% or less. With the
  scaling constant and the field left free as well, those two come back within 0.3%
  of the printed 1.82962e8 and 132.5 T.
- With 90 K the lines at 72 and 77 K would end at 11.1 and 6.7 T. The plotted lines
  run on to their last measurements, at 11.5 and 7.5 T.

PROCESS has 90 K too, and so returns a negative critical current density at 72 K and
11.5 T, a point inside the range it gives for the fit. BForge has the printed 90 K,
which is the lower of the two: against 92 K its critical current density is lower by
0.3% at 4.2 K and 15 T, by 1.6% at 20 K and 15 T, by 1.9% at 20 K and 24.9 T and by
8% at 50 K and 10 T, by far more near the critical surface above 65 K, and it vanishes
at 72 K above 11.1 T where the plotted fit vanishes above 12.6 T. The docstrings of both
functions point here. Decided 2026-11-28: the function keeps the printed 90 K.

With 92 K the margin of `rebco_temperature_margin` is larger: by 0.4 K at 13.27 T and
4.5 K with 2.74e10 A/m² in the REBCO, and by 0.6 K at 24.9 T and 20 K with 1e10 A/m².
The thesis estimates a margin with its Eq. (5.12), which takes the critical current to
fall linearly with the temperature. `rebco_temperature_margin` does not use it.

One more observation, which is not evidence. With 92 K and 1.826 mm² the fit gives
the conductor above a current sharing temperature of 16.40 K and a margin of 11.90 K,
the numbers that the thesis estimates from its Figure 3.9, where 90 K gives 16.05 K
and 11.55 K. The thesis does not take those numbers from its fit, so the agreement
says nothing about which critical temperature the fit has. The
test `test_margin_of_the_conductor_of_the_thesis_with_the_printed_critical_temperature`
asserts the numbers of the fit with either temperature.

### 8.4 What the fit of REBCO does not show

- *It is not validated beyond its measurements, which stop at 15 T at 22 and 33 K and
  nowhere go above 20 T.* The measurements behind the fit stop at 20 T at 4.2, 14 and
  50 K, at 15 T at 22 and 33 K, and at 14.4, 11.5 and 7.5 T at 65, 72 and 77 K
  (Figure 5.9 of the thesis). PROCESS takes the fit to hold from 4.2 to 72 K, up
  to 15 T below 65 K and up to 11.5 T from there on. Beyond the measurements
  `rebco_critical_current_density` and `rebco_temperature_margin` extrapolate it. Section
  8.5 compares them above 20 T with two slides of the maker of the tape. At 4.2 K, up to
  31 T, the fit is within the tolerance of the first by the scale that was fixed, and by
  the scale of the slide's other series its points at 30 T and 31 T are outside it.
  Against the second the verdict is open by the thickness of the layer. At 50 K the fit is
  17% to 45% too high, and between the two temperatures there is nothing to compare with.
- *Its critical temperature is in doubt by 2 K.* Section 8.3 has the evidence and
  what it changes.
- *It cannot validate the coils of Stellaris.* They are at 24.9 T (section 2.2), where
  the fit gives 1.4e10 A/m² at 20 K and 2.5e10 A/m² at 4.2 K with no measurement
  behind either number. Section 2.2 still stands: the coils of Stellaris are not
  checked.
- *It is of a tape of 2011 or earlier, and understates the tapes made since.* Senatore, Bonura
  and Bagni (Supercond. Sci. Technol. 37, 115013 (2024), DOI 10.1088/1361-6668/ad7f95)
  measured tapes of 2019 to 2021 at 19 T in a field perpendicular to the tape: 960 to
  1220 A per cm of width at 4.2 K and 360 to 590 A per cm at 20 K, in layers of 2.5 to
  3.1 µm. That is 3.2e10 to 4.9e10 A/m² and 1.2e10 to 2.2e10 A/m² in the layer, where
  the fit gives 3.1e10 and 1.8e10 A/m². The current density of the fit is at the low
  end of those tapes at 4.2 K and within their spread at 20 K. Most of what they gain
  is in the thickness of the layer, which enters a design through
  `superconductor_fraction` and not through this fit. A tape made since carries more
  current and has a larger temperature margin than `rebco_temperature_margin` gives.
- *No fit with tabulated parameters that is measured above 20 T at the temperature of
  such coils was found.* The nearest is the scaling law of Succi, Ballarino, Hopkins
  and Yang (IEEE Trans. Appl. Supercond. 35, 5 (2025), DOI 10.1109/TASC.2025.3543797).
  Their own measurements reach 15 T at 4.2 K and 10 T above it, and a seminar of the
  first author (CERN, 18 April 2024, <https://indico.cern.ch/event/1271361/>)
  compares the law at 4.2 K with measurements of others up to 31 T. The paper and
  the thesis behind it could not be read for this pull request, so the law is not
  implemented. Decided 2026-11-28: the fit of Gade.

### 8.5 The fit above 20 T against the series of a talk of SuperPower

**Why.** The measurements behind the fit nowhere go above 20 T (section 8.4), and the
coils of Stellaris are at 24.9 T. A talk of the maker of the tape plots series at the
same eight temperatures, and at 4.2 K and 50 K to higher fields (issue 34). This section
compares the function with them. It was written, with its tolerance, before any point of
the plot was read.

**Reference.** Slide 5 of Y. Y. Xie et al., "Second-generation HTS wire for magnet
applications", MT-21, Hefei, October 2009 (`xie_2009_mt21_slides.pdf` of
`validation/papers.md`). Its legend names the critical current over that at 77 K without
a field, `Ic(B)/Ic(77K,0T)`, for a field along the c axis at 4.2, 14, 22, 33, 50, 65, 72
and 77 K, and in the plane of the tape at 4.2 K. Its field axis ends at 35 T, and its
right axis, from 1E-3 to 10, is that of the ratio and is logarithmic. A note says that
the factors were measured by D. Larbalestier et al. at FSU and E. Barzi et al. at
Fermilab. It is a slide of the manufacturer: it names no publication, no sample, no
criterion for the critical current and no uncertainty, and whether all series have one
denominator cannot be told.

**Case.** The eight series of a field along the c axis, each told from the others by the
colour and the shape of its key in the legend and never by the function. The series in
the plane of the tape is left out. The slide gives a ratio and the function a current
density, so each series is brought to A/m² by a factor of its own that takes nothing of
the function: the median, over the measurements of the thesis at that temperature from
1 T (the single markers of its Figure 5.9, as `validation/audits/rebco_gade_checks/`
reads them), of the current density of the thesis over the ratio of the slide at the same
field. The ratio at that field is interpolated between the two points of the slide
beside it, linearly in the field and in the logarithm of the ratio. The quotient is the
function over the scaled point. It is an error against the thesis's own measurements,
carried on by the slide. How much the factor scatters within a series says whether the
slide and the thesis have the same measurements there: within 5% they are taken to be.

**Tolerance, for each series by itself.** At 4.2, 14, 22, 33 and 50 K, at every point of
the slide that is more than 0.25 T beyond the last measurement of the thesis at that
temperature (20.0 T at 4.2, 14 and 50 K, 15.0 T at 22 and 33 K), the quotient is to be
between 1/1.16 and 1.16. That is the fit's own error inside its measurements: from 1 T
on, at these five temperatures, the function over the markers of the thesis runs from
0.865 to 1.159. The question is whether the extrapolation is worse than the fit. A series
without a point there has no result, and the function stays unverified there. At 65, 72
and 77 K the quotient is reported and has no tolerance: the function is zero above 18.4,
11.1 and 6.7 T, which section 8.3 has the cause of. Where the function is too high the
temperature margin is too large, which is the unsafe side, and the error of the margin
is reported beside the quotient at the last point of each series.

**What was known.** The fit against the thesis's own measurements is known, as above: at
the last measurement the function is 0.95 of it at 4.2 K, 1.03 at 14 K, 1.11 at 22 K,
1.09 at 33 K and 1.11 at 50 K. The review of pull request 6 read the function as 24% to
42% above the points at 50 K between 24 and 33 T, which was not reproduced
(`docs/decisions/release-3.md`, 2026-11-28). The comparison at 50 K is therefore expected
to fail and is a consistency check. That the series at 4.2 K goes on to about 31 T was
known, and no value of it. Before this section was committed only two things of slide 5
were read: its text, which is the legend, the labels of the axes and the note, and the
list of its images, none of which has the size of a plot. The points are therefore
expected to be drawn in the page, and are read from that drawing by a script. If they are
an image, they are read from its raster, as those of Figure 5.9 of the thesis were.

**What follows.** No number of the function is changed in the pull request of this
comparison. Its docstring and that of `rebco_temperature_margin` say what was found in
the place of "unverified above 20 T", and section 8.4 follows.

**Script.** `validation/audits/rebco_gade_checks/xie_series.py`, written and run after the
commit that fixed everything above (`fd1639d`). The plot is drawn in the page. The labelled
ticks of the two axes lie on a straight line within 0.009 T and 0.0008 of a decade, 0.2%
of the ratio. The script evaluates the fit by itself, and the tests hold the function to
its scaled points.

**What the plot turned out to have.** Two things were not foreseen.

- The legend lies over the plot between 20 T and 33 T, below a ratio of 0.08. Seven
  points of the series at 50 K, from 22 T to 33 T, are drawn under it: they are in the
  file and cannot be seen on the slide. Whether they were meant to be shown is not known.
- The series at 4.2 K has two branches, from 0 to 16 T and from 4 to 31 T, which differ by
  6% to 9% at the fields from 10 to 16 T where both have a point. The rule for the factor does not say
  which to take. The second is taken, which alone goes beyond 20 T, with the eight
  measurements of the thesis that it spans. With the factor of the first, 1.989e10 A/m²,
  the quotients would be 9% larger, from 1.06 to 1.12, and the verdict the same.

**Result.**

| Temperature | Factor, A/m² | Scatter of the factor | Points beyond the measurements | Function over the slide | Verdict |
|---|---|---|---|---|---|
| 4.2 K | 2.175e10 | −16.9% to +7.1% | 7, from 22 T to 31 T | 1.025 at 22 T, 1.010 at 25 T, 0.966 at 31 T | within the tolerance |
| 14 K | 2.462e10 | −1.7% to +0.9% | none: the slide ends at 15 T | | no result |
| 22 K | 2.470e10 | −1.3% to +1.0% | none: the slide ends at 15 T | | no result |
| 33 K | 2.471e10 | −0.4% to +0.6% | none: the slide ends at 15 T | | no result |
| 50 K | 2.452e10 | −1.2% to +1.3% | 7, from 22 T to 33 T | 1.171, 1.257, 1.346, 1.418, 1.393, 1.424 and 1.454 | not within the tolerance |
| 65 K | 2.517e10 | −0.9% to +1.4% | 4, from 15.4 T to 18.4 T | 0.771, 0.659, 0.392 and 0 | reported only |
| 72 K, 77 K | 2.514e10, 2.519e10 | −2.5% to +2.8%, −1.1% to +6.3% | none | | no result |

- *The slide and the thesis have the same measurements from 14 K to 72 K*, but for one
  of the thesis at 14 K and 20 T, which the slide does not have: the factor scatters
  within 3% in each series. At 77 K it scatters by 6.3%, beyond the 5%, and the
  seven factors from 14 K to 77 K are within 3% of one another. At 4.2 K the thesis has
  another series: the factor is 12% below the others, and it does not scatter but rises
  with the field, from 1.81e10 A/m² at 4 T to 2.33e10 A/m² at 20 T.
- *At 4.2 K the fit is within the tolerance up to 31 T by the rule that was fixed*, and
  how well it does depends on the scale, because the factor drifts. With the median of
  the factor it is within 4% of the slide. With the factor of the seven other series,
  2.471e10 A/m², it is 10% below the slide at 22 T and 15% below it at 31 T, and the
  points at 30 T and 31 T, 0.854 and 0.850, are then outside the tolerance of 0.862
  (reported only). With the factor of the first branch it is 6% to 12% above the slide.
  Which of the three is right cannot be told, since the slide does not say whether its
  series at 4.2 K shares the sample and the denominator of the others, so that the side
  of the error is open. The second source, below, does not decide it.
- *At 50 K the fit is too high above 20 T*, by 17% at 22 T, 26% at 24 T and 45% at 33 T.
  The review of pull request 6 had read 24% to 42% between 24 and 33 T. A tape with the current
  density of the slide has no margin left, and `rebco_temperature_margin` gives it 1.1 K at
  22 T, 1.4 K at 26 T and 0.7 K at 33 T, which is the unsafe side. At 4.2 K the same error
  is between +0.8 K and −1.0 K with the median factor, between −3.4 K and −4.8 K with that
  of the other series and between +1.5 K and +3.5 K with that of the first branch. These
  errors are what the function gives at the scaled points: the tests hold those at 50 K.
- *At 65 K the fit is too low* beyond the measurements, by about 0.5 K to 1.0 K of margin,
  with the cause of section 8.3.
- *Between 4.2 K and 50 K nothing is known above 20 T.* The coils of Stellaris, at 20 K and
  24.9 T, are there. At 4.2 K the fit is within the tolerance by the scale that was fixed,
  and by that of the slide's other series its points at 30 T and 31 T are outside it. At
  50 K it is 26% too high at 24 T and 35% at 26 T.

**A second source at 4.2 K: the case.** Added 2026-12-15 for issue 97, and committed,
with its tolerance, before any point of the plot was read by a script. It is a
consistency check by `validation/README.md`, because the result is roughly known: see
"What was known".

*Reference.* Page 7 of D. W. Hazelton, "Application of SuperPower 2G HTS wire to high
field devices", MT-22, Marseille, September 2011 (`hazelton_2011_mt22_slides.pdf` of
`validation/papers.md`), the talk to which the thesis credits its measurements. Its
right plot, at 4.2 K, has the critical current of 4 mm of width in A against the field
in T, on two logarithmic axes, for three tapes: undoped, and doped with zirconium in the
fiscal years 2009 and 2010, each in a field perpendicular to the wire and parallel to
it. The page credits measurements at the NHMFL. It is a slide of the manufacturer, as
that of 2009 is. It gives a current and not a ratio, so it is brought to a level without
the thesis. It needs the thickness of the layer of REBCO instead, which the plot does
not state.

*Case.* The undoped tape in a perpendicular field. That it is the tape of the fit is an
inference: the measurements of the thesis are those of a slide of October 2009 from 14 K
to 72 K (above), and the two other tapes are named after their zirconium. The last check
below can confirm or refute it. The quotient is the function times 4 mm times the
thickness, over the current of the point. It is formed with the two thicknesses that the
two talks print for a wire the maker sells or produces: 1.0 µm, of the drawing of the
layers of its tape SCS4050 on slide 2 of the talk of 2009, and 1.1 µm, which the left
plot of page 7 states for a "production wire" with 310 A per cm of width at 77 K without
a field. Neither is stated for the tape of the right plot, so the 10% between them is an
uncertainty of the level. The plot is an image, so the points are the centres of the
markers in its raster, told apart by colour and shape, on axes fitted to the ticks. A
marker that another one hides is left out, and is named in the result.

*Tolerance.* Between 1/1.16 and 1.16, as above, at every point beyond 20.25 T. The
verdict is "within the tolerance" if that holds with both thicknesses, "not within the
tolerance" if it holds with neither, and "open by the thickness" otherwise.

*Which scale of the slide of 2009 it supports.* At each point of page 7 that the second
branch at 4.2 K of the slide of 2009 spans, the current over the ratio of that branch,
interpolated as above, is the critical current at 77 K without a field by which the two
would be one measurement. If it scatters by no more than 5% about its median, they are
taken to have one shape. The median over the points beyond 20.25 T, over 4 mm and the
thickness, is a factor in A/m², to be set beside the three above: 2.175e10 (the median
of the thesis), 2.471e10 (the other series) and 1.989e10 (the first branch). A scale is
supported if it is the nearest of the three, by their ratio, with both thicknesses. If
the nearest is another with the other thickness, this source does not decide.

*Whether the thesis has these measurements.* At each measurement of the thesis at 4.2 K
that a series of page 7 spans, the current of the series, interpolated linearly in the
logarithms of the field and of the current, over 4 mm and over the current density of
the thesis is a thickness. If it scatters by no more than 5% about its median, the two
are taken to be the same measurements, and the median to be the thickness by which the
thesis divided. The quotient beyond 20.25 T is then given with that thickness too,
beside the verdict and not in its place. This is done for each of the three tapes in a
perpendicular field.

*What was known.* The physics review of issue 34 read the page by eye: about 110 A, 93 A
and 85 A at 19 T, 25 T and 31 T for the undoped tape, where the function with 1.0 µm
gives 125 A, 101 A and 83 A. By that reading the quotient is about 1.08 at 25 T and 0.97
at 31 T with 1.0 µm, within the tolerance, and 1.19 and 1.07 with 1.1 µm, of which the
first is outside it: the verdict is expected to be "open by the thickness". For this
case the page was looked at for its axes, its legend and its text. The first and the
last marker of the undoped tape, at about 0.5 T and 31 T, lie beside the axes and were
seen with them, the last at a little under 90 A, as the review had it. The script was
written before this was committed and had been run only on an artificial plot, made of
the markers of the legend at random places, all of which it found within 0.1 px. The two
checks that follow the tolerance have not been evaluated.

*What follows.* No number of the function is changed by it.

**A second source at 4.2 K: the result.**
`validation/audits/rebco_gade_checks/hazelton_series.py`, first run after the commit
that fixed the case (`9b4290b`). A pixel of the plot is 1.1% of the field and of the
current, and the ticks lie on the two axes within half a pixel. The finder of the
markers was corrected with the plot in view, and the case and its tolerance were not:
after the first run, in which it took the paler markers of the parallel field for those
of the perpendicular one and missed undoped markers that overlap, and in the review of
the pull request, for the place of a key and for markers that a later one covers in
part. It finds all 19 markers of the undoped tape. None is hidden, so that none is left
out: the one at 27 T shows a third of its line, the least of them. Their fields lie
within 0.4 px of round ones, 0.5, 1, 2, 3, 4, 5 and 7 T and every 2 T up to 31 T, which
the finder does not know.

| Field | Current of 4 mm | Function over it, 1.0 µm | Function over it, 1.1 µm |
|---|---|---|---|
| 20.97 T | 104.8 A | 1.106 | 1.217 |
| 22.96 T | 99.0 A | 1.092 | 1.201 |
| 24.89 T | 94.1 A | 1.075 | 1.182 |
| 26.96 T | 92.8 A | 1.017 | 1.118 |
| 28.94 T | 88.9 A | 0.995 | 1.094 |
| 30.90 T | 86.2 A | 0.964 | 1.060 |

- *The verdict is "open by the thickness"*, as expected. With 1.0 µm the function is
  within the tolerance at all six points, and with 1.1 µm it is above it at 21 T, 23 T
  and 25 T. It is within it at all six with any thickness from 0.90 µm to 1.04 µm. The
  quotient falls by 13% from 21 T to 31 T, whatever the thickness.
- *It does not decide between the scales of the slide of 2009.* The two have no one
  shape: the current over the ratio rises from 67 A at 5 T to 87 A at 31 T, 15% below to
  11% above its median. Beyond 20.25 T the median is 83.5 A, which is a factor of
  2.09e10 A/m² with 1.0 µm and of 1.90e10 A/m² with 1.1 µm. The nearest scale is the
  median of the thesis with the first, by a ratio of 1.042 against 1.050 for the first
  branch, which differ by less than a pixel of the plot, and the first branch with the
  second. Without the point at 31 T, the last of both, the first branch would be the
  nearest with both. The scale of the slide's other series, 2.471e10 A/m², by which the
  fit is 10% to 15% below the slide, is the farthest in each case, 1.18 to 1.33 times
  the factor. It would need a layer of 0.84 µm, thinner than the two that are printed.
- *What the slide of 2009 says of its own level.* Added 2026-12-16, at the maintainer's
  request. The note of slide 5 also says that its Je is calculated from a critical
  current of 100 A for 4 mm of tape at 77 K without a field. This Je is over the whole
  tape: its axis has 25 kA/cm² at a ratio of one, which is that current over 4 mm by 100
  µm. Slide 5 states no thickness of the layer, and slide 2 draws 1 µm. Over 4 mm by 1.0
  µm the 100 A are 2.5e10 A/m², within 2% of the factors of the seven series other than
  that at 4.2 K. This suggests, and does not prove, that the thesis divided by a layer
  of 1.0 µm.
- *The thesis does not have these measurements*, by the 5% that were fixed. The
  thickness scatters from 4% below to 13% above its median for the undoped tape, from
  16% below to 43% above for that of 2009, and from 12% below to 15% above for that of
  2010. That the undoped tape is that of the fit is therefore not confirmed. It is the
  nearest in shape: from 6 T to 20 T its thickness is 0.85 µm to 0.90 µm.
- *The error of the margin.* At the six points `rebco_temperature_margin` gives a tape
  with the current of the page between −1.1 K and +3.2 K with 1.0 µm, and between +1.6 K
  and +6.0 K with 1.1 µm, where it has none left. A pixel in the current moves these by
  0.3 K. At the 25 T of the coils of Stellaris, at 4.2 K, the fit is 7% or 18% above the
  page.

## 9. Where the sources of the models come from, and how they compare

The docstrings say what each function computes, from which source and where that
source holds. They point here for what sections 1 to 8 do not already say: where a
source takes its numbers from, how it compares with other sources and codes, the size
of an error that a docstring used to state, and what the gradient of a function is
where the function returns `nan`.

### 9.1 The energies of the deuterium-tritium reaction

The value usually quoted for the kinetic energy of the neutron, 14.1 MeV, divides a
rounded reaction energy in the ratio of the mass numbers. `DT_NEUTRON_ENERGY`, 14.03 MeV,
is that of two-body kinematics with the CODATA 2022 masses. The value usually quoted
for the alpha particle is 3.5 MeV, where `DT_ALPHA_ENERGY` is 3.56 MeV.

### 9.2 The models of the plasma: how their sources differ

- *The ISS04 scaling.* Studies differ in the power they insert into the scaling of H.
  Yamada et al., Nucl. Fusion 45, 1684 (2005), DOI 10.1088/0029-5515/45/12/024, Eq. (5).
  Yamada et al. take the absorbed heating power (p. 1685). `iss04_confinement_time`
  takes the power lost by transport, with core radiation counted separately. J. Lion
  et al., Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf, call the power
  of their Eq. (9) "the combined effective plasma heating" (p. 4). PROCESS, by its
  default `i_rad_loss` of 1, takes the heating power less the radiation of the core,
  and Lion et al. (2025), p. 9, replace the heating power by the energy of the plasma
  over the confinement time. Eq. (9) of Lion et al. (2021) prints the density exponent
  as 0.52. Yamada et al. and the
  PROCESS code have 0.54, which `iss04_confinement_time` uses. Yamada et al. define the
  rotational transform `iota_2/3` at r/a = 2/3 (p. 1685), where `iss04_confinement_time`
  and section 2 take it. Lion et al. take it at s = 2/3, with s a flux surface
  coordinate, which is another surface. The plant keeps that convention of release 1 for
  ISS04, although its Sudo limit now takes the absorbed power
  (`docs/decisions/release-1.md`).
- *The Sudo density limit.* The limit of S. Sudo et al., Nucl. Fusion 30, 11 (1990), DOI
  10.1088/0029-5515/30/1/002, has been exceeded in W7-X and LHD (Lion et al. (2021), Eq.
  (20) and the text below it). Sudo et al. take the absorbed power, the power deposited
  less that lost by fast particles of the neutral beams (p. 12). Since 2026-11-29 the
  plant gives `sudo_density_limit` the absorbed power of a steady state, the power lost
  by transport plus the bremsstrahlung, where PROCESS gives it the power lost by
  transport (`st_sudo_density_limit`, called with `p_plasma_loss_mw`).
- *The beta.* Studies differ in the field strength they insert into the
  volume-averaged beta. `plasma_beta` takes the one it is given. Section 1 says what
  dividing by the field on the axis, where PROCESS divides by the total field, makes of
  the beta of `helias_5b`.
- *Bremsstrahlung.* `bremsstrahlung_power` takes its coefficient from P. E. Stott,
  Plasma Phys. Control. Fusion 47, 1305 (2005), DOI 10.1088/0741-3335/47/8/011, Eq.
  (13): 5.35e3 W/m³ at an electron density of 1e20 m⁻³, an electron temperature of 1 keV
  and an effective charge of 1. The coefficient of the NRL Plasma Formulary (2023), p.
  58, "Atomic physics and radiation", Eq. (30), converted to these units, is 5.34e3
  W/m³. Stott multiplies the expression by a relativistic factor, his Eq. (14), which is
  8% for a hydrogen plasma at 10 keV and which `bremsstrahlung_power` takes at the local
  temperature since 2026-11-29. The code cfspopcon takes both from Stott. Over the
  profiles of the HELIAS 5-B input the factor raises the radiation by 4.7%, 7.1% and
  9.5% at central temperatures of 10, 15 and 20 keV.

### 9.3 Where the model of Sheffield and Spong comes from

J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion Sci. Technol.
70, 36 (2016), DOI 10.13182/FST15-161, take the cost model of `bforge.cost` from an
earlier paper on the generic reactor, which could not be consulted. The report of the
first paper on that reactor could: J. Sheffield et al., "Cost assessment of a generic
magnetic fusion reactor", ORNL/TM-9311 (1986). Its Eq. (3.6), p. 24, has the direct
capital cost in dollars of 1983 in the form of the model, and the text below it calls the
factor 1.15 a contingency factor. Sheffield and Spong take the factor 1.6 by which a
modular coil is longer than the circle of its average radius, which `coil_volume` uses,
from the ARIES-CS design (their Section III.B.1).

### 9.4 The peak field on the coils: the form of PROCESS and Eq. (39) of Lion et al.

Eq. (39) of Lion et al. (2021) prints the expression of `peak_coil_field` without the
factor `2 pi` and with the square root of the winding pack area in place of the radial
width `w` of the winding pack. The form of `peak_coil_field` is the one the PROCESS code
evaluates (`bmax_from_awp` in `process/models/stellarator/coils/coils.py`), for which
the parameters distributed with that code are fitted.

Neither has the ratio of the sides of the winding pack but through its width or its area.
`peak_coil_field` has a factor for it since pull request 10, which is 1 at the ratio that
the parameters belong to (section 20.1). The comparison with PROCESS in section 1 is at that
ratio, 1.2, so the factor does not enter it.

### 9.5 The critical current density of Nb3Sn: the strand of PROCESS

`nb3sn_critical_current_density` has the parameters of the ITER reference strand for
toroidal field conductors (M. Kovari et al., Fusion Eng. Des. 104, 9 (2016),
DOI 10.1016/j.fusengdes.2016.01.007, Table 1). The PROCESS code now evaluates the same
expression with the parameters of another strand (`C` = 19922 A T, `C_a1` = 44.48,
`C_a2` = 0), so its values are about a fifth higher. Section 10 says at which
strains.

### 9.6 The neutron fluence at the coils: the fit of PROCESS

`coil_neutron_fluence` is the fit of `sc_tf_coil_nuclear_heating_iter90` in
`process/models/stellarator/stellarator.py` of the PROCESS code. PROCESS describes it
only as an exponential fit to ITER data of 1990 for a stainless steel shield, with no
further reference, and applies it to the first wall and the blanket as if they were
steel. Without any shield the fit gives 8.76e18 neutrons per m² and second for a wall
load of 1 MW/m², twenty times the 4.4e17 neutrons of 14 MeV per m² and second that carry
that load.

**The plant takes the peaked wall load.** It gives `coil_neutron_fluence` the
`neutron_wall_load`, which includes `wall_load_peaking`. PROCESS gives its fit the
average wall load and only prints its peaking factor. The fluence of the plant is
therefore that peaking, 1.6 in the presets of PROCESS, times the fluence of PROCESS for
the same layers. Decided 2026-11-29: the plant keeps the peaked load, which is
deliberately conservative (`docs/decisions/release-1.md`).

### 9.7 The error of the sums over the uniform grid of a coil

Every integral along a coil is a sum over the uniform grid of its curve parameter. The
docstrings say how the error of each sum falls with the number of points. This section
gives its size, as the docstrings gave it until they were brought in line with the rule
of `CLAUDE.md`. They did not say how these sizes were found, and no test asserts them.
The figures of the second item were measured as the end of this section says.

- *The field of a coil on itself.* With `a / |r'|` near 0.01 the error of the sum of
  `curve_self_magnetic_field` is about 1e-3 of the field with 32 points and a few times
  1e-5 with 128. For one coil at that ratio, S. Hurwitz, M. Landreman and
  T. M. Antonsen (arXiv:2310.09313) report 1% with 12 points of Gauss-Legendre
  quadrature, and with slightly more points on a uniform grid. The same holds for
  `winding_pack_self_magnetic_field`.
- *The field of the other coils.* For coils that are side by side, as the turns of a
  solenoid are, with points whose spacing along the coils equals the distance between
  them, the error of the sum of `curve_set_force_per_length` is of the order of 1e-2
  of the field of the other coil, and of a few times 1e-5 with half that spacing.
  Where a coil lies in the plane of another and outside it the error is larger. For
  circles at a distance of 0.39 of the radius of the other it is 5.9e-2 of the field
  with that spacing, 4.1 times that of circles side by side, and 4.05e-4 with half of
  it, 10.6 times. The ratio grows with the distance. Within the other, in its plane,
  the error is smaller than side by side.
- *The inductances.* With `a / |r'|` near 0.03 the error of the sum of
  `curve_inductance_matrix` for a self-inductance is about 1e-4 of it with 64 points
  and about 1e-5 with 128. For a mutual inductance, with points whose spacing along the
  coils equals the smallest distance between them, it is of the order of 1e-3 of the
  mutual inductance, and of 1e-6 with half that spacing.

**The figure of a coil in the plane of another.** It was measured on 2026-12-09 by
`validation/other_coil_sum_error.py`, which was committed before it was run, together
with the figures that it was to give and the rules by which those of coils side by side
would stand. The coils are circles, and the radius is that of the coil whose field is
summed. The distance between the coils is d = 2π/N of the radius, with N points on the
coil whose field is summed, spaced by d, or 2N points, spaced by d / 2. Each figure is
the largest relative error of the field vector, against the closed form of a circular
loop, over 32 places of a point in each spacing of the grid. The check through the force
gives the same figures to the four digits printed. The two arrangements outside the
other coil in its plane, around it and beside it, give the same figures: they have the
same point nearest to it.

| Distance, of the radius | Side by side, spacing d | Side by side, spacing d / 2 | In the plane and outside, spacing d | In the plane and outside, spacing d / 2 | Ratio, spacing d | Ratio, spacing d / 2 |
|---|---|---|---|---|---|---|
| 0.785 (N = 8) | 2.07e-2 | 6.27e-5 | 1.62e-1 | 2.17e-3 | 7.85 | 34.6 |
| 0.393 (N = 16) | 1.42e-2 | 3.81e-5 | 5.88e-2 | 4.05e-4 | 4.14 | 10.6 |
| 0.196 (N = 32) | 1.28e-2 | 3.32e-5 | 3.02e-2 | 1.34e-4 | 2.36 | 4.04 |
| 0.098 (N = 64) | 1.25e-2 | 3.21e-5 | 2.03e-2 | 6.96e-5 | 1.62 | 2.17 |

The figures of coils side by side stand: at 0.098 of the radius the error is 1.25e-2
with the spacing d and 3.21e-5 with d / 2, within the 3e-3 to 3e-2 and the 1.5e-5 to
9.9e-5 that were fixed for them. In the plane and outside, at 0.39 of the radius, the
ratio is 4.14 with the spacing d and 10.6 with d / 2, and over the four distances it runs
from 1.62 to 7.85 and from 2.17 to 34.6. "Up to ten times at a distance of 0.4 of the
radius" therefore held for the spacing d / 2 alone, which the sentence did not say.
Within the other coil, in its plane, the error is 1.58e-5 to 7.48e-3 with the spacing d
and 9.54e-11 to 1.38e-5 with d / 2, below that of coils side by side at every distance.

### 9.8 The strain of a tape: the sum of its two parts

`tape_strain` adds the strain from bending and the strain from twisting, which takes
the two strains to lie along the same direction. That overestimates the strain of a
tape by 15 to 20% (C. Paz-Soldan, J. Plasma Phys. 86, 815860501 (2020),
arXiv:2003.02154, Eq. (3) and Sec. II A).

### 9.9 The gradient where a profile function returns `nan`

`fusion_power`, `line_averaged_density`, `thermal_energy` and `bremsstrahlung_power`
return `nan` for a negative profile exponent, and `fusion_power` and
`bremsstrahlung_power` for a negative temperature on the axis. Since 2026-12-25 (issue
116) the derivative of each with respect to every argument is zero there, in forward
and in reverse mode, so that the `nan` of one entry of an array makes no derivative of
another entry `nan`. An optimizer that reads only the gradient sees a stationary point
there. `tests/test_plasma.py` and `tests/test_fusion.py` assert it at points of each
function, and `tests/test_edge_derivatives.py` beside entries inside the domain.

Before that change `jax.grad` returned zero at some of these points and `nan` at
others. What follows was sampled on 2026-11-30, was asserted by no test, and describes
the code up to 2026-12-25:

- *The points.* `fusion_power(425.0, 1e20, 1e20, 15 * KEV, α_n, α_T)`,
  `line_averaged_density(3e20, α_n)`,
  `thermal_energy(1400.0, 2e20, 1.8e20, 15 * KEV, 14 * KEV, α_n, α_T)` and
  `bremsstrahlung_power(1400.0, 2e20, 15 * KEV, 1.5, α_n, α_T)`, with each exponent at
  -30, -10, -3, -2.5, -2, -1.5, -1, -0.75, -2/3, -0.5, -0.4, -0.25, -1e-3 and -1e-12,
  and for the functions of two exponents the other one at each of these and at 0, 0.35
  and 1.2. Each function returns `nan` at every one of these points.
- *`fusion_power`.* The gradient is zero for all six arguments wherever both exponents
  are -3 or above. It is `nan` for all six where the temperature exponent is -10 or
  -30 or the density exponent -30. With a temperature on the axis of -15 keV or of
  -1e-3 keV and exponents of 0.35 and 1.2, it is zero for the temperature and for the
  temperature exponent and `nan` for the other four arguments.
- *`line_averaged_density`.* The gradient is zero for the exponent at all 14 points. For
  the density it is `nan` at the five negative integers and zero at the nine other
  points.
- *`thermal_energy`.* The gradient is zero for all seven arguments, except at the five
  points where the two exponents add up to -1, where it is `nan` for all seven.
- *`bremsstrahlung_power`.* With `a = 2 α_n + α_T / 2`, the gradient is zero for all six
  arguments wherever both exponents are -3 or above, except at the five points where
  `a` or `a + α_T` is -1, where it is `nan` for all six. Where an exponent is -30 it is
  `nan` for all arguments but the effective charge, and so it is at a density exponent
  of -10 with a temperature exponent of -2 or below. With a temperature on the axis of
  -15 keV it is `nan` for all six.

### 9.10 The variance of the speed of a curve: Wechsung et al. and SIMSOPT

`curve_speed_variance` is the variance of the speed of a curve over the points of its
grid, over the square of the mean speed. The supporting information of F. Wechsung et
al. (PNAS 119, e2202084119 (2022)) names the variance of the incremental arc length as
one way to keep the parameter of a coil even, in the paragraph before its Eq. [4], and
then takes another: the variance of the means of the incremental arc length over
`2 NF` intervals of the parameter, for a coil of the order `NF`. The
`ArclengthVariation` of SIMSOPT 1.11.1 (`src/simsopt/geo/curveobjectives.py`) is, as
its source reads, the variance of those means over a number of intervals that it is
given, in m^2, with the parameter running from 0 to 1. With one interval for each point
that is `4 pi^2` times the variance of the speed here, and `curve_speed_variance` is it
over the square of the length of the curve as the grid sums it. No test compares the
two, and no run of SIMSOPT for it is recorded here.

(validation-reverse-mode-of-a-thin-conductor)=
### 9.11 The derivatives of the self-field of a thin conductor in reverse mode: reported only

With respect to the coefficients of the curve, reverse-mode differentiation of
`curve_self_magnetic_field` and of `curve_self_force_per_length` loses digits where the
conductor is thin against the coil. Forward mode does not.
`validation/thin_conductor_derivatives.py` takes the derivative of a weighted sum of each
result along one change of a coil about 2 m across, with 64 points, in three ways: in
forward mode, in reverse mode and by a central difference with a step of 1e-6 m. The
central difference is within 4.9e-9 of forward mode, relative to it, at every radius.
Reverse mode differs from forward mode by this much of it:

| Conductor radius | The field | The force |
|---|---|---|
| 0.1 m | 5.7e-15 | 7.5e-15 |
| 1 cm | 1.3e-12 | 2.2e-12 |
| 1 mm | 9.9e-10 | 2.6e-9 |
| 0.1 mm | 6.8e-7 | 1.0e-5 |
| 10 µm | 5.1e-4 | 8.8e-3 |
| 1 µm | 1.5 | 4.0 |

Run on 2026-12-25 with JAX 0.12.1, and asserted by no test. The functions of a rectangular
winding pack evaluate the same expression with another length in it (section 5) and were
not measured. Issue 116 of the repository reported the loss.

## 10. An audit of the sources of the fits and tables of constants

On 2026-11-29 the source of every fit and table of constants in `src/` was read again by
the `source-auditor` agent, one source at a time, after the code existed. Each audit
compares what BForge takes with what the source prints, evaluates the printed equation
with the printed constants against a number or a curve of the same source, and says
where its data stop. The source sheets are in `validation/audits/`, with the scripts
they name beside them in a folder `<sheet>_checks/`, and the files read are listed in
`validation/papers.md`. Each statement below rests on
the sheet of its audit, unless it says that it was checked again: then it was reproduced
outside the audit, in the source, with `bforge` or with the reference code. No number of
the code or of a test was changed.

Five sources that the audit could not open were saved afterwards by the maintainer:
Bosch and Hale (1992), Stott (2005), Sudo et al. (1990), Yamada et al. (2005) and the
NRL Plasma Formulary, in its edition of 2023. What this section says of them was read in
them on 2026-11-29, outside the audit.

| Source | Used by | Verdict | What the source was checked against |
|---|---|---|---|
| Bottura and Bordini (2009); Kovari et al. (2016), Table 1 | `nb3sn_critical_current_density` | consistent | Fig. 3 of Kovari et al.: 45 points within 0.18 A in the preprint, 40 points within 0.42 A, one pixel, in the journal version |
| Gade (2019), Eq. (5.18) and Table 5.2 | `rebco_critical_current_density`, `rebco_temperature_margin` | inconsistent | Fig. 5.9 of the thesis, which is drawn with 92 K, not the printed 90 K |
| Sheffield and Spong (2016), Appendix A and Table X | `bforge.cost`, the volumes of `bforge.geometry` | consistent | Table IX and Sec. IV.A, within 0.15% with 24 coils |
| PROCESS at the commit of section 1, and Lion et al. (2021) | `coil_neutron_fluence`, `peak_coil_field`, `cryogenic_electric_power`, the preset "Helias 5b" | inconsistent | Table 2 and Eq. (39) of Lion et al., and the preset itself |
| Bosch and Hale (1992), Eqs. (12) to (14) and Table VII | `deuterium_tritium_reactivity` | consistent | Table VIII of their erratum (1993), 27 rows |
| Yamada et al. (2005), Eq. (5); Sudo et al. (1990), Eq. (17) | `iss04_confinement_time`, `sudo_density_limit` | printed as BForge has them | no number of the sources was evaluated |
| Stott (2005), Eqs. (13) and (14) and Table 1; NRL Plasma Formulary (2023), Eq. (30) | `bremsstrahlung_power` | consistent | each other, within 0.1%; Table 1 of Stott, four profile factors |
| CODATA 2022 | `bforge.constants` | consistent | `scipy.constants` of SciPy 1.18.1, checked again outside the audit |

What the audits found:

- *Nb3Sn.* The form and the eight constants of the reference strand are printed as
  BForge has them. The ranges of 2.35 to 16 K, 0.5 to 19 T and -1.5% to 0.4% are, in
  Bottura and Bordini, the envelope of the datasets of several strands on which they
  tested the form, "each obtained for a different range", and neither source says over
  which range the constants of the reference strand were fitted: checked again in the
  paper. The docstring now gives the range as that of the datasets on which the form
  was tested. The division of the current of the strand by
  its non-copper area is not printed, and PROCESS makes the same division. Checked
  again with PROCESS: its values are 1.207 times those of BForge at zero strain, 1.17
  to 1.20 times at -0.3% and 1.22 to 1.27 times at +0.4%, but 0.39 to 1.15 times at
  -0.8%, between 4.2 and 6 K and 5 and 16 T. The
  audit read the arXiv preprint of Kovari et al., because the journal version could not
  be opened. The maintainer saved the journal version afterwards, and a second audit
  read it on 2026-11-29: it prints Eqs. (10) to (17), Table 1 and Fig. 3 under the same
  numbers and with the same constants as the preprint. Its Fig. 3 is an image, where the
  preprint's is drawn in vectors, and the printed equation lands on it at 40 points
  within 0.42 A, one pixel of the image.
- *Kovari et al., Sec. 7.1 and Table 3.* The second audit also read the pumping
  fractions and the efficiencies that the docstrings of `coolant_pumping_power` and
  `gross_electric_power` quote, which no code uses. Sec. 7.1 applies a pumping fraction
  to each of the first wall, the breeder zone, the divertor and the shield. Table 3
  gives 41.1% for a plant cooled by helium only where the heat of the divertor is
  discarded, and `0.411 - 0.339 f`, with `f` the fraction of the heat that goes to the
  divertor, where that heat is used. The docstrings now say both: checked again in the
  paper.
- *REBCO.* Table 5.2 prints 90 K and Fig. 5.9 is drawn with 92 K, as section 8.3 says.
  The audit, fitting the critical temperature, the field and its exponent together to
  the eight plotted lines, finds 91.98 K, 132.37 T and 1.5398. Against the measured
  points the fit with 92 K is closer overall, and the one with 90 K closer at the last
  points of 50 and 65 K. Table 5.2 gives the field of the fit as "parallel to c plane"
  and Fig. 5.9 as "parallel to c-axis". Eq. (5.12) of the thesis gives a current
  sharing temperature of 24.3 K for its conductor, not the 16.4 K of its Table 3.3.
- *Sheffield and Spong.* Appendix A and Table X are printed as BForge has them, and
  reproduce the source's own volumes and costs. The restatements in Sec. IV.A and
  Table IX disagree with Appendix A in five places, among them the fusion island cost
  of Sec. IV.A.1 and the "C_FI" of Table IX, and Appendix A is the form that gives the
  source's numbers. The radius `R_c + a_c + w / 2` of the fusion island is the outer
  side of the winding pack, since Eq. (25) measures `a_c` to the centre of the coil:
  checked again in the paper, and the docstring of `fusion_island_volume` now says so.
  Without the costs that `operating_cost` leaves out, the cost of electricity of the
  source's reference plant is 6.2% below its 117.7 mill/kWh.
- *The fits and the preset of PROCESS.* BForge copies each as PROCESS evaluates it.
  The disagreements are inside the sources:
  - Eq. (39) of Lion et al., as printed, gives 69.5 T at the reference point of the
    preset and 99.8 T for the Helias 5 of their Table 2, which prints 14.5 T. The form
    of the code gives 14.52 T there.
  - The peaking factor of 1.6 of the presets is not in Lion et al. Their Table 2 gives
    ratios of the largest to the average wall load of 1.53, 1.59 and 1.56.
  - The preset "Helias 5b" disagrees with itself. Its fit gives 10.54 T at its own
    reference point, with its winding pack of 0.48 m² and a ratio of its sides of 1.2,
    0.759 m wide along the radius: 7.8% below the 11.44 T that it stores as the peak
    field there, checked again with `peak_coil_field`. Its 98 MN/m is not its 120 MN/m³ times its
    0.48 m², as section 7.3 says.
  - PROCESS takes the fluence at the coils with the average wall load, and only prints
    its peaking factor: checked again in its code. The plant gives
    `coil_neutron_fluence` the `neutron_wall_load`, which includes
    `wall_load_peaking`, so its fluence is that peaking times the fluence of PROCESS
    for the same layers. Decided 2026-11-29: the plant keeps the peaked load, as section
    9.6 says.
- *Bosch and Hale.* The paper prints the form of its Eqs. (12) to (14) and the constants
  of the deuterium and tritium column of Table VII (p. 625) as BForge has them. It gives
  the fit as valid for 0.2 to 100 keV, with a largest deviation of 0.25% from the
  reactivities that it was fitted to (Table VII), and an uncertainty of 3% for those
  reactivities (p. 626). Its Table VIII stops at 50 keV, so the paper prints no value
  above 50 keV to check the fit against: there the fit rests on that statement of its
  range. The erratum, Nucl. Fusion 33, 1919 (1993), reprints Table VIII with the rows of
  1.3 and 1.8 keV corrected, and `deuterium_tritium_reactivity` reproduces its 27 rows
  of deuterium and tritium, from 0.2 to 50 keV, to the four printed figures: checked
  again with `bforge`.
- *ISS04 and Sudo.* Yamada et al. print ISS04 as their Eq. (5) (p. 1689), with the
  constants and exponents that BForge has. P is the absorbed heating power in MW, the
  density the line average in 1e19 m⁻³ and `iota_2/3` the rotational transform at r/a =
  2/3 (p. 1685), where `iss04_confinement_time` and section 2 take it. Lion et al.
  (2021) take it at s = 2/3, with s a flux surface coordinate (their Eq. (9)), and print
  0.52 for the density exponent, as section 9.2 says. The database of ISS04 spans major
  radii of 0.94 to 3.82 m, minor radii of 0.09 to 0.63 m, fields of 0.44 to 2.56 T,
  densities of 0.22e19 to 34e19 m⁻³ and powers of 0.04 to 6.5 MW (Tables 1 and 2), and
  its largest device is LHD: the docstring, which called it a fit to small and
  medium-sized devices, now gives that range. Sudo et al. print the density limit as
  their Eq. (17) (p. 16), with P the absorbed power in MW, the power deposited less that
  lost by fast particles of the neutral beams (p. 12), from four devices with major
  radii of 0.9 to 2.2 m and minor radii of 0.07 to 0.2 m (Table I). Both papers take the
  absorbed power. Since 2026-11-29 the plant gives `sudo_density_limit` the absorbed
  power, and `iss04_confinement_time` keeps the power lost by transport. Lion et al.
  (2021) call theirs "the combined effective plasma heating", and PROCESS takes the
  heating power less the radiation of the core, as the item on the ISS04 scaling of
  section 9.2 says. Lion et al. (2025) print `P = W / tau_E`, which `iss04_loss_power`
  now cites them for, and not the form that it solves for `P`.
- *Bremsstrahlung.* Stott prints Eq. (13) (p. 1313) as `P_b = 5.35e-3 Z_eff n_e^2
  T_e^0.5 K_b X_rel`, with temperatures in keV, densities in 1e20 m⁻³ and powers in MW
  (p. 1310), so his coefficient is BForge's 5.35e3 W/m³. `X_rel` is the relativistic
  factor of his Eq. (14): 1.079 at 10 keV and 1.58 at 70 keV with an effective charge of
  1. `bremsstrahlung_power` left it out until 2026-11-29, when a second audit of Stott
  found how Eq. (13) combines the two: `X_rel` is taken at the central temperature and
  `K_b` is the volume average of `n_e^2 T_e^0.5 X_rel` at the local temperature over its
  central value, so that the factor is counted once. That reading reproduces the four
  `K_b` of his Table 1 (p. 1310) to their two figures, 0.3651 and 0.3552 for his
  parabolic profile at 70 and 100 keV against the printed 0.37 and 0.36 (checked again),
  his "about 30%" at 70 keV, +30.3%, and his `F_b` of about 0.35, 0.349.
  `bremsstrahlung_power` now takes the factor at the local temperature. Stott takes it
  from his ref. [15], Bespoludennov, Khripunov and Pistunovich, in New Ideas in Tokamak
  Confinement, ed. M. N. Rosenbluth (AIP, 1994), p. 431, which could not be opened, and
  he states no range or accuracy for it. His 511 keV is the rest energy of the electron
  rounded, where BForge has the CODATA 2022 value, 510.99895 keV, which changes the
  result by less than 1e-6. His factor of 1.5, which brings his model in line with
  ITER-98, is not taken. A second source of the relativistic correction gives less: the
  fit of R. Svensson, Astrophys. J. 258, 335 (1982), as V. R. Munirov and N. J. Fisch
  print it in their Eq. (2) (arXiv:2304.01476v2 (2023), accepted by Phys. Rev. E, p. 2),
  `Z_eff (1 + 1.78 θ^1.34) + 2.12 θ (1 + 1.1 θ + θ² − 1.25 θ^2.5)` with θ = T_e / m_e
  c². Stott's factor is 3.7% above it at 15 keV with the effective charge of the HELIAS
  5-B input, and it raises the radiation over the profiles of the HELIAS 5-B input by
  4.6% where Stott's raises it by 7.4%, 3.7 MW of the 138.3 MW of the plant at that
  point, which would bring its required heating from 3.0 MW to −0.65 MW (checked again).
  Svensson's paper itself was not read. Rows of Stott's Table 1 that BForge does not
  take disagree with his printed profiles: the average density, and the average
  temperature and beta of his advanced tokamak profile. cfspopcon v9.0.2 takes the
  coefficient and the factor from Stott. The NRL Plasma Formulary of 2023 prints, in its
  Eq. (30), 1.69e-32 W/cm³ for densities in cm⁻³ and temperatures in eV, which is
  5.344e3 W/m³ in BForge's units, 0.1% below Stott. Its edition of 2019, which section
  9.2 cited, was not read, and section 9.2 now cites that of 2023.

Four sources of analytic expressions, which the maintainer saved, were audited in the
same way on 2026-11-29:

| Source | Used by | Verdict | What the source was checked against |
|---|---|---|---|
| Ortner et al. (2023), Eqs. (5) and (13) to (18), Appendix A.3 to A.5 | `loop_magnetic_field`, `loop_vector_potential` | inconsistent | Eq. (5) against a quadrature of the Biot-Savart law at 12 points, Table A1 and Fig. 8a |
| Hanson and Hirshman (2002), Eqs. (7) and (8) | `filament_magnetic_field`, `filament_vector_potential` | consistent | their Eqs. (3) to (10), a quadrature of their Eq. (2), and Fig. 2 |
| Singh et al. (2020), Eqs. (3.1) to (3.4) | `winding_pack_normal`, `winding_pack_binormal` | consistent | Fig. 1, the only figure that shows the angle of the frame |
| Takayasu et al. (2010), Eqs. (5) and (7) | `tape_torsional_strain` | consistent | the analytical line of Fig. 3a, twist pitches of 76 to 1000 mm |

- *Ortner et al.* Eq. (16) and the docstring of Appendix A.5 give `ξ1` the sign
  opposite to Eqs. (5b) and (18), so Eq. (17b), evaluated with the algorithm of Appendix
  A.5, gives `-B_z`: checked again, Eqs. (16) and (18) give -0.98359 and +0.98359 at
  `ρ = 0.6 a`, `z = 0.4 a`. BForge has the sign of Eq. (5b), and `μ0 I / (2 a)` at the
  centre of the loop (checked again).
- *Ortner et al., the stopping test.* The listings of Appendix A.3 to A.5 repeat the
  pass of Bulirsch's algorithm while a test holds: `abs(g - k) > g*errtol` with
  `errtol = 1e-6` in A.3, and `fabs(g - qc) >= g*1e-8` in A.4 and A.5.
  `bulirsch_cel_tail` makes ten passes and has no test. The smallest complementary
  modulus that `loop_magnetic_field` and `loop_vector_potential` give it is 4.4e-16,
  since a point within four machine epsilons of the loop radius from the conductor gets
  `nan`. There `K = cel(k_c, 1, 1, 1)` is 4.7e-15 from its value at 50 digits after
  seven passes and 3e-23 after eight (`check_printed.py`, run again).
- *Ortner et al., the digits of `B_z`.* Ortner et al. estimate that `B_z` loses
  `log10 |B_ρ / 2 B_z|` digits around its change of sign, their Eq. (19) (p. 21), which
  they say was found empirically. Against Eq. (5) at 50 digits (`check_bforge.py`, run
  again), the relative error of the `B_z` of `loop_magnetic_field` is 9.5e-11 and 1.9e-9
  at 1e-7 loop radii beyond its zero at `z = 0.5 a` and at `z = 2 a`, where
  `|B_ρ / 2 B_z|` is 3.1e6 and 1.5e7 and the relative error of the field as a vector is
  4.6e-16 and 1.9e-16. At `ρ = a`, `z = 1e-9 a`, which is 1e-9 loop radii from the
  conductor, the error of `B_z` is 4.6e-2 and that of the vector 5.0e-10.
- *Hanson and Hirshman, Singh et al., Takayasu et al.* BForge reproduces the equations
  of the table at the points of each audit. The sheets give the points and the
  differences.
- *Singh et al., the frame near a tangent along the ray.* The centroid frame is
  undefined where the tangent lies along the ray from the centroid, and near such a
  point it turns fast. `centroid_and_near_radial.py` (run again) measures the turn of
  the normal on the curve `(cos φ + sin 2φ, sin φ - sin(2φ)/2, ε sin 2φ)`, in m, which
  for `ε = 0` is planar and has its tangent along the ray at `φ` = 0, 4.130 and 5.561.
  Near `φ` = 4.130 the tangent comes within 0.056 and 0.0056 rad of the ray for `ε` =
  0.01 and 0.001, where the curvature is 87 and 89 m⁻¹, and the normal turns at up to
  1.57e3 and 1.58e4 rad/m. Near `φ` = 5.561 it comes within 0.032 and 0.0032 rad, where
  the curvature is 2.4 m⁻¹, and the normal turns at up to 75 and 750 rad/m. At these
  two points the largest rate of turn is the curvature over the smallest angle between
  the tangent and the ray, to 1.5% or better. Near `φ` = 0, where the curve is nearly
  straight, it is 1.5 and 2.0 times that ratio: 5.9 and 16 rad/m at 0.0095 and 0.00099
  rad. The median over the curve is 0.65 and 0.51 rad/m. `winding_pack_normal` gives the
  same largest rates, and `winding_pack_binormal` 1.58e3 and 1.58e4 rad/m (checked
  again with `bforge`). For `ε` = 0.1 the largest rate, 234 rad/m, is not one of the
  frame alone: it is at a point where the curve bends with a curvature of 253 m⁻¹ and
  the tangent is 1.2 rad from the ray. The sheet of the audit gave the three largest
  rates as those with the tangent 0.1, 0.01 and 0.001 rad from the ray, which is its
  angle at `φ` = 0, and was corrected on 2026-11-30.

Five sources of the protection against a quench, of pull request 7 of release 3, were
audited on 2026-11-30 and 2026-12-01, before the code existed. Section 11.1 says what
was taken from each and what the audits found.

| Source | Used by | Verdict | What the source was checked against |
|---|---|---|---|
| Simon, Drexler and Reed (1992), NIST Monograph 177, Eqs. (8-1), (8-7) and (7-1), with Hust and Lankford (1984), NBSIR 84-3007 | `copper_resistivity`; the density of `copper_heat_capacity` | inconsistent | Figs. 8.2 and 8.14 and Table 7.3 of the monograph, Fig. 2.3.7 of the report |
| White and Collocott (1984), Eq. (1) and Table 3 | `copper_heat_capacity` | consistent | their Table 2, 50 rows from 1 to 1300 K |
| Arp, McCarty and Friend (1998), NIST Technical Note 1334 (revised), isobar of 0.600 MPa | `helium_heat_capacity` | consistent | seven relations between the columns of 35 of its rows, from 3.6 to 300 K |
| NIST cryogenic material properties, OFHC copper, with Marquardt, Le and Radebaugh (2000) | nothing | inconsistent | the paper behind the page, and White and Collocott |
| Guritanu et al. (2004), specific heat of Nb3Sn, the manuscript on arXiv | nothing | consistent | its Figs. 1 to 4 |

## 11. Protection against a quench: copper, helium, the heat balance and PROCESS

`dump_time`, `quench_current_density_limit` and `hot_spot_temperature` rest on three
properties of two materials: the resistivity and the heat capacity of copper and the
heat capacity of helium. Section 11.1 says where each comes from, what its source was
found to print, and which sources were set aside. Section 11.2 compares the heat balance
with two integrations that share none of its numerics. Section 11.3 compares it with
PROCESS. Section 11.4 says what the model leaves out.

### 11.1 The properties of copper and of helium

The source sheets are `validation/audits/nist_monograph_177.md`,
`white_collocott_1984.md`, `nist_helium.md`, `nist_cryogenic_copper.md` and
`guritanu_2004.md`. Each statement below rests on its sheet, unless it says otherwise.

**The resistivity of copper** is Eq. (8-1) of NIST Monograph 177 (N. J. Simon, E. S.
Drexler and R. P. Reed, 1992), which is Eqs. (1.2.3) to (1.2.6) of NBSIR 84-3007 (J. G.
Hust and A. B. Lankford, 1984).

- *A sign is misprinted in both.* They print the exponent of the temperature in the
  denominator of the ideal resistivity as `P2 + P4`, with `P4` = 1.14. So printed, the
  equation gives 0.155 nΩ m at 150 K for a residual resistivity ratio of 100, where
  Fig. 8.2 of the monograph plots 7.5 nΩ m: it falls back to the residual resistivity
  above 40 K. With `P2 − P4` it follows Fig. 8.2 within 5% where the curves can be read
  apart, but for the curve of a ratio of 3000, which is 15% below it near 22 K, and the
  computed Fig. 2.3.7 of the report within 2%. `copper_resistivity` takes `P2 − P4`,
  as PROCESS does, whose code calls the printed sign a typo. Decided by the maintainer
  on 2026-12-01.
- *The unit.* The monograph heads the equation "ρ(nΩm)", but its constants give ohm m,
  as the report says ("All units are SI"). The residual resistivity goes in as
  15.53e-9 ohm m over the ratio.
- *A term that neither source gives.* Both name a term `ρ_c` in the ideal resistivity,
  "designed to account for the mathematical residual deviations", and neither gives it
  for copper. It is left out, as in PROCESS.
- *The residual resistivity.* The monograph has `ρ_0 = ρ(273 K) / RRR` with 15.53 nΩ m,
  and the report `RRR = ρ_i(273 K) / ρ_0 + 1` with 15.4 nΩ m. The second is higher by
  2.6% at a ratio of 30 and by 0.2% at 100, and the plateaus of both figures follow it.
  `copper_resistivity` takes the monograph's, with which the equation returns a ratio
  of the resistivities at 273 K and at 4 K of 100.30 for an `RRR` of 100, and 50.87 and
  297.97 for 50 and 300. Decided by the maintainer on 2026-12-01.
- *Which ratio.* The ratio is that of 273 K to 4 K. The equation gives 108.9 between
  293 K and 4.2 K for an `RRR` of 100, so that a ratio quoted from room temperature
  and passed unchanged makes the residual resistivity 8% too low.
- *Where it holds.* The monograph states the equation from 2 to 900 K and within 15% of
  the measurements, from ten references with ratios of 19 to 1530. The report gives
  10 to 15% between 10 and 100 K.

**The magnetoresistance** is Eq. (8-7) of the monograph, a polynomial in the logarithm
of the field times `S = R(273 K) / R(T)`.

- *It gives the monograph's own line.* The heavy line of Fig. 8.14 is 0.98 to 1.05 of
  the equation from 11 T to 22 000 T. The band of the measurements around it is wide:
  0.003 to 0.040 at 10.5 T and 1.7 to 4.5 at 1050 T, and the monograph calls the
  uncertainty "sizeable".
- *Where it holds.* The measurements are in fields up to 10 T, from 4 to 130 K with a
  small amount at room temperature (p. 8-23), and the fit is drawn for a field times
  `S` of 10 T to 2.3e4 T. At 12 T a copper of ratio 100
  is inside that from 4 K to 300 K. At 5 T it leaves it above 157 K.
- *Below its plot.* The fit does not vanish without a field: it is smallest, 0.0020,
  where the field times `S` is 0.59 T, and rises again below, to 9.1 at 0.01 T.
  `copper_resistivity` applies it down to that smallest value. Below, it takes that
  smallest rise times the square of the field times `S` over 0.59 T, so that the
  resistivity without a field is that of Eq. (8-1) and does not step where the fit
  begins. The square is that of a simple metal in a weak field, whose magnetoresistance
  depends on the field times `S` alone by the rule of Kohler (M. K. Chan et al., Phys.
  Rev. Lett. 113, 177005 (2014), p. 1). This continuation is the choice of this package:
  the monograph has none. The slope of the resistivity with the field steps where the fit
  begins, because the fit is level there. PROCESS applies the fit wherever the field is
  above 0.01 T. Up to 2026-12-25 `copper_resistivity` took no rise below the fit, as the
  maintainer decided on 2026-12-01, and the resistivity stepped by 0.2% there. The
  maintainer decided the continuation on 2026-12-24, with issue 116, because the step
  made the derivative of the quench limit with the field wrong in a weak field: section
  11.2.
- *Which `S`.* It is the specimen's own ratio. `copper_resistivity` takes the
  resistivity at 273 K of Eq. (8-1) itself, 15.58 nΩ m for a ratio of 100, where
  PROCESS takes 15.53 nΩ m: the resistivity at 4.2 K and 12 T is 0.24% higher.
- *What it does.* At 12 T the resistivity of a copper of ratio 100 is 4.1 times that
  without a field at 4.2 K, 1.6 times at 50 K and 1.04 times at 150 K. Kovari et al.
  (2016) state that their model leaves the effect out.

**The heat capacity of copper** is that of G. K. White and S. J. Collocott, J. Phys.
Chem. Ref. Data 13, 1251 (1984), the reference values of the CODATA task group on
thermophysical properties: their Eq. (1) up to 25 K and the cubic splines of their Table
3 above.

- *It gives its own table.* Eq. (1) gives the 16 rows of their Table 2 from 1 to 25 K
  within 0.36%, and the splines the 35 rows from 25 to 1300 K within 0.15%. The first
  spline was made to continue Eq. (1) with its value and its slope at 25 K.
- *Their Eq. (2) is not taken.* It is a polynomial for 25 to 300 K that does not meet
  Eq. (1) at 25 K, by 0.17% in the value and 6% in the slope, and is 2.6% above the
  splines at 320 K and 129 J/(mol K) at 400 K, where the table has 25.25.
- *Eq. (7-1) of the monograph is not taken.* With its printed coefficients it lies 0.4%
  at 4 K to 3.6% at 300 K below the monograph's own Table 7.3, which is headed as
  calculated from it, and against the measurements that the monograph tabulates it is
  22% high at 4 K and 7.8% low at 50 K. PROCESS takes it.
- *The fit of the NIST page of cryogenic material properties is not taken.* The page
  prints one coefficient as −18.996 where the paper behind it (E. D. Marquardt, J. P. Le
  and R. Radebaugh, 2000) has −18.99640, which moves the fit by up to 1.4%, and the fit
  is 8.6% above White and Collocott at 4 K.
- *The density.* White and Collocott give the heat capacity of a mole of 63.54 g.
  `copper_heat_capacity` takes 8940 kg/m³ at 293 K, of Table 1.1 of the monograph, at
  every temperature: a conductor holds the same mass of copper as it warms. The molar
  volume of White and Collocott gives 8962 kg/m³ at 300 K, 0.25% more.

**The heat capacity of helium** is the product of the density and the specific heat at
constant pressure of the isobar of 0.600 MPa of NIST Technical Note 1334 (revised) (V.
D. Arp, R. D. McCarty and D. G. Friend, 1998), at 35 of its rows, from 3.6 K to 300 K.
The isobar itself runs from 0.8 K to 1500 K.

- *The unit.* The table prints the density in kg/m³ and the specific heat in J/(g K),
  although the note says that all of its values are in SI units.
- *The rows agree with each other.* Seven relations between the columns hold in every
  row within the rounding of the four printed digits. The note prints no equation of
  state, so no row was recomputed.
- *The rows do not resolve the peak.* The largest heat capacity per volume is in the row
  of 6.5 K and the largest specific heat in that of 7.0 K. Between two rows
  `helium_heat_capacity` takes the logarithm of each column as a monotone cubic in the
  logarithm of the temperature.
- *Against the NIST Chemistry WebBook.* The WebBook rests on a later equation of state,
  for which it states 2% in the heat capacities and more near the critical point. At
  their common temperatures the note is 7.1% below it at 7 K and 5.1% above at 8 K, and
  within 0.3% from 20 K. Reported only, from
  `validation/audits/nist_helium_checks/bforge_against_webbook.py`, at the temperatures
  of the two tables of the WebBook that the audit saved, every 0.25 K to 10 K and every
  2 K above: `helium_heat_capacity` is within 5.4% of the WebBook from 4 to 6 K, 8.2%
  from 6 to 9 K, with the largest difference at 6.75 K, 2.0% from 9 to 14 K and 0.3%
  above. Its integral from 4.5 K to 10 K is 0.02% below that of the WebBook. Which of
  the two is nearer the truth at the peak is not known: neither equation of state was
  opened.
- *The pressure.* At 0.500 and 0.800 MPa the heat capacity per volume is 1.24 and 0.83
  times that at 0.600 MPa at 6 K, 0.72 and 1.44 times at 8 K, and 0.83 and 1.33 times
  from 50 K up, where it is proportional to the pressure.
- *Counting the helium is optimistic.* In a quench the pressure of the helium rises and
  drives it out of the conductor, so it does not take up the heat of a gas held at
  0.6 MPa. A `helium_fraction` of zero gives the conservative limit, that of the copper
  alone. Decided by the maintainer on 2026-12-01: the helium is counted where a design
  gives a fraction of it, and the docstrings say this.

**The heat capacity of the superconductor is left out.** V. Guritanu et al., "Specific
heat of Nb3Sn: the case for a second energy gap", arXiv:cond-mat/0403590v2 (2004), the
manuscript of Phys. Rev. B 70, 184526, print the specific heat of Nb3Sn in its normal
state as a fit below 22 K only, and plot it up to 200 K. No source that could be opened prints it from 22 K
to 300 K. The three constants that PROCESS has for it are not those of that paper, and
differ from it by 5 to 24% per mass. Without the superconductor, the steel and the
insulation the hot spot is hotter and the limit lower. Decided by the maintainer on
2026-12-01.

### 11.2 The heat balance against two independent integrations: consistency checks

`hot_spot_temperature` and `quench_current_density_limit` integrate the heat balance
over the temperature, by eight Gauss-Legendre points in the logarithm of the temperature
on each of the 38 intervals between two temperatures at which a property changes its
polynomial. The tests of `tests/test_quench.py` compare them with two integrations of
the same balance, with the same three properties, that share none of this. Their
tolerances were set with the results known.

- *In time.* The heat balance is integrated over the time by an explicit Runge-Kutta
  method of order 8, with the current constant for the detection time and then decaying
  as `exp(−t / τ)`, to forty discharge times. This checks the closed form `t_d + τ / 2`
  and the root that `hot_spot_temperature` finds. Four cases, with and without helium,
  with hot spots of 7.1 K, 39 K, 71 K and 110 K: the largest difference is 1.3e-9 of
  the temperature, and the tolerance is 1e-8.
- *Over the temperature.* The two integrals of Eq. (B.13) of Lion et al. (2021), which
  their Eq. (B.14) rewrites with a further factor `η` printed beside the time that
  neither Eq. (B.13) nor `quench_current_density_limit` has, are taken by QUADPACK,
  interval by interval, and the limit formed from them. Four cases
  in which the fit of the magnetoresistance holds over the whole range: the largest
  difference is 1e-12 of the limit, and the tolerance is 1e-9. Two cases in which the
  fit begins inside the range, where the slope of the resistivity steps (section 11.1),
  which a fixed quadrature does not resolve. At 0.4 T, from 4.5 K to 250 K, the
  difference is 4.8e-9, and the tolerance is 1e-7. At 0.106 T, from 77 K to 100 K
  without helium, where that place is in a short range, it is 1.4e-6, and the tolerance
  is 1e-5. The fit can begin inside the range at fields below 0.7 T.
- *The derivative with the field.* The derivative of the limit with respect to the field
  is compared with the central difference of the limit by QUADPACK, with a step of 1e-3
  of the field, for the conductor of the first cases from 4.2 K to 150 K. It is within
  1e-5 at 0.4 T and at 12 T. Where the fit begins inside the range, the derivative is off
  by 6.5% at 0.01 T, 0.4% at 0.05 T and 0.1% at 0.2 T, against tolerances of 10%, 1% and
  1%, which were set with these results known. Up to 2026-12-25 the resistivity stepped
  by 0.2% where the fit begins. The difference of the case at 0.4 T was then 1.2e-6 and
  that of the case at 0.106 T 6.7e-5, and the derivative left out that the step moves
  with the field: at 0.01 T it was a quarter of the right one (issue 116).
- *The two functions invert each other.* The hot spot at the limit is the temperature
  limit within 2e-15 in twelve cases, at a tolerance of 1e-12.

Neither check says anything about the properties themselves, which section 11.1 covers,
nor about the model, which section 11.4 covers.

### 11.3 PROCESS on `helias_5b` and on a cable without superconductor: the validation

**Reference.** PROCESS at the commit of section 1. It has two models of the protection
against a quench.

- Its stellarator model, `process/models/stellarator/coils/quench.py`, is the one that
  runs on `helias_5b`. The time constant of the discharge is an input, 10 s, from which
  it computes the voltage across a coil as `2 (W / N) / (τ I)`, with the energy of one
  coil and the current of one turn. Its limit is that of Eq. (B.13) of Lion et al. (2021)
  without the term of the superconductor, with the two integrals interpolated in two
  tables of 13 values against the operating temperature. The tables name no source, no
  upper temperature, no purity of the copper, no field and no pressure of the helium.
- Its tokamak model, `process/models/tfcoil/quench.py`, integrates the heat balance
  between two given temperatures, with Eq. (8-1) and Eq. (8-7) of the monograph for the
  resistivity, the sign corrected, Eq. (7-1) for the specific heat of copper, helium at
  0.6 MPa from the CoolProp library and a specific heat of Nb3Sn. It does not run on
  `helias_5b`, and is called here directly.

**Cases and tolerances.** The first three were fixed in the plan of pull request 7,
which the maintainer approved on 2026-12-01 before any of this code existed. The fourth
was not in that plan: the case and its tolerance of 5% were added while the feature was
built, and the maintainer saw them with the result. All four were written here and
committed, in commit `7f44a60`, before `validation/process_quench.py` was run for the
first time, and the commit after it, `38d300c`, adds the result. The tolerance of the
fourth case was therefore written before its result, and the case is a validation,
with a tolerance that the plan did not fix.

| Case | Tolerance |
|---|---|
| `dump_time` from the stored energy of the plant of section 1, its 50 coils, and the voltage and the current of a turn that PROCESS prints, against the 10 s that PROCESS prints | 0.1% |
| `quench_current_density_limit` times `superconductor_fraction`, against the limit on the current density over the winding pack that PROCESS prints | 10% |
| `copper_resistivity` against `_copper_electrical_resistivity` of the tokamak model, at 4.2, 20, 50 and 150 K, without a field and at 12 T, for a ratio of 100 and no irradiation | 0.5% |
| `quench_current_density_limit` against `calculate_quench_protection_current_density` of the tokamak model, for a cable space without superconductor, of which 30% and then none is helium | 5% |

- *First case.* Both codes evaluate `τ = 2 W / (N U I)`. The 0.1% is the tolerance of
  the stored energy in section 1.
- *Second case.* The limit is called with what PROCESS has: 10 s and its detection
  time of 3 s, 4.2 K, and the fractions of the winding pack that follow from the input
  file, where a turn of 56 mm holds a cable space of 0.9 × (49.6 mm)², of which 30% is
  helium and 69% of the rest copper: 0.3410 copper, 0.2118 helium and 0.1532
  superconductor. Three inputs are not in PROCESS and are assumed: a temperature limit
  of 154.2 K, which is 150 K above the operating temperature, as Appendix B of Lion et
  al. describes, a residual resistivity ratio of 100, and no field. The 10% is for those
  three: the tables state none of them.
- *Third case.* The two codes take the same equations, and differ in the `S` of the
  magnetoresistance, by 0.24% at most, and in where the fit of the magnetoresistance
  begins, which no point of the case reaches.
- *Fourth case.* The cable is discharged in 10 s after 3 s, from 4.2 K to 154.2 K at
  12 T, with a ratio of 100. PROCESS is called with a copper fraction of the cable of 1,
  which removes its term of the superconductor, and BForge with a
  `superconductor_fraction` of 1, so that both give the current density over the cable
  space. The 5% is for the specific heat of copper, which PROCESS takes from Eq. (7-1)
  of the monograph, 2 to 8% below the measured values between 50 and 100 K, and for the
  helium, which it takes from another equation of state.

**What was known when the tolerances were written.** The two tables of the stellarator
model were read while the model was designed, and from them and the input file the
values that PROCESS prints were estimated by hand: a voltage of about 2.95 kV and a
limit of about 4.3e7 A/m². The output of PROCESS was not opened for any of these
quantities, and its tokamak model was not run. Of BForge, the limit for nearly the
fractions of the second case at 12 T and 150 K was known, 3.4e7 A/m² over the winding
pack, from the example of a docstring, and so were its two integrals of the fourth case.
Its limit without a field was not known.

**Script.** `validation/process_quench.py`, run with the PROCESS of
`tools/setup_reference.sh`. It runs PROCESS on `helias_5b`, prints the four quantities of
the first two cases from its output, and prints what the two functions of the tokamak
model give for the third and the fourth.

**Result.** The script was run on 2026-12-01, after the commit that holds the text
above. Every case is within its tolerance. PROCESS prints a discharge of 10 s, 2.9523 kV
across a coil and 179.60 kA in a turn.

| Case | BForge | PROCESS | Difference | Tolerance |
|---|---|---|---|---|
| Dump time | 10.000 s | 10.000 s | below 1e-15 | 0.1% |
| Limit over the winding pack, without a field | 4.333e7 A/m² | 4.342e7 A/m² | −0.20% | 10% |
| Resistivity without a field, at 4.2, 20, 50 and 150 K | 0.15531, 0.16693, 0.66814 and 7.2992 nΩ m | the same | none, to the last digit | 0.5% |
| Resistivity at 12 T and 4.2 K | 0.64000 nΩ m | 0.63844 nΩ m | +0.24% | 0.5% |
| Resistivity at 12 T and 20 K | 0.64965 nΩ m | 0.64809 nΩ m | +0.24% | 0.5% |
| Resistivity at 12 T and 50 K | 1.0929 nΩ m | 1.0915 nΩ m | +0.13% | 0.5% |
| Resistivity at 12 T and 150 K | 7.5754 nΩ m | 7.5744 nΩ m | +0.01% | 0.5% |
| Limit over a cable space of copper and 30% helium, at 12 T | 6.975e7 A/m² | 6.867e7 A/m² | +1.57% | 5% |
| Limit over a cable space of copper alone, at 12 T | 9.696e7 A/m² | 9.538e7 A/m² | +1.66% | 5% |

The tests that assert them are `test_plant_reproduces_process` and
`test_quench_limit_without_a_field_is_that_of_process` of
`tests/test_plant_validation.py`, `test_resistivity_matches_process` of
`tests/test_conductor.py` and `test_limit_matches_the_tokamak_model_of_process` of
`tests/test_quench.py`.

**What the result shows.**

- *The dump time.* The two codes evaluate one expression, with the energy of one coil
  and the current of one turn.
- *The limit of the stellarator model.* The two tables of PROCESS, which name no
  source, are reproduced within 0.2% by properties that each have one, for a copper of
  ratio 100 that warms by 150 K without a field, beside helium at 0.6 MPa. The
  agreement is closer than the tolerance, and it does not fix each of the three
  assumptions on its own, since they can make up for each other. Reported only: with a
  ratio of 50 or of 200 in place of 100, BForge is 12% below and 14% above PROCESS, and
  with a temperature limit of 104.2 K or of 204.2 K in place of 154.2 K, 9.7% below and
  6.1% above.
- *The resistivity.* Without a field the two codes give the same number to the last
  digit: the same constants, and the same sign where the sources misprint it. At 12 T
  they differ by the `S` of section 11.1.
- *The limit of the tokamak model.* BForge allows 1.6% and 1.7% more, which is the
  side that the specific heat of copper of PROCESS, Eq. (7-1) of the monograph, puts it
  on.

None of this says how well the heat balance describes a quench. Both codes make the
assumptions of section 11.4.

**The field lowers the limit of the plant.** Reported only, and asserted in
`test_quench_limit_of_the_plant_is_below_that_of_process_and_below_the_design`. The
plant takes the limit at its peak field, 12.807 T at this point, where it is 3.406e7
A/m² over the winding pack: 21.5% below what PROCESS prints, because the tables of
PROCESS have no magnetoresistance. The winding pack of this run carries 5.727e7 A/m²,
more than either code allows. The input `helias_5b` does not apply the limit of the
quench of PROCESS, which only prints it. For comparison, the three designs of Table 2 of
Lion et al. (2021), in which PROCESS iterates the dump time, carry 3.01e7 to 3.17e7 A/m²
over the winding pack at dump times of 9.25 to 10.7 s and peak fields of 14.4 to 14.6 T.

### 11.4 What the model of the quench leaves out

- *No heat leaves the hot spot,* and the copper and the helium are at one temperature.
  This is the adiabatic criterion of Lion et al. (2021) and of Kovari et al. (2016).
- *The superconductor, the steel and the insulation take up no heat.* The limit is lower
  without them.
- *The helium stays, at 0.6 MPa.* That is optimistic, as section 11.1 says, and a
  `helium_fraction` of zero removes it.
- *The field stays at its peak through the discharge.* It falls with the current, and
  with it the magnetoresistance, so the limit is lower than with a field that decays.
  The hot spot is taken to be where the field is largest.
- *The copper is as pure as `residual_resistivity_ratio` says.* Neutrons raise the
  resistivity of copper over the life of a coil. PROCESS has a term for it in its
  tokamak model, from notes that are not published. BForge has none: the ratio is to
  be that of the copper at the end of its life.
- *The resistor is far larger than the resistance of the coil,* so that the current
  decays as an exponential, and each coil is discharged on its own with an equal share
  of the energy.
- *Nothing limits the dump time from below.* Lion et al. give a third limit, their
  Eq. (54): the stress that the currents induced in the vacuum vessel put on it during
  a fast discharge, scaled from one calculation for W7-X. It is not modelled. The
  voltage is an input, which a design sets to what its insulation withstands.
- *The rows of helium that are taken stop at 300 K.* `quench_current_density_limit`
  returns `nan` for a higher temperature limit, and `hot_spot_temperature` for a higher
  hot spot. That is a choice of rows and not a limit of a source: the isobar goes on to
  1500 K, the splines of the heat capacity of copper to 1300 K, and the monograph states
  its fit of the resistivity to 900 K.

## 12. Clearances and bend radius: closed forms, the pieces against the pack, and the exact minimum on the same samples

`curve_set_coil_distance`, `curve_set_plasma_distance`, `winding_pack_set_coil_clearance`,
`winding_pack_set_plasma_clearance`, `curve_bend_radius` and `winding_pack_bend_radius`
each return one length: a smooth minimum over the samples of a coil set. No reference
code is run for them. SIMSOPT has the smallest distance between the points of two
centre lines and of a centre line and a surface (`shortest_distance` of
`CurveCurveDistance` and `CurveSurfaceDistance`), which a test computes itself, and it
has neither a finite build nor a smooth minimum. The functions are compared with closed
forms, in section 12.2, with the winding pack itself where the pieces that stand for it
leave it, in section 12.3, and with the exact minimum on the same samples, in section
12.4. Section 12.5 has the results and section 12.6 a consistency check of the error of
the sampled points. Section 12.7 has what issue 50 corrected where a side has fewer than
two places. Section 12.8 has what issues 112 and 115 corrected: the derivative in the
smoothing length, and the pieces and the lines of the two clearances of winding packs,
which stood as straight boxes until then.

The tolerances of sections 12.2 and 12.4 were fixed in the plan of pull request 8, which
the maintainer approved on 2026-12-02, and were committed here before the functions and
their tests were written. Those of section 12.3 were added after the approval and before
any code, because the maintainer asked that the docstrings state how far the boxes are
from the pack. The cases and the tolerances of the three sections are as they were
then. Section 12.1 and the results of sections 12.5 and 12.6 are those of the pieces and
the lines.

### 12.1 What a result is, and its three errors

Below, `N` is `point_count`, `l` is `smoothing_length`, `ds = 2 pi |r'| / N` is the
spacing of the cross-sections along a coil, `kappa` is the curvature of its centre line,
`a` and `b` are the sides of a winding pack along its normal and its binormal, `D` is
half the diagonal of the cross-section, and `omega` is the rate, per length, at which the
frame of the winding pack turns about the tangent.

**The smooth minimum.** With `g_k` the `K` gaps that a function samples, the result is
that of G. A. Wrenn, "An indirect method for numerical optimization using the
Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989), Eq. (3), for
the functions `-g_k` and the multiplier `1 / l`, in the form that takes no exponential
of a large number, which the report prints as its Eq. (4) without the multiplier on the
largest value in the exponent:

    result = g_min - l ln( sum_k exp(-(g_k - g_min) / l) ),

and by Eq. (6) of that report it lies between `g_min - l ln K` and `g_min`. It is
therefore never above the smallest sampled gap, and below it by at most `l ln K`, which
is reached where all the gaps are equal. For `winding_pack_set_coil_clearance` the lines
below enter the sum otherwise than a gap, and its result can be above the gap of the
place that is found on a line by up to `l ln(4 / 3)`. `K` is the number of samples, so
this offset grows with the number of coils `C`, of points and of places:

| Function | `K` |
|---|---|
| `curve_set_coil_distance` | `C (C - 1) N^2` |
| `winding_pack_set_coil_clearance`, with `S` places on a side | `4 S C (C - 1) N (N + 1)`, of which `4 S C (C - 1) N` are lines |
| `curve_set_plasma_distance`, `winding_pack_set_plasma_clearance`, with `P` points of the plasma | `P C N` |
| `curve_bend_radius` | `N` |
| `winding_pack_bend_radius` | `4 N` |

**The pieces.** A sampled gap is the distance from a point to a piece. Each of
the `N` cross-sections of a coil stands for the part of the winding pack that is nearer
to it than to its neighbours: the bar about the tangent there, with the sides `a` and
`b`, between the planes of the cross-sections half a step of the curve parameter after
and before it, which turns about the tangent with the winding pack along its length. With `c` the centre of the cross-section, `t`, `p` and `q`
the tangent, the normal and the binormal of the winding pack there, and `m` and `n` the
point of the centre line half a step away and the unit tangent there, the bar ends, at
the offsets `u` along `p` and `v` along `q`, at the distance

    h(u, v) = ± (m - c - u p - v q) . n / (t . n)

from the cross-section, with the upper sign for the end after it. Neighbouring pieces
end in the same plane, and on a circle they meet there edge to edge, on the inside of the
bend and on the outside. For a centre line the piece is a segment of the tangent, of
half-length `ds / 2`.

The turn of a piece is taken from the frames of three cross-sections. From one
cross-section to the next the frame turns about the tangent by the angle `Theta`: the
normal `p` is carried over by the least rotation that takes the tangent `t` to the next
tangent `t'`, and the angle is measured from the carried normal to the next normal `p'`,
with `q' = t' x p'`:

    pc = p - (t' . p) / (1 + t . t') (t + t'),
    Theta = atan2(-pc . q', pc . p').

Each of the two pieces that meet between the two cross-sections gets half of it. Along a
piece the angle `alpha(s)` follows the parabola in the place `s` along the piece that is
zero at its cross-section, `Theta_+ / 2` at the end after it, `s = h_+(0, 0)`, and
`-Theta_- / 2` at the end before it, `s = -h_-(0, 0)`, with `Theta_+` the turn to the
next cross-section and `Theta_-` the turn from the one before. A point with the
components `w`, `u` and `v` of the vector from the centre of a cross-section along the
tangent, the normal and the binormal lies at the place

    s = w / mu,   mu = (h_+(u, v) / h_+(0, 0) + h_-(u, v) / h_-(0, 0)) / 2,

where `mu` is the factor by which the piece is longer at the offsets of the point than
on its centre line, in the mean of its two ends. On the inside of a bend a piece is
shorter than on its centre line, and its two ends meet in a line where `mu` is zero:
below one half, `mu` is taken as `mu^2 + 1 / 4`, which joins it there with its slope and
stays above one quarter. The offsets of the point across the piece are those in the
frame as it is turned at the place of the point,

    u' = u cos(alpha) + v sin(alpha),   v' = v cos(alpha) - u sin(alpha),

with the cosine `(1 - tau^2) / (1 + tau^2)` and the sine `2 tau / (1 + tau^2)` of
`tau = alpha / 2`, which are those of the angle `2 atan(tau)`: it differs from `alpha` by
`alpha^3 / 12`. With `ub` and `vb` the offsets `u'` and `v'` held within the sides and
turned back, so that beside the piece its ends are taken as they are at its nearest
edge,

    e_w = max(w - h_after(ub, vb), -w - h_before(ub, vb), 0),
    e_u = |u'| - a / 2,   e_v = |v'| - b / 2,   e_s = max(e_u, e_v),
    g = sqrt(max(e_u, 0)^2 + max(e_v, 0)^2 + e_w^2)   where e_s > 0,
    g = e_w + e_s max(1 - e_w / h, 0)                 where e_s <= 0,

with `h = h(0, 0)` of the end that the point is beyond. The first is the distance to the
piece, with the part beyond an end taken along the tangent. The second makes the gap
negative for a point between the sides, by its depth below the nearest side, and fades
beyond the ends of the piece, so that the gap stays continuous. The parabola is not
held at the ends of a piece: beyond them the angle goes on, so that the gap to a piece
has no kink of its own where a point passes the plane of an end beside the piece. No
source was found for a gap between two winding packs: the pieces and the sign between
their sides are choices of pull request 8 and of issue 115, and their turn is a choice
of the maintainer in that pull request, after the pieces of its first version, which
kept the frame of their cross-section, had left the corners of a twisting pack off by
the first order of the spacing.

**The lines.** Between two winding packs the gaps are taken from the `4 S` places on
every cross-section and from the straight line that joins each place to the same place
of the next cross-section of its coil, which stands for the surface between the two. To
a piece of another coil a line has the gap of one of its places: of the part of the line
between the two planes in which the piece ends, the place at which the distance to the
cross-section of the piece is least, taken in the plane of the cross-section and
negative inside it, by the depth below the nearest side. The search is made in the frame
of the piece as it is turned in the middle of that part of the line. The frame turns
along the line, so in it the line also moves about the axis of the piece, against the
turn, and is not straight. It is taken as the straight line that touches its path in
the middle of the part: with `(U, V)` the offsets of that middle across the piece in
the turned frame, `(dU, dV)` the step of the line across the piece, turned alike, and
`alpha'` the change of the angle `2 atan(tau)` of the piece along the line, the
straight line passes `(U, V)` with the step

    (dU + alpha' V, dV - alpha' U).

The place on it is known in closed form, since a straight line and a rectangle lie in
one plane. The gap of the place is
taken as that of any point, with the piece turned as it is at the place itself. With
`g*` the smallest of these gaps over the pieces of one other coil, `X = exp(-g* / l)`,
and `E` the sum of `exp(-g / l)` over the gaps from the two ends of the line to those
pieces, the line adds

    max(X - E, 0)^2 / X

to the sum of the smooth minimum. A line counts where it is lower than its two ends, and
adds nothing where its lowest place is one of them. Its share and the slope of its share
are zero where it begins to count, so the result has no kink there. The line and its two
ends add `E + (X - E)^2 / X = X (1 - r + r^2)` with `r = E / X`, which is least at
`r = 1 / 2`, where it is `3 X / 4`: the result is at most `g* + l ln(4 / 3)`, and a
winding pack that only a line passes through, less deep than `l ln(4 / 3)`, can have a
positive result. Until the second version of the pull request of issues 112 and 115 a
line added `max(X - E, 0)`, with which the result was at most `g*` and had a kink where
a line begins to count: section 12.8 has the case in which `optimize` stopped at that
kink. The `K` of the table counts one value for each line and each other coil, and the
result is not below the smallest of the gaps of the places and of the `g*` by more than
`l ln K`. The plasma is known at its points alone, so no lines are drawn for
`winding_pack_set_plasma_clearance`.

The derivative of the smallest gap `g*` of a line over the pieces is that of the gap to
the one piece that holds it. It is taken through that piece alone, which is found
first: the search of every line in every piece is then not differentiated, and a
gradient costs about what it costs on `main` (section 12.8). Where two pieces hold the
smallest gap of a line, the derivative is that of the later one.

The axis of a piece and a line are straight and the winding pack is not. Between two
cross-sections they differ from it, and with them a gap, in six ways that this section
bounds and sections 12.3 and 12.8 test. `D` is half the diagonal of the cross-section,
`theta` the angle of the frame along the coil, measured from a frame that is carried
along it without turning about the tangent, and `omega = d theta / ds` its rate per
length:

- *Where the centre line bends,* the faces of the pieces touch the pack at the
  cross-sections and are straight along the tangent. On the inside of the bend, where
  the plasma is, the pack reaches beyond them by up to `ds^2 kappa / 8`: a gap there is
  too large by up to that. On the outside the pieces reach beyond the pack: on a circle
  of radius `1 / kappa`, a face at the distance `d` outside the centre line is a plane
  at `1 / kappa + d` from the axis of the circle, which the plane of an end of the
  piece cuts at `(1 / kappa + d) sec(ds kappa / 2)` from that axis. With `d` at most
  `D`, a gap there is too small by up to `(1 / kappa + D) (sec(ds kappa / 2) - 1)`,
  which is `(ds^2 kappa / 8) (1 + kappa D)` to the leading order of the spacing. Off a
  circle the bound holds to that order. Until the second version of that pull request
  this section and the docstrings had `(ds^2 kappa / 8) (1 + kappa D)^2`, which is
  above the leading order for a side that is not zero and below the exact value for
  sides of zero: `sec(pi / 16) - 1 = 0.01959 m` on a circle of radius 1 m with 16
  points, against `ds^2 kappa / 8 = 0.01928 m`.
- *Where the frame twists,* a piece is turned as the pack at its cross-section, and in
  the planes of its ends by the mean of the angles of the two cross-sections beside
  each, which both pieces that end there take. The angle of the pack midway between two
  cross-sections differs from that mean by `|d^2 theta / d phi^2| (2 pi / N)^2 / 8` to
  the leading order, with `phi` the curve parameter, and a turn by a small angle moves
  a corner out of the cross-section by the angle times half the longer side. So a
  corner of the pack reaches beyond the pieces, and a corner of a piece beyond the
  pack, by up to `|d^2 theta / d phi^2| (2 pi / N)^2 / 16` times the longer side, which
  is `|d omega / ds| ds^2 / 16` times that side on a coil of even speed: a gap at a
  corner is too large or too small by up to that. The first version of that pull
  request, whose pieces kept the frame of their cross-section, had `|omega| ds / 4`
  times the longer side here, of the first order of the spacing.
- *Beside a pack that twists,* the gap to a piece is taken in the plane of the
  cross-section through the point, with the piece turned as it is there. The nearest
  place of the pack can lie in another cross-section, which is turned otherwise. At
  the distance `delta` along the coil a cross-section is turned by `omega delta` more,
  which brings its nearest place nearer by up to `omega delta D`, and is
  `delta (1 - kappa D)` away at the least: the gap in the plane is at most the
  distance to the pack times `sqrt(1 + (omega D / (1 - kappa D))^2)`, to the leading
  order of `delta`. A gap beside a twisting pack is too large by up to that factor,
  which does not depend on the gap and does not fall with more points. The depth of a
  point inside the pack is too large by the same factor.
- *A line* is a chord of the path of its place along the pack. That path bends with
  the centre line, by up to `kappa (1 + kappa D)`, and with the twist, by up to
  `(|d omega / ds| + omega^2) D`, so the line stands off the surface by up to
  `(ds^2 / 8) (kappa (1 + kappa D) + (|d omega / ds| + omega^2) D)`: on the outside of
  a bend it lies inside the pack, and on the inside of a bend outside it. Until the
  second version of that pull request this bound was without the twist.
- *The search of a line* finds the lowest place of the straight line that touches the
  path of the line in the turning frame, and not of the path. Per square of the
  fraction of the line, the path bends by `2 |alpha'| |d| + (alpha'^2 + |alpha''|) rho`
  at the most, with `d` the step of the line across the piece and `rho` its distance
  from the axis, and the straight line leaves it by one eighth of that times the square
  of the part of the line, at the place that is found and at the lowest place alike. A
  gap changes by no more than the place moves across the piece, so the gap of the place
  that is found is above the lowest gap of the line in that piece by up to

      (2 P A + rho (A^2 + A2)) / 4,

  with `P` the length of the part of the line across the piece, `A` the angle by which
  the piece turns along that part and `A2` the second derivative of that angle along
  the part times the square of the part. For a part of the length `L` this is at most
  `(L^2 / 4) (|omega| + (omega^2 + |d omega / ds|) rho)` to the leading order, since a
  part at the angle `x` to the tangent has `P = L sin(x)` and `A = omega L cos(x)`. It
  is zero where the pack does not twist. The approval of 2026-12-24 had the search in
  the frame of the middle, with the line as it lies in that frame: section 12.8 has
  what a scan of lines past the corner of a twisting pack found with it.
- *A centre line* lies inside its tangent segments, which are outside the curve by up
  to `ds^2 kappa / 8` at their ends: a distance to something on the inside of the bend
  is too large by up to that.

So a result is not a lower bound of the gap between the winding packs themselves, only
of the smallest gap of the sampled places to the pieces, and the clearance between
winding packs is above the gap of the place that is found on a line by `l ln(4 / 3)` at
the most. All but the third
fall with the square of the spacing as `point_count` grows: the part of a line in a
piece is no longer than the line, which is a spacing of its own coil long.

**The sampled points.** The points whose gaps are taken are the points of a centre line,
the `4 S` places on each cross-section of a winding pack and the lines between them, or
the points of the plasma that the caller gives. The smallest gap among them is at or
above the smallest gap over the whole surface. Where the two surfaces run side by side
the difference is of the square of the spacing of the points over the radius of
curvature of the gap, and where an edge of one crosses the other it is up to the square
of the spacing over eight times the gap. For two winding packs the spacing is that of
the places across a side: along a coil the lines leave their sagitta alone.

### 12.2 Closed forms: the validation

**Cases.** Every case has `N = 128` points on each coil and `l = 1e-4 m`, and the
winding packs are sampled at `S = 3` places on a side. A circle "turned by half a step"
has its curve parameter start half a grid step later, so that its cross-sections lie
midway between those of the other coil.

- *Coaxial.* Two circles of radius 2 m in the planes `z = 0` and `z = 0.5 m`, the
  second turned by half a step.
- *Side by side.* A circle of radius 1 m about the origin and one of radius 1.5 m
  about `(4, 0, 0)` m, both in the plane `z = 0`, the second turned by half a step.
- *Concentric.* Circles of radius 2 m and 2.6 m about the origin in the plane
  `z = 0`, the second turned by half a step.
- *Torus.* A plasma whose surface is a torus of major radius 5 m and minor radius 1 m
  about the `z` axis, and two circular coils of radius 1.8 m about its magnetic axis,
  in the half-planes at the toroidal angles 0 and `51 * 2 pi / 512`. The points of the
  plasma are at the poloidal angles `2 pi m / 128` and the toroidal angles
  `(n + 1/2) 2 pi / 512` for `n` from -17 to 66: 10752 points, with both coils midway
  between two of its toroidal planes.

**Expected values.** A closed form for each case. Each was checked, before the code was
written, against the smallest distance between dense samplings of the solids
themselves.

- The centre lines of the coaxial pair are 0.5 m apart, those of the pair side by side
  `4 - 1 - 1.5 = 1.5 m`.
- Coaxial circular coils with the same uniform rotation `alpha` of their winding packs
  have, in a plane through the axis, two rectangles of the same orientation whose
  centres are `z0` apart. Their distance is
  `hypot(max(z0 |sin alpha| - a, 0), max(z0 |cos alpha| - b, 0))`: `z0 - b` at no
  rotation, `z0 - a` at a quarter turn, and from corner to corner in between.
- Concentric coils without rotation are `R2 - R1 - a` apart.
- A circle of radius `r` about the magnetic axis of a torus of minor radius `a_p` is
  `r - a_p` from it everywhere. With a winding pack of radial side `a` and toroidal
  side `b`, the places nearest the torus are the two corners of the inner face on the
  inboard side, at `R0 - sqrt((R0 - r + a / 2)^2 + b^2 / 4) - a_p` from it. Without
  the toroidal side this would be `r - a / 2 - a_p`.
- A circle of radius `R` has the bend radius `R` at every point, so all `N` points tie
  and the smooth minimum is `R - l ln N` exactly. An ellipse of semi-axes `A > B` has
  the smallest radius of curvature `B^2 / A`, at the two ends of its long axis, which
  are points of the grid.
- The four corners of a winding pack on a circle, at the uniform rotation `alpha`,
  follow circles, the smallest of radius `R - (a / 2) |cos alpha| - (b / 2) |sin alpha|`.
- On a curve that does not lie in a plane, with a winding pack that twists, the radius
  of curvature of each corner curve is taken from central differences of fourth order,
  with a step of `2 pi / 4096`, of the corner positions that `curve_position`,
  `winding_pack_normal` and `winding_pack_binormal` give. The curve is `GENERAL_CURVE`
  of `tests/test_tape.py` with 64 points, the rotation that of section 8.1, the winding
  pack 0.1 m by 0.2 m, and `l = 1e-9 m`, so that the result is the smallest of the
  radii.

**Tolerances.** Each is `l ln K` plus twice an estimate of what the pieces and the
sampling add in that case, over the expected value, rounded to two digits. The estimate
is derived by hand from the geometry of the case, as the last column says.

| Function | Case | Expected, m | `l ln K`, m | Estimate, m | Tolerance | Where the estimate comes from |
|---|---|---|---|---|---|---|
| `curve_set_coil_distance` | coaxial | 0.5 | 1.04e-3 | 3.6e-7 | 2.1e-3 | A point of one circle is `2 (1 - cos(pi / 128)) = 6.0e-4 m` to the side of the tangent segment of the other, at a right angle to the 0.5 m between them. |
| `curve_set_coil_distance` | side by side | 1.5 | 1.04e-3 | 4.5e-4 | 1.3e-3 | The ends of the tangent segments of the larger circle are `1.5 (1 - cos(pi / 128))` outside it, towards the other circle. |
| `winding_pack_set_coil_clearance` | coaxial, winding packs 0.1 m by 0.2 m, rotation 0, `pi / 2` and 0.3 rad | 0.3, 0.4, 0.281746 | 1.29e-3 | 6.4e-4 | 8.5e-3, 6.4e-3, 9.1e-3 | A place of one pack, midway between two cross-sections of the other, is at most `(R + D) (1 - cos(pi / 128))` nearer the axis in the frame of the piece. |
| `winding_pack_set_coil_clearance` | concentric, the same winding packs, no rotation | 0.5 | 1.29e-3 | 6.2e-4 | 5.1e-3 | The ends of the pieces of the inner coil are `(ds^2 kappa / 8) (1 + a kappa / 2)` outside its outer face. |
| `curve_set_plasma_distance` | torus | 0.8 | 1.48e-3 | 3.0e-4 | 2.6e-3 | The nearest points of the plasma are `delta = pi / 512` to either side of the plane of a coil in toroidal angle, and on the inboard side they are `(rho^2 / (2 g) - rho / 2) delta^2 = 8 delta^2` farther from the coil, with `rho = 4 m` their distance from the axis and `g = 0.8 m`. |
| `winding_pack_set_plasma_clearance` | torus, winding packs 0.3 m by 0.6 m, no rotation | 0.636594 | 1.48e-3 | 1.24e-3 | 6.2e-3 | A point of the plasma is up to half a step, 0.0245 m, from the foot of a corner in each direction, and is then `s^2 (1 / (2 g) + 1 / (2 a_p))` farther in the poloidal and `s^2 / (2 g)` in the toroidal direction. |
| `curve_bend_radius` | circle of radius 2 m | `2 - l ln 128` | | none | 1e-12 | Rounding alone. |
| `curve_bend_radius` | ellipse of semi-axes 1.6 m and 1 m | 0.625 | 4.85e-4 | none | 7.8e-4 | The two sharpest points are points of the grid. |
| `winding_pack_bend_radius` | circle of radius 2 m, winding pack 0.3 m by 0.6 m, rotation 0, `pi / 2` and 0.3 rad | 1.85, 1.7, 1.768043 | 6.24e-4 | none | 3.4e-4, 3.7e-4, 3.5e-4 | Each corner curve is a circle. |
| `winding_pack_bend_radius` | twisting winding pack on `GENERAL_CURVE` | by differences | | | 1e-6 | A difference of fourth order with a step of 1.5e-3 has an error of the order of 1e-11 of the fifth derivative, and its rounding is of the order of 1e-10. |

A side that is taken for the other, or a half side taken for a whole one, changes the
clearance of the coaxial pair and the bend radius of the winding pack on a circle by
0.05 m or more, and a missing toroidal side changes the clearance from the torus by 2%.
These closed forms are even in the rotation, so they do not test its sign. The
comparisons of sections 12.3 and 12.4 do, and so does the comparison of the bend radius
with differences: with the sign reversed in the code, tests of each of them fail.

**The strain of a tape.** A tape of the width `w` bent in its plane to the radius `r`
is strained by `w / (2 r)` at its edge (C. Paz-Soldan, arXiv:2003.02154, Eq. (1)), and
`tape_bending_strain` takes for `1 / r` the part of the curvature along the binormal of
the winding pack, which is at most the curvature. So `tape_bending_strain` is at most
`tape_width / (2 r_min)` at every point and every rotation, with `r_min` the smallest
radius of curvature of the centre line, and equal to it for a tape on its side on a
circle. The tests assert the equality on a circle of radius 0.5 m with a tape of 4 mm,
to 1e-6, and the inequality on `GENERAL_CURVE`.

### 12.3 The pieces against the winding pack

The bounds of section 12.1 are tested with single points beside one coil: a point given
as the plasma to `winding_pack_set_plasma_clearance`, with `l = 1e-9 m`, gets its gap to
the pieces. These tolerances are the bounds themselves. The rows of the twisting winding
packs were restated on 2026-12-24 for the pieces that turn with the winding pack, with
what a prototype of them gave already known: where their expected value is not a closed
form they are consistency checks.

| Case | Gap to the pack | Bound on the gap to the pieces |
|---|---|---|
| A circular coil of radius 2 m with 32 points, winding pack 0.3 m along the normal by 0.2 m, no rotation. A point in the plane of the coil, 0.05 m inside the inner face, midway between two cross-sections | 0.05 m, in closed form | above it, by at most `ds^2 kappa / 8 = 9.64e-3 m` |
| The same coil. A point in its plane, 0.05 m outside the outer face, midway between two cross-sections | 0.05 m | below it, by at most `(1 / kappa + D) (sec(ds kappa / 2) - 1) = 1.055e-2 m` |
| The same coil. The two points above, but facing a cross-section, and a point 0.05 m above the flat face, midway between two cross-sections | 0.05 m | equal to it, to 1e-12, less `l ln 2` for the last point, which is equally near two pieces |
| A circular coil of radius 2 m with 64 points, winding pack 0.2 m by 0.3 m, turned by `0.5 sin(4 phi)` rad, so that `omega` reaches 1 rad/m and `d^2 theta / d phi^2` 8 rad. Points on a circle of radius 0.25 m and on one of radius 1 m about the centre line in 256 cross-sections, 16 to a cross-section | the smallest distance to 4096 cross-sections of the pack with 41 places on a side | at most `sqrt(1 + (omega D / (1 - kappa D))^2) = 1.0194` times the sum of it and of `ds^2 kappa / 8 + |d^2 theta / d phi^2| (2 pi / N)^2 b / 16 = 2.41e-3 + 1.45e-3 m`, with `b` the longer side, and below it by at most `(1 / kappa + D) (sec(ds kappa / 2) - 1) + |d^2 theta / d phi^2| (2 pi / N)^2 b / 16 = 2.63e-3 + 1.45e-3 m`, each with 2e-4 m more for the sampling of the pack. On the circle of radius 1 m a gap is also too large by more than the bend and the twist allow, so that the factor is needed |
| `GENERAL_CURVE` of `tests/test_tape.py` with 64 points, winding pack 0.1 m by 0.15 m, the rotation of section 8.1. Points on a circle of radius 0.15 m about the centre line, as above | as above | as above, with the largest `ds^2 kappa`, the largest `|d^2 theta / d phi^2|`, the largest `|omega|` and the largest curvature of the coil, and for the outside of the bend the largest curvature with the largest spacing |
| The two coils above, and a circular coil of radius 5 m with 256 points, winding pack 0.6 m by 0.1 m, turned by `0.3 sin(15 phi)` rad, so that `omega` reaches 0.9 rad/m. The four corners of the pack itself in 16 cross-sections to each step of the pieces | zero: the corners are on the pack | above it and below it by at most the bounds of the two rows above, without the factor and the 2e-4 m, and above it by more than half the first of them |
| The same three coils with twice the points | zero | the largest gap of a corner is a quarter of that with the points above, to 10%: the error at a twisting pack is of the second order of the spacing |
| The coil of radius 5 m. The corners of the pack in 16 cross-sections to each step of the pieces | zero | the largest gap is `1.515e-3 + 1.11e-4 = 1.626e-3 m`, to 1%. In the plane midway between two cross-sections both pieces are turned by the mean of the rotations of the two, which differs from the rotation of the pack there by `0.3 sin(15 phi_m) (1 - cos(15 pi / 256))`, and a corner of the pack is that angle times half the longer side beyond the face of the pieces. The pieces are straight, so their centre is `R (sec(pi / 256) - 1)` outside the centre line in that plane, which lifts the face towards the axis of the circle off the pack by the sine of the rotation times that. The sum is largest in the plane beside `phi = pi / 30`, where the rotation is largest |

For the twisting winding packs the largest curvature, the largest rate of twist and the
largest change of that rate are computed in the test, the first by `curve_curvature`
and the others from differences of `winding_pack_normal` along the coil.
`test_bounds_of_the_twisting_winding_pack_on_a_circle_are_those_of_the_table` asserts
the figures of the fourth row from their closed forms.

The rows of the corners are consistency checks. Rows of corners were added in the first
review round of the pull request of issues 112 and 115, after the reviewer had measured
corners beyond a bound that had the shorter side, and stood until the second version of
that pull request with the bound of its first version, `|omega| ds b / 4`, of the first
order of the spacing: 1.47e-2 m and 1.66e-2 m on the two circles, where the corners
were off by 1.42e-2 m and 1.29e-2 m. Section 12.5 has the numbers of the pieces that
turn.

### 12.4 The exact minimum on the same samples

For three coils without symmetry, with 24 points each, winding packs of 0.1 m by 0.15 m
with a rotation that differs from coil to coil, and a plasma of 60 points, the tests
take every gap of section 12.1 in NumPy over the points, the pieces and the lines,
written from the definitions above, and the radii of curvature from `curve_curvature`.
For a line the place of the least distance to a cross-section is not found as the
function finds it: every place at which that distance can be least is tried, the two
ends of the part between the planes, the crossings of the two axes of the cross-section
and of the lines of its four sides, the four places at which two sides are equally far,
and the feet of the four corners. The straight line is that of section 12.1, which
touches the path of the line in the turning frame, with the rate of the angle taken by
hand where the function takes it by `jax.jvp`. For each of the six functions and for
`l` of 1e-2, 1e-3 and 1e-4 m,

    0 <= g_min - result <= l ln K,

which is Eq. (6) of Wrenn and has no tolerance but rounding, taken as 1e-12 m. For the
clearance between winding packs the first inequality is that of section 12.1: the
result is not above the smallest gap of a place, and above the smallest of the gaps of
the places and of the places found on the lines by `l ln(4 / 3)` at the most. With
`l = 1e-9 m` the result equals `g_min`
to 1e-7.

For `winding_pack_bend_radius` no function that was validated before gives the radii of
the corner curves at the points of the coil. They come from the differences of section
12.2, here with a step of `2 pi / 6144`, which are accurate to 1e-6: the inequality is
asserted with an allowance of 1e-6 of the smallest radius, and the equality at
`l = 1e-9 m` to 1e-6. This paragraph and the `l ln 2` of section 12.3 were added while
the tests were written, before any of them was run. One printed figure was changed after
the tests had run: the bound of the second row of the table of section 12.3 was committed
as 1.146e-2 m and was 1.145e-2 m, the value of the expression that stood beside it until
the second version of the pull request of issues 112 and 115, which is what the test
computed.

### 12.5 Results

Every comparison of sections 12.2 to 12.4 is within its tolerance. The tests of
`tests/test_clearance.py` and `tests/test_bend_radius.py` assert them.

| Function | Case | Expected, m | Result, m | Difference over expected | Tolerance |
|---|---|---|---|---|---|
| `curve_set_coil_distance` | coaxial | 0.5 | 0.499377 | 1.25e-3 | 2.1e-3 |
| `curve_set_coil_distance` | side by side | 1.5 | 1.499479 | 3.5e-4 | 1.3e-3 |
| `winding_pack_set_coil_clearance` | coaxial, rotation 0 | 0.3 | 0.299215 | 2.6e-3 | 8.5e-3 |
| `winding_pack_set_coil_clearance` | coaxial, rotation `pi / 2` | 0.4 | 0.399215 | 2.0e-3 | 6.4e-3 |
| `winding_pack_set_coil_clearance` | coaxial, rotation 0.3 rad | 0.281746 | 0.281026 | 2.6e-3 | 9.1e-3 |
| `winding_pack_set_coil_clearance` | concentric | 0.5 | 0.498667 | 2.7e-3 | 5.1e-3 |
| `curve_set_plasma_distance` | torus | 0.8 | 0.799813 | 2.3e-4 | 2.6e-3 |
| `winding_pack_set_plasma_clearance` | torus | 0.636594 | 0.636411 | 2.9e-4 | 6.2e-3 |
| `curve_bend_radius` | circle | 1.999515 | 1.999515 | 1.1e-16 | 1e-12 |
| `curve_bend_radius` | ellipse | 0.625 | 0.624931 | 1.1e-4 | 7.8e-4 |
| `winding_pack_bend_radius` | circle, rotation 0 | 1.85 | 1.849445 | 3.0e-4 | 3.4e-4 |
| `winding_pack_bend_radius` | circle, rotation `pi / 2` | 1.7 | 1.699445 | 3.3e-4 | 3.7e-4 |
| `winding_pack_bend_radius` | circle, rotation 0.3 rad | 1.768043 | 1.767558 | 2.7e-4 | 3.5e-4 |
| `winding_pack_bend_radius` | twisting winding pack on `GENERAL_CURVE` | 0.328848, by differences | 0.328848 | 3.7e-11 | 1e-6 |

Every result is below its closed form, and mostly by the smooth minimum: the coaxial
centre lines by `l ln(4 N) = 6.2e-4 m`, because each of the `2 N` points is equally near
two segments, which a test asserts to 1e-10 of the value derived by hand. The bend radius
of a winding pack on a circle comes nearest its tolerance, because all the cross-sections
tie there and the tolerance is the bound of that case. On `GENERAL_CURVE` the centre line
has a smallest radius of curvature of 0.380556 m and the inner corner of a winding pack
of 0.1 m by 0.2 m one of 0.328848 m.

The results of the clearances are those of the pieces and the lines of section 12.8,
taken on 2026-12-23 and again on 2026-12-24 with the pieces that turn, which change
none of them: these winding packs do not twist. To the digits printed they are those of
the boxes, but for the coaxial pair at 0.3 rad, which had 0.281025 m.

The review of pull request 8 found that two terms of the gap could be changed with every
test still passing: the part of the half-length of a box that came from the curvature
along the binormal, because the bent coil of section 12.3 has none, and the fading of the
depth beyond the end of a box. Each got a test with a value derived by hand, written
after the functions existed. With the pieces, the first is
`test_pieces_meet_at_the_outer_edge_where_the_binormal_side_lies_along_the_bend`, whose
value is that of the edge in which two pieces meet, and the second is
`test_depth_between_the_sides_of_a_piece_fades_beyond_its_end`, which takes the gap from
the private function of one piece, whose ends are set by hand.
`test_piece_ends_in_the_planes_of_its_ends` has a piece whose two ends are at different
distances from its cross-section, 2 m and 1.5 m: until the first review round of the pull
request of issues 112 and 115 both were at 2 m, and the fading could take the length of
the other end with every test passing.

The pieces against the winding pack, section 12.3, taken on 2026-12-24 with the pieces
that turn:

| Case | Largest difference, m | Bound, m |
|---|---|---|
| Circular coil, point inside the bend, midway | gap too large by 8.67e-3 | 9.64e-3 |
| Circular coil, point outside the bend, midway | gap too small by 1.040e-2 | 1.055e-2 |
| Circular coil, points facing a cross-section or above the flat face | equal to 1e-12 | 1e-12 |
| Twisting winding pack on a circle, points 0.25 m from the centre line | too large by 3.64e-3, too small by 3.28e-3 | 5.98e-3 where it is largest, 4.28e-3 |
| The same, points 1 m from the centre line | too large by 1.584e-2, too small by 2.92e-3 | 2.125e-2 where it is largest, 4.28e-3 |
| Twisting winding pack on `GENERAL_CURVE` | too large by 2.09e-3, too small by 3.24e-3 | 3.63e-3 where it is largest, 1.488e-2 |
| The corners of the winding pack on a circle | too large by 3.38e-3, too small by 1.23e-3 | 3.86e-3, 4.08e-3 |
| The corners of the winding pack on `GENERAL_CURVE` | too large by 2.46e-3, too small by 1.72e-3 | 3.13e-3, 1.468e-2 |
| The corners of the winding pack of 0.6 m by 0.1 m on a circle of radius 5 m | too large by 1.635e-3, too small by 3.4e-4 | 1.90e-3, 1.92e-3 |

The first two rows are closed forms, which the tests assert to 1e-9: the inner faces of
the pieces are planes 1.85 m from the axis, which the point sees at the angle `pi / 32`,
and the pieces meet on the outside in an edge `2.15 / cos(pi / 32)` m from the axis. The
bound of the second row is the exact value for a corner, `2.18 (sec(pi / 32) - 1)`, and
the point is at the middle of the face. The bounds of the rows of points about the
centre line carry the 2e-4 m of the sampling, and the first of each is the bound at the
point where the difference is largest, since it grows with the gap.

With the pieces of the first version of the pull request of issues 112 and 115, which
kept the frame of their cross-section, the twisting rows were: too large by 5.64e-3 and
too small by 1.389e-2 on the circle, by 2.34e-3 and 5.73e-3 on `GENERAL_CURVE`, and the
corners too large by 1.418e-2 on the circle and by 1.289e-2 on the circle of radius
5 m. With the boxes before them the rows of points were 4.90e-3 and 1.389e-2, and
1.98e-3 and 5.76e-3.

The corners are four times nearer with twice the points: 8.47e-4, 6.22e-4 and 4.10e-4 m
with 128, 128 and 512 points, which are 3.98, 3.95 and 3.99 times less.
`validation/clearance_lines.py corners` prints the rows of the two circles, from 64
cross-sections of the pack to each step of the pieces, with `|omega| ds / 4` times the
longer side, 1.473e-2 and 1.657e-2 m, the bound of the first version. On the circle of
radius 5 m the test finds the largest gap of a corner within 1% of the 1.626e-3 m
derived by hand.

Beside a twisting winding pack a gap is too large by a factor that more points do not
reduce. `validation/clearance_lines.py beside` prints the largest ratio of the gap to
the pieces to the distance to the pack, sampled on 8192 cross-sections with 81 places on
a side, for points 0.1 m, 0.4 m and 1 m beyond the corners. On the circle of radius 2 m
it is 1.029, 1.015 and 1.020 with 64 points and 1.014, 1.012 and 1.019 with 256, where
the factor of section 12.1 is 1.019: the first is above the factor by the bend and the
twist, which more points take away. On the circle of radius 5 m it is 1.035, 1.038 and
1.020 with 256 points and 1.035, 1.039 and 1.026 with 1024, where the factor is 1.042.

On `GENERAL_CURVE` with 64 points the largest curvature is 2.63 1/m, the largest rate of
twist 0.78 rad/m, the largest `|d^2 theta / d phi^2|` 2.69 rad and the largest spacing
0.186 m. The bound on a gap that is too small there, 1.468e-2 m, is nearly all from the
bend, 1.444e-2 m, because it takes the largest curvature with the largest spacing, which
are at different places of the coil: the largest `ds^2 kappa / 8` is 2.9e-3 m.

The exact minimum on the same samples, section 12.4: of the four clearances on the three
coils, the one between the winding packs is farthest below its smallest sampled gap, by
2.3e-2, 1.3e-3 and 6.9e-5 m at `l` of 1e-2, 1e-3 and 1e-4 m, where its bound `l ln K` is
1.07e-1, 1.07e-2 and 1.07e-3 m. No result is above its smallest sampled gap by more than
rounding. Between the winding packs a line holds the smallest gap, 0.59999 m, where the
smallest gap of a place is 0.60079 m, and the result is below it all the same at the
three `l`: the `l ln(4 / 3)` of section 12.1 is a bound, which the other gaps keep it
from reaching here. At `l = 1e-9 m` the two agree to 7e-10 m, the `l ln 2` of a corner
that is sampled twice.

### 12.6 The sampled points: a consistency check

The docstrings say by how much the points that are sampled can miss the nearest place of
a centre line or of the plasma: by up to `ds^2 / (8 g)` for points `ds` apart on a
straight line at the distance `g`, since a point half a spacing from the nearest place
is `sqrt(g^2 + ds^2 / 4)` away, by up to `ds^2 kappa / 8` more where the line curves
away, and by up to `s^2 / (4 g)` for points `s` apart in both directions of a flat
surface.
These follow from the geometry. They were also measured, after the functions existed, so
the comparisons below are consistency checks and not validations. Each case has two
circles of radius 2 m that pass each other at a right angle, each turned by half a step,
so that its nearest point lies midway between two points of its grid, and `l = 1e-9 m`.

| Case | Result less the gap, m | Bound of the docstring, m |
|---|---|---|
| Centre lines, 64 points, 0.1 m apart | 4.01e-2 | 4.82e-2 + 2.4e-3 |
| Centre lines, 64 points, 0.3 m apart | 1.56e-2 | 1.61e-2 + 2.4e-3 |
| Centre lines, 64 points, 1 m apart | 4.81e-3 | 4.82e-3 + 2.4e-3 |
| Winding packs of 0.1 m by 0.1 m, 64 points, 3 places on a side, 0.05 m apart | -3.0e-6 | below the gap, by 2.5e-3 at most |
| The same, 0.1 m apart | -3.0e-6 | the same |
| The same, 0.3 m apart | -3.0e-6 | the same |

The tests `test_distance_of_crossing_centre_lines_is_too_large_by_the_sampling_at_most`
and `test_clearance_of_crossing_winding_packs_is_that_of_a_line_and_an_edge` assert
these. The rows of the winding packs are those of the lines of section 12.8. The places
alone were too far by 2.11e-2, 1.21e-2 and 4.2e-3 m, of the 1.08e-1, 5.4e-2 and 1.8e-2 m
that the docstring then allowed. The nearest places lie midway between two
cross-sections of each coil, half a step `x = pi / 64` from them, where the line between
the middles of two outer sides is a chord of the outer face, `2.05 cos(x)` m from the
centre of its coil, and the pieces of the other coil meet in an edge `2.05 / cos(x)` m
from the centre of theirs. The chord and the edge run side by side, the gap less
`2.05 (1 / cos(x) + cos(x) - 2) = 3.0e-6 m` apart, and the test asserts that value to
1e-9. The bound is that of the outside of a bend in section 12.1,
`(1 / kappa + D) (sec(ds kappa / 2) - 1)`, which is 2.50e-3 m here.

Reported only: with 128 and with 256 points the centre lines are too far by 1.14e-2
and 2.97e-3 m at 0.1 m, 0.28 and 0.07 times as much, and on the torus of section 12.2
with `l = 1e-9 m` the distance of the centre lines is too large by 1.20e-3, 3.0e-4 and
7.5e-5 m for points of the plasma 0.098, 0.049 and 0.025 m apart. A distance between
centre lines that cross is therefore known to an eighth of itself only where the points
along the coils are no farther apart than the distance: `curve_set_coil_distance` has
no lines.

### 12.7 Fewer than two places on a side: the four corners

`winding_pack_peak_field`, `winding_pack_set_peak_field` and
`winding_pack_set_coil_clearance` sample `side_point_count` places on each side of a
cross-section, and `stellarator_coils` samples the same places for the peak field of
its coils and for the clearance between them. With a value below 2 the places were, in
halves of the two sides along the normal and along the binormal, `(-1, 1)`, `(-1, -1)`,
`(1, -1)` and `(-1, -1)`: one corner twice and the corner `(1, 1)` never (issue 50). They
are now the four corners, each once. From 2 upwards the places and their order are as
they were. One of the lines that make them changed: the number of places on a side was
the larger of the value and 1, and is the value, which is the same from 2 upwards. Every
result from 2 upwards is therefore the same as before. The physics review of the pull
request reports that 244 arrays, the places and results of the four functions for 2, 3,
5 and 9 places, are the same bit for bit before and after.

The comparisons below were written after their results were known, so they are
consistency checks and not validations.

- *The clearance.* Two circles of radius 1 m in one plane, with centres 2.5 m apart and
  64 points each, carry winding packs of 0.2 m along the normal by 0.1 m, turned by
  0.3 rad one way or the other, and `l = 1e-6 m`. Where the circles are nearest, their
  normals point at one another and the two cross-sections are mirror images, so that the
  packs are nearest at one corner of each. A corner reaches `a cos + b sin` beyond its
  centre line, with `a` and `b` the half sides, so the gap is
  `0.5 - 2 (0.1 cos 0.3 + 0.05 sin 0.3) = 0.279381 m`. Each circle has a point where the
  two are nearest, so those corners are sampled places, and the smooth minimum is below
  the gap by `l ln K` at most, 1.2e-5 m for 5 places a side. The test
  `test_clearance_of_two_winding_packs_side_by_side_is_that_of_their_nearest_corners`
  asserts the gap to 1e-4 for 1, 2 and 5 places a side and for both rotations. Before the
  change the result with 1 place and 0.3 rad was 0.323366 m, 16% above the gap: the
  nearest corner of each coil was the one that was left out. Reported only, from a
  script that is not in the repository: the six results are now 0.279380 m with 1 place
  and 0.279379 m with 2 and with 5, and those with 2 and with 5 were the same before.
- *The peak field.* Two places on a side are its two corners, so with 2 the places are
  the four corners, each twice, and the largest field over them is that over the four
  corners. The result with fewer than 2 places must therefore equal the result with 2.
  The tests `test_peak_field_at_fewer_than_two_places_a_side_is_that_of_the_four_corners`
  and `test_fewer_than_two_places_a_side_sample_the_four_corners` assert it to 1e-13 for
  `winding_pack_peak_field` and for `winding_pack_set_peak_field`, on the curves of their
  tests, with the rotation of 0.6 rad of those tests and with that rotation and half a
  turn more, which is the same conductor with its corners renamed. Reported only, from a
  script that is not in the repository: before the change the result with 1 place was
  the same as with 2 at 0.6 rad, and below it at every cross-section with the half turn
  more: by 0.4% to 6.0% for the coil and by 1.0% to 6.0% for the set.
- *The places themselves.* `test_fewer_than_two_places_on_a_side_are_the_four_corners`
  holds the four corners for 1, 0 and -3 places, and
  `test_places_on_a_side_run_from_corner_to_corner_from_two_upwards` writes out the places
  for 2 and for 3.

The same issue found that two printed figures of section 12.3 were asserted with a
tolerance that another figure of as many digits passes: the bound that section 12.4
names, 1.145e-2 m, passed as 1.146e-2 m too. Each is now asserted to half a unit of its
last printed digit, 4e-4 of 1.145e-2 m and 5e-4 of 9.64e-3 m.

### 12.8 The derivative in the smoothing length, pieces that end in planes, and lines between cross-sections

Issues 112 and 115 named five faults of the functions of this section, each with a
script. The scripts were run on `main` at acc2d87 before anything was changed, and each
printed what its issue states:

| Fault | What the script printed before |
|---|---|
| Issue 112: the derivative of `curve_set_coil_distance` and of `winding_pack_set_coil_clearance` in the smoothing length is `nan` | `nan` for three circular coils at `l = 0.1 m`, where a central difference gives -6.2451 |
| Issue 115, part 1: winding packs that overlap between two cross-sections can have a positive clearance | +0.0719 m and +0.0235 m for two circles of radius 2 m that cross at a right angle midway between their points, with 64 and with 128 points and square winding packs of 0.05 m. Of 300 such crossings at random places, 56% positive for a side of a quarter of the spacing of the points |
| Part 2: where a gap is exactly zero, its derivative is half the slope | -0.5 where the slope is -1, and multipliers of `optimize` of 4.25 and 2.25 where 2.125 and 1.125 are right |
| Part 3: at a flat coil with a rotation of zero a clearance has a kink | Slopes of +2.86e-4 and -2.86e-4 m/rad just below and just above, and `optimize` not converged with the rotation free at `l` of 1 cm and 1 mm |
| Part 4: the bound stated for a winding pack that twists is exceeded | The gap too small by up to 1.67 times the bound |

**What was changed.**

- *The derivative in the smoothing length.* `smooth_minimum` gave the pair of a coil with
  itself, and a straight point of `curve_bend_radius`, the value `inf`, whose weight is
  zero, and the derivative of `-g / l` in `l` is `g / l^2`, which is `inf` there: zero
  times `inf`. The exponent `-g / l` now has a derivative rule of its own, which takes a
  value of `inf` as zero in `g / l^2` and is otherwise the derivative of the expression.
  The value, and the derivative in the values, are those of the formula in every bit.
  `smooth_maximum` is minus the smooth minimum of the opposite values and has the rule
  with it.
- *The ends of a piece.* A box had the half-length
  `(ds / 2) (1 + (a / 2) |kappa_1| + (b / 2) |kappa_2|)`, the factor of the Jacobian of
  M. Landreman, S. Hurwitz and T. M. Antonsen (arXiv:2310.12087, Eq. (9)) at the corner on
  the outside of the bend, and ended at a right angle to its tangent. The absolute values
  are the kink of part 3. A box of that length reached past the plane midway to the next
  cross-section everywhere but at that corner, and with a frame that twists its corners
  then stood off the winding pack by more than the bound says, which is part 4. A piece
  ends in the planes of the cross-sections half a step away (section 12.1), which need
  no curvature.
- *The slope at a gap of zero.* The gap was the sum of a root, whose derivative at zero
  is returned as zero, and of a minimum with zero, whose derivative JAX halves where its
  two arguments are equal. It is now one of two expressions, chosen by whether the point
  is beside the piece, each with its whole derivative on the side itself.
- *The lines* of section 12.1, for part 1.
- *The turn of a piece,* in the second version of the pull request, on 2026-12-24. The
  pieces of its first version kept the frame of their cross-section along their whole
  length, so that the corners of a twisting pack stood off them by up to
  `|omega| ds / 4` times the longer side, of the first order of the spacing. The
  maintainer compared that version with swept winding packs on the coils of W7-X at four
  times their size with 128 points, where the clearance was 0.4 to 1.8 cm too small at
  all 13 pairs, and found that the check of section 21.4 of pull request 125 missed its
  tolerance with it, 2.03 cm where 1.5 cm is allowed. A piece now turns about its
  tangent with the winding pack (section 12.1), which leaves an error of the second
  order.
- *The share of a line,* in the same version. A line added `max(X - E, 0)` to the sum
  of the smooth minimum, whose slope is not zero where the line begins to count: the
  clearance had a kink there, which is part 3 again. With a smoothing length of 1 cm,
  `optimize` stopped at that kink in 2 of 7 cases of the maintainer in which the
  clearance held the optimum, with `converged` false and a multiplier of zero. A line
  now adds `max(X - E, 0)^2 / X`, whose slope is zero there. The price is the bound from
  above, which is wider by `l ln(4 / 3)`.
- *The search of a line,* in the same version, which takes the line as it moves in the
  frame that turns with the piece (section 12.1), and *the derivative of a line,* which
  is taken through the one piece that holds its smallest gap.
- *The memory of a gradient.* The gaps from one coil to one other coil, and from the
  plasma to one coil, are worked out a second time in the backward pass of a gradient
  and not kept for every pair of coils, with `jax.checkpoint`. The maintainer asked for
  it at the approval of the plan. It changes no value. The two distances of centre lines
  are left as they were.

**The cases and their tolerances.** The tests were written before the pieces and the
lines were built, and their cases are those of the scripts of the issues. The plan was
written with a prototype, so what a prototype gave was known when the tolerances were
set: where an expected value is not a closed form, the comparison is a consistency check.

| Test | Case | Expected, and where it comes from | Tolerance |
|---|---|---|---|
| `test_derivative_in_the_smoothing_length_is_that_of_wrenn`, `test_value_at_infinity_has_no_weight_in_the_derivative_in_the_smoothing_length`, `test_value_at_infinity_has_no_weight_in_the_second_derivatives`, `test_value_at_minus_infinity_has_no_weight_in_the_derivative_in_the_smoothing_scale`, in `tests/test_smooth.py` | Four finite values, and the values 1 and 2 with a third at `inf`, at `l = 0.5` | The derivative of Eq. (3) of Wrenn in `l`, taken by hand: `-ln Z - sum(g_k exp(-g_k / l)) / (l Z)` with `Z` the sum of `exp(-g_k / l)`, which is -0.365334 for 1 and 2 | 1e-12 |
| `test_values_and_derivatives_in_the_values_are_those_of_the_formula_in_every_bit` | Six values, one of them `inf`, at `l` of 0.5 and 1e-3, with and without compilation | Eq. (3) written with no rule of its own | None: equal in every bit |
| `test_derivative_in_the_smoothing_length_matches_a_central_difference`, `test_derivative_of_the_distance_in_the_smoothing_length_is_that_of_its_gaps` | The three circular coils of issue 112, for the four functions | A central difference over a step of 1e-4 m, and for the distance between the coils the derivative above over the gaps taken in NumPy | 1e-6, 1e-10 |
| `test_winding_packs_that_cross_between_their_cross_sections_overlap` | The crossing of part 1, with 64 and with 128 points | -0.025 m: a face of each winding pack passes through the centre line of the other | Twice the sagitta `ds^2 kappa / 8` of the lines and of the pieces, 4.8e-3 and 1.2e-3 m |
| `test_no_winding_packs_that_cross_have_a_positive_clearance` | Twenty crossings at random places at each of 90, 45 and 20 degrees, with sides of 0.05 to 0.2 m, 64 points | Below zero | None |
| `test_clearance_is_that_of_the_deepest_place_of_a_line_through_a_winding_pack` | Two circles with twelve points, 1 m apart, that cross at 30 to 90 degrees, with winding packs of 0.3 m by 0.2 m that twist, four seeds, at `l` of 1e-9 and 1e-3 m | The lowest gap of section 12.1 over 2001 places on every line, taken in NumPy | Above it by `l ln(4 / 3)` and by 3e-4 m at the most, the second for the search of a line and a consistency check, and below it by no more than twice the spacing of the 2001 places and `l ln K` |
| `test_line_along_a_piece_that_turns_a_corner_into_it_has_the_depth_of_its_lowest_place` | A line 0.17 m from the axis of a straight piece of 0.3 m by 0.2 m, along it, whose corner the turn of the piece carries through the line, by 0.2 rad in each half | The depth where the line is equally deep below the two sides of the corner, 7.42e-3 m, in closed form | 1e-12 where that place is the middle of the line, and above it by `r d^2 = 1.7e-3 m` at the most where it is `d = 0.1 rad` of turn from the middle |
| `test_line_is_counted_without_a_kink_and_lies_above_its_lowest_place_by_the_bound` | A line at 45 degrees over a corner of a straight piece, with `l` such that the exponential of each end is a quarter of that of the lowest place | The result `g* + l ln(4 / 3)`, by hand: the line and its two ends add `3 X / 4`. A line 0.005 m inside the corner has a positive result, 0.0116 m | 1e-12 |
| `test_gradient_through_a_line_matches_a_finite_difference` | The first of those crossings, moved along a direction in which both coils move, turn and change their shape | Central differences of the clearance and of its derivative over a step of 1e-6, and the derivative in forward mode | 1e-6, 1e-5 and 1e-12 |
| `test_optimizer_converges_where_a_line_begins_to_count` | The case of the maintainer: one coil of three harmonics is moved and turned to the least cost at a clearance of 0.016 m to another, with 24 points and `l = 1 cm` | Converged at the bound, and the multiplier is the change of the least cost with the bound, taken from the least costs at bounds of 0.0155 and 0.0165 m | 1e-6 for the clearance, 1e-3 for the multiplier |
| `test_piece_turns_about_its_tangent_along_its_length`, `test_place_along_a_piece_follows_the_length_of_the_piece_at_the_place` | Points beside a straight piece whose numbers are set by hand | The distance to the corner of the turned cross-section, by hand: the angle `2 atan(tau)` at the place `w / mu` | 1e-12 |
| `test_derivatives_of_a_result_of_infinity_are_zero_but_in_the_smoothing_length`, `test_fewer_than_two_places_on_a_side_count_as_one` | One coil, no points on a coil, no points of the plasma. `side_point_count` of 1, 0 and -1 against 2 | `inf` with derivatives of zero in the coils, the winding pack and the plasma. The same result for 1, 0 and -1, above that for 2 by `l ln 2`, since every gap is then taken twice | 1e-300 for the zeros, 1e-9 |
| `test_winding_packs_that_overlap_like_a_plus_sign_need_places_a_shorter_side_apart` | Coaxial winding packs of 0.3 m by 0.1 m, one turned by a quarter turn, with centres up to 0.1 m apart along the radius and the axis, twelve offsets | At most zero with 4 places on a side and below zero with 5. With 3 places and centres 0.065 m and 0.06 m apart, the closed form `0.01 m - l ln 64` of the nearest place, which is positive | None, and 1e-6 |
| `test_gap_has_its_whole_slope_where_it_is_zero`, `test_optimizer_finds_the_multiplier_of_a_gap_of_zero` | The point and the winding pack of part 2 | A slope of -1 on the face and on both sides of it, and the multipliers `2 (target - x)`, 2.125 and 1.125 | 1e-9, 1e-6 |
| `test_clearance_of_flat_coils_has_no_kink_in_the_rotation`, `test_clearance_of_flat_coils_has_no_kink_in_a_bend_out_of_their_plane` | The two coaxial coils of part 3, at a rotation of 0 and of a quarter turn, and with a second harmonic out of the plane | By symmetry the clearance is even in the rotation and in the height of the harmonic, so its slope is zero if it has one: the slopes below and above are equal | 1e-5 m/rad over a step of 1e-6 rad. For the bend 1e-4 over a step of 1e-6 m and 2e-5 over 1e-7 m, since the curvature of the clearance makes the two slopes differ by the step times itself |
| `test_optimizer_converges_where_the_optimum_is_a_flat_coil_at_a_rotation_of_zero` | The least distance of the two coils for a clearance of 0.3 m at `l = 1 cm` | Converged with the rotation free and with it held at zero, at the same distance and a rotation of zero | 1e-6, and 1e-4 rad |
| `test_gap_to_a_twisting_winding_pack_is_within_the_stated_bounds` | The six cases of part 4: a circle of radius 1 m with a winding pack turned by `0.3 sin(3 phi)` rad, of 0.6 m by 0.3 m and of 0.3 m by 0.2 m, with 128, 512 and 2048 points | The smallest distance to 32,768 cross-sections of the winding pack itself, taken in NumPy | Too small by the bounds of section 12.1 for the bend and the twist at most, and too large by its factor beside a twisting pack, with the bend and the twist, at most |
| `test_fewer_than_three_points_give_a_distance_but_no_clearance`, `test_three_points_on_a_circle_give_a_clearance`, `test_coil_that_turns_by_a_right_angle_within_half_a_step_gives_nan` | One, two and three points on a coil, and an ellipse of three points whose tangent turns by more than a right angle in half a step | `nan` for one and two points and for the ellipse, and 0.35 m from a point to the inner face of a circle of three points | 1e-12 |
| `test_winding_pack_without_sides_is_as_far_as_its_centre_line_to_the_stated_bounds` | The three coils of section 12.4 with a width of zero | `curve_set_plasma_distance`, and `curve_set_coil_distance` less `l ln(4 S)`, to the bounds of the docstrings | The bounds |

**Results.** Every test passes, and the scripts of the issues print, after the change:

| Fault | After |
|---|---|
| Issue 112 | -6.245119 at `l = 0.1 m` |
| Part 1 | -0.0238 m and -0.0244 m with 64 and with 128 points, where -0.025 m is the overlap, and none of the 300 crossings positive in any of the twelve rows |
| Part 2 | A slope of -1.000000 at all five places, and the right multiplier from all eight starts |
| Part 3 | Slopes below and above in the rotation of 8e-8 to 1.1e-6 m/rad, opposite, where they were 5.6e-5 to 1.3e-3: what is left is the curvature of the clearance times half the step. The derivative of JAX is 1.2e-16 at the most. In the bend the two slopes are 2.5e-5 where they were 3.0e-4, and fall with the step, as the test asserts. `optimize` converges in all six rows |
| Part 4 | No gap is too small in the six cases. The gaps are too large by 1.0e-4 to 2.0e-3 m at the winding pack of 0.6 m by 0.3 m and by 4e-5 to 2.9e-4 m at that of 0.3 m by 0.2 m, within the factors of 1.098 and 1.019 beside a twisting pack, and 2048 points leave 1.4e-3 and 2.5e-4 m of it. With the pieces of the first version they were too small by 0.80 to 0.97 of the bound of that version |

The crossing of part 1 is within 1.2e-3 m and 6e-4 m of -0.025 m, where two sagittas
are 4.8e-3 and 1.2e-3 m. The table is that of the second version of the pull request,
taken on 2026-12-24. Its first three rows and the row of part 3 are, to the digits
printed, those of the first version.

**The case of the maintainer for a line that begins to count.** One coil of three
harmonics is moved by three lengths and turned by two angles to the least of a cost
that is quadratic in the five, with a clearance of 0.016 m at the least to a circle of
radius 1 m, 24 points, winding packs of 0.113 m with the ratio 1.05, 3 places on a side
and `l = 1 cm`. On the first version of the pull request, at 8e63899, `optimize`
returns `converged` false and a multiplier of zero: it stops where a line begins to
count. With the share `max(X - E, 0)^2 / X` it converges at the bound with the
multiplier 0.2255, and the least costs at bounds of 0.0155 and 0.0165 m, 0.0326636 and
0.0328891, differ by 0.2255 for each m of the bound.
`test_optimizer_converges_where_a_line_begins_to_count` holds the case, with the
multiplier compared with that difference to 1e-3.

**What stays the same.** `curve_set_coil_distance`, `curve_set_plasma_distance`,
`curve_bend_radius` and `winding_pack_bend_radius` compute as before. On the starting
coils of section 19.2 and on those coils moved by a random 2% of their harmonics,
`coil_coil_distance` and `bend_radius` of `stellarator_coils` and their gradients in the
coefficients of the coils are the same in every bit before and after the change, with
and without compilation: the run of issue 84 goes on from the same numbers.
`validation/clearance_lines.py pinned` prints the two with every bit and a digest of
each gradient, and printed the same lines for them on this branch and on `main` at
acc2d87. The optimum of section 19.2 is not committed, so the comparison was not made
there.

**What changes.** Every clearance between winding packs and from winding packs to the
plasma, by the difference between the boxes and the pieces and by the lines. The same
mode prints the two clearances. On the starting coils of section 19.2, with their
winding packs of 0.06 m by 0.04 m, `coil_coil_clearance` is lower by 1e-7 m, at
0.139178 m, and `coil_plasma_clearance` higher by 3.5e-5 m, at 0.083605 m. On the moved
coils they are higher by 7.8e-6 m and 4.8e-5 m, at 0.077043 m and 0.085519 m: with the
pieces of the first version the moved coils had 0.077044 m and 0.085520 m. The gap
between the eighteen coils of section
20.5 is 1.033 m where it was 1.044 m, which is nearer to what finer grids give, as that
section says. Two recorded values need files of `.reference/`, which the session of the
change did not have. They were taken on the maintainer's Mac on 2026-12-24, on the branch
of the change with `main` merged into it, and by the same commands with the functions of
`main`. `coil_coil_clearance` of section 19.2, at coils that are not committed, is higher
by 8.9e-6 m, at 0.072616 m, so its recorded 0.0726 m stands. The gap at the plant around
the coils of W7-X in section 20.5 is 0.6595 m where it was 0.6471 m. The only other
number that either command prints differently is `coil_plasma_clearance` at the coils of
section 19.2, 0.23779 m where it was 0.23777 m, which no section records.

**Limits.** The docstring of `winding_pack_set_coil_clearance` states each.

- *An overlap shallower than a sagitta.* Pieces and lines stand off the winding pack by
  up to the distances of section 12.1, so an overlap that is shallower can have a
  positive result.
- *An overlap that only a line passes through,* shallower than `l ln(4 / 3)`, can have a
  positive result, because the line and its two ends add `3 X / 4` at the least. The
  test of the share of a line has the case: 0.005 m inside a corner, a result of
  +0.0116 m at the `l` of 0.0577 m of that test, where `l ln(4 / 3)` is 0.0166 m.
- *The search of a line in a twisting winding pack* finds a place that is above the
  lowest place of the line by up to the bound of section 12.1, of the second order of
  the length of the line. `validation/clearance_lines.py search` takes 4000 straight
  lines past a corner of the winding pack of 0.2 m by 0.3 m on the circle of radius 2 m
  of section 12.3, within 0.03 m of it, in random directions and half a spacing to one
  and a half long, and compares the place found with the lowest of 4001 places on the
  line and 4001 more about that. It was run after the search was built, so it is a
  consistency check:

  | Points | The search of the functions: above the lowest place by, at the most and at 99 of 100 lines | Lines that cut the pack and have a positive gap, and the deepest of them | A search in the frame of the middle | Its lines with a positive gap |
  |---|---|---|---|---|
  | 64 | 5.28e-3 m, 1.15e-3 m | 6 of 2486, 6.1e-4 m inside | 9.15e-3 m, 4.29e-3 m | 45, 4.14e-3 m inside |
  | 128 | 1.42e-3 m, 2.4e-4 m | 2 of 2171, 2.5e-4 m inside | 6.58e-3 m, 1.93e-3 m | 20, 4.14e-3 m inside |
  | 256 | 3.2e-4 m, 3.8e-5 m | 0 of 1792 | 3.26e-3 m, 8.5e-4 m | 6, 1.25e-3 m inside |

  The approval of 2026-12-24 had the search in the frame of the piece in the middle of
  the part of the line, with the line as it lies in that frame, which the last two
  columns are: the script works that place out itself. Its error falls with the first
  power of the spacing, because the frame turns along the line. A line along a piece
  does not move in the frame of the middle, and was found at an end:
  `test_line_along_a_piece_that_turns_a_corner_into_it_has_the_depth_of_its_lowest_place`
  gave +0.019 m with it, where the line is 0.0074 m inside. With the motion of the frame
  the error falls by four with twice the points. The four crossings of
  `test_clearance_is_that_of_the_deepest_place_of_a_line_through_a_winding_pack`, whose
  lines are 1 m long and cross the pieces, are found 2.2e-4, 1.1e-4, 9e-5 and 1.2e-4 m
  above the lowest of 20,001 places, of a depth of 0.1 m. With the search in the frame
  of the middle they were within 6e-5 m: across a piece that search is the nearer of the
  two, and along a piece the other.
- *Beside a twisting winding pack* a gap is too large by the factor of section 12.1,
  which more points do not reduce: the gap to a piece is taken in the cross-section
  through the point. Section 12.5 has what `validation/clearance_lines.py beside`
  measures, and the row of part 4 above the six cases.
- *Winding packs turned against each other.* Two winding packs that run side by side,
  with the longer side of one across the longer side of the other, overlap like a plus
  sign with no corner of one inside the other, and the lines, which run along the coils,
  do not pass through the other winding pack. A place of a longer side is inside it for
  certain only where the places on a side are no farther apart than the shorter side:
  `side_point_count` of at least 1 plus the longer side over the shorter. The maintainer
  found the case in the check of the plan. `validation/clearance_lines.py plus` counts
  them over the twelve offsets of the test: 5 have a positive result with 3 places on a
  side, of 0.0126 m at the most, and none with 4 or with 5, where the largest results
  are -0.0249 m and -0.0226 m.
- *Winding packs of the same sides and orientation* that overlap have their corners on
  the sides of each other. With 3 places on a side the result is minus the depth of the
  overlap. With fewer it need not be: two coaxial coils of radius 2 m with square
  winding packs of 0.2 m, 0.15 m apart along the axis, have -0.0202 m where the overlap
  is 0.05 m, from the chords of the outer face alone.
- *Where a line begins to count* the derivative jumped in the first version of the pull
  request, and does not now. `validation/clearance_lines.py slope` moves one coil past
  another in steps of 0.2 mm and prints the largest change of the derivative between two
  steps while the winding packs are apart. It is reported only, and no bar was set for
  it: 0.0046 at `l = 1 cm` and 0.076 at `l = 1 mm`, of a slope of the order of 1, where
  the first version had 0.22 and 0.066 and `main` has 0.006 and 0.067, and at the median
  of the steps 2e-5 and 4e-5.
- *Where two pieces hold the smallest gap of a line,* the derivative is that of the
  later piece: it is taken through one piece, which is found first.
- *The derivative jumps where a place on or inside a piece passes the plane in which
  that piece ends.* A place on a side of a piece or between its sides has minus its
  depth as its gap to that piece, and beyond the end of the piece the depth fades. The
  slope of that gap, for each metre along the normal of the plane in which the piece
  ends, therefore jumps there by `(1 - e_s / h) / cos(x)`, with `e_s` the gap, `h` the
  length of the piece from its centre and `x` the angle between the tangent of the piece
  and the normal of the plane. The jump does not fall with `l`. It needs a place on or
  inside a piece. The pieces reach beyond the winding pack by up to the bounds of
  section 12.1, so such a place is on or inside the winding pack or outside it by no
  more than that: winding packs that are apart by less can have the jump.
  Where the place is equally deep in the two pieces that end in the plane, as in a
  winding pack on a circle that does not twist, each of the two gaps has half the
  weight: the result is lower by `l ln 2` in the plane, and its slope is minus half the
  jump before the plane and half the jump after it. The physics reviewer of the pull
  request found the jump, and
  `test_depth_in_a_winding_pack_has_a_kink_in_the_plane_in_which_two_pieces_end` holds
  that case: the value in the plane, to 1e-9, and the two slopes, to 1e-4, derived by
  hand for a point 0.08 m inside a winding pack on a circle of radius 1 m with 16
  points, slopes of -0.7148 and 0.7148. Where a frame twists, the two pieces are turned
  alike in the plane in which they meet, each by half the turn of the frame between
  their cross-sections, to the third order of the spacing, and on a circle to
  `Theta^3 / 48`: the two depths agree there to that order, with the dip and the two
  halves of the jump. With the pieces of the first version,
  which kept the frame of their cross-section, the two depths differed there. No test
  holds a twisting case.
- *The derivative jumps where a place is equally deep below two sides of a winding pack
  that it is inside.* A place between the sides of a piece has minus its depth below
  the nearest side as its gap, and the nearest side changes where two sides are equally
  far: midway between the longer sides, at a depth of half the shorter side, and on the
  diagonals from the four corners, at every smaller depth. On a piece that does not
  turn, the slope of the gap changes there by 2 across the middle and by `sqrt(2)`
  across a diagonal, or by less beyond an end of the piece. The derivative of the result
  changes by that times the weight of the gap in the smooth minimum. The physics
  reviewer of the pull request reported a jump at the middle, outside the commit of
  its round: the slope of the clearance jumped by 0.19 to 0.22 where a line passed the
  middle of the other winding pack, at a depth of 0.1 m, half the shorter side, and
  with the winding packs apart the same scan had no jump. The fix-checker of the
  sentence on the middle found the diagonals. Two coaxial coils with winding packs of
  0.2 m along the radius by 0.3 m, with 256 points, the corners alone and `l = 1e-6 m`,
  overlap by 0.05 m along the axis: the slope of the clearance in the radius of one
  coil goes from 0 to 1 where the overlap along the radius falls below 0.05 m, and the
  same at an overlap of 0.02 m. A line has the gap of the place that is found on it,
  and the sentence does not name it: the fix-checker of the sentence on the diagonals
  measured the slope of that gap on one piece of 0.6 m by 0.4 m. It is zero while the
  line crosses the middle, where the place found is equally deep below the two longer
  sides, and jumps to 0.5 where the line passes an end of the middle. No script of the
  repository prints these jumps and no test holds them.
- *A width of zero* does not give the distance of the centre lines exactly, as it did:
  the pieces end in planes and the tangent segments at half the spacing of the points,
  which differ in the third order of the step, and where a line is lower than its ends
  the clearance between coils is lower by up to `ds^2 / (8 g)`, of the second order. The
  plan said the third order for both.
- *One or two points on a coil* give `nan`, where the boxes gave a number.

**The cost.** The lines are about as many gaps again as the places, each with a place
to find first. The bars were fixed before the functions were built, against `main` on
the same machine: a call and a gradient may each take 2.5 times as long at the most, and
a gradient of the first 5 of 50 coils with 128 points may take 1 GB at the most, where
it took 8.9 GB. `validation/clearance_lines.py cost` prints the time of one compiled
call and of one compiled gradient in the coefficients, and the memory that the first
gradient took, each case in a process of its own. It was run twice on this branch and
twice on `main` at acc2d87, in turn, on the four cores of one container, on 2026-12-24
with the pieces that turn:

| Coils, of which the first, points, places on a side | A call, ms | On `main` | A gradient, ms | On `main` | Memory of a gradient, GB | On `main` |
|---|---|---|---|---|---|---|
| 50, 5, 128, 3 | 767, 730 | 443, 391 | 3752, 4098 | 4245, 4622 | 0.59, 0.56 | 8.85, 8.84 |
| 50, 5, 64, 3 | 186, 196 | 158, 152 | 1077, 1120 | 1139, 1171 | 0.27, 0.29 | 2.26, 2.27 |
| 12, 12, 64, 3 | 106, 111 | 88, 87 | 644, 676 | 639, 646 | 0.23, 0.23 | 1.21, 1.23 |
| 12, 12, 64, 5 | 173, 221 | 113, 118 | 1083, 995 | 1064, 1076 | 0.24, 0.25 | 1.98, 1.98 |

With the slower of the two runs here over the faster on `main`, a call takes 1.28 to
1.96 times as long and a gradient 0.97 to 1.06 times, of the 2.5 that the bars allow,
and the gradient of the first case takes 0.59 GB of the 1 GB. A gradient works the gaps
of every pair of coils out twice, which is what it pays for the memory, and takes the
derivative of a line through one piece.

The first version of the pull request was measured in the same way on 2026-12-23, on a
container on which `main` took 742 ms for a call of the first case and 6163 ms for its
gradient: a call took 1.12 to 1.39 times as long as on `main`, a gradient 1.71 to 1.84
times, and the gradient of the first case 0.50 GB.

Two changes after the first build brought a call of the first case from 2.1 to 2.5
times the time of `main` to this, and change no result beyond rounding: the three numbers of an end plane are kept
as three arrays, and the exponentials of the gaps from a place to the pieces are taken
once, for the place and for the two lines that end in it.

**The swept winding packs of published coils: the case and its tolerances.** This case
was written on 2026-12-24, with the pieces that turn with the winding pack, and before
it was run. `validation/simsopt_swept_packs.py` takes the coils that SIMSOPT 1.11.1
ships in `simsopt.configs` for NCSX (3 coils), HSX (6) and W7-X (7), and builds the
winding pack of each as the surface that its rectangle sweeps: 16,384 cross-sections in
the frame of SIMSOPT's `rotated_centroid_frame`. The winding packs of a configuration
have the width `a`, a quarter of the smallest distance between the centre lines of two
neighbouring coils of that configuration, the ratio 1.5, and the rotation
`0.4 sin(3 phi + 1)` rad from the centroid frame, so that every pack twists. For each of
the 13 pairs of neighbouring coils the script takes the smallest distance `r` between the
two surfaces: first between every eighth cross-section with 17 places on a side, then
between the 129 cross-sections about the nearest place on each coil with 257 places on a
side. It takes nothing from `bforge`, and writes the coefficients of the coils, the
widths and the distances to `output/simsopt_swept_packs.json`.
`validation/clearance_lines.py swept` reads that file and takes
`winding_pack_set_coil_clearance` of each pair, as a set of two coils, with 128 and with
256 points on a coil, 5 places on a side and `l = a / 1000`.

The tolerance is the sum of the bounds of section 12.1, for each pair and each number
of points: the clearance `d` lies in

    r - B - T - L - l ln K - 1e-4 a  <=  d  <=  F r + B + T + L + (a / 4)^2 / (8 r) + 1e-4 a,

with, each the largest over the two coils on a grid of 4096 points,
`B = (ds^2 kappa / 8) (1 + kappa D)` for the bend,
`T = |d^2 theta / d phi^2| (2 pi / N)^2 / 16` times the longer side for the twist,
`L = (ds^2 / 8) (kappa (1 + kappa D) + (|d omega / ds| + omega^2) D)` for a line and
`F = sqrt(1 + (omega D / (1 - kappa D))^2)` for a gap beside a twisting pack. The rates
of the frame are taken by central differences of `winding_pack_normal`, as in the tests
of section 12.3. `(a / 4)^2 / (8 r)` is what the 5 places on the longer side can miss
where an edge crosses it, `K = 40 N (N + 1)`, and `1e-4 a` is for the sampling of the
swept packs. The script prints each of these terms beside the difference.

**The swept winding packs: the result.** All 26 clearances are within their tolerance,
and all are below the distance between the swept winding packs:

| Coils | Width of the packs, m | Swept packs, m | Clearance less that with 128 points, m | Allowed, m | With 256 points, m | Allowed, m |
|---|---|---|---|---|---|---|
| NCSX 1 and 2 | 0.037743 | 0.126482 | -1.90e-3 | -1.46e-2 to +3.01e-2 | -1.6e-4 | -4.1e-3 to +1.95e-2 |
| NCSX 2 and 3 | | 0.115911 | -4.3e-4 | -9.5e-3 to +1.25e-2 | -1.3e-4 | -2.8e-3 to +5.7e-3 |
| HSX 1 and 2 | 0.023222 | 0.073554 | -2.9e-5 | -1.30e-3 to +1.67e-3 | -4.1e-5 | -5.9e-4 to +9.3e-4 |
| HSX 2 and 3 | | 0.074118 | -4.2e-5 | -1.42e-3 to +1.80e-3 | -3.4e-5 | -6.2e-4 to +9.6e-4 |
| HSX 3 and 4 | | 0.073920 | -4.0e-5 | -1.42e-3 to +1.74e-3 | -1.3e-5 | -6.2e-4 to +9.1e-4 |
| HSX 4 and 5 | | 0.068917 | -1.40e-4 | -1.41e-3 to +1.46e-3 | -5.7e-5 | -6.2e-4 to +6.4e-4 |
| HSX 5 and 6 | | 0.068223 | -4.9e-5 | -1.41e-3 to +1.65e-3 | -2.8e-5 | -6.2e-4 to +8.3e-4 |
| W7-X 1 and 2 | 0.069806 | 0.218846 | -2.1e-4 | -5.9e-3 to +9.1e-3 | -9.4e-5 | -2.3e-3 to +5.3e-3 |
| W7-X 2 and 3 | | 0.205690 | -8.4e-4 | -5.9e-3 to +8.0e-3 | -1.2e-4 | -2.3e-3 to +4.3e-3 |
| W7-X 3 and 4 | | 0.213749 | -4.0e-4 | -5.1e-3 to +7.0e-3 | -8.0e-5 | -2.1e-3 to +3.9e-3 |
| W7-X 4 and 5 | | 0.245261 | -1.7e-4 | -4.3e-3 to +4.9e-3 | -4.5e-5 | -1.9e-3 to +2.3e-3 |
| W7-X 5 and 6 | | 1.219204 | -3.6e-4 | -4.1e-3 to +5.8e-3 | -2.9e-4 | -1.8e-3 to +3.5e-3 |
| W7-X 6 and 7 | | 0.721455 | -1.5e-4 | -4.3e-3 to +3.8e-3 | -8.3e-5 | -1.9e-3 to +1.3e-3 |

The clearance is 3e-5 to 1.9e-3 m below the swept winding packs with 128 points and
1.3e-5 to 2.9e-4 m with 256. The largest difference, between the first two coils of
NCSX, is 1.5% of the gap and falls by twelve with twice the points. The tolerances are
sums of bounds, and the part of each that is below is 6 to 46 times the difference. The factor beside a
twisting pack, which reaches 1.126 on the first coils of NCSX, allows a clearance that is
too large, and none is.

The comparison was run twice on 2026-12-24, with the case above unchanged: with the
search of a line in the frame of the middle, and again after the search was changed to
that of section 12.1, which is the table. Three clearances differ between the two runs,
by 4e-5 m at the most.

The tolerances do not tell the pieces that turn from those of the first version of the
pull request, which are within them as well: run on the package of 8e63899, the
clearances are 1.1e-4 to 3.1e-3 m below the swept winding packs with 128 points and
6e-5 to 8.7e-4 m with 256, about half. Between coils 4 and 5 of W7-X they are 1.86e-3
and 8.7e-4 m below, where the pieces that turn are 1.7e-4 and 4.5e-5 m below. What
tells the two apart in the tests is the corners of section 12.3, with their factor of
four.

`test_clearances_of_the_coils_of_ncsx_are_those_of_their_swept_winding_packs` holds the
two rows of NCSX with 128 points, with the distances, the width and the bounds as the
two scripts printed them. It reads the coils from `validation/data/NCSX.dat`, the file
of SIMSOPT, unchanged. The coils of HSX and of W7-X are not committed, and no test holds
their rows.

## 13. The optimizer: its batteries, a judge without feasibility slack, and what they settle

`optimize` and the refinement that follows SLSQP, `refine` of `bforge._active_set`, are
tested on problems whose optimum is derived by hand, in `tests/test_optimization.py` and
`tests/test_active_set.py`. Those cases came from batteries of random problems, which
pull request 12 of release 1 ran from scratch scripts. This section is about the
batteries that produced a case of the tests or settled a question of issues 13, 38 and
51. They are committed as the scripts of section 13.1.

Nothing here is a validation. No reference code is run, the judge of a result is SciPy's
SLSQP started from many points, and every threshold below was chosen after results had
been seen. The batteries are consistency checks, and the tests hold what they led to.

Where it does not say otherwise, a number below was produced on 2026-12-04 by the
committed scripts, on the code of the pull request that added this section. Its
`src/bforge/_active_set.py` differs from that of commit `12454e2` in docstrings only,
and its `src/bforge/optimization.py` gives SLSQP half of the iteration limit (section
13.2). The numbers of section 13.5 were produced on 2026-12-05, on the code of the pull
request for issue 51.

### 13.1 The scripts and the two judges

| Script | What it runs |
|---|---|
| `validation/optimizer_problems.py` | The random quadratic problems of the two batteries of `refine`: a cost `u H u / 2 + g u` and margins `A u - b + u C u / 2`, around a stationary point where several limits and constraints hold with equality |
| `validation/optimizer_oracle.py` | The two judges of a point |
| `validation/optimizer_exact_bound.py` | The proof in rational arithmetic that nothing feasible near a point is much lower than it, for what the judge cannot tell (section 13.7) |
| `validation/optimizer_assemblies.py` | Two batteries of `optimize` on problems with nothing degenerate engineered in: `smooth` and `polynomial` |
| `validation/optimizer_degenerate_starts.py` | `refine` from six starts within 1e-6 of a degenerate stationary point, 1200 problems of a kind |
| `validation/optimizer_differential.py` | `refine` against the same module with one rule changed, or as it was at a revision, on problems where constraints share a gradient and inequalities hold with a small margin |
| `validation/optimizer_generic.py` | Two batteries of `optimize` on random quadratic problems: `generic`, and `steep` with one variable whose cost is 1e5 to 1e12 times steeper |
| `validation/optimizer_end_to_end.py` | `optimize` on convex problems in physical units, against the minimum found by solving the conditions for one on every set of limits and constraints |
| `validation/optimizer_stress.py` | `optimize` on nonlinear problems: `convex`, `nonconvex`, `degenerate` and `large` |
| `validation/optimizer_before_after.py` | Every battery with each call of `optimize` or of `refine` made two ways, and the table of the pairs |
| `validation/optimizer_turned_results.py` | `refine` against the module of a revision on seven families of problems, with every result that turns from not converged to converged judged (section 13.7) |
| `validation/optimizer_left_results.py` | `refine` against the module of a revision on those families and on the four of issue 101, with every result that leaves a point at which it was converged judged, on the family `bent` for the record, and the examples of that issue ([`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima)) |
| `validation/optimizer_kept.py` | What the script above keeps between its runs, below `output/optimizer_kept/`: the result of the revision for every start and what the judge found ([`validation-the-judge-after-issue-101`](#validation-the-judge-after-issue-101)) |
| `validation/optimizer_gained_and_lost.py` | `refine` against the module of a revision on the same families, for a change after which many runs end elsewhere: the results that are gained and lost are counted, and those that are lost or that moved are judged ([`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement)). Where a result stayed at its point, the ends of the ranges of its multipliers are compared ([`validation-one-definition-of-balanced`](#validation-one-definition-of-balanced)) |
| `validation/optimizer_further_starts.py` | `optimize` on problems whose constraint has no value past an edge, the six starts of issue 109, the marked results of issue 53, and the bar of the change for those three issues ([`validation-further-starts-and-undefined-constraints`](#validation-further-starts-and-undefined-constraints)) |
| `validation/optimizer_coil_size.py` | `optimize` on a stage-two problem of a generic target, with the coefficients of the coils as one array of variables (section 13.6) |
| `validation/optimizer_range_ends.py` | The search for the ends of the ranges of the multipliers on random linear programs whose function is a sum of their conditions, against exact rational arithmetic (section 13.6) |
| `validation/optimizer_range_units.py` | The ranges of the multipliers at points where every number is exact, with units far apart and with pulls on the limits that change by sums that cancel, against exact rational arithmetic (section 13.6) |

Each says in its docstring how to run it. The order in which a script draws its random
numbers is part of it: a seed names the same problem only while that order is kept.

**The judge with slack** is the one the batteries of pull request 12 used: SLSQP from
the point and from random starts in a box around it, where a candidate counts as
feasible if it violates no constraint by more than 1e-9. A converged result is flagged
if that finds lower points within 1e-2, 1e-3 and 1e-4. The slack lowers the cost it
finds by up to 1e-9 times a multiplier, which is enough to flag a true minimum.

**The judge without slack** counts a candidate only if every inequality margin is at
least zero as computed and every equality margin is zero to four rounding errors of its
terms. The point judged is first brought onto the constraints, by the shortest Newton
steps and no further than 1e-6, and then to the lowest such candidate within 1e-7,
since a constraint counts as holding a point from within the tolerance on a step. The
falls are measured from there. This judge can show that a point is no minimum. It
cannot prove that one is: it sees the candidates that SLSQP and a random sample give.
And a fall within 3e-7 is a flag and not a verdict.

### 13.2 The iteration limit: SLSQP is given half

Seed 201 of the `smooth` battery (`optimizer_assemblies.py 100 350 smooth`) ended "the
iteration limit was reached" on the code of pull request 12, which was item 2 of issue
13. It has two variables, two equalities and an inequality, and starts from the middle
of its limits. There the equalities are 0.615 and 0.122 short of their bounds, with
the gradients (-1.251, 0.396) and (-2.170, 0.665) in the variables scaled to their
limits, and the step that meets both to first order is (12.6, 41.5), far outside the
limits. SLSQP moved the point by 2e-4 in 500 iterations and never lowered the violation.
`optimize` had given it the whole iteration limit, so the refinement was left no step.
With one step the refinement converges at (0.27010, 0.02458), where the two equalities
meet. It brings a point to the constraints by bounded least squares and Newton steps,
which do not need the first-order constraints to have a solution within the limits.

`optimize` now gives SLSQP `max(1, iteration_limit // 2)` iterations and the refinement
the rest. `test_the_refinement_is_left_iterations_where_the_optimizer_makes_no_progress`
holds a case of the same kind in closed form: a curve and a line that meet at (1/4, 1/5),
whose first-order step from the middle of the limits ends at `y = 2.2`.

**Before and after, on the twelve batteries of pull request 12 that call `optimize`.**
Every call of `optimize` was made twice in one process, as on commit `887ab08` and with
the half share, and the battery was given the first result, so that it drew the
problems it always drew. Five of the twelve are runs of the two families of
`optimizer_assemblies.py`: `smooth` on seeds 100 to 349 and 2000 to 2149, `polynomial`
on 1000 to 1149, 2050 to 2199 and 5000 to 5149. The other seven are runs of four
scratch scripts of pull request 12, committed by the pull request for issue 51 with the
order of their random draws kept: `optimizer_generic.py` with `generic 3 240` and
`steep 3 200`, `optimizer_end_to_end.py 3 100`, and `optimizer_stress.py` with each of
its four families on seeds 0 to 149. `optimizer_before_after.py all half_share` makes
each call twice, with `bforge` as on commit `887ab08`, as its docstring says, and
`optimizer_before_after.py table half_share` gives the table below. With the committed
scripts, every one of the 2,430 calls gives a line identical to the one the scratch
scripts gave, both results included.

| Of 2,430 calls | Number |
|---|---|
| Converged before, not with the half share | 0 |
| Converged both ways, at the same point to 1e-6 of the distance between the limits | 2,287 |
| Of those, in fewer iterations (`smooth` seed 188: 250 for 281, `polynomial` seed 2117: 250 for 500) | 2 |
| Converged only with the half share (`smooth` seed 201, `polynomial` seed 2157) | 2 |
| Converged neither way, with the same message | 140 |
| Of those, stopped after 250 iterations for more | 30 |
| Converged neither way, with another message (`polynomial` seed 5030) | 1 |

Seed 5030 ended "the iteration limit was reached" and now ends, after 252 iterations,
"the constraints cannot all be met near the final point". SLSQP finds feasible points
of that problem in scaled variables, but one of its three variables has limits 1e-9
apart at -1e6, where neighbouring doubles are 1.2e-10 apart, so that it can take ten
values. The batteries already had that message for problems of which SLSQP finds a
feasible point: 21 of the 850 results of the two families on commit `887ab08`. The
refinement brings a point back from where SLSQP left it, and does not find every
feasible point. Issue 53 tracked it, and
[`validation-further-starts-and-undefined-constraints`](#validation-further-starts-and-undefined-constraints)
has what was changed for it.

The `polynomial` family marks six results of commit `887ab08` as converged where a
lower point is near or with a violation: seeds 1023, 1042, 2100, 2117, 5063 and 5145.
Each has a variable with limits 1e-9 apart at -1e6, as seed 5030 has. The script reads
the scaled variables back from the values `optimize` returns, which hold such a
variable to about a ninth of the distance between its limits, so those marks cannot
be told from an effect of that reading. They were not looked at further.

### 13.3 Issue 13: the seven flagged minima, and the only feasible point of a squared equality

`optimizer_degenerate_starts.py` with `curved` and with `mixed` gives, of 7,200 starts
each:

| Kind | Converged | Not converged | Flagged by the judge with slack |
|---|---|---|---|
| `mixed` | 7,198 | 2 "too many or too dependent to verify" | 2 |
| `curved` | 7,177 | 17 "no step ... lowers", 6 at the limit of 300 steps | 5 |

**The seven flagged results are minima with small basins.** The judge without slack
finds nothing lower within 1e-7 of any of them, and the first lower exactly feasible
point at:

| Kind, problem, start | Lower point first found within | Fall there |
|---|---|---|
| `curved` 309, 5 | 1e-6 | 4.3e-13 |
| `curved` 382, 5 | 1e-6 | 6.0e-13 |
| `curved` 386, 4 | 3e-7 | 7.8e-14 |
| `curved` 1050, 5 | 1e-6 | 7.8e-13 |
| `curved` 1139, 5 | 3e-6 | 3.2e-12 |
| `mixed` 1067, 5 | 3e-6 | 3.2e-13 |
| `mixed` 1099, 5 | 1e-4 | 3.8e-9 |

Each started within 1e-6 of the degenerate stationary point of its problem. Two were
worked by hand. In `curved` 309 the lower limit of the first variable holds the point
with a pull of 2.6e-6, and raising that variable by `d0` while lowering the second by
`d1` changes the cost by `2.6e-6 d0 - 3 d0 d1` to second order, so nothing is lower
within 8.6e-7. In `curved` 1139 the cost on the feasible set is `1/2 + e (u0 - 1/2)`,
with `e` the distance of the second variable below its upper limit, and the point has
`u0 - 1/2 = 2.0e-6`. For `curved` 309 the judge with slack had found a fall of 1.5e-9
at every radius from 1e-7 to 1e-6, which is of the size of its slack times the
multiplier of the constraint, 2.

**The six runs at the limit of steps are one problem**, the curved two-equality case
of item 1, from six starts. The script prints its arrays. Its first margin is
`-(u1 + u3 - u0 - 1)**2 / 2 - 2 u2 - u2**2 / 2`: within the limits it is never positive,
and it vanishes only where `u2 = 0` and `u1 + u3 - u0 = 1`. There the second margin is
`-2 u0 - (3 u0**2 - 2 u0 u1 + u1**2) / 2`, which vanishes only where `u0 = u1 = 0`. So
the start, (0, 0, 0, 1), is the only feasible point, and the minimum. It cannot be
verified by second derivatives: for every set of multipliers that balances the gradient,
the Lagrangian has the curvature -2 along (0, 1, 0, -1), which the limits and the
gradients of both margins allow.

The refinement leaves it all the same. A point with `u1 + u3 - 1 = e` violates the first
margin by `e**2 / 2`, which the rounding error allowed to that margin, 7.1e-15, hides up
to `e = 1.2e-7`, and the second margin vanishes along that band where `e = u1**2 / 2`.
The point can therefore reach `u1 = 4.9e-4`, where the cost is 2.4e-7 below that of the
only feasible point. From the exact start, as the battery poses the problem, it takes
593 steps, ends at `u1 = 4.46e-4` with "no step that the derivatives point to lowers
the minimized quantity", and is
never reported as converged. The first 13 steps take it to `u1 = 1.75e-4`, while the
first margin as computed is zero or one rounding error. After that nearly every step
is a part of a move between 3e-8 and 1.2e-7 long that needs no correction: a
correction asks every margin back into its range exactly, and for the first margin,
whose gradient there is about 1e-7, that is a step back of half the way to where it
vanishes.

One rule was tried to end this sooner, and is the variant `met_margin_kept` of
`optimizer_differential.py`: a Newton correction asks a margin that is already within
its rounding error of its range only to stay so. The case then ends in 19 steps, at the
end of the band, and the 241 tests that the optimizer had before this pull request
pass. But on the 14,400 starts of section 13.4 it turns 17 results that converge into
results that do not, 13 of them results of the module with nothing lower within 3e-7,
and makes 4 converge that did not. Where two equalities meet at one point (seed 2122)
the start, which is that point, is then left and the result is not converged. Commit `7ab42bd`
removed a slack of the Newton corrections for doing the same to the only feasible point
of `test_a_point_that_is_the_whole_feasible_set_is_not_left_and_come_back_to`. The rule
was not adopted, and no other was found.
`test_a_squared_equality_is_left_no_further_than_its_rounding_error_hides` holds how far
the refinement may go and that it does not report the end as converged, and the docstring
of `optimize` says to write such a constraint without the square.

**The stall factor of `_restore`**, item 4, is one half: the Newton corrections stop
when the largest distance of a margin from its range is more than half of what it was
two steps before. `test_newton_steps_go_on_only_if_two_of_them_halve_the_margin` holds
Newton's method for `arctan(x) = 0`: from 1.15 two steps leave 0.39 of the margin and
the steps go on to the root, from 1.30 they leave 0.78 and the steps stop, although
four more would reach the root. A factor of 0.2 fails the first and one of 0.9 the
second. On the 14,400 starts of section 13.4, factors of 0.2, 0.9 and 0.99 change 2, 1
and 1 results, none in whether it converges: the factor decides only how soon a slow
start is given up for a shorter move.

### 13.4 Issue 38: the three rules that commit `7ab42bd` removed

Commit `7ab42bd` removed three rules of `refine` because no test needed them: the
margin term of the predicted fall of a move, the projection onto the equalities of the
reach of an inequality, and a model of its own for each settling step. Restoring one
alone failed no test and brought back none of the battery results that the commit lost.
`optimizer_differential.py 0 2400` compares the module with each rule restored, on
14,400 starts of problems in which constraints share a gradient at the stationary point
and inequalities hold with a margin of 1e-9 to 1e-6:

| Rule restored | Results that differ | Of those, in the number of steps only | In whether it converges |
|---|---|---|---|
| Margin term (`margin_term`) | 88 | 45 | 1 |
| The term without the zeroing of small rates (`margin_term_alone`) | 81 | 41 | 1 |
| Reach projection (`reach_projection`) | 121 | 50 | 7 |
| Model of each settling step (`per_settling`) | 23 | 0 | 1 |

So each rule matters on such problems, and none is simply right. For each there is a
case where the module is right and the rule restored is not. Those are tests, found
on seeds 4777 (start 0), 2839 (start 4) and 7937 (start 4) of a first run on seeds 64 to
7999, and `--replay` prints each:

| Test | The module | With the rule restored |
|---|---|---|
| `test_a_saddle_beside_two_constraints_with_the_same_gradient_is_left` | Leaves the saddle and converges at the minimum, where the cost is 0.0325 lower | Margin term: stops at the saddle, not converged |
| `test_a_start_within_tolerance_of_a_feasible_set_shorter_than_the_tolerance` | Converges within 6e-8 of a feasible set 1.3e-9 long | Margin term, and model of each settling step: ends 1.5e-7 from it, not converged |
| `test_a_minimum_on_an_equality_beside_two_inequalities_that_do_not_hold_it` | Converges at (0, 1/2, 0) | Reach projection: stops 3e-8 from it, not converged |

For each rule there are also results where restoring it does better. In the run above
the judge without slack finds a lower point within 3e-7 of four results of the module
that the margin term avoids (seed 1317) and of five that the reach projection avoids
(seeds 710, 1059 and 1206), and the model of each settling step converges on seed 1874,
start 4, where the module does not. None of those was checked by hand, and section 13.1
says why a fall within 3e-7 does not settle one.

### 13.5 Issue 51: a point beside a saddle reported as converged, and the rescued moves

Seed 7962, start 0, of the family of section 13.4 is issue 51. An equality and an
inequality have the same gradient at the start, the inequality is 1e-9 from its bound,
and the gradient of the equality vanishes there along the two free variables. Commit
`d42627c` ends 1e-7 from the start and reports it as converged, although exactly
feasible points are lower than that result by 6e-13 at 1e-6, 5e-11 at 1e-5 and 5e-10 at
3.2e-5, about half the square of their distance (`--examine 7962/0`): the start is a
saddle.

**Why it was reported as converged.** Two things happen together.

- The way down needs the fourth variable, on its lower limit, to rise as about 0.46 t**2
  along the path, and the inequality leaves it 5e-10 of room, less than the 1e-9 within
  which a variable is put on its limit. Each Newton correction that raises it is undone
  by `_on_limits`, so no point the refinement stands on is off that limit, and on it
  the feasible points form two lines along which the cost rises.
- The test that should then report the point as not converged discarded the way down.
  Only one working set was a candidate at the final point: the equality alone, with
  the limit and the inequality released. Its model has the negative curvature both
  ways, but `_ways_down` threw out both moves on a sign: the one cut to nothing by the
  limit of the fourth variable, along which it moves by -9.1e-8 for a unit move of the
  first, the other because it takes the inequality the wrong way, by -7.4e-8 over the
  part of it within the limits. Both numbers come from
  the components of the gradient of the equality along the free variables, -1.6e-7 and
  3.3e-8, which are zero within what a move of 1e-7 changes them by: that is why the
  equality counts as dependent on the limits there. The other working sets that show
  the way down have multipliers that are one choice among several, and
  `_verified_multipliers` passes them over on the premise that a smaller set shares
  their directions. The candidate was that smaller set, and had lost them.

**The fix.** A released member whose gradient depends on those the model follows, as
far as can be told within the tolerance on a step, changes along every move at a rate
that is zero within that doubt, and the sign of the rate says nothing. A move that only
such a member stops is now rescued if, followed to second order on the members the
model follows, it keeps that member feasible for further than 1e-7 (`_rescue` and
`_second_order_reach`). A rescued move counts as a way down, but is tried only once no
other move is taken. Seed 7962 then ends "no step that the derivatives point to lowers
the minimized quantity". The second order is what tells 7962 from a minimum such as
seed 301, start 1, where an inequality with the opposite of the gradient of an equality
isolates the point: there the move takes the inequality below its bound at once, at the
second-order rate -35/36. Without it, 301/1 and 301/3 would end not converged.

Three rules were tried before and not adopted. `released_by_reach` counts a move as a
way down unless the released inequality stops it within 1e-7, whatever the sign of its
rate. On the 14,400 starts of section 13.4 it gives 20 results with nothing lower within
3e-7 that have a lower point with the module, but turns 10 results that converge with
nothing lower within 3e-7 into results that do not. `released_by_reach_if_seen` adds
that the model must fall over the room by more than the rounding error of the cost:
seed 770, start 0, is then kept, where that fall is 5e-16 and the rounding error 9e-14,
but 5 are still lost. At seed 1317, start 3, the model falls by 3e-15 over the room and
the cost, once the constraints are restored at the end of the room, rises by 1.5e-14.

**Before and after.** `optimizer_differential.py 0 8000 git:d42627c` compares the fix
with commit `d42627c` on 48,000 starts of the family:

| Change, from `d42627c` to the fix | Results | Seed/start |
|---|---|---|
| Converged with a lower point within 3e-7, then not converged | 4 | 7962/0 to 7962/3 |
| Converged with nothing lower within 3e-7, then not converged | 1 | 6826/5 |
| Converged with a lower point within 3e-7, then with nothing lower | 8 | 2737/0 to 2737/5, 5507/4, 7247/4 |
| Not converged, then converged with nothing lower within 3e-7 | 5 | 1574/1, 6358/2 to 6358/5 |
| Converged at another point, nothing lower within 3e-7 either way | 8 | 2475/1, 2772/5, 3769/4, 7491/1, 7491/5, 7974/3 to 7974/5 |
| Number of steps only | 5 | 2665/1, 5067/0, 5067/2 to 5067/4 |

Seed 6826, start 5, has an inequality with the gradient of an equality and 6.5e-10 of
room, as 7962 has. It is a saddle that the first radius of the judge does not see.
`--examine 6826/5` finds, from the nearest exactly feasible point, a fall of 4.2e-11
within 3e-6, which is that of moving onto the equality, then 6.4e-11 at 1e-5 and 4.4e-10
at 4.6e-5: beyond the first, the falls grow as 0.2 times the square of the distance.
Within 3e-7 that is 2e-14, less than the 1.2e-13 the judge needs to see a fall.

The runs of this section were made on macOS on arm64. A unit test that copied seed
6358, start 3, with its derivatives taken by JAX, converged there. On the Linux runners
of CI it stopped after two steps, about 2.3e-7 from (3/4, 0, 1/2, 1), not converged,
with "no step that the derivatives point to lowers the minimized quantity". Beside
that point two inequalities share a gradient, and their multipliers are not unique
(issue 55).

`optimizer_before_after.py all refinement:d42627c` makes every call of `refine` of the
other batteries with the module of `d42627c` and with the fix: the twelve runs of
section 13.2 and `optimizer_degenerate_starts.py` with `curved` and `mixed`. All 16,830
give the same result, in the same number of steps:

| Calls | Converged before, not after | Converged only after | Same point | Another point | Neither converged, same message | Neither, another message |
|---|---|---|---|---|---|---|
| 16,830 | 0 | 0 | 16,664 | 0 | 166 | 0 |

**The 30 results that a scratch judge had flagged** on seeds 0 to 1199, as issue 51 lists
them, are judged by `optimizer_differential.py --examine`, which gives the falls of the
judge without slack from 1e-7 to 1e-4 both from the nearest exactly feasible point and
against the cost of the result itself. The fix changes none of them. The committed
judge flags 25: all but starts 0 to 4 of seed 791.

| Seed/start | What they are |
|---|---|
| 134/4, 211/0, 211/1, 211/4, 422/4, 862/1, 862/5 | Within 1e-7 of the lowest point found, which is at most 9.4e-8 from the result and at most 1.1e-13 lower, or 8e-11 lower at 862, whose results violate an equality by 2e-10 and 3.4e-10 |
| 43/4, 347/5, 524/3, 643/4, 922/2, 922/4 | The result violates a constraint within the tolerance, by 1.3e-12 to 1e-7, and every exactly feasible point found within 1e-4 is higher than it. The judge measures from the nearest such point, which for 347/5, whose three equalities have a singular value of 1.1e-6, is 4.6e-7 away |
| 791/0 to 791/5 | A minimum 4e-13 to 5e-13 inside an inequality that holds it, with nothing else lower within 1e-6 and a lower point first between 1e-6 and 3e-6 |
| 466/0 to 466/5, 710/5, 1059/5 | A lower point 2.4e-7 to 3e-7 away, 4e-14 to 9e-14 lower, where an inequality that the working set counts as holding the point is reached along the way down. The fall grows with the distance up to it, as its square at 466, and stops there |
| 111/0, 111/2, 111/3 | A fall of 3e-8 times the distance, from 3e-15 at 1e-7 to 3e-13 at 1e-5. With u0 = a, u1 = 0 and u2 = 1/2 + 1.5e-8 + a**2 / 4 the inequality holds exactly and the cost changes by -3e-8 a - a**3 / 2: with the inequality on its bound the fall would be of third order, which passes, and its margin of 3e-8 makes it one of first order at that rate |

The docstring of `optimize` says both of the last two: an inequality counts as holding
the point from within 1e-7 along the move that reaches it soonest, and may be further
along the way down; and an inequality within 1e-7 of its bound can turn a fall of
higher order into one of first order at a rate as small as its margin.

**The second finding of issue 51**, seed 2122, start 1, is one of the 79 results with no
exactly feasible point within 1e-6: two equalities that meet at (0, 1/4), with
opposite gradients there, and a start 1e-10 from it. The violation of the second
equality rises from 2.5e-11 to 3.4e-11 when the first variable of the start, 3.5e-11, is
put on its limit, before any step: that is the exception the docstring of `optimize`
states. The step of 9.8e-6 that follows keeps the second margin at 3.4e-11 and brings
the first from -3.4e-11 to 1e-15.

### 13.6 Arrays of variables, many variables and the ranges of the multipliers

Pull request 9a of release 3 prepares `optimize` for a set of coils, whose variables are
the some hundred coefficients of its centre lines. It changes four things.

- A variable is a number or an array, with the shape to which its two limits broadcast.
  The entries of all variables whose limits differ are optimized as one vector.
- An entry whose two limits are equal is held at that value. Equal limits were refused.
- Beyond 32 variables the first derivatives of the constraints are taken in reverse
  mode and every second derivative forward over reverse, 32 directions at a time. Up
  to 32 the derivative code is as it was. SLSQP asks for each constraint in turn at one
  point, and all of them now read one evaluation. The two changes at the end of this
  section have since made it 8 directions at a time, those of the constraints one
  constraint at a time.
- The result has `multiplier_ranges`: for each constraint the smallest and the largest
  multiplier among the sets that balance the gradient at the optimum (issue 55).

**Before and after, on the twelve batteries that call `optimize`.** The criterion was
fixed in the plan of the pull request, on 2026-12-05 and before the change was written:
every call gives the same result in every number. No battery has an array or more than
12 variables, and the ranges are found after a point is verified, so nothing of the
change should reach them. `optimizer_before_after.py all package:a6ce0d4` makes each of
the 2,430 calls of section 13.2 with the package as on `main` (`a6ce0d4`) and again with
the change, and `table package:a6ce0d4` counts the pairs. Its last column, which this
pull request adds, counts the pairs whose two results have the same point, the same
multipliers, the same number of iterations and the same message. One battery,
`optimizer_stress.py convex`, was run first, as a test of the new comparison. The table
is that of the run made on the source of the last commit of the pull request that
changes `src/bforge`.

| Of 2,430 calls | Number |
|---|---|
| Converged both ways, at the same point | 2,289 |
| Converged neither way, with the same message | 141 |
| Any other kind | 0 |
| The same in every number | 2,430 |

**At the size of a coil set.** `optimizer_coil_size.py` minimizes the squared normal
field of a coil set on half a field period of a rotating ellipse of two field periods,
a target that no validation of a coil function uses. The coils start as circles in
planes through the axis and are completed by stellarator symmetry, and their
coefficients are one array of variables. Five constraints bound the sum of the lengths,
the smallest distance between two coils, the smallest distance to the surface, the
smallest bend radius and the largest force per length, each from its value at the
start alone. The symmetry, the field and the surface are written out in the script:
they become functions of `bforge` in the pull requests that follow, and this run is no
test of them. It is a consistency check of the optimizer, and its numbers set no
tolerance. They were produced on 2026-12-05, on macOS on arm64 with 12 cores, and the
times include the compilation of the derivatives.

| Coils in half a period and their order | Held | Variables | Points a coil, surface points | Squared flux, T² m² | Iterations | Result | Time |
|---|---|---|---|---|---|---|---|
| 3 of order 3 | One coefficient of each coil | 60 | 48, 144 | 8.442e-4 to 4.027e-5 | 216 | Converged | 31 s |
| 3 of order 3 | None | 63 | 48, 144 | 8.442e-4 to 4.027e-5 | 234 | Not converged | 30 s |
| 4 of order 5 | One coefficient of each coil | 128 | 64, 256 | 1.316e-3 to 7.744e-6 | 636 | Converged | 223 s |

In the first case the sum of the lengths holds the optimum, with a multiplier of
-3.86e-5 T² m. In the third the sum of the lengths and the bend radius hold it, with
-7.71e-6 T² m and 1.91e-7 T² m. The two ends of the range of every multiplier are the
same number. The second case ends with "no step that the derivatives point to lowers
the minimized quantity".

**Why one coefficient of each coil is held.** Shifting the origin of the curve
parameter of a coil by an angle turns each pair of its sine and cosine coefficients of
order `n` by `n` times that angle. The coefficients change and the coil does not, so the
field, the lengths and the distances change only by the errors of their sums over the
grid. Along that direction the minimized quantity has no curvature but what those
errors leave, of either sign, and a straight step along it leaves the coil at second
order, which raises the flux. The quadratic model of the refinement then has a way down
that the minimized quantity does not confirm, and the point is not verified. With equal
limits on one coefficient that the shift changes at first order, the direction is gone.
For a coil that starts as a circle in a plane through the axis, with its first sine row
along the axis, that is the component along the axis of its first cosine row, which the
script holds. Holding it leaves out no coil: every curve has an origin for which that
component vanishes.

Reported only, from scratch scripts of the plan that are not in the repository. They set
up the problems of the second and of the third case, and the eigenvalues are those of
the problem as the refinement scales it. At the point that SLSQP reached on the second,
the second derivatives of the Lagrangian along the directions that keep the sum of the
lengths have three eigenvalues of -8.5e-9, -4.4e-9 and 2.8e-8, one for each coil, where
the next is 9.2e-4 and the largest 40. On the third, with its four coefficients held,
along the directions that keep the sum of the lengths and the bend radius, the smallest
is 1.1e-5, where the largest is 49. At 132 variables, one evaluation of the second
derivatives of the flux took 1.6 s, of the distance between coils 8.7 s and of the
largest force 12 s, forward over reverse and without batches, with 6.7 GB in use at
most. Forward over forward, as for the constraints up to 32 variables, they would be
taken along 17,424 pairs of directions.

**The ranges of the multipliers.** The tests hold them in closed form: the corner of the
limits where a multiplier goes from 1/2 to 1, the two derivatives of the optimum on the
two sides of its bound; an inequality given twice, whose two multipliers share the one
of the constraint; an equality given twice, whose multipliers have no end; two
inequalities that pin a variable, with one end each; a third constraint beside two that
share a gradient, whose multiplier is the only one; and one inequality given at two
lengths, x + y >= 1 and 3 (x + y) + 1 >= 4, whose multipliers go from 0 to 1 and from 0
to 1/3. `tests/test_active_set.py` has the problem of issue 55, seed 6358 of section
13.5, at its minimum (3/4, 0, 1/2, 1) itself and not after a run of the refinement,
which ends there on one platform and not on another: both multipliers go from 0 to 2,
whichever of the sets (0, 2), (2, 0) and (1/2, 3/2) the point is given with. It also has
the rule for ends that are close together, each side of twice the tolerance: for a
multiplier that the refinement gives, for one whose gradient depends on another, and for
one that only the pull on a limit bounds. The notebook of `examples/` asserts that the
nine multipliers it reads have ranges of one number each.

**The ends of the ranges.** The review of the pull request that added the ranges found
ends that were wrong where the numbers of a problem differ much in size: with x + y >= 1
given twice beside 1e8 (x + y - 1) + 1 >= 1, the first two ranges came out as 0 to
infinity where they are 0 to 1. The ends were then linear programs given to HiGHS as
they stood. Scaling the programs mended that problem and broke another, a corner with
one constraint far looser than the others, and the ends are now found without a solver,
by trying sets of conditions with no tolerance that is absolute but the one within which
the multiplier is known (the entries of 2026-12-06 in `docs/decisions/release-3.md`). An
end that the search does not resolve is `nan`. The tests hold three problems in closed
form: the one above at 1e8 and at 1e12, with ranges of 0 to 1, 0 to 1 and 0 to the
inverse of the factor; the corner of y >= 1, x >= 1, z >= 1 and x + y + 1e-8 z >= 2 +
1e-8 under x**2 / 2 + 3 y**2 / 2 + z**2 / 2, with ranges of 2 to 3, 0 to 1, 1 and 0 to
1; and two constraints whose gradients differ along a variable on its limit, where the
pull on the limit ends one range at 0.2 and the other at 0.8.

`tests/test_active_set.py` has the search itself, each case with its value in closed
form. Sizes: conditions of sizes from 1e-20 to 1e20; rooms of 1e-8, beside a condition
that holds whatever the unknowns are; a condition 1.7e7 to 1e8 times looser than the one
that binds; a rate of 1e-8 to 1e-12 beside one of 1; a share that is 8e-11 of another,
and one 28 orders smaller; a sum whose gain is 3e-5 of that of another, which least
squares gives up unless each sum is in the unit of its own terms; shares that the
pseudo-inverse leaves short of the gains until they are corrected; three unknowns at a
corner of three conditions, and three that nothing bounds. What a function is made of: a
function that is a condition to one rounding and to 3 * 2**-46, with the room of the
condition as its value; one that is off the condition by 2**-43 to 2**-32, which is not
resolved; and one that is off it by 4.7e-10 to a part in a million, which nothing
bounds. A part of a function that is 2**-16 and 2**-23 of the rest, which is seen, and
one of 2**-26 and 2**-32, where the value is not resolved. A set of two conditions that
is certain beside one condition that may bound the function 2.9e-5 lower, not resolved.
A part of a function that a condition with no room holds, which moves the share of a
condition that has room: seen where it takes 2**-20 from a gain of 0.3, and not resolved
where it takes 2**-56. A part that two nearly opposite conditions hold together and
neither could hold alone, not resolved. A share that is 3 times 64 roundings where its
doubt is 4 times that, which does not make a bound certain, and one of 6 times, which
does. Conditions that nearly depend: two that are opposite but for one rate, off by
2**-16 to 2**-23, where the value is the inverse of that; by 2**-26 to 2**-43, where it
is not resolved; and by 2**-46 or by one rounding, where they are opposite and nothing
bounds the function. The two at 2**-35 beside an unknown that they do not feel and among
three conditions, not resolved, and with no room, where the value is zero whatever their
shares are. Three conditions that feel two unknowns as one. Three that add up to zero
but for one rate: left out as dependent where it is off by 128 and by 200 roundings; not
resolved at 265, where the scalings do not take the three and rational arithmetic does,
nor at 400 and at 1,024, where their shares are known within 0.64 and 0.25; and
resolved at 2**30, where they are known within 2.4e-7. A set that holds one whose rates
depend to rounding, which is not put to rational arithmetic a second time. A value of
zero beside a condition that could hold a part of
the function below rounding: not resolved at a resolution of 6e-15 and resolved at
1.2e-14, either side of the 8.5e-15 that the condition could add, and resolved at a
resolution of zero where the function is the condition to the letter, or where the other
condition feels an unknown of its own. The same with a value of 0.15, resolved while
what the other condition could add is below a part in a million of it, also where the
condition that gives the value feels an unknown of its own. A function that is a
condition to rounding beside two others that bound it far higher together: their set
does not hold the first and counts for nothing, and the value is resolved while what
either could add with the first is below a part in a million of it. The same with two
conditions that give the value, beside a larger set that holds one of them alone. The
decision itself, on shares that are given to the search: a set with a share below zero by
three quarters of its doubt may bound the function, and one with a share below zero by
one and a half times its doubt does not; and a set that may bound the function does so
by its bound less its doubt, resolved at three quarters of a part in a million and not
at one and a half; and what could lower a value and what could raise it count together,
resolved at 0.4 parts in a million each and not at 0.75 each. Units and
scalings: a program of three unknowns in two sets of units, one of two unknowns in other
units of the unknowns alone, and one of three in units up to 2**49 apart; a program of
small integers in units up to 2**86 apart, which the scaling by the largest rates does
not take alone; and a program of the battery below, rounded to one digit, which the
scaling of the logarithms does not take alone. Three more programs of that battery,
rounded to one digit, of the seeds 1084, 1032 and 1006 with which the review found wrong
numbers: in the first two a part of the function that rounding hides changes the value
from 595 to 600 and from 4e-6 to 2.8e6, and the value is not resolved; in the third the
set that bounds the function at zero has rates that neither scaling takes and is solved
in rational arithmetic, and with other rooms its value is 0.280031366, from shares of
4.67e7, 2.33e9 and 9.77e-6 found by hand. The two programs that one scaling does not
take alone also hold that the search puts to rational arithmetic no set that the other
scaling takes. And 150 random draws at each of four spans, up to 1e8 either way
of 1, against exact rational arithmetic, where a value is right or not a number: a check
of 600 programs, not the battery below; and the limit on the number of sets, of every
size, beyond which the value is `nan`. For the ranges themselves: a lower end of an
inequality that the
search leaves a hair above or below zero is zero, and one that it leaves 4 parts in a
million above is kept; and each end is sought within the tolerance of its multiplier.

**The battery of `validation/optimizer_range_ends.py`.** The maintainer set its bar on
2026-12-06, before the search was changed to meet it: on programs whose function is a
sum of their own conditions, as the ends of the ranges are, with numbers that span up to
1e8 either way of 1, no value of the search is a wrong number at 1e-6, and a value may
be `nan`. The script draws programs of 1 to 3 unknowns and 1 to 6 conditions. The
function is a sum of up to as many conditions as unknowns, each times a share that is
not negative, in floating point, so that it carries the rounding of that sum. The
judgement is the value of the program whose function is that sum without its rounding,
in exact rational arithmetic, and takes nothing from `bforge`. A value is right where it
is infinite with the exact one, zero with it, or within 1e-6 of it. With 2,000 draws at
each span and the seeds 11, 23 and 37:

| Span either way of 1 | Programs | Right | `nan` | of which the exact value is zero | Wrong |
|---|---|---|---|---|---|
| 1 | 1,754, 1,753, 1,777 | 1,754, 1,753, 1,777 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| 1e1 | 1,798, 1,796, 1,812 | 1,694, 1,676, 1,696 | 104, 120, 116 | 104, 120, 116 | 0, 0, 0 |
| 1e2 | 1,798, 1,796, 1,812 | 1,694, 1,676, 1,696 | 104, 120, 116 | 104, 120, 116 | 0, 0, 0 |
| 1e3 | 1,798, 1,796, 1,812 | 1,686, 1,669, 1,691 | 112, 127, 121 | 104, 120, 116 | 0, 0, 0 |
| 1e4 | 1,798, 1,796, 1,812 | 1,672, 1,653, 1,667 | 126, 143, 145 | 104, 120, 116 | 0, 0, 0 |
| 1e5 | 1,798, 1,796, 1,812 | 1,650, 1,639, 1,642 | 148, 157, 170 | 104, 120, 117 | 0, 0, 0 |
| 1e6 | 1,798, 1,796, 1,812 | 1,628, 1,623, 1,621 | 170, 173, 191 | 104, 120, 117 | 0, 0, 0 |
| 1e8 | 1,798, 1,796, 1,812 | 1,589, 1,590, 1,586 | 209, 206, 226 | 105, 122, 117 | 0, 0, 0 |

No value is wrong with these seeds. That is not all the bar asks, and the review of the
first state of this search (commit `13bab26`), whose table of the same three seeds had
no wrong value either, showed it: with the seeds 1 to 60 and 1000 to 1089, 6 values of
2,158,699 were
wrong numbers, with the seeds 34, 1006, 1032, 1061 and 1084, two at a span of 1e6 and
four at 1e8. They were of four kinds. A condition with no room held a part of the
function that rounding hides, and that moved the share of a condition with room: the
search counted only the room of the condition it added. Two conditions held such a part
together, and it added one at a time. The set that held such a part, and in another
program the set that bounded the function lowest, had rates that neither scaling of
`_solved_sets` takes, and were left out as if their rates depended on one another. The
search now takes the upper end of the bound of every set that holds the one giving the
value, and solves in rational arithmetic the sets that no scaling takes. With the same
draws and judgement, for the seeds 1 to 60, 1000 to 1089 and 2000 to 2399, no value of
7,913,032 is wrong. One in sixteen is `nan` at a span of 1e1 and one in eight at 1e8.

The values that are `nan` whatever the span are zeros: the function is made of fewer
conditions than unknowns, none of which has room, to rounding and not to the letter,
beside a condition with room that could hold a part of it below rounding. The script
asks for a resolution of zero, at which a value of zero cannot be told from that part
times that room. With no span every number is 0, 1 or -1, the functions are their
conditions to the letter, and every value is resolved. `_multiplier_ranges` asks for the
tolerance of the multiplier, and the batteries below, which go through it, have no such
`nan`. The other values that are `nan` grow with the span: a part of the function, or a
share, that rounding leaves known too poorly for the value. Reported only: the search as
it was before the ends could be `nan` (commit `b81c97c`) gave, on the same programs, 3,
10 and 25 wrong numbers at 1e5, 1e6 and 1e8 with the seed 11; 2, 4, 12, 15 and 21 from
1e3 to 1e8 with the seed 23; and 1, 9, 16 and 30 from 1e4 to 1e8 with the seed 37. Most
were too small.

**What the search does not see.** Its rules are not a proof that a value given as a
number is right, and three things are outside them, the first two by decision (the
entries of 2026-12-07 in `docs/decisions/release-3.md`). Rates that are within rounding of depending on one
another are taken to depend on one another exactly: those whose smallest singular value
is no more than 64 roundings of the largest in both scalings, and of which rational
arithmetic does not show that they are more than 64 roundings, rate by rate, from
dependent (`_steadiest_part`). The value is then that of the program with those rates
dependent, which is not that of the program to the letter. The ranges need it: the
rates of a constraint given twice, or of three constraints of which one is the sum of
the others, come out of a factorization equal to rounding and not to the letter. And
where a set gives the function to the letter, the function is taken as it is given: a
part of a sum that its rounding removed altogether has left nothing in the function to
see. The ranges need that too: the function of an end is a row of the rates itself.
Last, each gain of the function, like each rate of a condition, is taken as known
within 64 roundings of itself, and a gain that is the rounded difference of far larger
terms is not. With shares of 1.3 and 0.7 of the conditions 1.7 t0 + 0.9 t1 <= 1e8 and
-(1.3 * 1.7 / 0.7) (1 - 1e-11) t0 + 0.4 t1 <= 5, beside t0 <= 1e8 and t1 <= 1e-4, the
gain of t0 is 2.2e-11 where its two terms are 2.21, and the sum without its rounding
has a value of 0.0014450042. With the sum rounded once for each operation the gain is
1.3e-6 of itself off and the search gives 0.0014450059. With the product of the shares
and the rates that NumPy gives on the machine of this record it is 2.4e-6 off and the
search gives 0.0014450010. Each is the value of its float function to the letter, and
the search cannot tell such a gain from one that is known. Of the 7,913,032 programs of
the battery above, 670 have a gain that is more than 64 roundings off, 235 of them at a
span of 1e1 and 38 at 1e8, the worst by 2.8e4 roundings, which is 6.2e-12 of itself.
None of them is a wrong number. `_multiplier_ranges` now gives the search the doubt of
each rate that it computes (the paragraph on units below), so that this third thing is
outside the rules only for a search that is given no doubts, as the battery above gives
none.

Reported only, from scratch scripts of this round that are not in the repository:
programs made of what the search finds hard, 1,500 draws at each of six spans up to 1e8
either way of 1 with 40 seeds, each value judged twice, against the function without
its rounding and against the float function to the letter. Four kinds of program:
shares up to 18 orders smaller than the others (324,080 programs); a part on one or two
conditions and shares of 2**-8 to 2**-62 on others, with two conditions parallel or
opposite within 2**-8 to 2**-50 in six programs of ten (354,828); conditions copied
from one another within 2**-8 to 2**-52 (323,307); and every number rounded to one
digit (323,447). The values that are a number and agree with neither judgement number
0, 1,371, 7,512 and 26. Every one is in a program with a set of conditions that the
search takes as dependent to rounding. Of the 7,512, 7,428 are the value of the program
with its parallel conditions made parallel to the letter, and the 26 of the programs in
one digit are all the value of the program read in decimals, where 0.3 is three times
0.1 as it is not in floats. Asked again with no set left out as dependent, the search
gives `nan` for 8,908 of those 8,909. It gives the same number, zero, for one: a
function that is within 13 roundings of a condition with no room, where exact
arithmetic makes it of the opposite of that condition, which has room, and of a third
that is 6 roundings from parallel to the first. The values that agree with the letter
and not with the function without its rounding number 158, 430, 437 and 59, which is
1,084. In 551 of them the float function is, bit for bit, the float sum without some
of its shares: a part of the sum that rounding removed altogether, as with shares of
200,000 and 0.003 of the conditions 7e7 t1 - 5 t2 <= 2e-8 and -0.002 t1 <= 200,000,
where the 6e-6 that the second takes from the gain of 1.4e13 is lost, the function is
200,000 of the first to the letter, and the value is 0.004 where the sum without its
rounding has 600.004. Of the other 533, 390 are in a program with a set left out as
dependent to rounding, 17 have no such set and a gain that the cancelling of its sum
leaves more than 64 roundings from the gain without rounding, and 126 have neither: a
set gives the float function to the letter, and the search takes it as given.

Reported only, from scratch scripts of the review that are not in the repository.
Through `optimize` and `_multiplier_ranges`, where the resolution is the tolerance of
each multiplier: on 206 random problems with a degenerate optimum, of 2 to 5 variables
and as many constraints of every kind with variables on both limits, the ranges agree to
1e-5 with linear programs written from the multipliers and solved apart, in all 206, and
no end is `nan`. With a resolution of zero in the place of the tolerance, 201 of the 206
do. On random corners of 2 or 3 variables with one or two dependent gradients, the
ranges were compared at 1e-3 with programs solved in exact rational arithmetic: all 900
corners whose gradients span up to 1e4 either way of 1 agree, and 990 of 1,000 whose
gradients span 1e5 and 1e6 either way, with no end `nan`. In the other 10, every range
that differs is narrower than twice the tolerance of its multiplier and is given as one
number. On random problems with variables on limits, equalities and constraints at
scales of powers of two, 322, 325, 340, 311 and 337 problems at scales up to 1, 2**7,
2**13, 2**20 and 2**27 either way, the ranges of 0, 1, 4, 0 and 0 problems have an end
that is `nan`. In one looked at, on an earlier state of this change, three conditions
that depend on one another in the problem as it was drawn had singular values 133
roundings apart, where 64 count as rounding, so that the set was neither left out nor
solved well. With the scales on the constraints alone one problem of the 325 at 2**7
has a multiplier whose two ends are `nan`, and no other problem has one: three
conditions of which one is the sum of the others in the problem as it was drawn, with a
rate that the factorization left 201 roundings off, more than the 64 within which rates
are taken to be known. The 9 and 31
problems with a wrong end at 2**20 and 2**27 are those of the factorization that comes
before the search, as before this change. The paragraph on units below takes them up.

Reported only, from the same scripts, on the search itself at a resolution of zero. On
random programs of 1 to 3 unknowns and 1 to 6 conditions with a function drawn apart
from the conditions, compared at 1e-6 with exact rational arithmetic: all 15,000 whose
rates and rooms span up to 1e10 either way of 1 are right, and so are the 3,000 each
that span 1e20 and 1e30 either way, and none is `nan`. Before the sets that neither
scaling takes were solved in rational arithmetic, 1 and 7 of those at 1e20 and 1e30
were wrong numbers, too large or infinite. On 5,000 programs of small integers with 3
or 4 unknowns,
each put into other units by powers of two, which round no rate: whatever the units of
the conditions, of the unknowns or of both, up to 2**90 either way, no value is wrong
and none is `nan`. With the scaling by the largest rates alone, 2 of the 5,000 were
wrong with both at 2**40, and 8, 7 and 16 for the three at 2**60. With the scaling of
the logarithms alone, 2 of the programs of the battery above were wrong with each of the
seeds 11 and 23.

Reported only, from the same scripts: conditions that nearly depend. To each of 1,000
programs of small integers with 2 to 4 unknowns a condition was added that is opposite
to one of its own but for one rate, off by a fraction d of itself, and the program was
kept where that matters to the value. With d of 2**-20 all 1,000 values are those of
exact rational arithmetic. With 2**-28 and 2**-30, 452 and 446 are, and the others are
`nan`. With 2**-33, 2**-35 and 2**-40, 390 are and 610 are `nan`. On the first state of
this search one value at 2**-40 was infinite where the exact value is 12: two
conditions that are opposite to 2**-40, in a set of four whose smallest singular value
came out below 64 roundings of the largest in both scalings, so that the four counted
as dependent to rounding. Rational arithmetic now solves that set, and the value is
`nan`. Of 500
such programs with d of 2**-20 put into other units by powers of two up to 2**40 either
way, no value differs from the exact one and none is `nan`. The program of the fourth
review round, where the search gave 0 for a function that exact arithmetic bounds at 3e6
beside two conditions opposite to 2**-31, now gives `nan` at each of the 16 pairs of d
and of the part of the function that were tried.

The 2,430 calls of the batteries, made again with this change and with the package of
`a6ce0d4`, are the same in every number. The comparison does not record the ranges: it
shows that nothing else of a result has changed.

**The ranges where the units are far apart, and pulls that change by sums that cancel.**
The 9 and 31 problems with a wrong end above came from what `_multiplier_ranges` did
before the search, and the maintainer set the bar for them on 2026-12-07, before the
change: the bar of the search. No end is a wrong number at 1e-6, and an end may be
`nan`. Three things were wrong on the state that was merged with the search (commit
`334f63a`):

- The refinement counts gradients as depending on one another with each gradient over
  its length and the variables as they are (`_factor_gradients`). A gradient that is
  independent of the others only along variables that it depends on by less than 1e-10
  of its length counts as dependent there, and for a step within the tolerance of the
  refinement it is no guide. The ranges took it for a combination of the others, which
  it is not. With the gradients (9, 0), (-9, -3) and (-12, -2), the first variable in a
  unit 2**40 times smaller than the second, and the multipliers 1, 0 and 2, each range
  came out as 0 to infinity where the three are 0 to 1, 0 to 1 and 1/2 to 2.
- A coefficient below 1e-10, with each gradient over its length, counted as zero. With
  the gradients (0, s), (1, 0) and (1, s) and s of 2**-40, the third is the sum of the
  other two and its coefficient along the first, each over its length, is s: the range
  of the first multiplier came out as one number where it is 0 to 4.
- A change of the pull on a limit counted as zero below 1e-10 of the magnitudes of the
  terms it is the sum of. Above that it went to the search as known within 64 roundings
  of itself, which the difference of far larger terms is not: the third of the things
  that the search does not see. With the gradients (3, 1) and (1, h), h a float 2**-36
  above 1/3, and the second variable on a limit that the cost pulls it onto by 2**-36,
  the second multiplier goes up to 2.0000127 and came out as going up to 7. The sum
  that makes the gradient of the cost rounds that pull to 1.1e-5 more than 2**-36, with
  which the end is that one: with a pull of 2**-36 to the letter it would be 2.0000013.

The coefficients of a dependent gradient along the others also came from the
factorization of the refinement, by least squares over the variables as they are. With
the gradients (1, 1), (1, 1 + 2**-20) and twice their sum, an end that is 11 came out
as 10.999999997, and it now comes out as 11 within 1e-12.

`_multiplier_ranges` now takes from the refinement which gradients it follows, and no
coefficient (the entries of 2026-12-07 in `docs/decisions/release-3.md`). Each gradient
that the refinement does not follow is solved for as a combination of the others with
every variable in the unit of what its sum is known within, by the least squares of the
search. It is one where the coefficients that are larger than their doubts give each
of its components within that. It is independent of the others where no coefficients
within their doubts give it: the multipliers were then found without it, and the ranges
are given only if those multipliers balance the gradient along every free variable to
rounding. Between the two it cannot be told, and both ends of every constraint that
holds at the point are `nan`, as they are where the multipliers do not balance. The
ranges are measured from the multipliers given, and they are found only where those
leave no more of the gradient along a free variable, and no more of a pull that points
away from its limit, than a part in a million of the terms plus what a move of twice
the tolerance on the point changes with the multipliers as they are. A pull on a limit
is allowed besides the tolerance that the model of the whole working set gives it,
since a move of the point changes the multipliers too. Every rate of the programs goes to the search with
its doubt, which for a change of a pull is 64 roundings of the terms it is the sum of.
A rate that comes from the solve in floating point and is no larger than its doubt
counts as zero, as the rounding of that solve. Where a gradient is a combination of the
others to the letter, its coefficients and the changes of the pulls are found in
rational arithmetic, and a rate counts as zero only where it is no larger than a 64th
of its doubt, which one rounding of the gradients could make of nothing. Between that
and its doubt it goes to the search as it is. A coefficient that the gradients give
along more free variables that they depend on than there are independent gradients is
zero only if it is zero. In the search a set of fewer conditions than unknowns is
certain to bound a function only where its shares give the function to rounding,
whatever the doubts of its rates: within doubts that are more than rounding it may
bound the function, and the value is then not resolved unless something else settles
it.

`validation/optimizer_range_units.py` draws points written so that every number is
exact: linear margins that vanish there, multipliers, and the pulls on the limits. The
minimized quantity is linear, so that the tolerance of a multiplier is its rounding and
no range is given as one number for being narrower than it. In the first family the
gradients are small integers with dependences, each constraint and each variable in a
unit of 2 to a whole power between -b and b. In the second the gradients along each
variable on a limit are a combination of those along the free variables, which no
shift of the multipliers changes, plus 2**-p times small integers: the change of the
pull is the difference of terms 2**p times larger. The judgement is exact rational
arithmetic and takes nothing from `bforge`: an end is right where it is infinite with
the exact one, or within 1e-6 of the largest of the magnitudes of the two exact ends and
of the multiplier.
With 300 draws for each row and the seeds 2026, 7 and 31:

| Units up to, either way of 1 | Points | Every end right | An end `nan` | A wrong end |
|---|---|---|---|---|
| 1 | 241, 247, 245 | 239, 244, 243 | 2, 3, 2 | 0, 0, 0 |
| 2**7 | 250, 247, 241 | 248, 245, 240 | 2, 2, 1 | 0, 0, 0 |
| 2**13 | 250, 247, 241 | 247, 245, 239 | 3, 2, 2 | 0, 0, 0 |
| 2**20 | 250, 247, 241 | 249, 245, 239 | 1, 2, 2 | 0, 0, 0 |
| 2**27 | 250, 247, 241 | 249, 245, 240 | 1, 2, 1 | 0, 0, 0 |
| 2**34 | 250, 247, 241 | 249, 244, 240 | 1, 3, 1 | 0, 0, 0 |
| 2**40 | 250, 247, 241 | 249, 245, 240 | 1, 2, 1 | 0, 0, 0 |
| 2**50 | 250, 247, 241 | 249, 244, 240 | 1, 3, 1 | 0, 0, 0 |

| Terms of the change of a pull, over the change | Points | Every end right | An end `nan` | A wrong end |
|---|---|---|---|---|
| 1 | 222, 216, 234 | 216, 216, 233 | 6, 0, 1 | 0, 0, 0 |
| 2**6 | 222, 216, 234 | 216, 216, 233 | 6, 0, 1 | 0, 0, 0 |
| 2**12 | 222, 216, 234 | 216, 216, 232 | 6, 0, 2 | 0, 0, 0 |
| 2**18 | 222, 216, 234 | 210, 208, 222 | 12, 8, 12 | 0, 0, 0 |
| 2**24 | 222, 216, 234 | 165, 147, 161 | 57, 69, 73 | 0, 0, 0 |
| 2**28 | 222, 216, 234 | 155, 142, 156 | 67, 74, 78 | 0, 0, 0 |
| 2**31 | 222, 216, 234 | 155, 142, 155 | 67, 74, 79 | 0, 0, 0 |

Reported only: on the state before the change, the same script with the seed 2026 has a
wrong end in 0, 0, 1, 9, 24, 36, 42 and 54 of the points of the first table, from units
of 1 up to 2**50, and in 0, 0, 0, 0, 1, 15 and 62 of those of the second.

An end is `nan` in about one point in a hundred of the first family whatever the
units, and the state before the change has 3 such points of the 241 with no units at
all: the cost is linear, so that each end is asked for within a tolerance of rounding,
at which the search does not tell a value of zero from what a condition could add below
rounding (the battery of the search above). In the second family the points with an end
that is `nan` grow from terms 2**18 times the change of the pull, and are three in ten
from 2**24. The change is known within 64 roundings of its terms, which is 2e-7 of it
at 2**24 and 4e-6 at 2**28, whatever the rounding of the sum was, and an end that the
pull sets is resolved only while what that leaves open is below a part in a million.

`tests/test_active_set.py` holds these in closed form. For the ranges: the three
gradients above in units 2**40 apart, beside a variable on a limit that is no part of
the balance; a coefficient of 2**-40 between gradients over their lengths, where the
third gradient is the sum of the others to the letter and where it is their sum to
rounding, and one of 2**-50 that the gradients give to the letter, each of which moves a
multiplier; a coefficient of 2**-36 to the letter between gradients that are 2**-10
apart, which is known within 4 times itself, and one of 2**-46 along three variables
that is 256 times smaller than what it is known within, with no end a number for
either; a coefficient of 2**-51 that the last place of a gradient makes, in as many
variables as there are gradients, which moves no multiplier; two gradients that the
refinement takes for one, with the multipliers that balance the gradient of the cost,
with that gradient off by 12 and by 20 roundings of its terms, and through `refine`,
whose multipliers 5 and 0 leave both ranges `nan`; two margins that touch within the
tolerance on the point, at three distances from the point of contact, whose ranges are
0 to 2; gradients that the refinement follows and that are 2**-20 and 2**-30 apart,
with ends that are right to 1e-11 and ends that are `nan`; a pull that changes by the
difference of two terms near 1/3 that are 2**-10, 2**-36 and 2**-50 apart, with every
end, the ends on one side and no end resolved where the gradients depend to the
letter, and where they depend to rounding the same but for the last, which is then the
rounding of a solve and no condition; a pull that does not change to the letter where
a coefficient of a third leaves a rounding of its terms in floating point; a pull
that changes to the letter by 3, 5, 192 and 384 last places of a gradient along a
variable on a limit that the cost does not pull it onto, where the doubt of the change
is 256 of them and a 64th of it 4: nothing, not known twice, and known; a coefficient
and a change of a pull that are the rounding of a solve in floating point, between
gradients that depend to rounding and not to the letter, which count as zero; the four
margins of the first round of review, two of them 2**-30 apart, where a multiplier
without an end is given no lower end; gradients 2**-30 apart and a third 2**-36 off
their sum, with every end `nan`; multipliers that leave 5e-6 and 7e-6 of a gradient
whose terms come to 6, either side of a part in a million of them, and 9e-6 and 1.1e-5
where a curvature of 20 allows 4e-6 more; a pull of 5e-6 and of 7e-6 away from a limit;
a margin with a second derivative of 50 and multipliers that add up to 3, which allow
3e-5 more, either side of it; a limit that is pulled the wrong way by 1e-3 and 1.9e-3
where a move within the tolerance changes the multipliers by 1e-3, which the
refinement takes as held, and by 2.1e-3, which it does not; multipliers found without
a gradient, which need not balance a limit to rounding; and the point in units 2**66
apart that the refinement verified with multipliers that leave a seventh of the
gradient, with those and with the ones that balance it and turn a pull away from its
limit.
With the change of
[`validation-one-definition-of-balanced`](#validation-one-definition-of-balanced) four of
the cases of this list and of the next have the ends of the program of balance where every
end was `nan`, and their tests hold those ends, each derived in its comment: the two
gradients that the refinement takes for one, with the gradient of the cost off by 20
roundings and through `refine`; the gradients 2**-30 apart with a third 2**-36 off their
sum; the gradients that cannot be told apart; and the point in units 2**66 apart, with
either set of multipliers. What this section says elsewhere of ends that are `nan` where
the multipliers do not balance the gradient or where it cannot be told which gradients
depend on which, of the three ways in which the test of the ranges asks more than the
refinement, and of the second case of issue 66, in which each range was the multiplier
given, is of the code before that change: the ends are those of that program now, where it
is asked and has a point.
For the test of dependence: a component off by 160, by 192 and 320, and by 384
roundings, where a gradient is the other below 171, is not above 341, and cannot be
told from it between; the same with second derivatives that can change that component
by 100 roundings, at 240, 320 and 420; a coefficient that is 1.5 times and 0.75 times
its doubt, which is kept and left out; second derivatives that can
change a component by 8 times the tolerance on the point, with the component off by 7
and by 10 times it, for three ways of sharing them between the two gradients; a
gradient tested against one that was found independent before it; a gradient beside no
other, either side of what its second derivatives can change; gradients that cannot be
told apart; the rational coefficients of a combination to the letter beside those of
one to rounding; a gradient that is another to the letter, whatever a solve in
floating point says of it; a third variable that no gradient depends on, which changes
nothing; and the doubts of the rates of the programs. For the
search: a rate and a gain in doubt, either side of a part in a million between them;
doubts of zero, which are not taken as given; a set of fewer conditions than unknowns
that gives a function within the doubt of a rate, and one that does not feel an unknown
whose gain is in doubt, neither of which is certain; the doubts of the shares of a set
solved in rational arithmetic, from its own rates, with a sum that it gives to the
letter, sums that are 200 and 300 roundings off where 256 count as rounding, one
within its doubt and one outside it, and with and without such an
unknown; sets with 990, 1,035 and 1,140 choices of unknowns to be solved from, either
side of the limit of 1,000, the last of which holds a set that is dependent to rounding
and is not tried; eight conditions on the last of 100 unknowns; and that the searches
for the ends of one problem share their work and take the working set of the
refinement.

Reported only, from scratch scripts that are not in the repository, on the state of
this change. The problems above with variables on limits, equalities and constraints at
scales of powers of two, 322, 325, 340, 311 and 337 of them at scales up to 1, 2**7,
2**13, 2**20 and 2**27 either way, have no wrong end and no end that is `nan`, with the
scales on the variables, on the constraints and on both. With the scales on the
variables at 2**34, 2**40 and 2**50, no end of 334, 323 and 336 problems is wrong, and
one problem at 2**34 has an end that is `nan`. The state before the change has a wrong
end in 52, 44 and 67 of those. The 206 degenerate optima agree with their linear
programs in all 206, the 900 corners agree with the exact programs, and so do 990 of the
1,000 whose gradients span 1e5 and 1e6, with the other 10 given as one number as above.
The logs of those three are the logs of the state before line for line, but for the
last digit of three ends of the 1,000, and so are those of the scratch batteries of the
search on random programs, on programs in other units and on conditions that nearly
depend. The programs made of what the search finds hard, with their 40 seeds, give the
counts above again, and the same value for each program that agrees with neither
judgement or with the letter alone. The committed script was also run with 300 draws
for each row and each of the seeds 1 to 60: of 213,751 points none has a wrong end, and
14,742 have an end that is `nan`, 876 of them in the first family.

Reported only, from the same scripts: two hunts for a wrong end beyond the committed
battery. The first draws points as the first family does, with up to 8 variables and
each coefficient of a combination a small integer times 2 to a whole power between -s
and s: 150 draws with each of the seeds 1 to 12, for s of 6, 12 and 20 with no units, s
of 12 with units up to 2**20 and s of 20 with units up to 2**40. Before the
coefficients were found in rational arithmetic, 7 of the 3,016 points with s of 20 had a
wrong end. Of the 7,567 points, 235 now have an end that is `nan`, 2 differ by a range
narrower than twice the tolerance of its multiplier that is given as one number, and
one has a wrong end, with s of 20 and units up to 2**40. It has three free variables,
three independent gradients, and one more gradient that is a combination of them to the
letter, with a coefficient of 5e-20 along the gradient of an equality, each gradient
over its length. A 64th of the doubt of that coefficient is 1e-16, so that it counts as
zero, and the multiplier of the equality is given as one number. In exact arithmetic it
has no upper end, with the multiplier of the combination rising 3.7e19 times as far.
This is the thing that the entries of 2026-12-07 in `docs/decisions/release-3.md` leave
to the maintainer. The second hunt draws points of the kind of the second family, 300
for each row with each of the seeds 1, 2 and 3: of 4,126 points none has a wrong end,
and 578 have an end that is `nan`.

The 2,430 calls of the batteries, made again with this change and with the package of
`334f63a`, are the same in every number. As above, the comparison does not record the
ranges.

**What the first round of review found.** The reviewer judged the ends by another method
than the committed battery, the elimination of the unknowns in rational arithmetic, and
on other draws. Reported only, from the reviewer's scripts, which are not in the
repository, run again on the state before the change (commit `334f63a`), on the first
state of this change (commit `24b4fa9`) and on this one. The draws are those of this
record: 400 for each distance of the first row with the seed 1, 150 for each count of
last places with the seed 1 or 2, 150 for each unit with each of the seeds 3 and 4, and
250 for each unit of the last row with the seed 1. The points through `refine` are those
where it converged without moving.

| Points of the review | Points | A wrong end, state before | A wrong end, first state | A wrong end, this state | An end `nan`, this state |
|---|---|---|---|---|---|
| Independent gradients 2**-10, 2**-20 and 2**-30 apart, and combinations of them to the letter | 400, 368, 275 | 20, 56, 77 | 1, 3, 8 | 1, 1, 1 | 82, 142, 166 |
| A gradient along a variable on a limit that is a combination but for up to 1, 2, 4, 8, 16 and 64 last places | 36, 48, 43, 45, 45, 44 | 8, 13, 8, 13, 14, 13 | 8, 12, 7, 9, 2, 0 | 8, 12, 7, 9, 2, 0 | 0, 1, 5, 12, 21, 22 |
| Through `refine` with a linear cost, units up to 2**20, 2**30 and 2**40 either way of 1 | 245, 212, 210 | 1, 8, 27 | 0, 2, 7 | 0, 1, 2 | 3, 5, 26 |
| Dependences in rationals that reach the code rounded, units up to 1, 1e3, 1e6 and 1e12 | 190, 184, 184, 184 | 0, 0, 8, 30 | 0, 0, 0, 0 | 0, 0, 0, 0 | 1, 4, 4, 3 |

The state before the change has an end that is `nan` in 1, 0 and 0 points of the first
row, and every end right in 379, 312 and 198 of them, where this state has 317, 225 and
108: on those points the change gives up ends that the state before gave, most of them
right.

Four things were wrong on the first state, and the tests above hold an example of
each:

- A set of fewer conditions than unknowns counted as certain to bound a function that
  it gave within the doubts of its rates, which were no longer rounding alone. Where
  nothing else held the part of the function that the doubts hide, a multiplier without
  an end was given one. It was a regression: the state before the change gave those
  ends as infinite. Such a set is again certain only to rounding.
- A gradient that is 2**-36 off the sum of two others that are 2**-30 apart counted
  as their combination, as on the state before the change, and the three multipliers
  were given no end where each is one number. Such a gradient is now told from a
  combination, or the ends are `nan`, as they are for that one.
- A free variable that no gradient depends on counted among the variables that show
  that a gradient is made of the others, and turned ends that were numbers into `nan`.
- Through `refine`, with the variables in units 2**30 or more either way of 1, the
  refinement returned multipliers that left up to a seventh of the gradient along a
  variable, and the ranges were measured from them, as on the state before the
  change. The ranges now ask that the multipliers balance the gradient within a part in
  a million of its terms and what the tolerance on the point allows. In the three points
  that still have a wrong end, the ends are off by 1.3 parts in a million of a
  multiplier in two and by 1e-16 beside an exact multiplier of zero in the third, which
  is how far the multipliers that the refinement returned are from balancing.

Three things stand. The wrong ends of the second row are those of one rule, which the
state before the change has too and which is left to the maintainer with the
coefficient above: a change of a pull that rational arithmetic finds, and that is no
larger than what one rounding of the gradients does to it, counts as nothing. With the
gradients (1, 1, 2) and (1, 1, 2 + 2**-51), the last variable on a limit that the cost
does not pull it onto, the two multipliers are given as sharing their sum where the
second cannot rise. The reviewer found that without the rule the wrong ends at 1 and 4
last places are `nan`. On the first state, so are ends in 45 of the 206 degenerate
optima, or in 9 if the rule is kept where the gradients give the combination along no
more variables than it takes. One example of the review is now an
instance of the same rule for a coefficient: with the equalities X = (1, 1, 0),
X + 2**-14 Y and X + (2**-14 + 2**-30) Y and the inequality Y = (1, 1 + 2**-20, 0) with
the multiplier 0, in three variables of which no gradient depends on the last, the
coefficient 2**-30 is no more than a 64th of its doubt and counts as nothing, and the
multiplier of X, which has no end either way, is given a lower end. The state before
the change gave that end as infinite. The one point that still has a wrong end in each
column of the first row is outside this change: the refinement follows three gradients
of which two are independent to the letter, the ranges take the three for independent
as it does, and each range is the multiplier given. The state before the change does
the same.

**What the second round of review found.** The balance that the ranges ask of the
multipliers refused a point that the refinement verifies. With the cost
1e4 (u0 - a)**2 / 2 + s u1, a of 1/2 - 1e-4 and s of 1 - 1e-3, the margin u0 + u1 - 1/2
given twice and the point (1/2, 0), the limit of the second variable is pulled the wrong
way by 1e-3. The minimum is 1e-7 from the point, where that pull is nothing, and the
refinement takes the limit as held, since a move within its tolerance changes the
multipliers and the pull with them. The first answer to the first round allowed a pull
only what such a move changes with the multipliers as they are, and every end was `nan`
where the two states before it gave each multiplier as going from 0 to 1. A pull on a
limit is now allowed besides the tolerance that the model of the whole working set
gives it. The round also named rules
that no test held, each of which a test now holds either side of its number: the part
of the second derivatives of the constraints in that balance, that multipliers found
without a gradient need not balance a limit to rounding, that a coefficient within its
doubt is left out of the test of a combination, the second derivatives in the second
of its two tests, and the rounding within which a set solved in rational arithmetic
gives its sums.

One more thing stands from that round. A free variable along which every gradient is a
multiple of what it is along another still counts among the variables that show that a
gradient is made of the others, where one that no gradient depends on no longer does.
The reviewer added such a variable to 154 points of constraints repeated to a last
place: the ends of 97 of them turn to `nan` on this state, and of none on the state
before the change.

**What the third and the fourth round found, and what stands.** The balance still
refuses points that the refinement verifies, in two ways. It takes the tolerance of a
limit from the model of the whole working set, where the refinement can verify a point
with the model of what is left once a limit is released, which can give another limit
a larger tolerance. And it tests the multipliers that `refine` reports, which are not
those of its model where the model has the multiplier of an inequality below zero
within its tolerance: `refine` gives that one as zero, which leaves along a free
variable what it balanced. The third reviewer gave an example of each, of which the
state before the change gives the ranges and this state gives every end as `nan`:
the margins u0 + 2 u1 - 1/2 and u0 + u1 + u2 - 1/2, the second given twice, with the
cost 1e4 (u0 - 1/2)**2 / 2 + 2 u0 + 3 u1 + (1 - 1e-3) u2 at (1/2, 0, 0), where the ranges
are 1, 0 to 1 and 0 to 1; and the margins u0 - u2 and -u0 + u1 + u2 - 1 with the cost
1e4 (u0 - 1/2)**2 / 2 + (u2 - 1/2)**2 / 2 - u0 + (1 - 1e-3) u1 + u2 at (1/2, 1, 1/2),
where the state before the change gives 0 and 0.999, each without an upper end. The
reviewer drew quadratic problems with stiff costs at points within the tolerance of
their minimum, 12,000 draws with the seeds 1, 2 and 3, and found 4,344 that the
refinement verifies with a gradient that depends on the others: this state refuses 138
of them, and the state after the first round refused 338. Where it gives numbers they
are those of the first state of this change, in all 4,206.

A fourth round, which the maintainer allowed as the last on 2026-12-08, handed the
model that the refinement verified the point with to the ranges, which tested the
balance with the multipliers of that model as it gives them and took the tolerance of
a limit from it (commit `8f0452d`). It refused none of those 4,344 points. Its review
found that it gave every end as `nan` at other points that the refinement verifies
and whose ranges this state gives: a multiplier that is zero comes out of the model as
the rounding of its factorization, below zero or above, and where `refine` had
reported it as zero it was now all of the pull along a variable that nothing else
acts on. With four free variables, the margins P = (0, 1, 1, 0) given twice,
W = (0, 1, 2, 0) and Z = (1, -1, -1, 1), a gradient of the cost of 2 P + W and a
curvature of 1e4 along the first variable, the ranges are 0 to 2 twice, 1 and 0, which
this state and the two before it give and that commit did not. The reviewer counted
132 such points of 594 on a grid of small whole numbers of that kind, and 147 of 289
random draws. The commit was reverted, as the maintainer had set.

The same review showed a third way in which this state refuses a point that the
refinement verifies, which that commit did not remove either. Where the rounding of a
multiplier that is zero is above zero, `refine` reports it as it is. Along a variable
that nothing else acts on and that nothing curves, the terms of the pull are that
rounding times the gradient of the constraint and nothing more, so that a part in a
million of them does not cover it. With P = (0, 1, 2, 0) given twice, W = (0, 3, 1, 0)
and Z = (1, 1, 1, 1), a gradient of the cost of (0, 5, 5, 0) and the same curvature, the
refinement verifies the point with the multiplier of Z at 5.6e-16. The state before the
change and the first state of this change give the ranges 0 to 2 twice, 1 and that
multiplier, and this state gives every end as `nan`. The reviewer counted 452 such
points of the 594 and 133 of the 289. The three ways stand.

**The cost of the ranges.** The maintainer asked for the time of the ranges on the
problems of the coil sizes before and after this change. Reported only, from scratch
scripts that are not in the repository, on 2026-12-07 and the night after, on macOS on
arm64 with 12 cores and with other work on the machine. `optimize` was run on the first
and on the third case of the table of the coil sizes above, and on each with its five
constraints given three times, which makes of every constraint that holds three with one
gradient. Each run calls `_multiplier_ranges` once. That call was timed in the run, and
its inputs were kept and given again to both states one after the other, the best of
three calls:

| Case | Constraints that hold, gradients followed | In the run, before | In the run, after | Kept inputs, before | Kept inputs, after |
|---|---|---|---|---|---|
| 3 coils of order 3 | 1, 1 | 2.7 ms | 0.14 ms | 1.41 ms | 0.09 ms |
| The same, each constraint three times | 3, 1 | 105 ms | 6.0 ms | 29.5 ms | 3.23 ms |
| 4 coils of order 5 | 2, 2 | 6.7 ms | 0.23 ms | 6.32 ms | 0.15 ms |
| The same, each constraint three times | 6, 2 | 1.03 s | 32.9 ms | 994 ms | 17.2 ms |

The runs took 36, 81, 220 and 568 s before and 28, 45, 165 and 506 s after, with other
work on the machine that was not the same for the two, so that the times in the run are
not like for like, as those on the kept inputs are. The ranges were at most 1.03 s of a
run before and 0.033 s after. The ranges of the kept inputs are those of the runs before
in every number but one end of the last case, which differs by 4e-16 of itself, and the
runs after give the multipliers and the ranges of the runs before to the five digits
that were printed. A profile of the last case on the state before has 95% of the call in
finding the working set again, which the refinement had found, and nearly all of that in
the test of what curvature the constraints leave (`_has_other_curvature`). The ranges
now take the working set of the refinement. The refinement still pays that test wherever
it finds a working set, which this change leaves as it is.

On the search itself: with 24 conditions on 5 unknowns whose rates are small integers
of rank 4, four ends asked for in turn took 6.31, 6.29, 6.29 and 6.25 s on the state
before, and 6.22, 0.27, 0.27 and 0.27 s on this one, where the ends share what rational
arithmetic finds of the sets that floating point does not solve. The first end costs
what it did. The example of the automated review of the pull request of the search,
eight conditions on the last of 100 unknowns, was stopped after 90 s without an answer
on the state before and takes 0.12 s.

**The cost of the test of another curvature.** Issue 68. Wherever the refinement solves
its model on a working set, it asks whether multipliers other than those it finds would
give the Lagrangian another curvature (`_has_other_curvature`): whether the second
derivatives of a constraint whose gradient depends on the others differ, along the
tangent directions and by more than their rounding error, from the same combination of
those of the independent ones. With n free variables and t tangent directions, the test
summed over both indices of the variables at once, which takes n² t² products for each
dependent constraint. It now takes a product of matrices on each side, n² t + n t². The
criterion was fixed in the issue before the change was written: every call of the
batteries gives the same result in every number, and `optimizer_coil_size.py` prints the
same multipliers and ranges.

- `optimizer_before_after.py all package:f6a5988`, then `table package:f6a5988`, counts
  each of the 2,430 calls as the same in every number: 2,289 converged both ways at the
  same point and 141 converged neither way with the same message. With
  `refinement:f6a5988`, `run` for `curved` and for `mixed` and then `table`, the 14,400
  calls of `refine` of those two batteries are the same in every number.
- `optimizer_coil_size.py` with each of the three cases of its docstring prints the same
  lines with the package of `f6a5988` and with the change, the time of the run apart.

Both were run on macOS on arm64, and on no other platform.

The rest is reported only, from scratch scripts that are not in the repository, on
2026-12-09 and the night after, on macOS on arm64 with 12 cores and with other work on
the machine.

The batteries were run once more with the test made both ways at each call. Of its
130,670 calls, 9,948 had a dependent constraint and a tangent direction, and the two
ways decided the same in each. The other order of summation rounds the two sums
differently: that of the differences along the tangent directions, and that of the
magnitudes of their terms, 64 roundings of which is the threshold. In the calls that
found no other curvature no entry of the first came above 0.39 of the threshold, and in
those that found one the largest entry was at least 6.2 times it. On the kept inputs of
the last case of the table of the cost of the ranges above (128 free variables, 126
tangent directions, 4 dependent constraints), the two sums over both indices took 501
and 621 ms and the two other contractions of the test 0.03 and 0.06 ms. As products of
matrices the two take 0.14 and 0.12 ms. From one form to the other the first changes by
at most 6.4e-27 of the second, and the second by at most 1.6e-14 of itself, where the
threshold is 1.4e-14 of the second: the decision is the same in each of the 63,504
entries.

The time of `refine` on the cases of the coil sizes, the larger also with each constraint
given two and three times. Each case was run once to the end of SLSQP, and `refine` was
then given that point by the package of `f6a5988` and by the change, in processes of
their own one after the other. Each first evaluated the second derivatives once, which
compiled them, outside the time. The two give the same point, multipliers, ranges, steps
and message in every number.

| Case | Variables | Steps | Calls of the test, those with a dependent constraint | Dependent constraints, at most | `refine` before | The test, before | `refine` after | The test, after |
|---|---|---|---|---|---|---|---|---|
| 3 coils of order 3, one coefficient of each held | 60 | 1 | 2, 0 | 0 | 15 s | 0.1 ms | 10 s | 0.057 ms |
| 3 coils of order 3, none held | 63 | 0 | 2, 0 | 0 | 14 s | 0.21 ms | 14 s | 0.086 ms |
| The first, each constraint three times | 60 | 1 | 5, 4 | 2 | 20 s | 80 ms | 41 s | 0.54 ms |
| 4 coils of order 5, one coefficient of each held | 128 | 2 | 3, 0 | 0 | 172 s | 0.9 ms | 191 s | 0.34 ms |
| The same, each constraint twice | 128 | 2 | 18, 9 | 2 | 302 s | 4.32 s | 311 s | 7.8 ms |
| The same, each constraint three times | 128 | 2 | 66, 50 | 4 | 618 s | 28.3 s | 581 s | 51 ms |
| 4 coils of order 16, none held, `refine` limited to 3 steps | 396 | 3 | 16, 0 | 0 | 440 s | 2.6 ms | 397 s | 2.2 ms |

In the case of the issue, 4 coils of order 5 with one coefficient of each held, no
gradient of a working set depends on another: the test has nothing to sum, and the
evaluations of the second derivatives take 99% of `refine`. With each constraint given
twice or three times, up to two or four of them are dependent. Before the change, a call
of the test then took about 0.3 s for each dependent constraint, 1.35 s for four: 4.32 s
and 28.3 s in all, 1.4% and 4.6% of `refine`. After it, they take 7.8 and 51 ms in all.
The rest of `refine` is the evaluations of the second derivatives, whose time grows with
the number of variables and of constraints and changed with the other work on the
machine.

At the size of pull request 9e, 4 coils of order 16 with every coefficient free (396
variables, with 64 points a coil, 256 surface points and an iteration limit of 3000),
SLSQP stopped at its 1,500 iterations, after 310 s. From that point `refine` with the
package of `f6a5988` had not ended after 1 h 48 min, and was stopped: the swap of the
machine was nearly full, and two more runs to the end were not made. The last row of the
table is `refine` from the same point limited to 3 steps, which it takes both ways. An
evaluation of the second derivatives took 86 to 97 s there on average, and a run had up
to 6.4 GB resident, which is not all that it held: the record of issue 78 below has what
it held. No working set of those steps has a dependent constraint. Where one has, a
call of the test at 396 free variables and 394 tangent directions, with one dependent
constraint, took 19.5 s before the change, timed on random arrays of those shapes, and
takes 3.6 ms.

**The memory and the time of the second derivatives at 396 variables.** Issue 78: what
one evaluation of the second derivatives costs at the size of pull request 9e, whether
memory limits a run, and how many evaluations `refine` makes. All of it is reported
only, from scratch scripts that are not in the repository, on 2026-12-10 and the night
after, with the package of `00b5cc6`, JAX 0.12.1 and SciPy 1.18.1, on macOS 26.6.2 on
arm64: an Apple M3 Pro with 12 cores and 18 GB of memory. No other work was started on
the machine while a time was taken, and the runs followed one another. The machine was
not idle all the same. One system service held a core throughout, other services and
the applications that were open took a core at times, one of them at the end of the
first long run and at the start of the second, and 13.8 to 18.1 GB of swap were in use
before the runs.

The problem is that of the paragraph above: `optimizer_coil_size.py` at 4 coils of order
16, with 64 points a coil, 256 surface points and an iteration limit of 3000. It was run
with every coefficient free, 396 variables, and with one coefficient of each coil held
at its starting value, 392. The held coefficient is that of the script, the z component
of the first cosine row. It is zero at the start, where the z component of the first
sine row is -0.5 m, so that a shift of the origin of the curve parameter changes it at
first order. This is the size of 9e and not its problem, whose flux and constraints
differ.

Memory is given two ways. The footprint is what macOS counts against a process, with
what it has compressed or swapped out. The resident size is what the process has in
memory. `/usr/bin/time -l` prints the largest of each, and the 6.4 GB of the paragraph
above is a resident size.

*One evaluation.* At SLSQP's end point with every coefficient free, in a process for
each of the two, four calls of which the first compiles:

| Second derivatives | First call | The three after | Footprint, at most | Resident, at most |
|---|---|---|---|---|
| Of the minimized quantity, the squared flux | 2.40 s | 1.37, 1.38 and 1.37 s | 1.76 GB | 1.95 GB |
| Of the five margins | 90.18 s | 88.65, 82.21 and 84.25 s | 13.07 GB | 7.39 GB |

A second process gave 89.44 s, then 84.36 and 85.10 s for the margins, with 12.97 GB and
6.58 GB. A third of the processor time of each was the system's, 607 s of 1,854 and
481 s of 1,441, and the swap in use rose from 14.36 to 16.96 GB over the first.

*Whether memory is the limit.* It is for the time of an evaluation, and not for the
length of a run. The 13 GB of the margins do not fit beside what else the machine holds:
at most 7.4 GB of them were resident, and the machine compressed or swapped out the rest
at every evaluation. The footprint does not grow with the steps. Over the four hours of
`refine` below it was 13.0 GB at the median of the samples in each quarter of the run
with every coefficient free, at most 14.6 GB, and 1.35 GB at the median between two
evaluations.

*What holds it.* Beyond 32 variables `_second_derivatives` takes the first derivatives
in reverse mode and differentiates them along 32 directions at once. For the margins the
reverse passes of the five constraints are taken at once as well, which makes 160
linearized passes together, and each pass goes back through the whole of the function,
all five constrained quantities, whichever constraint it is for. Taken alone, along 32
directions at once, the second derivatives of the margin of the total length and of that
of the bend radius took less than 0.01 s, those of the distance to the plasma 1.41 and
1.44 s with 1.58 GB, those of the distance between coils 8.37 and 8.70 s with 4.63 GB,
and those of the peak force 7.65 and 8.34 s with 5.75 GB: about 18 s for the five,
where the five at once take 85 s.

*The changes that reduce it, and why none was made.* In a copy of the package, at 396
variables, the two calls after the one that compiles:

| The second derivatives of the margins | Time | Footprint, at most | Resident, at most | The system's share of the processor time | Against the library, of 784,080 numbers |
|---|---|---|---|---|---|
| The library: five constraints at once, 32 directions at once | 84.36 and 85.10 s | 12.97 GB | 6.58 GB | 33% | |
| Five at once, 16 directions | 78.23 and 71.09 s | 8.40 GB | 5.17 GB | 32% | the same in every number |
| Five at once, 8 directions | 46.27 and 48.50 s | 4.43 GB | 3.96 GB | 6% | 184,938 differ, by at most 5.6e-15 |
| One constraint at a time, 32 directions | 26.17 and 21.68 s | 7.32 GB | 4.66 GB | 25% | 15,508 differ, by at most 3.4e-17 |
| One constraint at a time, 8 directions | 17.71 and 17.36 s | 2.84 GB | 2.40 GB | 7% | 186,674 differ, by at most 5.6e-15 |

A difference is given over the largest second derivative of its constraint. The
criterion for a change was that of issue 68: a change of cost only, with every result
the same in every number. No way of taking fewer passes at once meets it. With 16
directions at once the second derivatives are those of the library in every number at
396 variables and not at 63, the 3 coils of order 3 of the table above with none held,
where 3,966 of 19,845 differ, by at most 5.7e-15. There, one constraint at a time
changes 678 of them, by at most 4.9e-16, and takes 0.96 s and 5.2 GB where the library
takes 3.0 to 3.3 s and 7.4 GB. With 8 directions at once as well it changes 4,281, by
at most 8.0e-15, the largest difference of these comparisons, and takes 0.96 s and
1.5 GB.

`refine` was then run from SLSQP's end point of three cases of that table, 3 coils of
order 3 with one coefficient of each held and with none, and 4 coils of order 5 with one
of each held, with the library and with the margins taken one constraint at a time, 32
and 8 directions at once. In the six comparisons with the library the number of steps
and the message are the same. In four, the point, the multipliers and their ranges are
the same in every number. In two they are not: at 3 coils with one of each held and 32
directions, 56 of the 60 coordinates of the point differ, by at most 1.35e-14 of the
distance between their limits, and the multiplier by 5.4e-16 of itself, and at 4 coils
of order 5 and 8 directions, 127 of 128 coordinates, by at most 8.0e-14, and the two
multipliers by at most 4.2e-13 of themselves. At 4 coils of order 5 the three
evaluations of the second derivatives of the margins took 77.7 s with the library, with
a footprint of 11.3 GB, 14.9 s and 5.9 GB one constraint at a time, and 16.4 s and 1.9
GB with 8 directions as well.

The library was therefore left as it was for the measurements of this record. One
constraint at a time and 8 directions at once would give 17.5 s and 2.8 GB where it has
85 s and 13 GB at 396 variables, with results that differ in their last digits beyond 32
variables: that was put to the maintainer, whose decision is below, under "The second
derivatives of the constraints, one constraint at a time".

*SLSQP.* It stopped at its 1,500 iterations, half of the limit, without having ended, in
180.3 s with every coefficient free and in 179.7 s with one of each coil held, with a
footprint of 0.8 GB. Its 1,501 evaluations of the first derivatives of the margins took
142.9 s of the first. The squared flux fell from 1.316025e-03 to 7.740784e-06 T^2 m^2,
with the total length and the bend radius at their bounds. With every coefficient free
the point is that kept for issue 68, in every number, which then took 310 s with other
work on the machine.

*`refine` from there, stopped after four hours.* Each run was a process of its own,
which first evaluated the second derivatives once, outside the time, to compile them. It
had 1,500 steps: the iteration limit less SLSQP's iterations.

| | Every coefficient free | One coefficient of each coil held |
|---|---|---|
| Variables | 396 | 392 |
| Ended within 4 h | No | No |
| Evaluations of the second derivatives completed | 135 | 137 |
| Steps taken | 135 | 137 |
| Second derivatives of the squared flux, mean, least and most | 1.47 s, 1.38 to 2.10 s | 1.47 s, 1.34 to 2.31 s |
| Second derivatives of the margins, mean, least and most | 90.5 s, 75.4 to 116.8 s | 90.9 s, 74.3 to 136.3 s |
| Between two evaluations, mean and most | 14.0 s, 28.1 s | 12.0 s, 20.5 s |
| A turn, mean | 106.2 s | 104.5 s |
| Moves tried at a point, least, median and most | 15, 26, 38 | 10, 24, 37 |
| Footprint, at most | 14.60 GB | 13.63 GB |
| Resident, at most | 6.74 GB | 6.50 GB |
| Swap of the machine in use, at the start, at the end and at most | 15.68, 18.66 and 20.25 GB | 18.06, 22.26 and 23.54 GB |
| Steps along a direction of no curvature and a slope | 133 | 134 |
| Steps to the stationary point of the model | 2 | 3 |
| Largest change of a variable in a step, over the distance between its limits: least, median and most | 4.4e-4, 1.9e-3, 3.9e-3 | 8.5e-4, 1.9e-3, 5.4e-3 |
| Largest displacement of a point of a coil in a step: least, median and most | 0.52, 1.3, 4.7 mm | 0.75, 1.5, 7.2 mm |
| Largest distance from the new coil to the old: least, median and most | 0.37, 1.4, 24 µm | 0.31, 1.5, 57 µm |
| Share of the squared displacement of the points that is across the coil, at most | 2.9e-6 | 3.2e-5 |
| Share of the squared change of the coefficients along the shifts of the four origins, median and most | 1.3%, 30% | 0.26%, 22% |
| Fall of the minimized quantity in a step, over itself: least, median and most | 6.5e-12, 6.6e-11, 3.0e-8 | 9.6e-12, 1.6e-10, 4.6e-8 |
| Its fall over the run, over itself | 1.06e-7 | 1.79e-7 |

The rows on the steps are over the 134 and the 136 steps whose end was evaluated. The
displacements are those of the 64 points of each coil. The distance from the new coil to
the old is that of a point of the one to the curve of the other.

Neither run ended, and holding the starts does not change the count: 135 evaluations
with every coefficient free and 137 with one of each coil held, a step for each, at 106
and 105 s a turn. Each was stopped during its next evaluation.

Every step slides the points along the coils. A point moves by a millimetre or so and
the coil itself by a micrometre or so: all but 3e-5 of the squared displacement, at
most, is along the coil. The shift of the origin, which moves every point of a coil by
the same change of the parameter, is a small part of it. The rest is the parameter
running unevenly along the coil, the directions of section 18.2, of which a circle
written as a coil of order 16 has 30. With the curvatures as the refinement scales them,
at the first point with every coefficient free, 123 of the 394 along the directions that
keep the working set are below 1e-3 of the largest, 115 below 1e-4, 99 below 1e-5 and 80
below 1e-6. With the starts held they are 119, 111, 95 and 76 of 390: four fewer each
time, as many as the shifts that holding the starts takes away. The others are left.

The refinement does not read those directions as negative curvature, the reading of a
level direction that issue 77 is about. At every point of both runs the working set is
the total length and the bend radius. Along the directions that keep them the model has
7 to 29 curvatures below zero, the lowest of a point between -7.1e-7 and -2.8e-5 where
the largest is 57. They are not rounding: they are 60 to 1.9e7 times the rounding error
that the refinement allows them, which is of the order of 1e-12. The refinement counts
each as no curvature all the same, because a move of the point within its tolerance
could cancel it through the multipliers: none is above 0.42 of what such a move could
cancel. Those that have a slope are then ways down without end for the model, and the
refinement takes a part of the first of them that lowers the minimized quantity, 1/256
of the move at the median. At none of the 272 points does the model on the working set
have a negative curvature for the refinement, and at 17 of them it has one or two level
directions.

Nothing but the limit of steps would have ended either run. The refinement allows only
as many steps in a row as there are variables to be level or to get nowhere, and no step
counted as either: each was longer than the tolerance of the point and lowered the
minimized quantity by more than its rounding. The steps were not getting shorter. By
quarter of the run, the median of the largest change of a variable is 1.94e-3, 9.86e-4,
1.91e-3 and 1.90e-3 with every coefficient free, and 1.95e-3, 1.89e-3, 1.95e-3 and
1.90e-3 with the starts held. Nor was the fall getting smaller: the scaled quantity,
which is 4.776e-3, fell by 1.2e-10, 7.0e-11, 1.6e-10 and 1.6e-10 in the four quarters
with every coefficient free, and by 9.5e-11, 8.0e-11, 6.0e-10 and 8.0e-11 with the
starts held.

*What this says of the run of pull request 9e.*

- SLSQP costs 0.12 s an iteration and 0.8 GB at this size: three minutes for 1,500
  iterations.
- A turn of `refine` is one evaluation of the second derivatives, 92 s here, and the
  trial of the moves, 12 to 14 s: 105 s, with 13.6 to 14.6 GB. With the margins taken
  one constraint at a time and 8 directions at once the evaluation would be 19 s by the
  times above, which no long run has confirmed.
- The number of turns is at most the iteration limit less SLSQP's iterations, and this
  problem gives no smaller bound: after four hours both runs were at a tenth of their
  1,500 steps. At 105 s a turn, 1,500 steps are 44 hours.
- 9e's own problem was not run. Its plan gives about 95 s for one set of second
  derivatives of its flux alone, where the flux here takes 1.4 s. It has four
  constraints: the total length, the bend radius, the distance between coils and
  `speed_variance`. The last is what it has against the directions that the steps here
  follow, and this problem has no such bound: section 18.2 has, at the order 2, a search
  of 93 steps without the bound and of one with it. What the bound does to the count at
  the order 16 was not measured in these runs: it was afterwards, on this problem, and
  is below, under "The case of order 16 with the variance of the speed bounded".
  Holding the start of each coil, which 9e is to do too, takes 4 of some 120 nearly
  level directions away and did not change the count here.
- The time of 9e's refinement is therefore bounded by its iteration limit and by
  nothing else that these runs show, at one evaluation of the second derivatives a step.

**The second derivatives of the constraints, one constraint at a time.** Decided by the
maintainer on 2026-12-11, at pull request 79, after the record above: the change is
made, and its bar is set before it is run. Every decision of a run stays what it was,
and every number agrees within a rounding tolerance that is written here first. If a
decision differs, the work stops there and the difference is reported.

Beyond 32 variables `optimize` now takes the second derivatives of the constraints one
constraint at a time, forward over reverse along 8 directions at once, where it took the
reverse passes of all the constraints at once along 32 directions. Those of the
minimized quantity are taken as they were, and up to 32 variables nothing changes: the
lines that the change touches are not reached.

`validation/optimizer_before_after.py` makes the comparison, with `all` and then `table`
for `derivatives:89c05e2`. Each call of `optimize` is made with the package of
`89c05e2`, which is the library of the record above, and again with the package that is
checked out. Of each of the two it keeps what `optimize` returns and what its
refinement decided.

- The decisions, which must be the same: `converged`, the message, the number of
  iterations, the number of steps of the refinement, the working set at every point
  where the refinement finds one, in their order, and which ends of the ranges of the
  multipliers are `nan` and which are infinite.
- The numbers, as the refinement has them, in the scaled variables of `optimize`. Each
  coordinate of the final point agrees within 1e-9 of the distance between its limits.
  Each multiplier, and each end of a range that is a number, agrees within 1e-9 of the
  larger of the two magnitudes plus 1e-12.

The tolerances were chosen as follows. The two ways give second derivatives that differ
by rounding, at most 8.0e-15 of the largest of their matrix in the record above. The
refinement takes a point as known within 1e-7 of the distance between the limits, and
1e-9 is a hundredth of that: it lets a difference of 1e-14 grow 1e5 times on the way to
the point, and the same on the way to a multiplier. The 1e-12 is for a multiplier that
is itself rounding, which has no digits to agree in. These are a criterion and no bound:
a step along a direction whose curvature is near its own rounding can differ by more,
and a call where it does fails the bar and is reported.

The cases, and what was known of each when the tolerances were written:

| Cases | Variables | What was known |
|---|---|---|
| The twelve batteries that call `optimize`, as they are, with `package:89c05e2` | 2 to 12 | The result: no call has more than 32 variables, so that both packages run the same lines. It is run to show that nothing changes up to 32 variables, and says nothing of the change. |
| The same batteries with every second derivative taken as beyond 32 variables, in both packages | 2 to 12 | Nothing: not run before this was written. |
| `optimizer_coil_size.py` with `3 3 48 12 800 held`, `3 3 48 12 800 free` and `4 5 64 16 3000 held` | 60, 63 and 128 | A consistency check. `refine` alone had been run on the three from SLSQP's end point both ways, in the record above: the same steps and message, the point within 8.0e-14 and the multipliers within 4.2e-13 of themselves. |

For the second row, the line of `optimize` that chooses the mode by the number of
variables is replaced in a copy of each package, so that every second derivative is
taken forward over reverse whatever the number of variables. The package of `89c05e2`
then takes those of the constraints at once and the package checked out one constraint
at a time, and both keep their first derivatives, and with them SLSQP, as they are. It
is the one way the batteries, whose problems are degenerate by design, meet the change
at all. The two batteries of the refinement itself, `curved` and `mixed`, do not call
`optimize`, where the change is, and are not run.

**Result of the comparison.** The bar is met: no decision differs in any call, and every
number is within its tolerance. The tolerances and the comparison were committed with
the change, in `52c5788`, and the comparison was run after that commit, on 2026-12-11,
on macOS on arm64. It took 13 minutes, and the batteries as they are 6 more.

| Cases | Calls | Variables | The same decisions | Numbers within the tolerances | The same in every number | Largest difference of a coordinate | Largest difference of a multiplier or an end, over its tolerance |
|---|---|---|---|---|---|---|---|
| The twelve batteries as they are, `package:89c05e2` | 2,430 | 2 to 12 | | | 2,430 | 0 | 0 |
| The same with every second derivative taken as beyond 32 variables, `derivatives:89c05e2` | 2,430 | 2 to 12 | 2,430 | 2,430 | 2,430 | 0 | 0 |
| `optimizer_coil_size.py 3 3 48 12 800 held` | 1 | 60 | 1 | 1 | 1 | 0 | 0 |
| `optimizer_coil_size.py 3 3 48 12 800 free` | 1 | 63 | 1 | 1 | 1 | 0 | 0 |
| `optimizer_coil_size.py 4 5 64 16 3000 held` | 1 | 128 | 1 | 1 | 0 | 8.0e-14 | 1.2e-5 |

The comparison of the first row keeps less of a call than that of the others: the point,
the multipliers, the number of iterations and the message, which are the same in every
call, 2,289 converged both ways at the same point and 141 converged neither way with the
same message, as in the record of issue 68 above.

In the second row, 2,289 of the calls converge and 141 do not. 574 take at least one
step of the refinement, 2,239 steps in all, the refinement finds 4,049 working sets, 3
calls have an end of a range that is `nan` and 63 an infinite one: each is the same both
ways.

What the batteries show is that the new way hands the refinement the same second
derivatives, and little of what a difference between the two does. A scratch script
compared, bit for bit, the second derivatives of the constraints that the two packages
give at the point where the refinement starts, in each of the 2,430 calls. They are the
same in all but 47: in 34 they differ only in the sign of a zero, and in 13 by at most
1.3e-16 of the largest of their matrix. The problems of the batteries are sums and
products of a few variables. A difference of the size that the coils have, up to
8.0e-15 in the record above, is met only in the runs of the coils and in the two
comparisons that follow.

Of the coils, the run of 60 variables converges after 216 iterations, one of them a
step of the refinement, the run of 63 does not converge, with no step, and the run of
128 converges after 636 iterations, two of them steps of the refinement, with the total
length and the bend radius in the working set at each of its three points. Only the last
has a number that differs. Its two multipliers differ by 4.2e-16 and by 4.2e-13 of
themselves. The absolute term of the tolerance reaches further than the reason given
for it above: it governs every multiplier below 1e-3 in the scaled variables, and would
have passed a difference of 3.5e-8 of the smaller of these two, which is 2.9e-5.

*Two further comparisons, reported only.* They were not among the cases above, and were
made with the scratch scripts of the record of issue 78, after the result.

- At 396 variables with every coefficient free, the refinement was run for 10 minutes
  with the change, from the end point of SLSQP that the four-hour run above started
  from. It reached 17 points, and at each of them it decided as the library had at its
  first 17: the same working set, as many directions of each kind, as many moves tried
  and the same one taken. The steps of the two agree
  within 4.9e-8 of themselves and the minimized quantity within 1.1e-14. An evaluation
  of the second derivatives of the margins took 18.6 s (18.4 to 18.9 s) where the
  library took 90.5 s on average, that of the squared flux 1.6 s, and a turn 34.6 s
  where it took 106 s. The footprint was at most 4.38 GB where it was 14.6 GB, and the
  resident size at most 3.88 GB.
- At 392 variables, in the case with the variance of the speed bounded that follows,
  the refinement was run both ways from the same end point of SLSQP. Both end without a
  step and verify the minimum, at a point that is the same in every number, with
  multipliers that agree within 5.1e-14 of themselves. The refinement took 107.5 s
  with the library as it was, 107.2 s of it the one evaluation, with a footprint of
  14.2 GB, and 21.0 s with the change, 20.6 s of it the evaluation, with 3.13 GB.

**The case of order 16 with the variance of the speed bounded.** Asked by the
maintainer at pull request 79, as part of the estimate of 9e's run that issue 78 asks
for: the two four-hour runs above crawled along directions that 9e bounds. Reported
only, from the scratch scripts of the record above, on 2026-12-11, on the same machine,
with the package of `52c5788`, which has the change. One of the applications that were
open held a core during the run.

The problem is that of the run above with one coefficient of each coil held, 392
variables, with a sixth constraint: `speed_variance` at most 1e-6, the mean over the
four coils of `curve_speed_variance` with their 64 points, which is how
`stellarator_coils` defines it and what 9e's plan bounds. SLSQP was run anew, and the
refinement from its end point, to be stopped after four hours.

| | Without the bound, above | With `speed_variance` at most 1e-6 |
|---|---|---|
| SLSQP | Stopped at its 1,500 iterations, 179.7 s | Ended by itself after 396 iterations, 104.9 s |
| Squared flux at its end | 7.740782e-06 T^2 m^2 | 7.741153e-06 T^2 m^2 |
| `refine` | Not ended after 4 h | Ended after 21.0 s |
| Evaluations of the second derivatives | 137, and more to come | 1 |
| Steps | 137 | 0 |
| Message | None: it was stopped | "the second-order conditions for a local minimum hold" |
| `converged` | | True |
| Footprint, at most | 13.63 GB | 3.13 GB |

The one evaluation took 18.95 s for the six margins and 1.68 s for the squared flux. The
harness makes one more before it, outside the time, to compile: 25.5 s.

`speed_variance` is at its bound at the end: 1.000000000000013e-06. It is in the working
set with the total length and the bend radius, and the three multipliers are
-7.706e-06 T^2 m for the length, 1.022e-07 T^2 m for the bend radius and -5.534e-05 T^2
m^2 for the variance, each with a range that is that one number.

No direction is nearly level there. Along the 389 directions that keep the working set
every curvature of the model is positive, from 4.9e-3 to 47.6, and the step to its
stationary point is 2.4e-9 of the distance between the limits. As the refinement scales
them, 29 curvatures are below 1e-3 of the largest, 4 below 1e-4 and none below 1e-5,
where 119, 111 and 95 were without the bound. The curvature along those directions is
that of the bound itself, which counts in the model with its multiplier: without that
one term, the second derivatives of the same model along the same directions have 47
eigenvalues below zero, down to -7.1e-5, and 101 that are smaller in size than 1e-6 of
the largest.

What this says of 9e's run, and what it does not:

- On this problem, with the bound and the held starts that 9e has, the refinement
  makes one evaluation and verifies the minimum. The whole of `optimize` is then about
  140 s and 3.1 GB: 111 s to the end of SLSQP, and one evaluation of the second
  derivatives with its compilation.
- It does so because the bound holds, with a multiplier. In the recovery of a circle at
  the order 2, in section 18.2, the variance ends 5% inside the bound, nothing holds
  the point along the two level directions, and the minimum is not verified. Which of
  the two 9e's own problem is like was not run: it has its own flux and neither a
  distance to the plasma nor a force among its constraints.
- If the bound does not hold there, the count is again bounded by the iteration limit
  alone, at one evaluation a step.

*Measured a second time.* In the review of the pull request the reviewer of the physics
ran three of these again, on the same machine: the case with the bound, SLSQP and the
refinement, the same refinement with the library as it was, and the ten minutes at 396
variables. Every decision came out the same, and so did every number that the runs
keep: the end point of SLSQP and what `refine` returns are the same in every digit as
above. The ten minutes reached 18 points, each decided as the library had decided it.
The times were 4% to 13% lower than those above: 100.9 s for SLSQP, 19.6 s and 93.7 s
for the two refinements, and 17.4 s for an evaluation of the margins at 396 variables.
The footprints were 3.25, 14.23 and 4.35 GB, within 4% of those above, and the resident
size of the ten minutes was 4.16 GB. The reviewer also took the eigenvalues with and
without the term of the bound from second derivatives of its own, and found the figures
above. The times and the sizes of this record are each one measurement, on a machine
that was not idle.

**The second derivatives of the minimized quantity, 8 variables at a time.** Decided by
the maintainer on 2026-12-11, at pull request 81, after section 19.2, whose `cost` had
measured 18 minutes and 26 GB for one evaluation of the second derivatives of the flux:
beyond 32 variables `optimize` is to take them along fewer variables at once, with the
bar of pull request 79, above. This is issue 82. The bar is written here and committed,
with the change and with the scripts that make the comparison, before any of its cases
is run.

Beyond 32 variables `optimize` now takes the second derivatives of the minimized
quantity forward over reverse along 8 variables at a time, where it took them along 32.
That is the number it has for each constraint since pull request 79, and the library
now has one number for both. Up to 32 variables nothing changes: the lines that the
change touches are not reached. The number is 8 because 8 and 32 are the two that were
measured on the problem of section 19.2. A smaller one would not lower the largest
footprint of the process there by more than 0.2 GB: of the 8.1 GB of the scratch run of
that section, the process had reached 7.9 GB before the first evaluation, in what
`optimize` evaluates at its start.

*Added 2026-12-12, with issue 86, after the runs.* The reason that the paragraph above
gives for the number 8 holds for a process that evaluates the second derivatives of the
flux and nothing else, and not for an expansion of the refinement, which takes those of
the constraints after them. Section 19.2 has the correction, under "The reason given
for the number 8 does not hold for an expansion". The paragraph above is left as it was
written before the runs.

The bar is that of pull request 79, with its tolerances as they are, and one line more
for the problem of section 19.2.

- The decisions, which must be the same: `converged`, the message, the number of
  iterations, the number of steps of the refinement, the working set at every point
  where the refinement finds one, in their order, and which ends of the ranges of the
  multipliers are `nan` and which are infinite.
- The numbers, as the refinement has them, in the scaled variables of `optimize`. Each
  coordinate of the final point agrees within 1e-9 of the distance between its limits.
  Each multiplier, and each end of a range that is a number, agrees within 1e-9 of the
  larger of the two magnitudes plus 1e-12.
- The second derivatives of the flux of section 19.2 at the start of its problem, taken
  both ways. Every entry of the two matrices is a number, and no entry of one differs
  from that of the other by more than 1e-12 of the largest entry.

If a decision differs, or a number is beyond its tolerance, the work stops there and the
difference is reported.

The first two tolerances are kept because the question is the one of pull request 79:
whether second derivatives that differ by rounding change what a run decides. The third
is new. The record of issue 78 took the second derivatives of the constraints along 16
and along 8 directions at once in the place of 32, all the constraints at once and one
at a time, and found that up to a quarter of their numbers change, by at most 8.0e-15
of the largest of their matrix. 1e-12 is 125 times that. The 8.0e-15 is of constraints,
at 63 variables, and no second derivative of a flux has been compared: the flux of
section 19.2 sums ten times the kernels of the flux of that record, and how the
rounding of its second derivatives grows with them is not known. The factor is a margin
and no estimate, and like the other tolerances it is a criterion and no bound. The
comparison is at the start, where the coils are circles: it says nothing of the size of
the difference elsewhere. A matrix that is wrong, with a batch left out or in the place
of another, differs by the size of its entries. The tests hold that this does not
happen at 33, 40 and 41 variables, and this comparison holds it at 395, in the problem
itself. The absolute term of the tolerance of a multiplier reaches further than its
reason, as the result of pull request 79 records. It is kept as it is, and the table of
the comparison now shows what it passes: how many multipliers and ends differ by more
than 1e-9 of themselves, the largest of them, and its difference over itself.

*What the comparison of pull request 79 reaches of this change.* Its `derivatives:`
comparison makes both packages take every second derivative as beyond 32 variables.
That reached the change of pull request 79 in every call that has a constraint. It
reaches this one in few: `jax.lax.map`, with which `optimize` takes the directions a
batch at a time, makes one pass over all of them when they are fewer than a batch (its
source in JAX 0.12.1), so that along 8 at a time and along 32 at a time are the same
computation for a problem of fewer than 8 variables. Of the 2,430 calls of the
batteries, 2,331 have fewer than 8 variables, 16 have 8 and 83 have 9 to 12, counted
from the lines that `package:a6ce0d4` kept of them: the table of the comparison prints
the two last counts. With 8 variables the package checked out takes one batch of 8, in
a loop of one turn, where the other makes one pass over the 8: the same width. With 9
to 12 it takes 8 and then the rest. The 99 are all calls of `optimizer_stress.py
large`, whose minimized quantity is a quadratic form and whose constraints are linear:
none is degenerate by design, and none has second derivatives that change with the
point.

A second comparison, `split:`, is therefore under the bar as well. In the copies of the
two packages it replaces the numbers of variables taken at once by an eighth of them,
besides the line that chooses the mode. The copy of `23b989f` takes the second
derivatives of the minimized quantity along 4 variables at a time, for its 32, and the
copy of the package checked out along 1, for its 8. Both take those of each constraint
along 1, for the 8 of both, so that the constraints are taken the same way in the two
and only the change is compared. With 2 or 3 variables the first copy then takes those
of the minimized quantity in one pass and the second one variable at a time, and with 4
or more the first takes them 4 at a time. These are not the numbers of the library, and
one variable at a time never leaves a rest: the 8 and then the rest of the library are
met by the 83 calls above, by the runs of the coils and by the matrix of section 19.2
alone. A decision that differs there, or a number beyond its tolerance, stops the work
all the same.

The cases, and what was known of each when this was written. The package before the
change is that of `23b989f`, the `main` that the change starts from. Its `optimize` and
its refinement are those of pull request 79 in every line but prose.

| Cases | Variables | What was known |
|---|---|---|
| The twelve batteries that call `optimize`, as they are, with `package:23b989f` | 2 to 12 | The result: no call has more than 32 variables, so that both packages run the same lines. It is run to show that nothing changes up to 32 variables, and says nothing of the change. |
| The same batteries with every second derivative taken as beyond 32 variables, `derivatives:23b989f` | 2 to 12 | The result of the 2,331 calls of fewer than 8 variables: both packages run the same computation. That of the 99 others is expected as well, by reasoning that was not run. Their minimized quantity is a quadratic form: each of its second derivatives is a few products and one sum of the same factors, whichever directions are taken with it, and those of their constraints are zero. The step that pull request 79 made for these constraints, from one pass to 8 and then the rest, was between matrices of zeros and says nothing. This row is a consistency check: it shows that the comparison runs. |
| The same batteries at an eighth, `split:23b989f` | 2 to 12 | Not run. What its problems are was known. In 1,730 of the 2,430 calls the minimized quantity is a quadratic form, and in the 400 of `smooth` a quadratic form and one exponential: by the reasoning of the row above their second derivatives are expected to be the same whatever number is taken at once. Only in the 300 calls of `convex` and `nonconvex` is a second derivative a sum of several exponentials or sines, whose order may change with the batch. The result of pull request 79 says of the batteries that they show little of what a difference does. A pass here is weak evidence, and the count of the calls that are handed the same second derivatives says how weak. |
| `optimizer_coil_size.py` with `3 3 48 12 800 held`, `3 3 48 12 800 free` and `4 5 64 16 3000 held`, after the batteries of `derivatives:23b989f` | 60, 63 and 128 | Nothing of the second derivatives of the squared flux of these coils, which were never taken both ways: the package of `23b989f` takes them in batches of 32 and 28, of 32 and 31, and in four of 32, and the package checked out in batches of 8 with 4, 7 and none left over. What the package of `23b989f` decides is known from the result of pull request 79: one step of the refinement at 60 variables, none at 63, which does not converge, and two at 128. There a change of the second derivatives of the constraints by up to 8.0e-15 of their largest left every decision as it was, left the runs of 60 and 63 the same in every number, and moved the run of 128 by 8.0e-14 in its point and by 4.2e-13 of themselves in its multipliers, four orders inside the tolerances kept here. Whether a change in the flux does as little is what these runs are for. The first stage takes no second derivative and is the same in both packages, and the run of 63 takes no step, so that its numbers can differ only if a decision does. |
| The second derivatives of the flux of section 19.2 at the start of its problem, with `validation/stage_two_optimization.py second_derivatives` and then `second_derivatives 23b989f` | 395 | The scratch script of section 19.2 took them along 8 variables at once three times, and its log, which is not in the repository, says each time that every entry was a number: for the package checked out that half of the line is a consistency check. Those taken along 32 were not kept, and the two were not compared. |

The two batteries of the refinement itself, `curved` and `mixed`, do not call
`optimize`, where the change is, and are not run. What the cases can show follows from
the table: the batteries show that the comparison runs and that nothing changes where
nothing should, and the evidence on the change itself is in the three runs of the coils
and in the two matrices of section 19.2.

*Reported, under no tolerance.* Each line of the two comparisons of the derivatives now
keeps besides, for the two packages: the time of the call, the number of variables at a
time that each was asked for, whether they hand their refinements the same second
derivatives bit for bit, and the largest difference of one over the largest of its
matrix, for the minimized quantity and for the constraints, each over its own matrix.
Both packages take them at the point that the first hands its refinement. For pull
request 79 a scratch script did this for the constraints, after the result.

- A call in which the two packages hand their refinements the same second derivatives
  bit for bit tests that and no more: the two refinements then run on the same numbers,
  and decide the same of necessity. What a difference does is tested in the other calls
  alone, and the table gives their number.
- Both packages take the second derivatives of the constraints with the same lines and
  the same number at a time, in either comparison. They must be the same: that column
  checks the comparison.
- In the three runs of the coils the difference of the second derivatives of the
  squared flux decides nothing. One beyond the 1e-12 of the third line of the bar is
  named with the result.
- `second_derivatives` with a revision also prints how many entries differ and how far
  each matrix is from its transpose.
- The times are those of calls made one after the other, that of the revision first,
  each with its compilations, and six batteries at a time: they are like for like in
  the runs of the coils alone, which follow one another.

*On the problem of section 19.2*, in this order, so that the swapping of the last does
not reach the first:

1. `validation/stage_two_optimization.py cost`, as it is, with the change. Nothing else
   is started on the machine while it runs, and the session that runs it makes no test,
   no check and no edit meanwhile. The load, the swap in use and the busiest processes
   are noted before and after. Expected from the scratch run of section 19.2, and no
   tolerance: 26 to 29 s for an evaluation of the second derivatives of the flux and a
   footprint of about 8 GB, where the library had 1,085 to 1,180 s and 26.1 GB.
2. `second_derivatives`, which evaluates the second derivatives of the flux once with
   the package checked out and keeps them, and then `second_derivatives 23b989f`, which
   does the same with `optimize` of `23b989f` and compares the two under the third line
   of the bar. Each is a process of its own. The second is the one evaluation along 32
   variables at a time that this pull request makes: 18 to 24 minutes and 26 GB, by the
   two records of section 19.2.
3. `optimize` is not run again. The run of section 19.2 stays the record of the library
   as it was, and whether it is made again with more steps of the refinement is for the
   maintainer to say.

*What had been run when this was written.* No second derivative of a battery or of the
flux of section 19.2 had been taken both ways, no battery had been run, and nothing had
been run on the problem of section 19.2. The tests had been run. They take the second
derivatives of two functions of 33 variables along 1, 8, 32, 33 and 64 variables at a
time and hold each within 1e-13 of its closed form, and hold those that `optimize`
builds at 33, 40 and 41 variables within 1e-12 of theirs: a batch left out or in the
place of another was known not to happen there. Five things were run besides, to see
that the scripts work.

- The two packages of each comparison were written, and their texts read.
- A script of three calls of `optimize`, of 2 and of 33 variables, went through the
  record and the table with the package checked out on both sides.
- A test of the scripts makes a call of 2 variables with two copies of the working
  tree, one asked for 4 variables at a time and one for 8, which is one pass in both.
- `second_derivatives` was run with the package checked out alone on a shrunken case of
  59 variables, and its matrix compared with a copy of itself.
- `optimize` of `23b989f` was called on that case with its two stages replaced by
  nothing, to see that it takes the case.

Two readers who ran nothing checked this text against the scripts and the records above
before it was committed. The standing of each row, and what the batteries can and
cannot show, are theirs.

**Result of the comparison at 8 variables at a time.** The bar is met: no decision
differs in any call, every number is within its tolerance, and the two sets of second
derivatives of the flux of section 19.2 are the same in every entry. The bar and the
comparisons were committed with the change, in `8e9df47`, and the comparisons were run
after that commit, on 2026-12-11, on the machine of section 19.2, with macOS 26.6.2 on
arm64, JAX 0.12.1 and SciPy 1.18.1. The batteries as they are took 5 minutes, the
comparison with every second derivative taken as beyond 32 variables 11 with the runs
of the coils, and the one at an eighth 6.

| Cases | Calls | Variables | Calls of 8 variables, and of more | The same decisions | Numbers within the tolerances | The same in every number | Largest difference of a coordinate | Largest difference of a multiplier or an end, over its tolerance | Variables at a time for the minimized quantity, before and after | Handed the same second derivatives bit for bit | Largest difference of a second derivative of the minimized quantity, over the largest of its matrix |
|---|---|---|---|---|---|---|---|---|---|---|---|
| The twelve batteries as they are, `package:23b989f` | 2,430 | 2 to 12 | | | | 2,430 | | | | | |
| The same with every second derivative taken as beyond 32 variables, `derivatives:23b989f` | 2,430 | 2 to 12 | 16 and 83 | 2,430 | 2,430 | 2,430 | 0 | 0 | 32 and 8 | 2,430 | 0 |
| The same at an eighth, `split:23b989f` | 2,430 | 2 to 12 | 16 and 83 | 2,430 | 2,430 | 2,430 | 0 | 0 | 4 and 1 | 2,430 | 0 |
| `optimizer_coil_size.py 3 3 48 12 800 held` | 1 | 60 | | 1 | 1 | 0 | 7.0e-15 | 0 | 32 and 8 | 0 | 1.4e-16 |
| `optimizer_coil_size.py 3 3 48 12 800 free` | 1 | 63 | | 1 | 1 | 1 | 0 | 0 | 32 and 8 | 0 | 1.4e-16 |
| `optimizer_coil_size.py 4 5 64 16 3000 held` | 1 | 128 | | 1 | 1 | 1 | 0 | 0 | 32 and 8 | 1 | 0 |

The rows of the batteries are the sums of the twelve rows that `table` prints. The
comparison of the first row keeps less of a call than that of the others: the point, the
multipliers, the number of iterations and the message, which are the same in every call,
2,289 converged both ways at the same point and 141 converged neither way with the same
message. In no call of any row does a multiplier or an end differ by more than 1e-9 of
itself, so that the absolute term of the tolerance passes nothing here, and the second
derivatives of the constraints differ in no call, as they must not.

*What the batteries show.* That the comparison runs, and that the two ways give the
same numbers on their problems: in every one of the 2,430 calls, under either
comparison, the two packages hand their refinements the same second derivatives bit for
bit. That holds in the 83 calls of more than 8 variables, where the package checked out
takes 8 and then the rest, and in the 300 calls of `convex` and `nonconvex`, whose
second derivatives are sums of several terms. As the bar says, such a call tests that
and no more: the batteries show nothing of what a difference does.

*The coils.* Each run decides as the result of pull request 79 has it: the run of 60
variables converges after 216 iterations, one of them a step of the refinement, the run
of 63 does not converge, after 234 iterations and no step, and the run of 128 converges
after 636 iterations, two of them steps of the refinement, with the total length and the
bend radius in the working set at each of its three points. At 60 and at 63 variables
the two packages hand their refinements second derivatives of the squared flux that
differ, by 1.4e-16 of the largest of their matrix. The run of 60 then ends at a point
that differs by at most 7.0e-15 of the distance between the limits of a coordinate, with
the same multipliers and ranges in every number. The run of 63 takes no step, and is the
same in every number. At 128 variables, four batches of 32 against sixteen of 8, the
second derivatives are the same bit for bit, and so is the run. The two calls of a run,
that of `23b989f` first and each with its compilations, took 23.0 and 19.7 s at 60
variables, 25.7 and 22.5 s at 63, and 104.1 and 103.1 s at 128.

*The flux of section 19.2.* `optimize` of `23b989f` takes its 395 variables in twelve
batches of 32 and one of 11, and the package checked out in forty-nine of 8 and one of
3. Every entry of the two matrices is a number, and none of the 156,025 differs: the two
files that the script keeps are the same in every byte. Each matrix differs from its
transpose by 3.3e-16 of the largest entry, 4.016 m². Section 19.2 has the time and the
memory of the two evaluations.

*What this result is worth.* Where the two ways were compared, they give the same
numbers nearly everywhere: in every call of the batteries, at 128 variables, and at the
start of the problem that the change was made for. They differ in two runs of the coils,
by 1.4e-16, and one of the two takes a step: the evidence of what a difference does is
that one run, in which the point moves by 7.0e-15. Nothing here says that the two ways
give the same numbers at another point of the problem of section 19.2, where the bar of
pull request 79 would then be the test, and `optimize` was not run on it. The reason
that the text above gives for the number 8 did not hold up: section 19.2 has what an
expansion holds with 8, with 4 and with 2.

### 13.7 Issue 84: a point that a bound holds weakly

The run of section 19.2 of 2026-12-11 ended at the optimum of its problem and did not
verify it. Its bound on the variance of the speed holds the point with a positive
multiplier that is not clearly positive, so the refinement releases the bound, finds 41
moves along which its model falls, tries each, and takes none: the flux is higher along
all of them. With the change that follows it verifies the point. The
maintainer had the two routes of issue 84 tested on that problem on 2026-12-12 and
decided on 2026-12-15 for both: the change of the library that this section holds, and
equalities on the parameter of each coil as a second case, in a pull request of its own.
On 2026-12-23 the maintainer moved that second case from a pull request of its own to
issue 123, as one of the large cases that the issue asks for. Nothing of it is committed.

**The rule.** Every move is found and tried as before, and a point that was verified
before is verified as before. Where a point is not, because a move that a release opened
was refused or because there are too many bounds to release in every combination, the
refinement now looks once more at each set of limits and constraints that balances the
gradient there. It takes the quadratic model of the problem to the point `x` where the
model is stationary on that set and meets every constraint of it that has a multiplier.
The result is verified if:

- `x` is within the tolerance of 1e-7 of it;
- no multiplier of an inequality and no pull on a limit is negative at `x`;
- the Lagrangian has no slope at `x` along what the set leaves open: along a direction
  without curvature none beyond rounding, and along one that curves upward none that a
  step of 1e-9 would not take off;
- with the multipliers at `x` as they are it cannot fall, by its slope and its curvature
  together and by more than 64 rounding errors of the value, along any direction that is open
  once every bound is released whose multiplier is not clearly positive. What the constraints
  are off being met at `x`, times their multipliers, counts with the fall. Where rounding
  errors leave the answer open, the point is not verified.

The reason is an identity. For a cost and margins that are quadratic, with `L` the second
derivatives of the Lagrangian,

`cost(y) - cost(x) = sum_i m_i margin_i(y) + sum_j p_j |y_j - x_j| + (y - x) L (y - x) / 2`,

over the constraints with their multipliers `m_i` and the limits that `x` is on with
their pulls `p_j`. Where `y` is feasible no term of the first two sums is negative, and by
the last condition neither is the last, for a `y` that the bounds with a clearly positive
multiplier leave open to first order. No such point is lower than `x`, at any distance, by
more than those rounding errors and what "What this does not cover" says of the margins.
For any other problem the same holds to second order, by Theorem 12.6 of Nocedal and
Wright, whichever of the small multipliers is truly zero. Releasing a bound takes its
multiplier to be zero, and with it the curvature that a curved constraint gives the
Lagrangian: the ways down that the model then has need not be ways down of the problem. A
level direction passes where the errors leave it no larger fall, which "What the rule refuses
without need" has the figures of.

**What a converged result says.** That it passed the test of the refinement: every constraint
holds to within 1e-7 of its scale, and no move is left of those that the test tries. The test
looks for the first- and second-order conditions of a local minimum, for a result that this
rule verifies at the point `x`, and it cannot prove them. It can report a saddle as converged
where a very small coupling hides the curvature, which is issue 101 and "What the change does
not touch" below. And it does not say how near a lower point can be.
[`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) has what
was changed for issue 101 since, and what the test still passes.

From 2026-12-17 to 2026-12-22 this section and the docstring of `optimize` said more: that no
point that meets the limits and constraints within 2e-7 of the point at which the conditions
hold is lower beyond rounding.
Before that the docstring said that a minimum is kept however small the region around it in
which nothing is lower, "down to 1e-7". Both are false, of the library of `main` as of this
one. The third review of the pull request and the maintainer found three problems. Each has a
strict local minimum that `optimize` reports as converged from a start on it, with either
library, and a point close by that meets every limit and constraint and is lower.

- *Past a linear constraint, in many variables.* With `N` = 100, `a` = 10, `G = a**2 + N`,
  the sum `s = a x0 + x1 + ... + xN` with the gradient `g`, and `p = x - s g / G`, the cost
  `m s + x0 s / G - a s**2 / (2 G**2) + 1e-4 p.p / 2` over `s >= 0`, between -1/2 and 1/2, for
  `m = 1.02 * 2e-7 / G`, from `x = 0`. With `x0 = -d` and every other variable `+d` the cost
  is `9.18e-8 d - 1.459475 d**2`, which is lower than at the start from `d` = 6.29e-8 on.
- *Past a linear constraint that is oblique to the variables.* Ten variables and one constraint,
  whose multiplier is 1.02 times twice what a move of 1e-7 changes it by. The point 1.5e-7 away
  in every variable meets the constraint and is lower by 1.19e-15, which is 82 times 64 rounding
  errors of the terms of the cost.
- *Along a constraint that curves.* The cost `m w + (e - m k) s**2 / 2 + s w` over
  `w >= k s**2 / 2`, with `k` = 1e6, `m` = 1e-6 and `e` = 0.1. On the constraint the cost is
  `e s**2 / 2 + k s**3 / 2`, which is lower than at `s = 0` from `s` = -1e-7 on, at -1.5e-7 by
  5.6e-16, 6.2 times 64 rounding errors of its terms.

Three tests of `optimize` hold them, so that no distance is promised again:
`test_converged_does_not_say_how_near_a_lower_point_is_past_a_linear_constraint`, the same
`_past_an_oblique_constraint` and the same `_along_a_curved_constraint`. A bound holds a point
clearly where its multiplier is more than twice what a move of 1e-7 changes it by, as the
refinement measures that. No distance within which nothing is lower follows from it, or from
the other conditions.

**How the rule came to be this one.** On 2026-12-12 a prototype of another rule was
tested, and the maintainer chose it: a refused move was set aside where the model rises
along it first, for more than 4e-7, before it falls. It is unsound, which was found on
2026-12-15, while its bar was being written and before any case of the bar was run. It
says nothing of the directions between the moves that are tried.

- On 900 starts of three variables made by hand, with a cost
  `m v + (v + w)**2 / 2 - c u**2 / 2` and couplings, over the constraint
  `v >= k u**2 / 2`, it turned 210 results, 119 of them at saddles.
  `test_a_saddle_on_a_weakly_held_bound_is_not_verified` holds the case.
- With the further condition that the model with the bound held curves upward, a reader
  who was asked to break it found the cost
  `m v + v**2 / 2 - a v + b v / 100 + 1e-6 (a**2 + b**2) / 2` over
  `v >= 1e6 (a - b)**2 / 2` with `m` = 1e-7, which is lower from 1.01e-7 on, along
  `a = b`. The moves that are tried go along directions in which `b` leads.
  `test_a_point_with_lower_ground_past_a_weakly_held_bound_is_not_verified` holds it.

The batteries and the fuzz had not shown it. They draw gradients of whole numbers, so that
strong and weak couplings to a weakly held constraint almost never meet in one problem.
The maintainer approved the proof above in the place of that rule on 2026-12-15, with the
bar below, in its first form: that no multiplier is negative and that the Lagrangian curves
downward along none of the directions that open. Two gaps between it and what was then
written were closed on the same day, both before any case of the bar was run. Each makes
the rule refuse more.

- A bound may hold a point clearly only as long as another is kept. It has to be released
  with that other. The script of the bar found it, with its own measure of which bounds
  hold a point, on a seed that is in none of the cases.
  `test_a_bound_that_holds_clearly_only_beside_another_is_released_with_it` holds it.
- The identity asks that `x` meet the constraints that have a multiplier. An inequality
  counts as holding a point from within 1e-7, measured by the variable that closes it
  soonest, and where a limit clearly holds that variable the bound may be much further away
  along the others. A third reader found such a point that was verified 1.3e-11 above a
  feasible one, and it is why the conditions are asked at `x` and not at the result.
  `test_a_weak_bound_that_is_not_met_within_tolerance_holds_nothing` holds it.

**What the review found.** The bar below was run once as a whole on 2026-12-15, at
`38d7703`, and every case met it, that of section 19.2 too. On 2026-12-16 a reviewer of
the pull request found a point with a slope that the rule verified. Looking for its like,
on problems of that kind and on problems in which level, weakly held and clearly held
variables all meet, found three more gaps. The reviewer of the corrections found a fifth,
and the search for the like of that one a sixth. None was in the proof. Each was in how its
conditions were asked.

- *A slope that shows only at `x`.* A direction can count as level where the refinement
  ended and have a slope at `x`, up to 1e-7 away. The slope then counted as a move of the
  model, which nothing asked about.
- *A curvature that a small coupling hides.* The refinement scales the open directions
  before it looks at their curvature. Where a level variable has a small coupling `e` to
  another and one of order 1 to a clearly held one, the rounding error that it then counts
  is above any curvature of the other from about `e**2 / 1e-14` on, and above its slope:
  with `e` = 1e-9 the rule verified a saddle with a curvature of -1, where it saw one of
  -1e-4. The refinement has the same gap for the points that it verifies without this rule,
  which is in issue 101.
- *Rounding errors in the open directions.* They carried up to 2e-16 of the variables that
  are clearly held, and what couples those counted as a curvature, which hid another.
- *A bound whose gradient is 1e16 times smaller than another's* was not met at `x`,
  although it has a multiplier there. No result that this made wrong was seen.
- *A curvature that a much larger one hides.* The first correction asked for the curvature
  without the scaling as well. Beside another of 1e14 times its size that does not see it
  either, so that with a small coupling as above both were blind.
- *A slope that a large curvature hides.* The rounding error of a slope grows with the second
  derivatives that it comes from. Beside a stiff variable a slope along a level direction
  counted as rounding from which the cost falls by 7e4 rounding errors of its value.

The fifth ended the corrections one at a time, by the maintainer's decision of 2026-12-16.
The slope and the curvature are now measured along directions that cover all that is open,
with a bound on the error of each measurement, and where the bounds cannot decide the point
is not verified.

A reader was asked to break that measurement while the third run of the bar was begun, and
found errors that it did not count:

- the rounding of the pull on a limit that holds weakly, which may be below zero where the
  number is not: the cost fell by 2e-10 where 6e-14 counts;
- the rounding of a sum over all the variables, which was counted for the free ones alone:
  a fall of 5e-15 beside 100 variables on their limits, where 2e-15 counts;
- how far a direction is off constraints whose gradients nearly depend on one another: up to
  8e-4 beside 60 to 70 equalities with a least singular value of 5e-16 to 7e-15;
- how far a constraint is off being met at `x`, which was taken to follow from the length of
  the last step, and does not for such gradients.

The rule was then put to the same reader again, before the next run. The margins at `x` are
known to their own rounding errors only, and a feasible point can be lower by those times a
multiplier: by 1.5e-8 where a constraint has terms of 1e8. Line 5 of the bar counts that as no
fall, and the rule was made to do so too. The reader then showed what that lets pass: beside a
constraint with terms of 3e8, a saddle whose cost falls by 8e-7 along a direction that has
nothing to do with that constraint
(`test_the_rounding_of_a_margin_hides_no_fall_of_the_cost`). The fall of the Lagrangian is held
to the rounding error of the value alone, therefore, and what the margins leave open is stated
below. The reader also corrected how much larger the share of a direction can be that is off
the constraints.

**Why no direction goes untested.** Let the limits that hold `x` weakly be released, and
let `J` be the gradients, for the variables that are then free, of the equalities and of
the inequalities that clearly hold it. The directions that the release opens are all `d`
with `J d = 0`: the gradient of a weakly held bound is not in `J`, so that it closes none,
and neither does one that counts as dependent on others, which is left out. The
factorization of `J` gives as many orthonormal directions `T` as there are free variables
less gradients in `J`, so that but for rounding every open `d` is a combination `T y` of them.

With `V` the eigenvectors of `T' L T`, the directions `W = T V` are as many again and
orthonormal, as `V` is orthogonal. So every open `d` is also `sum_i c_i w_i`, with the shares
`c_i = w_i d`, and a step along it changes the Lagrangian by
`sum_i c_i (r w_i) + sum_ij c_i c_j (w_i L w_j) / 2`, with `r` its gradient at `x`. Those
products are finitely many and settle every open direction, if the ones of two different `w`
are counted too. The eigenvectors make these zero but for rounding, which the rule does not
rely on: it measures every product, with the most that it can be off.

- The slope, the second derivatives and `J` are each taken to be off by the rounding errors of
  their terms, counted before they cancel and one for each term of a sum. The pull on a
  released limit counts as no slope, and its error as far as it can leave a slope the other
  way.
- Each product is off by the rounding errors of its own terms.
- The directions are off `J d = 0`. The shortest `e_i` with `J (w_i + e_i) = 0` is no longer
  than `J w_i`, as measured and with its error, over the least singular value of `J` less the
  error of `J`. The `w_i + e_i` are exactly open, as many and independent, so that every open
  `d` is a combination of them. As `e_i` is a combination of the rows of `J`, the shares in
  them differ from those above by at most `|e_i| |e| |d| / (1 - |e|**2)`, with `|e|**2` the sum
  of the squares of those lengths, and count with that. What `e_i` can change of each product
  is added to its error. Where the error of `J` is as large as that singular value, or `|e|` is
  1 or more, nothing is bounded, and the point is not verified.

A share is at most the sum of the magnitudes of the components of `w_i`, as a variable can
move by at most 1 between its limits. From the products, their bounds and those shares
follows how far the Lagrangian can fall along any open `d` across the whole range of the
variables: the docstring of `_largest_fall` has the steps. The condition holds if that and
what the margins are off zero at `x`, times their multipliers, are together at most 64 rounding
errors of the terms of the value.
`test_no_combination_of_the_directions_falls_further_than_the_bound` holds the bound for
directions that are no eigenvectors.

That `x` is the stationary point and not beside it is asked of the gradient along the
orthonormal eigenvectors of the second derivatives on what the set leaves open. They span
that, so that a slope along any direction of it has a component along one of them.

What this does not cover. The derivatives that the rule is given are taken to be right to the
rounding errors of the terms that a quadratic function with them has. The margins at `x` are
taken as they are computed: a constraint is where it is to the rounding errors of its own sum
only, and a feasible point can be lower than `x` by those times the multiplier. For a sum of
2,500 terms of order 1 that was seen to be 1e-10, and for two terms of 1e8, 1.5e-8
(`test_the_margins_at_the_point_of_a_proof_are_known_to_their_rounding`). And a direction that
counts as clearly held is closed by its constraint to first order, as in the rest of the
refinement.

**What the rule refuses without need.** The bounds grow with the number of variables, and with
the directions that are level where the second derivatives mix them with the others. The table
has how many of 20 random minima `refine` verifies, each with one weakly held curved bound and
with curvatures of 1e-3 to 10 turned into one another, beside how many the library did before
the change.

| Directions that are exactly level | 5 variables | 8 | 12 | 20 | 35 and 50 |
|---|---|---|---|---|---|
| 0 | 20, before 4 | 20, before 3 | 20, before 0 | 20, before 0 | 20, before 0 |
| 1 | 20, before 5 | 20, before 3 | 19, before 1 | 12, before 0 | 0, before 0 |
| 2 | 15, before 12 | 8, before 3 | 1, before 1 | 0, before 0 | 0, before 0 |
| 5 | | 6, before 6 | 2, before 2 | 0, before 0 | 0, before 0 |

The rule of the second run verified every one, with bounds that were not proven. No point that
the library verified before is lost, as the rule is asked only where it did not. Products in
higher precision would tell more of them. The case of section 19.2 has 395 variables and no
level direction, and the bound there is zero.

And where the pull on a limit is exactly zero the sign of a rounding error decides. A set that
leaves the variable free may then verify the point all the same: of 385 minima on other seeds
1 was lost that way.

**The counterexamples.** Every point that a form of the rule was found to verify wrongly is
a test, with who or what found it.

| Found by | What a form of the rule verified | Test |
|---|---|---|
| 900 starts made by hand | Saddles on a weakly held bound | `test_a_saddle_on_a_weakly_held_bound_is_not_verified` |
| The second reader | A point with lower ground along `a = b`, and a saddle that a second constraint hides | `test_a_point_with_lower_ground_past_a_weakly_held_bound_is_not_verified`, `test_a_saddle_that_a_second_constraint_hides_is_not_verified` |
| The script of the bar, in its rehearsal | A bound that is clear only beside another | `test_a_bound_that_holds_clearly_only_beside_another_is_released_with_it` |
| The third reader | A bound that is not met within the tolerance, and a slope that a move of 1e-7 would cancel | `test_a_weak_bound_that_is_not_met_within_tolerance_holds_nothing`, `test_a_slope_along_a_level_direction_is_not_verified_beside_a_weak_bound` |
| The reviewer of the pull request | A slope that shows only at `x`: four made by hand, and 11 of 1,600 random problems | The test above, and `test_the_counterexamples_of_the_searches_are_not_verified`, `level-` |
| The searches after it | A saddle and a slope that a small coupling hides, a bound that is not met for its unit | `test_a_proof_sees_every_curvature_and_slope_beside_a_weak_bound`, `test_a_bound_is_met_at_the_point_of_a_proof_whatever_its_unit` |
| The same, at random | 25 problems of `sloped` and `tangled`, and 24 of three generators that are not in the repository, one of them by the reviewer of the corrections | `test_the_counterexamples_of_the_families_are_not_verified`, `test_the_counterexamples_of_the_searches_are_not_verified` |
| The reviewer of the corrections | Saddles that a much stiffer variable hides as well, to which two stiffer ones are added, and a fall along a constraint that is tilted by 1.4e-14 | `test_a_proof_sees_every_curvature_and_slope_beside_a_weak_bound`, `test_a_fall_along_a_constraint_that_is_hardly_tilted_is_seen` |
| The reader beside the third run | A pull that is below zero by rounding, sums over 50 and 100 variables on their limits, and equalities that nearly depend on one another, met and not met | `test_the_counterexamples_of_the_searches_are_not_verified`, `pull-`, `test_what_rounding_loses_over_many_held_variables_counts`, `test_equalities_that_nearly_depend_on_one_another_prove_nothing` |
| The same, asked again | A saddle beside a constraint with large terms, the share of a tilted direction, and margins whose rounding errors count for more than those of the value, which is the stated limit | `test_the_rounding_of_a_margin_hides_no_fall_of_the_cost`, `test_the_share_of_a_direction_that_is_off_the_constraints_is_larger`, `test_the_margins_at_the_point_of_a_proof_are_known_to_their_rounding` |
| The script of the bar, in its fourth run | A point right in its place and its cost, with a limit that holds it the wrong way | `test_a_point_is_verified_by_nothing_that_holds_it_the_wrong_way` |
| The readers and the searches, of the library without this rule | The saddles of issue 101, put to the rule | `test_the_rule_refuses_the_saddles_of_issue_101` |

Those that come from random problems are all where the Lagrangian of the proof falls by more
than 64 rounding errors of the value along what is open, in 40-digit arithmetic. The tests ask
that in rational arithmetic, by the functions of the script of the bar. Of the last reader's
nine sets of equalities two are kept, as each is 60 by 61 numbers or more. The others come of
the same generator.

**The amendment of the bar.** The second run of the bar was made on 2026-12-16 at `9b9d366`,
with the first four of those gaps closed. It ended in its first case. Of 1,461 results that
turned, 1 failed a line: for seed 16300, start 0, of `weak`, the search of the judge found
nothing as low as the point that it starts from, within 3e-5 and with sixteen times the
starts and points, which line 5 counts as a failure. By hand the result is right. In rational
arithmetic its Lagrangian curves upward along every direction and nothing but linear
constraints holds it clearly, so that by the identity above no feasible point is lower at any
distance, by more than 4e-19. The search fails from three other seeds of its own as well. Why
it does not come back to the point was not found.

On that failure the maintainer amended the bar on 2026-12-16, before anything else of it was
run. Where a search has failed and no search has found a lower point, the script tries to
prove in rational arithmetic what was proven by hand, and the result passes, listed apart, if
it succeeds. If not it fails as before. The proof was tried on results with lower ground,
which it has to refuse, as well as on that one:
`test_the_exact_proof_refuses_a_minimum_that_has_lower_ground_anywhere` goes down to a fall of
1e-12, and `test_the_exact_proof_refuses_the_results_with_a_lower_point_further_out` has those
of the first run. Nothing else of the bar was changed.

The third run was begun on 2026-12-16 at `b98ad76`, with the rule corrected, the bar amended and
everything from its first case. It was stopped by hand after nine minutes, in that case and with
no result of it seen, when the reader above had broken the rule. The same reader found that the
exact proof called a point feasible that was so but for rounding. It now asks for one that meets
the inequalities without rounding
(`test_the_exact_proof_is_not_content_with_a_point_that_is_feasible_but_for_rounding`), and an
equality to four rounding errors of its terms, as no floating-point numbers may meet it. The
whole of the bar was then run again from its first case.

The fourth run, on 2026-12-16 at `8972797`, ended in that case too. Of 1,461 results that
turned, 5 failed line 3, all of seed 22589 of `weak`, and the rule was at fault. A change of
that morning had let a negative pull on a limit count by how far the cost can fall for it, so
as not to refuse minima for the sign of a rounding error. There a limit held a variable that
the cost pulls off it by 1.6e-8, for a fall of 3.3e-17. The point is right, and its minimum is
2e-9 away, but the multiplier was that of the wrong set, off by 2e-5 of itself. The condition
on the sign of a pull is back as the maintainer had approved it, and the bar is as it was
(`test_a_point_is_verified_by_nothing_that_holds_it_the_wrong_way`). The searches before that
run had asked only for how far the cost falls, and the rehearsal drew no such problem. Line 3
is since also asked of every result that a proof verifies on many more seeds that are in none
of the cases, below. The same result, seed 16300, was proven in exact arithmetic in that run.
The whole of the bar was then run once more from its first case.

The fifth run, on 2026-12-16 at `c98e174`, met that case, with 1,461 results turned and none
that fails, and ended in the next. Of 967 results of `sloped` that turned, 1 failed line 5, seed
112, start 0. By hand the result is right, and the script was at fault. In rational arithmetic
the problem falls into two, of which each is at its least at the result over everything that is
feasible. Both margins are zero there, but the second is computed as -1e-17, so that the judge
took the result for infeasible and began from a point 6.5e-7 away that is 2.1e-13 higher. What
it then found lower is the way back: nothing that it found is lower than the result by more
than 2e-18. The bar has such a result judged once more with the constraint moved to it, so that
it meets them all, and the script did not do so: its bound of 0.51 does not change by 1e-17. It
moves an inequality by two rounding errors of its terms more since
(`test_a_constraint_that_is_violated_by_rounding_alone_is_moved_to_the_point`).

**The second amendment of the bar.** On 2026-12-16, after the fifth run, the maintainer amended
line 3. It was not for a result of the bar. Before the fifth run lines 3 and 4 had been asked of
every result that a proof verifies on 69,000 problems in none of the cases. Of 24,977 results 13
failed line 3, from four problems, and the judge finds nothing lower within 1e-4 of any of them.
The forms of the rule of the first two runs fail on the same. All 13 were false alarms of the
script. It took what holds the point at the result and not at the point `x` of the proof, up to
1e-7 away, and counted a limit that pulls with nothing as holding it. The multipliers that it
then measured, to tell which bounds hold clearly, are not those of the proof. The script now
uses the proof's own definition: what holds the point is taken at `x`, and a limit that pulls
with no more than 64 rounding errors there holds nothing
(`test_the_script_does_not_flag_results_that_are_right`).

The maintainer asked for it to be shown, before the next run, that the script still flags every
result known to be wrong, and for that to be a test. The amendment lost none. But the script had
never flagged them all: of the 80 wrong results of the rule of the first run it missed 23, and
all 20 of the second. Their cost falls along a slope, or along a small coupling, and line 3 asked
for the curvature alone. What was asked could therefore only be shown with one more condition in
line 3. It is the one that the rule has had since the maintainer's decision on its curvature
tests: the slope and the curvature of the Lagrangian together let it fall by no more than 64
rounding errors of the cost along what is open. The script works it out in rational arithmetic,
by another way than the rule does, and it can only make a result fail that passed. Its first
form gave 24 false alarms on the 10,000 problems of `tangled` among those 69,000: it let a
variable whose curvature is a rounding error move much further than 1. On all 24 the largest
fall that a search reaches is below what the rule allows. The bound was made tighter before it
was used for a run.
`test_the_script_flags_every_result_that_is_known_to_be_wrong` holds 132 of them: those 100, the
9 of the fourth run's rule with a limit that pulls the wrong way, on seed 22589 and two more
that a scan found, and 23 with which reviewers and readers broke the first three rules. Without
the new part 52 of the 132 pass.

**The third amendment of the bar.** The maintainer had also asked that every seeded case be
rehearsed at its full size, on seeds in none of the cases, before the next run. Two rehearsals
on 2026-12-16, the second of `weak`, `coupled`, `sloped` and `tangled` alone, gave 6 failures of
the bar among 9,033 results that turned. By hand every one of the results is right.

- Two, of `weak`, failed line 3 by a fault of the script. It compared what the multipliers leave
  of the gradient variable by variable, without what a step of 1e-9 changes them by. What was
  left lies along a direction with the curvature 2.3, and a step of 2e-11 takes it off. That
  allowance is for the variables off their limits alone since: on a limit nothing but rounding
  may turn the sign of the pull. The test of the known-wrong results had shown that a first form
  of the correction let the wrong sign of the fourth run pass.
- Two, of `shared`, failed line 4, as one of the scan above had. The multipliers were compared
  with those of least squares at the result and not at `x`, up to 1e-7 away. At `x` they agree
  within 1e-12 for all three.
- Two, of `tangled`, seeds 3000745 and 4001408, failed line 6. Along the kept constraints the
  cost of the first rises up to 5e-7 and then falls as the cube of the distance, by 5.4e-14
  within 1e-5. That of the second rises by 1e-13 and falls to another minimum 3e-5 away, which is
  8e-14 lower. Neither is a saddle, and the noise of the judge hid it.

On the same day the maintainer amended the bar for them. Line 4 compares at `x`, as line 3
does. And so as to stop amending it seed by seed: lines 5 and 6 ask whether lower ground exists,
and there an exact proof that none exists beyond rounding within the radius of the line settles
any result that the search cannot. Lines 3 and 4 check the multipliers that the library returns,
and keep their own checks. What a proof settled is listed apart. It never explains away a lower
point that the search found.

The proof is that of `validation/optimizer_exact_bound.py`. It is the identity above, which holds
for any multipliers that are not negative for an inequality and not for those of the result
alone. A search in floating-point numbers finds those that give the highest bound for a box of
steps, and the bound is then worked out in rational arithmetic, so that a poor search can only
make the proof fail. Where no multipliers do for the whole box it is cut in two, up to 60 times.
Beside a saddle the cost falls as the square of the distance. In line 6 a result is therefore no
saddle if it is proven that nothing within the radius before the first fall is lower by what that
fall would be there as a square, after eight times the noise of the judge is taken off it. For
the first of the two results it is proven in one box and for the second in 23. Four tests hold
this: `test_no_feasible_step_is_lower_than_the_bound_of_any_multipliers`,
`test_the_exact_bound_within_a_radius_tells_where_lower_ground_begins`,
`test_a_saddle_along_a_curved_constraint_still_fails`, of a saddle that the search alone cannot
tell from such a fall, and
`test_a_proof_settles_a_failed_search_and_explains_no_lower_point_away`.

**The fourth amendment of the bar.** The sixth run, on 2026-12-17 at `f164fcc`, met its first
two cases: 1,461 results of `weak 12000 24000` and 967 of `sloped 0 300` turned, and none failed.
It ended in the third. Of 605 results of `tangled 0 1500` that turned, 1 failed line 5, seed 38,
start 2, and here the judge was right. The problem has three variables and one curved constraint
with the multiplier 4.63e-8, which is 2.11 times what a move of 1e-7 changes it by. Past that
constraint the cost is lower from 2.1e-7 on, by 5.8e-15 at 3e-7. It is proven in rational
arithmetic that nothing is lower within 2.2e-7 by as much as counts as a fall. From two other
starts of the same problem the
library of `7527048` verifies the same point, with the same lower ground, which the bar does
not judge as those results do not turn.

The rule and line 5 were then taken to hold two distances. The rule counts a bound as clearly
holding a point where its multiplier is more than twice what a move of 1e-7 changes it by, which
was read as a distance of 2e-7, and line 5 asked that nothing be lower within the first radius
of the judge, 3e-7. On 2026-12-17 the maintainer amended the bar, as one definition and not as
an exception. It was then stated, above and in the docstring of `optimize`, that no point that
meets the limits and constraints within 2e-7 of the point at which the conditions hold is lower
beyond rounding, and line 5 tested exactly that, by the exact proof where the lower point was
only past a bound that clearly holds the result. Results that passed that way were listed apart.
The rule was kept as approved. That definition was taken back on 2026-12-22, with the fifth
amendment below, and the tests that held it were rewritten. The maintainer also had every case
of the next run made to its end, with all failures reported together, and nothing go forward
unless every case passes, which stands.

A third rehearsal, with those amendments, gave 1 failure among 4,442 results that turned, seed
5000227, start 2, of `sloped`. The error below ended its case of `shared`, which is not counted.
The result is right, and the script was at fault once more. The judge began
from a point 4e-7 away that is 8e-14 higher than the point of the proof, and found the way back.
The point of the proof meets every constraint and is 7e-9 from the result, and line 5 measures
from the lowest exactly feasible point within 1e-7. The judge is given that point since, and
what it finds still counts where it is lower
(`test_the_judge_measures_from_the_feasible_point_that_is_at_hand`).

Six problems of the 200,000 of `shared` in the rehearsals, 40,000 from each of the seeds
3,000,000, 5,000,000, 6,000,000, 7,000,000 and 8,000,000 on, made `refine` raise an error of
SciPy, on `main` as well: seeds 3002787, 5012781, 6013035, 6014534, 6021825 and 7002108, each
from one of its six starts. It is issue 109, and the problems were left out.

**What the third review found, and the fifth amendment of the bar.** The review of the commits
from `9b9d366` to `a59c43f`, on 2026-12-22, had three findings, and each was reproduced.

- *The statement of 2026-12-17 is false*, as said above under "What a converged result says".
  Line 5 tested it. The reviewer's problem with a curved constraint, set beside a bound that
  holds weakly so that its result turns, met every condition of line 3 and had a lower point
  1.5e-7 away along the constraint that clearly holds it: line 5 failed a result that is a
  strict local minimum. On 2026-12-22 the maintainer had the statement taken back, every such
  distance removed from `optimize`, from `OptimizationResult` and from this section, and line 5
  amended. The first radius of the judge is judged as every other: a lower point within it
  passes only past a bound that clearly holds the result, or along a curved constraint among
  those kept where the result is shown to be no saddle, and never along what holds the result
  where none of that is curved. Each result with a lower point within the first radius is
  listed apart, with the largest radius of 2e-7, 1e-7, 5e-8, 2e-8 and 1e-8 within which it is
  proven in rational arithmetic that no feasible point is lower by as much as counts as a fall,
  or with "none down to 1e-8". The list is of every such result, whether line 5 as it was
  would have passed it or not. The reason is that no distance follows from the
  conditions of the rule, so that a bar which asks for one fails results that are right. The
  rule is not changed by it. With what counts as a fall allowed, a proof within so small a
  radius `r` does not exclude a shallow saddle, beside which the cost falls by a curvature times
  `r**2 / 2`. That is for line 3, which bounds the fall of the Lagrangian along what is open in
  rational arithmetic, and for line 6, which looks along what holds the result as far as 1e-4.
  The tests are
  `test_a_lower_point_within_the_first_radius_past_a_hold_is_listed_with_a_proven_radius`,
  `test_a_lower_point_within_the_first_radius_is_listed_where_no_radius_is_proven`,
  `test_a_proven_radius_is_about_the_feasible_point_beside_the_result`,
  `test_a_lower_point_along_what_holds_the_result_is_none_past_it`,
  `test_a_minimum_with_lower_ground_along_the_curved_constraint_that_holds_it_passes`, which is
  the reviewer's problem, and
  `test_the_result_at_which_the_sixth_run_ended_is_listed_with_its_radius`.
- *The errors of the first derivatives at `x` were counted from their terms after the move to
  `x`*, which the move may cancel. Where a variable has a smaller magnitude than the move, as
  one that the problem counts from the middle of its limits, the error was then too small. The
  reviewer's problem has a level variable with a slope of 4e-26 that rounding loses at the
  given point. In rational arithmetic its Lagrangian falls by 2e-26 as far as the limit, 14
  times what counts as none, and the rule verified the point. The errors are now those of the
  terms before the move: the first derivatives at the given point, and the second derivatives
  times the magnitudes of the variables there and times the move. No error is smaller than it
  was, so that the rule only refuses more.
  `test_the_errors_of_a_slope_count_the_terms_that_the_move_to_the_point_cancels` holds it. On
  the second derivatives of the problem of section 19.2 that were kept on 2026-12-12 the rule
  verifies the point as before, with the same multipliers. There `x` is 3.5e-12 from the point,
  the errors of the slopes add up to 1.631124e-11 with either count, and the largest fall that
  they leave is 9.5e-20, where 5.0e-13 counts as none.
- *An assertion of a test compared an empty part of an array* with zero. It now asks which
  variables are open.

Two sentences were corrected with it. Of seed 38 this section said that nothing is lower within
2.2e-7, where the proof is of nothing lower by as much as counts as a fall. And the point `x` of
a proof may itself be past a limit, by less than the tolerance: by 2.7e-11 at seed 240, start 4,
of `tangled`.

**What the fourth review found.** The review of `895a140`, on 2026-12-22 and before any case
was run with the fifth amendment, found no fault in what that commit computes. It found
sentences that say too much, and faults of the amended line 5 as it was first written, which
asked for a radius and failed a result without one.

- *The sentence that had taken the place of the statement of 2026-12-17* said that at a point
  within 1e-7 of the result the first- and second-order conditions for a local minimum hold,
  within the tolerances of the notes. It is false of the results of issue 101, with the library
  of `main` as well. Between -1/2 and 1/2, `-b**2 / 2 + 1e-18 a b + q**2 / 2` is converged at
  the middle, where the curvature along `b` is -1, and `9e-8 z + q + z q` over `q >= 0` is
  converged from the middle with the slope 9e-8 left along `z`. The maintainer had the claim
  taken out the same day. A converged result says that the test passed, as it is put above. The
  notes of `optimize` then said that the test can report a saddle as converged where a very
  small coupling hides the curvature, with the first example of issue 101, and a test held
  that it did. The message of such a result still said that the second-order conditions hold.
  It was not changed with that rule, since line 1 of its bar compares it, and its docstring
  said that it is the verdict of the test. The change for issue 101 leaves that saddle and
  corrects the message:
  [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) has both.
- *"A minimum is kept however small the region around it in which nothing is lower"* read as a
  promise once its distance was gone. From `x = 0` the cost `m x - x**2 / 2` between 0 and 1 is
  left for `x = 1` with `m` from 1e-9 to 1.9e-7. The sentence is taken out of the notes and of
  this section.
- *Line 5 failed a result for want of a radius.* The reviewer's problem with a curved
  constraint, with `k` = 2e8 and the minimum at 0.001, has a strict local minimum whose result
  turns and meets every condition of line 3. A point 1e-8 away along the constraint that clearly
  holds it is lower by 4.7 times what counts, no radius down to 1e-8 is proven, and the line
  failed it. That is the fault of the fourth amendment once more, a distance that the rule does
  not have. The maintainer had the failure taken out: the radius is listed where one is proven,
  and "none down to 1e-8" otherwise. If line 5 lists more than ten results of the next run
  apart, the maintainer sees the list before the pull request is opened.
- *The list did not tell which results pass only because of the amendment.* A lower point of
  the kept problem within the first radius failed line 5 as it was, whatever was proven, and
  was listed like one that had passed. The script was made to say of each result which it is,
  which the fifth review found wrong on another path, and the distinction was then taken out.
- *Where the search of the kept problem had failed and the whole problem had nothing lower*, the
  new part of the script looked at the failed search all the same. The fifth review found what
  lay behind it, which is told below.
- *The note on the point of a proof* that came with the third review had the limit wrong. At
  seed 240, start 4, of `tangled` the set that verifies the result leaves the limit of one
  variable out, and `x` is 2.7e-11 past that limit. The fifth review found an inequality that
  the set leaves out violated at `x` as well, by 1.5e-7 at seed 12018, start 3, of `weak`. The
  note is taken out: the notes say that `x` meets every constraint of the set that has a
  multiplier, and no more.

**What the fifth review found.** The review of `42013c5` found no fault in the library, which
that commit changes in its docstrings alone. It found three faults in the script of the bar,
and sentences that said too much.
The maintainer decided the first three on 2026-12-22.

- *The labels of the list.* Where the search of the kept problem had failed and a proof settled
  it, the list said that the result had passed line 5 before the amendment, and the script of
  then failed it. The distinction is taken out: a result with a lower point within the first
  radius has one label, with its radius or "none down to 1e-8".
- *A lower point that is none, of a result that violates a constraint.* Seed 112, start 0, of
  `sloped` violates a constraint by 1e-17, and no feasible point is at hand beside it. The judge
  begins 6.5e-7 away and finds its way back, as a fall of 1.2e-13 within 3e-7. Before the fifth
  amendment that failed the first judging, and the result was judged again with the constraints
  moved to it, where nothing is lower. With the amendment the first judging passed, and listed
  a lower point that is not there. A result that violates a constraint is now judged again also
  where the first judging finds a lower point within any radius and no feasible point is at
  hand. A result that passes with a feasible point at hand is not judged again, since a fall
  that is real may be smaller on the moved problem and drop from the list.
  `test_a_result_that_violates_a_constraint_is_judged_again_where_the_first_judging_may_mislead`
  holds it.
- *A lower point that the search of the kept problem found was dropped* where that search had
  failed within another radius and the whole problem had nothing lower, in the script as it was
  at `a59c43f` too. By lines 5 and 6 a lower point of the kept problem fails the result where
  nothing kept is curved. It now counts, and wherever either problem has a lower point a proof
  has first to settle every radius at which the search of the kept problem failed, or the
  result fails. Line 5 says so.
  `test_a_failed_search_of_the_kept_problem_is_settled_where_it_found_a_lower_point` holds it.
- *One test goes over 93,312 paths of the judging.* They are three radii, at each of which
  either search finds nothing lower, a lower point or fails, a kept constraint that is curved
  or not, a Lagrangian that curves upward or not, and five proofs that succeed or not, each
  with one answer for every radius that it is asked of. The test has lines 5 and 6 written out
  apart from the script, and the script says of each of these paths what they say
  (`test_the_93312_paths_of_the_judging_give_what_lines_5_and_6_say`). A fall that is steeper than
  the square of the distance, the second judging and a proof that settles one failed radius and
  not another are in tests of their own.
- *Sentences.* "The list below says what it cannot tell" promised a list that is complete, and a
  slope of 9e-8 that is left along a variable off its limits is in no item of it. The promise is
  taken out. So is the note on the point of a proof, as said above. The sentence on a basin
  narrower than the first radius, in the docstring of the judge and in section 13.1, had lost
  "and wider than 1e-7", without which it is false, since the judge measures from the lowest
  point within 1e-7. That sentence is taken out by the sixth review, which found it false of a
  basin between 2.8e-7 and 3e-7 wide. And five passages in docstrings of the refinement said
  that a point is shown to be a minimum, or that the conditions hold, where the test passes.

**The tests on Linux, and the other starts of a proof.** On 2026-12-22 the whole suite was run
on Linux at `a59c43f`, and the three files of tests of the optimizer at `7c622dc`, where sums
are rounded otherwise than on the machine of the bar. Three tests of this section failed there and nowhere else, each through its own
arithmetic and none through a fault of the rule. A product that cancels to zero on the machine
of the bar leaves its rounding error there, which the test of the count now allows for. The refinement of seed 401,
start 0, of `coupled` ends at another point, and the six results of that test are now kept as
the machine of the bar gave them. And the proof for seed 4001408, start 2, of `tangled` within
1.02e-5, which takes 23 boxes on the machine of the bar, is not found there: the test now asks
for it within 3.2e-6, where the first box does.

The last of these is a fact about the bar and not only about a test: whether a proof is found
depends on the machine. The maintainer tried that proof on Linux from 20 random starts of the
search for its multipliers, of which 7 found it and the one of the script did not, and found in
a few tries that 200 boxes in the place of 60, and more places to begin each box from, did not
help. On
2026-12-22 the maintainer therefore had the script look from up to ten other starts for the two
proofs that a result can fail without: that nothing is lower within a radius at which a search
failed, and that a fall along a curved constraint is none of a saddle. The first start is the
one that every run before had. The radius that line 5 lists for a lower point within the first
radius fails no result, and is looked for from the first start alone. A proof is worked out in
rational arithmetic whatever the start, so that this passes no result that is wrong. A result
that failed for want of such a proof alone can pass by it. Four tests hold it:
`test_a_proof_is_looked_for_from_other_starts_where_the_first_finds_none`,
`test_a_proof_is_looked_for_from_the_first_start_alone_unless_others_are_asked_for`,
`test_each_start_of_a_proof_draws_the_places_of_its_search_from_its_own_seed` and
`test_the_other_starts_are_for_the_two_proofs_that_a_result_can_fail_without`.

The whole bar is run again from its first case with this amendment, every case to its end,
after a rehearsal of every seeded case at its full size on other seeds.

On 2026-12-23 the whole suite was run at `0c73c4c` by the five test jobs of the pull request,
on Linux runners of GitHub, beside the eighth run of the bar. On four of them the two cases of
`test_the_exact_bound_within_a_radius_tells_where_lower_ground_begins` that begin from seed
4001408, start 2, of `tangled` failed, and nothing else did. The refinement ended there after
nine steps at another point, which it did not verify, where on the machine of the bar it
verifies the point that it reaches in three. The two results of that test are now kept as the
machine of the bar gave them, as the six of `coupled` above are. The results that turn in a
run of the bar are those of its machine: on another the refinement can end at another point,
as seed 401 of `coupled` and this one show.

**The rehearsal before the eighth run, and the amendment of 2026-12-23.** Every seeded case
was rehearsed at its full size on seeds from 8,000,000 on, from 21:10 on 2026-12-22 to 00:25, at
`7c622dc`: the library of the eighth run, and its script but for the other starts of a proof.
Every case was made to its end.

| Cases | Results that turned | What the script found |
|---|---|---|
| `weak 8000000 8012000` | 1,498 of 72,000 | Nothing lower within 1e-4 of 1,496, for 8 of them on the problem with the constraints moved to the result. For 1 a lower point along a curved constraint that is no saddle. Seed 8008992, start 4, failed, and is settled below. |
| `sloped 8000000 8000300` | 894 of 1,800 | Nothing lower within 1e-4 of any. |
| `tangled 8000000 8001500` | 630 of 9,000 | Nothing lower within 1e-4 of 597. For 30 a lower point only past a bound that clearly holds the result, and for 3 one along a curved constraint that is no saddle. |
| `coupled 8000000 8002000` | 1,483 of 12,000 | Nothing lower within 1e-4 of 1,471. For 3 a lower point only past a bound that clearly holds the result, and for 9 one along a curved constraint that is no saddle, for 1 of them on the problem with the constraints moved to the result. |
| `shared 8000000 8040000` | 15 of 240,000 | Nothing lower within 1e-4. |
| `curved 8000000 8003000`, `mixed 8000000 8003000` | 0 of 36,000 | |

Of 4,520 results that turned, 1 failed. No result was settled by a proof, so that the other
starts of a proof would have changed nothing here, and no result that passed has a lower point
within the first radius: the list of line 5 is empty. Four results of `weak`, of seed 8010387,
are within 1e-7 of a nice point that is a saddle by the numbers drawn, and nothing is lower
within 1e-4 of them.

The result that failed is right. It was worked in rational arithmetic three times: by
whoever ran the rehearsal, by a reader who was given the problem and one of the points that the
judge found, and none of the scripts of that working, and once more, separately, for the
maintainer. The three agree.

- *Seed 8008992, start 4, of `weak`.* Four variables and one curved inequality. The result is
  the start, which is 1.1e-7 from the nice point along variable 1 and has the other three
  variables on their lower limits. Its cost is exactly zero, as is that of every point with
  those three at zero, and it violates the constraint by 2.0e-10, within the tolerance.
- The cost falls along variable 0 with the slope 2.7e-8, and the constraint stops that: its
  margin falls by as much as variable 0 rises. Along variable 1 the margin is a parabola with
  its top at the nice point, where it is 6.8e-13. That is the room of the constraint at the
  most, with the last two variables on their limits, to which slopes of 1 hold them.
- The least cost of a feasible point is -1.8407e-20, at the nice point with variable 0 raised
  to 6.8e-13: the multiplier of the constraint there, 2.70e-8, times that room. It is the least
  over every feasible point between the limits and not only within 1e-4, by the identity of
  `is_proven` with that multiplier: the least value of its Lagrangian between the limits is
  that cost. The rule gave the constraint no multiplier: its point `x` is where the cost is
  least along variable 0 without the constraint, 2.7e-8 past it.
- One rounding error of the terms of the margin, which sum to 36,449 in magnitude, is 8.1e-12.
  At the multiplier that buys 2.2e-19, twelve times the 1.84e-20 by which a feasible point can
  be lower than the result.
- The points that the judge found lower have costs of -4.5e-20 to -4.9e-20, below the least
  cost of a feasible point. Their margins are not negative as computed, and are negative
  without rounding, by 1e-12 to 4e-12. The falls that failed the result are between such points: 1.8e-23 to 3.9e-23 on
  the problem, and up to 2.3e-20 on the problem with the constraint moved to the result.
- On that second problem the constraint is moved by 2.2e-10 and the result meets it. The least
  cost of a feasible point is then 5.88e-18 below the result, about the multiplier times the
  move, and all but 5.5e-20 of that is within 1e-7 of the result, from where the judge measures.

These figures are from scratch scripts that are not in the repository.

*A limit of the judge.* The judge takes a point for feasible where its margins as computed are
not negative. The rounding of a margin then leaves room that the constraint does not have, and
a cost with a slope against the constraint is lower in it, by the room times the multiplier of
the constraint. The script counts that with the noise of the cost, at eight rounding errors of
the terms of each margin times the multiplier that the proof gives its constraint (line 5). A
proof may leave out a constraint that holds the minimum with a small multiplier, and nothing is
then counted for it. Where the cost has next to no noise of its own, as at a point where every
term of it is zero, the judge then reports a fall that is none. The seventh run met the bar on
its own cases with this in the script.

On 2026-12-23 the maintainer decided that the result is right, and that the rule and the judge
stay as they are for this pull request: the script is not changed for it. The weakness of the
judge is added to issue 101 and is to be corrected there, with a review of its own, before the
first rehearsal of that issue. And the bar is amended for a result that fails, before the eighth
run, which is the amendment of 2026-12-23: it is worked in exact arithmetic twice, by whoever runs the bar and by a reader who has
none of the scripts of the first working. If both show that no feasible point within 1e-4 is
lower than the result by more than the rounding of its constraints can buy at their multipliers,
the result counts as meeting the bar, and is listed by name with the calculation. Otherwise it
stays a failure and goes to the maintainer. A case that has such a result is not run again.
Seed 8008992, start 4, of `weak` is settled so, and the rehearsal counts as clean.

*The correction of 2026-12-24, with issue 101.* The script now counts the rounding of the margin
of every inequality that a move of 1e-7 reaches from the point of the proof, whether the proof
gives it a multiplier or not, at the size of that multiplier plus what such a move changes it
by where all of those inequalities hold together (`largest_multipliers`): within 1e-7 of that
point the constraint may hold the minimum. The maintainer decided on 2026-12-24 that this
counts for every such inequality, and not only for one that the proof leaves out. For seed
8008992, start 4, of `weak` such a move changes the multiplier by up to 4.0e-7, so that a fall
counts from 2.1e-16 on, and the judge finds nothing lower within 1e-4 of the result. Line 5 of
the bar below says "times their multipliers" of what is added to the noise, which is the script
as the runs of this section had it. They are not made again for the correction, and the bar of
issue 101 is the first that is judged with it.

The noise is never smaller than it was, and a result can be judged otherwise by it either way.
A fall that counted may count no more, and a search that had failed may count as one that
found the point it started from. And a fall along a curved constraint that was shown to be
steeper than the square of the distance may be shown so no more, so that a result which was
listed as no saddle fails.

*A limit of the correction, found by its review.* What a move changes the multipliers by comes
from the pseudo-inverse of the gradients of everything that the move reaches, along the
variables off their limits, and has no bound. Where two of those gradients all but coincide, or
one all but vanishes, the noise is large enough to hide a fall that is real. The reviewer's
case has the cost `x0**2 / 2 + x1**2 / 2 - x2**2 / 2 - x1 / 2 + x2 / 2`, a saddle along `x2`
at the middle, under `x0 >= 1/2`, with the multiplier 1/2, and `x0 + e x1 >= (1 + e) / 2`,
with none. For `e` of 1e-12 the noise is 3.6e-10 where it was 2.4e-15, and the judge still
finds the fall. For `e` of 1e-14 it is 3.6e-8, and the judge finds nothing lower within 1e-4.
The second case is a curved constraint beside its flat top: `x1 - x1**2 >= 1/4` counts with a
multiplier of 5.0e4 at 1e-12 from the top, where its gradient is 2e-12, and with none at the
top itself. At their nice points the seeded families are far from this: at those of 20,000
problems each of `weak`, `coupled`, `tangled` and `sloped`,
seeds 8,000,000 on, with the multipliers drawn, no multiplier counts above 100. The largest
noise that the correction adds is 3.1e-12, at seed 8017350 of `tangled`, where the multipliers
of the proof alone gave 5.0e-14, and it adds more than 1e-13 in 248 problems of `tangled`, 251
of `sloped`, 1 of `coupled` and none of `weak`. Such a noise can move the first radius at
which a fall is seen outward, and does not hide a fall of a curvature of 1 within 1e-4. Where
several constraints share one gradient the change is shared between them, so that one of them
alone could have more: no case was found in which that makes the judge report a fall that is
none.

At the results of the refinement it does come to this, seldom, which was seen on 2026-12-24
with the change for issue 101 and after this review. Where two constraints share a gradient,
as `shared` draws them, their gradients as computed at a result can differ by rounding alone,
and `weak` has constraints whose gradient all but vanishes along the free variables. On seeds 9,000,000 to 9,000,299, at every converged result and with the
constraints moved to it, as
[`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) judges a new
end, a multiplier counts above 1e4 at 5
of 1,776 results of `shared` and at 2 of 1,781 of `weak`. The largest is 3.3e7, at start 4 of
seed 9000054 of `shared`, where a fall then counts from 2.9e-6 on and would count from 1.6e-14
with the multipliers of the proof alone, and in `weak` 1.4e5, at start 4 of seed 9000019, with
1.1e-7 and 4.8e-14. A fall counts from more than 1e-8 at 2 results of each of the two
families, and at none of them with the multipliers of the proof alone: there the judge sees
next to nothing. In `tangled` and `sloped` no multiplier counts above 100, and in `coupled`,
whose own multipliers are that large, the correction adds little: a fall counts from more
than 1e-10 at 37 of 1,475 results with it and without it.

The form is kept as the maintainer decided it. The script of
[`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) prints the
largest fall that it counted as none, so that a noise of this kind shows in a run. These
figures are from scratch scripts, which are not in the repository.

**A variant that was tried and dropped.** Not releasing an inequality whose multiplier
is positive beyond its rounding error verifies the run of section 19.2 as well, with the
same multipliers. It is dropped by the maintainer's decision of 2026-12-15, because it
reports saddles as minima. On the 48,000 starts of seeds 0 to 7999 of section 13.4 it
reports 608 results as converged that have a lower exactly feasible point within 3e-7
where the library does not: its result has none, could not be judged or is not
converged. On the 14,400 starts of the batteries `curved` and `mixed` there are 261
converged results with such a point, 257 of them where the library converges at a point
without one. And it stops at the saddle of
`test_a_saddle_on_a_curved_constraint_beside_a_limit_all_but_reached` in the two cases
of that test that start 3e-9 off a limit. These figures are from scratch scripts that
are not in the repository.

**The bar.** Written on 2026-12-15 and committed, with the change, its tests and the
script that holds results to it, before any case was run. On 2026-12-16 the two families
`sloped` and `tangled` and other seeds of `weak` and `coupled` were added before any of them
was run, and lines 3 to 6 and the case "like seed 1259" were amended as said above, the last
time on 2026-12-22 and before the eighth run. What is done with a result that fails was amended
on 2026-12-23, also before it. A result *turns* if it was not converged with the module of `7527048`, which is the
one before
the change, and is converged with the change.

1. A result that does not turn is the same in every number: the point, the multipliers,
   both ends of their ranges, the number of steps, `converged` and the message.
2. A result that turns is at the same point after the same number of steps.
3. The script takes the point `x` and the multipliers from the refinement, and works out
   the conditions of the rule anew from the problem alone: the distance, that the gradient
   balances at `x`, that every constraint with a multiplier is met there, the signs, and
   the least curvature along what is open, with its own measure of which bounds hold the
   point clearly. That is taken at `x`, where a limit that pulls with nothing holds nothing.
   Each holds, to within the 1e-9 at which the refinement stops looking for `x` and 64
   rounding errors. And in rational arithmetic the Lagrangian falls along what is open, by its
   slope and its curvature together, by no more than 64 rounding errors of the cost.
4. In the families of the older batteries the multipliers are those that least squares
   give, in the comparison of the battery of section 13.3, which allows an absolute error
   of 1e-5. They are compared at `x`. The other families are left out of that: they have
   constraints whose gradient all but vanishes along the free variables, where a multiplier
   of any size balances nothing.
5. The judge without slack of section 13.1 finds no lower point within 3e-7, from 40 starts of
   SLSQP and 3000 points, or only one that passes as those of line 6 do. It looks at the
   problem, and at the same problem with everything *kept*, as an equality, that clearly holds
   the point. It measures from the lowest exactly feasible point that it finds within 1e-7,
   once the result is on the constraints, or from the feasible point that is at hand beside the
   result. A lower point within this radius is decided as below, at seed 7097: it passes only
   past a bound that clearly holds the result, or along a curved constraint among those kept
   where the result is shown to be no saddle. No radius is before this one, so that here only
   the Lagrangian of line 3 curving upward shows that. Such a result is listed apart, with the
   largest radius of 2e-7, 1e-7, 5e-8, 2e-8 and 1e-8 within which it is proven in rational
   arithmetic that no feasible point is lower than the feasible one beside the result by as
   much as counts as a fall (`proven_radius`), or with "none down to 1e-8". That radius is
   looked for from the first start of the search alone. A fall counts where it is more than eight
   times the rounding error that the judge gives the cost, its noise, to which the script
   adds that of the margins times their multipliers ("The correction of 2026-12-24", above, has
   what it adds since). A search that does not find even the point it starts from again has
   failed. Where one has, and where one finds a lower point, the judge is asked again with
   four and then with sixteen times the starts and points, and the three count together,
   each from the lowest point that any of them found within 1e-7. Where a radius is left at
   which each of the three failed, and none of them found a lower point, the script tries to
   prove in rational arithmetic that no feasible point of the problem is lower than an exactly
   feasible one within 1e-7 of the result, by as much as counts as a fall, at any distance
   (`is_proven`). The result passes if it is proven, and is listed apart. If not, the script
   tries to prove the same within each radius at which the search failed, of this line and of
   the next, and for the kept problem as well as for the whole (`settled_by_proof`). Whether
   such a proof is found depends on the random places from which the search for its multipliers
   begins. Where none is found from the first start, the search is made again from up to ten
   others. What it finds is worked out in rational arithmetic all the same. A radius
   for which that is proven counts as one at which nothing lower was found, and the result is
   listed apart. It fails if a radius is left. Where the search of the kept problem has failed,
   that is asked only if either problem has a lower point. A lower point that such a search
   found within another radius counts, once every radius at which it failed is settled.
6. It looks on within 1e-6, 3e-6, 1e-5, 3e-5 and 1e-4. What it may find there is decided
   below, at seed 7097.
7. In the families `weak`, `coupled`, `sloped` and `tangled` the multipliers are known from
   the numbers drawn.
   Where a result is the nice point of its problem, to which a start is exactly equal once
   for each problem, and the gradients of what holds that point are independent, the
   multipliers of the constraints that clearly hold it are the drawn ones within 1e-4 of
   themselves and twice what a move of 1e-7 changes them by. The small ones are not
   compared, since another set of bounds may balance the gradient as well within 1e-7. A
   result within 1e-7 of a nice point that is a saddle by the numbers drawn is listed
   apart, whatever else is found of it.

A result that fails a line is worked by hand. As the bar was written the work stopped there,
and the result was reported as failing the bar whatever the hand work found, which is stricter
than section 13.1, where a fall within 3e-7 is a flag and not a verdict. Since the fourth
amendment every case is made to its end, and since the amendment of 2026-12-23 a result that
fails is settled as that amendment says, above. Two kinds of case are decided here, before the
runs.

- *Like seed 7097, starts 2 and 3, of the family of section 13.4*: nothing is lower
  within 1e-5, and within 1e-4 something is, by 2.5e-9 and by 4e-10.
  - If the lower point is there in the kept problem, the result fails where no constraint
    among those kept is curved: the identity excludes it.
  - Where one of them is curved, the identity holds along its tangent and not along the
    curve, on which the fall may be of third order, or lead to another branch of it.
    `refine` tests second derivatives and passes such a point today. The result passes,
    and is listed, if it is shown to be no saddle: the Lagrangian of line 3 curves upward,
    by more than rounding, along every direction that is open, or the first fall `F`,
    within `R`, is steeper than the square of the distance. For that, `F (r / R)**2`, with
    `r` the radius before, must be more than eight times the noise, so that the fall
    beside a saddle of second order would have been seen within `r`. Or it is proven in
    rational arithmetic that nothing is lower by that much within `r`
    (`is_proven_no_saddle`), from the starts of line 5, and it is listed apart. Otherwise it
    fails.
  - If the lower point is only there once a limit or a constraint is left that clearly
    holds the result, the result passes and is listed. `optimize` does not say how near a
    lower point can be.
- *Like seed 1259, start 3*: the result violates its constraints within the tolerance of
  1e-7, and no exactly feasible point lies within 1e-6 of it, so that the judge has
  nothing to measure from. Or there is one, and what the judge finds is the cost of the
  violation. Where a result that violates a constraint fails line 5 or 6, or the judge finds
  a lower point within any radius and has no feasible point at hand beside the result to
  measure from, it is judged by them once more on the problem in which every constraint that
  it violates is moved to where it stands, which it then meets, and is listed apart. If it
  fails there, it fails. The
  library has converged results of this kind already: section 13.5 counts 79.

**The cases**, and what was known of each when this was written. "The first rule" is the
one that was replaced, as its prototype ran it on 2026-12-12, "the first run" is that of
2026-12-15, with the rule as it was before the review, and "the second run" that of 2026-12-16,
which ended in the first case. The present rule was run on `weak 12000 24000` and `sloped 0 300`
in the fifth run and the sixth, on `tangled 0 1500` in the sixth, and on no other of these.
What became of the runs between is above.

| Cases | Starts or calls | What was known |
|---|---|---|
| `optimizer_turned_results.py 7527048 weak 12000 24000` | 72,000 | The second run, which ended here: 1,461 results turned, and one failed line 5, seed 16300, start 0. The fourth, which did too: 1,461 turned, and the five of seed 22589 failed line 3. The fifth and the sixth met this case: 1,461 turned, and none failed. In the first run, on the seeds before them, 1,405 of 72,000 turned. The family is drawn to reach the rule: a point that one or two curved inequalities, and some of the limits it is on, hold with multipliers of 1e-10 to 1e-6, in a problem that is nearly level without them. |
| The same with `coupled 2000 4000` | 12,000 | No result on these seeds. In the first run, on the seeds before them, 1,621 of 12,000 turned. The family is the second reader's, drawn around their counterexample: one curved inequality with a multiplier of 2.5e-8 to 1e-6, and couplings to it whose sizes differ by up to 1000 times. |
| The same with `sloped 0 300` | 1,800 | The fifth run, which ended here: 967 results turned, and one failed line 5, seed 112, start 0. The sixth met this case: 967 turned, and none failed. The family is new: the point of `coupled` with one `u`, beside a level variable that is coupled to a clearly held one and has a slope, two times in three, of 3e-9 to 3e-7 of that coupling. On 300 other seeds the rule of the first run turns 927 results, 5 of which fail line 3. |
| The same with `tangled 0 1500` | 9,000 | The sixth run, which ended here: 605 results turned, and one failed line 5, seed 38, start 2. The family is new: level, weakly held and clearly held variables with couplings of every size between them, half of the time turned into one another. On 3,000 other seeds the rule of the first run turns 1,272 results, 7 of which fail line 3. |
| The same with `shared 8000 40000` | 192,000 | The first run: 4 results turned. What this row and the next three test is line 1. |
| The same with `shared 0 8000` | 48,000 | The results of the first rule, above and at the two kinds of case. The first run: none turned. |
| The same with `curved 0 3000` and `mixed 0 3000` | 18,000 each | The first run: none turned. |
| `optimizer_before_after.py all refinement:7527048` | 16,830 | The first run: one result turned, below. |
| The recoveries of section 18.2, by `coil_recovery.py`, and the case of order 16 of section 13.6, from the end point of SLSQP that is kept | 5 | With the first rule and in the first run, the same in every digit printed. The recovery of order 2 is expected to stay unverified, with the bound of the variance and without it: no bound holds the point in either, and section 18.2 says what stops each. |
| The problem of section 19.2, from its start | 1 | Section 19.2 has it. The result is that of the first run, and is expected. |

What the bar rests on is the first four rows, and lines 3 to 7. Lines 1 and 2 follow from
the code: the rule is asked only of a point that was not verified, after every move has
been tried, so that it cannot change a point, a number of steps or the message of a point
that stays unverified.

What these families cannot show. The judge sees a curvature below zero only where
it makes a fall of more than its noise within 1e-4, which takes 2.5e-5 in the median
problem of `weak`, and in a sixth of its problems the least curvature drawn is smaller.
Line 3 is there for those. None of the four has an inequality that counts as met and is far
along the free variables, as the third reader's has, or a gradient far smaller than
another, for which the tests stand, and none has more than ten bounds. The script counts
how many results turn with one bound held weakly and how many with more. If fewer than 100
turn in one of the four, it says little, and that is what is then reported.

*What had been run when this was written.* The prototype of the first rule, in a scratch
copy of the package on 2026-12-12, as the table says. Of the rule as it was before the
review, the first run and what was run before it:

- the tests of `tests/test_active_set.py` and `tests/test_optimization.py`, and those
  tests on copies of the module with one part of the rule altered in each;
- the 900 starts made by hand, of which it turns 72, none of them a saddle;
- 12,000 random problems of the second reader, with one start each at the point itself. It
  turns 1,515, and a search over a grid of points finds nothing lower within 3e-7 of any.
  On 20,000 of the third reader it turns 466, and of those the largest fall from a result
  within 1e-4, 4.4e-13, is to a point 7e-8 away;
- the script of the bar, on seeds from 1,000,000 on, which are in no case above and on
  which the script and the rule were developed. As both are committed, the judge passes all
  385 results that turn on the seeds 1,010,000 to 1,012,999 of `weak`, 4 of them with the
  constraints moved to the result, and all 185 on 1,001,000 to 1,001,249 of `coupled`.
  Lines 3, 4 and 7 alone were asked of 2,419 more, and hold;
- by arithmetic on the second derivatives that the runs of 2026-12-12 kept, the problem of
  section 19.2 at its last point, which it verifies.

Of the rule of the second run, its first case, and what led to the corrections above. Of that of
the third run, nine minutes of its first case, of which nothing was seen.

Of the rule as it was from the fourth run until 2026-12-22, before the error count of the third
review:

- the tests, and those tests on 75 copies of the module and of the script with one part of the
  rule or of the exact proof altered in each. A test fails on every one;
- the script of the bar on seeds from 1,000,000 on, on which the corrections and the two new
  families were developed. On 1,300 problems 393 results turn, 123 of `weak`, 122 of `sloped`,
  115 of `tangled` and 33 of `coupled`, and none fails a line;
- the same script, as amended, on fresh seeds and on every seeded case at its full size, which
  the maintainer made a condition of the next run. Three rehearsals found what is told above.
  The fourth, on seeds from 6,000,000 on and with the script as it then was, was clean: of 4,072
  results that turned, 889 of `sloped`, 569 of `tangled`, 1,358 of `coupled`, 1,242 of `weak` and
  14 of `shared`, none fails a line. None turned of `curved` and `mixed`;
- lines 3 and 4 of it, without the judge, on the 69,000 problems of the second amendment: 30,000
  of `weak`, 10,000 each of `coupled`, `tangled` and `shared`, and 3,000 each of `sloped`,
  `curved` and `mixed`. Of 24,977 results that a proof verifies none fails line 3, and 1 fails
  line 4, seed 2008272, start 4, of `shared`. That one is right by the judge, which finds a lower
  point from 3e-5 on alone, past a bound that clearly holds it. The comparison of section 13.3
  takes a constraint that is 3e-7 away for one that holds the point. Line 4 is as it was;
- the fall of the Lagrangian along what is open, in 40-digit arithmetic, by the script of the
  reviewer of the corrections. On 14,700 problems with six starts each, of `sloped`, of
  `tangled` and of three wilder generators, the rule of the first run verifies 80 results from
  which it falls by more than 64 rounding errors of the value, that of the second run 20, and
  that rule none. On other seeds of `weak`, `coupled`, `sloped`, `tangled` and one
  of those generators, 1,460 problems, it verifies 540 points from which it falls by at most 59.
  There it refuses four starts of two problems that the rule of the second run verified and that
  are minima. Three are of `tangled`, with a curvature of 6e-16 beside terms of 1e6, for which
  the bound is 1.04 to 2.2 times what it may be. One is of `sloped`, with a limit
  whose pull is exactly zero;
- the second derivatives that were kept of the problem of section 19.2, on which it verifies
  the last point with the same multipliers, and finds that every direction that is open
  curves upward beyond doubt.

Three readers were asked to break the rules or their bar before the first run, and ran none
of the cases. The first read the bar of the first rule, the second found its
counterexample, and the third found the second gap above and what in the bar would have let
it pass: an allowance for what a result leaves open within its tolerance, which is gone.

**What the eighth run gave.** It was made on 2026-12-23 at `0c73c4c`, from 02:04 to 05:18,
with the rule, the script and the bar as they are, after the rehearsal above. Every case was
made to its end, and none failed, so that no result was left for the amendment of 2026-12-23 to
settle.

| Cases | Results that turned | What the script found |
|---|---|---|
| `weak 12000 24000` | 1,461 of 72,000 | Nothing lower within 1e-4 of 1,460, for 10 of them on the problem with the constraints moved to the result. For seed 16300, start 0, the search fails and exact arithmetic proves that nothing is lower at any distance. |
| `sloped 0 300` | 967 of 1,800 | Nothing lower within 1e-4 of any, for 2 of them on the problem with the constraints moved to the result. |
| `tangled 0 1500` | 605 of 9,000 | Nothing lower within 1e-4 of 588. For 13 a lower point only past a bound that clearly holds the result, and for 4 one along a curved constraint that is no saddle. One of those 4 is seed 38, start 2, listed apart. |
| `coupled 2000 4000` | 1,491 of 12,000 | Nothing lower within 1e-4 of 1,479. For 6 a lower point only past a bound that clearly holds the result, and for 6 one along a curved constraint that is no saddle. |
| `shared 8000 40000` | 3 of 192,000 | Nothing lower within 1e-4. |
| `shared 0 8000`, `curved 0 3000`, `mixed 0 3000` | 0 of 84,000 | |
| `optimizer_before_after.py all` | 1 of 16,830 | Nothing lower within 1e-4. Every count of the table is that of the seventh run. |
| The recoveries and the case of order 16 | 0 of 5 | Every digit but the times and the memory as in the seventh run. |
| The problem of section 19.2 | 1 of 1 | All that its section asks of it holds, and is at its end. |

Every other result is the same in every number, and the recovery of order 2 stays unverified
with the bound of the variance and without it. Of the results that turned, 1,459 of `weak`, all
967 of `sloped`, 594 of `tangled` and 1,441 of `coupled` have at least one bound held weakly by
the measure of the script.

The logs of the cases are those of the seventh run in every line but what they print of the
times, the memory and the machine, ten more quantities that `stage_two_coils.py compare`
prints as reported only, and how two results are listed. Every count and every fall that the
script prints is the same.

- *Seed 38, start 2, of `tangled`* is the one result that line 5 lists apart for a lower point
  within the first radius, 3e-7. The whole problem has one, lower by 6.0e-15 where the noise is
  3e-16. It is proven that no feasible point within 2e-7 is lower than the feasible one beside
  the result by as much as counts as a fall. The seventh run gave the same radius, under the
  label that line 5 then had. The maintainer was to see the list of such results before the
  pull request is opened for review if it had more than ten.
- *Seed 112, start 0, of `sloped`*, at which the fifth run ended, violates a constraint by
  1.0e-17, and the judge has no feasible point at hand beside it. It begins 6.5e-7 away and
  finds a fall of 1.2e-13 within 3e-7. Judged once more on the problem with the constraint
  moved to the result, as the case "like seed 1259" has it since 2026-12-22, nothing is lower
  within 1e-4. It is one of the 2 of its row.
- *Seed 16300, start 0, of `weak`* is settled as in the seventh run: the search does not come
  back to the point that it starts from, and it is proven that no feasible point is lower at any
  distance.

No result was settled by a proof within a radius, of line 5 or of line 6, which are the proofs
that are looked for from other starts. The call of the battery that turns, `curved` 5893, was
given to the functions of the script as it is, by a scratch script that is not in the
repository: every condition of line 3 holds, and nothing is lower within 1e-4.

**What the seventh run gave.** It was made on 2026-12-18 at `c4acd42`, from
03:01 to 06:57, with the rule and the bar as they were before the amendment and the change of
the error count of 2026-12-22, after a rehearsal of every seeded case at
its full size on seeds from 7,000,000 on in which none of 4,437 results that turned failed.
Every case was made to its end, and none failed.

| Cases | Results that turned | What the script found |
|---|---|---|
| `weak 12000 24000` | 1,461 of 72,000 | Nothing lower within 1e-4 of 1,460, for 10 of them on the problem with the constraints moved to the result. For seed 16300, start 0, the search fails and exact arithmetic proves that nothing is lower at any distance. |
| `sloped 0 300` | 967 of 1,800 | Nothing lower within 1e-4 of any, for 2 of them on the problem with the constraints moved to the result. |
| `tangled 0 1500` | 605 of 9,000 | Nothing lower within 1e-4 of 588. For 13 a lower point only past a bound that clearly holds the result, and for 4 one along a curved constraint that is no saddle. One of those 4 is seed 38, start 2, listed apart. |
| `coupled 2000 4000` | 1,491 of 12,000 | Nothing lower within 1e-4 of 1,479. For 6 a lower point only past a bound that clearly holds the result, and for 6 one along a curved constraint that is no saddle. |
| `shared 8000 40000` | 3 of 192,000 | Nothing lower within 1e-4. |
| `shared 0 8000`, `curved 0 3000`, `mixed 0 3000` | 0 of 84,000 | |
| `optimizer_before_after.py all` | 1 of 16,830 | Nothing lower within 1e-4. Every count of the table is that of the first run. |
| The recoveries and the case of order 16 | 0 of 5 | Every digit but the times as before. |
| The problem of section 19.2 | 1 of 1 | All that its section asks of it holds, and is at its end. |

Every other result is the same in every number, and the recovery of order 2 stays unverified
with the bound of the variance and without it. Two results are listed apart, as settled by exact
arithmetic:

- *Seed 16300, start 0, of `weak`*, at which the second run ended. The search does not come back
  to the point that it starts from, and it is proven that no feasible point is lower at any
  distance.
- *Seed 38, start 2, of `tangled`*, at which the sixth run ended. The whole problem has a lower
  point within 3e-7, past the constraint that holds the result, and it is proven that none is
  within 2e-7 of `x` by as much as counts as a fall, which was then taken for what a converged
  result says. Along that constraint the fall is of third order.

The lower points past a bound that clearly holds the result are first seen within 1e-6 to 3e-5,
where they are lower by 6.7e-15 to 7.1e-12, and those along a curved constraint within 1e-6 to
1e-5, by 1.1e-15 to 1.2e-12. No result needed the exact proof of line 6 in this run. The call of
the battery that turns, `curved` 5893, was given to the functions of the script as it then was,
as in the first run: every condition of line 3 holds, and nothing is lower within 1e-4.

**What the first run gave.** It was made on 2026-12-15 at `38d7703`, with the rule as it was
before the review, each case once. No result failed a line of the bar as it then was. It is kept
as the record of that rule, which the review then broke.

| Cases | Results that turned | What the judge found |
|---|---|---|
| `weak 0 12000` | 1,405 of 72,000 | Nothing lower within 1e-4 of any. For 6 of them, on seeds 1372 and 3985, that is on the problem with the constraints moved to the result, as for seed 1259. |
| `coupled 0 2000` | 1,621 of 12,000 | Nothing lower within 1e-4 of 1,611. For 8 a lower point only past a bound that clearly holds the result, and for 2 one along a curved constraint. Both kinds are below. |
| `shared 8000 40000` | 4 of 192,000 | Nothing lower within 1e-4. |
| `shared 0 8000`, `curved 0 3000`, `mixed 0 3000` | 0 of 84,000 | |
| `optimizer_before_after.py all` | 1 of 16,830 | Nothing lower within 1e-4. It is below. |
| The recoveries and the case of order 16 | 0 of 5 | Every digit but the times as before. |
| The problem of section 19.2 | 1 of 1 | All that its section asks of it holds, and is at its end. |

Every other result is the same in every number, the recovery of order 2 stays unverified
with the bound of the variance and without it, and 2,982 of the 3,026 results of the first
two rows turn with at least one bound held weakly by the measure of the script. For the
other 44 that measure counts every bound as clear at `x`, and so does the refinement's.
In 42 of them, all of `coupled`, a bound counts as weak at the result, with 0.5 to 0.998
of the multiplier that would be clear, and less than 1e-7 away, at `x`, it has 1.007 to 3.6
times that multiplier. In the other two, one of each family, nothing holds the point at
`x`: the minimum is in the open, beside a bound.

What was looked at by hand:

- *The 8 past a bound that clearly holds the result*, on seeds 266, 401, 573 and 625 of
  `coupled`. The lower points are 1e-6 to 1e-5 away and lower by 1.5e-13 to 4.0e-13.
- *Seed 625, four of those 8, is a near miss of the bar.* With what clearly holds the result
  kept, the judge finds a point 2.4e-6 away that is lower by 9.2e-15. That is 7.2 times its
  noise, and a fall counts from 8 times. Had it counted, the results would have failed,
  since they are all but level along one direction and the fall is not shown to be steeper
  than the square of the distance. Each of the four is a minimum all the same, worked in
  exact arithmetic: along the curve of the kept constraint the cost rises as the square of
  the distance, nothing on it is lower within 1e-6, and the cost is back at its value 1.1e-6
  to 1.2e-6 away, where a term of third order has overtaken that rise.
- *The 2 along a curved constraint*, seeds 42 and 1854, start 2 and start 3. The Lagrangian
  curves upward there along everything that is open, by 0.04 and 0.46 of its terms, so that
  neither is a saddle. The falls are 1.6e-13 within 1e-6, up to 1.1e-11 further out, and
  1.3e-12 within 3e-5.
- *One result within 1e-7 of a saddle by the numbers drawn*, seed 378, start 4. Nothing
  holds it at `x`, and nothing is lower within 1e-4.
- *The call of the battery*: `curved`, problem 982, start 1, counted from 0. The script of
  the batteries compares and does not judge, so a scratch script drew the call again and
  gave it to the functions of `optimizer_turned_results.py`, unchanged. Lines 2 to 6 hold.
  The point is on a limit that nothing pulls it against, two equalities bind two of the
  other variables, and the cost rises as 10/7 of the cube of the distance from the limit.
  The release of that limit leaves a level direction, which counts as no way down.

**What the change does not touch.** The library verifies some points from which the cost
falls without asking this rule, before the change and after it. A small coupling hides
their curvature, as above, so that `optimize` reports a saddle from which the cost falls by
0.125. Or an inequality whose multiplier counts as clearly positive holds them, and the
curvature with it held is below zero by less than a move of 1e-7 could cancel, which counts
as none. Three of the other gaps above have their like there. That is issue 101, to be
fixed before release 3 closes.
[`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) has the change
that was made for it.

(validation-saddles-verified-as-minima)=
### 13.8 Issue 101: saddles that passed the test of the refinement

The refinement verified some saddles: it reported them as converged, with the message that the
second-order conditions hold. Issue 101 has four kinds of them, each with an example, and four
families of random problems that draw them. The test of the second-order conditions passes at
such a point because `_tangent_moves` takes a curvature or a slope for none: behind a coupling
that is far smaller than the other second derivatives, or where a move of the point within its
tolerance of 1e-7 could cancel it through the multiplier of a curved constraint or through a
coupling. The proof of section 13.7 (`_multipliers_once_held`) is not misled in that way. With
the change that follows the refinement asks that proof of every point that passes the test, and
where it does not hold it looks for a lower point before it verifies.

**The rule.** Every move is found and tried as before. At a point that no move leaves, and that
the test of the second-order conditions passes with some working set:

1. The proof is asked of that working set. Where it holds the point is verified, as before and
   with the same numbers.
2. Where it does not, the refinement takes the Lagrangian of the proof at its point `x`, or at
   the point itself where the steps to `x` do not end within 1e-7 of it. A multiplier of an
   inequality or a pull on a limit that is negative there, within its tolerance, counts as zero
   in the slope, and what it leaves of the gradient counts as a slope. The second derivatives
   are those of the proof, with every multiplier as it is. Along each eigenvector of the second
   derivatives of that Lagrangian, among the directions that are open once every bound is
   released that does not hold the point clearly:
   - where the curvature is below zero by more than its error, it makes a move each way;
   - where the curvature is no more than eight times its error and the slope is more than its
     error, it makes a move downhill;
   - where the curvature is more than that and the slope is more than its error, it makes the
     step downhill to where the model is least along the direction, if that step moves a
     scaled variable by more than 1e-7, from which a step of the refinement counts. That is
     asked of the step as the model gives it, without what would take a variable that is on
     a limit past it, and before a limit further along cuts it.

   A move of the first two kinds goes as far as the limits. A variable on a limit moves inward
   or not at all. The steps of the third kind, whether each is a move or not, add up to the
   step to where the model is least along all the directions that curve upward. Where there
   are several and that step moves a variable by more than 1e-7, it is the first of the
   moves. Where it moves none by that much it is no move, and its end is one of the points
   that a lower point has to beat.
3. Every move is searched from `x`, in 31 parts from 2**-30 of it to the whole, each twice the
   one before (`_lower_point`). At each part the constraints are restored: one that the proof
   holds the point by clearly, and every equality, is brought to zero, and every other
   inequality is met from inside by twice what its margin may be off by rounding. At a part
   that is longer than 1e-7 one Newton step is then taken along the directions that curve
   upward, with the second derivatives and the multipliers of the proof and the gradients at
   the part. The constraints are restored again, and the point is kept if it is lower
   (`_corrected`). The search of a move ends with the first part at which the constraints
   are not restored, or only by taking back more than half of the part, and with the first
   at which the Lagrangian of the proof is above its value at the start of the move by more
   than rounding. What restoring the start of the move itself takes is not charged to a
   part. A point counts as lower where the minimized quantity is below what it was at every
   feasible point before, the given one among them, and below the two other feasible points
   that are known beside that one, each with the constraints restored: `x`, and the end of
   the step of 2 that is too short to be a move. `x` is within 1e-7 of the given point, and
   with the constraints restored it can be further: it is 1.23e-7 from it in `shared` 15554,
   start 3, of the bar. What the rounding of a
   constraint that is brought to zero can
   buy at its multiplier is counted against the fall, and a fall counts from 64 rounding
   errors of the terms of the quantity on, as in the proof. A point within 1e-7 of the given
   one counts only while the refinement allows a step that gets nowhere, and not where it
   takes a variable off its limit. The lowest point over all the moves is the next step
   (`_lowest_point`).
4. If no move gives a lower point, the point is verified as before, with the same numbers.
5. A refinement takes 30 steps that come from such a search, and no more: where a search
   gives a thirty-first, the refinement ends there as at its limit on the number of steps,
   with that message. One that takes 30 and then finds no lower point is converged.

Items 2, 3 and 5 are as the maintainer decided them on 2026-12-24, after the first rehearsal of
the bar: "What the first rehearsal found", below, has what each of them is for. Before that the
third kind of step was made from 1e-9 on, a point had only to be lower than the given point and
`x`, no Newton step was taken, the first move that gave a lower point was taken, and a
refinement had no limit on the steps of a search.

A point that the test does not pass is treated as before: the proof is asked of each of its
working sets, and it is verified where one holds.

Two things follow from how the rule is built, and the bar below tests the second. At no point
does the refinement verify where it did not before: the rule only adds a way to leave a point.
And a result that was not converged is the same in every number: its run meets no point that
passes the test and that no move leaves, which is where the rule begins.

**Why a point is left only with a lower one in hand.** The proof is too strict to refuse a
point by. The maintainer tried that on `b879d2a` before this change was planned: it refuses the
four examples, and it refuses 852 of the 6,575 results that samples of `shared`, `curved` and
`mixed` verify, of which 244 of 280 that were judged have nothing lower within 1e-4. On the
samples of this section's prototype it refuses 8,940 of 56,199 points that the test passes. It
refuses a minimum where the errors of a level direction leave its bound open, which section
13.7 has the figures of, and where a multiplier is negative by a rounding error. A lower point
in hand is no such judgement: the result is then left for a point that meets the constraints
and has a lower cost.

**What each part of the search is for.** Each was added for a result that a prototype got
wrong, and a test of `tests/test_active_set.py` holds each.

| Part | Without it |
|---|---|
| An inequality that the move does not keep to is met from inside by twice its rounding | A far point of the same cost that violated a constraint within its tolerance was taken for a lower one |
| The search ends where the constraints are not restored, or take back more than half of the part | It crossed a stretch that violates a constraint, to another valley |
| The search ends where the Lagrangian of the proof is above its value at the start of the move, by more than rounding | A minimum was left for a lower valley past a rise, which the model of the proof says nothing of |
| A step is lower than every feasible point before | One problem went back and forth between a step of the search and a step that settles a variable, for 300 steps |
| What the rounding of a kept constraint buys is counted at its multiplier | A point was taken that was lower by the rounding of a margin alone |
| The margins may be off by the rounding of the scaled variables as well as by that of their terms | At a point where every variable is zero in its own unit no part could be restored, and the second example was not left |
| A step shorter than 1e-7 is taken while the refinement allows steps that get nowhere | Three saddles of the family `saddle`, whose first lower point is within 1e-7, stayed verified |
| A part is not charged with what restoring the start of the move takes | Where the start was off a constraint that the move keeps to, within the tolerance, or beside a margin that is known only coarsely, the shortest part was no trial, and the search ended before it began: "What the review of the change found", below |
| The steps to the least of the model along several directions are made together first | One problem of that review went back and forth between the step along one direction and the ordinary step that took it back, and had not ended after 300 steps |
| A step to the least is a move only where it moves a variable by more than 1e-7 | Three right results of the first rehearsal were left for a point within 1e-7, two of them as good and one of them not converged, and one 1.1e-15 higher by the feasible points beside it |
| That is asked of the step as the model gives it, before a limit cuts it | The sixth example with the upper limit of `b` 5e-8 beyond its start was converged at the start again, as at `b879d2a`: the step of 1/10 towards the limit was taken for one of 5e-8, and the level direction that opens once `b` is on its limit was never seen. Found by the sixth review |
| What would take a variable on a limit past it is not counted in that step | A result 1.6e-8 from its least was left for a point 1.2e-8 away, which the script of the bar fails by line 3: the model has its least 1.6e-7 beyond the limit of a variable that is on it, and what the limit leaves of the step moves a variable by 9.6e-8. Found by the seventh review |
| A point has to be below the end of the step that is too short to be a move | Added by the maintainer with the line above: a result that is short of the least of the model by less than 1e-7 would otherwise be left for a point that is no lower than that least |
| One Newton step along the directions that curve upward, at each part longer than 1e-7 | The second example with every variable from 0 to 1 stayed converged at its saddle: its way down bends, and the fall along a straight move was 1.6e-16 where 7.1e-15 counts |
| The lowest point over all the moves, and 30 steps of a search at the most | The family of the second review went to the limit of steps on 29 of 660 starts. In the one that was traced each step was along the first move that gave a point, and 2.7e-20 lower |
| A step that gets nowhere is not taken where it takes a variable off its limit | Two results of `shared` in the first rehearsal: the step that follows put the variable back, and the end was 2.3e-8 from where it had been and no lower |

**The examples.** Those of issue 101, two that the maintainer added when the plan was
approved, on 2026-12-24, and one that the maintainer added after the first rehearsal, on the
same day. Each starts where every variable is zero, and each variable runs from -1/2 to 1/2,
unless the table says otherwise. At `b879d2a`, `optimize` reported the start of each of the
first five as converged, for the fourth a point within 1e-7 of it, and `refine` verified the
start of the sixth. The start of the last was converged at `b879d2a` and with the change as it
was before that rehearsal.

| Example | The problem | What is known of its least |
|---|---|---|
| A curvature that a small coupling hides | `-b**2 / 2 + 1e-9 a b + q + a q` over `q >= 0` | -1/8 - 2.5e-10, at `b` on a limit and `a` on the opposite one, where the multiplier is `1 + a`: 1.5 or 0.5 |
| A bound with a small multiplier | `M v + (v + w)**2 / 2 - C u**2 / 2 + H u (v + w)` over `v >= K u**2 / 2`, with `M` = 4.2e-7, `C` = 1e-2, `H` = 1e-4 and `M K = 0.95 C` | Below zero: on the bound the cost is `-2.5e-4 u**2` |
| A slope along a level direction | `9e-8 z + q + z q` over `q >= 0` | -4.5e-8 at `z = -1/2`, with the multiplier 1/2 |
| A bound that holds clearly only beside another | `e w + v**2 / 2 + h u w` over `v >= h u w / e` and `v + w >= 1e7 u**2`, with `e` = 5e-8 and `h` = 1/2 | Below -1.0e-8, the cost at `u = -3e-7`, `v = 0`, `w = 1/10` |
| A slope past a bound that holds with the wrong sign | `z - 9e-8 q + z q` over `z >= 0`, with `q` from 0 to 1/2, or from -1/2 with `q >= 0` as a second constraint | -4.5e-8 at `q = 1/2`, with the multiplier 1.5 |
| A slope along a direction that curves upward | `t**2 / 2 - t / 10 + q + a q` over `q >= 0`, with `t = b + 1e-9 a` | -1/200 at `t = 1/10`. `refine` is given the start: the first stage of `optimize` solves the problem |
| The bound with a small multiplier, with every variable from 0 to 1 | The second example in `u - 1/2`, `v - 1/2` and `w - 1/2`, from the start where each variable is 1/2 | `M / 2 - (C + H**2) / (2 K)` = -1.10528526e-8, where `v` is on its limit, `u**2 = 1 / K` and `w = -v - H u`, with the multiplier `(C + H**2) / K` = 4.42105705e-7. For `u` above zero `w` is stopped by its limit and `v` ends 6.4e-7 short of its own: that minimum is 1.4e-14 higher, with a multiplier 1.5e-14 lower, and the tolerances of line 5 take either |

**The bar.** Written on 2026-12-24 and committed, with the change, its tests and the scripts
that hold results to it, before any of its cases was run. The plan of the change and seven
changes to it were approved by the maintainer on that day. On the same day the review of
the change corrected the rule in two places and how the script judges a call of the
batteries, and the samples that were then made again led to two corrections of how the script
measures the two ends of a result. "What the review of the change found" has them, below:
all were made before any case was run, and no line of the seven changed. The first rehearsal
then failed, and the maintainer decided on the same day how the rule changes, added the last
example to the table of line 5 and a family that is run for the record, and had what the judge
finds beside the two ends of a result pooled at every radius: "What the first rehearsal
found" has it, below. That too was before any case was run, and the wording of the seven
lines stayed as it was. On 2026-12-25, still before any case was run, the maintainer
added kind C to line 3. Every case compares the refinement
that is checked out with that of `b879d2a`, which is the one before the change, start by start.
A result *leaves* if it was converged at `b879d2a` and is not the same in every number now.

1. A result that was not converged at `b879d2a` is the same in every number: the point, the
   multipliers, both ends of their ranges, the number of steps, `converged` and the message.
2. A result that was converged is the same in every number or it leaves. The message of a
   verified result, whose text this change corrects, is read as the new one. A result that
   leaves does not end higher: the lowest exactly feasible point within 1e-7 of its new end is
   not above that within 1e-7 of the old result by as much as counts as a fall.
3. Where the judge finds no lower point within 1e-4 of an old result that leaves, the new end
   is lower than the old one by as much as counts as a fall (kind A, listed apart), or it is
   converged and the judge finds no lower point within 1e-4 of it either (kind B, listed
   apart). Or the search took a step to a point that is not higher by as much as counts,
   and the run ends there not converged because the ordinary moves are refused (kind C,
   listed apart and worked by hand). At most three results of kind C are allowed in the
   whole bar, and a fourth fails. Anything else is a right result that is lost, and fails.
4. Of the starts of the four families of issue 101, seeds 0 to 2999 of each, none that is a
   saddle by the numbers drawn is verified at the start. A start is a saddle where the least
   eigenvalue of `E + m K` is below zero by more than 64 rounding errors of its terms along
   its eigenvector, with `m` the multiplier of the bound at the start, `E` the second
   derivatives of the cost along the `u` and `K` those of the bound. The other starts are held
   to lines 1 to 3.
5. Each example of the table above leaves its start, and ends at what the table knows of its
   least: at that cost, to 1e-9 of 1/8, and with those multipliers where it gives them, and
   below the cost that it gives otherwise. Nothing more is asked of the second example than
   that it ends below zero: where it ends is where rounding stops the moves, which differs
   from one machine to another.
6. The recoveries of section 18.2, the case of order 16 of section 13.6 and the problem of
   section 19.2 give every digit that they print, but for the times, the memory and the text of
   the message of line 2.
7. Reported, and no condition. Every new end that is converged is judged with the constraints
   moved to it, and those with a lower point within 1e-4 are listed. The same is counted of the
   results that stay converged, on the first 100 seeds of each seeded case. Both counts are
   recorded with the largest fall of each, and so is the largest fall that the script counted
   as none.

*The judge* is that of section 13.7, with its correction of 2026-12-24: from 40 starts of SLSQP
and 3000 points within each of 3e-7, 1e-6, 3e-6, 1e-5, 3e-5 and 1e-4, measured from the lowest
exactly feasible point that it finds within 1e-7 of a result once that is on the constraints, or
from the feasible point at hand beside it, and asked again with four and with sixteen times the
starts and points where it finds a lower point or fails (`searched`). A fall counts where it is
more than eight times its noise: that of the cost at the ends that are compared, and that of
the margins there times the most that the multipliers of the old result can be. What is decided
here, before the runs:

- *An old result that violates a constraint within the tolerance.* Where the judge fails on it,
  or finds a lower point without a feasible point at hand beside it to measure from, it is
  judged on the problem with every constraint that it violates moved to it, as the case "like
  seed 1259" of section 13.7 has it, and both of its ends are then measured on that problem.
  It is listed with that said.
- *A search that fails and finds no lower point.* Beside an old result it is taken to have
  found nothing, and beside a new end not to have shown that nothing is lower. Each is the
  reading by which the result can fail line 3.
- *A new end that is lower by as much as counts.* The result then passes lines 2 and 3 whatever
  is beside the old one, and the judge is asked of the old result once, and not three times:
  that tells kind A from a result that had a lower point beside it, and no more.
- *A start of the four families that is a saddle and is left.* It is counted, and its new end
  is judged for line 7 where it is converged. Lines 2 and 3 are not asked of it: by the numbers
  drawn it was no right result.
- *The rounding of the four families.* Their problems are centred on the start, where every
  term of the cost and of the margins is zero, and the judge compares points up to 1e-4 away,
  where none is. The noise of the judge is taken from the terms at that distance. That noise,
  of 1e-22 or so, is far below what the searches of the judge are precise to. Beside the
  four results of "Two searches of one neighbourhood", below, two searches for the lowest
  feasible point within 1e-7 end 6e-22 to 2e-17 apart in cost, and the third review found
  three searches beside one end of `saddle` that is not converged 3.0e-15 apart. A wider
  search that ends lower then shows as a lower point "within 1e-4" which is within 1e-7.
  Beside the new end of seed 100665 of `box` the judge found one 5.7e-20 lower, 2e-10 from
  where it measured. In these four families the counts of line 7 are therefore upper bounds,
  and a result "that had a lower point" may have had none beyond 1e-7. This sentence was
  added on 2026-12-24, before any case was run, and changes nothing that the script does.
- *A start from which `refine` raises an error.* That is issue 109, an error of SciPy where a
  start violates a constraint, before any step. A start that raises it with both modules is
  listed and left out, as in section 13.7. One that raises with one of them alone fails.
- *A call of the batteries.* `optimizer_before_after.py` compares every call of `refine` of its
  batteries, and `table` counts those that are the same in every number. A call that leaves is
  judged by the same lines as it is made, each of its ends on the quadratic model of its
  problem at that end, which for a quadratic problem is the problem: the old result for what
  is beside it, and the new end for the lowest exactly feasible point within 1e-7 of it. The
  cost between the two ends is taken from the problem itself. For a problem that is not
  quadratic a fall of third order within 1e-4 is not judged, and the call is listed with that
  said. As this was first written, and as the script first did it, the new end was measured by
  its own cost, on the model at the old result. The review of the change found that a new end
  which violates a constraint within the tolerance was then credited with the fall that the
  violation buys, which line 2 does not allow. The script and this paragraph were corrected on
  2026-12-24, before any case was run.
- *A new end that violates a constraint by rounding.* The judge brings a point onto a
  constraint by steps, and a step that is shorter than the spacing of the variables changes
  nothing: in the four families a new end that violates a bound by 2e-17 or less had no
  feasible point by it. Where a new end violates no constraint by more than one rounding
  error of each variable changes its margin by, with eight of the terms of the margin, and
  the judge finds no exactly feasible point beside it, every constraint that it violates is
  moved to it, and the two ends are compared on that problem. What is beside the old result
  stays as it was judged before the move. The result is listed with that said. A new end
  that violates a constraint by more, within the tolerance of the refinement, is not moved
  to: the move would credit it with what the violation buys, and with no feasible point
  beside it the result fails as not to be measured. Added on 2026-12-24, before any case
  was run, with the next paragraph, and narrowed to rounding on the same day by the second
  review, below. Since the maintainer's decision of 2026-12-25, also before any case was
  run, rounding is there what is said above or what the refinement itself allows the
  margin to be off, whichever is more: 64 rounding errors of the terms of the margin as
  the refinement counts them, with each variable at its size in the problem as the
  refinement is given it (`refined_allowances`). The refinement takes a point that is
  off by no more for one that meets the constraint, so that an end of it can be off by as
  much. The script takes the allowance at the end itself. A new end that is off by rounding
  has a cost of its own that the violation may have bought. On the seeds of the third
  review, and with the eight rounding errors that the script took for rounding then, 157
  such ends of the four families have
  no feasible point by the judge, and at 29 of them that cost is below the lowest exactly
  feasible point within two spacings of the end by more than counts as a fall, by 9e-23 to
  4e-20. The old result is measured on the same moved problem, and no result was shown to be
  sorted wrongly. For seed 100648 of `box`, which passes as 9.9e-21 lower with a bound moved
  to its new end, the fourth review found the cost of the new end 5.0e-23 below the lowest
  exactly feasible point within two spacings of it. At the new end of `box` 100153, which
  is moved to only since the decision of 2026-12-25, the tenth review found the violation
  times the multiplier of the bound at 1.9e-16, where 4.2e-16 counts as a fall.
- *Two ends in one neighbourhood.* The judge finds the lowest exactly feasible point beside
  each end by a search. Two searches of one neighbourhood end at two points, and their costs
  differ by more than counts as a fall where the cost has next to no rounding: that
  difference is no rise or fall of the result. A point that the judge finds beside one end
  therefore counts beside the other as well, where it is within 1e-7 of that end in every
  variable and exactly feasible there (`fall_between`): the lowest point beside that end is
  at least as low. Added on 2026-12-24, before any case was run: "What the review of the
  change found", below, has the results that showed it. Since the first rehearsal the same
  holds at every radius, by the maintainer's decision of that day: a point that the judge
  finds within any of its radii beside one end counts beside the other as well, where it is
  within 1e-4 of the point that the other end is measured from, in every variable, and
  exactly feasible on the problem of that end (`with_the_points_of`). A lower point that
  lies beside both ends then says the same of both, whichever search came upon it. A call
  of the batteries on a problem that is not quadratic has its two ends judged on two models,
  and nothing is pooled between them.
- *A noise that is large.* The most that a multiplier can be has no bound ("A limit of the
  correction" in section 13.7), and where it is large a rise between the two ends of a result
  could count as none. The script prints the largest fall that it counted as none between two
  ends, and beside it the most that a new end is above the old one by the feasible points
  beside them. Line 2 is read with both.
- *What the coil cases of line 6 are held to.* The branch took in `main` at `6ce2832` on
  2026-12-25, before any case was run, and the cases of line 6 are held to that `main`.
  Where a digit differs from what `b879d2a` gives, the same case is run on `6ce2832`
  before it is called a failure. On the maintainer's machine the recovery of order 1 and
  the pinned one give the same digits at `b879d2a` and at `6ce2832`, and the problem of
  section 19.2 was not run there. `main` is not merged again before the bar, and a later
  merge does not ask for the bar again unless it changes `src/bforge/_active_set.py` or
  `src/bforge/optimization.py`. Decided by the maintainer on 2026-12-25.
- *A right result that is left where the moves are refused.* Kind C of line 3 is what
  issue 129 costs a right result: nothing is lower within 1e-4 of the old result, a step
  of the search takes it to a point that is not higher by as much as counts, and the run
  ends there not converged, with the message that no step which the derivatives point to
  lowers the minimized quantity. The script knows the kind by that message
  (`ends_refused`), lists each such result, and prints how many a run has. The three
  that the bar allows are counted over all of its cases, the calls of the batteries with
  them, and a run of `optimizer_left_results.py` on a family other than `bent` that has more
  than three fails by itself. The table of the batteries lists a call of this kind and neither counts it nor
  fails for it: such calls are added to the count by hand. The sixth review met the
  kind on two of 150 more starts of one problem of `weak`, which "What the rule does not
  do" has, below. The second rehearsal met none in its 399,630 results. The cure is issue 129, which
  is no part of this change. Added by the maintainer on 2026-12-25, before any case was
  run.

A result that fails a line is worked by hand, as the amendment of 2026-12-23 of section 13.7
has it, and goes to the maintainer.

**The cases**, and what was known of each when this was written. `optimizer_left_results.py`
is the script of the seeded cases, and the rule was tried on none of the seeds below.

| Cases | Starts or calls | What was known |
|---|---|---|
| `optimizer_left_results.py b879d2a weak 12000 24000` | 72,000 | Of 12,000 starts on seeds from 9,000,000 on, a prototype of the rule without its last two parts left 2, both with a lower point beside them |
| The same with `coupled 2000 4000` | 12,000 | Of 6,000 such starts it left 16, 13 of them with a lower point beside them |
| The same with `sloped 0 300` | 1,800 | Of 1,800 such starts it left none |
| The same with `tangled 0 1500` | 9,000 | Of 6,000 such starts it left 261, 256 of them with a lower point beside them |
| The same with `shared 8000 40000` and with `shared 0 8000` | 192,000 and 48,000 | Of 18,000 such starts it left 98, 70 of them with a lower point beside them |
| The same with `curved 0 3000` and `mixed 0 3000` | 18,000 each | Of 6,000 such starts of each it left none |
| The same with `plain 0 3000`, `box 0 3000`, `saddle 0 3000` and `two 0 3000` | 3,000 each | At `b879d2a` the library verifies 885, 888, 704 and 1,184 of the starts, of which 28, 31, 131 and 1 are saddles by the measure of line 4. The rule was tried on seeds from 100,000 on: of 673 saddles that were verified at the start, none was |
| The same with `bent 0 3000`, for the record | 3,000 | Versions of the second example with every variable from 0 to 1 (`bent_way_problem`), added after the first rehearsal. No line is asked of the family: a saddle that is verified at its start is counted, a result that lines 1 to 3 would fail is listed as such, and the case does not fail for it. On seeds 100,000 to 100,399, 341 starts are saddles: 9 are converged at the start at `b879d2a` and with the change as it was before that rehearsal, and 1 with it as it is. One result of those seeds is not to be measured, which "What the first rehearsal found" has |
| `optimizer_left_results.py examples` | 7 | The values of the table: the first six with a prototype, and the last with the change as it is |
| The sixth example, by its test of `tests/test_active_set.py` | 1 | The same |
| `optimizer_before_after.py all refinement:b879d2a` | 16,830 | Not run with the rule in any form |
| The recoveries of section 18.2, by `coil_recovery.py`, and the case of order 16 of section 13.6, from the end point of SLSQP that is kept | 5 | A prototype gave the recovery of order 1, the pinned one and the case of order 16 in every digit, and searched nothing in them: the proof holds at their ends |
| The problem of section 19.2, from its start | 1 | Not run. The test does not pass at its end, which the proof alone verifies, so that the rule has nothing to search there |

*What had been run when this was written.* The tests of `tests/test_active_set.py` and of
`tests/test_optimization.py`, and those tests on 63 copies of the module with one part of the
rule altered in each: a test fails on every one. And the rule on seeds that are in none of the
cases, in a scratch copy of the package and then as it is committed:

- the four families of issue 101 on seeds 100,000 to 100,999 of each. Of 50 starts that are
  saddles and that `b879d2a` verifies, 7 of `plain`, 8 of `box` and 35 of `saddle`, none is
  verified at the start: 38 end converged at a lower point, and 12 at a lower point that is not
  converged. The 1,132 starts that it verifies and that are no saddles are the same in every
  number;
- the seven older families on seeds from 9,000,000 on, with every result that leaves judged
  by the script of this bar: 300 seeds each of `tangled`, `coupled` and `weak`, 500 of `shared`,
  200 each of `curved` and `mixed` and 100 of `sloped`. Of the 1,800 starts of `tangled` 72
  leave, 71 of them results with a lower point beside them and one of kind A. Of the 3,000 of
  `shared` 27 leave: 11 with a lower point beside them, 10 of kind A, which end 2.5e-10 and
  0.37 lower at a quarter and at the whole of the range of a variable away, and 6 of kind B,
  which are the six starts of one problem and end 5.5e-8 from where they were. Of `coupled` 2
  leave, both with a lower point beside them, and of the four others none. No result fails a
  line. Of the 68 new ends of `tangled` that are converged, 14 have a lower point within 1e-4,
  by 3.3e-9 at the most, and of the 29 of `shared` and `coupled` none has;
- the staying results of the first 20 of those seeds of `tangled`: of 109 that are converged, 22
  have a lower point within 1e-4, by 6.8e-10 at the most;
- seeds 20,000,000 to 20,000,039 of `tangled`, on which the maintainer had found that the rule
  of the plan, without the last kind of move and with a pull of the wrong sign left as it is,
  takes results to converged points that are no minima: 12 of the 18 that it leaves there end
  so. As it is built the rule leaves 22, and the judge finds no lower point within 1e-4 of any
  of the new ends. That was the judge before its correction;
- the rule of the plan on 32,000 problems of the four families, seeds 100,000 to 102,999 of
  each and 200,000 on, where of 673 saddles that `b879d2a` verifies at the start none is
  verified and all 8,235 other starts that it verifies are the same in every number; and on
  55,800 starts of the seven older families, of which 377 leave, 341 of them results with a
  lower point beside them, 18 of kind A and 18 of kind B, by the judge before its correction;
- the recovery of order 1 and the pinned one of section 18.2 and the case of order 16, with
  the rule of the plan: every digit as before. The proof holds at the end of each, so that
  nothing was searched, and their times say nothing of what a search costs.

**What the review of the change found**, on 2026-12-24 and before any case was run. Three
reviews read the change as it was first committed, at `f51a4e8`: one of its physics, one of
its code, and one that was asked to break it on problems of its own. What they found is
corrected in the commits that follow, and the figures of "What had been run", above, are those
of the rule before that.

- *A search that ended before it began.* Restoring the constraints takes a part of a move
  back, and a part of which more than half is taken back is no trial. But restoring moves the
  start of the move as well: where the point is off a constraint that the move keeps to, by
  up to the 1e-7 that a constraint may be off, and where an inequality whose margin is known
  only coarsely is met from inside by twice that. This was charged to every part. The
  shortest part is 2**-30 of the move, so that it was no trial wherever the start was moved by
  more than 2**-31 of the move, 2.3e-10 for a move of half a range, and the search ends with
  the first part that is none. Two of the reviews found it independently. The first example
  with one more variable, `w**2 / 2 + 1e-7 b w` added to its cost, stayed converged 1e-9
  beside its saddle from a start 1e-9 inside its bound. The third example stayed converged
  at its start beside an inequality that holds nothing, `r + 1e6 w**2 / 2 >= 0`, in variables
  that are 1/2 there. On the seeds of the review of the physics, from 30,000,000 on, 90 of
  112 searches of `coupled` ended so, 96 of 241 of `tangled`, 58 of 478 of `shared`, 12 of
  201 of `weak` and 4 of 40 of `saddle`. What restoring the start takes is now not charged
  to a part, and the two examples are tests.
- *Steps to the least that were taken back one by one.* The review that was asked to break
  the rule found, by search, a problem of the kind of the last example with five variables,
  of which two curve upward, by 1 and by 148, and are coupled to a third by 1e-10 and 2e-8.
  `b879d2a` verifies it after one step, 7.0e-6 above its least. As the rule was first
  committed it made the step to the least along the first of the two directions, and the
  ordinary step that followed took all but one part in 240 of it back: every pair of steps
  was lower than the one before, the refinement had not ended after 300 steps, and it ended
  at the least after 2,381. The steps to the least along several directions are now made
  together first, and it ends there after 2. The problem is a test. The ordinary step is as
  it was.
- *A call of the batteries was judged by the cost of its new end itself*, which the paragraph
  on such a call has, above.
- *Tests that passed with a part of the rule changed.* The review of the physics changed 52
  parts of the rule, one at a time, and the tests failed on 42. Two of the ten others change
  nothing that the rule gives. The eight are now held by tests: the eight errors at which a
  curvature counts as one upward, from both sides, the curvature in the drift of a trial, the
  rounding of the products in the error of a curvature, and an equality in a search, of which
  there was no test: its multiplier of either sign, that a move keeps to it where its gradient
  depends on another, and that it is violated from above as from below.
- *A sentence that said too much.* A multiplier of the wrong sign counts as zero in the slope,
  and in the Lagrangian that a trial is measured by. The second derivatives keep it, which
  rule 2 and the docstring of `_falling_moves` now say. The review found no result that it
  changes.
- *Two searches of one neighbourhood.* This one was found after the corrections, on the
  seeds of "What had been run". With the first of them, three results of `box` and one of
  `saddle` on seeds 100,000 to 100,999, none of them a saddle, move by 1.1e-8 to 6.8e-8 to a
  point whose own cost is lower by 1e-17 to 3e-15. The script failed the three of `box` as
  ending higher, by 6e-22 to 2e-17 where 1e-22 counts, and passed the fourth as lower by
  7e-18. In each of the four the lowest feasible point that the judge found beside either end
  is within 1e-7 of both ends: the differences were those of two searches of one
  neighbourhood. With such a point counted beside both ends, as the bar now has it, all four
  are of kind B: left for a point that is as good.
- *New ends that the judge could not bring onto their constraints.* Found in the same way.
  Three results of `box` on those seeds, 100153, 100222 and 100648, are of starts that are
  saddles by the numbers drawn, which `b879d2a` verifies 1.3e-12 or less from the start and
  not at it, so that they are held to lines 2 and 3. Each leaves, for an end that violates a
  bound by 3e-23, 2e-17 and 2e-19, and the judge found no feasible point beside it: its
  steps onto the bound were shorter than the rounding of the variables. The script failed
  them as not to be measured. They left already as the rule was first committed, and the
  sample of "What had been run" had not been judged by the script as a whole. With the bound
  moved to the new end, as the bar now has it, two are results that had a lower point and the
  third, seed 100648, is of kind A: 9.9e-21 lower, where 1e-22 counts.

*The second review*, of the two commits of those corrections and on the same day, by the
same three. It confirmed the two corrections of the rule independently, on some 13,000
starts of its own seeds from 31,000,000 on: 49 results change with them, of which 44 end
with a lower
feasible point beside them in rational arithmetic and 5 within 1e-11 of where they were. What
it found is corrected in the commits that follow.

- *The move of a constraint to a new end credited a violation.* As it was first written the
  script moved the constraints to any new end that violates one within 1e-7 and has no
  feasible point beside it. The review gave it `x0 + x1` over `x1 / 128 >= 1 / 512` with the
  least, `(0, 1/4)`, as the old result and `(0, 1/4 - 5e-6)` as the new end, which violates
  the bound by 3.9e-8 and has a cost that is lower by the multiplier, 128, times that. The
  script passed it as a result that had a lower point, where a right result is lost. The
  constraints are now moved only for a violation of rounding, as the paragraph of the bar
  has it, and what is beside the old result is taken from the problem before the move.
- *A call of the batteries was not measured so.* `judged_call` now takes the same steps as
  `judged_leaving`, for a problem that is not quadratic in the models at both ends.
- *Tests that passed with a part changed*: of the rule, the sign of the step together and
  the eight errors between 8 and 9, and of the script, five parts of how the two ends are
  measured. Each is now held by a test.
- *Numbers of two comments of tests* and *the example of a result that ends not converged*,
  which this section gave as one of kind A: by the script it is a result that had a lower
  point, as "What the rule does not do" now says.
- *What it found again on problems of its own* is in "What the rule does not do", below: the
  second example in two other forms, steps that each lower the cost by rounding, and a result
  that ends a little higher in its own cost. It also counted, on its seeds, the searches
  whose first part is no trial, which then end at once: 500 of 701 of `weak`, 252 of 478 of
  `shared`, 157 of 1,354 of `tangled`, 155 of 206 of `curved` and 137 of 188 of `mixed`. On
  fewer seeds it asked why, of 521 such searches of five families: in 321 the start of the
  move itself is not restored, and in 154 the first part is restored and taken back. Two of
  the 521 have a later part that is a lower point: one 5.7e-8 lower and 2.2e-6 away, and one
  1.15e-13 lower, where the noise is 1.0e-13, and 6.3e-8 away. Both results stay converged.
  The rule was left as it is there: it ends a search with the first part at which the
  constraints are not restored. The counts are in a comment on issue 129.

*The third review*, of the commits of the second and on the same day, found no fault in what
the script computes. It asked for tests of three more of its parts, which it now has, and
found the docstring of `is_off_by_rounding` to say too much and sentences of this section to
give a range too narrow or counts that disagreed. It left one question open: whether a move
for rounding can credit a new end by more than counts in the four families. *The fourth
review*, of the commit of the third, found one assertion of a test that could not tell the
feasible point beside an old result from the result, and two sentences of this section that
named the wrong quantity or the wrong script.

With the corrections of the rule the samples of "What had been run" were made again.
`tangled`, `coupled` and `shared` were judged by the script as it now is, and the bullet of
the four families says which script judged each of them. No result fails a line by the
script as it now is.

- `tangled`, seeds 9,000,000 to 9,000,299: 95 results leave where 72 did, 94 of them results
  with a lower point beside them and one of kind A, the one that there was. Of the 81 new ends
  that are converged 15 have a lower point within 1e-4, by 3.3e-9 at the most, and of the 457
  results that stay converged on the first 100 seeds, 53, by 1.7e-8 at the most.
- `coupled`, seeds 9,000,000 to 9,000,149: 4 leave, each with a lower point beside it. Of the
  491 results that stay converged on the first 100 seeds 58 have a lower point within 1e-4,
  by 4.5e-9 at the most.
- `shared`, 500 seeds: the 27 results that left leave, with the kinds that they had. Of the 584
  that stay converged on the first 100 seeds 13 have a lower point within 1e-4, by 3.1e-9 at
  the most, and the largest fall that counted as none is 2.9e-6, at the result of seed
  9000054 that "A limit of the correction" in section 13.7 has.
- `weak`, 300 seeds, `curved` and `mixed`, 200 each, and `sloped`, 100: the same in every
  number as before the corrections.
- The four families, seeds 100,000 to 100,999: the 50 starts that are saddles and that
  `b879d2a` verifies are left as before, 38 for a converged end and 12 for one that is not.
  Four other results change with the corrections, the three of `box` and the one of `saddle`
  that are of kind B, above. `box` was judged as a whole by a working copy of the script
  from before it moved a constraint to a new end: of its 1,000 results 972 are the same in
  every number, 8 are
  saddles that are left, 14 left a result that had a lower point, 3 are of kind B, and 3
  were not to be measured. By the script as it now is, which judged those three one by one,
  two of them had a lower point and the third is of kind A, as "New ends that the judge
  could not bring onto their constraints" has it. Of the 23 new ends of `box` that are
  converged 7 have a lower point within 1e-4, by 2.1e-10 at the most. Of 51 results that
  stay converged on its first 100 seeds 10 have one, by 7.2e-9 at the most, and of 2 more
  the judge found no feasible point or failed. `saddle` was judged as a whole at `768bd2f`,
  where the script moved a constraint to a new end for any violation within the tolerance:
  961 the same in every number, 35 saddles that are left, 3 results that had a lower point,
  one of them measured with a constraint moved to its new end, and 1 of kind B. The first
  400 seeds of each of the four were judged as a whole by the script as it now is. `box`:
  384 the same in every number, 5 saddles that are left, 9 results that had a lower point
  and 2 of kind B. `saddle`: 386, 10, 3 and 1. `plain`: 388, 5 and 7, with none of kind B.
  `two`: 399 and one result that had a lower point.

**What the first rehearsal found**, on 2026-12-24 at `bfc8424` and before any case of the bar
was run. Every seeded case was run at its full size on seeds from 10,000,000 on, and the
batteries on seeds of their own.

| Case | Results | The same in every number | Left | Fail a line |
|---|---|---|---|---|
| The batteries, on other seeds | 16,830 calls | 16,829 | 1, for a point that is as good | 0 |
| `sloped`, 300 seeds | 1,800 | 1,800 | 0 | 0 |
| `two`, 3,000 seeds | 3,000 | 3,000 | 0 | 0 |
| `plain`, 3,000 seeds | 3,000 | 2,935 | 65: 28 starts that are saddles and 37 results that had a lower point | 0 |
| `box`, 3,000 seeds | 3,000 | 2,914 | 86: 31 starts that are saddles, 46 results that had a lower point, 3 for a lower end and 5 for one that is as good | 1 |
| `saddle`, 3,000 seeds | 3,000 | 2,838 | 162: 122 starts that are saddles, 28 results that had a lower point and 11 for an end that is as good | 1 |
| `tangled`, 1,500 seeds | 9,000 | 8,430 | 570: 533 results that had a lower point and 37 for a lower end | 0 |
| `coupled`, 2,000 seeds | 12,000 | 11,931 | 69: 67 results that had a lower point and 2 for a lower end | 0 |
| `curved` and `mixed`, 3,000 seeds each | 18,000 each | All | 0 | 0 |
| `weak`, 12,000 seeds | 72,000 | 71,952 | 48: 15 results that had a lower point, 21 for a lower end and 12 for one that is as good | 0 |
| `shared`, 40,000 seeds | 240,000 | 238,149 | 1,850: 1,372 results that had a lower point, 45 for a lower end and 430 for one that is as good. One more start raises with both modules | 3 |

No start of the four families that is a saddle was verified at its start. Five results failed
a line, each by a move of the search that is shorter than 1e-7, and each was worked by hand:

- *`box` 10001172*, line 3. At `b879d2a` it is converged, at a cost of -1.5426e-15, with
  nothing lower within 1e-4. With the change it ended not converged, 8.8e-9 away, with the
  message that no step lowers the minimized quantity. By the feasible points beside them the
  two ends are as good. The search made a step to the least of the model, of 1.6e-8 along a
  direction of curvature 1, and the moves that followed were refused, which is issue 129.
- *`saddle` 10001439*, line 3. Converged at `b879d2a` and with the change, 2.0e-8 apart and
  as good by the feasible points beside both. Beside the new end the judge found a point
  5.9e-21 lower, where 8e-23 counts, so that the end did not pass as one with nothing lower.
  The step was of the same kind, 7.0e-8 long.
- *`shared` 10012808, start 3*, line 2. The cost is `x0 (1/2 + x0 / 2 - 2 x1)`, least at a
  corner of two constraints, `x0` = 9.5e-8, where it is -1.64e-14. The old result is the
  start, at `x0 = 0`, 9.5e-8 from that corner in each variable and outside the first
  constraint by 3.4e-8: right, to within 1e-7. The new end is 3.0e-8 from it and meets the
  constraints, and is 1.08e-7 from the corner: the lowest feasible point within 1e-7 of it
  is 1.1e-15 higher.
- *`shared` 10016320, starts 3 and 4*, line 2. The cost is `x0 (3/2 - 2 x1)`, with `x0` at
  most 3e-8 beside its limit at zero, and the old result, the start, is no minimum: the cost
  is least at `x1 = 1`, -1.5e-8, and the judge finds a point 6e-12 lower within 1e-4. The
  search went to `x0` = 3e-8, 3.6e-15 lower for start 3, and the ordinary step that followed
  put `x0` back on its limit and `x1` onto a constraint. The end has the cost of the start
  again and is 2.3e-8 and 4.0e-10 from it, and the lowest feasible point within 1e-7 of it
  is 1.4e-15 and 2.4e-17 higher than that beside the start.

Line 7 reported one thing more. Of the 520 new ends of `tangled` that are converged, 64 have
a lower point within 1e-4, by 2.1e-6 at the most, where the samples had 3.3e-9. Fourteen of
the 64 are not stationary: at the end itself, more than 1e-4 of the gradient is balanced by no
multipliers of the right sign. Six of them are the six starts of seed 10000116, which leave
their saddle and end with a slope of 0.016 along their constraint. Two faults meet there.
The ordinary step takes that point for stationary, at `b879d2a` too, where a coupling of
1.4e-19 to a level direction hides the curvature and the slope of the direction beside it:
the way of the first example of the issue, with a curvature above zero. And the search,
which makes the step to the least along that direction, ended at once: the shortest part of
the move takes a variable off its limit by 2.3e-11, less than the 1e-9 within which a
variable is put on its limit, the variable was put back, restoring the constraint took the
rest of the part back, and a part that is no trial ended the search. The other eight are on
four seeds, and the two that were looked at each have a constraint with terms of 1e5 to 1e7
whose gradient is a difference of such terms. Over all 9,000 starts of that case, 147 of the
7,045 ends that are converged at `b879d2a` have more than 1e-4 of the gradient unbalanced, and
152 of the 6,995 with the change: 138 are the same end, one is unbalanced at both of two
different ends, 8 were unbalanced before and are not now, and 13 are new, on five seeds where
the old result stayed on its start. The measure is
taken at the end itself, where the multipliers of a result are those of a point within 1e-7,
and it was not decided how many of the 147 are a fault. The ordinary step is issue 135.

*What the maintainer decided*, on that day and with the first two failures at hand, which a
version of the rule that the maintainer had written from its text lost too:

1. A step to the least along the directions that curve upward is made only where it moves
   a scaled variable by more than 1e-7, whatever the slope comes from. The change of
   2026-12-24 had made that 1e-9. Directions that curve downward or are level keep their
   short steps.
2. A fall counts from the lowest feasible point that is known within 1e-7: the point, the
   point of the proof, and the end of the short step that 1 no longer makes.
3. At each part of a move that is longer than 1e-7, one Newton step along the directions
   that curve upward, kept if it is lower. The second example with every variable from 0 to
   1 goes into the tests and into the table of line 5, and the saddles of a family of it are
   counted for the record, with no line.
4. The lowest point over all the moves is taken, after the step along all upward directions
   together, and a refinement ends after 30 steps that come from a search, with the message
   of its limit of steps.
5. What the judge finds beside the two ends of a result is pooled at every radius.
6. The search is timed again at the end point of section 19.2, with the step of 3.

The three other failures were found after that decision. The first of them has the cause of
the first two, and 1 settles it. The two of `shared` 10016320 are not reached by 1 to 4, and
one more part was added to the search for them, which is in the rule above: a step that gets
nowhere is not taken where it takes a variable off its limit. It was first made wider, for
every trial that leaves a variable within 1e-7 of the limit it was on. On the sample seeds
that kept the six starts of one problem of `shared` on a result which the rule rightly
leaves, for a point 5e-8 lower where one variable is 5e-8 off its limit and another has moved
by its whole range, and it was narrowed to steps that get nowhere.

A part for the six results of `tangled` was tried and left out: to pass over a part of a move
that a limit takes back, in the place of ending the search there. The Newton step of 3
settles those six without it, from a trial of another move. On the 64 new ends of `tangled`
that have a lower point, the rule ends elsewhere than it did on 48 without that part and on
49 with it. The two differ on five results besides those six: with the part four end 4.5e-8
to 9.4e-8 lower, and one goes to the 30 steps of a search and ends not converged after 114
steps, where it is converged after 10 without. On the sample seeds the part changes three
results of 10,000. One start of `weak` is moved 1.3e-10, to a point that is as good. And
start 5 of seed 9000010 of `curved` and of `mixed`, which is one problem, leaves a result
that has a lower point within 1e-4 for a converged point 2.2 lower, 0.87 of the range of a
variable away, with nothing lower beside it: without the part that result stays as it is at
`b879d2a`. A move that takes a variable off its limit along a constraint that it keeps to is
therefore still not searched from its shortest part, which "What the rule does not do" has,
and the part is proposed to the maintainer for a change of its own. The maintainer decided
on 2026-12-25 that it stays out of this change, and it goes to an issue with these figures,
which is issue 136.

*What the rule as it now is was tried on before it was built*, in a scratch copy of the
package, on seeds that the bar does not use:

- the five results that failed: each is the same in every number as at `b879d2a`. The six
  starts of seed 10000116 of `tangled` end converged 3.5e-4 lower than where they ended, with
  the gradient balanced to 5e-12;
- the second example with every variable from 0 to 1: converged at -1.1052852632e-8 with the
  multiplier 4.4210570526e-7, through `refine` and through `optimize`, which is what the
  table has. On seeds 100,000 to 100,399 of `bent`, 341 starts are saddles, and the
  refinement is converged at the start of 9 of them at `b879d2a` and with the change as it
  was, and of 1 with the Newton step;
- the problems of the reviews on which the change as it was went wrong. The one that took a
  step along a level direction at every step, 300 of them for a gain of 8.1e-18, converges
  in 2 steps at -7.196e-7, where SLSQP ends from its start. Of the 600 starts of that review's family on
  which 25 went to the limit of steps, none does, and one takes more than 30 steps, 38 where
  `b879d2a` takes 37. The result that ended higher in its own cost ends lower;
- the four families on seeds 100,000 to 100,399 of each, judged by the script: of `box` 386
  are the same in every number, 5 starts that are saddles are left, 8 results that had a
  lower point are left, and one fails as not to be measured, which is below. Of `saddle` 13
  leave, of `plain` 12 and of `two` 1, and none of them fails. No right result is lost, and
  no start that is a saddle is verified;
- the seven older families on the seeds from 9,000,000 on that the change as it was had been
  tried on. Of the 1,800 starts of `tangled` 96 leave, 94 of them results that had a lower
  point and 2 for a lower end. Of the 3,000 of `shared` 21 leave, 11 that had a lower point
  and 10 for a lower end: the six starts of one problem that the change as it was moved
  5.5e-8, for a point that is as good, are the same in every number as at `b879d2a`. Of the
  900 of `coupled` 4 leave, each a result that had a lower point. The 900 of `weak` and the
  600 each of `curved`, `mixed` and `sloped` are the same in every number. No result fails a
  line. These and the four families were judged with the prototype while it still had the
  part that was then left out, and the rule as it is was compared with that prototype start
  by start: the two differ on the three results that the paragraph above names, which the
  rule as it is leaves as they are at `b879d2a`.

After it was built, the tests of `tests/test_active_set.py` and of `tests/test_optimization.py`
were run on 121 copies of the module with one part of the search altered in each, and those
of the scripts on 25 copies with one part of what this section changes in them altered: a
test fails on every one.

*One result of that sample is not to be measured.* `box` 100153 is converged at `b879d2a` 1e-15
from its start, which is a point with a lower point beside it. With the change as it was
rehearsed it ended not converged, at -9.140722069e-3. With the Newton step it is converged,
half the range of a variable away, at -9.140722267e-3, with the gradient balanced to 1.8e-14
and nothing lower within 1e-4. That end violates its curved bound by 1.6e-11. The terms of
that margin are 1,676, and the refinement takes a margin for restored within 64 rounding
errors of its terms, 2.4e-11 here, where the script takes 8 of them for rounding. Raising `v`
by the violation gives an exactly feasible point. The judge does not find it: its first step
onto the bound leaves the bound on one `u` beside it violated by 2.7e-23, and the step that
would mend that, 4.1e-18, is shorter than the spacing of a variable near 1/2. That is the
limit which "A new end that violates a constraint by rounding" names, met at an end whose
violation the script does not take for rounding, and by that paragraph the result fails as
not to be measured. With the prototype on the seeds of the rehearsal, 296 results of `box`,
`saddle` and `plain` leave, 20 of their new ends violate a constraint by more than the script
takes for rounding, and the judge has a feasible point beside 19 of them: the one without is
not converged. How the bar is to take such an end was put to the maintainer on 2026-12-24,
before the second rehearsal. The maintainer decided on 2026-12-25 that the script takes
the refinement's own allowance, with the terms as the refinement counts them. With it the
bound is moved to the new end of `box` 100153, and the result passes as one that had a
lower point, 9.1e-3 lower.

*`bent` has such ends more often, and no line is asked of it.* With the library and the script
as they were committed at `8639c6b`, of the 400 starts of `bent` on seeds 100,000 to 100,399, 366 are the
same in every number, 8 starts that are saddles and were verified are left, 24 results that
had a lower point are left, one saddle is verified at its start, and one result is not to be
measured: seed 100000, whose new end is converged at -1.6656e-7 and is off its bound by
1.24e-13. The refinement is told that the variables of this family run from 0 to 1, counts
the terms of that margin as 1,378 and allows 2.0e-11, where the script counts them from the
start, as 1.0, and takes 1.3e-14 for rounding. The sixth review worked that end and two more
that it found on 240 fresh seeds in closed form: each is a minimum of its problem. On 700
other seeds the seventh review counted 354 converged ends, 72 of them not the same as at
`b879d2a`: 50 of those are off their bound, and 28 by more than the script takes for
rounding, by 1.2e-10 at the most. The maintainer had asked that the
saddles of such a family be counted for the record, without a line for them. The change as it
was committed first held the other starts of the family to lines 1 to 3, which the judge
cannot do for a family posed in this way, and the script now asks no line of `bent`: a result
that the lines would fail is listed, and the case does not fail for it. Since the script takes the
allowance of the refinement for rounding, by the maintainer's decision of 2026-12-25, the bound
is moved to the new end of seed 100000, and that result is listed as one that had a lower
point, 1.7e-7 lower.

**What the sixth review found**, on 2026-12-25, of the change as it was committed after the
first rehearsal, at `8639c6b`, and before any case of the bar was run. One review of its
physics, one of its code, and one that was asked to break it on problems of its own. None
found an error in what the changed search computes as its rule says. What they found:

- *The other minimum of the last example was misplaced*, in the table of examples, in a
  comment of the script and in two tests: for `u` above zero it was put where `v` is on its
  limit, which is the minimum of the example without its coupling and no minimum of the
  example. The test of the example asked for `v` on its limit, and would have refused the
  minimum that there is. Worked in 50 digits, that one has `v` 6.4280e-7 short of its limit,
  a cost 1.4454e-14 above the least and a multiplier 4.4210569056e-7. The test takes either.
- *Six parts of the changed search that no test held*: each now has one.
- *`bent` failed the script*, which the paragraph above has, and five sentences of this
  section said more than was so or summed wrongly.
- *The threshold of 1e-7 was asked of a step after the limits had cut it.* The third review
  took the sixth example and put the upper limit of `b` 5e-8 beyond its start. The model
  has its least 1/10 along `b`, the limit cuts that step to 5e-8, and the change took it
  for a step that moves no variable by more than 1e-7: the start was converged again, as at
  `b879d2a`, where the change as it was rehearsed ends at the least, -5.05e-9. The step
  was then counted as the model gives it, and that example ends at its least. This is a
  reading of the maintainer's first point, whose two results were steps that the model
  itself gave as 1.6e-8 and 7.0e-8, and is put to the maintainer with the pull request.
  The seventh review found what that counted too much, below.
- *What the Newton step, the lowest point and the 30 steps cost*, which is in "What the rule
  does not do", below, and *a right result that is lost*, which is there too and was put to
  the maintainer.

On seeds of their own the reviews ran the committed script against `b879d2a`: 22,200 starts
of `shared`, 3,600 of `weak`, 900 of `coupled`, 300 of `tangled`, 200 of `plain`, 150 of
`saddle` and 120 of `box` by the review of the physics, with no result that fails a line and
no start that is a saddle verified.

**What the seventh review found**, on 2026-12-25, of the fixes of the sixth, at `fff6b88`,
and before any case of the bar was run. The review of the code found nothing that had to be
fixed. The review of the physics found one fault, in the fix of the threshold:

- *The 1e-7 was also asked of what a limit forbids.* As the model gives it, a step to the
  least has a component along each open variable, also along one that is on a limit, which
  it may take past the limit. No move has such a component, and with it a step was taken
  for one that counts where no variable moves that far and none comes onto a limit. The
  review's case is `p x + x**2/2 + x y/2 + 3 y**2/20` over `x >= 0`, from `x` = 0 with `y`
  on its lower limit, 0, and `p` = -1.6e-8. Its least is at `x` = 1.6e-8, so that the start
  is a right result, and it is converged at `b879d2a` and at `8639c6b`. The model has its
  least at (9.6e-8, -1.6e-7), and at `fff6b88` the start was left for a point 1.2e-8 away,
  which the script of the bar fails by line 3. That is the kind of the two results of the
  first rehearsal that the threshold is for. The step is now counted without what would
  take a variable on a limit past it, and as before without the cut of a limit further
  along: the start of the case is kept, and the sixth example with a limit 5e-8 beyond its
  start still ends at its least.
- *How often.* Between `8639c6b` and `fff6b88` the review found no start that differs among
  39,800 of the twelve families on seeds of its own, one among 5,000 of the generator that
  the sixth review had made to break the change, of the kind that the fix of that review
  is for, and 761 among 10,000 of a generator that it made for this fault. On 759 of those,
  `fff6b88` left a converged result
  for a converged point within 1e-7. With the step as it is counted now, none of those
  10,000 starts differs from `8639c6b`, and none of 14,200 starts differs from `fff6b88`:
  10,400 of the sample seeds of this section, 3,200 of seeds around the five results that
  failed in the first rehearsal, and 600 of `tangled` around seed 10000116, of which
  line 7 reported in that rehearsal.
- *Smaller.* A comment of a test gave 9% for 6.7%, two figures of this section were cut
  where they should be rounded, and one sentence on a variant of the second example could
  be read wrongly. Two counts of the sixth review that no log carries are taken out of this
  section, and a third is given as the seventh review counted it.

What the review reported outside its commit is in "What the rule does not do", below: what
a limit leaves of a step to the least, and a judge that measures two ends from two points.

**What the eighth review found**, on 2026-12-25, of the fix of the seventh, at `86e2d18`,
and before any case of the bar was run. Neither the review of the code nor that of the
physics found a fault in the code. On 20,000 random models the second compared the moves
and the short step of `_principal_moves` with those that it computed from the rule by a
linear solve: none differs, where `fff6b88` differs on 1,882 and `8639c6b` on 2,728. Two
things were corrected:

- *The test of the fix had the variable on its lower limit only.* A copy of the code in
  which the two counts leave out what a limit forbids at the lower limit alone passed all
  558 tests of `tests/test_active_set.py`. The test now has the mirror of its case at the
  upper limit, and fails for that copy and for one that does the same at the upper limit
  alone.
- *Smaller.* The 14,200 starts above were described without the 600 of `tangled` that are
  among them.

Outside its commit the review found that a step to the least which a limit cuts short can
end as polish, which is in "What the rule does not do", below. It also put the seventh
review's case with `p` = -7e-8, which is in that list too, to the script of the bar: the
script passes it, as a result that was left for one that is as good.

**What the ninth review found**, on 2026-12-25, of the fixes of the eighth, at `078e09e`,
and before any case of the bar was run. Neither review found a fault in the code. Two
things were corrected, in a tenth round that the maintainer allowed:

- *The test passed for a copy that takes a step with any forbidden component for no move.*
  In each of its cases in which a limit forbids a component of the step, what the limit
  leaves is less than 1e-7. A copy of the code whose two counts are zero wherever a limit forbids a
  component of the step passed all 558 tests of `tests/test_active_set.py`, and differs
  from the rule on 5,335 of 20,000 random models of the review. The test now has the first
  variable on the limit that forbids its 9.6e-8, with the second in the middle of its
  range: what is left is 1.6e-7 along the second variable, and is a move. That copy fails
  it.
- *Smaller.* The 49 starts of "A step that a limit cuts short can end as polish", below,
  were split into 27, 21 and 1 from figures printed to three digits. In full precision the
  review counts 33, 15 and 1. And a comment of a test gave "which is no polish" as the
  reason for a move, in the words that the docstring lost with the eighth review. It is
  true of the case of that test, where the cost falls all along the move, and is taken
  out all the same.

**What the second rehearsal found**, on 2026-12-25 at `078e09e`, on the seeds of the first
and before any case of the bar was run. No case failed. The maintainer had set that a
result which comes out the same in every number as in the first rehearsal needs no new
search by the judge. A scratch script, which is not in the repository, refined every start
with the module of `b879d2a`, with that of `bfc8424`, which the first rehearsal judged, and
with the change. It passed by each result that is the same in every number as at `bfc8424`,
and sorted every other by the functions of `optimizer_left_results.py`, as that
script was at `078e09e`. The five results that failed the first rehearsal are each the same
in every number as at `b879d2a`, and none of them was passed by.

| Case | Results | As in the first rehearsal | Not passed by | Of those that were not passed by |
|---|---|---|---|---|
| `box` | 3,000 | 2,946 | 54 | 6 the same as at `b879d2a`, 16 starts that are saddles left, 32 that had a lower point |
| `saddle` | 3,000 | 2,869 | 131 | 12 the same, 96 starts that are saddles left, 22 that had a lower point, 1 of kind B |
| `two` | 3,000 | 3,000 | 0 | |
| `plain` | 3,000 | 2,950 | 50 | 21 starts that are saddles left, 29 that had a lower point |
| `sloped` | 1,800 | 1,800 | 0 | |
| `tangled` | 9,000 | 8,600 | 400 | 374 that had a lower point, 26 of kind A |
| `coupled` | 12,000 | 11,956 | 44 | 42 that had a lower point, 2 of kind A |
| `curved` | 18,000 | 18,000 | 0 | |
| `mixed` | 18,000 | 18,000 | 0 | |
| `weak` | 72,000 | 71,972 | 28 | 6 the same, 6 that had a lower point, 13 of kind A, 3 of kind B |
| `shared` | 240,000 | 239,393 | 607 | 445 the same, 147 that had a lower point, 5 of kind A, 9 of kind B, 1 that raised with both modules |
| The batteries | 16,830 calls | | 16,830 | 16,829 the same in every number, 1 of kind B |

Together these are 399,630 results. Of the 1,314 results that were not passed by, 469 are
the same in every number as at `b879d2a` and one raised an error with both modules. The
other 844 left or are starts that are saddles. None is of kind C, and no start of the four
families that is a saddle is verified at the start. For line 7: of the new ends that are
converged and were judged, 3 of 39 of `box`, 18 of 79 of `saddle`, none of 48 of `plain`, 29 of
356 of `tangled`, 2 of 42 of `coupled`, none of 22 of `weak` and 10 of 161 of `shared` have
a lower point within 1e-4, by 3.9e-9 at the most. The largest fall that counted as none
between the two ends of a result is 3.6e-8, in `weak`, and the most that a new end is above
the old one 2.4e-14, in `shared`. Of the 3,000 starts of `bent`, which is run for the
record, 2,678 are the same in every number, 71 starts that are saddles are left, 2 saddles
are verified at the start, 229 results that had a lower point are left, and 20 were not to
be measured by the script as it then was.

*After the script took the allowance of the refinement*, at `b3f724f`, the results of those
seeds that the change of the script can touch were judged again, as the maintainer had set:
those that failed as not to be measured, of which the seeded cases had none, and those whose
new end violates a constraint by more than the script took for rounding before. A scratch
script found 100 such results among those that leave in the eleven seeded cases. It judged
334 others with them, whose old result violates a constraint and whose new end violates one
at all, since the script may measure those on a problem that is moved. Of the 434, 390 had
a lower point, 28 are of kind A and 16 of kind B. None fails, none is of kind C, and three
are measured with the constraints moved to the new end. The batteries, run again, gave what
they had given: 16,829 calls the same in every number and one of kind B. Of `bent`, 170
results were judged again. Of the 20 that were not to be measured, 19 are now results that
had a lower point. One, seed 10000770, is still not to be measured: with the bound moved to
its new end the judge finds no feasible point beside the old result, which is off that bound
by 1.3e-12.

**What the tenth review found**, on 2026-12-25, of the fixes of the ninth and of the two
changes of the script that the maintainer had decided, at `b3f724f`, and before any case of
the bar was run. It read those three commits alone, as the maintainer had set. Neither
review found a fault in the script or in the tests' values. What was corrected, in the
eleventh round that the maintainer had allowed for it:

- *The test passed for a copy that leaves what a limit forbids out of the count for the
  last variable alone.* Wherever the first variable was on a limit in the test, what the
  limit forbids of it was 9.6e-8 or 8.6e-8, which counts neither way. The test now has its
  case with the two variables exchanged, at the lower limit and at the upper, and that copy
  fails it.
- *Sentences that kind C had left as they were.* Two sentences of "What the rule does not
  do" still said that a right result which is left where the moves are refused fails line
  3. They say now when that was so.
- *Smaller.* The record of the ninth review said of every case of the test with a
  variable on a limit what holds of those in which the limit forbids a component. The
  message of commit `62cf23e` says the same and stays as it is. And the paragraph "A new
  end that violates a constraint by rounding" now says where the allowance of the
  refinement is taken, and that its counts of what a move credits are of the rule before
  that allowance.

**What the bar found**, on 2026-12-25 at `673c44c`, run once and with every case made to its
end. Two results fail line 2, both of `shared 8000 40000`, and every other line is met. The
two were worked by hand, below, and went to the maintainer, who accepted both on
2026-12-26, as they are recorded: "What the maintainer decided of the two results" has it,
below. Each was worked twice, with exact arithmetic for its costs and margins: by whoever
ran the bar, and by a reader who had the two lines of the log and none of the scripts of
the first working. The two workings agree, and their scripts are not in the repository.

| Case | Results | The same in every number | Left, or starts that are saddles | Of those | Fail |
|---|---|---|---|---|---|
| `sloped`, seeds 0 to 299 | 1,800 | 1,800 | 0 | | 0 |
| `two`, 0 to 2999 | 3,000 | 2,999 | 1 | 1 start that is a saddle left | 0 |
| `plain`, 0 to 2999 | 3,000 | 2,917 | 83 | 28 starts that are saddles left, 55 that had a lower point | 0 |
| `box`, 0 to 2999 | 3,000 | 2,899 | 101 | 31 starts that are saddles left, 69 that had a lower point, 1 of kind B | 0 |
| `saddle`, 0 to 2999 | 3,000 | 2,846 | 154 | 131 starts that are saddles left, 22 that had a lower point, 1 of kind B | 0 |
| `tangled`, 0 to 1499 | 9,000 | 8,394 | 606 | 595 that had a lower point, 10 of kind A, 1 of kind B | 0 |
| `coupled`, 2000 to 3999 | 12,000 | 11,896 | 104 | 101 that had a lower point, 3 of kind A | 0 |
| `curved`, 0 to 2999 | 18,000 | 17,989 | 11 | 10 that had a lower point, 1 of kind B | 0 |
| `mixed`, 0 to 2999 | 18,000 | 17,999 | 1 | 1 that had a lower point | 0 |
| `weak`, 12000 to 23999 | 72,000 | 71,934 | 66 | 26 that had a lower point, 26 of kind A, 14 of kind B | 0 |
| `shared`, 0 to 7999 | 48,000 | 47,743 | 257 | 232 that had a lower point, 15 of kind A, 8 of kind B, 2 of kind C | 0 |
| `shared`, 8000 to 39999 | 192,000 | 190,818 | 1,182 | 1,026 that had a lower point, 79 of kind A, 75 of kind B, 2 that end higher by the script | 2 |
| The batteries | 16,830 calls | 16,830 | 0 | | 0 |

Together these are 399,630 results, and 2,566 results of the seeded cases are not the same in
every number: 191 starts that are saddles and are left, 2,137 results that had a lower point,
133 of kind A, 101 of kind B, 2 of kind C and the 2 that fail. No start raised an error. Of
the results that had a lower point, 39 are measured with the constraints moved to the old
result, 13 with them moved to the new end and 6 with both.

- *Line 1.* Every result that was not converged at `b879d2a` is the same in every number.
- *Line 2.* Two results fail it, `shared` 15554, start 3, and `shared` 23693, start 4. One
  more new end is above its old result by the feasible points beside them: that of `shared`
  28634, start 5, by 3.6e-15, which is less than the 2e-14 that count there. The logs list no
  other result that leaves with a new end above its old one.
- *Line 3.* No right result is lost. The two results of kind C, of the three that the bar
  allows, are starts 1 and 2 of `shared` 1947, worked by hand below. The batteries have
  none.
- *Line 4.* The four families have the 28, 31, 131 and 1 starts that are saddles which
  "The cases" gave, and none of them is verified at the start.
- *Line 5.* Each of the seven examples meets the table, and the test of the sixth passes.
- *Line 6.* The four recoveries of section 18.2, and the optimization of section 19.2 with
  its balance, print every digit that they printed in the eighth run of the bar of section
  13.7. That run was made at `0c73c4c`, whose library and coil scripts are those of
  `b879d2a`. The case of order 16 gives its result in every digit: no step, converged, and
  the same values, multipliers and ranges. The scratch harness that runs it also counts
  the calls of some functions of the refinement, and has 8 of `_solve` and of
  `_has_other_curvature` where it had 1 of each: seven of those of `_solve` are made by the
  proof that a point which passes the test is now asked for (`_held_point`), as a count of
  the callers shows. Of what
  `stage_two_coils.py compare` prints at the coils of section 19.2, three quantities of the
  plant differ from that run: `coil_coil_clearance` is 0.0726165 where it was 0.0726076,
  `coil_plasma_clearance` is 0.2377869 where it was 0.2377746, and
  `magnetic_field_strength` differs in its last two digits. A fourth,
  `closed_line_residue`, is new. The coils that the run keeps are those of the earlier run
  in every number. As the maintainer had set, the case was run on `main` at `6ce2832`,
  from a copy of its tree: with the coils that the branch keeps it prints the 52 lines of
  the branch, and from its own run of the problem it keeps the same coils in every number
  and prints what the branch prints of the optimization, of the comparison and of the
  balance. The lines of `stage_two_optimization.py steps` differ in times alone.
- *Line 7.* Of the 2,447 new ends that are converged, 110 have a lower point within 1e-4 with
  the constraints moved to them: 16 of 83 of `box`, 32 of 117 of `saddle`, 49 of 546 of
  `tangled` and 13 of 1,182 of `shared 8000 40000`, by 2.1e-6 at the most, in `tangled`.
  At 14 more the search failed or found no feasible point. Of the 4,451 results that stay
  converged on the first 100 seeds of each case, 155 have a lower point within 1e-4, by
  2.5e-8 at the most, in `curved`, and at 4 more the search failed or found no feasible
  point. The largest fall that
  the script counted as none is 9.7e-9 beside a new end and 4.6e-7 beside a result that
  stays, both in `tangled`. Between the two ends of a result it is 1.0e-4, in `weak`, at
  a result of kind B whose new end is 1.6e-6 lower and 1.2e-2 away: no new end of `weak`
  is above its old result at all.
- *The family `bent`*, for the record. Of its 3,000 starts, 2,688 are the same in every
  number, 85 starts that are saddles are left, 225 results that had a lower point are
  left, one saddle is verified at its start, seed 1745, and one result, seed 2635, is not
  to be measured: as with seed 10000770 of the second rehearsal, the judge finds no
  feasible point beside the old result once the bound is moved to the new end, and the old
  result is off that bound by 6.2e-12.

*`shared` 15554, start 3*, which fails line 2. Four variables, two equalities and an
inequality. At `b879d2a` it is converged after one step, at a point that is off the two
equalities by 1.0e-8 and 4.2e-8, within the tolerance of the refinement. With the change
the search finds a lower point from there and takes it: a step of 4.9e-6 to a point that
meets the equalities to 6e-16 and the inequality by 3.0e-11, is converged, and has a cost
6.5e-12 below that of the old result. The judge finds a lower point beside the old result
and has no feasible point at hand beside it, so that the script moves the two equalities to
the old result and measures both ends on that problem, as "An old result that violates a
constraint within the tolerance" has it, above. The new end is then off the equalities by
what the old result was off them. It lies in a corner, with its first variable on its upper
limit and the inequality 3.0e-11 from its bound, and within 1e-7 of it the moved equalities
and the inequality cannot be met with that variable left on its limit: to first order by
the first working, and by a bound in exact arithmetic of the second, which puts the
variable at least 4.55e-9 inside its limit. The lowest exactly feasible point that the judge
finds there has it 4.6e-9 inside, and the cost falls toward that limit at a rate of 1.0: the
point costs 4.6e-9 more than the one beside the old result, where 7.1e-14 counts. On the
problem as posed no feasible point is within 1e-7 of the old result, which the second
working proves in exact arithmetic. The judge measures the old result from a feasible point
2.2e-7 away, and the lowest point that it finds within 1e-4 of that is 6.5e-12 lower and
4.7e-6 away: it is the new end, to the 5e-10 of the judge's polish. No step of the
refinement raised the cost. The rise is on the moved problem alone.

*`shared` 23693, start 4*, which fails line 2. Two variables, with the cost
`x0 x1 - x1**2 / 2 - 0.75 x1` and the one constraint `x1 <= 1e-7`. The start,
(0.74999981, 0), is converged at `b879d2a` with no step. With the change the search takes
the step to the least along the direction that curves upward, (1.386e-7, 8.57e-8), which
moves `x0` by more than 1e-7 and is a move for that, and takes `x1` off its limit by less:
the cost falls from 0 to -8.2e-15. The next step (`_settling_step`) puts `x1`, which is
within 1e-7 of its limit, back on it, where the cost is 0 again, exactly. From there the
search finds nothing below the lowest value that the refinement has had, and the point is
converged, 1.386e-7 from the old result along `x0` and at the same cost. Line 2 compares the
lowest feasible points within 1e-7 of the two ends. Each has `x1` at 1e-7 and `x0` lower by
1e-7, at costs of -3.416e-14 and -2.030e-14, and that beside the new end is higher by 1e-7
times the 1.386e-7 between the ends: 1.386e-14, in exact arithmetic by both workings. Every
term of the cost is zero at both ends, so that the script counts next to no noise there, and
2.8e-28 counts. Both ends have a lower point within 1e-4, by 1.0e-11. The rise is of second
order in the tolerance of the refinement, between two points of one cost. The docstring of
`refine` names its cause among the exceptions to a quantity that does not rise: a variable
within that tolerance of a limit counts as on it, and putting it there may raise the
quantity by as much.

*`shared` 1947, starts 1 and 2*, the two results of kind C. One problem of two variables,
with an inequality and an equality whose gradients are opposite at (0.5, 0.75). The two
starts are within 3e-10 of that point, with scales of the cost of 0.01 and 100, and each is
converged there at `b879d2a` with no step. Along the equality the cost falls from there by
2.5e-13 within 1e-4, where 3.1e-10 and 3.5e-11 count as a fall with what the multipliers of
the two results can be: by the judge nothing is lower. The search takes a step of 4.5e-4
along the equality to where the inequality stops it, (0.49977634, 0.74955279), which is
2.2e-11 lower: less than counts. There the run ends not converged, with the message that
no step which the derivatives point to lowers the minimized quantity.

*What the maintainer decided of the two results*, on 2026-12-26. Both results that fail line
2 are accepted as they are recorded. Neither the library nor the script of the bar is
changed for them, and the bar is not run again. The maintainer had both run again on another
processor, with the numbers above. For `shared` 15554, start 3, that run has the nearest
feasible point 1.23e-7 from the old result, and nothing within 1e-3 of the new end lower by
more than rounding. On seeds from 40,000,000 on, with 6,000 problems of the four families
and 5,220 starts of the seven older ones, it has this: all 93 saddles that `b879d2a`
verifies at their start are left, no right result is lost, and no result that was not
converged changed. These figures are the maintainer's.

Three issues were opened on that day for what this section leaves:

- Issue 135 is the ordinary step, which takes a point for stationary with a slope left where
  a coupling of rounding size hides it. "What the first rehearsal found" has it.
- Issue 136 is what the search still leaves: the limit on the moves that are searched at a
  point with the times of "What a search costs", the part that passes over what a limit
  takes back, a step that a limit cuts short and that ends as polish, the saddles that
  stay, and the cause of `shared` 23693, start 4. For that result the maintainer tried a
  cure: to pass over every trial that takes a variable off its limit by 1e-7 or less,
  however far the other variables move. The start then has its old result again. But of
  30,000 starts of `shared`, on seeds 15000 to 15999 and 23000 to 26999, 38 results change,
  and 22 of them then keep a lower point beside them where the change ends converged with
  nothing lower. It is no repair, and its script is not in the repository. The issue also
  lists what a limit leaves of a step to the least, and kind C of line 3.
- Issue 137 is the judge and the script of the bar: `shared` 15554, start 3, where moving
  the equalities to the old result fails a better end, and what the reviews found of the
  two. The next change of the optimizer uses the same judge and begins with that issue.

A sentence of a docstring was false of `shared` 15554, start 3, and is corrected in the
commit that records this decision, which changes prose alone. The docstring of
`_lowest_point` put the start of the moves with the constraints restored within 1e-7 of the
point that the search is made for: restoring the constraints moves that start by 1.23e-7
there, as the trace of the second working has it. The field `to_beat` of `_SearchStart` was
called the lowest value known within 1e-7 of the point. It is that in this result. But the
value at the restored start is among those that it is the lowest of, so that the sentence
rested on the same clause, and it is reworded too. Step 3 of "The rule", above, had the
clause as well and is corrected with it. Without its docstrings, the syntax tree of
`src/bforge/_active_set.py` is that of `673c44c`, at which the bar ran, and no other file of
`src/` differs from that commit. `main` was taken in once more after the bar, at `559840a`,
which changes no file of `src/`.

**What a search costs.** A point that passes the test is asked for one proof more, and a
search is made only where that proof does not hold. The start of the moves is then tried
once, and the end of the short step where there is one, and every move in at most 31 parts,
each of them a restoration of the constraints and one evaluation of the minimized quantity
and of the margins. A part that is longer than 1e-7 has a Newton step besides: the gradients
of the quantity and of the constraints at the part, a restoration and an evaluation more.
Every move is searched, since the lowest point over all of them is taken. The recoveries of
section 18.2, the case of order 16 and the problem of section 19.2 search nothing, since the
proof holds at their ends, so that their times say nothing of what a search costs.

It was timed by hand on 2026-12-24, twice, at the end point of the problem of section 19.2
that the run of 2026-12-23 kept: 395 variables and 4 constraints. The proof took 0.5 s and
0.6 s and holds, and the rule makes no move there. Of the 394 directions that are open none
has a curvature within eight of its errors of zero, which is what a level direction would be:
the least is 0.0196, and all of them curve upward. Along that direction, searched both ways
with the functions of the library:

| | As the change was first built | With the Newton step |
|---|---|---|
| The derivatives of one point | 47 s | 79 s |
| A search, which ended where the Lagrangian rose | 23 trials: 3.0 s and 2.2 s | 24 trials and 16 Newton steps: 10.3 s and 11.6 s |
| All the parts of a move | 6.0 s and 4.0 s | 20.7 s and 14.9 s, of which 11.0 s and 9.1 s in the 23 Newton steps |

The two timings were hours apart on a machine that had other work, and the derivatives of one
point took 1.7 times as long in the second. Beyond that the Newton step about doubles what a
move costs. Forty directions searched whole, both ways, would take 20 to 28 minutes at the
second rate, and 14 to 16 where each search ends as these did. The maintainer had asked that
a limit on the search be proposed if they took more than ten: the report of the pull request
proposes one, and none is built. The maintainer decided on 2026-12-25 that such a limit
stays out of this change, and it goes to an issue with these times, which is issue 136.
The script of the timing is not in the repository.

What a search can cost beyond its trials is steps. A step that it finds is followed by the
derivatives of the new point. A refinement takes 30 such steps and no more.

**What the rule does not do.**

- *The second example ends lower and not converged.* The search leaves its saddle, and the
  moves of the model that follow are refused: at a point where every variable is zero in its
  own unit, `_try_move` restores a constraint to the rounding of its terms, which is less than
  the rounding of the scaled variables leaves of it. The search allows for that and the moves
  do not. With the same allowance in every move the example converges at its least, -1.105e-8,
  and 362 of 1,200 results of the four families change, 50 of them to a higher end: the
  maintainer left it out of this change, and it is issue 129.
- *A saddle can still pass.* The search follows the principal directions of the curvature of
  one Lagrangian from one point, each alone, and the steps to the least together. A fall that
  is smaller than 64 rounding errors of the minimized quantity does not count, and neither
  does one that lies between those directions, begins past a rise along them, or lies past a
  part of a move at which the constraints are not restored. The review of the change has an
  example of the second: the first example with two variables in the place of `b`,
  `-(b1**2 + b2**2) / 2 - 0.3 b1 b2 + 1e-9 a (b1 + b2) + q + a q` over `q >= 0`,
  `b1 >= 5 b2` and `b1 >= -5 b2`. It is still converged at the middle, where the cost falls
  along `b1` with the curvature -1, to -1/8 at `b1 = 1/2`. The principal directions are along
  `b1 + b2` and `b1 - b2`. A move along either, each way, violates one of the two
  inequalities at once, and no part of it is a trial.
- *A result that was right can end not converged.* The review found one on problems of its
  own: a result that was converged within 7.1e-8 of the lowest feasible point that the review
  found near it is left for a point 4.5e-8 away whose own cost is 1.2e-17 lower, and ends
  there with the message that no step lowers the minimized quantity. The second review ran
  the script on it: by the feasible points beside them the two ends are as good as each
  other, and the result passes as one that had a lower point. A fall counts from 3e-28 on
  there, and the judge finds a point beside the old result that is lower by more. Where the
  judge found none, such a result would have failed line 3 as lost when this was written,
  and is of kind C since the maintainer's decision of 2026-12-25.
- *Forms of the second example that are not followed to their least.* The second review of
  the change found two forms of it that were still converged at the saddle. With every
  variable from 0 to 1 and the saddle at 1/2, the largest fall that a search saw before the
  Lagrangian rose was 1.6e-16, where 64 rounding errors of a cost with terms of 1/2 are
  7.1e-15: its way down bends. With the Newton step at each part it converges at its least,
  and is the last row of the table of examples. The other form starts 1e-8 or 9e-8 outside
  the bound, within the tolerance, and converged 1e-6 from the saddle. It is now left as
  well, and ends lower and not converged, at -3.8e-13 and -6.3e-13, where the moves are
  refused as those of the example are: issue 129. A variant of the first form without the
  coupling, or with little of it, is still converged at its saddle: with `H = 0` or `H` =
  1e-6, `K` = 3.03e6, `M` = 1.3e-6 and `C = 1.1 M K`, every variable from 0 to 1, where a
  feasible point is known at -6.5e-8. So is 1 of the 341 saddles of `bent` on seeds 100,000
  to 100,399 still converged at its start. With `H` = 1e-5, or 1e-4 of either sign, the
  variant leaves its saddle and is converged at -6.5e-8.
- *Steps that each gain next to nothing.* As the change was first built, the first move that
  gave a lower point was taken, however little lower. The second review made a family of
  problems with three to five directions that curve upward with a slope behind a small
  coupling, and by its count the refinement went to its limit of steps on 29 of 660 of
  their starts: in the one that it traced every step was one of the search along a level
  direction, of 2**-18 of its range, and lowered the cost by 2.7e-20, where the step to the
  least together, a later move of the same search, would have ended it. The lowest point
  over all the moves is now taken, with that step first among them, and on 600 of those
  starts none goes to the limit. The lowest point alone does not rule such steps out: the
  maintainer built 400 problems to bring them about, and with it one of them still took
  them. Hence the 30 steps of a search that a refinement takes at the most. A refinement
  that ends there is not converged, and says that its limit was reached.
- *A step within the tolerance can be undone by the step that follows it.* A variable within
  1e-7 of a limit counts as on it, and the ordinary step puts it there, which can raise the
  quantity. The second review found a result that ended converged 3.8e-8 from where it was,
  at a cost of 4.0e-22 where it had 6.9e-23, and the first rehearsal two that ended with the
  cost that they had, 2.3e-8 and 4.0e-10 away, and higher by the feasible points beside
  them. In each a step of the search had been followed by an ordinary step that put a
  variable back on its limit. A step of the search that gets nowhere is no more taken where
  it takes a variable off its limit: the two results of the rehearsal are then the same in
  every number as at `b879d2a`. The result of the review now ends lower than it began, at
  4.2e-34 and 1.2e-6 from where `b879d2a` ends. Line 2 of the bar asks of every result that
  leaves that it does not end higher. One result of the bar fails it so, `shared` 23693,
  start 4, where the step of the search is longer than the tolerance in another variable:
  "What the bar found" has it, and it is in issue 136.
- *A new end can have a lower point close by.* Line 7 counts them. In the sample of `tangled`
  above they are of the two kinds that section 13.7 lists and passes: a lower point past a
  bound that clearly holds the end, and one along a constraint that curves, where the fall is
  of third order. The second-order conditions hold at such an end, and all 15 of that sample
  have the gradient balanced to 1.2e-7. The first rehearsal found a third kind on other
  seeds, an end that is not stationary: "What the first rehearsal found" has it. The fault
  is that of the ordinary step, which `b879d2a` has too, and the search leaves such an end
  only where one of its moves finds a lower point.
- *The Newton step and the lowest point can cost a result its convergence.* The third review
  of `8639c6b` compared it with the change as it was rehearsed, on seeds of its own. On
  11,800 starts of `tangled`, `bent`, `saddle`, `weak`, `shared`, `box`, `plain` and
  `coupled`, 10 results that were converged with the change as it was end not converged
  now, and 2 the other way. Where both converge, the new end is the lower on 66 starts and
  the higher on 18. In each of the 10 the result at `b879d2a` had a lower point, so that the
  bar passes them. Two that it worked by hand: three starts of one problem of `tangled`
  where the Newton step takes the point off the way to a minimum that it reached before.
  Two of them run to the limit of 300 steps, 3.9e-10 above that minimum, and reach it after
  about 1,400 steps where 3,000 are allowed. The third ends 4.2e-10 above it after 2 steps,
  where the ordinary moves are refused, as issue 129 has it. And one of
  `tangled` where the lowest point over the moves is a far one that gains 1e-13 at each of
  28 searches, and the refinement ends at its 30 steps of a search, at a cost 6.8e-6 above
  a minimum that the first move reached. Both parts are as the maintainer decided them.
- *The 30 steps of a search can end a run at its least.* On four starts of one problem of
  that review's generator the refinement ends not converged after 33 steps, within 2.5e-16
  of the lowest cost that the review found anywhere, and converges after 84 steps of a
  search without the limit. Of 12,500 starts of that generator 34 take eight such steps or
  more and 18 end at the 30, and of 3,600 of `tangled` one takes eight or more.
- *A right result can be lost where the moves are refused after a step of the search.* The
  third review drew 150 more starts of one problem of `weak`, as the family draws its six.
  By the script of the bar as it was then, two of them failed line 3, with the change as it
  was rehearsed and as it is: the result at `b879d2a` is converged with nothing lower within 1e-4, the search
  takes one step of 1.1e-6 and of 5.5e-7 along the floor of the valley, to a point that is
  lower by 4.2e-15 and by 1.5e-14 where 2e-14 counts, and the refinement ends there not
  converged, with the message that no step lowers the minimized quantity. That is neither
  of the two reasons of the first rehearsal. The review found no other on 2,400 starts of
  400 problems of the family, and the six starts of a seed need not meet it. It was put to
  the maintainer on 2026-12-25, who named the kind in line 3 of the bar on that day: it
  is kind C, of which the bar allows three. The tenth review put both results to the
  script as it is, which sorts them so.
- *What a limit leaves of a step to the least is not the least with that variable held.*
  The directions of the search are those that are open at the point, and a variable on a
  limit, with nothing that presses it there, is among them. Where the model has its least
  beyond that limit, what the limit leaves of the step can be several times longer than the
  way to the least on the limit. In the seventh review's case with `p` = -7e-8 the least is 7e-8
  from the start, which `b879d2a` has converged. What the limit leaves of the model's step
  is 4.2e-7, which counts, and the start is left for a point 5.25e-8 away, at `8639c6b`, at
  `fff6b88` and now. On 10,000 starts of the generator that the review made for this,
  `8639c6b` leaves 1,160 converged results of `b879d2a` for a converged point within 1e-7
  of them. The review did not put those to the script of the bar. It is the kind that the
  threshold of 1e-7 is against, where the model's step does not show it, and it is listed
  for the maintainer with the pull request. It is in issue 136.
- *The judge measures each of two ends from a feasible point of its own.* For each end it
  takes a feasible point beside it and asks whether a point is lower than that one. What it
  finds beside the two ends is pooled, but the two points that it measures from are not the
  same. On one start of the seventh review's generator, whose costs are of 1e-16, the point
  beside the old result is the least itself, and the point beside the new end is 1.1e-19
  above the least, where 1e-29 counts: the new end, which is nearer to the least than the
  old result, has a lower point by the judge and the old result none, and the script fails
  it by line 3. The review met this at `8639c6b`, at `fff6b88` and with the step as it is
  counted now. Listed for the maintainer with the pull request. It is in issue 137.
- *A step that a limit cuts short can end as polish.* A step to the least that counts by
  what the model gives is a move also where a limit further along cuts it to less than
  1e-7, since its end puts a variable on that limit. The search takes the lowest of the
  points that it tries along a move, and that need not be the end. On one start of a
  generator that the eighth review made, the step as the model gives it moves a variable
  by 1.6e-7, and a limit 1.0e-9 from another variable cuts the move to 1.7e-9. `b879d2a`
  and `8639c6b` are converged at the start, 1.7e-8 from the least. `fff6b88` and the
  change as it is take one step of 3.3e-16 and are converged there, as far from the least
  and no lower to four digits. Of 40,000 starts of the two generators of that review the
  change is not as `8639c6b` on 49: its end is nearer to the least on 33 of them, as far
  on 15 and further on 1, by the ninth review's count in full precision, and on 14 the
  two ends are within 1e-12 of each other. Listed for the maintainer with the pull
  request. It is in issue 136.
- *A move off a limit along a constraint is not searched from its shortest part.* A part
  that takes a variable off its limit by less than 1e-9 has the variable put back on the
  limit. Where the move keeps to a constraint that ties that variable to another, the
  constraint is then off by the rest of the part, restoring it takes the part back, and the
  search of the move ends there, at its first part. "What the first rehearsal found" has the
  results that showed it and what passing over such a part did. It is in issue 136.
- *Not every wrong result of the older families is left.* A result of `curved` with a lower
  point within 1e-5 stays where its way down bends along a constraint that the working set of
  the proof does not hold.
- *Issues 76 and 77 are not settled by it*, and are left. Issue 76 is in
  `_has_other_curvature`, which says whether the multipliers of a working set are one choice
  among several: the rule asks nothing of it. Issue 77 is the threshold of 64 rounding errors
  at which `_tangent_moves` reads rounding as a curvature below zero and refuses a minimum,
  which is the opposite error. The search uses the same 64 for what counts as a fall.

**What a converged result says, since this change.** What section 13.7 says of it: the result
passed the test, every constraint holds to within 1e-7 of its scale, and no move is left of
those that the test tries, to which the moves of this section now belong. The test still cannot
prove the conditions of a minimum, and a converged result still says nothing of how near a
lower point can be. The message of such a result said that the second-order conditions hold. It
now says that the test of those conditions passed, by the maintainer's decision of 2026-12-24.

(validation-further-starts-and-undefined-constraints)=
### 13.9 Issues 53, 109 and 122: a constraint without a value, an error of SciPy's search, and further starts for a feasible point

Three things that a caller of `optimize` could meet were changed together, by the maintainer's
decisions of 2026-12-26
(`docs/decisions/release-3/2026-12-26-issue-53-109-122-what-a-search-of-optimize-meets.md`).
Nothing here is a validation, as section 13 says of itself: no reference code is run, and the
counts are those of batteries. `validation/optimizer_further_starts.py` prints the tables
below, but for the one of the batteries' own counts. They were produced on 2026-12-26 on macOS
on arm64, with SciPy 1.18.1, on the code of the pull request that added this section.

**A constraint without a value (issue 122).** `optimize` handed SLSQP the margin of a constraint
as it was. Where the constrained quantity is `nan`, SLSQP adds `fmax(-margin, 0)` to the
violation of an inequality, which C gives as 0: the constraint counted as met, and a search
could walk out of the domain of the quantity and end there. SLSQP is now given minus infinity
for a margin that is not finite. A large finite number does not do, and the lines of `slsqp.c`
of SciPy 1.18.1 say why. The line search multiplies the violation of each constraint by a
weight (line 238). The weights start at zero (line 89), and in each step a weight becomes the
size of the multiplier that its constraint has there, or the mean of that and of the weight
before if that is more (line 187). A constraint that no step has needed yet has the weight
zero: -1e100 times zero is zero, and the violation counts for nothing.
Infinity times zero is `nan`. A trial of a step is kept only where the weighted sum has fallen
by enough (line 242), which neither `nan` nor an infinite sum has, and the step is then
shortened to a tenth (line 244). The eleventh trial is kept whatever it meets, at 1e-10 of the
step.

The battery `edge` draws problems whose constraint has no value past an edge: one to four
variables with the limits of `optimizer_assemblies.py`, a convex quadratic cost whose least is
outside a ball, and the constraint that the point stays in the ball. The constrained quantity
is the room left in the ball, `nan` beyond a larger ball, or the square root or the logarithm
of the room left in the larger ball, which have no value beyond it by themselves. The start is
within the larger ball. The right optimum is that of the same problem with the room left in the
smaller ball as its constraint, which has a value everywhere: SciPy's SLSQP finds it from three
starts without `bforge`, and the problem is convex, so that it has one. A result is right if it
is converged within 1e-6 of that point in the scaled variables. On seeds 0 to 149:

| What SLSQP is given for a margin that is not finite | Results at the right optimum, of 150 |
|---|---|
| The margin as it is, as before the change | 31 |
| -1e100 | 65 |
| Minus infinity | 150 |

The maintainer's own runs, on problems of another make that are not in the repository, had 150
of 150 with minus infinity, 73 of 150 with -1e100, and 15 of 60 before the change.
`test_a_search_steps_back_from_where_a_constraint_has_no_value` holds the case of the issue and
one that -1e100 fails: an inequality that is level at the start, so that it has no multiplier
in the first step.

A start at which a constraint has no value is returned as it is, not converged, and SLSQP is
not run from it. Given minus infinity for the margin of an equality whose derivative is
finite, SLSQP was seen to use its iterations there: for `log(1.5 - x)` held at 1/2 by
`equal_to`, from `x = 1.6`, it used all 250 and moved the start by 1.1e-7, where `97a5a03`
returned `nan` for `x` after two
(`test_a_start_where_a_constraint_has_no_value_is_returned_as_it_is`). The strength of the field
of coils without a magnetic axis is such a quantity: `nan`, with derivatives of zero. With the
change `validation/axis_from_circles.py` prints the results of the table of section 20.7 as
they stand there: the first call returns the circles after no iteration, and the third, with
`equal_to` on the strength, converges after 97 iterations.

What it does not do. A search can still end where a constraint has no value, since the
eleventh trial of a step is taken whatever it meets. Minimizing `(x - 5)**2` with
`0.02 - (x - 1.6)**2 >= 0`, a quantity that is given no value from `x = 1.5` on, has no minimum
where the quantity has a value: the cost falls all the way to that edge. The result is not
converged, on whichever side of the edge the search ends
(`test_a_search_can_still_end_past_an_edge_that_the_cost_falls_all_the_way_to`).

**An error of SciPy's search (issue 109).** The refinement brings a point that violates a
constraint back by SciPy's `least_squares` and then by Newton steps. From six of 1,200,000
starts of the family `shared` `least_squares` raises `ValueError`, "`x` is not within the
trust region", and `refine` raised it too. The six are those of section 13.7, by its count,
which was not made again. The Newton steps now start from the point that was given where SciPy
raises. The mode `raised` runs the six:

| Seed, start | SciPy's search | `refine` | Cost | Nearest cost of another start of the problem that converges |
|---|---|---|---|---|
| 3002787, 5 | raises | converged after 2 steps | -2.00000030000009 | the same |
| 5012781, 5 | raises | converged after 1 step | 0 | the same |
| 6013035, 4 | raises | converged after 4 steps | 0 | the same |
| 6014534, 3 | raises | converged after 2 steps | -1.125 | 2.2e-16 away |
| 6021825, 5 | raises | converged after 2 steps | -0.5 | the same |
| 7002108, 5 | raises | converged after 2 steps | -0.6249999999999996 | 3.3e-16 away |

The starts of seed 6021825 end at two costs, which the mode prints: start 4 ends at -0.5 too,
and the other four at -1.5. The error depends on the rounding of the margin.
`test_a_start_from_which_the_search_of_scipy_raises_is_brought_back` holds the first of the
six with its minimum derived by hand, and says which way of writing its margin makes SciPy
raise. A second test replaces SciPy's search by one that always raises.

**Further starts for a feasible point (issue 53).** The search that brings a point back is
local, and the refinement ended with "the constraints cannot all be met near the final point"
where it found no feasible point from where SLSQP left it. `optimize` now makes the same search
from further starts: the start that was given, the middle of the limits, and the first eight
points of the Halton sequence, and from none of them twice where two are the same point bit
for bit. From the first feasible point that one of them reaches, both stages are run again
with the iterations that are left.

The 22 results that issue 53 lists, which the battery of `optimizer_assemblies.py` marks as
reported infeasible where a feasible point exists, by the mode `marked`:

| Of the 22 | Converged | Still marked |
|---|---|---|
| The 14 without a variable that doubles cannot resolve | 14 | 0 |
| The 8 with a variable whose limits are 1e-9 apart at -1e6 | 1 (`polynomial` 5089) | 7 |

The 15 that converge are those that end as the closed-form case of the issue does, by the
count of the issue, and that case converges from both of its starts
(`test_a_feasible_point_is_looked_for_from_further_starts`). A feasible point was reached at the
first search in 2 of the 15, at the second in 8, at the third in 2, at the fourth in 2 and at
the fifth in 1. Of the 7 that are still marked, no search of ten reaches a feasible point in 4
(`polynomial` 1036, 2051, 5011 and 5053). In 3 a search reaches one, and the second run ends
with the message again (`polynomial` 2127, 5030 and 5135): SLSQP leaves the feasible point, and
the refinement cannot bring its end back.

*`polynomial` 2127 and 5135.* In the maintainer's runs, on Linux, these two converged where
the battery finds a lower point. Here they keep the message. The mode `unresolved` starts the
refinement at the feasible point that the further starts reach, without SLSQP:

| | 2127 | 5135 |
|---|---|---|
| Doubles between the limits of the variable that is at -1e6 | 8.6 | 8.6 |
| Size of that variable over the distance between its limits | 9.5e14 | 9.5e14 |
| The refinement from the feasible point | converged, with no step | converged, with no step |
| Largest slope left of the Lagrangian there, over the scale of the gradient | 0.99 | 0.81 |
| Change of the cost that the refinement takes for rounding, over its scale | 1.6e15 | 1.1e15 |
| The refinement told that every variable is of the size of its limits | not converged after 250 steps | not converged after 110 steps, "no step that the derivatives point to lowers the minimized quantity" |

So the point is verified although it is no minimum, because the refinement takes the rounding
of the minimized quantity from the sizes of the variables, and one variable is 9.5e14 times the
distance between its limits: every slope is below that rounding. The models see that variable
through about nine values. It is the kind of result that section 13.2 sets aside, on a problem that
doubles cannot pose, and nothing was changed for it. Why the second run ends otherwise on the
two machines was not looked into. The maintainer decided on 2026-12-28 that it stays a known
limit, with no issue
(`docs/decisions/release-3/2026-12-28-issue-76-77-129-136-what-ends-a-run-of-the-refinement.md`).

*What a problem without a feasible point costs.* The mode `infeasible` times two small
ones, `x + y >= 1` with `x + y <= 0` and `x >= 5` with `x` between 0 and 1. The first is
searched from nine further starts, since its start is the middle of its limits, and the second
from eight, since with one variable the first point of the sequence is the middle too.

After its first call, which compiles, a call takes 0.086 s and 0.042 s. With `PYTHONPATH` set
to `src` of an export of `97a5a03`, the same mode gave 0.071 s and 0.035 s, on one machine and
one after the other.

**The bar**, which the maintainer set on 2026-12-26 before any run of this change: every
result that did not have the message is the same in every number. Every call of `optimize` of
the twelve batteries of section 13.2 was made with the package as at `97a5a03` and with the
change (`optimizer_before_after.py all package:97a5a03`), and the mode `bar` counts the pairs:

| Job | Pairs | With the message before | With the message after | The same in every number | Differ, with the message before | Differ, without it |
|---|---|---|---|---|---|---|
| `smooth`, seeds 100 to 349 | 250 | 24 | 21 | 247 | 3 | 0 |
| `smooth`, seeds 2000 to 2149 | 150 | 18 | 15 | 147 | 3 | 0 |
| `polynomial`, seeds 1000 to 1149 | 150 | 30 | 27 | 147 | 3 | 0 |
| `polynomial`, seeds 2050 to 2199 | 150 | 28 | 27 | 148 | 2 | 0 |
| `polynomial`, seeds 5000 to 5149 | 150 | 34 | 29 | 143 | 7 | 0 |
| The seven other batteries | 1,580 | 0 | 0 | 1,580 | 0 | 0 |
| All | 2,430 | 134 | 119 | 2,412 | 18 | 0 |

The bar is met. Of the 18 pairs that differ, 15 are the results that now converge and 3 are
those whose second run ends with the message again, after more iterations. The other 116
results with the message are the same in every number: no further start reaches a feasible
point, and the iterations are those of the first run.

The battery itself counts, of the 850 results of its five commands (section 13.2), in the
logs of that comparison, where it is handed the results of `97a5a03`, and run on the change:

| Kind, as `optimizer_assemblies.py` prints it | At `97a5a03` | With the change |
|---|---|---|
| Converged | 703 | 718 |
| Not converged, the constraints cannot all be met, and the battery finds no feasible point either | 112 | 112 |
| Reported as infeasible where a feasible point exists | 22 | 7 |
| Converged where a lower point is near, or with a violation | 7 | 7 |
| Not converged, for another reason | 6 | 6 |

None of the 15 results that now converge is among those that the battery marks as converged
where a lower point is near or with a violation.

`optimizer_before_after.py all refinement:97a5a03` makes every call of `refine` of the fourteen
batteries with the module as at `97a5a03` and with that of the change, on the same input. All
16,848 pairs are the same in every number: the 2,430 calls of the first runs, the 18 of the
second runs, and the 14,400 starts of `curved` and `mixed`.

The pairs of both comparisons hold the point, the multipliers, the number of iterations and the
message of a result, which is what `optimizer_before_after.py` calls the same in every number,
and not the ranges of the multipliers. The physics review of the change ran the 850 results of
the two families again, with the package as at `97a5a03` and with the change, and kept every
value, multiplier and range: 832 are the same in all of them, and the 18 that differ had the
message. That count is the review's, and its script is not in the repository.

**What the change does not do.**

- *The message is still no proof.* 119 results of the 850 keep it. The battery's own search,
  SLSQP from 40 starts, finds a feasible point for seven of them and for none of the other
  112, which does not show that those have none.
- *A second run that ends off the constraints is the result.* The feasible point that led to
  it is not returned, and no further start is tried. In the 850 results that happens in the
  three named above.
- *With many variables the eight points of the sequence do not fill the limits.* In a variable
  whose prime is above eight, the `k`-th point is `k / p` of the way from the lower limit: less
  than 0.12 from the twentieth variable on. The batteries have at most 12 variables. What ten
  more searches cost on a problem of hundreds of variables was not measured.
- *The battery still marks a problem that doubles cannot pose.* That question of issue 53 is
  left as it was.

(validation-the-judge-after-issue-101)=
### 13.10 Issue 137: the judge of the bars after the bar of issue 101, and what a bar keeps between its runs

The bar of section 13.8 was run once. Its reviews and that run showed six things of the judge
and of the script of the bar, which section 13.8 records, but for one of the script, and which
were not changed there.
Issue 137 lists them, and the maintainer asked on 2026-12-26 that they be settled before the
next change of the optimizer, with two things more: tests that fail for a refinement which
takes a variable within 1e-9 of a limit for one on it, and a shorter bar
(`docs/decisions/release-3/2026-12-26-issue-137-the-judge-of-the-optimizers-bars.md`). All of
it is tooling: the scripts of `validation/` and the tests, and no line of `src/bforge`.

Nothing here is a validation, as section 13 says of itself: no reference code is run. The
numbers were produced on 2026-12-27 on macOS on arm64, on the code of the pull request that
added this section. The revision that the scripts compare with is `b879d2a`, as in the bar of
section 13.8, so that the results are those of that bar. Sections 13.7 and 13.8 keep the
numbers of their own runs, which were made with the judge as it was then.

**1. The two ends of a result are compared on the problem as posed.** Where an old result
violates a constraint within the tolerance, and the judge finds a lower point with no feasible
point at hand beside it, the result is judged on the problem with those constraints moved to
it. The script then measured the new end on that problem too. That credits the old result
with what its violation bought, and asks the new end to meet constraints that are not those
of the problem. `compared` of `validation/optimizer_left_results.py` now compares the two ends
on the problem as posed where the judge finds an exactly feasible point of it beside each, and
on the moved problem where it does not. What is beside the old result is still judged on the
moved problem, and a result whose constraints are moved to its new end as well is compared
there, as before. For `shared` 15554, start 3, one of the two results that failed line 2 of
the bar of section 13.8:

| | With the equalities moved to the old result | As posed |
|---|---|---|
| The new end is lower by | -4.6e-9 | 6.5e-12 |
| A fall counts from | 7e-14 | 7e-14 |
| The result | fails line 2: "ends higher" | "left a result that had a lower point within 1e-4, with the constraints moved to the old result, and the two ends compared on the problem as posed" |

Both numbers are those of the working by hand that issue 137 has
(`test_a_better_end_in_a_corner_is_compared_on_the_problem_as_posed`). The other result that
failed line 2, `shared` 23693, start 4, fails as it did: its new end is 1.4e-14 above the
feasible point beside the old result, where 3e-28 counts. That is of the refinement and not
of the judge, part 4 of issue 136, and the maintainer accepted it as recorded on 2026-12-26.

**2. Two ends of one neighbourhood are measured from one point.** The judge measures each end
from the lowest exactly feasible point that it finds within 1e-7 of it, and what it finds
beside one end counts beside the other. The two points that it measured from were still two:
on a start of the seventh review of issue 101 one was 1.1e-19 above the other, where 1e-29
counts, and the end that was nearer to the least had a lower point by the judge and the other
none. `with_the_points_of` now takes a point that was found beside the other end, or that the
other end is measured from, for the point that this end is measured from, where it is within
1e-7 of that and lower. A fall that this end had is counted from there
(`test_two_ends_of_one_neighbourhood_are_measured_from_one_point`).

**3. A rise that only the rounding of the margins counts as none is listed.** The noise of the
judge has the rounding of each margin times the most that its multiplier can be, in the form
that the maintainer decided on 2026-12-24, and that most has no bound. The form is kept. What
changes is that a result which passes by it is no longer to be read from one number, the
largest fall that counted as none in a run. A result whose new end is above the old one by
more than eight times the noise of the cost alone, and by no more than counts, has a kind of
its own, ending ", with a rise that counts as none by the rounding of the margins alone", and
is listed. Beside a new end, and beside a result that stays, a fall that counts as none for
the same reason is counted, and the script prints how many there are and the largest
(`hidden_by_margins`). No line of the bar is asked of either: they are to be read.

**4. The floats beside a point that no step moves.** The judge brings a point onto a
constraint by steps, and a step shorter than the spacing of the variables changes nothing. For
the point that it judges, the judge now tries the floats up to two spacings either way of each
variable, every combination of them for up to five variables and one variable at a time for
more, and takes the lowest that is exactly feasible (`neighbouring_feasible` of
`validation/optimizer_oracle.py`). The two results of the family `bent` that were not to be
measured, for want of a feasible point, are measured:

| Result | In the bar of section 13.8 and its second rehearsal | Now |
|---|---|---|
| `bent` 2635 | "FAILS: left, and the judge has no feasible point to measure from" | "left a result that had a lower point within 1e-4": the new end is lower by 1.2e-7, where 7e-15 counts |
| `bent` 10000770 | the same | the same kind: lower by 9.3e-8, where 7e-15 counts |

No constraint is moved to the new end for either. Nor is one for the new end of seed 100648 of
`box`, which section 13.8 names for the same reason and which violates a bound by 2.0e-19. The
floats are tried where a step changes nothing, and they are those beside the point where the
steps stopped. The script still moves a constraint to a new end that violates it by rounding
where the judge finds no feasible point beside it.

**5. The search for the point that the falls are measured from.** SLSQP stops where the cost
changes by less than 1e-16 as a number. Where a cost changes by 1.6e-15 within 1e-7 of a point
it ends at its start, and the search for the lowest feasible point within 1e-7 is that of the
random points alone
(`test_a_cost_that_changes_by_1e_16_within_a_box_is_searched_over_its_change`). In the four
families of issue 101, whose costs are small within 1e-7 of a result, section 13.8 has two
such searches end 6e-22 to 2e-17 apart. A wider search that came upon a lower point within
1e-7 then showed it as a lower point beside the result. Three things are changed, all in the
judge:

- For the search within 1e-7, SLSQP is run from every start once more, given the problem over
  the box: every variable from 0 to 1 across it, and the cost and each margin over the most
  that they change within it (`scaled_within`).
- The lowest candidate of that search, which `onto_constraints` puts eight rounding errors
  inside an inequality, is drawn back toward where its search ended, as far as halving the
  line between the two finds it exactly feasible (`drawn_back`).
- A point that the search of a radius finds within 1e-7 of the point brought onto the
  constraints, lower than what the search within 1e-7 found, is the point that the falls are
  measured from (`lowest_within_tolerance`), and what the search of one radius finds counts
  within every radius that holds it (`within_each`).

What that removes is the kind that section 13.8 names: beside the new end of seed 100665 of
`box` the judge of then found a point 5.7e-20 lower, 2e-10 from where it measured, and this
one finds no lower point within 1e-4 of it.

What it leaves as it was: the results that stay converged on the first 100 seeds of each of
the four families, which the bar reports on and asks no line of. "Then" is what the run of
the bar of section 13.8 printed for these seeds, and "now" what
`optimizer_left_results.py b879d2a <family> 0 100` prints:

| Family | Results that stay converged | With a lower point within 1e-4, then | Now | The largest such fall, then and now |
|---|---|---|---|---|
| `plain` | 66 | 13 | 13 | 3.9e-9 |
| `box` | 50 | 11 | 11 | 3.9e-9 |
| `saddle` | 44 | 9, and 1 whose search failed | 9, and 1 whose search failed | 6.0e-10 |
| `two` | 71 | 9 | 9 | 1.4e-9 |

So the lower points beside these 42 results are not what a search missed within 1e-7: every
count and every largest fall is as it was.

**6. Of the script of the bar.**

- *The examples.* The last example has two minima, 1.4e-14 apart in cost, which the tolerances
  on the cost and on the multiplier do not tell apart. They differ in `u`, which is on either
  side of 1/2. `examples` now asks that the result be within 1e-5 of one of the two in every
  variable, and says which: with the module as it is, "at the least". The second is where
  Newton's method puts the zero of the slope along the bound (`second_minimum`,
  `test_the_second_minimum_of_the_last_example_is_one`).
- *`is_the_model`.* A call of the batteries is judged as a quadratic problem where the second
  derivatives of its cost and of its margins at the new end are those at the old result to
  1e-9 of their size. Two ends that all but coincide would pass that for any smooth problem.
  The same is now asked at a second point, 1e-4 from the old result in every variable, on the
  side of the middle of its range, which is as far as the judge looks
  (`test_a_problem_is_not_taken_for_its_model_on_two_ends_that_all_but_coincide`). Section
  13.8 does not say how a call is taken for quadratic: this is where it is said.
- *Kind C.* The table of `validation/optimizer_before_after.py` ends with the number of its
  calls that are of kind C of line 3, and `optimizer_left_results.py refused` adds up that
  number and those of the runs of the families, from their outputs kept in files, and fails
  above the three that the bar allows.

Two things that the review of the change for issues 53, 109 and 122 left for this one. The
pairs that `optimizer_before_after.py` keeps now hold the ranges of the multipliers, so that
two results which are the same in every number there have the same ranges. And a start from
which the module of a revision raised an error, and from which the module that is checked out
returns a result, is listed as that and fails no line: it had no result to compare with. One
from which the module that is checked out alone raises still fails.

**A variable beside a limit is not on it.** The refinement takes a variable for one on a limit
where it is exactly 0 or 1. It puts one that is within 1e-9 of a limit on it (`_on_limits`) at
its start and after every step, and takes the point of a proof, from which a search starts,
as it is. Copies of `src/bforge/_active_set.py` in which one line asks "within 1e-9 of a
limit" in the place of "on it" passed every test of `tests/test_active_set.py`: the eighth and
ninth reviews of pull request 133 made such copies. There are eight such lines. Five tests are added,
each of a function that is given a point which is not put on its limits first:

| Line | Function | With the lower limit changed | With the upper | With both |
|---|---|---|---|---|
| `is_inside` | `_try_move` | fails a test | fails a test | fails a test |
| `is_put_on_limit` | `_try_move` | passes | passes | passes |
| `is_on_limit` | `_try_move` | passes | passes | passes |
| `is_on_limit` | `_leaves_a_limit` | fails a test | fails a test | fails a test |
| `is_put_on_limit` | `_restored` | fails a test | fails a test | fails a test |
| `is_free` | `_working_set` | fails a test | fails a test | fails a test |
| `limit_sign` | `_working_set` | fails a test | the line has no upper limit | fails a test |
| `is_outward` | `_inward` | fails a test | fails a test | fails a test |

The two lines that still pass cannot be told from the module: each asks its question of a
point that `_on_limits` has just put on its limits, `reached` in the line above the first and
`trial` as `_restore` returns it, and such a point is within 1e-9 of a limit only where it is
on it. The same holds of one half of the line of `_restored`, which asks of `reached` as its
two callers hand it over, from `_on_limits`: the line fails a test by its other half, which
asks of the origin. A copy counts as failing where pytest ran and a test failed. The copies
are not in the repository.

**What a bar keeps between its runs.** The bar of section 13.8 took 4 h 32 min on the machine
of the maintainer. `optimizer_left_results.py` now keeps, below `output/optimizer_kept/`, the
result of the revision for every start, what the judge found beside a result that stays, and
how a result that left was judged (`validation/optimizer_kept.py`). A record is read only
where it has the fingerprint of the problem, the start and the limit on the steps, and a
judgement only for the same state of the scripts of the judge (`JUDGE_FILES`) and, for a
result that left, the same new result and the same allowance of the refinement for the
margins at its new end. A second run therefore refines with the module that is checked out
and asks the judge of what has changed. A run against the revision that is checked out keeps
the results of that state before a change is made.

The script prints how much it read, and what the time of the processor went to. Seven cases
were run twice, niced, on a machine with other work, with nothing kept before the first run:
the first hundred seeds of the four families of issue 101, whose staying results the bar
judges, and samples of three of the older families. The times of the processor are summed
over the processes of a run, in seconds.

| Case | Starts | Results that stay and are judged | Results that changed | Refining, with the revision and with the module | Judging what stays | Judging what changed | First run | Second run |
|---|---|---|---|---|---|---|---|---|
| `plain 0 100` | 100 | 66 | 3 | 2 and 2 | 629 | 8 | 96 s | 4 s |
| `box 0 100` | 100 | 50 | 6 | 3 and 3 | 784 | 363 | 332 s | 5 s |
| `saddle 0 100` | 100 | 44 | 5 | 4 and 4 | 954 | 112 | 175 s | 5 s |
| `two 0 100` | 100 | 71 | 0 | 1 and 1 | 267 | 0 | 48 s | 5 s |
| `tangled 0 60` | 360 | 233 | 30 | 42 and 49 | 4,077 | 515 | 740 s | 16 s |
| `shared 8000 9600` | 9,600 | 584 | 47 | 71 and 93 | 1,354 | 193 | 393 s | 19 s |
| `sloped 0 30` | 180 | 90 | 0 | 6 and 6 | 468 | 0 | 81 s | 5 s |

Each second run read the result of the revision for every start and every judgement, spent its
time refining with the module that is checked out, and printed what the first printed but
for those two lines. The seven first runs took 31 minutes together, and the second runs 59
seconds.

Nearly all the time of a first run is the judge's. What is kept takes the judgements of the
results that stay, and the refining with the revision, out of a first run that has them from
a run of the state before, and everything but the refining with the module out of a second.
What a first run still has to judge is every result that changed: a third of the judge's
time in `box` here, and all of it in a case whose staying results were judged before.

The judge itself also does less for the same numbers. At each step that brings a point onto
the constraints it made the margins and the terms of their rounding twice, and the magnitudes
of the arrays of a problem at every point. It makes the first once a step and the second once
a problem, which are the same operations on the same numbers.

*The aim of two hours.* The bar of section 13.8 took 4 h 32 min and had 2,877 results that
left or were saddles. What a run of its cases would take now is estimated here, and was not
run. Each case is given the time of the processor of the table above, by start for the
refining with the module and by result for the judging of what changed, with a case that the
table does not have taken as the family named:

| Case | Starts | Results that left | Refining as | A result that left as | Refining | Judging |
|---|---|---|---|---|---|---|
| `sloped 0 300` | 1,800 | 0 | `sloped` | | 60 | 0 |
| `two 0 3000` | 3,000 | 1 | `two` | `plain` | 30 | 3 |
| `plain 0 3000` | 3,000 | 83 | `plain` | `plain` | 60 | 221 |
| `box 0 3000` | 3,000 | 101 | `box` | `box` | 90 | 6,110 |
| `saddle 0 3000` | 3,000 | 154 | `saddle` | `saddle` | 120 | 3,450 |
| `tangled 0 1500` | 9,000 | 606 | `tangled` | `tangled` | 1,225 | 10,403 |
| `coupled 2000 4000` | 12,000 | 104 | `tangled` | `tangled` | 1,633 | 1,785 |
| `curved 0 3000` | 18,000 | 11 | `shared` | `shared` | 174 | 45 |
| `mixed 0 3000` | 18,000 | 1 | `shared` | `shared` | 174 | 4 |
| `weak 12000 24000` | 72,000 | 66 | `sloped` | `tangled` | 2,400 | 1,133 |
| `shared 0 8000` | 48,000 | 257 | `shared` | `shared` | 465 | 1,055 |
| `shared 8000 40000` | 192,000 | 1,182 | `shared` | `shared` | 1,860 | 4,854 |
| `bent 0 3000` | 3,000 | 311 | `saddle`, or `box` | the same | 120, or 90 | 6,966, or 18,816 |

That is 44,442 seconds of the processor with `bent` taken as `saddle` and 56,261 with it taken
as `box`, each summed before the cells are rounded. The eight processes of a run are counted
as 6.3 times one processor, which is what the longest run of the table reached, and 38
minutes are added for the batteries, the recoveries and the runs of the coil cases, that of
section 19.2 among them, as that bar took them. A first run with the results of the state
before kept then takes 2 h 36 min to 3 h 07 min, and a second run after a correction that
changes few results, which refines with the module and judges next to nothing, one hour. The
first misses the aim.

**What this does not do.**

- *The noise still has no bound.* Part 3 lists what passes by it and changes nothing of what
  passes.
- *The judge still cannot prove a minimum.* Its searches are more precise within 1e-7 and as
  they were beyond.
- *The first run of a bar still judges every result that left.* What is kept saves the
  results of the revision and the results that stay, and everything in a second run.
- *"Within 1e-7" is taken from three points.* A point that is found beside one end counts
  beside the other within 1e-7 of that end (`counts_beside`). A point that a wider search finds
  is the one measured from within 1e-7 of where the judge brought the point onto its
  constraints (`lowest_within_tolerance`). And a point found beside the other end is the one
  measured from within 1e-7 of the point that this end was measured from
  (`with_the_points_of`). The three are not one point.
- *`shared` 23693, start 4, still fails line 2*, as part 1 says.

(validation-what-ends-a-run-of-the-refinement)=
### 13.11 Issues 76, 77, 129 and 136: five rules for what ends a run of the refinement

Four issues were open on where a run of `refine` ends: a point that is not verified for a
move along which its model falls by less than the minimized quantity is known to (issue
77), copies of one
constraint that count as another curvature (issue 76), a margin that no float can restore
(issue 129), and what the search of issue 101 leaves (issue 136;
[`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) has that
search). A plan for them was put to
the maintainer on 2026-12-27, with rules 1 to 3. The maintainer approved it on
2026-12-28 with changes, traced what rule 3 does, and added rules 5 and 6: the file
`docs/decisions/release-3/2026-12-28-issue-76-77-129-136-what-ends-a-run-of-the-refinement.md`
has the decision. Rule 4 of the plan, a definition of "balanced" for issues 66, 67 and 135, is
for a pull request of its own. This change has the five rules. Rule 1 is not as the plan had
it: on 2026-12-30 the maintainer kept it to the moves that are not the step to where the model
is least, and "Rule 1, as it was approved and as it is built", below, has why.

**The rules.** Each is for a cause, and none moves a threshold.

- **Rule 1.** *A fall within what the quantity is known to is no way down* (issue 77,
  `_ways_down` and `_is_within_rounding`). The refinement takes a move for a way down where its
  model falls along it by more than the rounding of the model. That fall can be less than the
  minimized quantity is known to, which is 64 roundings of its value and of its terms at the
  point: a trial may then refuse the move, and the refusal was read as "no step that the
  derivatives point to lowers the minimized quantity". A move along which the model falls, all
  the way to the limits, by no more than that is now tried and is no way down. The step to
  where the model is least is no such move: it stays a way down, however little the model falls
  along it. Two things bound the rule. It is asked of the moves that take each released member
  into its feasible side, and not of a move that is rescued (`_rescue`), which stays a way down
  by the rounding of the model alone. And where more than 10 members of the working set may be
  released, they are released only none, each alone and all together, and a point passes the
  test only if, with all of them released, the model has no move at all: a move that the rule
  sets aside is still a move there. The proof of section 13.7 can still verify such a point.
- **Rule 2.** *The rounding of the triangular solve counts* (issue 76, `_combinations` and
  `_has_other_curvature`). The test for another curvature combines the second derivatives of
  the constraints with coefficients from a triangular solve. For a constraint that is given
  again, a coefficient that is zero to the letter comes out as a rounding error, 1.39e-17 in
  the case of the issue, and second derivatives of 1e3 make of it more than the rounding of
  the sums. Each coefficient is now known to 64 roundings of the terms of its solve, with the
  length of the column that its right-hand side is taken from, and the difference that the
  test looks for has to pass the rounding of its sums and those doubts times the second
  derivatives that they multiply.
- **Rule 3.** *A margin may be off by what the rounding of the scaled variables leaves of
  it* (issue 129, `_variable_allowances`). `_try_move` restored a margin to within 64
  roundings of its terms, which are taken from the size of each variable in its unit. A
  variable that is zero in its unit and 1/2 as a scaled variable is stored to 1.1e-16, and a
  margin with a gradient of 1 along it takes values that far apart, however small its terms.
  The allowance has one rounding of each scaled variable times the gradient of the margin
  added, as the search of issue 101 had it already, with one function for both.
- **Rule 5.** *A part goes before a whole step if it ends lower and is a real step*
  (`_assess`). A move that can be taken whole went before a part of a move, whatever each
  gained. Where a whole move gains next to nothing at every step and a part gains more, the
  run used up its steps. The part is now the step where the minimized quantity is lower at
  its end than at the end of the whole move and it moves a scaled variable by more than 1e-7.
- **Rule 6.** *A point that only a refused way keeps from passing is searched as well*
  (`_conclusion`). The search of issue 101 was made beside a point that passes the test.
  With a weakly held member released the model can have a way down along which it first
  rises: the quantity refuses the move, the test does not pass, and the run ended there. The
  search is now made there too, for each working set that balances the gradient, and the
  refinement goes to a lower point that it finds. It verifies nothing: a point at which it
  finds nothing is reported as it was.

**Rule 1, as it was approved and as it is built.** By the rule that the maintainer approved
on 2026-12-28, every move along which the model falls by no more than the quantity is known
to, all the way to where the limits or the model stop it, was tried and was no way down. It
was built and tested so, and taken out again before the first commit of the change, for what
follows. On 2026-12-30 the maintainer, who had the branch tried on Linux at `05d5331`, set
the form that is built: the step to where the model is least stays a way down. The numbers
below are from scratch copies of the module with either form, which are not in the
repository, on macOS on arm64, and the maintainer's are named as such.

- *The form that was approved verifies a saddle.* Of the 63 counterexamples that the tests
  keep of section 13.7, 16 converge here without rule 1, 20 with the form that was approved
  and 17 with the form that is built. With the form that was approved, `hunt-5550-5` of
  `tests/data/weak_bound_counterexamples.json` is verified where it ends without the rule,
  there with "no step that the derivatives point to lowers the minimized quantity": the move
  that was refused no longer counts, the point passes the test without a proof, and the
  search of issue 101 finds nothing lower. The judge does. Beside that end it finds a point
  lower by 2.0e-13 within 3e-7, where 8e-14 counts, by 3.4e-12 within 1e-6, by 4.1e-10 within
  1e-5 and by 3.7e-9 within 1e-4.
- *The move that it sets aside there is the step to where the model is least.* So it is at
  three more of the counterexamples that converge with that form and not, or not there,
  without the rule: `wilder-2055-1`, `wilder-2400-3` and start 1 of `tangled` 1004958. The
  four steps are 8.9e-7 to 1.5e-3 long: the point is that far from where a model of it is
  stationary, and the model falls on the way by less than the quantity is known to. Beside
  those three the judge finds nothing lower within 1e-4, where a fall counts for it from
  8.7e-7, 2.5e-9 and 1.6e-13 on. On the seeds of the table below, the form that was approved
  changes 21 results of the older families, and 5 of them converge at the point where they
  had stopped. At each of the five the move that it sets aside is again the step to where
  the model is least, 1.7e-7 to 3.7e-5 long.
- *The form that is built* verifies one of the counterexamples that does not converge without
  the rule, `wilder-2071-0`, at its start. The refinement minimizes the cost over its scale,
  which is 0.01 there. In those units a multiplier of 4.9e-7 holds the first constraint. With
  that constraint released, one move of the model takes the constraint into its feasible
  side and lowers the model. It is half the range of a variable long, along a curvature of
  -1.8e-13, which is of the kind of issue 77: the model falls along it by 1.1e-14, and the
  quantity is known to 1.2e-13. The judge finds nothing lower within 1e-4 of the start.
- *Why `wilder-2071-0` may be verified*, as the maintainer set out on 2026-12-30. The file
  keeps a fall of 6.9e-15 for it, of the Lagrangian of the proof that an earlier form of the
  rule of section 13.7 gave. That fall is in the units of the problem, in which the cost is
  known to 1.2e-15: it is more than the cost is known to, and is not the reason. The reason
  is that there is next to nothing lower anywhere. The maintainer has the lowest cost within
  the limits, in exact arithmetic, only 3.8e-15 lower, half the range of two variables away.
  Here the cost is 3.85e-15 lower than at the start, in exact arithmetic, at the point with
  the fourth and the fifth variable on their upper limits and the sixth at 1/4, which is
  such a point. The judge, asked out to half the range of every variable with a scratch
  script, finds no point that is lower than that one. A fall counts for the judge from
  5.4e-15 on.
- *What the form that is built changes besides.* Of the 10,800 results on the seeds of the
  table below 20 change with it, 17 of `tangled` and 3 of `shared`, and none in whether it is
  converged. The maintainer counted 20 in those kept results as well. Of the 63
  counterexamples the maintainer's run on Linux has 18 converge with the rule, where 17 do
  here, and 16 without it in both.
- *The recovery of section 18.2 with `speed_variance` bounded* converges after 27 iterations
  with either form, and without the rule ends as at `5123edc`, not converged after 27
  iterations. With the form that is built, two moves are set aside in that run, each 0.40 of
  the range of a variable long. The model falls along them by 8.9e-14, and the quantity is
  known to 2.6e-13. The maintainer's run on Linux has the same two numbers.
- *The tests of the counterexamples* asked too much, and for a result without a proof
  nothing. `refined_with_proof` of `optimizer_turned_results.py` took the last point that
  `_held_point` gave for the point of the proof, and since issue 101 the search for a lower
  point asks that function too. A result that the test verifies without a proof then came
  with the point of a search, and its test asked the conditions of a proof that there was
  none of. So `wild-384-4` failed in the maintainer's run on Linux at `05d5331`, without rule
  1: its start is left for a lower place, and the run converges there by the test alone. On
  macOS it converges there with a proof, and passed. With the form of rule 1 that was
  approved five tests failed so here, those of the four counterexamples above and of
  `wilder-2071-0`, and with the form that is built the last alone. The point is now noted
  only where `_multipliers_once_held` gives multipliers, and is forgotten at each new call of
  `_conclusion`. Of a result that is verified without a proof the test asks the judge, which
  is to find nothing lower within 1e-4. With that all 63 tests pass here, with rule 1 and
  without it, as in the maintainer's run, and with the form that was approved the test of
  `hunt-5550-5` alone fails.

**What was known when the bar was written**, on seeds that the bar does not use. The
maintainer ran rules 3, 5 and 6 on Linux at `5123edc`, on seeds 100000 to 100299 and 200000 to
200299 of `plain`, `box`, `saddle` and `two` and on seeds 0 to 99 and 5000 to 5099 of the seven
older families. The same starts were refined here, on macOS on arm64, with a scratch script
that is not in the repository:

| | `5123edc`, maintainer | `5123edc`, here | Rules 3, 5 and 6, maintainer | Rules 3, 5 and 6, here |
|---|---|---|---|---|
| Converged, the four families, of 2,400 | 1,455 | 1,456 | 1,897 | 1,898 |
| Converged, the older families, of 8,400 | 7,319 | 7,322 | 7,599 | 7,597 |
| Steps in all | 54,631 | 51,994 | 32,569 | 33,666 |
| Runs that used all 300 steps | 71 | 65 | 17 | 22 |
| Ends lower, and higher, by more than 1e-9 | | | 506 and 39 | 514 and 39 |
| Converged at `5123edc` and no longer | | | 15 of 8,774 | 13 of 8,778 |

Rule 2 changes no result on these seeds: the last column is also that of rules 2, 3, 5 and 6
together. Rule 1 as it is built then changes 20 more results, none in whether it is
converged, and the steps in all are 33,683 with it: "Rule 1, as it was approved and as it is
built", above, has those 20.

- *By rule, here.* Rule 3 alone changes one result of the 8,400 of the older families. In
  the four families 362 results converge with it that did not, and 10 no longer do. With
  rule 5 added, 55 more of the older families converge and 8 no longer do, and their steps
  fall from 44,658 to 27,318. With rule 6 added to rule 3 in its place, 231 more of the
  older families converge and none is lost.
- *What is to be judged.* With rules 3, 5 and 6, 768 results that were converged and still
  are have changed, 97 of them by more than 1e-7 in a scaled variable. With the 13 that are
  lost, 110 results are of the kind that the bar judges. The maintainer counted 106 to judge
  among 768 results that changed.
- *The 13 that are lost.* Seven are of the older families, where rules 3 and 6 without
  rule 5 lose none. Two of the 13 use all their steps, `tangled` 5053, start 5, and `coupled` 5077,
  start 3. Traced step by step, rule 5 takes a part before a whole move 33 times and 3 times
  in those runs, and each ends in whole moves that lower the minimized quantity by 2e-11
  and 1.5e-13 of its scale a step.
- *What the maintainer traced of rule 3.* The plan had found six results, on seeds 100000
  to 100299, that converge with rule 3 at a point beside which the judge finds a lower one,
  and three that it loses. In the maintainer's runs the judge finds nothing lower within 3e-6
  of the six: the first lower point is within 1e-5 or 1e-4, in the valley on the other side of
  the start, which is another minimum. `saddle` 100115 crawled, a part lowering the value by
  6e-10 and the whole step by 5e-13, and ends after 8 steps with rule 5. `box` 100007 and
  `saddle` 100088 end at a minimum beside the start that the test does not verify: with a
  weakly held constraint released the model first rises, for 8.8e-7 and 7.7e-7 of the move,
  and falls only behind that.
- *Issue 76.* The case of the issue is the last expansion kept of the coil case of
  section 13.6 with 4 coils of order 5 and each constraint given three times, 128 free
  variables and 6 constraints that hold. It is kept in the maintainer's checkout, and is
  not in the repository. At `5123edc` the copies count as another curvature
  and all six constraints may be released. With rule 2 they do not, and the four copies may
  be. On 60 problems of two or three curved constraints, each given three times, the copies
  count as another curvature in 19 at `5123edc` and in none with the rule. An entry of the
  second derivatives of one copy made larger by 1e-3 of the largest, or by 1e-6, is seen in 53
  of the 60, and one larger by 1e-9 in 51. The 7 in which no change is seen have three
  variables and three constraints: no direction keeps all three, and the test, which looks
  along such directions, has nothing to look at. The plan had counted with a prototype that
  took a coefficient to be known to the rounding of a sum of as many terms as the solve has
  unknowns, where the rule as it was approved has 64 roundings: that prototype sees a change
  of 1e-9 in 53.
- *Issue 129.* Its example is the second of
  [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima). `refine` leaves the saddle and
  ends converged after 20 steps at the least, -1.10528526e-8, with the multiplier
  4.42105705e-7, and `optimize` after 30 iterations.
- *The half of rule 1 for the search.* The plan asked the measure of rule 1 of a direction
  before the search of issue 101 follows it, so that one which is level but for rounding
  is not searched. The maintainer set that it is built only if no result gets worse. On the
  seeds above, with the five rules, rule 1 being as it was approved, 11 of the 10,800 results
  change with it, all of `tangled`, and 10 of them end higher, 5 by more than 1e-9 and one
  by 6.9e-4. It is not built.
- *The tests.* Eight tests of `tests/test_active_set.py` had to change for rules 3, 5 and 6,
  as in the maintainer's run: one whose stand-in for `_try_move` returned no value, and
  seven in which the start is now left for a lower place and converges there, where the
  tests had asked that it is not verified. Two more take the new argument of
  `_has_other_curvature`. With rule 1 as it is built one more changes, which took four lists
  from `_ways_down` where there are now five. In the maintainer's run on Linux at `05d5331`
  that is the one test of 594 that fails. Here it was the one of 595, the tests having one
  more by then.
- *A rehearsal of the sampled seeds*, with the script of the bar, on seeds 100000 to 100099
  of the four families and 5000 to 5019 of the seven older ones. Of the 953 results that were
  converged at `5123edc` 2 are lost, `box` 100007 and `saddle` 100088, and from the new end of
  each the module of `5123edc` stays where it is. 118 are gained.

  | Sampled results with a lower point within 1e-4 | The four families | The older families | Both |
  |---|---|---|---|
  | Of those converged at `5123edc` | 32 of 239 | 14 of 714 | 46 of 953 |
  | Of those that are gained | 6 of 71 | 0 of 47 | 6 of 118 |
  | Of all that are converged now | 40 of 308 | 16 of 761 | 56 of 1,069 |

  The share among the results that are gained is smaller in each group than among those
  that were converged. The share among all that are converged now is smaller in the four
  families, and larger in the older ones and over both. Over both it is larger also because
  more results of the four families converge, among which the share is the larger. In the
  older families it is larger by two results that were converged and are converged
  elsewhere, `coupled` 5014, start 5, and `tangled` 5003, start 5: at the first step of each,
  rule 5 takes a part before a whole move, and the run ends converged after 2 steps, 3.4e-14
  and 1.4e-9 above where it ended at `5123edc` and 1.8e-5 and 9.4e-4 away. Beside those two
  new ends the judge finds nothing lower within 1e-5 and a lower point within 3e-5, asked
  radius by radius with a scratch script. In the four families two more such results are
  among the 40, `saddle` 100002 and 100097.

**What stays a known limit**, by the maintainer's decision of 2026-12-28. Issue 136 closes
with this change.

| Part of issue 136 | What became of it |
|---|---|
| 1. No limit on the moves that are searched at a point | The half of rule 1 for the search, above, was to keep a direction that is level but for rounding from being searched, and is not built. No limit on the number of moves is built either: at the end of the problem of section 19.2 the search makes no move, and no case shows one to be needed |
| 2. A part of a move that a limit takes back ends the search along it | A known limit. The maintainer had tried passing over such a part: it took one converged result to the limit of its steps |
| 3. A step that a limit cuts short can end as polish | No fault: the two ends differ by less than the tolerance of 1e-7 |
| 4. A step of the search that the step onto a limit undoes, `shared` 23693, start 4 | A known limit. A trial that counts as lower only if it still is with the variables that it took off a limit put back gives that start its old result, and makes five results of `shared` 23545 end 3e-8 to 6e-8 higher: it blocks ways down that are real |
| 5. The saddles that stay | The second example is settled by rule 3. A fall between two principal directions, and a way down that bends along a constraint which the proof does not hold, stay beyond a test at the point |
| A result within 1e-7 of its least that is left for a nearer point | No fault: below the tolerance |

- *Kind C* of the bar of [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima),
  starts 1 and 2 of `shared` 1947. Issue 136 had
  expected the allowance of issue 129, which is rule 3, to settle it. It does not: both end
  as they did. The maintainer traced the cause:
  along the move that is refused there the model first rises, for 2.2e-4 of it, as at `box`
  100007 and `saddle` 100088 above. Counting such a move as no way down is no cure. In the
  maintainer's runs almost 500 more starts then converge, and the saddle of
  `test_a_saddle_on_a_weakly_held_bound_is_not_verified` is verified too. It stays a known
  limit.
- A converged result promises a minimum to within 1e-7. A lower point that the quantity
  first has to rise for is another minimum, and no finding.

**The bar**, as the maintainer set it on 2026-12-28. It was written here and committed with the
change, its tests and the scripts that hold results to it, before any of its cases was run.
Rule 1 was added to the change on 2026-12-30, before any case was run as well: the cases are
run on the change with the five rules. What had been run by then, on other seeds or with
scratch copies of the module, is above. Every case compares the refinement that is checked out
with that of `b1fc89f`, which is `main` before the change, start by start: its refinement is
that of `5123edc`, to the letter. A result is *lost* if it was converged at `b1fc89f` and is
not now, and *gained* the other way round.

1. A result is judged only if it is lost, or is converged both times at points that differ by
   more than 1e-7 in a scaled variable. Every other result is counted.
2. Of the results that were converged, over all the cases together, at most 1 in 200 is lost,
   and at least ten are gained for each one that is lost. The five lost results that end
   highest are traced, and so is every lost result from whose new end the module of `b1fc89f`,
   started there, goes on. A loss is a fault if one of the rules ends the run there, and none
   if the run took another way and stopped at something that the code of `b1fc89f` has too.
   A fault fails the bar.
3. The share of converged results with a lower point within 1e-4 is not larger than it was.
   It is taken on the first 100 seeds of each of the four families of issue 101 and on the
   first 20 of each of the seven older ones, where the judge is asked beside every result
   that is converged, at `b1fc89f` or now. The line is that, in the four families and in the
   older ones apart, the share among the results that are gained is not larger than the share
   among those that were converged at `b1fc89f`. The share among all the results that are
   converged now is reported beside it, for each group and for both.
4. No start of the four families that is a saddle by the numbers drawn is verified at the
   start.
5. The two batteries of the ranges of section 13.6, `optimizer_range_ends.py` and
   `optimizer_range_units.py`, print what they print at `b1fc89f`: no range that is a number
   is another number.
6. The seven examples of [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima)
   are met, the second of them, which is the example of
   issue 129, at its least. The kept case of issue 76 is as "What was known" has it.
7. The recovery of section 18.2 with `speed_variance` bounded converges, the other
   recoveries print the digits that they print at `b1fc89f`, the case of 60 variables of
   section 13.6 ends at the same digits after the same number of iterations, and the problem
   of section 19.2 keeps the coils that it keeps at `b1fc89f`.
8. The calls of `refine` of the batteries take no more than 1.10 times as long in all as with
   the module of `b1fc89f`, each call timed with both modules in one process.

The lines are those of the plan but for the first four, which the maintainer put in the place
of its first three. Lines 5 to 8 are its lines 4 to 7, without what they ask of rule 4.

How the share of line 3 is taken was not set, and is answered here in the maintainer's
place. The maintainer's words are that the share of converged results with a lower point
within 1e-4 is not larger than that of `main`, after comparing the newly converged results of
the runs above, of which 22 of 358 had one, with a sample of those that converge at `main` in
the four families, of which 39 of 244 had one. The line compares the same two, in each group
apart: over both groups a share rises with the number of results of the four families that
converge, whatever is beside them. The rehearsal above gives what the other readings give.

On 2026-12-30 the maintainer set what holds if the share among all the results that are
converged now comes out larger than it was in a group of the bar: the change does not wait
for that, provided that for each result which makes the share larger the quantity first
rises on the straight way to the lower point. Such a point is another minimum, and no
finding. For the two results of the rehearsal the maintainer found rises of 1.3e-14, at
`coupled` 5014, start 5, and of 1.9e-13, at `tangled` 5003, start 5. A scratch script gives
4.3e-14 for the first here, on the way to the lower point that the judge finds here, 1.8e-5
away, and 1.9e-13 for the second.

The script of the bar says which results those are, and what the cost does on the way. A
result makes the share larger if it is converged now with a lower point within 1e-4 where
the result of `b1fc89f` was not converged or had none. A result that was converged with
nothing lower beside it and is lost makes it larger as well, by the one that it takes from
the count: it has no lower point to ask this of, and is listed with the lost. The script
lists each result of the first kind on the sampled seeds with what the cost first rises by
on the straight way to a lower point, in rational arithmetic (`least_rise`). The way is from
the point that the judge measures from to the lowest point that it kept, and to every other
point that it kept which is lower by more than counts as none, and the rise that is listed
is the least of them. A result for which the cost is not shown to rise first is counted
apart, and `total` reports both counts for each group. This was added to the script on
2026-12-30, before any case was run.

**The cases.** `optimizer_gained_and_lost.py` is the script of the seeded cases, and none of
the rules was tried on the seeds below. The seeds are off those of the plan, off those of the
maintainer's runs above, and off every seed that
[`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) names.

| Cases | Starts or calls | Lines |
|---|---|---|
| `optimizer_gained_and_lost.py b1fc89f plain 300000 300600`, and the same with `box`, `saddle` and `two` | 600 each | 1 to 4 |
| The same with `weak 600000 600200`, and with `coupled`, `sloped`, `tangled`, `shared`, `curved` and `mixed` | 1,200 each | 1 to 3 |
| `optimizer_before_after.py all moved:b1fc89f`, then `table moved:b1fc89f` | The calls of `refine` of the fourteen batteries | 1, 2 and 8 |
| `optimizer_gained_and_lost.py total` with the outputs of the eleven families and the table | | 2 to 4 |
| `optimizer_range_ends.py` and `optimizer_range_units.py`, at `b1fc89f` and with the change | | 5 |
| `optimizer_left_results.py examples` | 7 | 6 |
| `coil_recovery.py recover 1`, `recover 2`, `recover 2 1e-6` and `pinned`, `optimizer_coil_size.py 3 3 48 12 800 held`, and the optimization of section 19.2 | | 7 |

The batteries are no seeded cases. Their calls are counted in line 2 with the rest, and what
they give is reported apart. A call of them that is lost is listed with how it was judged, and
is not started again at its new end, since the table keeps no problem: this sentence was added
on 2026-12-29, after the first review of the change and before any case was run.

**What the review of the commits of 2026-12-30 found.** The maintainer asked for a review of
their own for what the answers of that day added: the test that holds the magnitudes of a
solve (`d9fb91c`), the point of a proof in the tests of the counterexamples (`0908f7c`),
rule 1 (`2ecd4c4`) and the check of the third line in the script of the bar (`cc4d2de`).

- *The first round.* The review of the physics made the numbers of rule 1 again on macOS:
  the 16, 17 and 20 of the 63 counterexamples, the falls beside `hunt-5550-5`, the 3.85e-15 of
  `wilder-2071-0`, and the 20 results of the 10,800 starts. Of 21 altered copies of the rule,
  19 fail a test, and the other two compute the same as the rule. It found a test of
  `rise_before` that passed without the second derivatives in the slope, since every case
  began where the arrays of its problem count from. And it found the reason that three
  docstrings, three comments and this record gave for the rule too strong: "no trial could
  confirm" such a move. A trial counts a fall from 8 roundings of the values at both ends and
  of the terms, where the rule has 64 at the point. With the cost `2 - s u` from `u = 1/2`, a
  move along which the model falls by 4 to 60 roundings of 2 is set aside by the rule and
  taken by the trial all the same, and the run ends at `u = 1` after one step. The texts now
  say that a trial need not show such a fall. The review of the code reported nothing at the
  confidence that it reports from, and named below it a docstring that told what a
  validation found. `757aae3` has the corrections. It changes no code of the module: without
  docstrings, `src/bforge/_active_set.py` has the syntax tree of `2ecd4c4`.
- *The runs on GitHub.* The branch had no pull request before 2026-12-30, and so no run of
  the tests on GitHub, which runs them on Linux. The first run, at `2ecd4c4`, failed
  `test_a_squared_equality_is_left_no_further_than_its_rounding_error_hides` in four test
  jobs, with Python 3.12, 3.13, 3.14 and 3.15, and the second, at `cc4d2de`, in three. The
  message of `757aae3` calls the second the first. The test had asked that the margin of the
  second constraint ends within 64 roundings of its terms, 64.064 in all. It ends at 1.443e-14
  there, which is 64.995, and at 59.4 on macOS, where the test passed. Rule 3, which the
  branch has since `5606b03`, allows one rounding of each scaled variable times the gradient
  of the margin more, which is one rounding of those terms. The bound of the test is 65.065
  since `757aae3`, with the derivation in its comment.
- *The second round*, on `757aae3`. Both reviews found one sentence of that commit false as
  it stood: that beyond 10 members a point is verified only if the model has no move at all.
  That is so of the test, and the proof of section 13.7 can still verify such a point. The
  sentence is corrected above. The review of the physics made the two new cases of
  `rise_before` and the bound of 65 again by hand, and passed the commit with that note,
  with the note on the message, and with one on a comment that named the docstring of
  `falling_three_ways` for values which the cases beside it derive.
- *The third round* was a reading of the prose of the commit that has this paragraph.

**What the bar gave.** It was run on 2026-12-30, on macOS on arm64, on `757aae3`, with the
tree as committed. The eleven seeded families had been run once before, on `cc4d2de`, while
the first round of the review above was at work: that run kept the results of `b1fc89f` and
what the judge found. On `757aae3` the families read both and refined every start again
with the module of that commit. Each of the eleven outputs is the output of the first run to
the letter. Every other case was run on `757aae3` alone.

| Family | Starts | Converged at `b1fc89f` | Converged now | Gained | Lost | More than 1e-7 apart |
|---|---|---|---|---|---|---|
| `plain` | 600 | 441 | 532 | 91 | 0 | 3 |
| `box` | 600 | 310 | 439 | 129 | 0 | 5 |
| `saddle` | 600 | 258 | 445 | 192 | 5 | 19 |
| `two` | 600 | 411 | 474 | 63 | 0 | 1 |
| `weak` | 1,200 | 1,176 | 1,182 | 6 | 0 | 1 |
| `coupled` | 1,200 | 1,012 | 1,057 | 47 | 2 | 8 |
| `sloped` | 1,200 | 604 | 824 | 220 | 0 | 0 |
| `tangled` | 1,200 | 959 | 1,000 | 42 | 1 | 29 |
| `shared` | 1,200 | 1,194 | 1,194 | 0 | 0 | 1 |
| `curved` | 1,200 | 1,199 | 1,199 | 0 | 0 | 18 |
| `mixed` | 1,200 | 1,200 | 1,200 | 0 | 0 | 0 |
| All eleven | 10,800 | 8,764 | 9,546 | 790 | 8 | 85 |
| The calls of the fourteen batteries | 16,848 | 16,679 | 16,681 | 2 | 0 | 42 |

Of the 10,800 starts, 8,950 give the same result in every number. The steps in all are 32,305
where they were 42,675, and 15 runs use all 300 where 34 did. 480 results end lower than they
did by more than 1e-9 and 48 higher.

- *Line 1.* 93 results of the families were judged, the 8 that are lost and the 85 that are
  converged both times more than 1e-7 apart, and 42 calls of the batteries.
- *Line 2* is met. 8 of the 25,443 results that were converged are lost, where the bar allows
  127, and 792 are gained, where it asks for 80. All eight were traced, with scratch scripts
  that are not in the repository, and none is a fault by the measure of the line.

  | Lost | Comes with | The new end against the old result | From the new end |
  |---|---|---|---|
  | `saddle` 300063 | Rule 3 | 4.1e-2 higher, 0.50 away, and 1.5e-6 from the start | The module of `b1fc89f` stays |
  | `saddle` 300449 | Rule 3 | 6.7e-14 lower, 4.3e-6 away | It stays |
  | `saddle` 300457 | Rule 3 | 7.6e-16 higher, 5.0e-8 away | It moves by 6.7e-12 and is not converged |
  | `saddle` 300518 | Rule 3 | 3.4e-14 higher, 1.8e-6 away | It moves by 1.8e-12 and is not converged |
  | `saddle` 300539 | Rule 3 | 3.2e-15 higher, 4.2e-7 away | It stays |
  | `coupled` 600010, start 5 | Rule 5 | 1.7e-5 higher, 0.50 away | It converges after 12 steps, 3.1e-2 away |
  | `coupled` 600020, start 3 | Rule 5 | 3.9e-4 higher, 1.0 away | It converges after 6 steps, 7.7e-7 away |
  | `tangled` 600085, start 3 | Rule 5 | 0.24 lower, 1.0 away | It moves by 2.6e-6 and is not converged |

  The five of `saddle` are each lost with rule 3 alone, and at the new end of each the module
  of `b1fc89f` stops as well, in two of them after a move of 1e-11 or less that the script
  lists as leaving. None of those ends is reported as converged. Asked beside them all the
  same, with a scratch script, the judge finds a lower point within 1e-4 at three, lower by
  1.65e-9 at 300063, by 3.6e-14 at 300518 and by 1.8e-15 at 300539, and nothing lower at the
  other two. The three others are lost with rule 5 and not without it: a part is
  taken before a whole move, 3 times and once in the two runs of `coupled` and 28 times in
  that of `tangled`, and the run goes another way. In the two of `coupled` what ends the run
  is the count of steps that get nowhere, which `b1fc89f` has: after as many such steps in a
  row as the problem has variables, a further one is no longer taken whatever it does
  (`_Leeway.is_idle_allowed`). With that count never reached, the module that is checked out
  converges from both starts, after 31 and 26 steps. Started afresh at the new end, where
  the count begins again, it ends where the module of `b1fc89f` ends from there, after the
  same steps and at the same cost. The run of `tangled` ends 0.24 lower than it did, at a
  point where either module, started afresh, moves by 2.6e-6 and is not converged.
- *Line 3* is met. In the four families 2 of the 71 sampled results that are gained have a
  lower point within 1e-4, and 38 of the 261 that were converged at `b1fc89f`. In the older
  families none of 48 has one, and 21 of 695. The share among all the sampled results that are
  converged now is smaller than it was in each group: 43 of 331 where it was 38 of 261, 20 of
  742 where it was 21 of 695, and 63 of 1,073 over both where it was 59 of 956. So what the
  maintainer set on 2026-12-30 for a larger share is not called on. Six sampled results have a
  lower point where the result of `b1fc89f` was not converged or had none. For `box` 300042 and
  start 3 of `coupled` 600005 the cost first rises on the straight way to it, by 1.5e-12 and
  1.9e-13. For four of `saddle`, 300024, 300068, 300090 and 300092, it is not shown to rise.
  All four come with rule 3, and each is converged within 1.3e-6 of its start, which is a
  saddle by the numbers drawn. At `b1fc89f` the last two were not converged, at the start, and
  the first two were converged elsewhere, 300024 at a point 0.50 away whose cost is 2.9e-2
  lower. The lower points are 1e-6 to 1e-4 away, and lower by 1.0e-20 to 1.2e-9. On the
  straight way to the lower point that falls from the first, a margin of the problem is below
  zero, by 1.6e-7 to 1.2e-5 in three and by 6.6e-12 in the fourth: the way down bends along a
  constraint, which the table of the known limits has. At 300024 the judge also keeps lower
  points 3e-6 to 3e-5 away that the cost first rises for, by 4.4e-14 to 6.9e-14. The
  maintainer's measure of 2026-12-28 takes a converged result with a lower point beside it for
  a fault, unless the quantity first has to rise for that point. For these four the straight
  way shows no rise and is not feasible, so that it does not settle which they are. The bar
  asks of them what line 3 asks, the share, and the report of the pull request names them.
  These numbers are from a scratch script.
- *What the judge found beside the 85 results that moved*, on all the seeds: 60 have nothing
  lower within 1e-4 beside either end, 3 a lower point beside both, 4 beside the old result
  alone, and 18 beside the new end alone: 10 of `saddle`, 4 of `tangled`, 2 of `box` and 2 of
  `coupled`. Of the 85, 29 end higher than they did by more than 1e-9 and 26 lower.
- *Line 4* is met: no start that is a saddle by the numbers drawn is verified at the start,
  and no start raises an error.
- *The batteries.* None of the 16,848 calls is lost and 2 are gained. 42 calls are converged
  both times more than 1e-7 apart, all of `curved` and `mixed`, whose starts are degenerate.
  The table of the script has 41 of them at another point, which it says from 1e-6 on.
  As the script of issue 101 judges a result that leaves, 26 of them left for a lower end, by
  0.23 to 3.1, one for an end that is as good, and 15 end higher than the old result, by 0.081
  to 1.7: the table prints those 15 as failing, which they were by the bar of issue 101. This
  bar counts them and asks nothing of them. Each is converged, at another minimum than
  before.
- *Line 5* is met: `optimizer_range_ends.py 11 2000` and `optimizer_range_units.py 2026 300`
  print with the change what they print with the module of `b1fc89f`, to the letter.
- *Line 6* is met. None of the seven examples fails, and the second and the last end at the
  least, -1.105285263e-8, with the multiplier 4.421057e-7. In the kept case of issue 76 the
  copies count as no other curvature, and the four copies may be released.
- *Line 7* is met. The recovery of section 18.2 with `speed_variance` bounded converges after
  27 iterations, where with the module of `b1fc89f` it ends after 27 not converged, with the
  same digits. The three other recoveries print what they print with that module but for the
  times: converged after 22 iterations, not converged after 116, and converged after 25. The
  case of 60 variables converges after 213 iterations with either, with the same digits. The
  optimization of section 19.2 converges after 3,001 iterations with either module, after one
  step of the refinement, and keeps the same coils: the currents and the coefficients that the
  two runs kept are equal in every number, and `stage_two_coils.py compare` and `balance` print
  the same for both. The two logs of the run differ in their times and in the memory, and in
  nothing else.
- *Line 8* is met. The calls of `refine` of the batteries took 218.5 s with the module of
  `b1fc89f` and 212.3 s with the one that is checked out, 0.972 times as long.

(validation-one-definition-of-balanced)=
### 13.12 Issues 66, 67 and 135: one definition of "balanced", asked in exact arithmetic

Three issues were open on whether the multipliers of a converged result balance its gradient.
`refine` reported multipliers that leave a seventh of the gradient where the variables are in
units far apart, and counted gradients as independent that depend on one another to the
letter (issue 66). The ranges of the multipliers were `nan` at three kinds of point that the
refinement verifies, because the test that guards them asks more than the refinement does
(issue 67). And a point was reported as converged with a slope left along a constraint, where
a coupling of rounding size hides it from the ordinary step (issue 135). Each asks in its own
way what it means that multipliers balance a gradient at a point that is known to a tolerance.
Rule 4 of the plan of 2026-12-27 gives one definition for the three, and the maintainer
approved it on 2026-12-28 with changes: the file
`docs/decisions/release-3/2026-12-28-issue-66-67-135-one-definition-of-balanced.md` has the
decision. The other five rules of that plan are in
[`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement).

**The definition.** A point is balanced if some point within the tolerance of it has
multipliers of the right signs that balance the gradient there. To first order in the move
that is a linear program (`_balance_program`). Its unknowns are the multipliers `m` of the
working set and a move `d` of the free variables, in scaled variables:

- no free variable moves by more than 1e-7 or past a limit, and a variable on a limit does
  not move;
- the multiplier of an inequality is not negative;
- along a free variable the pull `g + L d - J^T m` is nothing, and on a variable that a limit
  holds it points into the limit, each within what the pull is known to.

`g` and `J` are the gradients of the minimized quantity and of the constraints at the point,
and `L` the second derivatives of the Lagrangian there with the multipliers that the
refinement has. The move is to a point that need not meet the constraints. A pull is known
to 64 roundings of the sum of the magnitudes of its terms, the second derivatives times 1e-7
among them. Where the question is whether the point is balanced, it may also be off by 64
roundings of the value of the minimized quantity and of its terms, where that is more: over
the whole range of a variable, a slope below that changes the quantity by less than it is
known to, which is the measure of rule 1 of
[`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement). Every rate of the program is a
derivative as `_expand` gives it, and none comes from a factorization.

**Where it is asked, and what stays as it was.**

1. *The ranges of the multipliers* (`_multiplier_ranges`). Where the multipliers that the
   refinement reports pass the test that was there (`_balances`), the search that was there
   gives the ends from them, and every end is the number, or the `nan`, that it was. Where
   they do not pass, or where it cannot be told which gradients depend on which, every end
   was `nan`: the ends are now those of the program (`_program_ranges`), the smallest and
   the largest value of each multiplier over it. The second case of issue 66 is a third
   place: gradients that the refinement counts as independent are asked in rational
   arithmetic whether they depend on one another to the letter (`_exact_rank`), and where
   they do, the ends are those of the program, where each was the multiplier given. In all
   three places the program is asked for the ends only where no constraint of the working
   set has a second derivative along a free variable (`_are_ends_asked`): "What the first
   round of the review found", below, has why. Where it is not asked for them, the
   gradients that count as independent are not asked that question either, and each range
   is the multiplier given, as it was.
2. *A point that is about to be reported as converged* (`_asked_for_balance`). A point that
   passed the test and is not balanced is not refused. The shortest move with which the
   program has a point (`_least_move`) is one more move for the refinement to try, whole or
   in part, with the constraints restored at its end. Where the minimized quantity is lower
   there by more than 8 roundings of its two values, the refinement goes on. Where it is
   not, or where no move gives the program a point, the result is converged as it was, and
   every end of the ranges of the multipliers of its working set is `nan`: no multipliers
   are known to be those of a minimum within the tolerance of the point. A trial of the
   refinement also takes a move whose fall its model cannot see, if the quantity does not
   rise along it: that is not enough here, since a point is left only with a lower one in
   hand.
3. *The multipliers that are reported* (`_nearest_multipliers`). Where the ends are those of
   the program, and the multipliers of the refinement are not of a point of it, the
   multipliers reported are those of the point of the program for which the largest
   difference from them is least. Everywhere else they are the multipliers that were
   reported before, to the last digit.

**How it is computed.** In rational arithmetic, and with no solver of linear programs that
works in floating point: the decision of 2026-12-06 (`docs/decisions/release-3.md`) took the
ends of the ranges away from one. Where a point is asked whether it is balanced, which is
the second use, a check comes first that solves no program: the program is set
up, and the multipliers at hand, with the move of the free variables that leaves the least
pull along them (`_balancing_step`, by least squares in floating point), either meet every
condition to the letter or do not (`_is_met`, one pass over the conditions). The plan had
named the step to the stationary point of the model for that move. That step keeps the
constraints, where the move of the program is free of them, and the multipliers at hand pass
with it less often: at 2,769 of the 3,796 converged results below, against 3,535. Where the
check fails, the program is solved by the simplex method in two phases on a tableau of
rationals (`_exact_largest`), with Bland's rule for the pivots, so that it ends. Its answer
has no rounding: a point or the proof that there is none, and each end as a rational or as
unbounded. Where the ends of the ranges are those of the program, it is solved for them and
for the multipliers that are reported, with no check before.

**The size beyond which the program is not asked** is a number of unknowns and of
conditions, never a time, so that a result does not depend on the machine: 16 unknowns, which
are the multipliers of the working set and the moves of the free variables, and 64
conditions (`_is_asked`). The time of a solve grows quickly with both, and so does the length
of the rationals. With scratch scripts that are not in the repository, on macOS on arm64:

| Program | Unknowns | Conditions | One solve |
|---|---|---|---|
| The converged results of the eleven families below | up to 12 | up to 36 | 0.09 to 1.8 ms in the median of a family, 24.5 ms at the most |
| Made for the timing | 15 | 51 | 0.19 s |
| Made for the timing | 20 | 68 | 0.88 s |
| Made for the timing | 25 | 85 | 2.5 s |
| Made for the timing | 30 | 102 | 7.4 s |
| A kept expansion of the coil problems of section 13.6, 60 variables | 61 | 241 | stopped after 17 minutes, not ended |

The ranges take one solve for a point and two for each multiplier, and one more for the
multipliers that are reported. Beyond the size nothing is asked: not the program, not the
check that comes before it, and not whether gradients that count as independent depend on
one another to the letter.
The ranges are what they were, and a converged result is what the second-order test says.
Nothing would follow from the check alone, since a point is not refused for what it lacks,
and rational arithmetic has its cost there. On four kept expansions of those coil problems
the check takes 0.02 to 0.03 s with 60 free variables and 0.11 to 0.12 s with 128, where the
multipliers of the model of the working set meet the program at all four. The rank of
gradients made for the timing takes, in rationals, 0.19 s for 20 gradients along 128
variables, 2.3 s for 30 along 400 and 26 s for 60 along 400. The first commit of the change
asked that rank of every converged point with independent gradients, at any size, and the
check as well: the first round of its review found the cost of the rank, and both are now
asked within the size alone. Nothing is asked either where the working set
gives another curvature for other multipliers (rule 2 of
[`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement) says where): the
second derivatives of the program would then depend on its unknowns.

**The examples of the issues.** The exact ends are by hand, and the tests that hold each
case have the derivation. The second column is what `74bb98b` gives, which is `main` before
the change.

| Case | `74bb98b` | Exact ends | With the change |
|---|---|---|---|
| Issue 66, case 1: units 2**66 apart, with the multipliers -245760, 0 and 0 that the refinement returned | `nan` for every end | from -204800; up to -5 * 2**-15, which is -1.52587890625e-4; from 0 | -204800.00000001 and no upper end; no lower end and -1.5258789062497e-4; 0 and no upper end. The multipliers reported are -204800.00000001, -1.5258789062497e-4 and 0 |
| Issue 66, case 2: a gradient that depends on the two others to the letter, with the multipliers -1, 3 and 4 | each range the multiplier given | up to 3; from -1; from 0 | up to 3.00000009; from -1.00000009; from 0. The multipliers are kept |
| Issue 67, case 1: a point verified with a limit released | `nan` for every end | 1 to 1.001; 0 to 0.999; 0 to 0.999 | those, each within 3e-13 |
| Issue 67, case 2: a multiplier reported as zero that the model has below zero | `nan` for every end | from 0; from 0.9999999 | 0 and 0.9999998999999716, each without an upper end |
| Issue 67, case 3: a multiplier of zero that comes out at a rounding above zero | `nan` for every end | 0 to 2; 0 to 2; 1; 0 | 0 to 2.0000000000001 twice; 0.99999999999991 to 1.00000000000009; 0 to 7.9e-30 |

Case 1 of issue 67 has no multipliers of the right signs at the point itself. The balance
along the first variable asks that the three come to 2. The limit then holds the second
variable only if the first multiplier is at most 1, and the third only if the two others come
to at most 0.999: together that is at most 1.999. Its minimum is 5e-8 away along the first
variable, which is within the tolerance, and the ends of the table are those over every point
that near. In case 2 of issue 66 the
ends are wider than the exact ones by 9e-8: the gradient of the third constraint is 2**-19
of those of the first two, and what the pulls are known to, 64 roundings of their terms, is
that much of its multiplier. The ends of the
program are over what the derivatives are known to, and not over the derivatives taken as
exact.

**A question that is open**, put to the maintainer on 2026-12-30. The maintainer's answer to
question 2 of the plan gives a pull the larger of the two allowances. For the ends of the
ranges that gives wrong numbers where the units are far apart. In case 1 of issue 66 the
value of the minimized quantity and its terms come to 1.6e10, and 64 roundings of them to
2.3e-4, where the terms of the pull along the first variable come to 2.5e-10. With that
allowance the program gives the first multiplier from -2.58e11 and the second up to 960,
where the exact ends are -204800 and -1.5e-4. As built, the larger allowance decides whether
a point is balanced, which is what `refine` asks of a point, and the ends are found with the
roundings of each pull's own terms alone. Where the ends are those of the program and only
the larger allowance gives it a point, the point is balanced and those ends are `nan`. On
the seeds below, 25 converged results have a point with the larger allowance alone, and the
ends of none of them are those of the program: the search gives the ends of 24, as before,
and the 25th has `nan` for the other curvature of its working set. One argument of
`_balance_program` holds the difference. The change is not merged before the maintainer has
answered. In the message of 2026-12-30 those two ends were given as -1.29e11 and 480. They
are that for the same case written with a cost that is zero at the point, where the cost of
the test is -8.05e9 there: with the larger allowance the ends depend on a constant that is
added to the cost, and with the roundings of each pull's own terms they do not.

**What was known when the bar was written**, on seeds that the bar does not use: seeds 0 to
99 of the seven older families, 4,200 starts, and seeds 100000 to 100099 of `plain`, `box`,
`saddle` and `two`, 400 starts, refined on macOS on arm64 with scratch scripts that are not in
the repository.

- *What the program says of the results that are converged at `74bb98b`.* Of the 3,796 of
  the older families, the multipliers at hand pass the check at 3,535 with the larger
  allowance. The program has a point at 3,787 and none at 9, which are 2 of `coupled` and 7
  of `tangled`. With the roundings of each pull's own terms alone it has a point at 3,762 and
  none at 34: 3 of `shared`, 3 of `weak`, 2 of `coupled` and 26 of `tangled`. At 56 of the
  3,796 the working set gives another curvature for other multipliers, one of the 9 among
  them. Of the 308 converged results of the four families the program has a point at all
  but one, of `saddle`, which is of that kind as well.
- *What the second use changes on those seeds.* Eight results are converged at `74bb98b`,
  not balanced, and asked. At two no move gives the program a point (`tangled` 9, starts 2
  and 4). At five the move is tried and does not end lower: `coupled` 6, start 5, and
  `coupled` 9, start 3, whose moves are 7.2e-7 and 1.5e-7 long, and `tangled` 47, start 3,
  `tangled` 58, start 2, and `tangled` 92, start 3, whose moves are 1.7e-4, 4.8e-7 and 9.8e-5
  long. Those seven stay where they were, converged, with ends that were numbers and are
  `nan`. At one the move is taken: `tangled` 73, start 5, ends converged 4.6e-7 away, lower
  by 7e-15, at a cost of -0.125, at a point that is not balanced either, so
  that its ends are `nan` too. No result is lost and none is gained: 3,796 and 308 are
  converged with the change as before. The steps of the older families are 13,552 in all,
  where they were 13,551. No result of the four families changes. Start 4 of `tangled` 82,
  which the maintainer named for a right result that a veto would lose, is balanced as the
  question is built.
- *On the seeds of issue 135*, 10000000 to 10000149 of `tangled`, which the plan had tried
  and the bar does not use: 900 starts, of which 736 are converged at `74bb98b`. Thirteen
  results change. Seven stay where they were, converged and not balanced, with ends that
  are `nan`: no move gives the program a point at four of them (starts 2 and 3 of seeds
  10000065 and 10000131), and the move does not end lower at three (10000100, start 4,
  10000129, start 5, and 10000130, start 5). Four take the move and end converged
  elsewhere, each lower: starts 0, 1 and 2 of seed 10000129, by 5e-14, 2.6e-11 and 1.3e-10
  of the cost, 1.9e-6 to 2.3e-4 away, and start 1 of seed 10000145, by
  5.8e-8, 0.44 of the range of a variable away, after 120 steps where it took 15. Two are
  lost.
- *The two that are lost* are starts 0 and 4 of `tangled` 10000145. At `74bb98b` they
  converge after 7 and 10 steps. With the change they end after 147 and 161 steps, not
  converged, with "the iteration limit was reached", 2.9e-3 and 0.33 of the range of a
  variable away and lower by 3.8e-10 and 4.3e-8. Traced with a scratch script: each run
  passes the test 9 and 10 times on its way. Each time the point is not balanced and lacks a
  move 9.2e-7 long, of which the trial takes 3.9e-7, and the cost falls from one such point
  to the next by 4e-13 to 2e-10. Between them the ordinary step and the search of issue 101
  take the steps, and the run ends when that search gives its 31st step, which is one more
  than `_SEARCH_STEP_LIMIT` allows. Start 1 of the seed goes the same way and arrives, with
  23 steps of the search. The judge finds a lower point within 1e-4 beside each of the three
  results of `74bb98b`, and none beside the new end of start 1: the three were converged
  short of a minimum, on a slope that the ordinary step does not see. From the new ends of
  the two that are lost, the module of `74bb98b` goes on. By the measure of line 2 of the
  bar below, such a loss is of a run that took another way and stopped at something that the
  code of `74bb98b` has too. The count of that line does not ask why: it asks ten results
  gained for each one lost, and the rule gains none, since it verifies no point that the
  test does not. On these seeds and those above, 5,500 starts in all, 2 results are lost
  and none is gained. If a result of this kind is among the cases of the bar, line 2 is not
  met.
- *A variant that was measured and is not built.* With the direction of the missing move
  tried first as far as the limits of the variables allow, in the parts in which the
  refinement tries any move, and the move itself after it, none of the 5,500 starts is lost
  and none is gained. Ten results end elsewhere, each lower: `coupled` 9, start 3, by 1.0e-9,
  `tangled` 47, start 3, by 0.033, `tangled` 58, start 2, by 1.6e-8, `tangled` 73, start 5,
  the three of seed 10000129 that move as built, and the three of seed 10000145, by 4.5e-8,
  5.8e-8 and 8.5e-8 after 18, 24 and 14 steps. The steps are 25,255 in all, against 25,207 at
  `74bb98b` and 25,614 with the rule as built, and 12 results have ends that were numbers
  and are `nan`, against 17. The maintainer's answer to question 3 names the move that the
  program lacks, and this is another move: it is put to the maintainer, and the change has
  the rule as it was approved.
- *The ranges*, as they are with the corrections of the first round of the review, which
  were made after the bar was written. An end was `nan` at 18 of the 4,104 converged
  results, and is at each of them with the change. At 8 the working set gives another curvature and the program is not
  asked: `saddle` 100074, start 0, five starts of `tangled` 13, `tangled` 39, start 1, and
  `tangled` 93, start 2. At 4, the starts 0, 1, 3 and 5 of `weak` 78, a constraint of the
  working set is curved along the free variable, and the program is not asked for the
  ends: the first commit of the change gave numbers there, and the first round of its
  review showed them to be too narrow. At 6 the search does not resolve one end or two and
  gives the others, as before: starts 2 and 3 of `weak` 31, 3 and 5 of `weak` 48 and 3 and 5
  of `weak` 77. An end that the search leaves open is not asked of the program. The program takes every rate to the letter, and a rate that is the
  rounding of a difference bounds, at some very large value, a multiplier that nothing
  bounds: the search counts such a rate as zero and leaves an end open where it cannot
  tell, and the program has no such doubt to give. With the 8 results of the second use
  whose ends are `nan` now, 26 converged results have an end that is `nan`. On these seeds
  the first use gives no end that was `nan`: what it gives is in the table of examples
  above and in the battery of the review, below.
- *The battery of the units.* `optimizer_range_units.py 4242 100` prints the same table
  with the module of `74bb98b` and with the change: no wrong end, and in every row the same
  number of corners with an end that is `nan`. Its corners have multipliers that balance to
  the letter, so that the search gives their ends, as before.
- *The reported multipliers*, with those corrections as well, are those of `74bb98b` at
  each of the 4,103 results of those seeds that are converged both times with every
  variable at the same number: with the first commit they were others at the four results
  of `weak` 78. The one
  result whose move was taken has the multipliers of its new end.

**Where two things that were approved do not agree**, and what is built. The plan had every
range that is a number stay that number, and the maintainer's answer to question 4 has the
ranges `nan` where the working set gives another curvature for other multipliers. At such a
working set the search gives every end as a number at `74bb98b`, at 49 of the 56 converged
results of the older families above that have one. As built those numbers stay, and it is
the program that is not asked there. The other reading would turn the ends of those 49
results to `nan`.

**What stays a known limit.**

- A converged result that is not balanced, at which the move is refused or there is none,
  stays converged, by the maintainer's answer to question 3: a point is left only with a
  lower one in hand. Its ends say so, being `nan`.
- Beyond 16 unknowns or 64 conditions, and where the working set gives another curvature for
  other multipliers, nothing is asked, and the ends that were `nan` stay so. The coil problems of sections 13.6 and 19.2 are beyond the
  size.
- Where a constraint of the working set has a second derivative along a free variable, the
  program is not asked for the ends. They are `nan`, or what the search gives, or the
  multiplier given where gradients count as independent.
- An end that the search gives is measured from the multipliers of the refinement, which
  pass its test where they balance the gradient within a part in a million. With units up
  to 2**30 either way of 1 such ends are off by 1 to 9 parts in a million at 2 of the 4,200
  draws of the review's battery, below, with the same numbers at `74bb98b`, and at one
  draw a multiplier of zero is reported as 1.1e-15. Issue 66 counts such ends as wrong,
  the plan kept every end of the search as it is, and issue 148 has the three cases.
- The search for the ends (`_furthest`) stays in this release, by the maintainer's answer to
  question 7. Its retirement is a line of issue 39.
- The ordinary step is as it was. Issue 135 asked that it see the slope which a coupling of
  rounding size hides. The question of balance is asked in its place of a point which that
  step takes for stationary, where the program is small enough to be asked. On the seeds
  of the issue it finds 13 such results of 736, as above. Whether each is of the cause that
  the issue traced was not looked at, and its own case, seed 10000116, converges as it did
  since the search of issue 101.

**The bar**, as the maintainer set it on 2026-12-28 for both pull requests of the plan. It was
written here and committed with the change, its tests and the scripts that hold results to
it, before any of its seeded cases, its batteries, its recoveries or its run of section
19.2 was run. What had been run by then, on other seeds, is above, with what the
corrections of the first round of the review changed of it said where it stands. The examples of line 6
are no such cases: the tests of the five cases were written with the change, the tests of
the copies of issue 76 and the seven examples were there before it, and seed 10000116 is
among the seeds of issue 135 above.
Every case compares the refinement that is checked out with that of `74bb98b`, start by
start. A result is *lost* if it was converged at `74bb98b` and is not now, and *gained* the
other way round.

1. A result is judged only if it is lost, or is converged both times at points that differ by
   more than 1e-7 in a scaled variable. Every other result is counted.
2. Of the results that were converged, over all the cases together, at most 1 in 200 is lost,
   and at least ten are gained for each one that is lost. The five lost results that end
   highest are traced, and so is every lost result from whose new end the module of `74bb98b`,
   started there, goes on. A loss is a fault if the rule ends the run there, and none if the
   run took another way and stopped at something that the code of `74bb98b` has too. A fault
   fails the bar.
3. The share of converged results with a lower point within 1e-4 is not larger than it was,
   taken as line 3 of the bar of
   [`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement) takes it: on the first 100 seeds of each of
   the four families and on the first 20 of each of the seven older ones, in the two groups
   apart, among the results that are gained against those that were converged at `74bb98b`.
   The share among all the results that are converged now is reported beside it. Where that
   one comes out larger in a group, the maintainer's answer of 2026-12-30 holds: the change
   does not wait for it, provided that for each result which makes it larger the quantity
   first rises on the straight way to the lower point.
4. No start of the four families that is a saddle by the numbers drawn is verified at the
   start.
5. No end of a range that the search gives at `74bb98b` is another number. On the seeded
   cases that is asked of every result that is converged both times with every scaled
   variable at the same number (`ends_counted` of `optimizer_gained_and_lost.py`): the ends
   that were `nan` and are numbers are counted, and so are those that were numbers and are
   `nan`, which the second use makes. The script fails the line for any end that was a
   number and is another. Such an end is then traced: where the gradients of its working
   set depend on one another to the letter, which is the second case of issue 66, each
   range was the multiplier given and is that of the program by design, and that is no
   failure. The two batteries of the ranges of section 13.6,
   `optimizer_range_ends.py` and `optimizer_range_units.py`, print what they print at
   `74bb98b`, but that an end which was `nan` may be a number: the second judges every end
   against rational arithmetic of its own, and fails for a wrong one.
6. The five cases of the table of examples above give the ends of its last column: the tests
   `test_multipliers_that_are_not_those_of_the_point_have_the_ranges_of_the_program`,
   `test_gradients_that_depend_on_one_another_to_the_letter_alone_get_the_programs_ranges`,
   `test_a_point_verified_with_a_limit_released_has_the_ranges_of_the_program`,
   `test_a_multiplier_reported_as_zero_leaves_the_ranges_of_the_program` and the third case of
   `test_the_ends_of_the_multipliers_over_the_program_are_those_of_exact_arithmetic` hold
   them. The seven examples of
   [`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) are met,
   the second of them, which is the example of issue 129, at its least. The tests of the
   copies of issue 76 pass,
   `test_a_coefficient_that_is_rounding_makes_no_other_curvature_of_a_copy` and
   `test_copies_of_a_curved_constraint_are_no_other_curvature_and_a_changed_copy_is`.
   The six starts of `tangled` 10000116, which is the case of issue 135, give what they give
   at `74bb98b`, in every number: each ends converged at a cost of -0.026920265864603.
7. The recovery of section 18.2 with `speed_variance` bounded converges, the other recoveries
   print the digits that they print at `74bb98b`, the case of 60 variables of section 13.6
   ends at the same digits after the same number of iterations, and the problem of section
   19.2 keeps the coils that it keeps at `74bb98b`.
8. The calls of `refine` of the batteries take no more than 1.10 times as long in all as with
   the module of `74bb98b`, each call timed with both modules in one process.

The first four lines are those that the maintainer put in the place of the first three of the
plan, and lines 5 to 8 are its lines 4 to 7, with four differences. Line 5 has two things
that the line of the plan did not name. One is an end that was a number and is `nan`: the
maintainer's answer to question 3 makes such ends, at a converged result that is not
balanced, so that the line counts them. The other is an end that is another number where
the gradients depend on one another to the letter: the plan has that change, for the
second case of issue 66, beside a line that has no exception for it. In line 6 the copies of issue 76 are
asked of the tests that hold them, where the bar of that section asked a kept case of a
scratch script. And line 7 has the case of 60 variables, which the plan did not name and
that bar added. How the share of line 3 is taken was answered in the maintainer's place for
the bar of that section, and is taken the same way here.

**The cases.** `optimizer_gained_and_lost.py` is the script of the seeded cases. The rule was
not tried on the seeds below. The four families were first given the seeds 400000 to 400599:
`plain`, `box` and `saddle` were started on those with the first commit and stopped, as "What
the first round of the review found" has it, and the seeds of the four families were then
moved, so that no seeded case has been run before the bar is. The seeds are off those of the plan, off those of the maintainer's
runs, off those of the bar and of the rehearsal of
[`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement), and off every seed that
[`validation-saddles-verified-as-minima`](#validation-saddles-verified-as-minima) names.

| Cases | Starts or calls | Lines |
|---|---|---|
| `optimizer_gained_and_lost.py 74bb98b plain 410000 410600`, and the same with `box`, `saddle` and `two` | 600 each | 1 to 5 |
| The same with `weak 700000 700200`, and with `coupled`, `sloped`, `tangled`, `shared`, `curved` and `mixed` | 1,200 each | 1 to 3 and 5 |
| `optimizer_before_after.py all moved:74bb98b`, then `table moved:74bb98b` | The calls of `refine` of the fourteen batteries | 1, 2 and 8 |
| `optimizer_gained_and_lost.py total` with the outputs of the eleven families and the table | | 2 to 5 |
| `optimizer_range_ends.py 11 2000` and `optimizer_range_units.py 2026 300`, at `74bb98b` and with the change | | 5 |
| The seven tests named in line 6, `optimizer_left_results.py examples`, and `optimizer_gained_and_lost.py 74bb98b tangled 10000116 10000117` | | 6 |
| `coil_recovery.py recover 1`, `recover 2`, `recover 2 1e-6` and `pinned`, `optimizer_coil_size.py 3 3 48 12 800 held`, and the optimization of section 19.2 | | 7 |

The batteries are no seeded cases. Their calls are counted in line 2 with the rest, and the
ends of their ranges are not compared by `total`. The table of `optimizer_before_after.py`
says for each battery how many calls are the same in every number, ranges included. A call
that stays at its point with other ranges or multipliers is not among them, and the table
does not list it: what differs at such a call, if there is one, is looked at with a scratch
script and reported.

**What the first round of the review found**, on `e2b9a4e`, the first commit of the change.
The seeded families of the bar had been started on that commit, and were stopped by hand four
and a half minutes later, when the first finding came in, with `plain` ended, `box` under
way and `saddle` begun. None of their outputs was read before the corrections below were made,
and the seeds of the four families were moved off those that had been started. The bar is
run on the commit that has the corrections.

- *Ends that depend on the multipliers given, where a constraint is curved.* The program
  takes the second derivatives of the Lagrangian with the multipliers given, as the plan
  wrote it. The physics review showed what that leaves out: another multiplier of a curved
  constraint changes the pull by its curvature times the move, which is of first order in
  the move as the rest of the program is. Its case by hand has `u0` free at 1/2 and `u1` on
  its lower limit, the margins `u0 - 1/2` and `u1 + 1e4 (u0 - 1/2)**2 / 2`, and the cost
  `u0 + u1 + (u0 - 1/2)**2 / 2`. At the point the first multiplier is 1 and the second
  anything from 0 to 1, and over the points within 1e-7 the first goes from 0.9990001 to
  1.0009999. The program gave 1 - 1e-7 to 1 + 1e-7 with the multipliers 1 and 0, which
  balance to the letter, 0.9995001 to 1.0004999 with 1 and 1/2, and the right ends with 1
  and 1 alone. The four results of `weak` 78 above were of this kind: at start 0 the first
  commit reported the first multiplier from 0 to 5.0e-10, and the review found it from 0 to
  2.1e-5 over 401 points within 1e-7 along the free variable. The program is now asked for
  the ends, and for the multipliers to report, only where no constraint of the working set
  has a second derivative along a free variable (`_are_ends_asked`). That is the
  maintainer's answer to question 4 taken further than the test of rule 2 takes it, which
  looks along the directions that the constraints leave open. Whether a point is balanced
  is still asked of the program at a curved constraint, with the second derivatives taken
  with the multipliers at hand: the review asked the eight results of the second use above
  again with the curvature counted with the multipliers of the moved point, and none became
  balanced.
- *Rational arithmetic at any size.* The code review found that the first commit asked the
  exact rank of the gradients at every converged point with independent gradients, whatever
  its size, where beyond 16 unknowns the answer changes nothing: 26 s for 60 gradients along
  400 variables here. The rank is now asked only where the program is, and so is the check
  of the second use, of which nothing followed beyond the size.
- *An end beyond the largest float raised an error.* With 11 inequalities in a chain, every
  number of them between 1e-15 and 1e15, and multipliers that do not balance, the last end
  is a rational of about 1e330, and its conversion raised `OverflowError`. Such an end is
  now the largest float, as the other rationals of the module are given.
- *Faults that no test caught.* Of 64 faults that the physics review made in the new code,
  60 failed a named test, one did not end, and three passed every test: the magnitude of the value in the larger allowance taken with
  its sign, which a test with a cost below zero now holds, and two other ways to choose the
  row that leaves among those that tie in the solver. For those the review found no program
  on which they do not end, among 6,001 degenerate ones, and none is known here: that half
  of Bland's rule stands on its proof and on no test. Of 82 faults made here on the tree of
  the first commit, 79 failed a named test, two did not end within 150 s, and one
  passed: the least move taken for any move that balances, which has its test now.
- *The battery of the review through `refine`*, of its own writing: linear costs over
  linear margins, every number a small whole number times a power of two, with units up to
  2**20, 2**30 and 2**40 either way of 1, each end judged within 1e-6 against the ranges at
  the point in rational arithmetic by an elimination of its own. Run here on seeds 0 to
  1,399 at each of the three, 4,200 draws, with the module of `74bb98b` and with the
  corrections:

  | | Every end right | An end `nan` | A wrong end | Ended elsewhere |
  |---|---|---|---|---|
  | `74bb98b` | 3,822 | 119 | 3 | 256 |
  | With the corrections | 3,935 | 6 | 3 | 256 |

  At 83 of the 119 the multipliers that `74bb98b` reports are outside the exact ranges, and
  at none with the corrections. The three wrong ends are ends of the search, the same
  numbers with both modules: two are off by 1 to 9 parts in a million with units up to
  2**30, and one is a multiplier of zero that is reported as 1.1e-15, with units up to
  2**20. Issue 148 has them. The review itself reported 3,073, 113, 2 and 212 at `74bb98b`
  and 3,182, 4, 2 and 212 on the first commit, for 3,400 draws whose seeds it did not keep.
- *What else the physics review checked by its own means.* It solved 3,000 programs with
  an elimination of its own, which could take 2,974 of them, and set up the program of
  6,000 points from the decision file alone, with either allowance, of which the
  elimination could take 11,798 of the 12,000. The solver agreed on each of the first, and
  in the second whether a program has a point and every end agreed. Outside the change it
  found that `_multiplier_ranges` raises an error of the singular value decomposition for a
  chain of gradients with entries of 1e-30 and 1e30, at `74bb98b` as well: issue 149.

**What the second round of the review found**, on `68c434f`, the commit of the corrections.
The physics review confirmed by its own means what that commit computes: the ends beside
constraints that are not curved along a free variable on 3,780 calls, within 5.3e-12 of
those of an elimination in rationals and the same for three sets of multipliers given, no
end from the program on 3,507 calls beside a curved constraint, the counted size of the
program on 2,700 working sets, and the chain of 11 inequalities, whose last end is now the
largest float. It failed the commit on its tests: of 30 faults that it made in the code of
the commit, four passed every test of `tests/test_active_set.py`,
`tests/test_optimization.py` and `tests/test_validation_scripts.py`. The code review found a
fifth of the same kind. Each has a test now, written from a case by hand, and no line of
`src/` is changed by them.

- The question of balance asked beside a curved constraint only where the ends are: 6 of the
  8 results of the second use above sit beside one, and would have gone back to what they
  were at `74bb98b` unseen. The corner of the test of the curved program, with the
  multiplier 2, lacks a move of 1/9.
- A second derivative between variables on their limits taken for one along a free
  variable: with the margin `u1 + 1e4 u1**2 / 2` in the case by hand above, the ends are
  asked and are `1 - 1e-7` to `1 + 1e-7` and 0 to 1, whichever multipliers are given.
- A constraint outside the working set counted in the size of the program, as an unknown or
  as a condition: the largest program that is asked, with one more inequality whose margin
  is 1/4 at the point, is asked all the same.
- The multipliers at hand checked against the program beyond the size: the result is the
  same, and the test now holds that the program is not set up there.

The review noted, for the maintainer, that gradients which depend on one another to the
letter and count as independent keep the multiplier given beside a curved constraint, as at
`74bb98b`, where the rank could be asked within the size and the ends be `nan`.

**What the bar gave.** It was run on 2026-12-31, on macOS on arm64, on `68c434f`, with the tree
as committed. The optimization of section 19.2 was run last, with the tests and the record
of the following commit already in the tree and `src/` as committed. Every line is met.

| Family | Starts | Converged at `74bb98b` | Converged now | Gained | Lost | More than 1e-7 apart | The same in every number | Ends that were numbers and are `nan`, at the same point |
|---|---|---|---|---|---|---|---|---|
| `plain` | 600 | 522 | 522 | 0 | 0 | 0 | 599 | 2 |
| `box` | 600 | 436 | 436 | 0 | 0 | 0 | 599 | 2 |
| `saddle` | 600 | 440 | 440 | 0 | 0 | 0 | 600 | 0 |
| `two` | 600 | 469 | 469 | 0 | 0 | 0 | 600 | 0 |
| `weak` | 1,200 | 1,186 | 1,186 | 0 | 0 | 0 | 1,200 | 0 |
| `coupled` | 1,200 | 1,071 | 1,071 | 0 | 0 | 0 | 1,197 | 4 |
| `sloped` | 1,200 | 825 | 825 | 0 | 0 | 0 | 1,200 | 0 |
| `tangled` | 1,200 | 979 | 979 | 0 | 0 | 0 | 1,182 | 76 |
| `shared` | 1,200 | 1,183 | 1,183 | 0 | 0 | 0 | 1,200 | 0 |
| `curved` | 1,200 | 1,196 | 1,196 | 0 | 0 | 0 | 1,200 | 0 |
| `mixed` | 1,200 | 1,200 | 1,200 | 0 | 0 | 0 | 1,200 | 0 |
| All eleven | 10,800 | 9,507 | 9,507 | 0 | 0 | 0 | 10,777 | 84 |

- *Lines 1 and 2* are met. No result is lost and none is converged more than 1e-7 away, so
  that none is judged. Of the 26,194 results that were converged, 9,507 of the families and 16,687
  calls of the batteries, none is lost, where the bar allows 130, and none is gained, where
  it asks for none. The steps of the families are 29,828 in all, where they were 29,826.
- *What changed.* 23 results of the families are not the same in every number. At 22 the
  result is where it was, with the multipliers that it had, and ends of its ranges that
  were numbers are `nan`, 84 ends in all: these are converged results that are not balanced,
  at which the move is not taken or there is none. They are start 0 of seed 410235 of
  `plain` and of `box`, starts 2 and 5 of `coupled` 700097, and 18 results of `tangled`, on
  seeds 700012, 700019, 700029, 700102, 700122, 700143, 700157, 700177 and 700179. At one,
  start 3 of `coupled` 700125, the move is taken: the result ends 8.6e-15 away after two
  more steps, lower by 1.9e-15 at a cost of -0.0265, and is not balanced there either. Its
  two ends are `nan` as well, where they were numbers, and the script of the bar does not
  count them, since the result is not at the same point to the last digit. A scratch
  script that refines the starts of those four families with both modules says which they
  are, since the script of the bar counts them. No result of the kind of the two that are
  lost on the seeds of issue 135, above, is among the cases of the bar.
- *Line 3* is met, with nothing to compare: no result is gained. Among the sampled results
  that are converged, 45 of 311 have a lower point within 1e-4 in the four families and 24
  of 772 in the older ones, at `74bb98b` and now alike, and none has one now where the
  result of `74bb98b` had none.
- *Line 4* is met: no start that is a saddle by the numbers drawn is verified at the start,
  and no start raises an error.
- *Line 5* is met. No end that was a number is another number, none that was `nan` is a
  number, and no result that stayed at its point has other multipliers. The 84 ends above
  are numbers that are `nan`. `optimizer_range_ends.py 11 2000` and
  `optimizer_range_units.py 2026 300` print with the change what they print with the module
  and the scripts of `74bb98b`, to the letter. All 16,848 calls of the batteries are the same
  in every number, ranges and multipliers with them: 16,687 are converged both times at the
  same point, and 161 neither time, with the same message.
- *Line 6* is met. The 23 cases of the seven tests pass. None of the seven examples fails,
  and the second and the last end at the least, -1.105285263e-8, with the multiplier
  4.421057e-7. The six starts of `tangled` 10000116 are the same in every number.
- *Line 7* is met. The recovery of section 18.2 with `speed_variance` bounded converges after
  27 iterations. The three other recoveries print what they print with the module of
  `74bb98b` but for the times: converged after 22 iterations, not converged after 116, and
  converged after 25. The case of 60 variables converges after 213 iterations with either,
  with the same digits. The optimization of section 19.2 converges after 3,001 iterations,
  with the same numbers of calls of the cost and of its second derivatives as with the code
  of `74bb98b`, and keeps the same coils: the file of the currents and of the coefficients
  that the two runs kept is equal byte for byte, and `stage_two_coils.py compare` and
  `balance` print the same for both. The run with the code of `74bb98b` is the one that the
  bar of
  [`validation-what-ends-a-run-of-the-refinement`](#validation-what-ends-a-run-of-the-refinement)
  made on `757aae3`, whose `src/` is that of `74bb98b` to the letter.
- *Line 8* is met. The calls of `refine` of the batteries took 279.9 s with the module of
  `74bb98b` and 282.2 s with the one that is checked out, 1.008 times as long.
- *The machine.* Six test processes that the mutation runs of this change had left behind,
  each in a loop without end at a core, ran beside every case of the bar, and were found
  and stopped 37 minutes into the optimization of section 19.2, which took 2,685 s where
  the run on `757aae3` took 1,632 s. They change no result. The times of line 8 are of calls
  that were timed with both modules in turn in one process, under the same load.

## 14. The plasma boundary, the symmetry of a stellarator, the field of a coil set and the squared flux: closed forms and SIMSOPT

`surface_position`, `surface_normal` and `surface_element_area` give the points of a
plasma boundary from its Fourier coefficients, with the unit normal at each point and
the area that each point stands for. `symmetric_coil_set` and `symmetric_coil_currents`
complete the coils of half a field period by the symmetry of a stellarator.
`curve_set_magnetic_field` is the field of a coil set at given points, and `squared_flux`
and `relative_squared_flux` measure what of that field crosses the boundary. Section 14.1
compares them with closed forms and section 14.2 with SIMSOPT, on the boundary and at
the starting coils of a published coil optimization. Section 14.3 reports what the sums
of the functions leave, which no test asserts, and section 14.4, added later, is a
consistency check of the order of the coils.

The cases and the tolerances of sections 14.1 and 14.2 were fixed in the plan of pull
request 9, which the maintainer approved on 2026-12-05, and were committed here before
the functions and their tests were written and before the script of section 14.2 was
run. The plan left the numbers of points of each case open. They are fixed here, with an
estimate of the error of each sum that says why the tolerance of the plan can be met.
Four rows were added to those of the plan. Three have tolerances that are rounding
alone: the volume of a rotating ellipse, in section 14.1, and the order of the coils and
the area and the volume of the whole boundary, in section 14.2. The fourth is a second
number of the published log, at the precision with which the log prints it.

### 14.1 Closed forms: the validation

**Conventions.** With `Np` field periods, the boundary is
`R = sum R_mn cos(m theta - Np n phi)` and `Z = sum Z_mn sin(m theta - Np n phi)`
(J. Lion et al., Nucl. Fusion 61, 126021 (2021), Eqs. (1) and (2)), and its points are
those of half a field period: the poloidal angles `2 pi j / Ntheta` and the toroidal
angles `(k + 1/2) pi / (Np Nphi)`. The normal is along `dr/dphi x dr/dtheta`. A sum
"over the whole surface" is `2 Np` times the sum over these points, because every
quantity below has the two symmetries of the boundary. The coils of half a field period
have the images `R_k r` with their own currents and `Q R_k r` with reversed currents,
where `R_k` turns by `2 pi k / Np` about the `z` axis and `Q = diag(1, -1, -1)`.

**Cases.**

- *Torus.* Major radius 3 m and minor radius 1 m: `R_00 = 3 m` and `R_10 = Z_10 = 1 m`.
  It is taken with 1, 2 and 5 field periods, on grids of 3 by 1, 8 by 5 and 16 by 4
  poloidal by toroidal points.
- *Rotating ellipse.* `R_00 = 1 m`, `R_10 = Z_10 = 0.22 m`, `R_11 = 0.07 m` and
  `Z_11 = -0.07 m`, with two field periods: in every plane through the axis an ellipse
  of semi-axes 0.29 m and 0.15 m about the point at the major radius 1 m, which turns
  by half a turn in each field period. Grids of 4 by 2 and of 12 by 5 points.
- *A boundary of no further symmetry.* `GENERIC_BOUNDARY` of `tests/test_surface.py`:
  poloidal orders 0 to 2 and toroidal orders -1 to 1, with three field periods, every
  coefficient different from zero but `Z_00`, on a grid of 7 by 5 points.
- *A coil set of two field periods.* `BASE_COILS` of `tests/test_symmetry.py`: two
  coils in half a field period, each a circle of radius 0.5 m about the point of the
  circle `R = 1 m`, `z = 0` at the toroidal angle `pi / 8` or `3 pi / 8`, in the plane
  through the axis there, with the current flowing down the leg that is away from the
  axis, and with second harmonics of up to 0.05 m that take it out of that plane. They
  carry 100 kA and 130 kA and have 64 points each. The symmetry makes eight coils of
  them.
- *A circular coil.* Radius 2 m, 300 kA, 128 points. The field is taken, with the
  radius of the coil as the unit of length, in its plane at 0.5, 1.6 and 3 from its
  axis, and beside it at the distances and heights `(1, 0.5)`, `(0.7, -0.4)`,
  `(1.3, 1)` and `(0, 0.8)`. The coil and the points are then turned and moved
  together, by `ROTATION` and `TRANSLATION` of `tests/test_coil_set.py`, so that the
  field beside the coil and off its axis has all three components. In the plane of the
  coil and on its axis the field is along the axis of the coil, which this rotation
  leaves without a component along `x`. This sentence said that no component would
  vanish at any point, and was corrected after the tests had run. The case and its
  tolerance are as they were committed.

**Expected values.**

- The torus has the area `4 pi^2 a R0` and the volume `2 pi^2 a^2 R0`. The volume is
  taken from the functions by the divergence theorem, as a third of the sum of
  `r . n dS` over the whole surface.
- The cross-section of the rotating ellipse has the area `pi (a + e) (a - e)` in every
  plane through the axis, and its centroid is at the major radius `R0`, so the volume
  is `2 pi^2 R0 (a^2 - e^2)`, by the theorem of Pappus applied to each slice. With the
  sign of `Z_11` reversed the cross-section is a circle of varying radius and the
  volume `2 pi^2 R0 (a^2 + e^2)`, 23% more.
- On the boundary of no further symmetry the two tangents `dr/dtheta` and `dr/dphi` are
  taken by JAX from the series, written out in the test. The normal must be
  perpendicular to both, of unit length and along `dr/dphi x dr/dtheta`, and the area
  of an element must be the magnitude of that product times the two steps of the grid.
- By the law of Ampère the integral of the field along the circle `R = 1 m`, `z = 0`,
  which passes through all eight coils, is `mu_0` times the current through it. Each
  coil of half a field period and each of its images carries its current through the
  circle in the same sense, so the integral is `2 Np mu_0 (I_1 + I_2)`, positive along
  the direction of increasing toroidal angle. With the currents of the images `Q R_k r`
  not reversed, it is zero.
- The field of the eight coils obeys `(B_R, B_phi, B_Z)(R, -phi, -Z) =
  (-B_R, B_phi, B_Z)(R, phi, Z)` (L.-M. Imbert-Gérard, E. J. Paul and A. M. Wright,
  arXiv:1908.05360, Eqs. (332) to (334)), and has the same cylindrical components at
  `phi + 2 pi / Np`. It is taken at twelve points with `R` from 0.8 m to 1.2 m and `Z`
  from -0.15 m to 0.15 m.
- The field of the circular coil is `loop_magnetic_field`, which release 0 validated.
- A uniform field `B0` along `z` crosses the torus with the normal component
  `B0 sin(theta)`, so its squared flux over the whole surface is `pi^2 a R0 B0^2`, and
  its relative squared flux is `pi^2 a R0`. `B0` is 0.7 T.

**Tolerances.** Those of the plan. The last column says why each can be met: what the
sums of the case leave, estimated by hand before the code was written. A sum of `N`
points over a period of a function that is analytic in a strip of half-width `s` about
the real axis has an error of the order of `exp(-N s)` (L. N. Trefethen and J. A. C.
Weideman, SIAM Rev. 56, 385 (2014), Theorem 4.2 in the numbering of the preprint, which
is the copy that was read: this sentence first gave the number as 3.2, from memory).

| Quantity | Case | Expected | Tolerance | What the sums leave |
|---|---|---|---|---|
| Area and volume of the whole surface | torus | `4 pi^2 a R0`, `2 pi^2 a^2 R0` | 1e-13 | Nothing: the summands are trigonometric polynomials of order 2 at most in the poloidal angle and do not depend on the toroidal angle, and a grid of 3 points sums them exactly. Rounding alone. |
| Volume of the whole surface | rotating ellipse | `2 pi^2 R0 (a^2 - e^2)` | 1e-13 | Nothing: `r . (dr/dphi x dr/dtheta)` is of order 3 at most in the poloidal angle and in `Np phi`, and even in the toroidal angle once summed over the poloidal one, so 4 poloidal points and 2 toroidal points at the middles of their intervals sum it exactly. |
| Normal against the two tangents, its length and its sense; area of an element | boundary of no further symmetry | 0, 1, positive; the product of the tangents | 1e-12 | No sum is taken. The tolerance on the two scalar products is absolute, for unit tangents. |
| Integral of the field along the circle through the coils, 128 points | coil set | `2 Np mu_0 (I_1 + I_2) = 1.156106 T m` | 1e-10 | A point of the circle at a complex toroidal angle meets a coil where `cosh(s) = (1 + rho^2 + z^2) / (2 rho)` for a point of the coil at the distance `rho` from the axis and the height `z`: `s` is 0.40 or more, and `exp(-128 * 0.40) = 6e-23`. Seen from a point of the circle, the points of a coil are analytic in a strip of `arccosh(2.1) = 1.4`, and `exp(-64 * 1.4) = 1e-39`. |
| Parity and period of the field, as the largest difference of the vectors over the largest field strength | coil set | the symmetric values | 1e-12 | Nothing: the points of an image coil are the images of the points of its coil, so the sums obey the two symmetries term by term. |
| Field as a vector, as the largest difference over the largest field strength | circular coil | `loop_magnetic_field` | 1e-10 | `cosh(s) = (rho^2 + a^2 + z^2) / (2 a rho)`: the nearest point, at 1.6 radii in the plane, has `s = 0.47`, and `exp(-128 * 0.47) = 7e-27`. |
| Squared flux and relative squared flux of the whole surface | uniform field on the torus, 8 by 5 points | `pi^2 a R0 B0^2`, `pi^2 a R0` | 1e-13 | Nothing: the summand is of order 3 in the poloidal angle. |

A wrong prefactor of the field changes the fourth and the sixth row by its ratio, and a
factor of two in the area of an element the first. The sign of a reversed normal does
not show in an area or in a squared flux: the third row and the volumes hold it.

**Result.** Every quantity is within its tolerance, and every difference is rounding.
The tests that assert them are `test_torus_has_its_area_and_its_volume`,
`test_rotating_ellipse_has_its_volume`,
`test_normal_is_perpendicular_to_both_tangents_and_points_outward` and
`test_element_area_is_the_product_of_the_tangents_times_the_steps_of_the_grid` of
`tests/test_surface.py`,
`test_field_circulates_about_the_axis_with_the_current_of_every_coil` and
`test_field_has_the_symmetry_of_a_stellarator_and_the_field_periods` of
`tests/test_symmetry.py`, `test_field_of_a_circular_coil_is_that_of_a_loop` of
`tests/test_coil_set.py` and `test_uniform_field_through_a_torus` of
`tests/test_flux.py`. The differences below are those of a run on macOS on arm64.

| Quantity | Largest difference | Tolerance |
|---|---|---|
| Area and volume of the torus, over the nine grids | 3.3e-16, 2.2e-16 | 1e-13 |
| Volume of the rotating ellipse, over the two grids | 1.1e-16 | 1e-13 |
| Normal against the two tangents, its length, and the area of an element | 1.1e-16, 2.2e-16, 3.3e-16 | 1e-12 |
| Integral of the field along the circle through the coils | none: the same number | 1e-10 |
| Parity and period of the field | 2.8e-16, 5.5e-16 | 1e-12 |
| Field of the circular coil, as given and turned and moved | 3.0e-16, 2.6e-16 | 1e-10 |
| Squared flux and relative squared flux of a uniform field | 2.2e-16, 1.1e-16 | 1e-13 |

With the currents of the images under `Q` not reversed, the integral along the circle
is 5e-18 of its value with them reversed, which
`test_circulation_vanishes_where_the_images_under_the_half_turn_keep_their_currents`
bounds at 1e-10.

### 14.2 SIMSOPT on the boundary of Landreman and Paul at the starting coils of Wechsung et al.: the validation

**Reference.** SIMSOPT 1.11.1, as in section 4: `SurfaceRZFourier` for the boundary,
`create_equally_spaced_curves` and `coils_via_symmetries` for the coils, `BiotSavart`
for their field and `SquaredFlux` for the flux, with its definitions
`"quadratic flux"` and `"local"`. And the log of the published optimization of
F. Wechsung et al., "Precise stellarator quasi-symmetry can be achieved with
electromagnetic coils", PNAS 119, e2202084119 (2022), in the archive of its repository
(`github.com/florianwechsung/CoilsForPreciseQS`, tag `v1.0`), which prints the flux at
its starting coils to four digits.

**Case.** The boundary is that of the precise quasi-axisymmetric configuration of
M. Landreman and E. Paul (Phys. Rev. Lett. 128, 035001 (2022)), with two field periods,
poloidal orders 0 to 5 and toroidal orders -5 to 5, on the grid of 32 by 32 points of
half a field period that the published optimization uses. Its coefficients are read
from `validation/data/input.LandremanPaul2021_QA`, which is the file
`tests/test_files/input.LandremanPaul2021_QA` of SIMSOPT 1.11.1, unchanged. The
repository of the published optimization holds the same file, byte for byte. The coils
are its starting coils: four circles of radius 0.6 m in half a field period, about
points at the major radius 1.1 m and at the toroidal angles `(i + 1/2) pi / 8`, each in
the plane through the axis, with 100 kA each and 160 points, which the symmetry
completes to sixteen. The current flows down the leg of each circle that is away from
the axis, as `create_equally_spaced_curves` of SIMSOPT 1.11.1 has it. The relative
squared flux does not depend on that direction.

**Tolerances.** Those of the plan. The points compared one by one are the twenty of the
grid with the toroidal indices 0, 11, 22 and 31 and the poloidal indices 0, 7, 14, 21
and 28. The area, the volume and the two fluxes are sums over all 1024 points.

| Quantity | Tolerance | Where it comes from |
|---|---|---|
| Position of the twenty points, as the largest difference over the largest distance from the origin | 1e-12 | Both codes evaluate the same series at the same angles. They differ by rounding: SIMSOPT builds the cosines and sines of the toroidal orders by the addition theorem. |
| Unit normal at the twenty points, as the largest difference of the vectors | 1e-12 | The same, for the cross product of the two derivatives. |
| Area of an element at the twenty points, as the largest relative difference | 1e-12 | The normal of SIMSOPT is the cross product of the derivatives with respect to its two parameters, each of which runs from 0 to 1 around the torus. Its magnitude over `2 Np Ntheta Nphi = 4096` is the area of an element. |
| Area and volume of the whole boundary | 1e-12 | `area` and `volume` of SIMSOPT are means over the grid, which stand for the whole torus: `2 Np` times the sums over half a field period. Added to the plan. |
| First point and current of each of the sixteen coils, in their order | 1e-12, and the currents exactly | `coils_via_symmetries` of SIMSOPT turns a coil by `2 pi k / Np` and then applies `Q`, with the current reversed, in the order: every field period in turn, in each the coils as given and then their images under `Q`. Added to the plan, which says that the order is that of SIMSOPT. |
| Field at the twenty points, as the largest difference of the vectors over the largest field strength | 1e-9 | Both codes sum the Biot-Savart integral over the same 160 points of each coil. `BiotSavart` of SIMSOPT has 1e-7 H/m for `mu_0 / (4 pi)`, 1.3e-10 from the CODATA 2022 value (section 7.1). |
| Squared flux over the whole boundary | 1e-9 | `SquaredFlux` is half the mean over the grid of the squared normal field times the magnitude of SIMSOPT's normal, which is `2 Np` times the sum over half a field period. It follows the square of the field: 2.6e-10. |
| Relative squared flux over the whole boundary | 1e-10 | The same with the definition `"local"`. The constant cancels, and rounding is left. |
| Relative squared flux against the published log, `Jflux=2.416e-01` | 3e-4 | The log prints four digits, so its value is known to 2.1e-4 of itself. |
| Square root of the relative squared flux over the mean of the field strength at the 1024 points, against the published log, `sqrt(Jflux)/Mean(\|B\|)=1.476e+00` | 4e-4 | The same: known to 3.4e-4 of itself. The relative squared flux does not change with the size of the field, and this ratio does. Added to the plan. |

**What was known beforehand.** The reference side of this comparison was read while the
plan was written, and part of it was computed then. On 2026-12-05 a research agent of
the planning session, told not to optimize with SIMSOPT, evaluated SIMSOPT 1.11.1 at
these starting coils and reported a relative squared flux of 2.415737e-01 and a mean
field strength of 0.3328950 T, and read the value of the published log. BForge had not
been run on the case, and the functions did not exist. The maintainer decided on
2026-12-05, at the approval of the plan, that the comparisons count as validations with
this stated: every tolerance was fixed while the side of BForge was unknown.

**Script.** `validation/simsopt_stage_two.py`, run with the SIMSOPT of
`tools/setup_reference.sh`. It prints the twenty points with their unit normals and
the magnitudes of SIMSOPT's normals there, the area and the volume, the coefficients
of the four starting coils, the first point and the current of each of the sixteen
coils, the field at the twenty points, the two fluxes and the mean of the field
strength over the grid. It had not been run when this section was committed. It was
run on 2026-12-07, with SIMSOPT 1.11.1, SciPy 1.18.1 and NumPy 2.5.5, after that commit
and before the functions were written.

**Result.** Every quantity is within its tolerance. The tests of
`tests/test_stage_two_validation.py` assert them, with the boundary read from the same
file by a few lines of their own.

| Quantity | Difference | Tolerance |
|---|---|---|
| Position of the twenty points | 3.8e-16 | 1e-12 |
| Unit normal at the twenty points | 1.0e-15 | 1e-12 |
| Area of an element at the twenty points | 8.9e-16 | 1e-12 |
| Area of the whole boundary, 8.722515 m², and its volume, 0.564712 m³ | 2.2e-16, 1.3e-15 | 1e-12 |
| First point of each of the sixteen coils, and their currents | 1.8e-16, and the same currents | 1e-12, exactly |
| Field at the twenty points | 1.3e-10 | 1e-9 |
| Squared flux over the whole boundary, 3.22288e-2 T² m² | 2.6e-10 | 1e-9 |
| Relative squared flux over the whole boundary, 0.2415737 m² | 4.4e-16 | 1e-10 |
| Relative squared flux against the 0.2416 of the published log | 1.1e-4 | 3e-4 |
| Its square root over the mean field strength, 1.476446, against the 1.476 of the published log | 3.0e-4 | 4e-4 |

The field and the squared flux differ by what their tolerances expected, the two values
of `mu_0 / (4 pi)`: with SIMSOPT's field scaled by their ratio, the fields differ by
5.6e-16. The two numbers of the log differ from BForge by the rounding of the log alone:
SIMSOPT 1.11.1 itself has 0.2415737 and, from the mean field strength that the script
prints, 0.3328950 T, the ratio 1.476446.

### 14.3 What the sums leave: reported only

The docstrings say how the error of each sum falls with the number of points, and this
section gives its size, as section 9.7 does for the sums of the other coil functions.
The numbers were measured on 2026-12-07, after the tolerances above were committed, on
macOS on arm64. No test asserts them.

**The field of a coil set at a point.** `curve_set_magnetic_field` was compared, as a
vector and at the point where it is worst, with itself at 1024 or 1280 points on each
coil, and for the circular coil with `loop_magnetic_field` at nine angles within one
step of the grid of the coil, so that the worst place of a point between two points of
the grid is taken. The second column is the distance from the point to the nearest coil
over the spacing of the points along that coil there.

| Coils and points | Distance over spacing | Error over the field strength |
|---|---|---|
| The sixteen starting coils of section 14.2 at the 1024 points of the boundary, the nearest 0.116 m from a coil, with 40, 80, 120 and 160 points on a coil | 1.2, 2.5, 3.7, 4.9 | 3.8e-4, 9.2e-8, 2.7e-11, 3.5e-15 |
| The three coils of `tests/test_coil_set.py` at its seven points, the nearest 0.79 m from a coil, with 16, 24, 32, 48, 64 and 96 points | 1.2, 1.7, 2.3, 3.5, 4.6, 7.0 | 4.9e-3, 4.1e-4, 8.0e-6, 4.1e-8, 7.7e-11, 4.7e-16 |
| A circular coil of radius 2 m at a point of its plane 1.6 radii from its axis, with 16, 32, 64 and 128 points | 1.5, 3.1, 6.1, 12 | 9.4e-3, 7.2e-6, 3.0e-12, 8.7e-16 |
| The same coil at a point of its plane half a radius from its axis | 1.3, 2.5, 5.1, 10 | 6.8e-5, 1.4e-9, 3.5e-16, 5.9e-16 |
| The same coil at a point one radius from its axis and half a radius above its plane | 1.3, 2.5, 5.1, 10 | 3.2e-3, 1.6e-6, 3.0e-13, 6.2e-16 |

Where the points of a coil are no farther apart than a third of the distance from the
field point to the coil, the error was below 1e-5 of the field in every one of these
cases, and below 1e-10 where they are no farther apart than a fifth of it. For the
circular coil the estimate `exp(-N s)` of section 14.1 is 5 to 35 times below the
measured error, where that is above rounding.

At the seven points of `tests/test_coil_set.py` the summed field has no divergence, to
rounding, for any number of points on a coil, because each term of the sum has none.
Its curl is what the sum leaves: 2.8e-4 of the magnitude of the gradient of the field
with 32 points on a coil, 2.5e-9 with 64 and rounding with 96.

**The sums over the boundary.** On the case of section 14.2, with 160 points on a coil,
the area and the relative squared flux of the whole boundary are these.

| Points of half a field period | Area, m² | Relative squared flux, m² |
|---|---|---|
| 8 by 8 | 8.717999557 | 0.2416831 |
| 16 by 16 | 8.722493342 | 0.2415768 |
| 24 by 24 | 8.722515150 | 0.2415684 |
| 32 by 32 | 8.722515358 | 0.2415737 |
| 48 by 48 | 8.722515360 | 0.2415739 |
| 64 by 64 | 8.722515360 | 0.2415739 |

The grid of the published optimization, 32 by 32 points, has the area to 3e-10 of
itself and the relative squared flux of these starting coils to 1e-6. Coils that are
nearer the boundary, or a field with finer structure on it, need more points for the
same error.

### 14.4 The order of the coils at three and at five field periods: a consistency check

**Why.** Section 14.2 compares the order of the coils with SIMSOPT at two field periods,
where the half turn `Q` before the turn `R_k` gives the same coil at every index as `Q`
after it. With three field periods or more it does not (issue 89): `R_k Q` is `Q R_(-k)`,
so that the set of the coils is the same and their order is not.

**Reference.** `coils_via_symmetries` of SIMSOPT 1.11.1. The loops over the field periods,
the flip and the coils, and the sign of the currents, are in `src/simsopt/field/coil.py`,
and what a flipped coil is, in `RotatedCurve` of `src/simsopt/geo/curve.py`.

**Case.** Two coils of order 1, none of whose images is another, with 100 kA and 130 kA,
completed with 3 and with 5 field periods to 12 and to 20 coils: the first point and the current of each,
in their order. With `Q` before `R_k`, the images under `Q` of every field period but the
first would be at other indices.

**Tolerance.** 1e-12 of the largest coordinate for the points, and the currents exactly, as
in section 14.2.

**What was known.** The physics review of pull request 88 compared random coils at 1, 2, 3
and 5 field periods with scripts that are not in the repository, and found the positions
within 7e-16 and the same currents (`docs/decisions/release-3.md`, the entry of 2026-12-12
on issue 74). The result was therefore expected, and this is a consistency check.

**Script.** `validation/simsopt_coil_order.py`. The case and the tolerance were written
before it was run, and are committed together with its result.

**Result.**

| Quantity | Largest difference, with 3 and with 5 field periods | Tolerance |
|---|---|---|
| First point of each coil, over the largest coordinate | 5.6e-16, 2.9e-16 | 1e-12 |
| Current of each coil | none | exactly |

The test is `test_order_of_the_coils_is_that_of_simsopt` of `tests/test_symmetry.py`. It
fails for the half turn before the turn: the first points would then be up to 2.6 m and
2.9 m from those of SIMSOPT at the same index, although the set of the coils is the same.

## 15. Coils files of MAKEGRID: closed forms, the statements of STELLOPT and the loader of SIMSOPT

`read_makegrid_coils` reads a coils file of MAKEGRID, the code of STELLOPT that tabulates
the field of the coils for a free-boundary equilibrium: the number of field periods and,
for each coil, the closed polyline of its points, its current, the number of its group
and its name. `filament_curve_coefficients` fits the Fourier coefficients of a closed
curve to the points of such a polyline. Section 15.1 compares them with closed forms,
section 15.2 compares the reader with the statements with which STELLOPT itself reads a
coils file, and section 15.3 compares the two together with the loader of SIMSOPT, on a
coil of STELLOPT.

The cases and the tolerances are those of the plan of pull request 9, which the
maintainer approved on 2026-12-05, and were committed here before the functions and
their tests were written and before the program of section 15.2 and the script of
section 15.3 were run. The plan has four rows: the example of the page of MAKEGRID with
the field at its centre, the round trip of a Fourier curve, five forms of a coils file
"as the Fortran parser reads them", and the loader of SIMSOPT on one coil of STELLOPT.
What is added to them is said where it stands: two closed forms of the fit in section
15.1, four more forms and the coil of STELLOPT in section 15.2, and in what sense a
set of coefficients is within a tolerance, which the plan left open.

**The format and its two descriptions.** The page of MAKEGRID
(<https://princetonuniversity.github.io/STELLOPT/MAKEGRID>, `MAKEGRID.md` of the branch
`gh-pages` of STELLOPT at commit `86832521a47c230f638c3bf5b022886c398d16cd`) says that
the first line has the number of field periods, that the second starts the filaments,
that the third is read and ignored, and that a coil is a line of `x`, `y`, `z` and a
current for each point, of which "the last point should correspond with the first in a
given loop and have zero current" and carries the number of a group and a name. It gives
a unit, m, for the extents of the grid of MAKEGRID, and none for the points or for the
currents of the file, and it does not say what happens otherwise. The parser is
`parse_coils_file` and
`read_coils_pass2` of `LIBSTELL/Sources/Modules/biotsavart.f` of STELLOPT, read at
commit `8f292717e0eb54c5f9c605bbf797b5e5dd8de141` of its branch `develop`. It says more
than the page, and the reader follows it:

- The first line must contain `periods`, in lower case, and its second field is the
  number of field periods. The two lines after it are not read at all. If a line of the
  file contains `** coils_dot_starts_below **`, the file starts after that line.
- Every line up to one that begins with `end`, in lower case and in its first three
  characters, is a point: `x`, `y`, `z` and a current, read by `READ(line, *)`, the
  list-directed input of Fortran, in which fields are separated by blanks or by commas
  and a number may have an exponent with `E` or with `D`. Nothing after the line of
  `end` is read, and a file may stop without one after the last line of a coil.
- A line ends a coil if six items can be read from it: the four numbers, a whole number
  and a name. Neither a zero current nor a point that repeats the first is asked for.
- The current of a coil is that of its first line, and the currents of its other lines
  are not used.
- The last point of a coil of three lines or more is left out, whatever it is.
  `bsc_construct_coil` of `LIBSTELL/Sources/Modules/bsc_T.f` then leaves out every
  point that repeats the one before it, and a last point that repeats the first, and
  closes the coil from its last point to its first if three points or more are left.
- A coil of one line is a circular coil about the `z` axis, of the radius `x` at the
  height `z`. A coil of two lines is one straight segment, and so is a longer coil of
  which two points are left: STELLOPT does not close it. None of these is a closed
  polyline, and `read_makegrid_coils` raises `ValueError` for each.
- The coils are used as they are listed: nothing completes them by a symmetry
  (`bfield` of `biotsavart.f`), and the number of field periods sets the grid on which
  MAKEGRID tabulates the field (`task_mgrid.f`). A file lists every coil of the torus.
- The field of a coil is its current times `1e-7` times the integral of Biot and
  Savart (`bsc_k2_def` of `LIBSTELL/Sources/Modules/bsc_T.f`), which is
  `mu_0 / (4 pi)` in SI units: the points are in m and the currents in A.

### 15.1 Closed forms: the example of the page, and the fit

**Cases.**

- *The square of the page.* The nine lines of the example of the page of MAKEGRID, as
  the page prints them: three field periods, and one coil of group 1 with the name `SQ`
  and 5 A, through `(0, 0, 0)`, `(1, 0, 0)`, `(1, 1, 0)` and `(0, 1, 0)`, in m, with a
  fifth line that repeats the first point.
- *A curve of order 3.* `GENERAL_CURVE` of `tests/test_curve.py`: seven rows of
  coefficients, none of them zero, the largest 1.5 m. Its closed polyline is that of
  `curve_filament_vertices`, with 7, 8, 16 and 127 points.
- *Points of no curve.* Nine and ten points with coordinates between -2 m and 2 m,
  `ODD_POINTS` and `EVEN_POINTS` of `tests/test_curve.py`, each closed by its first.
- *Eight points of a cosine and of a sine of order 4.* The points
  `(1 + 0.5 cos(4 phi), sin(4 phi), 0)`, in m, at `phi = 2 pi j / 8`: the first
  coordinate is 1.5 m and 0.5 m in turn, and the second is zero at every point.

**Expected values.**

- The reader returns what the nine lines say: 3 field periods, one coil, the four
  corners in the order of the file and then the first again, 5 A, the group 1 and the
  name `SQ`. A decimal number of the file is read to the same number as Python reads
  it, so these are equalities.
- The field of that coil at its centre, `(0.5, 0.5, 0)` m, is
  `2 sqrt(2) mu_0 I / (pi a)` along `+z`, with the side `a = 1 m` and `I = 5 A`:
  5.656854e-6 T. One side, at the distance `a / 2` from the centre, gives
  `mu_0 I / (4 pi)` times the integral of `(a / 2) dx / (x^2 + a^2 / 4)^(3/2)` over the
  side, which is `2 sqrt(2) / a`, and the four sides give the same. The corners are
  listed counter-clockwise seen from `+z`, so the field is along `+z`. It is taken with
  `filament_magnetic_field`, which release 0 validated, from the vertices and the
  current that the reader returns. A coil that was not closed would give three quarters
  of this, and a current taken from the last line zero.
- The coefficients fitted at the order 3 to the closed polyline of the curve of order 3
  are the coefficients of the curve, for each of the four numbers of points. With `N`
  points at the parameters `2 pi j / N`, the sums over the points of the products of
  two harmonics of orders `k` and `l` vanish unless `k = l` as long as `k + l < N`, so
  seven points are enough for the order 3. Fitted at the order 5 to 16 points, the rows
  of the orders 4 and 5 are zero.
- The series through `N` points that oscillates least between them has the orders up to
  `N / 2`, and for an even `N` the cosine of the order `N / 2` alone, with the
  coefficient `(1 / N) sum x_j (-1)^j` (S. G. Johnson, "Notes on FFT-based
  differentiation", MIT Applied Mathematics (2011), section 2). So the curve fitted at
  the order 5 to the nine points and to the ten points passes through them:
  `curve_position` of the coefficients, with 9 and with 10 points, gives the points
  back.
- For the eight points the cosine of the order 4 of the first coordinate is 0.5 m, and
  every sine of the second coordinate is zero: `sin(4 phi)` vanishes at each of the
  eight points and cannot be told from no curve at all. SIMSOPT gives the cosine twice
  that, 1.0 m (section 15.3).

**Tolerances.** Those of the plan, 1e-13 for the field and for the round trip. The plan
left open in what sense a set of coefficients is within a tolerance. It is the largest
difference between two coefficients, in m, over the largest coefficient of the set, as
the tolerance on a field is on the difference of two vectors over the field strength: a
coefficient of a high order is small beside the rounding of a sum over points that are
metres from the origin, and its relative error means nothing.

| Quantity | Case | Expected | Tolerance | What the sums leave |
|---|---|---|---|---|
| Field periods, vertices, current, group number and name | the square of the page | as the nine lines say | exact | Nothing is computed. |
| Field at the centre, as the largest difference of the vector over the field strength | the square of the page | `2 sqrt(2) mu_0 I / (pi a)` along `+z` | 1e-13 | No sum: the field of a straight segment is a closed form. |
| Coefficients, as the largest difference over the largest coefficient | the curve of order 3, with 7, 8, 16 and 127 points, at the order 3, and with 16 points at the order 5 | the coefficients of the curve, and zero beyond its order | 1e-13 | Nothing: the harmonics up to the order 3 are orthogonal on seven points or more. Rounding of a sum of `N` terms. |
| Points of the fitted curve, as the largest difference over the largest coordinate | nine and ten points of no curve, at the order 5 | the points | 1e-13 | Nothing: the series is the one through the points. This row is added to those of the plan. |
| Cosine of order 4 of the first coordinate, and every sine of the second | eight points | 0.5 m, 0 | 1e-13, of 1 m for the sines | Nothing. This row is added to those of the plan, which says that the highest cosine is not doubled. |

**Result.** Every quantity is within its tolerance, and every difference is rounding.
The tests that assert them are `test_example_of_the_page_of_makegrid` and
`test_field_at_the_centre_of_the_example_is_that_of_a_square_loop` of
`tests/test_makegrid.py`, and
`test_fit_recovers_the_coefficients_of_a_curve_from_its_polyline`,
`test_fit_at_a_higher_order_than_the_curve_adds_rows_of_zeros`,
`test_fit_at_half_the_number_of_points_passes_through_them` and
`test_highest_cosine_of_an_even_number_of_points_is_not_doubled` of
`tests/test_curve.py`. The differences below are those of a run on macOS on arm64.

| Quantity | Largest difference | Tolerance |
|---|---|---|
| Field at the centre of the square | 1.5e-16 | 1e-13 |
| Coefficients of the curve of order 3, with 7, 8, 16 and 127 points | 1.1e-16, 7.9e-17, 8.1e-17, 3.0e-16 | 1e-13 |
| The same with 16 points at the order 5 | 8.1e-17 | 1e-13 |
| Points of the curve fitted to nine and to ten points | 2.2e-16, 2.2e-16 | 1e-13 |
| Cosine of order 4 of the eight points, and the sines of the second coordinate | none: the same number, and 4.3e-16 m | 1e-13 |

The tests of `tests/test_curve.py` also hold what no row above has: that the fit of
nine points passes through them from the order 4, which has as many coefficients as
there are points, that the fit cut below that is the closest curve of its order to the
points, that an order above half the number of points adds rows of zeros, and the
symmetries of the fit.

### 15.2 The statements of STELLOPT: the validation of the reader

**Reference.** `validation/stellopt_coils_reader.f90` holds the statements with which
`parse_coils_file` and `read_coils_pass2` of STELLOPT read a coils file, at the commit
above, in the order of that file, and prints each coil where STELLOPT builds it: the
number of its points, the current, the group number and the name it read, and the
points. Its header says what it leaves out. `validation/stellopt_coils_reader.py`
compiles it with gfortran, runs it on each of the texts below and prints what it read,
with 17 digits. The tests hold the same texts and the printed values. It is not
MAKEGRID: STELLOPT was not built, and what the program shows is what these statements
read, under the compiler that was used, GNU Fortran 15.2.0. The rules of list-directed
input speak of blanks and name neither a tab nor a carriage return, and for those the
program shows what this compiler does.

**Cases.** Eleven texts, `FORMS` of `validation/stellopt_coils_reader.py`, each a coils
file. The first five are the forms of the plan, and the next four are added to them. The
tenth came with issue 65 and the eleventh with issue 90, and each has its own paragraph,
below the result of these nine.

| Text | What it has |
|---|---|
| `square` | The example of the page of MAKEGRID. |
| `exponents` | Numbers with the exponent letters `D`, `d`, `E` and `e`, with a signed exponent and no letter (`1.0+1`), with no digit before the point and with none after it, and with a plus sign. The lines of the coil have the currents 1000 A, 2000 A, 3000 A and 0. |
| `commas` | Fields separated by commas, with and without blanks beside them. |
| `carriage_returns` | The example of the page with a carriage return before each line feed. |
| `text_after_end` | The example of the page with `end of the coils` for its line of `end`, and two more lines after it, of which one would be a point and the other is no number. |
| `groups` | Three coils, of the groups 55, 11 and 55 with the names `TF`, `PF` and `TFB`, and the currents 1000 A, -2000 A and 3000 A. The second and the third line of the file are a sentence and a line that would end a coil. |
| `start_string` | Two lines, of which the second is `periods 9`, then the line `** coils_dot_starts_below **`, then the example of the page. |
| `other_fields` | No line of `end`. A point with a fifth field, a point with tabs between its fields, a point with a fifth field that is no whole number and a sixth, and a last line of more than six fields whose point is not the first and whose current is not zero. |
| `separators_at_the_end` | Two points with a comma after their last field, and a name with a slash in it, `NAME/rest`. |

The last case is `validation/data/coils.COIL_OPT_FREE_first_coil`: the three lines of
the header, the 128 lines of the first coil and the line `end` of
`BENCHMARKS/STELLOPT_TEST/COIL_OPT_FREE/coils.COIL_OPT_FREE` of STELLOPT, each line
unchanged. `validation/data/README.md` has its source and its licence. The script
prints its first and its last point.

**Expected values and tolerance.** For each text, `read_makegrid_coils` must return the
number of field periods that the program prints, as many coils, and for each coil the
points that the program prints, in their order and followed by the first, the current,
the group number and the name. Every one is an equality: both read a decimal number to
the nearest number of 64 bits. A name is what the program prints between the brackets.
If the program prints a character that does not show in a name, the reader is held to
the name without it, and the result below says so.

**What was known.** The texts were written from the parser and from the rules of
list-directed input (J3/18-007r1, the interpretation document of Fortran 2018, sections
13.10.2, 13.10.3.1 and 13.10.3.2, and section 13.7.2.3.2 for the form of a number),
which were read for the plan and again for this section. The program had not been
compiled when this section was committed.

**Result.** For each of the first nine texts and for the coil of STELLOPT,
`read_makegrid_coils` returns what the program prints, in every number. The tests are
`test_reader_gives_what_the_statements_of_stellopt_read` and
`test_reader_gives_the_coil_of_stellopt_as_its_statements_read_it` of
`tests/test_makegrid.py`, and `test_texts_are_those_that_the_statements_of_stellopt_were_run_on`
holds the texts of the tests to those of the script. The program read each text as the
parser and the standard had been read to say:

- `1.0+1` is 10, `.5` is 0.5 and `5.` is 5, and `D` and `d` are exponents. The current
  of the coil of `exponents` is that of its first line, 1000 A.
- A carriage return before the line feed changes nothing: the name is `SQ`, and the
  line `end` followed by a carriage return ends the file. This is what the compiler
  does with a character that the rules of list-directed input do not name.
- A tab separates two fields as a blank does, under this compiler.
- The second and the third line of `groups` are not read, though the third would end a
  coil, and the lines after `end of the coils` are not read.
- `start_string` has three field periods, those of the line after the start string, and
  not the nine of the line before it.
- A line with a fifth field alone is a point, and so is a line whose fifth field is no
  whole number, whatever follows. The point of the last line of `other_fields`,
  `(9, 9, 9)`, is left out, and the current of its first line, 4 A, is that of the
  coil.
- A comma after the last field of a point changes nothing, and the name `NAME/rest` is
  read as `NAME`.
- The coil of STELLOPT has 127 points, -3.045e6 A, the group 1 and the name
  `MODULAR_COIL_01`, in a file of 4 field periods.

**A tenth text, added with issue 65.** `digits_of_another_script` has digits that are
not ASCII. Until that issue the reader took any digit of Unicode for a digit, and it now
takes the ten of Fortran alone. The first line of the text is a full-width three
(U+FF13), an asterisk and `periods`, and then `2`. The second line of its coil has a
full-width five (U+FF15) for its fifth field, and a sixth field. Its last line has the
group 7 and, for the name, the full-width three, an asterisk and `T`.

The expected values are equalities, as those of the nine texts: 2 field periods, and one
coil of the points (1, 0, 0), (0, 1, 0) and (0, 0, 1) m with 5 A, of the group 7, whose
name is the last field as the file has it. They are what the rules give. The ten digits
of Fortran are 0 to 9 (J3/18-007r1, section 6.1.3), and the count before an asterisk is an
unsigned integer constant (section 13.10.2). The first field of the first line and the
name are therefore no repeat counts, and each is a value of characters without quotes.
The fifth field of the second line of the coil is no whole number, so that the line is a
point, as the line of `other_fields` with the fifth field `turns` is.

The script writes its texts and reads what the program prints as UTF-8 since this text
was added, where it took ASCII: the nine other texts are the same bytes as before. These
values were written here before the program was run on the text, and they are committed
together with its result.

The program prints them, each one: `periods 2`, and one coil of 3 points with 5 A, of the
group 7 and with the name between its brackets as the file has it, at the three points.
For the nine other texts it prints what the script of `main` prints, line for line. The
test is the tenth case of `test_reader_gives_what_the_statements_of_stellopt_read`.

**An eleventh text, added with issue 90.** `default_integers` has whole numbers at the
two ends of what a default integer of Fortran holds, and beyond them, and two lines that
begin with a tab. Until that issue the reader took a whole number of any size. The
statements read the number of field periods and the number of a group into default
integers. The standard asks of one only that its decimal exponent range be at least 5
(J3/18-007r1, section 7.4.3.1), so that the range is the compiler's. Under the compiler of
this section it has 32 bits, and the reader takes the numbers from -2147483648 to
2147483647.

The first line of the text is a tab and `periods 2147483647`, and the first line of its
first coil begins with a tab. The second and the third line of that coil have the fifth
fields `2147483648` and `-2147483649`, and the second line of the second coil has
`99999999999`, each with a name after it. The three coils end with the groups
`2147483647`, `-2147483648` and `00000000002`.

The expected values are equalities, as those of the other texts: 2147483647 field periods,
and three coils of three points. The first goes through (1, 0, 0), (0, 1, 0) and (0, 0, 1)
m with 5 A, of the group 2147483647 with the name `MOST`. The second goes through
(2, 0, 0), (0, 2, 0) and (0, 0, 2) m with 3 A, of the group -2147483648 with the name
`LEAST`. The third goes through (3, 0, 0), (0, 3, 0) and (0, 0, 3) m with 1 A, of the
group 2 with the name `ZEROS`. A field whose form is not acceptable to the processor for a
whole number is an error (section 13.10.3.1), which leaves its line a point, and a digit
string may begin with zeros. The standard does not settle -2147483648: its model of the
integers (section 16.4) has the same largest magnitude for both signs, 2147483647 with 32
bits. That number is expected to be read because 32 bits in two's complement hold it.

These values were written here before the program was run on the text, and they are
committed together with its result. What was known is what issue 90 reports from the same
program: that it reads neither `periods 2147483648` nor the group `99999999999`, and that
it reads a line that begins with a tab.

The program prints them, each one, -2147483648 among them. For the ten other texts it
prints what the script of `main` prints, line for line. The test is the eleventh case of
`test_reader_gives_what_the_statements_of_stellopt_read`.

**What the program does not decide.** The program stops where STELLOPT builds a coil,
so it does not show which coils STELLOPT leaves open: that is read from
`bsc_construct_coil`, above. And `read_makegrid_coils` raises `ValueError` for a coil
that STELLOPT does not close, for a file on which STELLOPT goes on without what it
needs, and for the forms of list-directed input that no coils file was found to use.
The tests hold each, and `docs/decisions/release-3.md` lists them. It also raises for
a file without a coil, on which STELLOPT stops unless a line of `end` follows the three
lines of the header. It does not raise everywhere STELLOPT stops: a file of more than
1000 groups is read, where `read_coils_pass1` of STELLOPT stops. A coil of the group -1
is read too, the number with which `read_coils_pass1` marks a group that is not in use, so
that STELLOPT counts no group for such a coil. With -1 as the only group it stops, with
`number coilgroups = 0 <= 0`. With other groups `read_coils_pass2` puts the coil beyond the
end of the array of the groups, and what follows is left to the compiler. Reported only,
from the saved modules of STELLOPT compiled as described below: the groups 3 and -1 end in
a segmentation fault, and the groups 1 to 30 and -1 are read without the coil of the group
-1. And STELLOPT finds the group of a coil from differences of default integers, which can
overflow. The program leaves that step out: `default_integers` shows what the statements
read, and not that STELLOPT goes on with such a file. Reported only: the saved modules of
STELLOPT, compiled with the same compiler and with stand-ins for the routines that open a
file, close it and change letters to lower case, stop on that text with
`ID_GROUP != IGROUP`.
A name is returned whole, where STELLOPT reads its first 100 characters into `group_id`
and `read_coils_pass2` gives the first 30 of them to the group (`s_name` of
`bsc_coilcoll`, in `LIBSTELL/Sources/Modules/bsc_T.f`).

### 15.3 The loader of SIMSOPT on a coil of STELLOPT: the validation of the reader and the fit together

**Reference.** SIMSOPT 1.11.1, as in section 4. `load_coils_from_makegrid_file` of
`simsopt/field/coil.py` reads the current of each coil, and
`CurveXYZFourier.load_curves_from_makegrid_file` of `simsopt/geo/curvexyzfourier.py`
takes the points of the lines of four fields, which leaves out the point of the line
that ends a coil. With `X_k` the discrete Fourier transform of a coordinate of the `N`
points, it gives the constant `X_0 / N` and, for each order `k` up to the one asked
for, the cosine `2 Re(X_k) / N` and the sine `-2 Im(X_k) / N`.

**Case.** The coil of `validation/data/coils.COIL_OPT_FREE_first_coil`: 127 points and
a line that repeats the first, with -3.045e6 A, between 9.3 m and 12.3 m from the
axis. Its points are not evenly spaced: the longest segment is 2.08 times the shortest.
Both codes take
the points at equal steps of the curve parameter, in the order of the file. The order
is 20, below half the number of points, so that no coefficient is the doubled one of
section 15.1. `validation/simsopt_makegrid.py` prints the current and the 123
coefficients of SIMSOPT. BForge reads the same file with `read_makegrid_coils` and fits
the polyline of its coil with `filament_curve_coefficients` at the order 20.

**Tolerances.** Those of the plan, in the sense of section 15.1.

| Quantity | Tolerance | Where it comes from |
|---|---|---|
| Current of the coil | 1e-12 | Both read the same field of the same line. Rounding alone: an equality is expected. |
| Coefficients, as the largest difference over the largest coefficient | 1e-12 | Both sum the same 127 points times the same harmonics, SIMSOPT by a fast transform and BForge term by term. The sums differ by rounding: at worst about 127 times 1.1e-16 of the largest coordinate, 12.2 m, which is 1.7e-13 m, beside a largest coefficient of about 10.8 m, the mean of `x`. |

**What was known.** While the plan was written, a research agent ran the loader of
SIMSOPT on the whole file of STELLOPT, at the orders 63 and 20, and reported how far
the curve passes from the points of the file: 2.5e-14 m and 2.7e-3 m. It reported no
coefficient. It also loaded eight points of `1 + 0.5 cos(4 phi)` at the order 4 and
reported the coefficient 1.0 for the cosine of order 4. Neither function of BForge
existed.

**Result.** Both are within their tolerances.
`test_coil_of_stellopt_has_the_current_and_the_coefficients_of_simsopt` of
`tests/test_makegrid.py` asserts them, from a run on macOS on arm64.

| Quantity | Difference | Tolerance |
|---|---|---|
| Current of the coil | none: the same number, -3045000 A | 1e-12 |
| Coefficients, as the largest difference over the largest coefficient | 3.3e-16: 3.6e-15 m, in the constant of `x`, which is 10.76 m | 1e-12 |

Reported only: taken one by one, the coefficients differ by up to 3.7e-12 of
themselves, at the sine of order 14 of `x`, which is -6.0e-5 m and differs by 2.2e-16 m.
That is the sense of a tolerance that section 15.1 sets aside, and in it the 1e-12 of
the plan would not have been met.

Reported only, from BForge alone: the curve of order 20 passes within 2.3e-3 m of the
127 points of the coil, and the curve of order 63, which is the series through the
points, within 1.8e-14 m.

Reported only, from the same script: for the eight points `1 + 0.5 cos(4 phi)`, SIMSOPT
gives the cosine of order 4 the coefficient 1.0 at the order 4, where the series
through the points has 0.5 (section 15.1). Its loader takes twice the real part of the
transform at every order, and at half the number of points the transform holds the
whole of that cosine and not half of it. A series with twice that coefficient misses
each of the points by the coefficient.

## 16. cfspopcon on the reactivity of deuterium and tritium: the values of a test

`tests/test_fusion.py` compares `deuterium_tritium_reactivity` at eight ion temperatures,
from 0.2 to 100 keV, with values that it attributes to the code cfspopcon 9.0.2, at a
relative tolerance of 1e-11. No script in the repository produced them, and the reviewer
of pull request 10 could not run cfspopcon to regenerate them.

**Reference.** cfspopcon 9.0.2, `DTFusionBoschHale.calc_rate_coefficient` in
`cfspopcon/formulas/fusion_power/fusion_data.py`, which cites Bosch and Hale (1992),
Eq. (12) and Table VII. `tools/setup_reference.sh` installs it into
`.reference/cfspopcon_env`, with xarray 2026.4.0, the version of the lock file of
cfspopcon at its tag v9.0.2.

**Script.** `validation/cfspopcon_reactivity.py` gives cfspopcon each of the eight
temperatures of the test in keV, and converts the reactivity that it returns, in cm³/s,
to m³/s with the units of cfspopcon. It stops if the installed cfspopcon is not 9.0.2.

**What was known.** The test passes: `deuterium_tritium_reactivity` agrees with the eight
values to 1e-11. The reviewer of pull request 10 reproduced all eight from its own
implementation of the fit to 3.3e-13, and found its coefficients to be those of the source
of cfspopcon. cfspopcon 9.0.2 was installed, and the source of the function, its
coefficients included, was read before the tolerance was written. It was not run. What
this comparison puts at risk is therefore whether the values are those that cfspopcon
prints, and not the fit.

**Tolerance.** It was written here before the script was run: each value that the script
prints agrees with that of the test to a relative 1e-12. The test writes 13 significant
figures, whose rounding is at most 4.4e-13 of a value, and the expression is evaluated in
double precision.

**What follows.** If every value is within the tolerance, the test takes the values that
the script prints in place of its own, as `validation/README.md` asks, and its comment
names the script and this section. The 1e-12 of this section is then recorded here and
asserted by no test: once the test holds the printed values, nothing is left for it to
compare. The test goes on comparing `deuterium_tritium_reactivity` with them at its
tolerance of 1e-11, which dates from pull request 10. This section claims no standing for
that comparison: it does not know whether the 1e-11 was set before its result was known.
If a value misses, the miss is recorded here, the test takes the printed values all the
same, and its tolerance is not widened: a test that then fails is a finding about
`deuterium_tritium_reactivity`.

**Result.** Every value is within the tolerance. The largest difference is 3.3e-13 of
the value, at 10 keV, within the rounding of the 13 figures of the test. The test now
holds the printed values, and its comment names the script and this section. The first
run stopped in the handling of units of cfspopcon: xarray 2026.12.0, which the
installation had taken, does not take the argument `output_sizes` that cfspopcon passes
to `xarray.apply_ufunc`. With xarray 2026.4.0 the script ran as written. Reported only:
`deuterium_tritium_reactivity` agrees with the printed values to 4.4e-16.

## 17. The sensitivity of the squared flux to deviations of the coils: a closed form, the covariance as printed and sampling

`curve_set_deviation_sensitivity` gives the number `S` by which the expected relative
squared flux of a coil set grows with the variance of the deviations of its coils from
their design: with deviations of the standard deviation `sigma`, the expected value is
`f + sigma^2 S` to second order. Section 17.1 compares it with a closed form and with
the same number taken from the covariance of the deviations as its source prints it.
Section 17.2 compares it with the mean over sampled coil sets. Section 17.3 reports what
no test asserts, and section 17.4 what the function gives where the fields of the coils
cancel.

The plan of pull request 9, which the maintainer approved on 2026-12-05, had two rows
for this function:

| Reference case | Expected | Tolerance |
|---|---|---|
| Infinite correlation angle, which is rigid shifts, on the coaxial pair | Half the Laplacian of the flux in the shift of each loop, from `loop_magnetic_field` | 1e-8 |
| Seeded sampling with the kernel as printed | `f + sigma^2 S` | Four standard errors |

They were confirmed on 2026-12-09, when the pull request started, against what pull
request 9b had merged, and were committed here before the function and its tests were
written. The plan left open the boundary of the first row, the coil set, the correlation
angle, the standard deviation and the number of samples of the second, and the numbers
of points of both. They are fixed here, with an estimate that says why each tolerance
can be met. One row is added to those of the plan, in section 17.1: the same number
from the covariance as printed, with no sampling. Its tolerance is that of the closed
form. A second boundary was added to the closed form after the first results, at the
same tolerance and before its comparison was run: section 17.1 says why.

The confirmation settled two things that the plan left open or had against itself, and
the entry of 2026-12-09 of `docs/decisions/release-3.md` has both. The kernel is
divided by its value at zero, and the series of a deviation is cut at the orders that
the points of a coil tell apart. The conventions below state them.

### 17.1 A closed form and the covariance as printed: the validation

**Conventions.** The coils that the function takes are those of half a field period.
`symmetric_coil_set` and `symmetric_coil_currents` give the `2 Np C` coils of the torus,
and each of them deviates on its own: a coil whose centre line is `r(phi)` is built as
`r(phi) + Xi(phi)`. Each Cartesian component of `Xi` is a Gaussian process in the curve
parameter, with the mean zero and the covariance `sigma^2 rho(phi - phi')`, and the
components and the coils are independent of one another. `f` is the relative squared
flux of the whole boundary: `relative_squared_flux` summed over the
`2 Np Ntheta Nphi` points of the torus, which are the points of `surface_position` and
their images under the two symmetries. One displaced coil breaks both symmetries, so
the points of half a field period do not stand for the others.

The kernel that the source prints is `k(d) = sigma^2 exp(-d^2 / (2 l^2))`, summed over
whole turns to make it periodic, `k~(d) = sum_j k(d + 2 pi j)` (F. Wechsung et al.,
Nucl. Fusion 62, 076034 (2022), Eqs. (2) and (3) in the numbering of the preprint
arXiv:2106.12137v1, which is the copy that was read). `l` is the correlation angle. By
the summation formula of Poisson for a Gaussian (NIST Digital Library of Mathematical
Functions, Eq. 1.8.16, with `x = d / (2 pi)` and `omega = 2 pi^2 / l^2`),

`k~(d) = sigma^2 l / sqrt(2 pi) * sum_n w_n cos(n d)`, with `w_0 = 1` and
`w_n = 2 exp(-n^2 l^2 / 2)` for the orders `n` from 1.

A process with that covariance is a Fourier series whose coefficients are independent,
with the variance `sigma^2 l w_n / sqrt(2 pi)` for the sine and for the cosine of the
order `n`: `cos(n (phi - phi'))` is `cos(n phi) cos(n phi') + sin(n phi) sin(n phi')`.
So the covariance of the deviations is diagonal in the Fourier coefficients of a
deviation, and `S` needs the second derivative of the flux with respect to each
coefficient alone.

The function departs from the kernel as printed in two ways.

- *The value at zero.* `k~(0)` is `sigma^2 c(l)` with
  `c(l) = sum_j exp(-2 pi^2 j^2 / l^2)`: the sum over whole turns adds to the variance
  at a point. `c` is `1 + 7.5e-6` at `l = 0.4 pi`, which is the angle of the source,
  1.2713 at `l = pi`, and it grows as `l / sqrt(2 pi)` without limit. The function
  takes `rho(d) = k~(d) / k~(0)`, so that `sigma` is the standard deviation of a
  component of the deviation at every point of a coil, whatever the angle, and an
  infinite angle is a rigid shift of each coil with that standard deviation in each
  direction. With the kernel as printed the expected flux is `f + sigma^2 c(l) S`.
- *The cut.* The series of a deviation is cut at the order `K = (N - 1) // 2`, with `N`
  the number of points on a coil: the orders below half the number of points, which
  are those that the points tell apart. The variances are divided by their sum over
  the orders that are kept, so `rho(d) = sum_n w_n cos(n d) / sum_n w_n` over the
  orders 0 to `K`. What the cut leaves out is `w_n` beyond `K`: with 32 points and
  `l = 0.4 pi` the first order left out has `w_16 = 3e-88`.

**Cases.**

- *The coaxial pair.* One coil in half a field period, with one field period: the
  circle of radius 1 m about the `z` axis in the plane `z = 0.8 m`, with 100 kA
  counter-clockwise seen from `+z`, on 96 points. Its image under the half turn about
  the `x` axis is the circle in the plane `z = -0.8 m` with its current in the same
  sense. They are the two loops of the plan of pull request 9d. The boundary is the
  torus of the major radius 1 m and the minor radius 0.3 m of that plan, on 12
  poloidal by 8 toroidal points of half a field period, which is 192 points of the
  torus. The correlation angle is infinite.
- *The coaxial pair above a flattened torus.* Added on 2026-12-09, after the results
  below were in. A probe of the function had given a negative `S` for a boundary that
  the field of the pair crosses nearly along its normal, and no case held a negative
  `S`. The loops and their points are those of the first case. The boundary has the
  major radius 1 m and a cross-section that is an ellipse of the semi-axes 0.3 m along
  `R` and 0.02 m along `Z`, on the same 12 by 8 points. Its comparison with the closed
  form was fixed here, at the tolerance of the first case, before it was run: the probe
  had run the function alone, on another grid.
- *A coil set of two field periods.* `BASE_COILS` and `BASE_CURRENTS` of
  `tests/test_symmetry.py`, which section 14.1 describes: two coils in half a field
  period, of 100 kA and 130 kA, which the symmetry makes eight. They have 32 points
  each. The boundary is the rotating ellipse of section 14.1, with two field periods,
  on 12 by 5 points of half a field period, which is 240 points of the torus. The
  centre lines pass at 0.13 m or more from it. The correlation angles are `0.4 pi`,
  which is that of the source, and `pi`.

**Expected values.**

- *Rigid shifts.* With the two loops shifted by `d_1` and `d_2`, the field at a point
  `x` is that of a loop at `x - c_1 - d_1` plus that of a loop at `x - c_2 - d_2`, with
  `c_1` and `c_2` the centres, from `loop_magnetic_field`, which release 0 validated.
  The points of the torus, their normals `(cos(theta) cos(phi), cos(theta) sin(phi),
  sin(theta))` and their areas `a (R0 + a cos(theta))` times the two steps of the grid
  are written out in the test. At an infinite correlation angle the deviation of a coil
  is the same at each of its points, a shift whose three components are independent
  with the variance `sigma^2`, and the shifts of the two loops are independent. The
  expected value of a function of quantities with a covariance is its value plus half
  the sum of its second derivatives times the covariances, to second order (JCGM
  100:2008, Eq. (H.10)), so `S` is half the Laplacian of the flux in `d_1` plus half
  that in `d_2`. JAX takes the second derivatives from the closed form of the field.
  For the flattened torus, with the semi-axes `a` along `R` and `b` along `Z`, the
  normal is along `(b cos(theta) cos(phi), b cos(theta) sin(phi), a sin(theta))` and
  the area of an element is
  `(R0 + a cos(theta)) sqrt(a^2 sin^2(theta) + b^2 cos^2(theta))` times the two steps
  of the grid.
- *The covariance as printed.* The same equation with the positions and the tangents
  of a coil at its points as the quantities, and no Fourier series. A sum written in
  the test gives the field of the eight coils from the positions `r_j` and the tangents
  `r'_j` of each at its 32 points, `mu_0 I / (2 N) sum_j r'_j x (x - r_j) /
  |x - r_j|^3`, and JAX takes all second derivatives of the flux with respect to the
  `6 N` numbers of one coil. The covariance of the deviations of those numbers is
  Eq. (5) of the source: `k~` between two positions, `-k~''` between two tangents and
  `-k~'` and `k~'` between a position and a tangent, with the kernel as printed, the
  sum over whole turns taken from `j = -5` to 5. Half the sum of the products, over
  the three components and the eight coils, with `sigma = 1`, is `c(l) S`.

**Tolerances.** That of the first row is the plan's. The other two rows are added, with
the same tolerance: the third before the code, and the second after the first results,
as its case says. The last column says why each can be met, estimated by hand before
its comparison was run.

| Quantity | Case | Expected | Tolerance | What is left |
|---|---|---|---|---|
| `S` at an infinite correlation angle | coaxial pair | Half the Laplacian of the flux in the shift of each loop | 1e-8 | The sums over the 96 points of a loop. A point of the torus at a complex curve parameter meets the loop where `cosh(s) = (1 + rho^2 + h^2) / (2 rho)`, for a point at the distance `rho` from the axis and the height `h` above the loop: the nearest, at `rho = 1 m` and `h = 0.5 m`, has `s = 0.495`, and `exp(-96 * 0.495) = 2e-21` (section 14.1 has the theorem). Two derivatives with respect to a position multiply that by `(N ds/dx)^2`, some 1e4. The same points of the torus are on both sides. Rounding is left. |
| `S` at an infinite correlation angle | coaxial pair above a flattened torus | The same | 1e-8 | The same sums, further from the loops: the nearest point is 0.78 m below a loop, `s = 0.76` and `exp(-96 * 0.76) = 2e-32`. Rounding is left. |
| `c(l) S` at `l = 0.4 pi` and at `l = pi`, with `c` 1.0000075 and 1.2713 | coil set of two field periods | Half the sum of the second derivatives times the covariances of Eq. (5) | 1e-8 | Both sides take the same sums over the points of the coils and of the boundary. The cut leaves out `w_16`, which is 3e-88 at `0.4 pi`. The sum over whole turns, cut at five, leaves `exp(-50) = 2e-22` at `pi`, for two points of a coil that are nearly a whole turn of the curve parameter apart. Rounding is left, of a sum whose terms have both signs. |

A wrong factor in `S`, such as the half of the equation or the `2 Np` coils of the
torus for those of half a field period, changes every row by its ratio. The first row
holds the weight of the constant term and that an infinite angle leaves no other. The
last holds the variances of the orders against the kernel as printed, and its case of
`l = pi` the division by `c`: without it the row would be off by 27%.

**Result.** Every quantity is within its tolerance, and every difference is rounding.
`test_infinite_angle_gives_half_the_laplacian_in_the_shift_of_each_loop`,
`test_sensitivity_is_negative_where_the_field_crosses_the_boundary_along_its_normal` and
`test_sensitivity_is_that_of_the_covariance_as_printed` of `tests/test_deviation.py`
assert them. The differences below are those of a run on macOS on arm64.

| Quantity | `S` | Difference | Tolerance |
|---|---|---|---|
| `S` of the coaxial pair at an infinite correlation angle | 35.6779 | 8.0e-16 | 1e-8 |
| `S` of the coaxial pair above the flattened torus | -29.6932 | 4.8e-16 | 1e-8 |
| `S` of the coil set of two field periods at `l = 0.4 pi`, compared as `c(l) S = 7.95780` | 7.95774 | 4.5e-16 | 1e-8 |
| `S` of the coil set of two field periods at `l = pi`, compared as `c(l) S = 8.79269` | 6.91607 | 7.7e-16 | 1e-8 |

The flux of the coaxial pair through the torus is 1.7668 m^2, and its second
derivatives in the shift of a loop are 4.2897 in each of the two directions across the
axis and 27.0985 along it: half their sum over the two loops is the 35.6779 of the
table, and no difference of large numbers. The same test asserts that half the sum is
more than a tenth of the largest of them.

Through the flattened torus the flux of the pair is 3.656 m^2, which is 97% of the
largest value that a relative squared flux can have, half the area. Every second
derivative in a shift is negative there, -4.842 across the axis and -20.009 along it:
a deviation lowers the flux on average, and `S` is negative.

### 17.2 The mean over sampled coil sets: the validation

**Case.** The coil set of two field periods and the boundary of section 17.1, with 32
points on a coil, the correlation angle `0.4 pi` and deviations of the standard
deviation `sigma = 1 mm` in the kernel as printed.

**Sampling.** 2,000 pairs of coil sets are drawn with
`numpy.random.default_rng(16)`. For each of the eight coils and each of the three
components, the deviation and its derivative with respect to the curve parameter at the
32 points are one draw of 64 numbers with the covariance of Eq. (5) of the source, with
the kernel as printed and the sum over whole turns from `j = -5` to 5. The draw is made
with the eigenvectors of the covariance, which has fewer than 64 directions of a
variance above rounding. The flux of a sampled coil set is that of the sum of section
17.1 that takes positions and tangents, so that no Fourier series enters. A pair is a
coil set with the deviations `Xi` and one with `-Xi`, which are as probable as one
another. The mean of the two fluxes less the flux of the design has no term of first
order in the deviation, which a single coil set has.

**Expected value and tolerance.** The mean over the pairs of that difference is to be
`sigma^2 c(0.4 pi) S`, within four times its standard error, which is the standard
deviation of the 2,000 differences over the square root of their number. That is the
tolerance of the plan.

**Why it can be met, and what it can tell.** To second order the difference of a pair
is half the second derivatives of the flux times the products of the deviations. For
`m` independent directions of equal weight its standard deviation is `sqrt(2 / m)` of
its mean. Three orders hold 99.9% of the variance at `0.4 pi`, which is five
coefficients for each of three components of eight coils: `m` is between 1 and 120, and
the standard error of 2,000 pairs between 0.3% and 3.2% of the expected increase, where
no directions of opposite curvature cancel in the mean. The test asserts that the
standard error is below 5% of the expected increase, so that four standard errors are
below a fifth of it: a wrong factor of two fails. The terms of fourth order are of the
order of `(sigma / d)^2` of the increase, with `d` the distance from a coil to the
boundary, 0.13 m or more: 6e-5, far below the standard error.

**Result.** The mean is within its tolerance, at 0.05 standard errors from the expected
value. `test_mean_flux_of_sampled_coil_sets_grows_by_the_sensitivity` of
`tests/test_deviation.py` asserts it, from a run on macOS on arm64.

| Quantity | Value |
|---|---|
| Flux of the design | 0.083361 m^2 |
| `sigma^2 c(0.4 pi) S`, with `S = 7.95774` | 7.9578e-6 m^2 |
| Mean growth of the flux over the 2,000 pairs | 7.9603e-6 m^2 |
| Standard error of that mean | 4.7e-8 m^2, 0.59% of the expected growth |
| Difference, in standard errors | +0.05, against a tolerance of 4 |

The covariance of one draw has 13 directions of a variance above 1e-12 of the largest,
of 64, which the test asserts to be fewer than 64.

### 17.3 Other seeds, larger deviations, the points of a coil and the time: reported only

`validation/deviation_sampling.py` prints the numbers of this section. It draws and sums
as the test of section 17.2 does, with the functions of `tests/test_deviation.py`, which
it loads. They were read after the tests of sections 17.1 and 17.2 had run, and no test
asserts them.

**Other seeds.** With 40 other seeds, 100 to 139, and 2,000 pairs each, the mean is at
+0.05 standard errors from the expected value on average, with a standard deviation of
0.95 standard errors. The farthest is at 2.50, and two are beyond 2. These figures are
those of the processor that drew them, which this section did not say (issue 118): the
script draws along eigenvectors that are not unique, and the linear algebra library
chooses them. On an Apple processor, arm64, the script printed them again on 2026-12-25.
With OpenBLAS set to three processors of the x86 family, the script of issue 118 found
standard deviations of 0.79, 0.85 and 0.89 standard errors, and 0, 0 and 1 seeds beyond
2. All agree with the expected value.

**Larger deviations, and one coil set.** With 20,000 pairs of the seed 16, the mean
growth of the flux over `sigma^2 c S`, and the standard deviation of the flux of one
sampled coil set over that growth:

| `sigma` | Mean growth over `sigma^2 c S` | Spread of one coil set over the mean growth |
|---|---|---|
| 1 mm | 1.0012 ± 0.0018 | 22.3 |
| 3 mm | 1.0014 ± 0.0018 | 7.4 |
| 10 mm | 1.0034 ± 0.0018 | 2.3 |
| 20 mm | 1.0103 ± 0.0018 | 1.2 |
| 30 mm | 1.0222 ± 0.0019 | 0.8 |
| 50 mm | 1.0644 ± 0.0020 | 0.6 |

What the mean has beyond 1 is the terms of fourth order and above. At 30 mm it is
0.022, which is `(sigma / 0.20 m)^2`. The smallest distance from a point of a coil to a
point of the boundary is 0.213 m in this case. The hand estimate of section 17.2 took
0.13 m.

The last column is what the result does not give. The flux of one coil set as built
differs from that of the design at first order in its deviations: this coil set is at
no minimum of its flux. At 1 mm the spread of that flux is 22 times the growth of its
mean, and it follows `sigma` where the growth follows `sigma^2`.

**The points of a coil.** `S` of the coil set of section 17.2 with 8 to 96 points on a
coil, as its difference from `S` with 128 points, over that `S`. The second number of
each cell is the share of the variance that the cut leaves out.

| Points | `l = 0.4 pi` | `l = pi` | `l = 0.5` | `l = 0.2` |
|---|---|---|---|---|
| 8 | 1.9e-3, 3e-6 | 2.7e-3, 0 | 7.0e-2, 7.7e-2 | 7.8e-1, 4.8e-1 |
| 12 | 5.7e-4, 5e-13 | 9.9e-4, 0 | 4.5e-3, 5.5e-3 | 3.5e-1, 2.7e-1 |
| 16 | 4.2e-5, 0 | 1.0e-4, 0 | 1.8e-5, 1.5e-4 | 1.5e-1, 1.3e-1 |
| 24 | 1.1e-5, 0 | 1.5e-5, 0 | 6.5e-6, 6e-9 | 2.2e-2, 2.1e-2 |
| 32 | 1.7e-7, 0 | 2.4e-7, 0 | 1.2e-7, 5e-15 | 1.9e-3, 1.9e-3 |
| 48 | 1.8e-10, 0 | 2.1e-10, 0 | 2.4e-10, 0 | 2.5e-6, 2.5e-6 |
| 64 | 4.7e-14, 0 | 6.3e-14, 0 | 3.9e-14, 0 | 2.8e-10, 2.8e-10 |
| 96 | 2.2e-16, 0 | 1.3e-16, 0 | 1.3e-16, 0 | 1.1e-16, 0 |

A share below 1e-20 is given as 0. `S` with 128 points is 7.957745, 6.916076, 6.964127
and 3.882233 at the four angles. Where the cut leaves out less than the sums over the
points of a coil do, the difference is that of the sums, which falls geometrically with
the number of points, as section 14.3 has it for the field. At `l = 0.2` and at
`l = 0.5` with few points it is the cut that is seen, and the difference is the share
that the cut leaves out, within a factor of ten.

For the coaxial pair of section 17.1, whose nearest point of the boundary is 0.5 m from
a loop of radius 1 m, `S` differs from that with 160 points on a loop by 1.3e-2 with 16
points, 2.8e-6 with 20, 8.9e-8 with 24, 2.3e-9 with 28, 9.0e-6 with 32, 1.5e-12 with 36,
3.5e-14 with 40, 4.8e-9 with 48 and 2.3e-12 with 64. It does not fall evenly: 16, 32, 48
and 64 are multiples of the 16 toroidal angles of the boundary, and every toroidal angle
then has the points of a loop at the same places. The 96 points of the test are such a
multiple too, and its difference from the closed form is rounding.

**The time.** One call for four coils in half a field period of two, with 128 points on
a coil and 1024 points of the boundary, took about 4 s on a laptop, the compilation by
JAX included. It takes `3 (2 K + 1)`, here 381, second derivatives for each of the four
coils.

### 17.4 Coils whose fields cancel: reported only

Issue 70 asked what `relative_squared_flux` and `curve_set_deviation_sensitivity` are to
give where the field of the coils cancels at the boundary. Its case has two coils on one
centre line with opposite currents, completed by the symmetry of two field periods,
around a torus of major radius 1 m and minor radius 0.3 m, at 6 by 3 points of the
boundary. The lines of the issue were run again for this section, on macOS on arm64, and
no test asserts what they print, because it is rounding and can differ from one machine
to another.

| Points on a coil, current | Field strength at the 18 points | `relative_squared_flux` | `curve_set_deviation_sensitivity` |
|---|---|---|---|
| 24, 130 kA | 1.9e-19 T to 1.2e-17 T, nowhere zero | 0.434 m^2 | 1.1e34 |
| 16, 100 kA | zero at one point, up to 8.0e-18 T | `nan` | 1.2e34 |
| 12, 100 kA | 5.8e-19 T to 2.5e-17 T, nowhere zero | 0.421 m^2 | -1.3e34 |
| 32, 100 kA | 2.8e-19 T to 2.2e-17 T, nowhere zero | 0.515 m^2 | -3.0e34 |

One of the two coils alone, with its images, gives 0.017 T to 0.3 T at these points with
130 kA, and half the area that the 18 points stand for is 1.480 m^2. The last two rows
were added in the review of the pull request: the sensitivity is of either sign. For the
second row the issue records -1.2e33. That was not reproduced: the physics review ran the
row with the library at the commit that the issue names and got the number of the table.

Neither function was changed. `relative_squared_flux` is given the field and not its
sources, and its result does not change with the size of the field, which
`test_squared_flux_follows_the_square_of_the_field_and_the_relative_one_does_not_change`
holds for a field multiplied by 1e-25: it cannot tell a field that has cancelled from a
small one, and gives `nan` where the field is exactly zero alone. Its second derivatives
with respect to
the field grow as the inverse square of the field strength, which
`test_second_derivatives_of_the_relative_flux_grow_as_the_inverse_square_of_the_field`
holds, so that the sensitivity has no bound where the fields cancel. The docstrings of
the two functions say so, and `docs/decisions/release-3.md` has why no threshold was
added.

## 18. The assembly of a coil set: the functions it joins, closed forms on two coaxial loops, and circular coils recovered from an axisymmetric target

`stellarator_coils` joins the results of sections 4 to 15 for the coils of a stellarator
into one assembly, as `stellarator_plant` joins the models of the plant. Its inputs are
the coils of half a field period, their currents, their winding packs and the tape they
are wound of. Its quantities are the squared flux and the relative squared flux through
the plasma boundary, the length of the coils and the variance of their speed, the
largest force per length, stress, field strength and strain on them, the energy of
their field, four clearances and two bend radii. `curve_speed_variance` says how
unevenly the parameter of a curve runs along it. Section 18.1 compares each quantity of
the assembly with the functions that the sections above validated, called on every coil
of the torus, and with closed forms on two coaxial loops. Section 18.2 is the validation
that the plan of pull request 9 names for the assembly: `optimize` must recover circular
coils from the normal field that they produce on a torus.

The cases and the tolerances of section 18.2 are those of the plan, which the maintainer
approved on 2026-12-05, and the cases and the tolerances of both sections were committed
here before the assembly and its tests were written and before any of it was run. The
plan left open the numbers of points, the limits and the start of the variables, and the
inputs that the flux does not depend on. They are fixed here, with an estimate of what
the sums leave. Two things are added to the plan, each said where it stands: section
18.1, of which the plan had nothing, and five constraints of the recovery, which the
plan did not name. The results came with the code, and two things came after the tests
had first run, each said where it stands as well: a second set of inputs of the two
coils, in section 18.1, and the recovery with the variance of the speed bounded, in
section 18.2.

### 18.1 The functions that the assembly joins, and closed forms

**Conventions.** The coils given are the `C` coils of half a field period. With `Np`
field periods, `symmetric_coil_set` and `symmetric_coil_currents` make the `2 Np C`
coils of the torus of them (section 14.1), and a winding pack of an image has the
rotation of that of its coil at the same curve parameter: an image is its coil turned as
a rigid body, and the centroid frame turns with it. Each coil has `N` points and each
side of a cross-section `S` sampled places. The boundary has the `P` points of half a
field period.

- `squared_flux` and `relative_squared_flux` are those of the whole boundary: `2 Np`
  times the sum over the `P` points. A target is given at those points and is taken to
  have the symmetry of the normal field of a stellarator, which is the same at the image
  of a point under a turn by a field period and opposite at its image under the half
  turn about the `x` axis. The relative squared flux has no target.
- `coil_set_length` is the sum of the lengths of the `C` coils given, and
  `speed_variance` the mean of `curve_speed_variance` over them.
- `peak_force_per_length`, `peak_coil_field` and `peak_tape_strain` are smooth maxima
  over the `C` coils given, in the field of all `2 Np C`: of the magnitude of
  `winding_pack_set_force_per_length` at their `C N` points, of the field strength at
  the `4 S C N` sampled places of `winding_pack_set_peak_field`, and of `tape_strain` at
  their `C N` points. `peak_winding_pack_stress` is the plant's function of the first.
- `stored_magnetic_energy` is `coil_set_magnetic_energy` of all `2 Np C` coils, with
  `winding_pack_inductance_matrix`.
- `coil_coil_distance` and `coil_coil_clearance` are the smooth minima of section 12
  from the `C` coils given to every other coil of the `2 Np C`, and
  `coil_plasma_distance` and `coil_plasma_clearance` those from the `P` points to all
  `2 Np C` coils. `bend_radius` is the smooth minimum of the radius of curvature at the
  `C N` points, and `turn_bend_radius` that of the turns at the four corners of the
  winding packs there.

The smooth maximum of the values `g_k` with the scale `s` is
`s ln sum exp(g_k / s)`, the function of Kreisselmeier and Steinhauser as G. A. Wrenn
has it (NASA Contractor Report 4220 (1989), Eq. (3), with `s` the inverse of its
multiplier). It is at least the largest value and above it by at most `s ln K` for
`K` values (Eq. (6)), by `s ln K` exactly where all are equal. The smooth minimum of
section 12 is the same function of the negated values.

By the symmetry every image of a coil has the values of its coil. A smooth maximum over
all `2 Np C` coils is therefore that over the `C` coils given plus `s ln(2 Np)`, and a
smooth minimum over all of them that over the `C` coils less `l ln(2 Np)`, to rounding:
each value is there `2 Np` times.

**Cases.**

- *Two coils in half a field period of two.* The coils and the currents of section 14.1,
  100 kA and 130 kA, with other second harmonics and 64 points each, about the rotating
  ellipse of that section on 12 by 5 points. Along the radial, the toroidal and the
  vertical direction these harmonics are, in m, `(0, 0.06, 0) sin 2t + (0.03, 0.06, 0) cos 2t`
  on the first coil and `(0, -0.06, 0.02) sin 2t + (0, 0.06, 0) cos 2t` on the second. Until
  issue 114 they were those of section 14.1, whose field has no magnetic axis (section
  20.1). Winding packs of 0.06 m along the normal by 0.04 m, turned
  by 0.6 rad, with 3 places on a side, and a tape of 4 mm. The scales are
  `l = 1e-3 m`, 100 N/m, 1e-3 T and a strain of 1e-5. The target, where one is given, is
  `0.02 T cos(theta) sin(Np phi)` at the poloidal angle `theta` and the toroidal angle
  `phi` of each point: an arbitrary function, the normal field of no coils.
- *Two coaxial loops.* One coil in half of one field period: the circle of radius 1 m
  about the `z` axis in the plane `z = 0.8 m`, traced counter-clockwise seen from
  above, with 100 kA and 64 points. The symmetry gives it the image in the plane
  `z = -0.8 m`, traced the other way with the current reversed, which is a loop with
  the same current in the same sense. The boundary is the torus of major radius 1 m and
  minor radius 0.3 m about the `z` axis, on 16 by 8 points. Winding packs of 0.06 m
  along the normal, which is radial, by 0.04 m, not turned, with 3 places on a side, a
  tape of 4 mm, `l = 1e-3 m`, 10 N/m, 1e-3 T and a strain of 1e-5. This is the reference
  of section 18.2.

**Expected values.** On the two coils, each quantity is rebuilt in the test from the
functions of the sections above, called on all eight coils or on each coil of half a
field period, and nothing is taken from the assembly.

- The squared flux of the whole boundary is the sum, over the four images of the 60
  points under the turns `R_k` and `Q R_k` of section 14.1, of `squared_flux` of the
  field that `curve_set_magnetic_field` of the eight coils has there, with the normals
  turned as the points and the target reversed at the images under `Q R_k`. The relative
  squared flux is the same sum of `relative_squared_flux`.
- The largest force is the sum of Wrenn written out for the magnitudes of the rows of
  the two coils in `winding_pack_set_force_per_length` of the eight, and the stress that
  force times `winding_pack_ratio` over `winding_pack_width`.
- The field strength at each place is rebuilt from `winding_pack_magnetic_field` of its
  coil at the offsets of the place and `curve_set_magnetic_field` of the seven other
  coils at its position, which `curve_position`, `winding_pack_normal` and
  `winding_pack_binormal` give. The places are those that the docstring of
  `side_point_count` describes: `S` on each side, evenly spaced from corner to corner.
- The energy is `coil_set_magnetic_energy` of `winding_pack_inductance_matrix` of the
  eight coils, and the strain, the length, the variance of the speed and the two bend
  radii come from `tape_strain`, `curve_length`, `curve_speed_variance`,
  `curve_bend_radius` and `winding_pack_bend_radius` of each of the two coils.
- The distance and the clearance between coils are `curve_set_coil_distance` and
  `winding_pack_set_coil_clearance` of the eight coils plus `l ln 4`. The distance and
  the clearance to the plasma are `curve_set_plasma_distance` and
  `winding_pack_set_plasma_clearance` of the two coils alone to the 240 images of the
  points: the same gaps as from the 60 points to the eight coils, taken the other way.

On the two loops the expected values are closed forms, and the second loop is written
out as a coil of its own where a function of the sections above is called.

- The length is `2 pi R`, the variance of the speed zero, and `bend_radius` is
  `R - l ln N`, all `N` radii being equal.
- Without a target, the squared flux and the relative squared flux are those of the
  field of two loops of 100 kA in the same sense, `loop_magnetic_field` at the points
  moved by 0.8 m either way. With the normal component of that field as the target, the
  squared flux is zero.
- The energy is `L I^2 + M I^2`, with `L` the self-inductance of one loop, from
  `winding_pack_inductance_matrix` of that loop alone, and `M` the mutual inductance of
  two coaxial circles: the double integral of Art. 701 of Maxwell's Treatise, written in
  complete elliptic integrals as `tests/test_coils.py` has it, `0.1780 mu_0 m` here, 4.6%
  of the `3.88 mu_0 m` that Eq. (92) of arXiv:2310.12087 gives for `L`. The first
  edition, which is the copy that
  was read, prints beside the integral a closed form with another prefactor, sign and
  modulus (p. 306), which gives `-0.0066 mu_0 m` here: the review of the pull request
  found it, and the integral itself is `0.1780 mu_0 m`.
  Were the current of the image not reversed, the energy would be `L I^2 - M I^2`.
- Every cross-section of a loop is like every other, so the largest force is the
  magnitude of `winding_pack_set_force_per_length` of the pair at a point plus
  `s ln N`, and the largest field lies between the largest of
  `winding_pack_set_peak_field` of the pair and that plus `s ln(4 S N)`.
- The centre lines are 1.6 m apart and the winding packs `1.6 - 0.04 = 1.56 m`. The
  plasma is `0.8 - 0.3 = 0.5 m` from a centre line and `0.5 - 0.02 = 0.48 m` from a
  winding pack. In each case the nearest sample of one is straight above the nearest of
  the other: the points of the image are below those of the loop, the 16 poloidal angles
  include the top of the torus, and its 8 toroidal angles are those of points of the
  loop. Each result lies between that gap less `l ln K` and the gap.
- A tape of the width `w` on its side on a circle, at a rotation of a quarter turn, has
  the strain `w / (2 R)` everywhere (section 12.2), so the largest strain is
  `w / (2 R) + s ln N`.
- With the coils of half a field period replaced by any of their images, with its
  current, the torus has the same coils, and every quantity of the assembly is the same.
- With every current multiplied by 2, the squared flux, the force, the stress and the
  energy are multiplied by 4 and the field by 2, the scales of the smooth maxima being
  multiplied alike, and the relative squared flux and the other quantities do not
  change.

**Tolerances.** Fixed before the code. The last column says why each can be met.

| Quantity | Case | Expected | Tolerance | What the sums leave |
|---|---|---|---|---|
| Every quantity of the assembly | two coils | The functions of the sections above | 1e-12 | Nothing: the same sums in another order. The field of the eight coils at the image of a point is the image of the field, term by term. |
| Every quantity, with an image in the place of each coil, and with the currents doubled | two coils | The same, and the powers of 2 | 1e-12 | Nothing. |
| `coil_set_length`, `bend_radius` | two loops | `2 pi R`, `R - l ln N` | 1e-13 | Nothing: the speed and the radius are the same at every point. |
| `speed_variance` | two loops | 0 | 1e-14, absolute | Rounding of a speed of 1 m. |
| `squared_flux` and `relative_squared_flux`, without a target | two loops | Those of `loop_magnetic_field` | 1e-10 | The nearest points of the boundary are half a radius from a loop: `cosh(s) = (rho^2 + a^2 + z^2) / (2 a rho) = 1.125`, `s = 0.495` and `exp(-64 * 0.495) = 1.7e-14` of the field. Section 14.3 measured such sums at 5 to 35 times the estimate. |
| `squared_flux` with the target of the loops, over that without a target | two loops | 0 | 1e-20, absolute | The square of the above. |
| `stored_magnetic_energy` | two loops | `L I^2 + M I^2` | 1e-10 | Seen from a point of one loop the other is analytic in a strip of `arccosh(1 + 1.6^2 / 2) = 1.47`, and `exp(-64 * 1.47)` is nothing. |
| `peak_force_per_length` | two loops | The force on the pair plus `s ln N` | 1e-10 | Nothing: the same sums. |
| `peak_coil_field` | two loops | Between the largest of the pair and that plus `s ln(4 S N)` | The bound | |
| Two distances and two clearances | two loops | Between the gap less `l ln K` and the gap, with `K` of `N^2`, `4 S N (N + 1)`, `2 P N` and `2 P N` | The bound, widened by 1e-9 m | The nearest samples face each other, so the pieces and the sampling add nothing but rounding. |
| `peak_tape_strain` at a quarter turn | two loops | `w / (2 R) + s ln N` | 1e-10 | Nothing. |

A wrong sign of the current of an image changes the energy by 9%, and the flux, the
force and the field of the two loops with it. A factor other than `2 Np` shows in the
flux of the two coils, which is summed over the four images themselves. A side of the
winding pack taken for the other changes the clearance between the loops by 0.02 m.

**A second set of inputs, added after the tests had first run.** With the scales fixed
above, a smooth maximum of the two coils is its largest sample to rounding, and a smooth
minimum its smallest. The comparison then cannot tell the smooth maximum over every
sampled place from one over the largest of each cross-section, nor the rotation of the
winding pack of one coil from that of the other: with either changed in the code, every
test passed. The two coils are therefore taken a second time, with scales of the size of
the differences between the samples, `l = 0.05 m`, 5 kN/m, 0.1 T and a strain of 1e-3,
and with winding packs turned by `0.6 + 0.3 sin(phi)` rad on the first coil and by
`-0.2 + 0.4 cos(2 phi)` rad on the second, `phi` the curve parameter. The expected
values are rebuilt the same way and the tolerance is the same 1e-12. Every sample then
has a weight, and a clearance of that set is no length of the coils: three of the four
are negative. The images and the doubled currents are taken on this set.

**Result.** Every quantity is within its tolerance. The tests that assert them are in
`tests/test_coils.py`, those of the two coils from
`test_squared_flux_is_that_of_the_whole_boundary` to
`test_quantities_follow_the_powers_of_the_currents` and those of the two loops from
`test_loop_has_its_circumference_an_even_speed_and_its_radius` to
`test_tape_on_its_side_on_the_loop_has_the_strain_of_its_bend`. The differences below
are those of a run on macOS on arm64, on 2026-12-09, and those of the two coils of a run on
2026-12-22, with the second harmonics that these have since issue 114.

| Quantity | Case | Largest difference | Tolerance |
|---|---|---|---|
| Every quantity of the assembly, with the scales fixed above | two coils | 2.2e-16, in the squared flux and in others | 1e-12 |
| Every quantity, with the second set of inputs | two coils | 1.6e-15, in the distance to the plasma | 1e-12 |
| `squared_flux` with the target, which changes it by 37% | two coils | 3.3e-16 | 1e-12 |
| Every quantity, with an image in the place of each coil or of the first alone, and with the currents doubled | two coils | 2.4e-15, in the residue of section 20.1, and none | 1e-12 |
| `coil_set_length`, `bend_radius` | two loops | none: the same numbers | 1e-13 |
| `speed_variance` | two loops | 1.5e-33 | 1e-14, absolute |
| `squared_flux` and `relative_squared_flux`, without a target | two loops | 4.9e-14, 1.8e-13 | 1e-10 |
| `squared_flux` with the target of the loops, over that without a target | two loops | 8.0e-27 | 1e-20, absolute |
| `stored_magnetic_energy`, 51.0 kJ | two loops | 1.4e-16 | 1e-10 |
| `peak_force_per_length`, 5.46 kN/m | two loops | 1.3e-15 | 1e-10 |
| `peak_coil_field`, 0.7693 T | two loops | Between 0.7652 T and 0.7718 T | The bound |
| `coil_coil_distance`, `coil_coil_clearance`, `coil_plasma_distance`, `coil_plasma_clearance` | two loops | Below their gaps by 4.8 mm, 6.4 mm, 2.9 mm and 2.9 mm, of at most 8.3 mm, 10.8 mm, 9.7 mm and 9.7 mm | The bound |
| `turn_bend_radius`, `peak_tape_strain` at a quarter turn | two loops | none: the same numbers | 1e-12, 1e-10 |

The self-inductance of a loop is `3.8809 mu_0 m`, so the mutual inductance is 4.59% of
it. The force on a loop, 5.42 kN/m before the offset of the smooth maximum, is within
a tenth of the 5 kN/m at which section 18.2 estimates it. The turns at the corners of a
loop follow circles of the radii 0.97 m and 1.03 m, and `turn_bend_radius` is the smooth
minimum of those written out: that row is added here, the plan and the lines above
having no closed form for it.

### 18.2 Circular coils from an axisymmetric target: the validation

**The case.** The target is the torus of major radius 1 m and minor radius 0.3 m, and
its target normal field is the normal component of the field of two coaxial circular
loops of radius 1 m in the planes `z = 0.8 m` and `z = -0.8 m`, with 100 kA each in the
same sense, from `loop_magnetic_field`. The unknowns are the Fourier coefficients of one
coil and its current, with one field period: the symmetry supplies the second loop.
`optimize` minimizes `squared_flux`, and must find the loop of section 18.1.

That loop is a solution: with it the squared flux is zero, to the error of the sums.
The plan gives the reason why no other coil is: a field without sources inside a torus,
with a given normal field and no current through the hole, is unique. The difference of
two such fields is the gradient of a potential that has one value at each point, since
its integral once around the torus the long way is `mu_0` times the current through the
hole (the law of Ampère), and a potential without sources whose normal derivative
vanishes on the boundary is constant: by the first identity of Green the integral of the
square of its gradient over the torus is that of the potential times its normal
derivative over the boundary, less that of the potential times its Laplacian over the
torus, and both vanish. Within the limits below, a coil of order 1 stays above the plane
`z = 0`,
by 0.019 m or more, and its image below it, so that neither passes through the hole. This
sentence first said so of both orders: the limits of the second harmonics let a coil of
order 2 reach below that plane. The argument is for the flux as an integral. The test
minimizes its sum over 128 points and starts beside the loop: it does not show that the
sum has no other minimum.

- *Grids.* 64 points on the coil, 16 by 8 points on the torus, 3 places on a side.
- *Order 1.* The coil is `coil_set_coefficients` of shape `(1, 3, 3)`, and the loop is
  the rows `(0, 0, 0.8)`, `(0, 1, 0)` and `(1, 0, 0)` m: the constant, the sine and the
  cosine. Each coefficient varies between 0.25 m below and 0.375 m above its value on
  the loop, and the current between 75 kA and 137.5 kA. The `x` component of the sine
  row is held at zero, with equal limits: shifting the origin of the curve parameter
  changes it at first order, since the `x` component of the cosine row is not zero.
- *Start.* The rows `(0.10, -0.08, 0.70)`, `(0, 0.90, 0.12)` and `(1.15, 0.05, -0.10)`
  m, with 80 kA: an ellipse of semi-axes of about 1.15 m and 0.91 m, whose centre is
  0.16 m from that of the loop and whose plane is tilted by 9 degrees.
- *Order 2.* The same with two more rows, the sine and the cosine of the second
  harmonic, which vary between -0.25 m and 0.375 m and start at
  `(0.03, -0.02, 0.02)` and `(-0.02, 0.03, 0.01)` m.
- *The other inputs.* Those of the two loops of section 18.1.
- *Constraints, added to the plan.* `coil_set_length` at most 7 m,
  `coil_coil_distance` at least 1 m, `coil_plasma_distance` at least 0.2 m,
  `bend_radius` at least 0.5 m and `peak_force_per_length` at most 10 kN/m. The loop
  meets each with room: by section 18.1 it has 6.28 m, between 1.59 m and 1.6 m,
  between 0.49 m and 0.5 m, and 0.996 m, and its force is estimated at 5 kN/m, from the
  self-force of a ring of 100 kA with a wire of the size of the winding pack,
  `mu_0 I^2 (ln(8 R / a) - 3/4) / (4 pi R)` with `a = 0.03 m`. The start meets them too,
  by estimates of the same kind. They are the five kinds of constraint of the problem of
  section 13.6, and they are here so that the constraints of the assembly go through
  `optimize` in the case that validates it. None holds at the loop, so they do not
  change what is recovered.

**Tolerances.** Those of the plan, for both orders.

| Quantity | Expected | Tolerance | Where the plan takes it from |
|---|---|---|---|
| Every point of the coil from the circle of the loop, as the distance in the plane through the axis | 0 | 1e-6 m | 16 times the stopping step of the refinement for these limits: 1e-7 of the 0.625 m between the limits of a coefficient |
| Current | 100 kA | 1e-6, relative | The same, of the 62.5 kA between its limits |
| `squared_flux` over its value at the start | 0 | 1e-9 | The square of that step over the starting error |
| `converged`, at the order 1 | True | | The pinned problem has no flat direction |
| Each multiplier and both ends of its range, added to the plan | 0 | None: the number itself | No constraint holds at the loop, and the multiplier of a constraint that does not limit the optimum is zero |

At the order 2 `converged` is reported and not required. The plan says why: two
directions are level at the solution. A curve parameter that runs unevenly along the
circle, by a first harmonic, moves the points of a curve of order 2 off the circle only
at second order. The multipliers and their ranges are zero unless `converged` is true
and say nothing where it is not, so at the order 2 they are reported as well.

What the sums leave is far below these tolerances: the field of the coil on the torus is
that of the loop to about 1e-12 (section 18.1), which moves the minimum by a like
fraction of a metre and leaves a squared flux of the order of 1e-24 of its starting
value.

**What was known.** Nothing of this case had been run when it was fixed: neither the
assembly nor `curve_speed_variance` existed. Section 13.6 has a stage-two problem of
another target, a rotating ellipse, written without the functions of sections 14 to 16.

**Result.** At the order 1 every tolerance is met, and the minimum is verified. At the
order 2 the current and the flux are within their tolerances and the points of the coil
are not: they end 1.10e-6 m from the circle, where the plan allows 1e-6 m. The numbers
are those of a run on macOS on arm64, on 2026-12-09. The call of `optimize` took 16 s
at the order 1 and 22 s at the order 2, each in a process of its own that had compiled
nothing before, on a machine that another test run was loading. A second call in the
same process took 10 s to 11 s at the order 1, or a little less, and 12 s to 17 s at
the order 2.

| Quantity | Order 1 | Order 2 | Tolerance |
|---|---|---|---|
| Largest distance of a point of the coil from the circle | 3.4e-13 m | 1.10e-6 m: not met | 1e-6 m |
| Current, relative | 8.0e-13 | 2.9e-11 | 1e-6 |
| `squared_flux` over its value at the start | 1.6e-25 | 4.3e-12 | 1e-9 |
| `converged` | True | False | True at the order 1 |
| Each of the five multipliers and both ends of its range | 0 | 0, as for any result that is not converged | 0 at the order 1 |
| Iterations | 22 | 117 | |
| `speed_variance` of the coil | 8e-29 | 2.0e-3 | |

At the order 1 `optimize` ends with "the second-order conditions for a local minimum
hold", and at the order 2 with "no step that the derivatives point to lowers the
minimized quantity". The five constraints are met with the room that section 18.1 gives
them, at both orders.

**Why the points of the coil of order 2 are where they are.** The plan foresaw that two
directions are level at the loop, and did not require `converged`. It took the
tolerances to hold all the same, and that of the points does not. At the loop, with
each variable counted over the distance between its limits, the second derivatives of
the squared flux have at the order 1 nine eigenvalues between 4.6e-3 of the largest and
the largest, and at the order 2 thirteen in that range and two that are rounding,
-1.6e-14 of the largest. Along those
directions the curve parameter runs unevenly along the circle, and a curve of order 2
follows the circle less and less well as it does: the coil ends with a variance of its
speed of 2.0e-3, a parameter that runs up to 6% faster or slower than evenly, and
there its points are a micrometre off the circle. Where the search stops along such a
direction turns on rounding. From seven starts, the one above, three whose second
harmonics differ from it by up to 8 roundings and three by up to 1%, the points end
between 1.01e-6 m and 1.27e-6 m from the circle and the flux between 3.6e-12 and
5.7e-12 of its starting value, with `converged` false in each. The tolerance of the
plan on the points is met in none of the seven, and that on the flux in all. No
tolerance is set here in its place: `tests/test_coils.py` asserts the current and the
flux of this case and not its points. `validation/coil_recovery.py` runs the case by
itself, from the start above or from the six others, with or without a limit of the
variance of the speed, and prints the numbers of this section that no test asserts,
with those eigenvalues.

At the order 1 the same seven changes of the start, applied to the constant and the
sine row, give a verified minimum each time, within 1.1e-12 m of the circle.

**The same case with the variance of the speed bounded: a consistency check.** Added
after the result above was known. `stellarator_coils` has `speed_variance` for those
directions, and with a sixth constraint, `speed_variance` at most 1e-6, the coil of
order 2 is within the three tolerances of the plan.

| Quantity | Order 2, `speed_variance` at most 1e-6 | Tolerance |
|---|---|---|
| Largest distance of a point of the coil from the circle | 4.7e-12 m | 1e-6 m |
| Current, relative | 1.1e-11 | 1e-6 |
| `squared_flux` over its value at the start | 2.4e-23 | 1e-9 |
| `converged` | False, after 27 iterations and 18 s | Not required |
| `speed_variance` of the coil | 9.5e-7 | |

With the limit at 1e-4 the coil ends with a variance of 1.0e-4 and its points 2.5e-9 m
from the circle. The distance follows the square of the variance of the speed: it is
0.27 m times that square without the bound and 0.25 m times it with the limit at 1e-4,
and with the limit at 1e-6 it is what rounding leaves. The directions are bounded and
still level, and `optimize` does not verify the minimum:
`test_optimizer_recovers_the_loop_from_its_normal_field` asserts the three tolerances
of the plan for the order 1 and for this run, and
`test_coil_of_order_2_drifts_along_its_parameter_unless_its_speed_is_bounded` that the
coil without the bound has a variance of its speed above 1e-4 and ends more than a
hundred times farther from the circle than the coil with it.

**Why the run with the bound is not verified.** Asked by the maintainer at the pull
request, and looked at after the results above. `optimize` ends that run with "no step
that the derivatives point to lowers the minimized quantity". Its first stage, SLSQP,
ends with "Optimization terminated successfully" after 26 iterations, and the refinement
takes one step, which moves no variable by more than 1.5e-6 of the distance between its
limits. Where it ends, with each variable counted over the distance between its limits
and the squared flux over the scale that `optimize` gives it:

- Nothing holds the point. No variable is on a limit and the six constraints have room:
  the variance of the speed is 9.48e-7, 5% inside its bound.
- The squared flux is 2.4e-23 of its starting value, and no component of its gradient
  is above 6e-13.
- Thirteen of the fifteen eigenvalues of its second derivatives lie between 2.0e-2 and
  4.4, and two are rounding: -2.9e-13 and -1.4e-14.
- Those two directions are the two level directions of the case without the bound: the
  parameter of the coil running unevenly by its first harmonic, `phi + e cos(phi)` or
  `phi + e sin(phi)` in the place of `phi`. The plane of the two lowest eigenvectors and
  the plane of those two changes of the coil, taken to first order and as the closest
  curve of order 2, make angles whose cosines are 0.999999 and 0.999997.

The bound limits how far the coil may lie along those directions, to a parameter that
runs unevenly by 0.14%, and inside it nothing tells one such coil from another. Along
the lowest eigenvector the squared flux is 1.3e-11 of its start at a step of 1e-3 of the
distance between the limits, either way, and 1.3e-7 at 1e-2: it rises as the fourth
power of the step, with no term of the second order. Over the same steps of 1e-3 the
variance of the speed goes to 1.1e-7 one way and to 4.1e-6, past its bound, the other.

The refinement takes a curvature for zero where it is within 64 roundings of the terms
it is summed from. Its model counts one direction of that plane as level and takes
another for a negative curvature, so that it has a way down along it in either sense, to
the limits of the variables. Over the whole of such a move the model predicts a fall of
9e-14 and the squared flux rises by 4.5e-2. Over a shorter part it has no fall to show:
it is 4e-24 at the point and cannot be negative, and the refinement takes it as known
within 3.2e-14. A way down of the model that the minimized quantity does not confirm is
what the message reports. The minimum is therefore not verified because the second
derivatives along a level direction are zero and come out of the sums as rounding of
either sign, here a negative one beyond what the refinement allows. Whether such a
point passes turns on that rounding, and `converged` is not to be expected where a
direction is level, with the bound or without it.

**How the run without the bound ends.** The case of the plan at the order 2 ends with
the same message for another reason. Its first stage stops after 24 iterations and the
refinement takes 93 steps down the valley, which move a variable by up to 5.9e-2 of the
distance between its limits. At the end the two lowest eigenvalues are 3.1e-8 and
6.5e-8, where they are rounding at an even parameter. The one move of the model is the
step to its stationary point, whose largest component is 5.2e-4. The model predicts a
fall of 3.4e-14 over it, just above the 3.2e-14 within which the squared flux is taken
as known, and the squared flux rises by 4.4e-14 instead.

**The two directions held by equalities: reported only.** The gradient of the variance
of the speed vanishes where the parameter is even, so a bound on it holds no direction
there. Two equalities whose gradients do not vanish were tried in its place, as extra
models of the assembly: the mean over the coil of the speed times `cos(phi)`, and of the
speed times `sin(phi)`, each over the mean speed, equal to zero. With them the minimum
of the coil of order 2 is verified.

| Quantity | Order 2, first harmonics of the speed held at zero | Tolerance |
|---|---|---|
| Largest distance of a point of the coil from the circle | 4.1e-13 m | 1e-6 m |
| Current, relative | 7.8e-13 | 1e-6 |
| `squared_flux` over its value at the start | 2.2e-25 | 1e-9 |
| `converged` | True, after 25 iterations | Not required |
| Multipliers of the two equalities, each with both ends of its range | -1e-29 and -4e-29 T^2 m^2 | |

The five multipliers of the other constraints and their ranges are zero. No test asserts
this run, and it is no case of the plan: `validation/coil_recovery.py` makes it, with
`pinned`, and prints what the paragraphs above report, with `end 2 1e-6` and `end 2`.

**What this says of pull request 9e.** Its plan has coils of the order 16, with
`speed_variance` at most 1e-6, and reports `converged` without requiring it. A circle
written as a coil of the order `K` has `2 (K - 1)` directions of this kind, one pair for
each harmonic below `K` by which its parameter can run unevenly: 30 at the order 16. The
coils of 9e are no circles, and how level their directions are depends on how little of
their shape is in their highest harmonics, which this case does not say. What it shows
is to be expected there all the same. The bound keeps a coil near where an even
parameter would have it: here, with the limit at 1e-4, the distance from the circle was
0.25 m times the square of the variance, and with the limit at 1e-6 it was the 5e-12 m
that rounding leaves. In 9e the limit is on `speed_variance`, the mean over the four
coils, so that one coil may have four times it. And `optimize` is not to be expected to
report the result as converged, so
that every multiplier and both ends of every range come back as zero, that of the length
included, which is the one constraint that the plan expects to hold. If 9e is to have
its multipliers, or a minimum that is verified, the parameter of each coil has to be
held by equalities whose gradients do not vanish, as many for each coil as it has such
directions, which its plan does not have. A step of the refinement costs a set of second
derivatives, and the search here took 93 of them without the bound and one with it.
Section 13.6 has since a case of the order 16, on another problem, where the bound
holds with a multiplier and `optimize` verifies the minimum without a step.

## 19. The published coils of Wechsung et al.: their flux, BForge's own optimization of the case, and two checks on optimized coils

Pull request 9e of release 3 compares BForge with the stage-two optimization of
F. Wechsung, M. Landreman, A. Giuliani, A. Cerfon and G. Stadler, "Precise stellarator
quasi-symmetry can be achieved with electromagnetic coils", PNAS 119, e2202084119
(2022): four coils of order 16 in half a field period, on the boundary of Landreman and
Paul of section 14.2, in its case with the sum of the lengths bounded at 18 m. Section
19.1 evaluates the functions of `bforge` at the published optimum. Section 19.2 has
`optimize` solve the case from the published start, with `stellarator_coils`. Sections
19.3 and 19.4 make, on the coils that `optimize` finds, the two checks that pull requests
3 and 5 of this release left for optimized coils. Nothing of the library changes.

The cases and the tolerances are those of the plan of pull request 9, which the
maintainer approved on 2026-12-05 and confirmed for this pull request on 2026-12-11, with
one amendment: one coefficient of each coil is held (the entries of those days in
`docs/decisions/release-3.md`). What the plan left open is fixed here, and all of it was
committed before `bforge` was evaluated on the published coils and before the
optimization, or its first stage alone, was run. What had been run of the case of
section 19.2 by then is said there: the problem at its start, and the times of the
functions that `optimize` calls, evaluated at the start, those of the second derivatives
of the flux in two ways.

### 19.1 The published optimum: the validation

**Reference.** The optimum that the repository of the paper
(`github.com/florianwechsung/CoilsForPreciseQS`, tag `v1.0`) archives for its case of
18 m on this boundary: the file `xmin.txt` of its run
`well_False_lengthbound_18.0_kap_5.0_msc_5.0_dist_0.1_fil_0_ig_7_order_16_expquad`, with
the SHA-256 `fa6e3110…6f38` that `validation/papers.md` gives in full, and the lines
that the log of that run prints after its last iteration. It is the run of one of the
eight starts of that case, the one that `eval_geo.py` of the repository names for it.
The eight end at one optimum: their lengths agree to 6e-7 of themselves and their
currents to 4e-6 (the extracts of the logs that `validation/papers.md` lists). And
SIMSOPT 1.11.1, as in section 4, for the flux of those coils to more digits than the
log prints.

The file holds 399 numbers: the currents of the second, the third and the fourth coil
over 100 kA, the first being held at 100 kA, and then the 99 coefficients of each of the
four coils, for each coordinate in turn the constant and then the sine and the cosine of
each harmonic. The repository states no licence, so the numbers are not committed
(decision of 2026-12-05): they are read from `.reference/wechsung_2022_coils/`, and the
comparison is made offline, by the scripts below, and held by no test.

**Case.** The boundary and the grids are those of section 14.2: 32 by 32 points of half
a field period and 160 points on each coil. The quantities are `relative_squared_flux`
and `coil_set_length` of `stellarator_coils`, and the largest of `curve_curvature` at the
160 points of each coil.

**Tolerances.** Those of the plan, each on the relative difference.

| Quantity | Reference | Tolerance | Where it comes from |
|---|---|---|---|
| Relative squared flux over the whole boundary | `Jflux=4.761e-06` of the last iteration of the published log | 3e-4 | The log prints four digits, so its value is known to 1.1e-4 of itself. The tolerance is that of the same comparison at the starting coils, in section 14.2. |
| Relative squared flux over the whole boundary | `SquaredFlux` of SIMSOPT 1.11.1 with the definition `"local"` | 1e-9 | Both sum the same integrand over the same points of the boundary and of the coils, and the constant `mu_0 / (4 pi)` cancels. At the starting coils the two differed by 4.4e-16 (section 14.2). Here the flux is 5e4 times smaller for a field of the same size, and the normal field 225 times, so that the rounding of the field counts 225 times more in it. |
| Sum of the lengths of the four coils | 18.009728971755838 m, the published log | 1e-12 | Both codes take the mean of the speed over the same 160 points. |
| Largest curvature of each coil at its 160 points | 4.3256016469863185, 4.420941270384444, 4.287378305256569 and 4.466882324050315 1/m, the published log | 1e-10 | The same expression of the first two derivatives of the same series at the same points. |

**What was known beforehand.** The reference side was read, and part of it computed,
before the tolerances of the plan were written, as section 14.2 says of its own. On
2026-12-05 the research agent of the planning session loaded the 399 numbers into
SIMSOPT 1.11.1, without optimizing, and reported a flux of 4.760535e-06 with the
definition `"local"`, and that the values of the log were reproduced to the digits that
its script printed: ten decimals of the sum of the lengths and six of a curvature. That
flux is 9.8e-5 from the log's, so that the first row is met if the second is. And
section 14.2 found the relative squared flux of `bforge` within 4.4e-16 of SIMSOPT's on
this boundary and these grids, at the starting coils, which are circles. What the second
row still puts at risk is the reading of the 399 numbers, coils with harmonics up to the
sixteenth, and the rounding of a flux this small. The third and the fourth row compare
the length and the curvature to more digits than the agent's script printed. The
maintainer decided on 2026-12-05, at the approval of the plan, that the comparisons with
SIMSOPT count as validations with this stated.

On 2026-12-11, for this section, the 399 numbers were read with NumPy alone: their
SHA-256, their order, the three currents, the first rows of each coil, how far the
coefficients of each harmonic are from the starting circles, which section 19.2 uses for
its limits, and the speed of each coil at its 160 points, which section 19.2 sets beside
its bound. No function of `bforge` had been evaluated on them when this was committed.

**Scripts.** `validation/simsopt_published_coils.py`, run with the SIMSOPT of
`tools/setup_reference.sh`, prints the flux, the lengths and the largest curvatures by
SIMSOPT. Its flux is the reference of the second row. Its lengths and curvatures are
there to show that it reads the file as the published run wrote it: they are set beside
the log's. It had not been run when this section was committed.
`validation/stage_two_coils.py published`, which was written after that commit,
evaluates `bforge` on the same file and prints the four comparisons.

Reported only, by the second script, at the published optimum: `speed_variance`,
`bend_radius` and `coil_coil_distance` of `stellarator_coils` with the inputs of section
19.2, beside the least radius of curvature and the least distance that the log gives,
and the mean squared curvature of each coil beside the log's. Of these the variance of
the speed was known when this was committed, by NumPy: section 19.2 has it.

**Result.** Every quantity is within its tolerance. Both scripts were run on
2026-12-11, after this section was committed (`c944ac3`): the first with SIMSOPT 1.11.1,
SciPy 1.18.1 and NumPy 2.5.5, on macOS on arm64.

| Quantity | `bforge` | Reference | Difference | Tolerance |
|---|---|---|---|---|
| Relative squared flux, against the log | 4.760535309576624e-06 m² | 4.761e-06 | 9.8e-5 | 3e-4 |
| Relative squared flux, against SIMSOPT | the same | 4.760535309576554e-06 | 1.5e-14 | 1e-9 |
| Sum of the lengths | 18.00972897175584 m | 18.009728971755838 | 2.2e-16 | 1e-12 |
| Largest curvature of each coil | 4.325601646986318, 4.420941270384438, 4.287378305256573 and 4.466882324050315 1/m | the log's | 1.2e-15 | 1e-10 |

SIMSOPT's sum of the lengths is the log's in every digit and its curvatures are the
log's within 2.2e-16, so the file is read as the published run wrote it. Its flux is the
4.760535e-06 that was known beforehand.

Reported only. The length of each coil is SIMSOPT's within 4.4e-16. The mean squared
curvatures are 4.557030245592071, 4.845446031330285, 4.904730349587931 and
4.978319456222668 1/m², the log's within 4e-16, and the least distance between points
of two coils is 0.13287285403145938 m, the log's within 3e-15. `speed_variance` is
1.045e-05, which is what NumPy gave: 2.245e-05, 7.179e-06, 7.700e-06 and 4.476e-06 for
the four coils. `bend_radius` is 0.22331 m, where the least radius of curvature is
0.22387 m, and `coil_coil_distance` is 0.13145 m.

### 19.2 BForge's own optimization of the case: the validation

**The case.** `optimize` minimizes `relative_squared_flux` of
`stellarator_coils(2, 160, 3, boundary, 32, 32)`, the grids of section 19.1, from the
starting coils of the published optimization.

- *The coils.* `coil_set_coefficients` has the shape `(4, 33, 3)`: four coils of order
  16. They start as the circles of the published optimization: radius 0.6 m, about
  points at the major radius 1.1 m and at the toroidal angles `(i + 1/2) pi / 8`, each
  in the plane through the axis, with the height 0.6 m times the sine of the curve
  parameter. That is the first of the eight starts of the published case. The seven
  others, the one of the archived optimum of section 19.1 among them, add random
  numbers of the size of 0.01 m to the constants and the first harmonics of those
  circles, and the plan's preparation found that all eight end at one optimum. The
  sense of the circles is that of the published optimum, whose first sine rows have z
  components of 0.53 m to 0.77 m: the SIMSOPT commit that the published repository
  pins (`615d5e9`, which is dated after the archived run) sets `zs(1)` to `R1` in its
  `create_equally_spaced_curves`, and SIMSOPT 1.11.1 sets `-R1`, which is the sense of
  the starting coils of section 14.2. The relative squared flux is the same for both.
- *Their limits.* A coefficient of the harmonic `n` may leave its starting value by
  `1 / n` m either way, and a constant by 1 m. The published problem has no limits, and
  `optimize` needs them: they are wide enough not to hold the published optimum, whose
  coefficients are at most 0.38 of the way from the start to a limit (the second
  harmonic, 0.19 m of 0.5 m), in the parameter of the published coils.
- *The held coefficient.* The amendment of 2026-12-11: the z component of the first
  cosine row of each coil has equal limits, at its starting value of zero. On the
  starting circles the height is 0.6 m times the sine of the curve parameter and
  nothing else, so that this coefficient is zero and moving the origin of the
  parameter of a coil changes it at first order, by 0.6 m for each radian.
  `validation/stage_two_optimization.py start` prints both. Every closed curve has an
  origin at which that component vanishes, so that no shape is left out. The published
  optimum has other origins: its four coefficients there are -0.007 m to -0.099 m.
- *The currents.* `coil_currents` has four entries, which start at 100 kA. The first is
  held there, by equal limits, and the three others vary between 50 kA and 150 kA. The
  published optimization has it so: it holds the current of the first coil, since with
  no target field every current at zero would be a solution, and frees the others.
  The relative squared flux does not change when all currents are multiplied by one
  number, so that a fourth free current would be a direction along which nothing
  changes.
- *The variables.* 395: the 396 coefficients less the 4 that are held, and 3 currents.
  The plan gives 396, which counts the coefficients alone, and has a tolerance for
  "each free current".
- *The constraints.* The four of the plan: `coil_set_length` at most 18.009729 m, which
  is the sum of the lengths of the published optimum, `bend_radius` at least 0.2 m,
  `coil_coil_distance` at least 0.1 m and `speed_variance` at most 1e-6.
- *The other inputs.* `smoothing_length` is 1e-3 m. The smooth minima of the bend radius
  and of the distance between coils then lie below their least samples by at most
  `l ln K`, 6.5 mm for the 640 radii and 14 mm for the 1,536,000 distances, so that the
  two bounds ask at most that much more than the plan's numbers. The flux and the four
  constrained quantities depend on no other input. The winding packs are those of
  section 19.3, the tape is 4 mm wide, and the three other scales are 1 kN/m, 1 mT and
  1e-6.
- *The iteration limit* is fixed below, with the bound of the time of the run.

**What differs from the published problem.** The published optimization minimizes the
flux with penalties, whose weights it raises "until each of the constraints is violated
by at most 0.1%" (the supplementary information of the paper, after its Eq. [5]). Its
sum of the lengths, 18.009729 m, is 0.054% above its bound of 18 m: the plan takes that
sum as the bound here, so that the two have the same length. Four things remain.

- It bounds the largest curvature of each coil at 5 1/m, and the least distance between
  two points of different coils at 0.1 m. Its optimum has 4.47 1/m at most, a radius of
  0.224 m, and 0.133 m. The bounds here are on smooth minima, which are up to 6.5 mm
  and 14 mm lower, and the distance is taken from the points of a coil to segments of
  the tangents of the others, which is about a millimetre less again. At the published
  optimum the two smooth minima are therefore 0.217 m and 0.117 m or more, and neither
  bound holds it.
- It bounds the mean squared curvature of each coil at 5 1/m², and its optimum has
  4.56 to 4.98 1/m². There is no such constraint here, and the plan has none: the mean
  squared curvature is reported.
- For the parameter of each coil it asks that the means of the speed over 32 intervals
  of 5 points be equal, by a penalty: the supplementary information says that
  penalizing the variance of the speed itself would be one way, which it relaxes to
  those means. At its optimum the means differ by 4e-5 to 1.6e-4 of themselves within
  a coil, and the least speed at a point is 0.5% to 1.4% below the mean speed of its
  coil (the lines `Arclengths subsampled`, `Arclengths` and `Lengths` of the log). Here
  `speed_variance`, the mean over the four coils of the variance of the speed at the
  160 points over its squared mean, is at most 1e-6: a root mean square deviation of
  0.1%. The published optimum does not meet this bound. By NumPy alone on its
  coefficients, the variance of the speed of its four coils is 2.2e-5, 7.2e-6, 7.7e-6
  and 4.5e-6, and their mean 1.05e-5, ten times the bound. The log alone shows that the
  bound is not met: the squared speed of a coil of order 16 is a trigonometric
  polynomial of degree 32, whose largest square is at most 65 times its mean square,
  and with that the four least speeds give 1.18e-6 or more. The plan took the bound of
  1e-6 without this, and the maintainer confirmed it so. The optimum here is therefore
  another point than the published one: its coils must run three times more evenly.
  How far its flux, its lengths and its currents then are from the published ones,
  nothing written here gives, and the three tolerances below are at risk for that
  reason too.
- The origin of the parameter of each coil is held here and free there, which changes
  no shape.

The published problem is read from `driver.py` and `objective.py` of the repository at
its tag. The log of the archived run is dated 2021-10-26, before the SIMSOPT commit that
the tag pins, so that those files are not known to be what ran. The log agrees with them
where it can be checked: the lines that it prints, the first current at 100 kA and the
interval means of the speed.

**Tolerances.** Those of the plan.

| Quantity | Reference, the published log | Tolerance |
|---|---|---|
| `relative_squared_flux` | 4.761e-06 | 5% |
| Length of each coil | 4.74404322, 4.61186548, 4.40767561 and 4.24614466 m | 1% |
| Current of each of the three coils that vary | 99454.18, 97431.55 and 93900.68 A | 1% |

The current of the second coil starts 0.55% from its reference, inside its tolerance:
its row says only that the optimization does not take it away. The two others start
2.6% and 6.5% away. If the bound of the length holds, the sum of the four lengths is
the published sum, and the row of the lengths is about how that sum is shared among the
coils. A tolerance that is missed is recorded as missed, and a later run with another
bound is a consistency check.

The plan says where the 5% comes from: between the published cases of 18 m and of 20 m
the flux varies as the 19th power of the length, so that 5% of the flux is 0.26% of the
length. It is an estimate. `converged`, the mean squared curvature of each coil and the
distance between the coils found here and the published ones are reported and not
required. The distance is, for each coil, the largest distance from a point of the one
to the curve of the other, whatever their parameters.

**What was known beforehand.** The published optimum, with what section 19.1 says was
known of it. The plan's preparation found, in the logs of the archive, that the eight
starts of the published case all end at the same optimum, with the length alone of its
inequalities holding it. Of `bforge` on this case, when this was committed:

- `validation/stage_two_optimization.py start` had been run. At the start the relative
  squared flux is 0.24157370504928694 m², the 0.2415737 of section 14.2; the sum of the
  lengths is 15.0796 m, `bend_radius` 0.5935 m, `coil_coil_distance` 0.1907 m, and
  `speed_variance` zero to rounding. With the origin of every coil moved by 0.3 rad the
  four held coefficients are 0.177 m and the flux is the same number.
- `validation/stage_two_optimization.py cost` had been run, for the bound below. It
  evaluates each function that `optimize` calls three times at the start and makes
  one expansion of the refinement there, and takes no iteration.
- A scratch script had evaluated the second derivatives of the flux three more times
  at the start, taken another way: the paragraph marked as reported only, below.
- Section 13.6 has a problem of this size with another target, another flux and other
  constraints, in which the bound of the variance of the speed holds with a multiplier
  and the refinement verifies the minimum with one evaluation of the second
  derivatives. Section 18.2 has the recovery of a circle at the order 2, in which the
  variance ends inside its bound and the minimum is not verified. Which of the two
  this case is like is not known.

Neither `optimize` nor its first stage alone had been run on the case.

**The time of the run, and its bound.** Asked by the maintainer on 2026-12-11: the worst
case of the run is bounded before it starts, and how is written here.
`validation/stage_two_optimization.py cost` evaluated each function that `optimize`
calls three times at the start, and then made one expansion of the refinement, which
takes each of them once. It ran on 2026-12-11 on the machine of section 13.6, an Apple
M3 Pro with 12 cores and 18 GB of memory, with macOS 26.6.2, JAX 0.12.1 and SciPy
1.18.1. No other computation was started beside it: the session that ran it edited
files and ran a linter meanwhile. A system service held a core throughout, and 15.1 GB
of swap were in use before it.

| Function of the scaled problem | First call, with its compilation | The two after |
|---|---|---|
| The relative squared flux and its gradient | 0.05 s, compiled before | 0.04 s |
| Its second derivatives | 1,180 s | 1,094 and 1,085 s |
| The four margins | 2.1 s | 0.01 s |
| Their first derivatives | 1.1 s | 0.05 s |
| Their second derivatives | 20.8 s | 13.5 and 13.4 s |
| One expansion of the refinement | | 1,196 s |

One evaluation of the second derivatives of the flux takes 18 minutes, and the process
then holds 26.1 GB, its largest footprint, on a machine of 18 GB: while they were taken
macOS showed 24 GB for the process, 21 GB of them compressed or swapped out. `optimize`
then took the second derivatives of the minimized quantity along 32 variables at once, and
`curve_set_magnetic_field` holds the kernels of every coil at every point at once. Here
those are 16 coils of 160 points at 1024 points of the boundary, ten times the kernels of
the flux of section 13.6, which has 64 points on a coil and 256 on the boundary and took
1.4 s and 1.8 GB. A step of the refinement there took 35 s. Here it takes the 20
minutes of an expansion and the trial of its moves, which is a few evaluations of the
flux: the second derivatives of the constraints, which `optimize` takes one constraint
at a time and along 8 variables at once since pull request 79, are 13 s of it. Of the
processor time of the whole measurement, 947 s were the process's and 2,990 s the
system's: the time is that of a machine that swaps. The plan had "about 95 s" for one
set of second derivatives of the flux. That was a prototype of the planning session,
on another target with grids of this size, which took the number of variables at once
as an argument: it is not in the repository, and no log of it is kept.

`optimize` has one iteration limit for its two stages. The first stage, SLSQP, may use
half of it, and the refinement gets the limit less the iterations that SLSQP took. A
limit that lets SLSQP end by itself therefore gives the refinement at least as many
steps as SLSQP took iterations: with the 396 iterations of the case of section 13.6
that would be more than five days here. The run therefore has two numbers.

- The iteration limit is 6000, so that SLSQP has 3,000 iterations. An iteration takes
  the flux, the margins and their first derivatives once, 0.1 s by the table, besides
  what SLSQP itself takes: some minutes for all 3,000.
- The script gives the refinement at most 5 steps, where `optimize` would give it 6000
  less the iterations of SLSQP. `validation/stage_two_optimization.py optimize 6000 5`
  wraps `refine`, as it does to time it, and passes on the smaller of the two numbers
  of steps. It also wraps the first stage, the expansion and the trial of a move, to
  record them, and changes nothing that they return: nothing else of `optimize` is
  changed. A refinement that needs more than 5 steps ends with "the iteration limit
  was reached" and a result that is not converged, as it would with a smaller
  iteration limit.

With 5 steps the refinement makes at most 6 expansions, which is 2 hours by the table,
and the whole run is about two and a half hours at the most, with the first stage, the
compilations and what the times of the table vary by: what is bounded is the number of
expansions, and their time is mostly that of swapping, which varies with what else the
machine holds. The maintainer's message left the
number of hours open. Four hours, after which the two long runs of section 13.6 were
stopped, would allow 11 steps here, where those runs made about 135: if the refinement
does not end within a few steps, that many more would say little, and a run of the
length that section 13.6 had needs the second derivatives of the flux to cost less
first. If the refinement verifies the minimum with one expansion, as in the case of
order 16 of section 13.6, the run takes about half an hour.

Reported only, from a scratch script that is not in the repository, and measured after
the table: the same second derivatives of the flux along 8 variables at once, which is
how `optimize` takes those of the constraints. With that number set to 8 in the process
and nothing else changed, three evaluations at the start took 28.9 s with the
compilation, then 25.8 s and 27.1 s, and the process held 8.1 GB at most, 7.9 GB of
them before the first evaluation, from what `optimize` evaluates at the start. A step
of the refinement would then be about 40 s. The values were not compared with those
taken along 32 at once: for the constraints, section 13.6 found that the two ways
differ in their last digits. The library is as it was, and the run of this section uses
it as it is. Whether `optimize` is to take the second derivatives of the minimized
quantity along fewer variables at once is for the maintainer to decide (the entry of
2026-12-11 in `docs/decisions/release-3.md`). The maintainer decided it at pull request
81, after the run: they are taken along 8 at a time since issue 82, whose bar is at the
end of section 13.6.

**What the run reports.** Asked by the maintainer on 2026-12-11. Whether
`speed_variance` ends at its bound; `converged` and the message; the four multipliers
and both ends of their ranges, that of the length above all; the iterations and the time
of the first stage; the steps, the evaluations of the second derivatives and the time of
the refinement; and the largest memory footprint of the process. If the refinement runs
to its limit: how large its steps were, and whether they moved along level directions,
which the script takes as those along which the curvature of the model of the
refinement is below 1e-6 of its largest, with how much of the displacement of the
points of the coils is along the coils. `validation/stage_two_optimization.py optimize`
makes the run and prints the first group, and `steps` reads the lines that the run
keeps and prints the second. The run is timed with nothing else started on the machine.

**Scripts.** `validation/stage_two_optimization.py`, for the run, and
`validation/stage_two_coils.py compare`, written after this was committed, which reads
the coils that the run keeps in `output/stage_two_optimization/` and prints the three
comparisons of the table with what is reported beside them.

**Result.** The three tolerances are met. `speed_variance` ends at its bound, `optimize`
does not report the result as converged, and its refinement ends after one step. The run
was made on 2026-12-11, from 14:53 to 16:04, with the script and the library of the
commit `c944ac3`, on the machine and with the versions of the table of the cost above,
in a process of its own and with nothing else started beside it. When the run began a
system service held a core and a process of a browser a third of one, when it ended two
other services of the system were active, and 6.9 GB of swap were in use before it and
9.1 GB after.

| Quantity | Found | Published | Difference | Tolerance |
|---|---|---|---|---|
| `relative_squared_flux` | 4.7612219e-06 m² | 4.761e-06 | 4.7e-5 | 5% |
| Length of each coil | 4.741011, 4.611463, 4.409102 and 4.248153 m | 4.744043, 4.611865, 4.407676 and 4.246145 m | -6.4e-4, -8.7e-5, 3.2e-4 and 4.7e-4 | 1% |
| Current of each of the three coils that vary | 99563.29, 97619.14 and 94105.89 A | 99454.18, 97431.55 and 93900.68 A | 1.1e-3, 1.9e-3 and 2.2e-3 | 1% |

The flux is 1.4e-4 above the 4.760535e-06 that SIMSOPT and `bforge` give the published
coils. The coils found are the published coils within a millimetre: the largest distance
from a point of one to the curve of the other is 1.04, 0.78, 0.80 and 0.57 mm for the
four coils, either way.

What the maintainer asked the run to report, as `optimize 6000 5` and then `steps` print
it:

| | |
|---|---|
| `speed_variance` at the end | 1.0000000055e-06: at its bound, which it exceeds by 5.5e-9 of it, within the 1e-7 that `optimize` allows a constraint |
| `coil_set_length` | 18.00972900000039 m: at its bound |
| `bend_radius` and `coil_coil_distance` | 0.22498 m and 0.13170 m: neither at its bound |
| Entries of the variables on a limit | None |
| `converged` and the message | False, "no step that the derivatives point to lowers the minimized quantity" |
| The four multipliers and their ranges | Each 0, with a range of 0 to 0, as for any result that is not converged |
| First stage, SLSQP | 3,000 iterations, which is all it had, and "Iteration limit reached", in 1,305.2 s |
| Its evaluations | 23,557 of the flux and its gradient, 921.9 s; 23,556 of the margins, 228.0 s; 3,001 of their first derivatives, 141.9 s |
| Refinement | 1 step of the 5 it was given, and 2 expansions, in 2,942.8 s |
| Its second derivatives of the flux | 1,435.3 s with the compilation, then 1,275.9 s |
| Its second derivatives of the constraints | 20.9 s with the compilation, then 13.1 s |
| Its other evaluations | 354 of the flux and its gradient, 13.4 s; 3,535 of the margins, 34.1 s; 3,034 of their first derivatives, 142.6 s |
| The whole call of `optimize` | 4,265.5 s |
| The process, by `/usr/bin/time -l` | 4,267 s, with 9,520 s of processor time of its own and 1,870 s of the system's |
| Largest memory footprint | 25.99 GB, in the second derivatives of the flux; 7.91 GB to the end of the first stage; at most 6.15 GB resident |

*The first stage.* SLSQP did not end by itself: it used its 3,000 iterations, in 21.8
minutes, where the bound above reckoned with "some minutes". It evaluated the flux 7.9
times an iteration, and those evaluations and those of the margins are all but 13 s of
its time. The point it stopped at is nevertheless the end point within the tolerance of
the refinement: the one step that followed moved no variable by more than 1.35e-7 of
the distance between its limits.

*The refinement.* It did not run to its limit. At the point of SLSQP the working set is
the bound of the length and the bound of the variance of the speed. The refinement took
the step to the stationary point of its model on that set: the largest change of a
variable is 1.35e-7 of the distance between its limits, no point of a coil moves by
more than 1.7e-7 m, and the flux falls by 2.1e-12 of itself. The curvature of the model
along that step is 3.4e-6 of its largest, 44.5: it is no level direction, and 89% of
the squared displacement of the points is across the coils. At the point it reached,
the refinement tried 41 moves and took none. Each is a move of the model with the bound
of the variance released and the length alone held, to the limits of the variables: its
largest component is 0.42 to 0.53 of the distance between the limits. The curvature of
the model along it is below zero, by 1.7e-10 to 6.3e-9 of the largest, and the
refinement counts it as none: a move of the point within its tolerance could cancel it
through the multiplier of the length, which changes it by 12 to 573 times its size. What
the refinement follows is the slope along the direction. Downhill it takes the variance
past its bound, so the move that is tried is the one uphill, and the model falls along
it only by the curvature that counts as none, further on. The flux falls along none of
them, which is what the message says.

*Why the bound of the variance was released.* The refinement releases an inequality
whose multiplier is not clearly positive: one that a move of the point within its
tolerance could bring to zero. `validation/stage_two_coils.py balance` finds the two
multipliers at the end point without the refinement, by least squares from the
gradients of the flux, of the length and of the variance over the 395 variables, each
counted over the distance between its limits:

| Bound | Multiplier, the derivative of the least flux with respect to the bound | In the scaled problem of `optimize` |
|---|---|---|
| `coil_set_length` at most 18.009729 m | -4.728e-06 m² per m | 1.8e-4 |
| `speed_variance` at most 1e-6 | -6.74e-04 m² | 1.4e-9 |

The two leave 1.7e-8 of the length of the gradient of the flux, and 7.7e-13 m² of its
largest component of 3.0e-5 m²: the point is stationary to first order, with both
multipliers of the sign of a bound that holds. The length alone leaves 4.0e-3 of the
gradient. The multiplier of the variance is 8e-6 of that of the length in the scaled
problem. To first order, a bound of the variance twice as large would lower the flux by
1.4e-4 of it. The published coils, whose variance is ten times the bound, have a flux
that is 1.4e-4 lower, so that the flux is far from linear in that bound. The multiplier
of the length times the length over the flux is -17.9: the flux falls as the 18th power
of the length, where the plan had the 19th from the published cases of 18 m and of 20 m.
These two multipliers are reported only: `optimize` gave none in this run, and no
second-order test stood behind them. With the change of section 13.7 it gives both: the
end of this section.

*Which of the two cases of the sections above this is.* Neither wholly. As in the case
of order 16 of section 13.6, the variance ends at its bound, with a multiplier. As in
the recovery of a circle at the order 2 of section 18.2, the minimum is not verified,
with the same message: the multiplier of the bound is too small for the refinement to
count the bound as holding the point, and with the bound released the directions along
which the parameter of a coil runs unevenly have curvatures below zero, by a few parts in
1e9 of the largest, which the refinement counts as none and which give its model a way
down all the same. The entry of 2026-12-09
in `docs/decisions/release-3.md` expected `converged` to be false and every multiplier
to come back as zero, which is what the run gives.

*The bound of the time.* The run took 71 minutes, of the two and a half hours that the
bound allowed: 22 minutes of SLSQP and 49 minutes of the refinement, which is two
expansions of 24 and 21 minutes and three minutes for the trial of the 41 moves.

Reported only, at the coils found, by `validation/stage_two_coils.py compare`. The
largest curvatures are 4.169, 4.397, 4.437 and 4.404 1/m, where the published coils have
4.326, 4.421, 4.287 and 4.467 1/m, and the mean squared curvatures 4.542, 4.838, 4.892
and 4.972 1/m², where they have 4.557, 4.845, 4.905 and 4.978 1/m²: the bound of 5 1/m²
that the published problem has and this one has not would not hold these coils either.
The least distance between points of two coils is 0.13371 m, where the published coils
have 0.13287 m. The variance of the speed of the four coils is 2.53e-06, 1.01e-06,
4.0e-07 and 6.1e-08, whose mean is the bound. With the winding packs of section 19.3,
`peak_coil_field` is 1.034 T, `peak_force_per_length` 33.2 kN/m,
`stored_magnetic_energy` 377 kJ, `coil_plasma_distance` 0.2697 m and
`coil_coil_clearance` 0.0726 m.

**The cost with the second derivatives of the flux taken 8 variables at a time.** Issue
82, which the maintainer decided at pull request 81: its bar, and the order of what
follows, are at the end of section 13.6, written before any of it was run.
`validation/stage_two_optimization.py cost` was run again on 2026-12-11, from 22:00:43
to 22:03:48, with the library of `8e9df47`, on the same machine. Nothing else was
started beside it, and the session that ran it did nothing meanwhile. The comparisons
of the batteries of section 13.6 had ended a minute before, and the load averages of
the machine were 2.3, 6.2 and 6.5 at its start. A browser and the application of the
session were open, at 10% to 15% of a core each, and a system service held a core when
it ended. 7.4 GB of swap were in use before it and 10.9 GB after.

| Function of the scaled problem | First call, with its compilation | The two after | Before, from the table above |
|---|---|---|---|
| The relative squared flux and its gradient | 0.05 s, compiled before | 0.04 s | 0.05 s, then 0.04 s |
| Its second derivatives | 27.8 s | 23.9 and 25.3 s | 1,180 s, then 1,094 and 1,085 s |
| The four margins | 0.3 s | 0.01 s | 2.1 s, then 0.01 s |
| Their first derivatives | 0.7 s | 0.05 s | 1.1 s, then 0.05 s |
| Their second derivatives | 19.3 s | 12.8 and 12.7 s | 20.8 s, then 13.5 and 13.4 s |
| One expansion of the refinement | | 44.7 s | 1,196 s |

The whole of `cost` took 184 s, where it took 77 minutes. Of the processor time, 1,197
s were the process's and 98 s the system's, where they were 947 s and 2,990 s. The
largest footprint of the process is 10.3 GB, where it was 26.1 GB, and its largest
resident size 6.6 GB. The 10.3 GB are reached in the expansion. Up to there the largest
footprint is 7.9 GB, which the process reaches before the first evaluation, in what
`optimize` evaluates at its start, as in the scratch run above. After the evaluations
of the second derivatives of the flux the process still holds 7.1 GB, and after those
of the constraints 3.0 GB: an expansion takes the two one after the other. What was
expected before the run, 26 to 29 s for an evaluation and about 8 GB, holds for the
time, at 23.9 to 27.8 s, and for the evaluations of the flux by themselves, and not for
an expansion.

A step of the refinement is then an expansion of 45 s and the trial of its moves, where
it was 20 minutes.

*The reason given for the number 8 does not hold for an expansion.* Section 13.6 has,
written before the runs, that a number below 8 would not lower the largest footprint of
the process by more than 0.2 GB. That is so for a process that evaluates the second
derivatives of the flux and nothing else, which is what the scratch run behind it did.
It is not so for an expansion, which is what every step of the refinement makes. The
reviewer of the physics of the pull request found it, and measured it. Reported only,
from scratch scripts that are not in the repository, which run `cost` as it is with
other numbers of variables at a time: one run of each, on 2026-12-11 from 23:37 to
23:50, with a browser in use on the machine at the start.

| Variables at a time, for the minimized quantity and for each constraint | Second derivatives of the flux, the two calls after the first | Those of the constraints, the two after the first | One expansion | The whole of `cost` | Largest footprint |
|---|---|---|---|---|---|
| 8 and 8, as the library has them | 25.8 and 28.2 s | 13.3 and 13.5 s | 44.6 s | 204 s | 10.0 GB |
| 4 and 8 | 23.0 and 23.3 s | 12.8 and 12.7 s | 37.5 s | 171 s | 7.9 GB |
| 4 and 4 | 24.2 and 22.6 s | 15.0 and 14.6 s | 39.4 s | 182 s | 7.9 GB |
| 2 and 2 | 22.9 and 22.6 s | 17.9 and 17.8 s | 40.7 s | 186 s | 7.9 GB |

The reviewer's own runs gave 9.9 GB and 52.5 s for the expansion with 8 and 8, and
7.9 GB and 40.5 s with 4 and 8, and its matrix taken along 4 is the same in every byte
as the two that are kept. With the flux taken along 4 variables or fewer, the largest
footprint is the 7.9 GB that the process reaches at its start, and the flux takes no
longer. The second derivatives of the constraints take longer along fewer. The library
is as the approved plan has it, with 8 for both. Whether it is to take another number
is for the maintainer to decide: the change would be held to the bar of section 13.6
anew.

Decided by the maintainer on 2026-12-12, at pull request 87: the number stays 8 for
both. 4 saves memory and not time, and its figures are added to issue 80, where the
7.9 GB that the process holds at its start is the larger target.

*The two sets of values.* `second_derivatives` and then `second_derivatives 23b989f`
evaluated the second derivatives of the flux once each at the start, in a process each.
With the package checked out, which takes them along 8 variables at a time, the
evaluation took 27.7 s with its compilation, and the largest footprint of the process
was 8.04 GB. With `optimize` of `23b989f`, which takes them along 32, it took 1,212 s
and 25.8 GB, and 790 s of the 975 s of processor time were the system's: 19.8 GB of
swap were in use when it ended. The two matrices of 395 rows and columns are the same in
every entry, which meets the third line of the bar of section 13.6, and each differs
from its transpose by 3.3e-16 of the largest entry, 4.016 m².

`optimize` was not run again on the case. The result below is that of the library as it
was, with 1,435 s and 1,276 s for its two evaluations of these second derivatives, and
its bound of 5 steps was set for a step of 20 minutes. Whether the run is made again
with more steps of the refinement is for the maintainer to say.

**What the 41 refused moves are.** Looked at on 2026-12-12, for issue 84, and reported
only, from scratch scripts that are not in the repository. This section first called
them moves along directions of negative curvature. The run was made again that day from
its start with the library of `548b923`, which takes the second derivatives of the flux
8 variables at a time, and with up to 40 steps of the refinement. Every point, every
value and the 41 moves came out the same in every number, and the refinement ended after
the same one step. It took 417 s of the 2,205 s of the call, on a machine that other
work was loading, with a largest footprint of 8.96 GB.

- *The curvatures are no rounding.* Each differs from the exact sum of the same numbers
  by at most 0.07 roundings of its terms, where it is itself 1.5e6 to 3.3e8 of them and
  the refinement allows 64. Over five sets of second derivatives, taken at points one
  rounding apart, each stays the same within 6.9e-8 of itself. And second differences of
  the flux, less the multiplier of the length times its margin, agree with all 41 within
  10% at steps of 4.6e-6 and 1e-5 of the distance between the limits. Issue 77, which is
  about that rounding, is not what stops this run.
- *The bound does hold the point.* With the variance held, the curvature of the model
  along the same 41 directions is 1.1e-2 to 3.9e-2, where it is -6.8e-8 to -2.4e-6 with
  it released. These are for a move whose largest component is 1, and the 1.7e-10 to
  6.3e-9 above for one of length 1.
- *Along each move the model rises first.* It is back at its value at the point only
  9.7e-5 to 1.9e-2 of the distance between the limits away.
- *The multiplier of the variance is not far from counting.* It is 1.42e-9 in the scaled
  problem, where 2.27e-9 would count as clearly positive. That of the length is 54 times
  what it needs.

**The case again with the change of section 13.7.** What follows is asked of the run,
and was written on 2026-12-15 before it was made. The case is the one above in every
input, from the published start. `validation/stage_two_optimization.py optimize 6000 40`
makes the run, so that the refinement may take 40 steps: three hours at the most, and
about 40 minutes if it ends as before.

- The three tolerances of the table above hold.
- `optimize` reports the result as converged, with "the second-order conditions for a
  local minimum hold".
- The multiplier of `coil_set_length` and that of `speed_variance` are each within 1e-6
  of themselves of those that `validation/stage_two_coils.py balance` finds by least
  squares at the coils the run keeps, and both ends of the range of each are that one
  number. The multipliers of `bend_radius` and `coil_coil_distance` are zero.
- The end point of the first stage is the one of the run of 2026-12-11 in every number.
  Nothing that the first stage runs has changed.

If one of these is missed, it is recorded as missed and the change is not merged as it is.

Reported, as the maintainer asked on 2026-12-15: how much the verification leans on the
multiplier of the variance being positive. The script prints the least curvature that
decides it, of the Lagrangian along every direction that is open with the length alone
held, the same with the multiplier of the variance at zero, and what share of that
multiplier is enough for no curvature to be below zero. Beside it stands what says that the
multiplier is positive without the refinement: the flux of the published coils, which
have the same length and ten times the variance, and the flux at every point that is
evaluated for a move that is then refused. The script counts at how many of those it rises,
and by how much of what the model with both bounds kept gives.

It is a consistency check, whose result is expected, and most of its numbers are known:

- On 2026-12-12 the prototype of another rule, which section 13.7 says was replaced, was
  run on this problem from the end point of the first stage that the run of 2026-12-11
  kept. It converged after one step, at the same point, with the multipliers
  -4.727798286e-06 m² per m and -6.737177065e-04 m², where `balance` had given
  -4.727798e-06 and -6.737178e-04. The present rule takes the same multipliers.
- By the second derivatives kept from that day, at the last point, the least of the 394
  curvatures is 1.253e-6, for a move of length 1 in the scaled variables, where the
  largest is 44.5. With the multiplier of the variance at zero it is -2.913e-6, with 41
  below zero, and 0.3% of the multiplier is enough for none to be. The present rule
  verifies the point on these matrices.
- At the 351 points at which the flux was evaluated for the 41 moves it was higher than at
  the end point, by 0.80 to 1.05 times what the model with the variance held gives.
- Eight runs of SLSQP from points beside the end point, at 1e-4 and 1e-3 of the distance
  between the limits, were to judge it and settle nothing: none was back within the bound
  of the variance after its 300 iterations, and each ended with a flux lower by 0.96 to
  1.0003 times what its violations are worth at those two multipliers.

The run was made three times: on 2026-12-15, with the rule as it was before its review, on
2026-12-18 as the last case of the seventh run of the bar of section 13.7, and on 2026-12-23
as the last case of the eighth, with the rule as it is. The same was asked of each, and what
follows is the third.

**The result of the case again.** All four are met: `optimize` verifies the minimum and
returns its multipliers. The run was made on 2026-12-23, from 04:51 to 05:18, with the
library and the script of `0c73c4c`, as the last case of the eighth run of the bar of
section 13.7. It took 1,570 s, and its largest memory footprint was 8.99 GB. Every number
that the run of 2026-12-18 kept, at `c4acd42`, is the same but the times and the memory. A
run of 2026-12-15, with the rule as it was before its review, at `38d7703`, gave the same in
every digit of the table below but those of the two multipliers, which differ by 1.9e-13 and
1.1e-11 of themselves: they are taken at the point of the proof now.

| Quantity | Found | Asked |
|---|---|---|
| `converged` and the message | True, "the second-order conditions for a local minimum hold" | The same |
| Multiplier of `coil_set_length`, and both ends of its range | -4.727798286425e-06 m² per m | -4.727798e-06, by `balance` |
| Multiplier of `speed_variance`, and both ends of its range | -6.737177121217e-04 m² | -6.737178e-04, by `balance` |
| Multipliers of `bend_radius` and `coil_coil_distance`, with their ranges | 0 | 0 |
| End point of the first stage | That of 2026-12-11 in all 395 numbers | The same |
| `relative_squared_flux`, the lengths and the currents | Those of 2026-12-11 in every number | The tolerances of the table above |

The refinement ended after the same one step, of the 40 it was given. The coils, the 23
quantities that the assembly gave on them then and the 41 moves that were refused are those
of 2026-12-11 too, in every number that both runs kept: of the result, what changed is
`converged`, the message and the multipliers. The assembly gives ten more quantities now. To first
order the least flux falls by 4.73e-6 m² for each metre that the bound of the length is
raised, and by 6.74e-4 m² times what is added to the bound of the variance.

*How much this leans on the multiplier of the variance.* In the scaled problem it is
1.42e-9, where 2.27e-9 would count as clearly positive, and the verification takes it as
positive. The least of the 394 curvatures of the Lagrangian along what is open with the
length alone held, for a move of length 1 in the scaled variables:

| Multiplier of the variance | Least curvature | Curvatures below zero |
|---|---|---|
| As it is | +1.2528e-06 | 0 |
| Zero | -2.9130e-06 | 41 |

With 0.30% of the multiplier none is below zero. So the minimum is verified because the
multiplier is positive, by however little, and not because of its size. If it were zero
the point would not be a minimum by this test.

*What says that it is positive, beside the refinement.*

- The published coils have the same length and ten times the variance, and their flux is
  1.4e-4 lower: with more room for the variance the flux does fall.
- At the 41 moves that the release of the bound opens, the flux was evaluated at 351
  points, and it is higher than at the end point at all of them, by 0.80 to 1.05 times,
  with a median of 1.00, what the model with the bound of the variance kept gives. The
  model with that bound released has each of those moves end lower.
- `balance` finds it from the gradients alone. The length by itself leaves 4.0e-3 of the
  gradient of the flux, and the two leave 1.7e-8.

The point of the proof is 3.5e-12 from the result, in the scaled variables, where 1e-7 is
allowed.

*The time.* 1,570 s: 1,260 s of SLSQP and 292 s of the refinement, of which 53 s are the two
evaluations of the second derivatives of the flux and 32 s those of the constraints. The
largest footprint is 8.20 GB to the end of the first stage and 8.99 GB to the end of the
refinement. The load of the machine averaged 3 to 7 processes before the run and at its end.
On 2026-12-18 the run took 1,756 s, on a machine that other work loaded to an average of 23
to 26 processes.

### 19.3 The field of the other coils as bundles of filaments: a consistency check

The plan's second deferred item. `winding_pack_set_peak_field` takes the other coils as
filaments on their centre lines (decision of 2026-11-28), and leaves out what their
cross-sections change, of the order of the squared ratio of their size to the distance.
The check measures that on the coils that section 19.2 finds, all sixteen, with their
currents and with winding packs of 0.06 m by 0.04 m (`winding_pack_width` 0.06 m,
`winding_pack_ratio` 1.5) that are not turned from the centroid frame.

- *The places.* Those that `winding_pack_set_peak_field` samples on the four coils of
  half a field period, with 160 points on a coil and 9 places on a side: 36 on each of
  640 cross-sections.
- *The two fields.* At each place, the field of the coil in its own conductor,
  `winding_pack_magnetic_field`, plus the field of the fifteen other coils, taken two
  ways: as filaments on their centre lines, summed over the 160 points of each as the
  library sums it, and as bundles of 6 by 4 filaments at the centres of cells of 1 cm
  by 1 cm that fill each winding pack, every filament a closed polyline of 640 segments
  that keeps its offsets along the normal and the binormal of the pack, by
  `filament_magnetic_field`.
- *What is compared.* For each of the four coils, the largest field strength among its
  places with the bundles against that with the centre lines, which must be the value
  of `winding_pack_set_peak_field` to rounding. The largest difference of the two
  fields at any place, as a vector, over the largest field strength, is reported.

The plan's expectation, which is the tolerance: the two peak fields differ by at most 1%
of the peak field, from the quadrupole term of the field of a rectangular conductor,
`(a² − b²) / (12 d²)` of the field of the coil at the distance `d` from its centre line.
With 0.06 m and 0.04 m that is 1.7% of the field of one neighbour at 0.1 m, the least
distance that the constraints allow between two centre lines, and 4.1% at 0.064 m, which
is as near as a place on the surface of one winding pack then comes to the centre line
of another. The field of one neighbour is a part of the peak. It is a consistency check:
the bundle and the model share `winding_pack_normal` and `winding_pack_binormal`.
Reported with it: the same with 12 by 8 filaments and 1280 segments at the place where
the field of each coil peaks, for what the bundle itself leaves.

**Result.** The expectation is met: the two peak fields differ by 4e-4 of the peak
field at the most. `validation/stage_two_coils.py peak` was run on 2026-12-11 on the
coils that the run of section 19.2 kept. It and `tangential` had been tried before on
the starting circles with a second harmonic added, which are no result of anything, to
see that they run.

| Coil | Peak field with centre lines | With bundles | Difference | Expectation |
|---|---|---|---|---|
| First | 1.031250 T | 1.031662 T | 4.0e-4 | 1% |
| Second | 1.037631 T | 1.037883 T | 2.4e-4 | 1% |
| Third | 1.006170 T | 1.006257 T | 8.6e-5 | 1% |
| Fourth | 0.950705 T | 0.950675 T | -3.2e-5 | 1% |

The peak fields with centre lines, rebuilt in the script, are those of
`winding_pack_set_peak_field` within 5.6e-16. Reported: the largest difference of the
two fields at any of the 23,040 places is 3.1e-3 of the largest field strength. Where
the field of a coil peaks, the fifteen other coils give 0.18 T to 0.23 T of it, and
bundles of 12 by 8 filaments with 1280 segments change the field of the bundles of 6 by
4 by 1.0e-5 of the peak field at the most.

### 19.4 The field along the tangent where the field of each coil peaks: a consistency check

The plan's third deferred item. Section 5.2 measured `f`, the size of the tangential
component of the field of a bundle that fills the conductor of a coil over the strength
of that field, on one coil alone, and pull request 3 bounded it at 0.01 after measuring
it. Here it is measured on each of the four coils of section 19.3, at the place of its
surface where `winding_pack_set_peak_field` finds its largest field. The bundle has 16
by 16 filaments, as in section 5.2, here with 1280 segments and a winding pack that is
not turned. Three numbers are given for each coil:

- `f` as section 5.2 has it, of the field of the coil's own bundle alone;
- the same tangential component over the strength of the whole field at the place,
  which is the bundle's plus that of the fifteen other coils as filaments on their
  centre lines;
- what leaving that tangential component out changes of the strength of the whole
  field, over that strength. For one coil alone it is `f² / 2`. In a set it is of
  first order in `f` where the field of the other coils has a component along the
  tangent of this one.

The plan's expectation: `f < 0.01`, for the first number. It is the bound of pull
request 3, set there after a measurement on another coil, so this is a consistency
check. The two other numbers are reported.

**Scripts.** `validation/stage_two_coils.py peak` and `tangential`, written after this
was committed, on the coils that the run of section 19.2 keeps.

**Result.** The expectation is not met on three of the four coils. `f` is 0.028, 0.023
and 0.019 where the field of the first three coils peaks, and 0.0098 on the fourth.
`validation/stage_two_coils.py tangential` was run on 2026-12-11 on the coils that the
run of section 19.2 kept. It was run on them again on 2026-12-12, once issue 86 had
added to what it prints, and gives the three numbers as they were.

| Coil | Peak field | `f`, of the field of its own bundle | Expectation | The same over the whole field | Change of the strength of the whole field without it |
|---|---|---|---|---|---|
| First | 1.031250 T | 2.84e-2 | below 0.01: not met | 2.22e-2 | 7.6e-4 |
| Second | 1.037631 T | 2.25e-2 | below 0.01: not met | 1.76e-2 | 2.7e-4 |
| Third | 1.006170 T | 1.88e-2 | below 0.01: not met | 1.49e-2 | 9.4e-5 |
| Fourth | 0.950705 T | 9.75e-3 | below 0.01: met | 7.90e-3 | -1.1e-4 |

Bundles of 32 by 32 filaments give the same `f` within 1e-4 and the same changes within
1e-6. The bound of pull request 3 was set on one coil of order 2, whose largest `f` was
0.0069, and section 5.2 said then that a coil with a stronger twist should be measured
in the same way. On these coils the bound does not hold.

**What the function lacks of that field, and what it costs.** Added 2026-12-12, with
issue 86, from what `tangential` prints since. These are consistency checks: their
results were known before the script was changed, from the scratch scripts of the review
of issue 83. The last column above is not the error of `winding_pack_set_peak_field`.
The field that `winding_pack_magnetic_field` gives a coil in its own conductor has a
component along the tangent of its own, all of it that of its regularized field,
`winding_pack_self_magnetic_field`, which has one where the centre line does not lie in
a plane. What the function lacks is the difference of the two tangential fields, and the
table has what the strength of the function's own field changes when that difference is
added to it, in the set and for the coil alone, each with its part of first order in
the difference.

| Coil | Tangential field of the bundle | Of the library's own field | Of the bundle with no twist at the cross-section | Change of the peak field | Of first order | Change for the coil alone | Of first order | `f² / 2` |
|---|---|---|---|---|---|---|---|---|
| First | -2.29e-2 T | -9.41e-3 T | -1.94e-2 T | 5.07e-4 | 4.21e-4 | 3.35e-4 | 1.95e-4 | 4.02e-4 |
| Second | -1.82e-2 T | -7.92e-3 T | -1.48e-2 T | 1.89e-4 | 1.39e-4 | 2.06e-4 | 1.25e-4 | 2.53e-4 |
| Third | -1.50e-2 T | -6.40e-3 T | -1.24e-2 T | 8.12e-5 | 4.44e-5 | 1.46e-4 | 8.72e-5 | 1.78e-4 |
| Fourth | -7.53e-3 T | -3.03e-3 T | -6.13e-3 T | -5.75e-5 | -6.87e-5 | 4.00e-5 | 2.30e-5 | 4.76e-5 |

The peak field that `winding_pack_set_peak_field` gives the first coil is too low by
5.1e-4 of itself for the field along the tangent that it lacks, which is the most among
the four, and that of the fourth coil is too high by 5.75e-5. The signs are those of the
last column of the first table, and the error stays below a part in a thousand of the
peak field. With `b t` the field that is lacking, along the tangent `t`, and `B` the
field of the function, the part of first order is `b t . B / |B|²` of the field
strength. In a set `B` has a component along the tangent of a coil, that of the field of
the other coils and that of the coil's own regularized field, and the part of first
order is the larger part of each change. A coil alone has the second of the two, and its
field strength changes by `(f² - g²) / 2` to leading order, with `g` the tangential
fraction of the field of the model, as in section 5.2: by 3.35e-4 for the first coil,
1.95e-4 of it at first order, where `f² / 2` is 4.02e-4. For a coil alone the part of
first order vanishes where the centre line lies in a plane. Bundles of 32 by 32
filaments give each tangential field of the bundle within 6e-5 T and each change within
3e-6, and bundles of 5120 segments within 1.2e-5 T and within 2e-6.

Not all of the tangential field of the bundle is that of its winding. The library's own
field, which has no winding, has four tenths of it. One filament on the centre line,
which cannot wind around it, has -2.09e-2, -1.59e-2, -1.34e-2 and -6.71e-3 T along the
tangent at the four places, and 3.9e-6, -1.59e-3, -9.87e-4 and -1.74e-4 T at the places
that mirror them through the centre line. The mean of the two, -1.04e-2, -8.72e-3,
-7.20e-3 and -3.44e-3 T, is 10% to 13% more than what the model has, which is the same
over a cross-section. With its frame turned so that it does not twist at the
cross-section, the bundle keeps the fourth column: the twist gives 0.154, 0.186, 0.173
and 0.185 of the tangential field of the bundle at these places, and 0.156, 0.189, 0.175
and 0.187 with 32 by 32 filaments, and the model has about half of what the bundle
keeps. Of what the function lacks along the tangent there, the twist gives about three
tenths, and the rest is field of the bundle with no twist that the model does not have.
The frame is turned in this way. The centroid frame turns about the tangent by 1.64,
1.53, 1.17 and 0.67 rad/m at the four cross-sections, and by 0.14 to 0.15 rad/m in the
mean along each coil, which cannot be taken off a frame that closes. What the rate has
beyond its mean is taken off along the whole coil, 1.10 to 1.29 times, so that none is
left at the cross-section, where the frame is as it was. This is one of many frames that
do not twist there, and the share of the twist is reported only.

**The field of the twist over the cross-section.** Added 2026-12-15, with issue 94. The
docstring of `winding_pack_magnetic_field` gave the field that the twist adds along the
tangent the order of `mu_0 I` times the rate of the twist. That is its size on the axis,
and not at the places of the table. Take a straight bar along `t` with a uniform current,
whose cross-section turns about the axis at the rate `tau`. At the offset `r` from the
axis its current density is `(I / A) (t + tau t x r)`, with `A` the area. The law of Biot
and Savart gives the second part a field along `t` which is, to first order in `tau`,
`mu_0 I tau / (2 pi A)` times the integral over the cross-section of
`r' . (r' - r) / |r' - r|²`. With `r' . (r' - r) = |r' - r|² + r . (r' - r)` that is

    tau [mu_0 I / (2 pi) - t . (r x B_0)],

with `B_0` the field at `r` of the bar without the twist. `validation/twisted_bar.py`
evaluates it, with `B_0` from `winding_pack_magnetic_field`. Over `mu_0 I tau`:

| Cross-section, along the normal by along the binormal | On the axis | Least on the surface | Largest on the surface |
|---|---|---|---|
| 0.06 m by 0.04 m, the winding pack of the four coils | 0.15915 | -0.02720 | 0.05023 |
| 0.04 m by 0.04 m | 0.15915 | -0.02158 | 0.02133 |
| 0.12 m by 0.04 m | 0.15915 | -0.06337 | 0.09238 |
| 0.4 m by 0.04 m | 0.15915 | -0.15885 | 0.13574 |

On the axis it is `1 / (2 pi)` for every cross-section. On the surface of the winding
pack of the four coils it is at most a third of that, with either sign, and on that of
the flattest of the table it is as large as on the axis. At -0.03 m along the normal and
0.005 m along the binormal, where the field of each of the four coils peaks, it is
-0.01115: 14 times smaller than on the axis, and of the other sign. With the current and
the rate of the first coil that is -2.30e-3 T, against 3.28e-2 T on the axis. The bundle
of the first coil and that with no twist at the cross-section differ there by -3.5e-3 T,
which has the same sign: the coil is no straight bar, and its rate of twist is not
uniform. Bundles of 16 by 16, 32 by 32 and 64 by 64 filaments, twisted in the same way,
have 0.15915 on the axis, and -0.01065, -0.01090 and -0.01102 at that place, and so
approach the closed form. These are consistency checks: the review of pull request 92
had the two fields of the first coil, with 16 by 16 filaments, from a scratch script.

**Decided 2026-12-11, by the maintainer** (`docs/decisions/release-3.md`). The
expectation stays recorded as not met, with no tolerance in its place. The docstring of
`winding_pack_set_peak_field` was corrected with issue 83, with nothing of what the
function computes changed: it says that a field left out along the tangent changes the
field strength at first order, with either sign, and points here.

**Corrected 2026-12-12, with issue 86** (`docs/decisions/release-3.md`). When this was
measured, the section gave the last column of the first table as what the field along
the tangent costs: the peak field of the first coil "too low by 7.6e-4 of itself", that
of the fourth too high by 1.1e-4, and `f² / 2` for a coil alone, as if the model had no
field along the tangent and all of that of the bundle were its winding's. The docstring
of `winding_pack_magnetic_field` said then that the field along the tangent changes the
field strength only at second order. The review of the correction of issue 83 found the
field of the model along the tangent, and what is above takes it into this section. The
text above the scripts, which was committed before the run, is as it was: its third
number is the last column of the first table, and `f² / 2` is what that number is for
the bundle of one coil alone. The docstrings of `winding_pack_magnetic_field`,
`winding_pack_peak_field` and `winding_pack_set_peak_field` now say what a field left out
along the tangent changes, and where the model has a field along the tangent of its own.
Nothing of what a function computes was changed.

## 20. The fidelity loop: the plant corrected from a coil set, and an optimum on which both agree

`coil_set_reference` takes from the coils of a stellarator the numbers that the plant's models
of its magnets scale from, at the winding pack of a design. `optimize_with_corrections`
optimizes an assembly, takes such numbers again at the optimum, and repeats this until the
design stays where it is. The largest force per length, the inductance and the peak field of
the plant have another form for it, and `stellarator_coils` gains ten quantities that the plant
needs of a coil set. Section 20.1 compares the three forms and the quantities that are computed
anew with closed forms, and the average radii of a boundary with SIMSOPT. Section 20.2 compares
the plant with the coil set, at the design and at other winding packs. Section 20.3 has the
loop find optima that are known otherwise. Section 20.4 is about a machine that exists,
Wendelstein 7-X. Section 20.5 gives the gap between neighbouring winding packs at every optimum
of the loop, which the plant did not limit then (issue 104,
<https://github.com/SoldierSacha/BForge/issues/104>): section 21 has the limit that it gained.
Section 20.6 says which coil bears the
most at those optima. Sections 20.7 and 20.8 came with issue 114
(<https://github.com/SoldierSacha/BForge/issues/114>), which found that the field strength of a
coil set was taken along a closed field line that need not be a magnetic axis: the one goes
from circles to coils with an axis, and the other tests on coil sets drawn at random what is
taken for an axis.

The cases and the tolerances are those of the plan of pull request 10, which the maintainer
approved on 2026-12-15 (the entries of that day in `docs/decisions/release-3.md`). What the
plan left open is fixed here. It was written before the functions and their tests, and
committed after those had been run on the cases of sections 20.1 to 20.3 in a copy of the
repository. No tolerance was changed by that, and one case was: the shield of the plant of
section 20.3, which says why. Of section 20.4 nothing had been run.

**What was known beforehand.** While the plan was made, prototypes of the functions were run
from scratch scripts that are not in the repository, on coil sets made up for them of 18 and of
50 coils, on the coils that pull request 9e found and on the two that section 18.1 had then. They
are why the plan has these forms and this loop. What they gave:

- With the corrected forms and one calibration, the plant was off at the optimum by at most
  0.7% in the peak field, 0.006% in the force and 0.03% in the inductance, and by 2.2%, 0.02%
  and 0.08% in one problem that had no feasible design. From 0.5 to 1.8 times the width of the
  winding pack, the field was within 0.14% of the 18 coils and within 1.0% of the 50, the force
  within 0.011% and the energy within 0.06%. At ratios from 0.5 to 3 the field was within 1.4%
  and 2.5%, the force within 0.008% and the energy within 0.04%.
- With the forms that the plant had until then, scaled once from the 18 coils, the stress at
  the optimum was up to 18% too high and the stored energy up to 7% too low.
- The loop ended after three or four passes at the cost of the direct optimum, to ten digits.
  With 50 coils it took 42 s where the direct optimum took 27 minutes.
- On the coils of pull request 9e the magnetic axis is 2.0% longer than the centre line of the
  boundary, and the field on the centre line is 2.0% higher than that on the axis.
- On the coils that section 18.1 had then, those of section 14.1, the mean field along the
  closed line agreed with Ampère's law to rounding, and the length of that line with that of a
  field line followed by SciPy to 1e-13.
- The closed forms of the two coaxial loops were evaluated, and the force and the energy that
  `stellarator_coils` gives for them are within 8e-7 and 1.9e-4 of theirs.

Two reviewers read this section before it was committed, the one for what was known and the
other to derive its formulas and its numbers again. They evaluated the closed forms of section
20.1 and the cases of section 20.2 with the library as it was, on coils that are made up, and
what they found is said where it stands. The comparisons of sections 20.1 to 20.3 are therefore
consistency checks, but for the two average radii against SIMSOPT, which had been evaluated by
neither code: they are a validation, although the paper gives the boundary an aspect ratio of
6.0. Section 20.4 says of each of its rows what it is.

**What issue 114 changed.** The plan of that issue, which the maintainer approved on
2026-12-22, gives the axis another solver and a test of whether it is one. The two coils that
section 18.1 had, and the eighteen that section 20.2 was written for, have no magnetic axis, so
others took their place wherever the field strength is used. Every row that still asks the same
kept its tolerance. Prototypes of the solver had been run on the cases of sections 20.1 to 20.3 and
20.7 and on the axis of section 20.4 before the new rows were written, so that these are
consistency checks. Section 20.8 says what was known of its own.

### 20.1 The ten quantities of a coil set and the three forms: closed forms, and SIMSOPT on two radii

**The forms.** `R` is the major radius of the plasma, `w` the width of the winding pack and `r`
its ratio to the other side. A hat marks the reference point. `λ(w, r)` is the geometric mean
distance of the winding pack from itself, `√(δ w² / r)` with `δ` of Eqs. (12) and (13) of
arXiv:2310.12087, and `x = ln((λ / R) / (λ̂ / R̂))`.

- *The largest force per length* is `f̂ (I / Î)² (R̂ / R) (1 + σ_f x)`. The current over the
  size gives every field of a coil set that is resized as a whole, so the force goes as the
  squared current over the size. Where the winding pack alone is resized, the force of a coil
  on itself changes as `-μ0 I² κ ln(λ) / (4π)`, outward from the centre of its curvature `κ`:
  that is how the cross-section enters the first term of Eq. (23) of that paper. The force of
  the other coils does not change.
- *The inductance* is `L̂ (a_c / â_c)² (R̂ / R) (1 + σ_L x)`, the form of Eq. (51) of Lion et
  al. (2021) times a factor for the winding pack: by the first term of Eq. (22) of the same
  paper the self-inductance of a coil of the length `ℓ` changes by `-μ0 ℓ ln(λ) / (2π)`.
- *The peak field* is `μ0 N I / (2π (R_c - a_c)) (a₁ + a₂ (R_c / w) (h(r) / h(r̂))^q)`: the
  form that the plant had, with a factor for the ratio. `μ0 I h(r) / w` is the field of a
  straight bar with the current `I` at the middle of a side that its width ends on, with `h(r)
  = (r atan(1 / (2r)) + ln(1 + 4r²) / 4) / π`, from Eqs. (17) and (18) of that paper. A bar
  alone has `q = 1`.

**The numbers of a coil set.** `coil_set_reference` takes the largest force, the inductance and
the peak field of the coil set with the winding pack `ŵ = w R̂ / R` and `r̂ = r`, and their
derivatives with respect to `ŵ` and `r̂`. With `P` the factor `μ0 N Î / (2π (R̂_c - â_c))`,

    a₂ = -ŵ² ∂B/∂ŵ / (P R̂_c),    a₁ = (B + ŵ ∂B/∂ŵ) / P,    q = -(∂B/∂r̂) h / (ŵ ∂B/∂ŵ h'),
    σ_f = ŵ ∂f/∂ŵ / f,           σ_L = ŵ ∂L/∂ŵ / L,

so that the plant has the value and the two derivatives of the coil set at that winding pack.
The force and the inductance depend on the two sides through `λ` alone, so one slope gives both
of their derivatives.

**The ten quantities** of `stellarator_coils`, each a scalar under the plant's name for it:

- `magnetic_field_strength`: the mean over the length of the magnetic axis of the strength of
  the field of all the coils there. Eq. (35) of Lion et al. (2021) is this mean for the
  toroidal field, which their text calls its norm. The strength is taken here because the field
  is along the axis, so that Ampère's law gives the mean of it. On the two coils of section
  18.1 the mean of the toroidal component is 0.07% lower. How the axis is found, and what
  counts as one, is said below.
- `coil_current`, the largest current in any coil, and `coil_count`, the number of coils of the
  torus, `2 Np C`.
- `coil_set_inductance`: twice `stored_magnetic_energy` over the square of `coil_current`. For
  coils with the same current it is the sum of all entries of the inductance matrix, each with
  the sign that the sense of the two currents gives it.
- `minor_radius`, `√(A / π)`, and `major_radius`, `V / (2π² a²)`, of the boundary, with `A` the
  mean over the toroidal angle of the area of its cross-section, `V` the volume in it and `a`
  its minor radius, as SIMSOPT has them and says that VMEC does; and `plasma_surface_area`, the
  area of the whole boundary summed over its points.
- `coil_major_radius`, the mean over the coils of the distance of their centroids from the `z`
  axis, and `coil_minor_radius`, the mean over the coils of the mean distance of a coil from
  its centroid, both with the length along a coil as the weight. Lion et al. call their minor
  radius of the coils an average, without saying which: this is a choice.
- `coil_plasma_distance_slope`: the derivative of `coil_plasma_distance` with respect to
  `minor_radius`, with the coils held and each cross-section of the boundary enlarged about the
  centre line without changing its shape. This is a choice too: Lion et al. say for which
  quantity the slope stands, below their Eq. (58), and not how the surface changes.

**The magnetic axis.** An eleventh quantity, `closed_line_residue`, says whether the closed line
that the field strength is taken along is a magnetic axis. The strength is `nan` where it is
none.

- *The closed line.* A field line obeys `dR/dφ = R B_R / B_φ` and `dZ/dφ = R B_Z / B_φ`
  (Frerichs, arXiv:2402.05225, Eq. (13)). The field of a stellarator takes the line `(R(φ),
  Z(φ))` to another of its lines, `(R(-φ), -Z(-φ))` (S. R. Hudson, thesis (1997), Sec. 3.1). A
  line at the height zero at `φ = 0` is therefore its own image, and it closes after one field
  period if it is at the height zero at `φ = π / Np` too.
- *What the lines beside it do.* A line that starts at a small distance `(δR, δZ)` from the
  closed line is at `M (δR, δZ)` from it one field period later. `M` keeps the magnetic flux, so
  its determinant is 1, and its trace says the rest. Hudson, p. 19, Eqs. (1.28) and (1.29), has
  the residue `(2 - trace M) / 4`. Where it is between 0 and 1 the lines turn about the closed
  line, by the angle `2π ι / Np` with the rotational transform `ι`: the trace is `2 cos(2π ι /
  Np)`, the residue `sin²(π ι / Np)`, and the closed line is an axis. Below 0 and above 1 they
  run away from it. Between the two is 0, the residue without rotational transform and with one
  that is a multiple of `Np`. A residue of 0 does not tell whether the lines beside the closed one
  turn about it. The page prints "When R < 0 or R > 0" for the lines that run away. The second
  should be R > 1: the page itself has the lines turn where 0 < R < 1, and an orbit become unstable
  as its residue grows past one.
- *Half a field period is enough.* Let `H = ((p, q), (r, s))` take the lines beside the closed
  line from `φ = 0` to `φ = π / Np`, and let `S = diag(1, -1)`. The lines before `φ = 0` are the
  images of those after it, so the map from `-π / Np` to 0 is `S H⁻¹ S`, and that from `-π / Np` to
  `π / Np`, a whole field period, is `H S H⁻¹ S`. Its trace is that of `M`, whatever angle the
  period starts at. Written out,

      trace M = 2 (p s + q r) / (p s - q r),    residue = -q r / (p s - q r).

  This is derived here and in no source. Where every line closes, as between circles in planes
  through the `z` axis with their centres at the height zero, `q` and `r` are both zero, so that the
  residue is zero to rounding, and its first derivatives are zero too.
- *The solver.* Newton's method on the two equations at the Gauss-Legendre points of half a
  field period, 192 of them in half a turn about the `z` axis and at least 48, from the centre
  line of the boundary, the terms of the poloidal order 0. Each pass solves the equations,
  linearized about the last line, for the line at the height zero at both ends and for `H`. No
  pass moves a point by more than half the minor radius of the boundary. The search ends with
  the pass that moves the line by at most 1e-6 of its distance from the `z` axis, or with the
  40th. Three more passes carry the first and the second derivatives.
- *What counts as an axis.* A closed line with a residue above 2.5e-7 and below 1. The first is a
  margin of 1e-6 on the trace, and gives up an axis with a transform within `1.6e-4 Np` of a
  multiple of `Np`, 0 among them. The line counts as closed where the last pass moved it by no more
  than those 1e-6, and left it no further from the height zero at its end; where it is nowhere
  further from the centre line than the minor radius; and where its points resolve the field. That
  is tested on the derivatives of the slope along the line: no term in the last quarter of their
  Legendre series may be above 1e-3 of the largest term. Where one of the three fails the residue is
  `nan` as well. Between many evenly spaced circles the slopes change by ripple and rounding alone,
  so that the third can fail where the residue is 0.

**Cases.**

- *A straight bar.* The field at the middle of the side of a bar, by quadrature of the field of
  its current over the cross-section, at ratios from 0.1 to 10, and the two limits `h → r / 2`
  of a wide sheet and `h → (1 + ln(2r)) / (2π)` of a blade.
- *Two coaxial loops.* Those of section 18.1, of radius 1 m, 1.6 m apart, with 100 kA in the
  same sense and winding packs of 0.06 m by 0.04 m, with a scale of 1e-3 N/m for the force. In
  closed form the force on a loop is the vector sum of the hoop force `μ0 I² (ln(8 / λ) - 1) /
  (4π)`, in which `λ` is in units of the radius, and of the current times the field of the
  other loop in complete elliptic integrals: 5401.07 N/m along the radius and 428.67 N/m along
  the axis. The set has the inductance `2 (L + M)` with `L = μ0 (ln(8 / λ) - 2)`, 1.01992e-5 H.
- *A boundary with an elliptical cross-section*, `R = 3 + 0.4 cos θ` and `Z = 0.1 sin θ` in m,
  on 16 by 9 points, with two field periods and one coil of 64 points in each half of one: a
  circle of radius 1 m about the centre of the cross-section at the toroidal angle π/4. The
  longer half-axis points at the coil, 0.6 m away, so the distance changes by `-0.4 / √(0.4 ·
  0.1)` per unit of minor radius. And the same with both half-axes 0.2 m. The grids matter.
  Only an odd number of toroidal angles has π/4 among them, and with 12 poloidal angles the
  distances to the circle have their least between two points of the coil. The smoothing length
  is 1e-5 m: with 1e-3 m the points of the coil beside the nearest one have a weight, and the
  slope is 1e-3 off.
- *The axis of the two coils of section 18.1*, whose image is a set of eight coils with unequal
  currents, against a field line that SciPy follows through a Biot-Savart sum of the test's
  own, with the map of the lines beside it through a whole field period, and against Ampère's
  law. The first and the second derivatives of its length and of its residue along a change of
  the coils are compared with differences.
- *The same eight coils moved by 0.5 m along* `x`, which are those of one field period about a
  boundary whose centre line is no circle about the `z` axis. The strength and the rotational
  transform stay, so that the residue is `4 ρ (1 - ρ)` where it was `ρ` for half of the turn.
- *Hyperbolic lines.* The two coils of section 14.1; two coils of the same radius with 100 kA in
  each and the second harmonics `±L sin 2t + L cos 2t` along the toroidal direction, whose residue
  grows with `L`: just below 1 at 0.18 m, where the closed line is an axis, just above 1 at 0.185 m,
  and further above it at 0.2 m, where the lines beside it run away from it, on the other side after
  each field period; and a closed form. Thirty circles of radius 0.4 m in half of one field period,
  with 100 kA each, stand about the circle on which the vertical field of two loops vanishes, of
  radius 1 m about the `z` axis at the heights 0.8 m and -0.8 m, with 200 kA.
  The field of the loops has no curl, so with its derivative `b = ∂B_Z/∂R = ∂B_R/∂Z` there, the
  field `B` of the circles and `k = R b / B`, the lines beside that circle obey `δR' = k δZ` and
  `δZ' = k δR`: the residue is `-sinh²(π k)`.
- *Both sides of the margin.* Three circles of radius 0.4 m in half of one of three field periods,
  whose centres wind about the circle `R = 1 m` once in each period, by 0.02 m and by 0.03 m.
- *Thirty-six circular coils* of radius 0.4 m about the circle `R = 1 m`, with 100 kA and 64
  points each and three field periods, about a torus of minor radius 0.2 m. Each is its own
  mirror image in its plane, and so is the set, so that every line that starts in the plane of a
  coil closes. Until issue 114 the line of the mean distance of the centre line from the `z` axis
  was taken for the axis here.
- *No closed line.* Sixty circles of radius 0.25 m about `R = 0.6 m` between the two loops, with
  50 kA in these: their vertical field has one sign there, so that every line climbs. And two
  coils in half of one of two field periods between which every line within 0.3 m of the circle
  `R = 1 m` is above its height half a period later, by 0.4 mm at the least: circles of radius
  0.4 m with `(0, 0.1, 0) sin 2t + (0.02, 0, 0) cos 2t` and `(0, -0.1, 0.02) sin 2t + (0.02, 0.02,
  0) cos 2t` in m, written as in section 18.1, and its currents.
- *A minor radius beside the distance of the axis.* That of the two coils of section 18.1 is up to
  0.0427 m from the circle `R = 1 m` by SciPy's line.
- *A line close to a coil.* Two coils of a set drawn at random, in `tests/test_axis.py`, whose
  closed line passes 0.031 m from the centre line of one of them. Its residue is -0.508 by SciPy's
  line, and 171 by the solver without the test of what its points resolve.
- *The published coils of Wechsung et al.* of section 19.1, made for a configuration whose
  transform on the axis Landreman and Paul (2022, p. 3) print as 0.423. The coils are not
  committed, so no test holds this row: `validation/stage_two_coils.py published` prints it.
- *The boundary of Landreman and Paul* of section 14.2, on which SIMSOPT 1.11.1 gives its two
  radii, `Surface.minor_radius` and `Surface.major_radius`.

**Tolerances.**

| Quantity | Expected | Tolerance | What is left |
|---|---|---|---|
| `h(r)`, as the ratio of two peak fields with `a₁ = 0` | The quadrature | 1e-9 | The quadrature |
| The same at a ratio of 1e-6 and of 1e6 | The two limits | 1e-5 | The next term of the first, `2 r / π` of it |
| `reference_peak_force_per_length`, loops | 5418.06 N/m | 1e-5 | `s ln N = 4.2e-3 N/m` of the smooth maximum |
| `peak_force_slope`, loops | -0.183989 | 1e-5 | The same |
| `reference_coil_set_inductance`, loops | 1.01992e-5 H | 1e-3 | The next term of the self-inductance in the squared ratio of `λ` to the radius, 5e-4, which the library has and the closed form has not: 1.9e-4 |
| `inductance_slope`, loops | -0.246419 | 1e-3 | The same term, whose derivative is 9.7e-4 of it: this row was seen to pass by little |
| `minor_radius`, `major_radius`, ellipse | 0.2 m, 3 m | 1e-12 | Rounding |
| `plasma_surface_area`, the circle of 0.2 m | `4π² · 3 · 0.2 m²` | 1e-12 | Rounding |
| `coil_plasma_distance_slope`, ellipse and circle | -2 and -1 | 1e-8 | The other places of the smooth minimum, with no weight |
| `coil_major_radius`, `coil_minor_radius`, `coil_count` | 3 m, 1 m, 4 | 1e-12 | Rounding |
| The points of the axis, two coils | SciPy's line | 1e-8 m | The tolerance of SciPy's steps |
| `magnetic_field_strength`, two coils | `μ0 Σ I / ℓ`, with `ℓ` the length of SciPy's line | 1e-8 | The tolerance of SciPy's steps |
| `closed_line_residue`, two coils, the coils of section 14.1, the coils with 0.2 m | SciPy's map of a whole field period: 4.6494e-3, -2.1453e-3 and 1.58389 | 1e-5 | The same |
| `closed_line_residue`, the coils with 0.18 m and with 0.185 m | SciPy's map: 0.91973 with a finite strength, and 1.05747 with a strength of `nan` | 1e-5 | The same |
| Strength of the coils of section 14.1 and of those with 0.2 m | `nan` | | |
| Derivatives of the length and the residue, two coils, first and second | Differences over 3e-5 m to each side | 1e-5 | The squared step |
| Strength and residue of the coils moved by 0.5 m | Those of the two coils, and `4 ρ (1 - ρ)` | 1e-8, 2e-8 | Rounding |
| `closed_line_residue`, circles and two loops | `-sinh²(π k)` = -0.0491740987, strength `nan` | 1e-8 | The difference that gives `b` |
| `closed_line_residue`, circles that wind by 0.02 m and by 0.03 m | SciPy's map: 1.4156e-7 with a strength of `nan`, and 7.1655e-7 with a finite one | 1e-4 | The residue is 1e-7 of the entries of the map |
| `closed_line_residue`, 36 coils, and its derivative along a change of them drawn at random | 0, and a strength of `nan` with a derivative of `nan` (of zero since 2026-12-25: the note below the results) | 1e-12, absolute | Rounding |
| Both, where no line closes | `nan` | | |
| Both, two coils with a minor radius of 0.04 m and of 0.045 m | `nan`, and finite | | |
| Both, the line close to a coil | `nan` | | |
| The transform on the axis of the coils of Wechsung et al. | 0.423 | 0.002 | The coils are not the configuration. A prototype had 0.4233 |
| Both radii, Landreman and Paul | SIMSOPT 1.11.1 | 1e-10 | Both sum polynomials of the same cosines |

A force that follows the peak field, as the plant had it, has a slope of -0.93 on the two loops
and fails the row of `peak_force_slope`. The centre line of the boundary, taken for the axis,
is 3.2% longer than it on the two coils and fails the first two rows of the axis.

**Results.** Every tolerance of the table is met. The tests assert each row but that of the
coils of Wechsung et al.: `tests/test_magnets.py` those of `h(r)`, `tests/test_fidelity.py` those
of the loops, `tests/test_axis.py` and `tests/test_coils.py` the others. The rows of the axis are
met with room. The points of the axis are within 3e-13 m of SciPy's line, and its length within
1.1e-13 of that line's. The residue is within 2e-11 of SciPy's on the first five sets, within
1.3e-7 of itself beside the margin, and within 4e-10 of the closed form. Its derivatives and those
of the length are within 8e-7 of the differences. The transform on the axis of the coils of
Wechsung et al. is 0.4233.

Since 2026-12-25 (issue 116) the strength of a coil set without a magnetic axis, which is
`nan`, has derivatives of zero, so that it makes no derivative of another result `nan`. The
strength of the 36 coils is still `nan`, and its derivative along the change is now zero,
which `tests/test_coils.py` asserts in the place of the `nan` of the table.

For the boundary of Landreman and Paul `validation/simsopt_surface_radii.py` printed a minor
radius of 0.168312 m and a major radius of 1.009874 m, the same on 64 by 64 and on 128 by 128
points to 6e-16, and `tests/test_stage_two_validation.py` asserts both. The area of that
boundary and the volume in it had been compared with SIMSOPT in section 14.2, so what this
comparison put at risk is the mean area of its cross-sections and how the two radii follow from
it and the volume.

### 20.2 The plant against the coil set, at the design and at other winding packs

**Case.** Eighteen coils: three in half of one of three field periods, at the toroidal angles
`(i + 1/2) π / 9`. Along the radial, the vertical and the toroidal direction at its angle, the
coil `i` is, in m,

    R = 1.02 + 0.36 cos t + c_i cos 2t,   Z = 0.396 sin t,   T = p_i sin 2t + q_i cos 2t,

with `c = (0.010, -0.005, 0)`, `p = (0.08, 0, -0.08)` and `q = (0.05, 0.1, 0.05)`. Each
carries 100 kA, has 64 points and 5 places on a side, and its winding pack is not turned. The
boundary is a rotating ellipse about an axis that is no circle: `R_00 = 1 m`, `R_01 = Z_01 =
0.06 m`, `R_10 = Z_10 = 0.16 m`, `R_11 = 0.03 m` and `Z_11 = -0.03 m`, on 24 by 12 points. The
scales are 1e-4 m, 1 N/m and 1e-4 T.

The design has a major radius of 16 m, the minor radius of the boundary at that size, 5 T, and
a winding pack 0.8 m wide with a ratio of 1.3. It is compared with the same coils written out
at the size of the design. With `s` the ratio of the major radii and `c` that of the currents,
the coefficients of the coils and of the boundary and the smoothing length are multiplied by
`s`, the currents by `c`, the scale of the force by `c² / s` and that of the field by `c / s`,
and `stellarator_coils` is evaluated on them. A minor radius that does not follow the major
radius enlarges the terms of the poloidal orders from 1 on alone.

The comparison at other winding packs keeps the coils that this section was written for, with
`p = (0.03, -0.02, 0.01)` and `q = (-0.01, 0.02, -0.03)`, because its tolerances are taken from
them. Their field has no magnetic axis, and so no field strength since issue 114. The loads that
are compared need none: the design has 22 MA in each coil in the place of the 5 T.

| Quantity | Tolerance | Why |
|---|---|---|
| `magnetic_field_strength`, `peak_coil_field`, `peak_force_per_length`, `coil_set_inductance` and `coil_plasma_distance` of the plant at the design | 1e-10 | Exact but for rounding: the scaling of Biot and Savart, and one calibration at the winding pack itself |
| Their derivatives with respect to the field strength, the major and the minor radius, the width and the ratio, over the value over the variable | 1e-10 | The same |
| `peak_coil_field` of the coils without an axis at 0.5, 0.7, 1.4 and 1.8 times the width, and at ratios of 0.5, 0.8, 2 and 3 | 1.5% | About twice what one of the reviewers found, 0.81% |
| `peak_force_per_length` there | 0.01% | The same, 0.0016% |
| `coil_set_inductance` there | 0.1% | The same, 0.051% |

The first two rows say what the loop rests on. The last three say how far one calibration
carries. The reference is the library itself, so that what they test is the plant.

**Results.** Every tolerance is met, and `tests/test_fidelity.py` asserts each row.

The 0.01% on the force holds for the eighteen coils without an axis only. On those with an axis
the force is up to 0.093% off at the same eight winding packs. `validation/w7x_plant.py packs`
compares both sets there. Its figures are measured, and none of them is a tolerance:

| Eighteen coils | The peak field | The force per length | The inductance |
|---|---|---|---|
| Without an axis, the largest difference | 0.81% | 0.0016% | 0.051% |
| With an axis, the largest difference | 0.27% | 0.093% | 0.057% |

The coils with an axis have larger second harmonics. On those of W7-X, which are further from
circles, one calibration carries less far (section 20.4).

### 20.3 The loop against optima that are known otherwise

**What an unchanged design means.** Where the loop leaves a design where it was, the plant has
the values and the first derivatives of the results of the coil set there (section 20.2). Every
constraint and the minimized quantity then have the same value and the same gradient as in the
plant with those results in the place of its models, so that the multipliers which balance the
one balance the other, and the first-order conditions of the two are met together. N. M.
Alexandrov et al. (AIAA 2000-4886, Eqs. (2) and (3), p. 2) call the equality of the values and
of the gradients the first-order consistency conditions, for a minimized quantity with limits
alone, and say that methods which impose them at each step of a trust region can be shown to
converge. The step to constraints is made here, and this loop has no trust region: it may fail
to settle, and then says so. It counts as settled where a pass has moved no variable by more
than 1e-7 of the distance between its limits. The second-order conditions are tested for the
corrected plant alone.

**Cases.**

- *The least width* of the winding packs of the two loops of section 20.1 for which the stress
  on their insulation is at most 0.2 MPa. The assembly has the plant's `peak_force_per_length`
  and `peak_winding_pack_stress`, the width varies between 0.01 m and 0.3 m from a start of 0.2
  m, and the major radius of 1 m, the current of 100 kA and the ratio of 1.5 are held. With the
  closed form of the force, the width is the root of `f(w) r / w = 2e5 Pa`.
- *An optimum that no constraint holds*, of the same loops, with the same limits and start: the
  least of `w / 0.1 m + σ(w) / 0.2 MPa`, where its derivative vanishes in closed form. A loop
  that took the force of each pass for a constant, its value corrected and its slope zero,
  would end at 0.0634 m.
- *A plant around the eighteen coils* of section 20.2 that have an axis. The plasma, the power
  conversion and the cost are those of the mapping `design` of
  `examples/net_electric_power_sensitivities.ipynb`, with the densities of the ions and their
  temperature in fixed ratios to those of the electrons as that notebook has them, a minor
  radius that follows the major radius in the ratio of the boundary,
  and a shield of 0.65 m, a blanket of 0.45 m, a vessel of 0.2 m, a superconductor fraction of
  0.25 and a strain of -0.25% in the place of the notebook's. The cost of electricity is
  minimized over the electron density (1e20 to 5e20 m⁻³), the electron temperature (8 to 25
  keV), the field strength (3 to 9 T), the width of the winding pack (0.3 to 1.8 m), its ratio
  (0.2 to 6) and the major radius (10 to 25 m), from the values of the notebook, which has a
  ratio of 1.2, with a width of 0.8 m and a major radius of 16 m. The plasma beta is at most
  5%, the heating that the plasma needs at most zero, the room between the plasma and the coils
  at least what the build needs, the current density at most 70% of the critical one, the
  stress at most 150 MPa, the wall load at most 4 MW/m², the fluence at most 1e22 m⁻², the
  toroidal width of the winding pack at most 0.75 m and the net electric power at least 1 GW.
  The other optimum is that of `optimize` on the same plant with the peak field, the force and
  the inductance of the coils themselves in the place of its models, scaled to the size of the
  design. The case had a shield of 0.3 m at first, by a slip: the prototypes varied it. The
  fluence is then 45 times its limit, and neither the loop nor `optimize` found a feasible
  design. Around the coils without an axis, for which the case was written, the cost did not
  depend on the shield between 0.60 m, where the fluence is at its limit, and 0.71 m, where the
  room ends. It is held between the two, so that the optimum is one point. Around the coils with
  an axis the room holds the optimum there, and a thicker shield costs more.

| Quantity | Expected | Tolerance |
|---|---|---|
| The least width, loops | 0.0431079 m | 1e-5 |
| The width at the free optimum, loops | 0.0686336 m | 1e-5 |
| Each of the six variables, plant | The direct optimum | 1e-6 of the distance between its limits |
| The cost of electricity, plant | The direct optimum | 1e-9 |
| Each multiplier that is not zero, plant | The direct optimum | 1e-5 |

The closed forms leave out 8e-7 of the force (section 20.1). The direct optimum and the loop
both end where `optimize` verifies a minimum, within 1e-7 of those distances.

**Results.** Every tolerance is met, and `tests/test_fidelity.py` asserts each row. The loop
ends after three passes on the plant. Five constraints hold its optimum: the plasma beta, the room
between the plasma and the coils, the critical current, the stress and the toroidal width. Until
issue 114 the plant stood around the coils without an axis of section 20.2. The loop then ended
after four passes, and four constraints held the optimum, the wall load among them.

### 20.4 Wendelstein 7-X

**What is read.** The five modular coils of one half of a field period of W7-X, to the order
48, from `W7-X.dat` of SIMSOPT 1.11.1, whose documentation says that they reproduce IPP's
filaments `coils.w7x_v001` to 1e-13 m; and `input.W7-X_standard_configuration`, the input of
VMEC that the repository of SIMSOPT has among its tests. Its header says that its boundary is
that of a free-boundary equilibrium of IPP's database of W7-X in the standard configuration,
without pressure and without current. It also holds the coefficients of a magnetic axis,
`RAXIS_CC` and `ZAXIS_CS`, to as many digits. That they are those of the same equilibrium, and
not a first guess, is taken from that and not said in the file. `validation/papers.md` lists
both files. Neither is committed, so no test holds this section, as in section 19.

The place in each list of the axis is the order `n`, and the axis has the signs that the series
of the boundary has in VMEC for the poloidal order 0,

    R = Σ RAXIS_CC(n) cos(n Np φ),    Z = -Σ ZAXIS_CS(n) sin(n Np φ).

The first harmonics of the axis and of the centre line of the boundary have the same sign in
the file, -0.308 m and -0.233 m, and the centres of the five coils, at toroidal angles of the
first half of a field period, are above the plane `Z = 0`, as that minus has the axis there.
SIMSOPT has the same numbers in its function for W7-X. It gives the first entry of the second
list, which is zero, to the order 1, and has the sines with a plus: the height of its axis has
no first harmonic. This was read in its source and checked on an artificial curve. Its axis is
not used.

**Case.** The five coils carry the same current, with the images that five field periods give
them, and the planar coils of the machine none, as in the standard configuration. Each has 128
points, with 9 places on a side. The winding pack is 0.18 m wide and 0.15 m across, the sides
for which PROCESS has its preset for 50 coils about W7-X, and is not turned. The boundary has
32 by 16 points. The scales are 1e-4 m, 100 N/m and 1e-4 T, and the currents 1.62 MA, as the
file of SIMSOPT's function has them.

Nothing of `bforge` or of SIMSOPT had been evaluated on these files when this was committed.

| Quantity | Reference | Tolerance | Standing |
|---|---|---|---|
| The magnetic axis: the largest distance of its points, 48 in half a field period since issue 114, from those of the reference at the same toroidal angles | The axis in the input of VMEC | 5 mm, a thousandth of the major radius | Validation. The two centres of the boundary and of the axis in the file are 41 mm apart, so that the centre line would fail |
| The stored energy at 3 T on the axis | 600 MJ, P. Védrine, CERN-2014-005, pp. 559-583, p. 580 (arXiv:1501.07169) | 50 MJ: the number is read as one digit | Validation |
| The current of a coil at 3 T on the axis | 1.745 MA of PROCESS's preset `W7X50` | 1% | Consistency check: Ampère's law gives it from the length of the axis and the number of coils |
| The plant's peak field, with one calibration, at 0.5, 0.7, 1.4 and 1.8 times the width | The coil set | 2% | Validation: the coils of the prototypes had 0.14% and 1.0% |
| Its force per length there | The coil set | 0.05% | Validation: they had 0.011% |
| Its inductance there | The coil set | 0.1% | Validation: they had 0.06% |
| The optimum of the loop for a plant around these coils: each variable | `optimize` with the results of the coils in the plant | 1e-6 of the distance between its limits | Consistency check: section 20.3 says why they agree where the loop settles |

*The 3 T.* `bforge` takes the mean of the strength along the axis (section 20.1), Lion et al.
print the mean of the toroidal field, and Védrine says "on the axis" alone. The two means are
reported side by side. The energy goes as the square of the field, so that 50 MJ are 4% of the
field: a miss of that size would say as much of the definition as of the inductance.

*The preset* is of a coil set that Lion et al. made with FOCUS for an equilibrium like that of
W7-X (their section 4.3), and not of the coils of the machine. Only the current, which the axis
alone decides, is compared with it. The peak field, the force per length, the inductance, the
two radii of the coils and the least distances are set beside those of the preset, reported
only. By its inductance and its current the preset stores 628 MJ at 3 T, which was worked out
before the tolerance of the stored energy was written.

*The plant of the last row* is that of section 20.3 with the ratio held at 1.2, a major radius
of 15 to 40 m that starts at 25 m, a width of the winding pack of 0.3 to 1.5 m that starts at
0.6 m, and no limit on the toroidal width. Whether it has a feasible design was not known. The
loop is run first. If it finds none, the limits are changed until it does, this section says
how, and the direct optimum is run after that alone.

**Results.** `validation/w7x_plant.py` prints them. The limits of the plant were not changed.

| Quantity | BForge | Reference | Difference | Tolerance |
|---|---|---|---|---|
| The magnetic axis, the largest distance | | VMEC | 0.46 mm, and 0.21 mm in the mean | 5 mm |
| The stored energy at 3 T | 637.0 MJ | 600 MJ | +37.0 MJ | 50 MJ |
| The current of a coil at 3 T | 1.74536 MA | 1.745 MA | +0.02% | 1% |
| The plant's peak field at 0.5, 0.7, 1.4 and 1.8 times the width | | The coil set | −0.20%, −0.03%, −1.52%, **−2.90%** | 2%: not met |
| Its force per length | | The coil set | **−0.33%, −0.10%, −0.64%, −4.33%** | 0.05%: not met |
| Its inductance | | The coil set | −0.06%, −0.02%, −0.03%, **−0.104%** | 0.1%: not met |
| The optimum of the loop, the largest difference of a variable | | `optimize` with the coils in the plant | 1.6e-11 of the distance between its limits | 1e-6 |

**One calibration carries less far on these coils than on those that were made up.** The
largest force is that at one place of one coil, and the plant follows it there. At the design
it is on the third of the five coils. At 1.4 times the width and beyond it is on the first, and
the plant does not see that: at 1.8 times the width it is 4.3% too low against the largest
force, and 0.35% too low against the force at the place that it follows. Of what is left at
that place, two thirds is a matter of direction: the force of the coil on itself, which alone
changes with the width, is at 128 degrees from the whole force, and the size of a sum of two
vectors is no straight line where each of them is one. A line for each component would leave
0.13%. The peak field, too, is at another place. The largest of several curves lies above the
tangent of any one of them, so that for this reason a plant with one calibration is too low and
never too high. The coils of the prototypes are nearly circular, and the tolerances were taken
from them. At 1.8 times the width, 0.32 m, the winding packs would also overlap: the centre
lines of two neighbouring coils are 0.28 m apart at the closest.

**The range of one calibration**, from more widths of the same script, reported only. At the
ratio of 1.2, over the width that the numbers were taken at, and with the points of this case:

| | Holds | Beyond |
|---|---|---|
| The force per length | Within 0.34% from 0.5 to 1.35 times | 1.7% too low at 1.5 times, 4.3% at 1.8. At 1.351 times the largest force goes from the third coil to the first |
| The peak field | Within 0.20% from 0.5 times to the width itself | 0.31% too low at 1.1 times, 1.5% at 1.4, 2.9% at 1.8. The largest field goes to another place of the same coil at 1.04 times |
| The inductance | Within 0.104% from 0.5 to 1.8 times | Not tried |

At the width that the numbers were taken at, with other ratios of the sides, added in the
review of pull request 10 and reported only:

| Ratio | The peak field | The force per length | The inductance |
|---|---|---|---|
| 0.5 | −5.81% | −2.98% | −0.067% |
| 0.6 | −3.47% | −1.23% | −0.036% |
| 0.8 | −1.41% | −0.04% | −0.009% |
| 1.0 | −0.36% | −0.01% | −0.002% |
| 1.5 | +0.03% | −0.01% | −0.002% |
| 1.8 | −0.01% | −0.02% | −0.005% |
| 2.4 | +0.03% | −0.05% | −0.011% |

Below the ratio of the calibration the cause is that of a larger width. At 0.6 and 0.5 the
largest force is on the first coil. At 1.0 and below the largest field is at another place of
the same coil, as it is at 1.8 and above, where the plant is hardly off for it.

**What the sampling changes.** The peak field is the smooth maximum of the field at the places
that are sampled, with the scale of 1e-4 T, and the numbers of the plant are its derivatives:
those of the largest place, and of any other within a few times that scale of it. The mode
`grids` of the script makes the comparison again with more points on a coil and more places on a
side, and the mode `limit` with the largest field itself, which no grid samples. Both were added
in the review and are reported only. The peak field and, after the comma, the force per length,
and in the last row the peak field alone:

| Points, places | 0.5 times the width | 0.7 times | 1.4 times | 1.8 times | Half the ratio |
|---|---|---|---|---|---|
| 128, 9, this case | −0.20%, −0.33% | −0.03%, −0.10% | −1.52%, −0.64% | −2.90%, −4.33% | −3.47%, −1.23% |
| 128, 17 | −0.64%, −0.33% | −0.24%, −0.10% | −1.40%, −0.64% | −2.59%, −4.33% | −3.24%, −1.23% |
| 256, 17 | −0.46%, −0.37% | −0.13%, −0.10% | −1.27%, −0.64% | −2.50%, −4.32% | −3.17%, −1.23% |
| 256, 33 | −0.46%, −0.37% | −0.13%, −0.10% | −1.27%, −0.64% | −2.51%, −4.32% | −3.21%, −1.23% |
| 512, 17 | −0.46%, −0.43% | −0.14%, −0.10% | −1.27%, −0.71% | −2.57%, −4.32% | −3.20%, −1.28% |
| None: the largest field, on 256 and on 512 points | −0.505% | −0.171% | −1.247% | −2.527% | −3.210% |

The grids of `grids` share places: those of 256 and 512 points hold the points of 128, and 17
and 33 places hold the 9 of this case, so that two of them nearly agree wherever their largest
field is at a place that both have. `limit` starts from each local largest value within 2% of
the largest on 256 points with 17 places, and moves the place along the coil and along the side
of the winding pack to where the field is largest, by L-BFGS-B. It does so at the winding pack
of the calibration, whose value and two derivatives give the plant, and at each of the others.
At the sampled places that it starts from its field is that of the grid to 5e-14, and it prints
the same figures with 256 and with 512 points for the integrals along the coils. On the grid of
this case the form of the plant that it writes out gives the −0.2000% of the plant with the
smooth maximum, and −0.1319% with the largest place alone: there the two largest places at the
calibration, a point apart on the second coil, are 2.37e-4 T apart, and the smooth maximum gives
the lower one 9% of the weight.

Without sampling, the plant is 0.505% too low at 0.5 times the width, and less at 0.6, 0.7, 0.8
and 0.9 times. This case is off from the last row by up to 0.38% of the field, the grid of 128
points with 17 places by up to 0.16%, and those of 256 and 512 points by up to 0.05%. On the
grids the figure at 0.5 times the width is between 0.20% and 0.64%, so that the 0.20% of this
case is no property of the coils. At twice the ratio the difference in the peak field is between
−0.16% and +0.05% from grid to grid, and below 0.001% without sampling. The force per length is
sampled at the points of a coil alone, and its figures in the table move by up to 0.11% of the
force from 128 to 512 points. The differences of the inductance move by 0.001% at the most. None
of the three rows that are not met is met on another of these grids, nor is the peak field
without sampling.

These are the ranges of these coils. On others the largest load moves at other widths. On the
eighteen coils of section 20.2 that have an axis, the largest force stays on its coil between 0.5
and 2 times the width of the optimum, and the largest field goes to another at 1.75 times
(section 20.6).

The loop does not rest on that range, because it takes the numbers again at each design: its
last pass is right at the design where it ends. What a load that moves to another coil does to
it is in section 20.6.

**The loop and its direct counterpart.** The loop ended after 3 passes and 43 s, and `optimize`
with the results of the coils in the plant took 17 minutes, on a machine that had other work.
The solver of issue 114 gives these coils the same field strength to 1e-14. Both runs were
repeated on 2026-12-23, with that solver and with the `optimize` of issue 84 (section 13.7). Each
ended at the same values and multipliers as before, to every digit printed of them, and the loop
again after three passes. The largest difference of a variable between the two is still the
1.6e-11 of the table of results.
Four constraints hold the optimum: the plasma beta, the room between the plasma and the coils,
the stress and the wall load.

**The mean of the toroidal field is 4.4% below the mean strength** on this axis, which leaves
its plane by 0.3 m. The residue of the axis is 0.2634, a rotational transform of 0.858. Both are
reported only. The current of the preset is that of the mean strength: with the mean of
the toroidal field at 3 T the current would be 1.826 MA. The stored energy would then be 697
MJ, outside the tolerance.

**Beside the preset `W7X50`**, at 3 T and reported only:

| Quantity | BForge | Preset |
|---|---|---|
| Major and minor radius of the plasma | 5.512 m, 0.513 m | 5.5 m, 0.49 m |
| Area of the plasma surface | 136.7 m² | 128.3 m² |
| Major and minor radius of the coils | 5.610 m, 1.181 m | 5.62 m, 1.18 m |
| Inductance | 418.2 µH | 412.4 µH |
| Peak field | 6.24 T | 6.3 T |
| Largest force per length | 4.18 MN/m | 6.75 MN/m: 250 MN/m³ times 0.18 m by 0.15 m |
| Least distance from the plasma to a coil | 0.395 m | 0.39 m |
| Its slope with the minor radius | −0.16 | −1.0, which PROCESS marks as approximate |
| Least bend radius of a coil | 0.396 m | 0.39 m |

The two radii of the coils, which Lion et al. call averages without saying of what, agree with
the means over the length that section 20.1 chose to 0.2%.

**The slope of the distance to the plasma is not resolved on these coils.** Several places of
the boundary are about as close to a coil, and the slope is that of the closest of the points.
On 32 by 16, 64 by 33 and 128 by 65 points the distance is 0.3949, 0.3941 and 0.3933 m and the slope -0.16, -0.14
and -0.32. It enters the plant only where the minor radius does not follow the major radius, and
the plant of this section has it follow. A design that varies the two apart is to take the
slope for what it is: the change at one place, for a small change of the minor radius.

### 20.5 The gap between neighbouring winding packs at every optimum of the loop

Nothing in the plant kept the winding packs of two coils apart when pull request 10 was made:
`coil_coil_gap` of section 21 came with issue 104. The maintainer asked, at the
approval of the plan, that this pull request report the gap that `stellarator_coils` gives,
`coil_coil_clearance`, at every optimum of the loop, so as to know whether the missing limit
affects a result here. It is that of the coil set with the winding pack of the design, at the
size of the design. The insulation and the case of two coils take up twice the sum of
`winding_pack_insulation_thickness` and `coil_case_thickness` of it, 0.156 m for the two
plants. The missing limit affects a result where the gap is below that, and in section 20.1's
loops, which have neither, where it is below zero.

**Results.** `validation/w7x_plant.py` prints them, with its modes `optima` and `loop`.

| Optimum | Width of the winding pack | Gap | Insulation and case of two coils |
|---|---|---|---|
| Two loops, the least width | 0.043 m | 1.571 m | None |
| Two loops, the free optimum | 0.069 m | 1.554 m | None |
| The plant around the eighteen coils | 0.647 m | 1.033 m | 0.156 m |
| The plant around the coils of W7-X | 0.575 m | 0.6595 m | 0.156 m |

The gap is above what the insulation and the case take at every optimum, so the limit that the
plant did not have then affects none of these results.

The first three rows are those of the pieces and the lines of section 12.8, taken on
2026-12-23. The two loops have the gaps that they had. The eighteen coils had 1.044 m: their
nearest places lie between two of the 64 cross-sections of a coil, where the places alone were
1.2 cm too far. `validation/clearance_lines.py finer` prints that gap with 64, 128 and 256
points on a coil: 1.0327, 1.0330 and 1.0323 m with the pieces that turn, of 2026-12-24, and
1.0325, 1.0330 and 1.0323 m with those of the day before, where the functions before the
change give 1.0445, 1.0330 and 1.0323 m. The row of W7-X was taken on 2026-12-24 with the
pieces that turn, on the maintainer's Mac, because the session that changed the functions had no
`.reference/`: the functions before the change give 0.6471 m there.

### 20.6 Which coil bears the most at every optimum, and the loop where that changes

The maintainer asked for this section on 2026-12-15, after the results of section 20.4 were
known. It is reported only, and no tolerance was fixed for it. The modes `optima`, `loop`,
`grids` and `switch` of `validation/w7x_plant.py` print it.

**At the optima of the loop.** The next coil is the one among those of half a field period
whose largest load comes closest, and the images of a coil bear what it bears. The last column
says at which other width of the winding pack, as a factor of the one at the optimum and
between 0.5 and 2, another coil leads, or another place of the same coil. The coils are counted
from one.

| Optimum | Load | Coil | Next coil | Changes at |
|---|---|---|---|---|
| Two loops, both optima | Force and field | The one given | None: its image bears the same | Nowhere |
| The plant around the eighteen coils | Force | 2 of 3 | 3, 2.33% lower | Nowhere |
| | Field | 2 of 3 | 3, 0.45% lower | Coil 3 from 1.75 times |
| The plant around the coils of W7-X | Force | 3 of 5 | 4, 1.56% lower | Coil 1 from 2.00 times |
| | Field | 2 of 5 | 3, 0.32% lower | No other coil. Another place of coil 2 below 0.98 and from 1.54 times |

No optimum is near a width at which another coil takes over. The closest coil by its load is
the one in the last row, 0.32% below in the peak field, and it does not take over at any width
tried. One optimum is near a change of place: at 0.98 times the width of the W7-X optimum the
largest field goes to another place of the same coil. The loop settled there, in three passes.
That says little, because the peak field does not hold that optimum: the stress does, through
the force. On the grids of section 20.4 with 256 points and more the same coils lead at the
optimum of W7-X, with the next coil 1.32% lower in the force and 0.30% to 0.32% in the field.
From 0.5 to 1.95 times the width no other coil leads at any of the widths tried, and the
largest field goes to the other place between 0.90 and 0.98 times the width.

**At a change of coil.** Since none of those optima tests the loop at such a width, two
problems were made whose optimum is at one. On the coils of W7-X, at their own size and with
the ratio of 1.2, the largest force goes from coil 3 to coil 1 at a width of 0.2432 m. Below it
the force falls as the width to the power -0.080, and above it grows to the power 0.070.

- *Held by a constraint.* The least width at which the stress is at most what it is there. From
  0.10, 0.18 and 0.40 m the loop settles after four passes, within 3e-8 of that width.
- *A least value made by the change itself.* The sum of the width and the stress, weighted so
  that it falls towards that width from both sides. The loop does not settle. Each pass takes
  the slope of the coil that leads where it stands and goes past the width to the side where
  the other leads, and the designs end up going back and forth between 3.9% below it and 3.6%
  above it. After ten passes the loop says that it has not converged.

So the loop settles where a constraint holds the design at a change of coil, and not where the
design is best because of the change. A plant limited by the stress or by the critical current
is of the first kind. In the second case the result is to be read as not converged, as it says.
`optimize` with the coils themselves in the problem finds that least value, within 2e-7 of the
width of the change, and the two designs of the loop are 0.23% and 0.19% above it. Making the
loop find it is issue 105 (<https://github.com/SoldierSacha/BForge/issues/105>), with these two
problems as its test cases.

### 20.7 From circles to coils with a magnetic axis

`optimize` cannot start from coils without an axis where a constraint takes the field strength:
the strength is `nan` there, and the result is the start, not converged. Circles in planes
through the `z` axis with their centres at the height zero are the usual start, and have none:
each is its own mirror image in the plane `Z = 0`, and so is the set. This section goes from them
to coils with an axis and a given field strength, by two calls of `optimize`.

**Case.** The boundary of Landreman and Paul of section 14.2 on 16 by 16 points, with two field
periods, and the starting circles of section 19.2: four in half a field period, of radius 0.6 m
about the circle `R = 1.1 m`, with 100 kA each. They have 64 points and 3 places on a side, and are
of the order 2, so that 60 coefficients are free. Each may change by 0.3 m over its order either
way. The currents are between 50 and 150 kA, the first of them held at 100 kA. The length of
the coils is at most 18 m, their bend radius at least 0.1 m, the distance between two of them
at least 0.08 m, and the variance of the speed at most 0.01, with a smoothing length of 1 mm.

- *The first call* minimizes the relative squared flux alone, in ten iterations. That is too few
  for it to converge. It is to end on coils whose residue is between 0 and 1.
- *The second call* starts from those coils and minimizes the same flux with the field strength
  held by `equal_to` at 1.1 times what they have. All four currents are free, between 50 and
  200 kA, and start at 1.1 times their values. It is to converge, on coils with an axis.

A constraint on `closed_line_residue` in the place of the first call has nothing to go by. Both
`q` and `r` of section 20.1 are zero for these circles, and so are the first derivatives of the
residue. About the boundary of this case the residue itself is `nan`: between these circles every
line closes, the one from the start of the centre line is nearly a circle, and the centre line
leaves it by more than the minor radius. Where there is an axis, such a constraint keeps it only
with both ends. With a lower bound alone a search can converge on a hyperbolic line whose residue
is above 1, which the review of issue 114 found.

`validation/axis_from_circles.py` makes the two calls, and the one that cannot start. Prototypes
had made the two before this was written: the first ended with a rotational transform of 0.363 on
the axis, and the second converged after 51 iterations.

**Results.** `validation/axis_from_circles.py` prints them.

| Call | Ends | Relative squared flux | Residue | Transform on the axis | Field strength |
|---|---|---|---|---|---|
| From the circles, with a field strength of 0.25 T asked for at once | At the circles, not converged: "a quantity or one of its derivatives is not finite" | 0.242 m² | `nan` | | `nan` |
| From the circles, the flux alone | After its ten iterations, not converged | 2.06e-3 m² | 0.292 | 0.363 | 0.3086 T |
| From there, with 0.3395 T | Converged after 97 iterations, a local minimum by its second-order conditions | 4.69e-4 m² | 0.371 | 0.417 | 0.3395 T |

The three took 41, 28 and 36 s, with a footprint of 3.1 GB. Ten iterations are no rule. What
counts is that the coils have an axis then, which `closed_line_residue` tells.

### 20.8 The axis on coil sets drawn at random

Is every line that the strength is taken along an axis, and how often is an axis missed? This
section draws coil sets, asks the solver, and has SciPy follow the field lines of each set. Its
case and its tolerances were committed, in `76a446c`, before the script was run on them.

**Case.** 800 sets, those of the seeds 114000 to 114799, with a major radius of 1 m. The seed
takes one of eight pairs in turn: 3 or 5 coils in half of one field period, 2 or 3 in half of one
of two, and 1 or 2 in half of one of three and of five. The coils are circles of one radius,
drawn between 0.25 and 0.5 m. Their centres wind about the circle `R = 1 m` once in each field
period, by up to 0.05 m, and the centre line of the boundary winds with them. With `ψ` the
toroidal angle times the number of field periods, the harmonics `L cos ψ sin 2t + L sin ψ cos 2t`
along the toroidal direction, with `L` between -0.12 and 0.12 m, give the coils of the tests their
transform. Every second harmonic is changed by a normal deviate of 0.01 m in each direction, and
each current is between 80 and 120 kA. The minor radius of the boundary is 0.4 times the radius
of the coils. All draws are uniform but the normal ones.

The script follows 41 lines of each set through half a field period, by 200 Runge-Kutta steps,
from places evenly spaced over one minor radius to each side of the centre line. Where the
height at the end changes sign from one line to the next, SciPy finds the closed line between
them, its largest distance from the centre line and its residue, from the map of a whole field
period. For a set with a finite strength SciPy also looks for a closed line within 0.1 mm of the
solver's. The field is a sum of Biot and Savart that takes nothing from `bforge`. A line that
comes within 0.03 m of a coil is given up, and two closed lines between the same two starts are
not seen.

| What | Expected | Tolerance |
|---|---|---|
| Sets with a finite strength whose closed line is no axis by SciPy, or is further from the centre line than the minor radius | None | None |
| The residue of the sets with a finite strength | SciPy's | 1e-6 |
| Their strength | The mean of the strength along SciPy's line | 1e-6 of it |
| The derivative of the strength along one change of the coils, drawn at random | The difference of the strength over 1e-5 m to each side | 1% |

Reported only: how many sets have an axis that the solver does not find, with the closed line
that is nearest to the centre line in each; how many finite strengths a minor radius of 1 m in the
place of the drawn one gives, and how far away their axes are; and how many of the axes are
found from a centre line that is moved by 0.01, 0.02 and 0.05 m.

**What was known beforehand.** While the plan of issue 114 was made, scans of coil sets of other
families judged three prototypes in turn. The rules of section 20.1 on the distance and on the
points came from them. The last prototype gave no finite strength without an axis on those sets,
and missed some of their axes. These scans are not in the repository, so no count of theirs is
given. The script of this section was tried on the seeds 0 to 47 while the ranges above were
chosen: it found 12 axes, all that SciPy found, and none that was wrong. No set of the seeds above
had been drawn.

**Results.** `validation/axis_scan.py` prints them. Every tolerance is met.

| What | Result | Tolerance |
|---|---|---|
| Sets with a finite strength | 229 of the 800. SciPy's closed line is an axis within the minor radius in each | None without |
| The residue, the largest difference | 3.0e-12 | 1e-6 |
| The strength | 3.4e-10 of it | 1e-6 |
| The derivative of the strength | 6.6e-6 of it | 1% |

Of the 571 sets with a strength of `nan`, 288 have no closed line within the minor radius and 282
have closed lines of which none is an axis. One has an axis that the solver misses, that of the
seed 114316. Its residue is 4.8e-5, a transform of 0.007, and the search goes the other way, to a
hyperbolic line beyond the minor radius. In all 230 sets with an axis the axis is the closed line
nearest to the centre line. This family is a mild one. On coils shaped more strongly the search
misses more axes, as the scans before and the review of issue 114 found: where a hyperbolic line is
nearer to the centre line, where the axis passes close to a coil, and where it is far from the
centre line for the minor radius.

With a minor radius of 1 m in the place of the drawn one 319 sets have a finite strength. In 90 of
them the axis is beyond the minor radius that was drawn, up to 0.83 m from the centre line: the
limit on the distance is what keeps these from passing for the axis of the plasma.

| Centre line moved by | Axis found, of the 229 sets from four directions each |
|---|---|
| 0.01 m | 891 of 916 |
| 0.02 m | 877 of 916 |
| 0.05 m | 750 of 916 |

The minor radii are 0.1 to 0.2 m, so that a centre line 0.05 m away can put the axis beyond them.

## 21. The gap between neighbouring coils: PROCESS on `helias_5b`, closed forms, a coil set, and Wendelstein 7-X at four times its size

The plant gains `coil_coil_gap`, the smallest gap between two coils with their insulation and
their cases, so that a design can keep neighbouring coils apart (issue 104,
<https://github.com/SoldierSacha/BForge/issues/104>). This section holds the plan of that issue,
which the maintainer approved on 2026-12-22 with five changes. Its cases and tolerances were
written before the functions and their tests, and committed, as `a48779f`, before any of them was
run on a case of it and before PROCESS was run for it. While the checks of that commit ran, the
functions were tried on the eight coils of the example of `coil_set_reference`, which are in no
case here. Section 21.4 is about the coils of Wendelstein 7-X, and waited for the pull request of
issues 112 and 115, which changed `coil_coil_clearance`: a winding pack stood as straight boxes
before it, and stands as pieces that turn with it, with the lines between their places, since
(section 12.8). The results of sections 21.2 and 21.3 were first taken with the boxes. They are
given below as the functions give them since that change, taken on 2026-12-24, with what the
boxes gave where the two differ.

**Which gap.** A coil is taken as a box: its winding pack inside the insulation and the case on
all four sides, `coil_thickness` deep and `coil_toroidal_thickness` wide. The gap is that
between two such boxes. On a coil set it is `coil_coil_clearance` with a winding pack of those
two sides. It is not the distance of the centre lines less the width of a box, which is what
Eq. (57) of J. Lion et al., Nucl. Fusion 61, 126021 (2021), holds: where two coils are turned
against each other, the corner of one box comes closer to the other.

**The form.** With `R` the major radius, `t_r` the radial and `t_t` the toroidal thickness of a
coil, and a hat on the reference size,

    g = (R / R̂) a + σ_r t_r + σ_t t_t.

The three numbers are `reference_coil_coil_distance`, `coil_coil_gap_radial_slope` and
`coil_coil_gap_toroidal_slope`. Eq. (57) is the form with `a = d_min`, `σ_r = 0` and `σ_t =
-1`. From a coil set `coil_set_reference` takes the gap `ĝ` of the boxes of a design, brought
to the size of the coils, and its derivatives with respect to their two sides `t̂_r` and
`t̂_t`: the two slopes, and `a = ĝ - σ_r t̂_r - σ_t t̂_t`, the distance that the line gives
for coils without thickness. The plant then has the gap of those coils and its first
derivatives at that design. Only Eq. (57) is published. The line with two slopes is a
first-order expansion of the gap of a coil set, and a choice of this model.

**What was known beforehand.**

- The comment of 2026-12-22 on issue 104 and the scratch script behind it, which is not in the
  repository. On the coils of W7-X at a major radius of 22 m it gave the gap between the boxes of
  36 winding packs by a sampling of its own, and `coil_coil_clearance` for five of them, which
  was within 1.1 cm of the sampling. The boxes came 13 to 21 cm closer than Eq. (57) says.
- Arithmetic on that table, done for the plan: a plane through the pack of 0.5 m by 0.676 m
  has slopes of about -0.37 and -0.88, is within 0.8 cm of the table for the packs within
  0.05 m, and within 3.3 cm over the whole table.
- The maintainer's own runs, given with the approval: `jax.jacfwd` of the clearance of those
  boxes gives slopes of -0.54 and -0.83 with 160 points on a coil, -0.44 and -0.88 with 200,
  -0.47 and -0.83 with 480, and -0.36 and -0.92 with 640. With them the line misses the table
  by up to 5.4 cm at 160 points and 4.8 cm at 480. That is why the whole table has no tolerance
  below.
- The three numbers of section 21.1, which follow from numbers that
  `tests/test_plant_validation.py` holds and from the source of PROCESS.
- The example of `winding_pack_set_coil_clearance`, two coaxial loops whose gap is their
  distance less a side.

Nothing of the functions of this section had been run, and the closed forms of section 21.2
had been evaluated by arithmetic alone.

### 21.1 PROCESS on `helias_5b`: the validation of the arithmetic

**Reference.** PROCESS at the commit of section 1, on the same input.
`validation/process_coil_spacing.py` runs it and prints three numbers of its output: the
toroidal thickness of a coil, `(dx_tf_inboard_out_toroidal)`, its "Minimum coil distance",
`(toroidalgap)`, and its "Minimal left gap between coils", `(coilcoilgap)`.

**Method.** The plant is given the inputs of section 1, a `reference_coil_coil_distance` of
0.84 m, which is `dmin` of the preset "Helias 5b", a radial slope of 0 and a toroidal slope of
-1.

| Quantity | PROCESS | Tolerance |
|---|---|---|
| `coil_toroidal_thickness` | `(dx_tf_inboard_out_toroidal)` | 1e-9 |
| `coil_coil_gap` | `(coilcoilgap)` | 1e-9 |
| Their sum | `(toroidalgap)` | 1e-9 |

**What the comparison puts at risk.** PROCESS takes the toroidal thickness as the toroidal side
of the winding pack plus twice the case and twice the insulation
(`calculate_coil_toroidal_thickness` in `process/models/stellarator/coils/calculate.py`), the
distance as `dmin` times the ratio of the difference of the two radii of the coils to that of
the preset, and the left gap as the one less the other (`calculate_coil_coil_toroidal_gap`).
Both radii follow the major radius of the plasma where `f_st_coil_aspect` is 1, its default,
which the input does not change. With the 0.5160829464692 m of the winding pack that the tests hold, its ratio
of 1.2, a case of 0.06 m, an insulation of 0.018 m and major radii of 22.0 m and 22.2 m, the
three numbers are 0.586069 m, 0.832432 m and 0.246363 m. They were worked out before PROCESS
was run for this section. So the comparison is of the arithmetic, and what it puts at risk is
this reading of the source. PROCESS prints the gap of `helias_5b` and does not hold it: its
constraint 82 is not among those of the input.

**Results.** Every tolerance is met, and `tests/test_plant_validation.py` asserts each row.
`validation/process_coil_spacing.py` printed the numbers of PROCESS, which are the three that were
worked out beforehand.

| Quantity | PROCESS | Tolerance |
|---|---|---|
| `coil_toroidal_thickness` | 0.586069122058 m | 1e-9: met |
| `coil_coil_gap` | 0.246363310375 m | 1e-9: met |
| Their sum | 0.832432432432 m | 1e-9: met |

### 21.2 Closed forms

**Cases.**

- *Two coaxial loops, face to face.* Those of the tests of section 20.1: radius 1 m, 1.6 m
  apart, with 64 points and 3 places on a side, a smoothing length of 1e-4 m, and winding packs
  of 0.06 m along the radius by 0.04 m along the axis. With a case of 0.010 m and an insulation
  of 0.002 m a box is 0.084 m by 0.064 m, for a design with the major radius of the boundary,
  1 m. The faces are parallel, so that the gap is 1.6 m less the side along the axis, 1.536 m,
  and Eq. (57) is exact: slopes of 0 and -1.
- *Four coaxial loops, corner to corner.* One field period, with two coils in half of it: the
  circle of radius 1 m at a height of 1.0 m and that of radius 1.5 m at a height of 1.6 m,
  about the `z` axis, with 64 points, 3 places on a side and a smoothing length of 1e-8 m.
  Their images are at the heights -1.0 m and -1.6 m. A winding pack of 0.08 m along the
  radius by 0.28 m along the axis, a case of 0.008 m and an insulation of 0.002 m give boxes
  of 0.1 m by 0.3 m. The two coils are 0.5 m apart along the radius and 0.6 m along the axis,
  and the nearest corners of their boxes 0.4 m and 0.3 m: a gap of 0.5 m, with the slopes
  -0.4 / 0.5 and -0.3 / 0.5. The places of a box include its corners, and the points of the
  two circles are at the same angles about the axis, so that the sampled gap is this one.
- *The loop on those four loops.* The widest winding pack whose gap is at least 0.25 m, with a
  toroidal side 1.5 times the radial one and neither case nor insulation: the width varies
  between 0.05 m and 0.4 m from a start of 0.1 m, the major radius is 1 m, and the assembly
  has the plant's `coil_thickness`, `coil_toroidal_thickness` and `coil_coil_gap`. In closed
  form the gap is `hypot(0.5 m - w, 0.6 m - 1.5 w)`, which is 0.25 m at a width of 0.3 m.

| Quantity | Expected | Tolerance | What is left |
|---|---|---|---|
| The two slopes, two loops | 0 and -1 | 1e-8 | Rounding |
| `coil_coil_gap` of the plant with the three numbers, two loops | 1.536 m | At most 1.1e-3 m below, and not above | The offset `ℓ ln K` of the smooth minimum: every place of the two faces is as close |
| `coil_coil_gap` of the plant with the three numbers, four loops | 0.5 m | 1e-6 | The same offset, 1.3e-7 m at the most |
| The two slopes, four loops | -0.8 and -0.6 | 1e-6 | The other places, with no weight |
| The widest winding pack, four loops | 0.3 m | 1e-6 | The same |

Sides that were exchanged, or half a side in the place of a side, fail the rows of the four
loops.

**Results.** One of the five rows is met, the second, and `tests/test_fidelity.py` asserts it.
The first was not met from the start. The three of the four loops were met with the boxes that
stood for a winding pack, and are not since the pull request of issues 112 and 115, pull
request 127 (<https://github.com/SoldierSacha/BForge/pull/127>). What the tests assert in the
place of those four rows is said below.

| Quantity | Result | Tolerance |
|---|---|---|
| The two slopes, two loops | -3.2e-7 and -1 + 4.4e-7 | 1e-8: not met |
| `coil_coil_gap` of the plant, two loops | 1.535423 m, 5.8e-4 m below 1.536 m | At most 1.1e-3 m below, and not above: met |
| `coil_coil_gap` of the plant, four loops | 0.497593 m, 2.4e-3 m below 0.5 m | 1e-6: not met since pull request 127 |
| The two slopes, four loops | -0.797816 and -0.602902 | 1e-6: not met since pull request 127 |
| The widest winding pack, four loops | 0.298590 m, 1.4e-3 m below 0.3 m | 1e-6: not met since pull request 127 |

**The two loops: the cause of the miss is the estimate behind the tolerance, not the function.**
The tolerance took the places of the two faces for the only ones with a weight. A winding pack stands as
straight pieces, one about each point of the coil, and a place of a face is beyond the end of the
pieces beside the nearest one, by 0.047 m to 0.051 m along their tangent. With the 1.536 m across,
those pieces are 7.2e-4 m to 8.5e-4 m further from the place than the nearest piece. At the
smoothing length of these loops, 1e-4 m, they keep 2e-4 to 7e-4 of the weight of the nearest, and
their gaps change with the sides of a box where the nearest gap does not.
`validation/w7x_plant.py slopes` prints the slopes at three smoothing lengths:

| Smoothing length | Radial slope | Toroidal slope plus one |
|---|---|---|
| 1e-4 m | -3.157e-7 | +4.446e-7 |
| 3e-5 m | -2.2e-14 | +1.5e-14 |
| 1e-5 m | Rounding | Rounding |

With the boxes that stood for a winding pack before the pull request of issues 112 and 115 the
slopes at 1e-4 m were -4.089e-6 and +1.000e-6, and the record of this row was first made with
them.

The test asserts 1e-8 at a smoothing length of 1e-5 m, and 1e-5 at that of the loops. Both were
set after the result was known, and the tolerance of the plan stays recorded as not met. What
the row shows: the slopes of a coil set are those of the smooth minimum, with every sampled gap
within a few smoothing lengths of the smallest in them, and not those of the smallest gap alone.

**The four loops: the pieces and the lines stand off a bent winding pack.** The case took the
sampled gap for that of two rings, because the places of a box include its corners. That held
for the straight boxes. Since pull request 127 a winding pack stands as straight pieces that end
in the planes midway between the points of its coil, and as the straight lines between the same
places of neighbouring cross-sections (section 12.8). The outer face of a piece of the inner
loop is a plane, `1 m + t_r / 2` from the axis at its point, with `t_r` and `t_t` the sides of
a box along the radius and along the axis. Half a step `x = π / N` about the axis from that
point, where two pieces meet in an edge, the face is `(1 m + t_r / 2) sec x` from the axis:
beyond the ring. The line between two inner corners of the outer loop is a chord, whose middle
is `(1.5 m - t_r / 2) cos x` from the axis: inside the ring. The two are nearest there, and the
sampled gap is

    g = hypot((1.5 m - t_r / 2) cos x - (1 m + t_r / 2) sec x, 0.6 m - t_t).

With 64 points and the box of 0.1 m by 0.3 m the edge is 1.3 mm beyond the ring and the chord
1.7 mm inside it. The gap is 0.497593 m, with the slopes -0.797816 and -0.602902, and in the
case of the loop it is 0.25 m at a width of 0.298590 m. So the gap comes out 2.4e-3 m too small
with 64 points, which is the safe side: rings that it holds apart are further apart than it
says. To the second order in `x` it is too small by 1 m times `x^2`, a fourth with twice the
points:

| Points on a loop | Closed form of what is sampled | Below the 0.5 m of two rings |
|---|---|---|
| 32 | 0.490403 m | 9.6e-3 m |
| 64 | 0.497593 m | 2.4e-3 m |
| 128 | 0.499398 m | 6.0e-4 m |
| 256 | 0.499849 m | 1.5e-4 m |

`tests/test_fidelity.py` asserts this closed form within 1e-6: the gap, both slopes and the
widest winding pack with 64 points, and the gap with 128 points, so that the tests show the miss
falling by four. Sides that were exchanged, or half a side in the place of a side, still fail
them. These expected values were set after the result was known, as those of the two loops
were, and the three rows of the plan stay recorded as not met. The maintainer's own runs on a
trial merge, with the closed form derived again by hand, have it within 7e-8 m of the function
in the gap, and at the function's two slopes to rounding, with 32, 64, 128 and 256 points.

### 21.3 The plant against a coil set

**Cases.** The eighteen coils of section 20.2, with the design of that section and a case of
0.06 m and an insulation of 0.018 m, so that a box is 0.956 m by 0.771 m.

- *At the design*, the coils that have a magnetic axis, written out at the size of the design
  as in section 20.2: `coil_coil_clearance` with a winding pack of the two sides of a box.
- *At other winding packs*, the coils without an axis, as in section 20.2: at 0.5, 0.7, 1.4
  and 1.8 times the width, and at ratios of 0.5, 0.8, 2 and 3, with the same case and
  insulation and the three numbers of the design.

| Quantity | Tolerance | Why |
|---|---|---|
| `coil_coil_gap` of the plant at the design | 1e-10 | Exact but for rounding |
| Its derivatives with respect to the major radius, the width and the ratio of the winding pack, the thickness of the case and that of the insulation, over the value over the variable | 1e-10 | The same |
| `coil_coil_gap` at the eight other winding packs | 2 cm | Fixed without a run. The gap of two boxes that keep their nearest corner and face is a straight line in the sides. A miss is reported |

The derivative of `coil_coil_clearance` with respect to the smoothing length was `nan` by JAX
when the case was written (issue 112). The smoothing length follows the size of the coils, so
that the derivative with respect to the major radius has a term of it. The test took that term
from differences in the smoothing length until the pull request of issues 112 and 115 gave the
derivative, and takes the whole derivative from JAX since.

**Results.** Every tolerance is met, and `tests/test_fidelity.py` asserts each row.
`validation/w7x_plant.py packs` prints the gap at the design and at the eight other winding
packs, for both sets of eighteen coils. Its figures are measured, and none of them is a
tolerance:

| Eighteen coils | Gap at the design | The plant less the coils at the eight other winding packs |
|---|---|---|
| Without an axis | 1.798 m | Between -2.0e-3 m and 0 |
| With an axis | 0.939 m | Between -1.9e-3 m and 0 |

At each of the sixteen winding packs the plant is below the coils, so that its limit is the
stricter one. The 2 cm of the plan are for the coils without an axis. On both sets the largest
difference is at the ratio of 0.5, where the boxes are 1.76 m wide: 2.0 mm on the coils without
an axis, which are 0.85 m apart there, and 1.9 mm on those with an axis, whose boxes overlap
there by 1.6 mm. With the boxes that stood for a winding pack before the pull request of issues
112 and 115 the coils with an axis were 0.951 m apart at the design and 3 cm at that ratio, where
the plant was 1.65 cm below them. The coils without an axis were 1.798 m apart at the design
with the boxes too, and the plant up to 2.1 mm below them. The maintainer's own run on a trial
merge set the coils with an axis against winding packs swept along the coils: 0.9404 m at the
design, where the function gives 0.9389 m, and an overlap of 1.7 mm at the ratio of 0.5, where it
gives 1.6 mm. By that run the figures of the pieces are the right ones, and the 3 cm were the
error of the boxes.

### 21.4 Wendelstein 7-X at four times its size

The peak field of the notebook comes from these coils (issue 120,
<https://github.com/SoldierSacha/BForge/issues/120>), and the gap from the same ones:
[`validation-notebook-numbers-of-the-coils`](#validation-notebook-numbers-of-the-coils) has the numbers that
it takes, at other winding packs than the one of this section. The coil
files are those of section 20.4 and are not committed, so that no test holds this section.
`validation/w7x_coil_spacing.py` prints it. The results below are of 2026-12-24, with the
pieces and the lines that `coil_coil_clearance` takes since the pull request of issues 112 and
115, which this section waited for. Before that, on 2026-12-23 and after the tolerances were
committed, the maintainer ran the script on the files of W7-X at `f77df49`, on Linux, with the
boxes that the function took then. The three tolerances held: at most 1.6e-14 at the design on
each of the three grids, at most 1.02 cm over the eight packs next to it, and at most 1.08 cm
over the five packs of the sampling. The finest grid took 4.5 GiB, and the table was stopped
there after 14 of its 36 packs. With the first version of that pull request, pull request 127,
whose pieces kept the frame of their cross-section along their whole length, the maintainer
found a tolerance of this section missed, with 2.03 cm where 1.5 cm is allowed (section 12.8).

**Case.** The five modular coils of section 20.4 with their images, their winding packs not
turned, for a design with a major radius of 22 m: four times the size of the machine, less
0.2%. All lengths are at that size. The winding pack is 0.5 m deep and 0.676 m wide, as in issue
120, with a case of 0.06 m and an insulation of 0.018 m, so that a box is 0.656 m by 0.832 m.
The coils have 128 points and 9 places on a side, as in section 20.4, then 200 and 11, then 480
and 15: no grid holds the points of another. The smoothing length is 1e-4 m at the size of the
machine.

The sampling of the third row stands a winding pack as straight boxes, one about each of its
points of a coil, eight times as many as the first grid has, and takes the gaps from more places.
The boxes are those that stood for a winding pack in `winding_pack_set_coil_clearance` when the
case was written. Since the pull request of issues 112 and 115 that function takes pieces that
turn with the winding pack, and the lines between their places (section 12.8), so the row sets
the pieces and the lines of the first grid against boxes on a finer one. It does not set either
against the winding pack itself, which section 12.3 does for the pieces.

| Quantity | Reference | Tolerance | Standing |
|---|---|---|---|
| `coil_coil_gap` of the plant at the design, on each grid | `coil_coil_clearance` of the boxes on that grid | 1e-10 | Consistency check: exact but for rounding |
| The same at the eight packs whose depth and width are those of the design or 0.05 m from them, with the three numbers of the design, on the first grid | The same | 1.5 cm | Consistency check: the plane through the scratch table was within 0.8 cm |
| `coil_coil_clearance` of the boxes of five packs on the first grid: 0.35 m, 0.5 m and 0.6 m deep by 0.676 m, 0.35 m by 0.54 m and 0.6 m by 0.47 m | A sampling of the surfaces in NumPy that takes nothing from `bforge`, on 1024 points and 21 places | 1.5 cm | Consistency check: 1.1 cm was seen |

Reported only, without a tolerance:

- the three numbers on each of the three grids;
- the plant with the three numbers of each grid against `coil_coil_clearance` on that grid and
  against the sampling, over the 36 packs of the scratch table: depths of 0.35 m to 0.60 m in
  steps of 0.05 m, by widths of 0.50, 0.55, 0.60, 0.65, 0.676 and 0.75 m;
- what Eq. (57) gives for those packs, with the distance of the centre lines;
- `coil_coil_clearance` of the bare winding packs less 0.156 m, beside that of the boxes;
- the gap of the design with every winding pack turned by -45, -30, -15, 15, 30 and 45 degrees.

**Results.** Every tolerance is met. The modes `gaps`, `table` and `turned` of the script printed
them, each run once.

| Quantity | Result | Tolerance |
|---|---|---|
| `coil_coil_gap` of the plant at the design, on each grid | 1.9e-14, 2.5e-14 and 2.2e-14 of the clearance from it | 1e-10: met |
| The same at the eight packs next to the design, on the first grid | Below the coils at each, by 0.03 cm to 0.97 cm | 1.5 cm: met |
| `coil_coil_clearance` of the boxes of five packs on the first grid, against the sampling | From 0.04 cm below it to 0.66 cm above | 1.5 cm: met |

Reported only. The centre lines are 1.1146 m apart on the 1024 points of the sampling, and
Eq. (57) gives that less the toroidal side of a box.

| Grid | Reference distance at the size of the design | Radial slope | Toroidal slope | Gap of the boxes of the design | The plant less `coil_coil_clearance`, 36 packs | The plant less the sampling, 36 packs |
|---|---|---|---|---|---|---|
| 128 points, 9 places | 1.0735 m | -0.2665 | -0.9557 | 0.1035 m | -1.68 cm to 0.00 cm | -1.65 cm to +0.46 cm |
| 200 points, 11 places | 1.1116 m | -0.3822 | -0.9121 | 0.1020 m | -3.30 cm to +0.70 cm | -2.86 cm to +0.69 cm |
| 480 points, 15 places | 1.0898 m | -0.3168 | -0.9373 | 0.1022 m | -2.11 cm to +0.03 cm | -1.75 cm to +0.24 cm |

- *Eq. (57).* For the design it gives 0.2826 m, where the boxes are 0.1035 m apart. Over the 36
  packs it is 11.9 cm to 20.6 cm above the sampling, and 11.9 cm to 20.2 cm above
  `coil_coil_clearance` on the three grids: the scratch run had 13 to 21 cm.
- *The line with the three numbers of one grid* is within 1.7 cm, 3.3 cm and 2.1 cm of
  `coil_coil_clearance` on that grid over the whole table. On the first and the third grid it
  is above the coils by 0.03 cm at the most, and on the second by up to 0.70 cm. From grid to
  grid the radial slope differs by up to 0.12, the toroidal slope by up to 0.04, as section 21.5
  says, and the gap of the design by 1.5 mm.
- *The bare winding packs* less the 0.156 m of two cases and insulations are 2 cm to 5.5 cm
  further apart than the boxes, at the five packs of the sampling: a case that is taken off the
  clearance of the winding packs promises too much.
- *Winding packs that are turned.* The gap of the design is 0.0996, 0.1739, 0.1873, 0.1035,
  0.0839, 0.0979 and 0.1773 m at -45, -30, -15, 0, 15, 30 and 45 degrees, and the sampling has
  0.1012, 0.1756, 0.1905, 0.1014, 0.0856, 0.1003 and 0.1768 m.
- *The memory.* On the maintainer's Mac `gaps` took 1.7 GB at the most, `turned` 0.9 GB and
  `table` 4.6 GB. No time is recorded: the machine had other work.

### 21.5 What the gap leaves out

- *The winding packs are not turned.* The gap is that of the `winding_pack_rotation` that the
  coils are given, which is zero for those of W7-X here: the sides of a box are along the normal
  and the binormal of the centroid frame. The scratch run of 2026-12-22 had the boxes meet at
  toroidal sides between 0.79 m and 0.96 m for turns between -45 and 45 degrees, with a winding
  pack 0.5 m deep. Section 21.4 prints the gap for such turns.
- *The slopes depend on the sampling.* Where several places of two coils are about as close, a
  grid with other points finds another of them, and its slopes. On the coils of W7-X the
  maintainer's runs gave radial slopes between -0.54 and -0.36 and toroidal slopes between -0.92
  and -0.83 on four numbers of points, with the boxes that the clearance took then. Section 21.4
  gives the three numbers on each of its three grids: radial slopes between -0.38 and -0.27 and
  toroidal slopes between -0.96 and -0.91. The slopes depend on the smoothing length too, as
  section 21.2 found.
- *The slopes jump where the closest place moves* to another part of a coil. A design that the
  gap holds at such a place can keep `optimize_with_corrections` from settling, as a largest
  force that moves to another coil does (section 20.6, issue 105).
- *The pieces.* `coil_coil_clearance` takes a winding pack as straight pieces that turn with
  it, one about each point of a coil, and the straight lines between the places of neighbouring
  cross-sections. They stand for it where its sides are small against the radius of curvature
  of the centre line. At four times the size of W7-X the smallest bend radius is 1.6 m, four
  times the 0.396 m of section 20.4, and a box is 0.66 m by 0.83 m. Sections 12.1 and 12.8 have
  the distances by which the pieces and the lines stand off a winding pack that bends or
  twists, and the other limits of the clearance.
- *One coil set.* The three numbers are those of one coil set at one design. A plant that takes
  other numbers from another coil set, with another major radius, has to bring the reference
  distance to its own `reference_major_radius`: it goes as that radius, and the slopes stay.

(validation-notebook-coils-and-quench-limit)=
## 22. The coils and the quench limit of the notebook: Wendelstein 7-X at four times its size, HSR50a, and the three questions of issue 45

`examples/net_electric_power_sensitivities.ipynb` takes the peak field on its coils and the gap
between them from the coils of Wendelstein 7-X (issue 120,
<https://github.com/SoldierSacha/BForge/issues/120>), holds its designs to the quench limit with
the dump of a published design (issue 45, <https://github.com/SoldierSacha/BForge/issues/45>),
and looks for the smallest plant with 1000 MW of net electric power. This section says where its
numbers come from, what its results rest on, and what the three questions of issue 45 found.

**It is a record and no validation.** Every number in it was seen before the section was written,
and it has no tolerance. The coil files are those of section 20.4 and are not committed, so that
no test can take a number from them, and none holds the six numbers that the notebook has from
them. `tests/test_examples.py` runs the notebook and compares each table of the run with the one
in the committed notebook, which holds what the notebook computes from those numbers. The
notebook asserts that its optima converge, that each of the nine multipliers of its optimum is
unique, and that the multiplier of the fluence limit is the finite difference of two more optima
within 1e-4.
`validation/w7x_coil_spacing.py` prints what the tables below have, with its modes `notebook` and
`finer`. It takes the plant and its problem from the notebook, whose code cells it runs. The
results are of 2026-12-24, and those of `finer` of the night that followed.

**What was known beforehand.**

- Issue 120 and the comment of 2026-12-22 on issue 45, from scratch scripts that are not in the
  repository: the three numbers of the peak field at a winding pack of 0.5 m by 0.676 m, and a
  smallest plant of 21.1 m with a spacing rule that stood in for `coil_coil_gap`.
- Section 21.4: the three numbers of the gap at that winding pack.
- The maintainer's scratch figures of 2026-12-24, taken with the numbers of issue 120 and of
  section 21.4 and given with the task. The smallest plant has a major radius of 21.08 m at
  5.49 T, with a winding pack of 0.356 m by 0.778 m and a peak field of 11.8 T. Sixteen random
  starts end there, and every multiplier is unique. In major radius a centimetre of room is
  worth 10.1 cm, a centimetre of spacing 2.9 cm, 1% of the quench limit 2.0 cm, 1e21 m⁻² of
  fluence 7.7 cm, a megawatt of ignition 0.4 cm and 100 MW of net power 0.6 cm. The plant has
  21.07 m at 500 and at 750 MW, 21.23 m at 1250 MW, 22.47 m at 1500 MW and 24.06 m at 1750 MW.
  At its winding pack the coils themselves have 11.96 T where the plant has 11.82 T, and a gap
  of 1.7 cm where the plant has none.

The maintainer decided on 2026-12-24 what the notebook's problem is, which dump and which rule
for the hot spot it takes, and that the numbers of the coils are taken at the winding pack at
which the problem ends
(`docs/decisions/release-3/2026-12-24-issue-45-smallest-plant-in-the-notebook.md`).

(validation-notebook-numbers-of-the-coils)=
### 22.1 The six numbers, and the winding pack that they are taken at

**What is taken.** The coils are the five modular coils of section 20.4 with their images, on the
first grid of section 21.4, 128 points on a coil and 9 places on a side, with the case of 0.06 m
and the insulation of 0.018 m that the notebook has. `coil_set_reference` is given a design, its
major radius and the two sides of its winding pack, and returns 22 inputs of the plant. The
notebook takes six of them: the three numbers of `peak_coil_field`, and the reference distance
and the two slopes of `coil_coil_gap`. A design with a major radius of 22 m has these coils at
3.991 times their size, the factor of four by which HSR50a is scaled from W7-X
([`validation-notebook-peak-field-beside-published-values`](#validation-notebook-peak-field-beside-published-values)), and one of 21 m has them at
3.81 times.

**The reference point stays that of the preset.** The notebook keeps the major radius of 22.2 m,
the two radii of the coils and the ratio of 1.2 of PROCESS's preset "Helias 5b", and
`coil_set_reference` gives its numbers beside those of the coils themselves. The script brings
them to the preset's. `peak_coil_field` is

    B = μ0 N I / (2π (R_c - a_c)) [a_1 + a_2 (R_c / w) (h(r) / h(r̂))^q],

with the two radii of the coils scaled from the reference point by `R / R̂`. With a prime on the
reference point of the coils, it is the same function of a design where `q` is kept and

    a_1 = a_1' ℓ / ℓ',    a_2 = a_2' (ℓ / ℓ') (ρ' / ρ) (h(r̂) / h(r̂'))^q,
    ℓ = (R̂_c - â_c) / R̂,    ρ = R̂_c / R̂.

`coil_coil_gap` is the same function where the reference distance goes as the reference major
radius and the slopes are kept (section 21.5). Issue 120 says that without this step the field
comes out about 15% too low.

The other numbers of the plant are the preset's, among them the current that a coil needs for a
field strength. The coils of W7-X need 0.5% more: 1.74536 MA at 3 T and 5.512 m (section 20.4),
where the preset has 13.06 MA at 5.6 T and 22.2 m.

**The passes.** The numbers hold at the design that they are taken at, so the script takes them
where the problem of the notebook ends, and solves again. The first pass takes them at a major
radius of 22 m and the winding pack of issue 120, which gives the numbers of issue 120 and of the
first grid of section 21.4, and starts from the HELIAS 5-B point. Each later pass starts from the
optimum before it. "The coils there" are the peak field and the gap of the coils themselves at
the design where the pass ended, brought to its size and its current, with how far the plant is
from the field. The plant's gap is zero at every optimum.

| Pass | Numbers taken at | Peak field: `a_1`, `a_2`, `q` | Gap: distance, radial and toroidal slope | Smallest plant | The coils there | The sides moved by |
|---|---|---|---|---|---|---|
| 0 | 22.0000 m, 0.5000 m by 0.6760 m | 0.610331, 0.0309772, 1.02479 | 1.08323 m, -0.266536, -0.955698 | 21.0795 m, 5.492 T, 0.3556 m by 0.7775 m, 1000.0 MW | 11.9162 T, the plant -0.770%; +1.717 cm | 14.436 cm, 10.155 cm |
| 1 | 21.0795 m, 0.3556 m by 0.7775 m | 0.709431, 0.02741, 0.966409 | 1.09615 m, -0.301826, -0.931103 | 21.0313 m, 5.501 T, 0.3467 m by 0.7963 m, 1000.0 MW | 11.8611 T, the plant -0.002%; +0.303 cm | 0.892 cm, 1.877 cm |
| 2 | 21.0313 m, 0.3467 m by 0.7963 m | 0.711709, 0.0273167, 0.964815 | 1.12363 m, -0.533492, -0.832969 | 21.0191 m, 5.456 T, 0.3377 m by 0.8050 m, 1058.5 MW | 11.7632 T, the plant -0.001%; +0.339 cm | 0.899 cm, 0.865 cm |
| 3 | 21.0191 m, 0.3377 m by 0.8050 m | 0.712551, 0.027277, 0.963956 | 1.1084 m, -0.566558, -0.797447 | 21.0065 m, 5.459 T, 0.3354 m by 0.8101 m, 1058.8 MW | 11.7476 T, the plant -0.000%; +0.000 cm | 0.237 cm, 0.514 cm |
| 4 | 21.0065 m, 0.3354 m by 0.8101 m | 0.713209, 0.0272507, 0.963573 | 1.09133 m, -0.554231, -0.786993 | 21.0065 m, 5.459 T, 0.3354 m by 0.8101 m, 1058.7 MW | 11.7477 T, the plant -0.000%; +0.000 cm | 0.000 cm, 0.000 cm |

The last column is how far the two sides of the winding pack of the optimum are from those
that the numbers were taken at. The maintainer asked for sides that stay within 1 cm, which
pass 2 meets. The script goes on until they stay within 0.1 mm, so that the plant has the peak
field and the gap of the coils at the design that the notebook shows.

- *Pass 0 is the plant of the scratch figures:* 21.08 m at 5.49 T with a winding pack of
  0.356 m by 0.778 m and a peak field of 11.82 T, where the coils have 1.72 cm between them. The
  script has 11.92 T on the coils there, where the scratch figure is 11.96 T.
- *The gap closes in pass 3, two passes after the peak field.* From the numbers of pass 1 to
  those of pass 2 the radial slope of the gap goes from -0.30 to -0.53 and the toroidal one
  from -0.93 to -0.83:
  another place of the coils is the closest for the wider winding pack, and the line through the
  one place is not the gap at the other. Section 21.5 says that the slopes jump where the
  closest place moves.
- *The plant that the passes end at is 7.3 cm smaller than that of pass 0,* with a
  winding pack 2.0 cm shallower and 3.3 cm wider. It also makes 1059 MW where 1000 MW are asked
  for: from pass 2 on the net electric power does not hold the optimum, and the beta
  limit does ([`validation-notebook-smallest-plant`](#validation-notebook-smallest-plant)).
- *The loop of the library ends at the same plant.* `optimize_with_corrections` is given a
  function that takes the six numbers at a design. It starts from the HELIAS 5-B point and takes
  its first numbers at the winding pack of that point, 0.516 m by 0.430 m, where the passes above
  take them at that of issue 120. It ends after five passes, 7.7e-10 m from the last pass above
  in major radius.

**The numbers that the notebook has** are those of the last pass to five digits: 0.71321,
0.027251 and 0.96357 for the peak field, and 1.0913 m, -0.55423 and -0.78699 for the gap. The
largest difference is 2.6e-5 of a number, and the optimum of the notebook has a major radius
8.7e-5 m from that of the last pass.

**Other grids.** The mode `finer` makes the passes on the two finer grids of section 21.4, whose
points are not those of the first.

| Grid | Passes | Smallest plant | Peak field of the coils there | Peak field: `a_1`, `a_2`, `q` | Gap: distance, radial and toroidal slope | Saved per percentage point of beta, cm of room, 1e21 m⁻² of fluence, 1% of the quench limit and cm of gap |
|---|---|---|---|---|---|---|
| 128 points, 9 places | 5 | 21.0065 m, 5.459 T, 0.3354 m by 0.8101 m, 1058.7 MW | 11.7477 T | 0.713209, 0.0272507, 0.963573 | 1.09133 m, -0.554231, -0.786993 | 0.802, 9.751, 7.365, 2.294 and 3.731 cm |
| 200 points, 11 places | 4 | 21.0085 m, 5.458 T, 0.3357 m by 0.8095 m, 1059.2 MW | 11.7690 T | 0.725364, 0.0265562, 0.939687 | 1.10471 m, -0.595722, -0.779434 | 1.450, 9.674, 7.307, 2.361 and 3.876 cm |
| 480 points, 15 places | 4 | 21.0080 m, 5.458 T, 0.3355 m by 0.8097 m, 1059.5 MW | 11.7656 T | 0.722441, 0.0267555, 0.946797 | 1.07804 m, -0.6046, -0.748654 | 1.935, 9.616, 7.262, 2.412 and 4.122 cm |

The six numbers differ from grid to grid: the three of the peak field and the reference distance
by up to 2.6%, the radial slope by 0.05 and the toroidal one by 0.04, as section 21.5 says of the
slopes. The plant that they give is the same within 2.0 mm of major radius, 0.6 mm of the sides
of its winding pack and 0.8 MW: at the design that the numbers are taken at the plant has the
peak field and the gap of the coils on that grid, whatever the six numbers are. The peak field
of the coils at that design is 11.769 T and 11.766 T on the finer grids, where the first has
11.748 T: section 20.4 says what the sampling changes of the peak field of these coils.

The multipliers move with the grid more than the plant does. Over the three grids a centimetre
of room saves 9.616 cm to 9.751 cm of major radius, 1e21 m⁻² of fluence 7.262 cm to 7.365 cm, 1%
of the quench limit 2.294 cm to 2.412 cm and a centimetre of gap 3.731 cm to 4.122 cm. The
multiplier of the beta limit goes from 0.802 cm to 1.935 cm for a percentage point. The notebook
has those of the first grid, and says below its table how far those of the two finer grids are
from them.

(validation-notebook-smallest-plant)=
### 22.2 The smallest plant

**Results,** with the numbers that the notebook has. The notebook prints the plant: a major
radius of 21.01 m and a minor radius of 1.703 m, 5.46 T, a winding pack 0.335 m deep and 0.810 m
wide, a shield of 0.305 m, 1059 MW, a peak field of 11.7 T at half the critical current, and a
wall load of 2.14 MW/m².

**From other starts.** 16 starts drawn between the limits of the seven variables all converge, to
major radii between 21.006566 m and 21.006566 m, and every variable is within 3.3e-8 of the
distance between its limits of the notebook's optimum.

**The multipliers** are unique, each of the nine. In major radius, beside the scratch figures:

| Requirement | Step of its bound | The notebook | The first pass | The scratch figures |
|---|---|---|---|---|
| Beta limit | A percentage point | 0.803 cm | 0 | None: it did not hold |
| Ignition | 1 MW by which the plasma may fall short | 0.452 cm | 0.431 cm | 0.4 cm |
| Room for the radial build | 1 cm | 9.751 cm | 10.133 cm | 10.1 cm |
| Critical current fraction | A percentage point | 0 | 0 | None |
| Wall load | 0.1 MW/m² | 0 | 0 | None |
| Fluence at the coils | 1e21 m⁻² | 7.365 cm | 7.653 cm | 7.7 cm |
| Quench limit | 1% of the limit | 2.294 cm | 2.041 cm | 2.0 cm |
| Gap between the coils | 1 cm | 3.731 cm | 2.864 cm | 2.9 cm |
| Net electric power | 100 MW | 0 | 0.596 cm | 0.6 cm |

The first pass reproduces the scratch figures. Its step of the quench limit is 1% of the limit
at its own optimum. What the numbers of the winding pack change most is the gap: its slopes at
the winding pack of the optimum are -0.55 and -0.79, where those of section 21.4 are -0.27 and
-0.96.

**The room sets the size.** The preset has 1.9 m between the plasma and the centre line of a coil
at a major radius of 22.2 m. With the minor radius at the aspect ratio of the notebook, 12.33,
which is that of the preset within 2e-4 of it, the distance goes as the major radius: 8.6 cm for
each metre. The layers of the build keep their thickness. By size alone a centimetre of room
would therefore cost 11.7 cm of major radius, and the optimum finds it for 9.75 cm.

**For other net powers,** as the figure of the notebook has them, with the peak field and the gap
of the coils themselves at each design:

| Net electric power asked for | Major radius | Net electric power | Winding pack | Saved per cm of room | Saved per 0.1 MW/m² of wall load | Peak field of the coils, and the plant from it | Gap of the coils, and of the plant |
|---|---|---|---|---|---|---|---|
| 500 to 1000 MW, five rows | 21.0066 m | 1058.7 MW | 0.335 m by 0.810 m | 9.751 cm | 0 | 11.748 T, +0.001% | +0.002 cm, 0 |
| 1125 MW | 21.0422 m | 1125.0 MW | 0.335 m by 0.813 m | 9.734 cm | 0 | 11.733 T, +0.001% | +0.002 cm, 0 |
| 1250 MW | 21.1527 m | 1250.0 MW | 0.342 m by 0.814 m | 9.703 cm | 0 | 11.808 T, +0.001% | 0, 0 |
| 1375 MW | 21.6351 m | 1375.0 MW | 0.419 m by 0.732 m | 0 | 45.04 cm | 12.007 T, -0.068% | +6.08 cm, +4.63 cm |
| 1500 MW | 22.4696 m | 1500.0 MW | 0.562 m by 0.554 m | 0 | 46.72 cm | 12.583 T, -1.648% | +23.46 cm, +14.78 cm |
| 1625 MW | 23.2753 m | 1625.0 MW | 0.603 m by 0.546 m | 0 | 48.33 cm | 12.553 T, -1.852% | +27.30 cm, +17.08 cm |
| 1750 MW | 24.0550 m | 1750.0 MW | 0.620 m by 0.563 m | 0 | 49.89 cm | 12.495 T, -1.867% | +28.97 cm, +18.59 cm |

Up to the 1059 MW that the smallest plant makes, the plant is the same. Up to 1250 MW it grows by
15 cm and the room still costs 9.7 cm for each centimetre. From 1375 MW on the wall load and the
net power alone hold the major radius, and the optimum is not unique: for 1750 MW, three random
starts end at the same 24.0550 m with fields of 5.57 T to 6.16 T, where the notebook's design has
5.35 T, and with winding packs of 0.648 m by 0.617 m, 0.730 m by 0.624 m and 0.577 m by 0.830 m.
The winding packs of those rows are far from the one that the numbers were taken at. There the
plant's peak field is up to 1.9% below that of the coils and its gap up to 10.4 cm below theirs,
and neither holds the optimum.

With the numbers of the first pass the script has 21.0713 m at 500 and at 750 MW, 21.0795 m at
1000 MW, 21.2271 m at 1250 MW, 22.4696 m at 1500 MW and 24.0550 m at 1750 MW, where the scratch
figures are 21.07 m, 21.07 m, 21.08 m, 21.23 m, 22.47 m and 24.06 m.

**How much the smallest plant makes is held weakly.** With the numbers of the first pass it makes
757 MW where less is asked for, and 1000 MW cost it 0.8 cm of major radius. With those of the
last pass it makes 1059 MW, at the beta limit. Between the two sets of numbers the size moves by
7 cm and the power by 300 MW: the room sets the size, and the power follows from what else
changes with the numbers. On the two finer grids the plant makes 1059.2 MW and 1059.5 MW.

**With the heating free,** up to the 50 MW that the plant has installed: 20.92 m with 37.2 MW of
heating and 1000 MW of net electric power, 8.4 cm smaller. The notebook says of its multiplier of
ignition that a design with the heating as a variable should be smaller, and this is that design.
It keeps the numbers of the notebook, with which its peak field is 0.06% below that of the coils
at its own winding pack, 0.322 m by 0.814 m.

(validation-notebook-helias-point)=
### 22.3 The HELIAS 5-B point

The notebook shows the HELIAS 5-B point, as PROCESS solves it, before it looks for a design. The
winding pack of that point is 0.516 m by 0.430 m at a major radius of 22 m, with a ratio of its
sides of 1.2, where that of the smallest plant has 0.41. The six numbers hold at the winding pack
that they are taken at, so the notebook has a second set for this point: 0.62262, 0.030619 and
1.0160 for the peak field, and 1.0273 m, -0.15243 and -0.97995 for the gap, which are those of
the script within 1.9e-5 of a number.

| Numbers of the coils | Peak field | Current density over the critical one | Over the quench limit |
|---|---|---|---|
| Taken at its own winding pack, as the notebook has them | 14.091 T | 1.064 | 1.387 |
| Those of the smallest plant | 13.695 T | 0.973 | 1.383 |
| The fit of PROCESS's preset, which the notebook had before, with the dump and the hot spot that it has now | 12.808 T | 0.803 | 1.374 |
| The coils themselves, at the current of the plant | 14.091 T | | |

The point does not pass with any of them: a design may have 0.70 of the critical current
density, and the quench limit itself. Issue 120 has 107% of the critical current for it, and
the decision of 2026-12-24 has 107% and 1.39 times the quench limit, with the numbers of issue
120, which were taken at 0.5 m by 0.676 m.

With the numbers of the smallest plant the peak field at this winding pack is 2.8% below that of
the coils, and the superconductor would seem to be below its critical current. The ratio of the
sides here is three times that of the calibration, and section 20.4 has how far one calibration
falls below these coils at other ratios. That is the reason for the second set.

**The room of the two coil sets.** From the plasma to the centre line of a coil at 22 m the plant
has 1.882 m, with the numbers of the preset and a minor radius of 1.784 m. The coils of W7-X at
3.991 times their size are 1.576 m from their own boundary, whose minor radius is 2.046 m there.
The notebook combines the two: the room and the size of the plasma of the one, and the peak field
and the gap of the other. No coil set whose coils are at hand has both. Issue 120 reports that
with all the numbers of the coils of W7-X the plant of the notebook has no design.

(validation-notebook-peak-field-beside-published-values)=
### 22.4 The peak field beside the value that the preset stores and that of HSR50a

Issue 120 asks how far the notebook's peak field is from the value that the preset stores and
from that of HSR50a. The coils are those of [`validation-notebook-numbers-of-the-coils`](#validation-notebook-numbers-of-the-coils)
at the size and the current of each row, and the fit is `peak_coil_field` with the 0.688, 0.025 and 1 of the preset.

| Winding pack and current | The coils of W7-X | The fit of the preset | Stored or published |
|---|---|---|---|
| The reference point of the preset: 13.06 MA at 22.2 m, 0.759 m by 0.633 m | 11.294 T | 10.542 T, 6.7% below the coils | 11.44 T, stored by the preset (section 7.3) |
| HSR50a: 13.416 MA at 22 m, 0.728 m by 0.687 m | 11.505 T | 10.756 T, 6.5% below | 12.3 T, Schauer et al. (2010), Table 3 |
| The HELIAS 5-B point of the notebook: 12.711 MA at 22 m, 0.516 m by 0.430 m | 14.091 T | 12.808 T, 9.1% below | None |

The coils are 1.3% below the value that the preset stores, though the preset describes other
coils, and 6.5% below the 12.3 T of HSR50a. The winding pack of HSR50a is not printed as two
sides. Fig. 2 of the paper of 2010 shows 13 by 12 turns in a hollow of 746 mm by 705 mm, and
Table 2 of the paper of 2011 gives a jacket of 53 mm, an insulation of the conductor of 1.5 mm
and one of 3 mm between double pancakes: 13 turns of 56 mm are 728 mm, and 12 turns with five
such insulations 687 mm, each 18 mm less than the hollow.

**The 0.8 T between the coils and HSR50a are open.** By both papers the reactor evolves from
W7-X by a scaling by a factor of four: of the main dimensions (2010, p. 750), and of the centre
lines of the coils (2011, abstract). Its coil system was made with a code of its own, MODUCO
(2010, p. 750), and its coils are not at hand. They are not exactly these: the tightest bend of
their coil 2 has a radius of 1.11 m (2011, Fig. 2), where the coils of W7-X bend to 1.6 m at this
size (section 21.5). The paper of 2010 writes "⩽ 12.3 T at the conductor" on p. 750. Issue 120
has scratch estimates of what a tighter bend and the surface of a cable could account for, 0.2
to 0.3 T each. No script of the repository prints them.

(validation-notebook-questions-on-the-quench-limit)=
### 22.5 The three questions of issue 45

Issue 45 asked three questions before the quench limit became a requirement of the notebook. The
comment of 2026-12-22 on the issue answers them from scratch scripts that are not in the
repository. What is said below without that attribution was read again in the source for this
section, and `validation/papers.md` lists each source.

**1. Does the `helias_5b` design of PROCESS meet PROCESS's own quench constraint? No.**

- *The constraint* is number 35, `constraint_equation_35` in
  `process/core/solver/constraints.py`: the current density over the winding pack, `j_tf_wp`,
  is at most `j_tf_wp_quench_heat_max`. Section 11.3 has both for this run: the winding pack
  carries 5.727e7 A/m², and PROCESS prints a limit of 4.342e7 A/m².
- *The input does not apply it.* Its constraints are 2, 11, 16 and 93, which are equalities, and
  84 and 24, the two limits on beta. It sets neither the time constant of the discharge nor the
  detection time. The 10 s and the 3 s are the defaults of `t_tf_superconductor_quench` and of
  `t_tf_quench_detection` in `process/data_structure/tfcoil_variables.py`, so that the 10 s
  that section 11.3 calls an input is one of PROCESS and not of this file.
- *Nothing says that the quench was left out on purpose.* The file came into PROCESS with the
  commit `67f90e68` of 2025-02-11, which removed `stellarator.IN.DAT`. That input applied the
  constraints 34, 35 and 65, which it labels as the dump voltage, the quench and the stress in
  the vacuum vessel, and iterated the dump time and the copper fraction of the cable. The issue
  that the commit closes, issue 3530 of PROCESS, gives the reason: the regression test of the
  stellarator goes back to the simpler one of an older PROCESS, which "converges easier and each
  iteration runs significantly quicker". It does not mention the quench. The header of the file
  dates it to 2019 and to a run of 2015.
- *The published designs.* No winding pack of HELIAS 5-B was found. HSR50a has 156 turns of 86 kA
  in the 0.728 m by 0.687 m of [`validation-notebook-peak-field-beside-published-values`](#validation-notebook-peak-field-beside-published-values): 13.4 MA
  in 0.500 m², or 2.68e7 A/m², where
  `helias_5b` has 5.727e7 A/m² in 0.516 m by 0.430 m. The three designs of Table 2 of Lion et al.
  (2021) carry 3.01e7 to 3.17e7 A/m², with the quench dumping time among the iteration
  parameters, and their Helias 5 has a winding pack of 0.761 m by 0.634 m, 0.48 m². By the
  comment on issue 45, HSR50a's conductor of 2011 carries 0.98 times what the model of PROCESS
  allows with the 11 s and 2 s of the paper, and 1.01 times with the defaults of PROCESS.

**2. What if the copper and the size of the winding pack are free?**

- *In the notebook as it was,* with the toroidal side of the winding pack tied to the radial one
  and a dump of 3 kV at 180 kA after 3 s, by the comment on issue 45: no design meets the quench
  limit. Copper in the place of superconductor lowers the smallest voltage that has a design
  from 6.6 kV to 4.8 kV. Copper in the place of steel reaches 3 kV and cannot be trusted:
  `peak_winding_pack_stress` takes the force and the two sides of the winding pack, and no input
  of the plant names the steel.
- *In the notebook as it is,* both sides of the winding pack are variables, and the gap between
  neighbouring coils bounds the toroidal one. The quench limit holds the optimum: 1% of it is
  worth 2.3 cm of major radius.
- *With the copper free as well.* The script lets copper and superconductor share their 0.494 of
  the winding pack, with a copper fraction between 0.10 and 0.48: the smallest plant then has
  20.83 m, 18 cm less, with 0.371 of copper and 0.123 of superconductor, at which the
  superconductor carries 0.70 of its critical current. The trade ends where the critical current
  holds. This plant keeps the numbers of the notebook, with which its peak field is 0.26% below
  that of the coils at its own winding pack, 0.302 m by 0.822 m.

**3. Is there a dump voltage from a published design? Yes, as an estimate.**

- *HSR50a.* Schauer et al. (2010), pp. 754 and 755, take the discharge resistors after every
  other coil and estimate the voltage as `U = 2 W / (I τ)` with the time constant of ITER, 11 s:
  12.2 kV for a pair of coils of ITER, and 12.8 kV for HSR50a, with its 152 GJ in 50 coils and
  its cable of 86 kA (Table 3). The formula gives 12.9 kV for the 6.08 GJ of two of its coils, so
  that the 12.8 kV are over a pair, and 6.4 kV across a coil. The discharge starts 2 s after the
  quench, and the paper adds that 1 s seems to be sufficient for a reactor that runs steadily. It
  also says that the real discharge voltage of ITER is much lower than this estimate.
- *Only the product counts.* `dump_time` is `2 W / (N U I)`, so the voltage and the current of
  the conductor enter the plant as their product: 550 MW for the 6.4 kV at 86 kA of HSR50a, and
  540 MW for the 3 kV at 180 kA that the notebook had.
- *The hot spot.* Two rules are given as ITER's. One limits the hot spot to 150 K with every
  material of the conductor taking up heat: superconductor, copper, helium, steel jacket and
  insulation (Gade 2019, p. 40). The other is 250 K "as done in ITER" where only the copper and
  the superconductor are counted, without the helium and the steel (Placido et al. 2023,
  p. 15145). BForge leaves the steel and the insulation out of its heat balance, and the
  superconductor too (section 11.4, and the entries of 2026-12-01 in
  `docs/decisions/release-3.md`). So its rule is the second, with a `helium_fraction` of zero:
  250 K for the copper alone, which is the stricter by the heat of the superconductor that it
  does not count. The 150 K that the notebook had, with the copper and the helium and without
  the steel, is neither rule.

(validation-notebook-what-stays-open)=
### 22.6 What stays open

- *Two coil sets.* The room and the plasma are those of one coil set, and the peak field and the
  gap those of another ([`validation-notebook-helias-point`](#validation-notebook-helias-point)).
- *The 0.8 T* between the coils of W7-X at this size and HSR50a
  ([`validation-notebook-peak-field-beside-published-values`](#validation-notebook-peak-field-beside-published-values)).
- *The dump of a real HELIAS.* HSR50a's is an estimate from the time constant of ITER.
- *The steel of the winding pack.* `peak_winding_pack_stress` does not respond to it. By the
  comment on issue 45, the winding pack of the notebook has 16% of steel where HSR50a has 32 to
  48%.
- *The six numbers hold at one winding pack.* The notebook's rows from 1375 MW on, and a design
  with other inputs, have a plant that is an approximation to the coils, as
  [`validation-notebook-smallest-plant`](#validation-notebook-smallest-plant) says.
  `optimize_with_corrections` takes the numbers again at each design where the coils are at
  hand.
- *The winding packs are not turned,* and the slopes of the gap depend on the grid (section
  21.5).

(validation-field-lines-that-turn-back)=
## 23. Field lines that turn back in their toroidal angle: a wire and a field across it, and trials on coils

`poincare_section` follows a field line in steps of its toroidal angle. A line that turns back
in that angle cannot be followed in it past the place where it turns: there the toroidal field
is zero and the slope in the angle is infinite, and a fixed step can jump over the place.
Before the pull request of issue 138 the function then went on and returned finite positions
that are not on the line, where its docstring promised `nan` or `inf`. It now ends a line, with
`nan` from there on, in a step in which one of three conditions fails at the four places at
which the step takes the field:

- the toroidal field has the sign there that it has at the start of the line;
- the directions of the field at any two of the places are no more than 45 degrees apart in the
  plane of $R$ and $\varphi$ and in the plane of $Z$ and $\varphi$, each for itself: the angle in
  a plane is the one between the two directions with their part across it left out;
- the radius $R$ of the line is positive at each.

The first two are the maintainer's, from the trials below. The third was added with the pull
request, which the issue left open if a rule does better on its cases: the scan below found
lines that pass the first two. Up to `de51750` the 45 degrees were asked in space, between the
directions in their three parts. The maintainer decided on 2026-12-28, on the report of the
pull request, that they are asked in the two planes. In a field whose parts along $R$ and
$\varphi$ do not depend on $z$, as in the case below, a uniform part along z changes neither the
radius nor the toroidal angle of a line, and with the angle in space it changed which lines end.
The numbers of this section are those of the rule in the two planes, unless it says otherwise.

This section is a consistency check. The conditions and the 45 degrees were chosen on the cases
below, and nothing of it was fixed before its result was known but what the maintainer asked of
the fix with the issue: the case with a closed form on both sides of $|a|/e$ and for both signs
of the current, and the other lines and their derivatives as they are. `tests/test_field_line.py`
holds the case with the closed form, each of the three conditions where it alone ends a line,
the 45 degrees from both sides in each of the two planes, and directions that are further
apart in space than in either plane, or nearer.

**The case with a closed form.** A wire on the z axis with the current $I$ and a uniform field
of the strength $B$ along x have, with $a = \mu_0 I / (2\pi B)$, the field
$B\,(\cos\varphi,\ a/R - \sin\varphi,\ 0)$ in its parts along $R$, $\varphi$ and $Z$. Eq. (13) of
Frerichs (arXiv:2402.05225) then gives $dR/d\varphi = R^2\cos\varphi / (a - R\sin\varphi)$ for a
line in a plane of constant $z$, and

$$\ln R - (R/a)\sin\varphi = \ln S$$

is constant along it, with $S$ its radius at $\varphi = 0$: the derivative of the left side is
$R'(a - R\sin\varphi)/(aR) - (R/a)\cos\varphi$, which is zero. The toroidal field is zero where
$R\sin\varphi = a$, and there the invariant gives $R = eS$, which needs $S \ge |a|/e$. So a line
with $S < |a|/e$ comes round to $S$ after every turn, and a line with $S > |a|/e$ turns back at
$R = eS$: followed from the angle zero, it has no next point in the half-plane of its start.
The field is zero at $(0, a, z)$, which the lines with $S$ near $|a|/e$ pass closely.

**Starts on the x axis out to 30 m, and 16 to 1024 steps a turn.**
`validation/field_line_turning.py scan` takes $a$ of 1 m and of -1 m and 600 lines in the plane
$z = 0$ that start on the positive x axis: 60 that come round, with $S$
from 0.05 to 0.3678 m, and 540 that turn back, 400 of them within a tenth of $|a|/e$ above it,
from $10^{-9}$ of it on, and 140 out to 30 m. It follows them for two turns with 16, 32, 64, 96,
128, 256 and 1024 steps a turn, twice: with `poincare_section`, and with the same method written
out in NumPy, which goes on whatever the field does and notes the three conditions in every
step. The table gives, of the 540 lines that turn back, how many have a finite point after the
first turn.

| $a$ | Steps a turn | Without the conditions | With the sign alone | With the directions alone | With those two | `poincare_section` |
|---|---|---|---|---|---|---|
| 1 m | 16 | 540 | 257 | 0 | 0 | 0 |
| 1 m | 32 | 540 | 188 | 1 | 0 | 0 |
| 1 m | 64 | 540 | 82 | 0 | 0 | 0 |
| 1 m | 96 | 540 | 0 | 0 | 0 | 0 |
| 1 m | 128 | 540 | 0 | 0 | 0 | 0 |
| 1 m | 256 | 540 | 0 | 0 | 0 | 0 |
| 1 m | 1024 | 540 | 0 | 0 | 0 | 0 |
| -1 m | 16 | 540 | 258 | 0 | 0 | 0 |
| -1 m | 32 | 540 | 189 | 2 | 0 | 0 |
| -1 m | 64 | 540 | 86 | 1 | 0 | 0 |
| -1 m | 96 | 540 | 0 | 1 | 0 | 0 |
| -1 m | 128 | 540 | 0 | 2 | 0 | 0 |
| -1 m | 256 | 540 | 0 | 3 | 0 | 0 |
| -1 m | 1024 | 540 | 0 | 2 | 0 | 0 |

Without the conditions every one of them has a finite point, at every number of steps: that is
what the function returned before. Neither of the first two conditions is enough alone. The
sign of the toroidal field misses lines nearest to $|a|/e$ while the steps are coarse: such a
line turns back, and the toroidal field has the sign of its start at every place of every step.
The directions alone leave up to three lines. This field has no part along z, so that two
directions are 0 or 180 degrees apart in the plane of $Z$ and $\varphi$, as the toroidal field
has one sign at the two places or two: the directions then tell a change of that sign within a
step. With the 45 degrees in space they did not, and the directions alone left 46 to 90 lines.
With a part of the field along z the sign is needed for more:
`test_section_of_a_line_that_the_sign_of_the_toroidal_field_alone_ends` has three lines that it
alone ends, with a part along z of three times the field across. In all fourteen rows
`poincare_section` ends, in each of the two turns, the lines that the three conditions end in
the NumPy method, and no other.

**Starts on the x axis out to a million times $|a|$, and other numbers of steps.** On those 540
lines, with 16 to 1024 steps a turn, the first two conditions are enough. They are not on others. `validation/field_line_turning.py
coarse` takes 600 lines that come round and 6,000 that turn back, 2,000 within a tenth of
$|a|/e$ above it, 2,000 from 0.41 to 30 m and 2,000 from 30 m to $10^6$ m, for one turn with
every number of steps from 2 to 299 and every seventh from 300 to 1024, with the NumPy method.

| $a$ | Numbers of steps at which a line that turns back passes the first two conditions | Cases, of a line at a number of steps, in which one does | Of them at 2 steps | Largest such number of steps | Numbers of steps at which one passes all three |
|---|---|---|---|---|---|
| 1 m | 1 of 402 | 2,005 | 2,005 | 2 | 2 alone, with 2,005 lines |
| -1 m | 52 of 402 | 2,147 | 2,005 | 248 | 2 alone, with 2,005 lines |

With $a$ of -1 m, 142 of the cases have more than 2 steps a turn, at 51 numbers of steps up to
248. They are of 141 lines, which start 13.2 to 184,896 m from the wire, 67 of them within 30 m,
and the third condition ends every one. Six further lines that pass the first two conditions,
which a reading of the staged text found, are followed with `poincare_section` as well: from
starts of 34, 42, 69.8, 202, 1,592 and 33,425 m, with 12, 13, 16, 24, 50 and 140 steps, the
method without the conditions returns to 0.31, 0.043, 0.15, 0.056, 0.22 and 0.022 m from the
axis, and `poincare_section` gives `nan` for each. Of the 600 lines that come round, the third
condition ends none that the first two leave, at any of the 402 numbers of steps. With 2 steps
a turn 2,005 of the 6,000 lines that turn back pass all three conditions, for both signs of the
current: the conditions are no proof, and the docstring gives 3 steps as the fewest.

**Starts off the x axis, and a part of the field along the wire.** The three conditions do not
end every line that turns back. The physics reviewer of the pull request found lines that they
miss, and `validation/field_line_turning.py around` counts them with `poincare_section`.
It takes 30,000 starts in a disc of 5 cm about the point without field, $(0, a, 0)$, and follows
each for one turn: in the field above, and with a uniform part along z of the strength $B$
added, which leaves the radius and the angle of every line as they are. Followed in the
increasing angle, a line through such a start does one of three things, which the invariant
tells. With $S > |a|/e$ it runs to infinity without turning where the start is beyond the point
without field, $y/a > 1$, on the side $x a < 0$, and turns back elsewhere. With $S < |a|/e$ it
runs to infinity where the start is beyond that point, and comes round elsewhere. For $a$ of
1 m, 11,065 of the lines turn back, 11,462 run to infinity and 7,473 come round, and for -1 m
11,193, 11,294 and 7,513. The script follows the first 3,000 starts for each sign along the arc
length, with `trace_field_line`, and that trace tells the same of every one. The table gives how
many of the lines that turn back have a finite point after the turn.

| $a$ | Part along z | Lines that turn back | 16 steps | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|
| 1 m | none | 11,065 | 345 | 56 | 24 | 11 | 2 | 0 |
| -1 m | none | 11,193 | 321 | 52 | 49 | 13 | 6 | 1 |
| 1 m | $B$ | 11,065 | 36 | 56 | 24 | 11 | 2 | 0 |
| -1 m | $B$ | 11,193 | 30 | 52 | 49 | 13 | 6 | 1 |

With the part along z the counts are those without it from 64 steps on, and with 16 steps fewer
lines have a point: the plane of $Z$ and $\varphi$ then ends lines that it does not end in a
field without a part along z. Of the lines that run to infinity, which have no next point
either, none has a finite point, at any of the six numbers of steps, with the part along z or
without. Of the lines that come round, many are ended beside this point while the steps are
coarse, and those that go on are not all right: for $a$ of 1 m, 1,038, 372, 1,266, 4,500, 6,351
and 7,086 of the 7,473 go on with 16, 64, 128, 256, 512 and 1024 steps, and 1,038, 372, 329, 44,
2 and 0 of them are more than 1 mm from the radius of their start, with the part of $B$ along z
as without it. The conditions also end lines here that `main` followed well. Run on `main` at
`97a5a03`, the script gives 54, 3,539, 6,373, 7,243 and 7,425 of the 7,473 within 1 mm of the
radius of their start with 64, 128, 256, 512 and 1024 steps, without the part along z, and the
conditions end 54, 2,602, 1,917, 894 and 339 of those. The maintainer accepted that on
2026-12-28.

The script also follows the 540 lines of `scan` that turn back with a part along z of 0.3, 1 and
10 times $B$, with 16, 32, 64 and 96 steps: none of them has a point, for either sign of the
current. On `main` at `97a5a03` every one of the 30,000 lines of the disc has a finite point
with each of its six numbers of steps, and every one of the 540 with each of these four, so
that the conditions end most of the lines without a next point and make none worse.

With the 45 degrees in space, as at `de51750`, the part along z let lines pass that are ended
without it. Of the 11,065 lines, 234, 2,115, 1,644, 1,065, 621 and 346 had a point with the six
numbers of steps, and of the 540 lines, with $B$ along z, 257, 188 and 82 with 16, 32 and 64
steps, which are the counts of the column "With the sign alone" above. The physics reviewer
found it in the first round and tried the two planes in NumPy, and the maintainer put them into
the function and ran `around` before deciding for them.

**The lines that come round.** Of the 60 lines of `scan`, one is ended with 16 to 128 steps a
turn: the one with $S = 0.3678$ m, which passes the point without field at 2 cm. With 256 and
with 1024 steps it goes on. The conditions end a line that returns where the field turns by more
than 45 degrees within a step, and the docstring says so. The largest start that goes on with 16
to 128 steps is 0.35557 m. The lines that go on are those of the NumPy method to
$5 \times 10^{-16}$ m, and their largest distance from $S$ after one or two turns is
$2.0 \times 10^{-3}$ m with 16 steps, $4.6 \times 10^{-5}$ m with 32, $1.3 \times 10^{-6}$ m with
64, $1.7 \times 10^{-7}$ m with 96, $4.1 \times 10^{-8}$ m with 128, $4.2 \times 10^{-6}$ m with
256, where the line at 0.3678 m is among them, and $2.7 \times 10^{-9}$ m with 1024. A line that
goes on is not shown to be right by the conditions: its error is that of the method at its step.

**Where the 45 degrees come from.** From two trials of the maintainer, which no script of this
repository repeats. The first is the one that issue 138 reports. In the third example of the
editor, eight lines of the coils of Giuliani et al. over 120 turns, one coil was turned by up to
30 degrees or moved by up to 20 cm. In 15 of 169 poses a line turns back. With 64 steps a turn
the sign alone showed about two thirds of the turns in which a line turns back, and the first
two conditions together ended all 47 of them and none of 7,627 turns that were right to 1 mm.
With 96 steps they ended all 43 and none of 8,093. That trial was made without the third
condition and with the 45 degrees in space. The maintainer repeated it on 2026-12-28 on the 169
poses, with the third condition, with up to 60 turns a line, and with the 45 degrees in space
and in the two planes. A turn counts as right there if it ends within 1 mm of the same line
followed along its length. With 64 steps a turn both forms end all 51 turns that have no next
point and none of 77,791 right ones. With 96 steps they end all 53 and none of 78,043. The
angle comes from these trials and from no source.

**The lines that go on, against `main`.** Their positions are the same to rounding, and not bit
for bit. `validation/field_line_turning.py bits` writes five sections of 12, 12, 8, 16 and 16
lines with every bit, without and with compilation, and `compare` reads two such files: against
`main` at `97a5a03`, 137 of the 1,872 numbers that are finite in both differ, by up to
$2.9 \times 10^{-15}$ of the largest coordinate of their case. A position has no fixed last bits
on `main` either: `alone` follows the lines of three of the sections together and one by one,
and at `97a5a03` up to 62 of 120 numbers differ between the two, by up to
$3.4 \times 10^{-14}$ of the largest coordinate. Beside a point without field the same rounding
grows, on `main` as well. The maintainer decided on 2026-12-28 that the same to rounding is
enough.

Four of the eight lines of the third section are finite in the file of `main` alone, in each of
their four turns. That section is in the field of a loop of 1 m with 20 kA and a wire on its
axis with 100 kA, with 32 steps a turn, and the four lines start at radii of 0.82 to 0.86 m,
nearest to the loop: the conditions now end them in their first turn. `finer` follows the eight
lines for four turns with 16 to 256 steps a turn and with 4,096. On `main`, with 32 steps, the
four are then 0.53, 0.16, 0.46 and 0.13 m from where 4,096 steps put them, and the four others
$1.2 \times 10^{-4}$ to $7.5 \times 10^{-3}$ m. With the 45 degrees in space the four went on, as
on `main`: at `de51750` no number of the five sections was finite in one file alone. With 16
steps the conditions end the same four, and with 64 steps or more none, where the four are
0.098 to 0.27 m off with 64 steps and $1.4 \times 10^{-4}$ to $3.7 \times 10^{-4}$ m with 256.
