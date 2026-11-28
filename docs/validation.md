# Validation of the release-1 plant model and of the release-3 coil models

Sections 1 to 3 are about the plant model of release 1. Sections 4 and 5 compare the
coil models of release 3 with SIMSOPT and with a bundle of filaments. The comparisons
with SIMSOPT, in sections 4 and 5.1, are validations: their tolerances were written
down before SIMSOPT was run. The comparison with a bundle of filaments, in section
5.2, is a consistency check: its tolerances were set after the results were known.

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
  contradict each other. It is not a prediction that was put at risk.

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
| First wall area, before openings | 2168.2 m² | 2168.2 m² | 0.00% | 1% |
| Peak field on the coils | 12.807 T | 12.807 T | 0.00% | 1% |
| Plasma volume | 1382.5 m³ | 1385.3 m³ | −0.20% | 2% |
| Room the radial build needs, inboard | 1.9830 m | 1.9830 m | 0.00% | 2% |
| Room between plasma and coils | 1.8819 m | 1.8819 m | 0.00% | 2% |
| Fusion power | 3160.5 MW | 3170.3 MW | −0.31% | 3% |
| Thermal energy | 1089.7 MJ | 1091.8 MJ | −0.20% | 3% |
| Thermal beta | 4.366% | 4.343% | +0.53% | 3% |
| Neutron wall load, average | 1.163 MW/m² | 1.209 MW/m² | −3.85% | 5% |
| Sudo density limit, line average | 1.5229e20 m⁻³ | 1.5268e20 m⁻³ | −0.25% | 6% |
| Thermal power | 3614.3 MW | 3503.2 MW | +3.17% | 8% |
| Gross electric power | 1528.2 MW | 1481.3 MW | +3.17% | 8% |
| Power lost by transport | 472.6 MW | 475.0 MW | −0.51% | 10% |
| Net electric power | 1040.6 MW | 1000.0 MW | +4.06% | 15% |

Two rows of this table did not pass as PROCESS prints them: the first wall area and
the Sudo density limit. They are compared after a conversion, described below. Every
other quantity is within its tolerance as printed.

**Where the differences come from.**

- *Plasma volume.* The plant uses the volume of a circular torus. PROCESS scales the
  volume of the HELIAS configuration. The thermal energy follows the volume.
- *Thermal power, gross and net electric power.* The plant multiplies the energy of
  every neutron in the blanket. PROCESS multiplies only the neutrons that the blanket
  absorbs (decision 8 of `docs/investigation.md`). The net electric power is the
  difference of the gross power and loads that are inputs here, so the same 47 MW
  are a larger fraction of it.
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
Sudo density limit 12.5% above against a tolerance of 6%. In each case the cause was
then looked for and found to be a difference of definition. The conversion was
identified after the miss was seen, not before, so these two rows do not have the
standing of the others: the tolerance was fixed in advance, and the quantity it is
applied to was not. The tolerances were not widened. Each printed value was
converted with other values that PROCESS prints:

- *First wall area.* PROCESS prints 2125.1 m², which is the wall less the fraction
  that its divertor covers, 42.16 m² out of 2125.1 m². `first_wall_area` documents
  that it does not subtract openings. The comparison is with the PROCESS area before
  the subtraction, 2125.1 / (1 − 42.16 / 2125.1) = 2168.2 m². The plant gives
  2168.2 m²: +2.0% as printed, 0.00% after the conversion.
- *Sudo density limit.* PROCESS evaluates the same scaling and multiplies the result
  by its ratio of volume-averaged to line-averaged density, to print a limit on the
  volume average, 1.3542e20 m⁻³. `sudo_density_limit` is the limit on the line
  average. The printed value is converted back with the two densities PROCESS prints,
  to 1.5268e20 m⁻³. The plant gives 1.5229e20 m⁻³: +12.5% as printed, −0.25% after
  the conversion.

**One thickness per layer.** PROCESS has an inboard and an outboard thickness of the
scrape-off layer, the blanket and the shield. The plant has one of each. The table
uses the average of the two, at which PROCESS places its first wall, except for the
two rows of the radial build, which use the inboard thicknesses as PROCESS does.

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
- *Radiation.* The plant computes bremsstrahlung only, 128.7 MW. PROCESS radiates
  553.8 MW in all, with line and synchrotron radiation, of which it counts 132.9 MW
  in the power balance of the core. The test asserts only that the plant radiates
  less than PROCESS does in all. Reported only: with its 128.7 MW the plant needs
  −6.5 MW of heating, which is ignition to within about 1% of the alpha heating, as in
  PROCESS, where the plasma is ignited.
- *Cost.* Not compared. The cost model is that of Sheffield and Spong and the cost
  model of PROCESS for stellarators rests on unpublished sources (decision 8).

## 2. Stellaris design point A: a consistency check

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
| Heating power the plasma needs | −26.2 MW | 0 (ignited) | | within 52 MW |
| Thermal energy | 574.6 MJ | 504.65 MJ | +13.9% | see section 2.1 |

**The −26 MW of required heating.** The plant finds the plasma heated by 26 MW more
than it loses. This is largely radiation that the model does not have. The published
balance, with 95% of 540 MW of alpha power and 504.65 MJ confined for 1.46 s, needs
0.95 × 540 − 345.6 = 167 MW of radiation of all kinds. The plant computes 119 MW of
bremsstrahlung and no line or synchrotron radiation, so it is short of about 48 MW of
loss. Against that, it loses 376 MW by transport where the paper has 346 MW, because
of the thermal energy discussed next. The 52 MW of the tolerance are a tenth of the
alpha heating.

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

## 3. Future work

- **A model of the helium ash.** The alpha particle balance of Lion et al. (2025),
  Eqs. (A.5) and (A.6), would put the helium on the reaction-rate profile and bring
  the thermal energy of the Stellaris point from 13.9% to 2.7% above the published
  value. It was left out of release 1 deliberately: it is a new model, and it makes
  the helium density depend on the confinement time, which depends on the thermal
  energy, so the plant would have a loop to be closed by a constraint.
- **Line and synchrotron radiation**, which need atomic data (decision 8).
- **The fidelity of the coils.** `examples/net_electric_power_sensitivities.ipynb`
  shows that at the HELIAS 5-B point the room between the plasma and the coils is
  among the requirements that cost the most net electric power. Release 3 computes
  what release 1 takes from a fit.

## 4. SIMSOPT on two coils: the self-field and the forces

**Reference.** SIMSOPT 1.11.1 from PyPI (`pip install simsopt==1.11.1`), in an
environment of its own. SIMSOPT is not a dependency of BForge, and its output is not
in this repository: the numbers are copied into `tests/test_coil_force.py` from the
output of the script below.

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

**Script.**

```python
import numpy as np
from simsopt.field import BiotSavart, Coil, Current
from simsopt.field.selffield import B_regularized_pure, regularization_circ
from simsopt.geo import CurveXYZFourier

ROTATION = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
GENERAL_CURVE = np.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0], [0.1, 0.0, 0.25], [0.0, 0.05, 0.3]]
)
OTHER_CURVE = (GENERAL_CURVE * np.array([0.8, 1.1, 0.9])) @ ROTATION.T
OTHER_CURVE[0] += np.array([0.3, 0.2, 2.5])


def simsopt_curve(curve_coefficients, point_count):
    curve = CurveXYZFourier(np.arange(point_count) / point_count, 2)
    curve.x = curve_coefficients.T.reshape(-1)
    return curve


coil_current, other_current, conductor_radius = 3.0e5, -1.7e5, 0.05
curve = simsopt_curve(GENERAL_CURVE, 64)
self_field = np.asarray(
    B_regularized_pure(
        curve.gamma(),
        curve.gammadash(),
        curve.gammadashdash(),
        curve.quadpoints,
        coil_current,
        regularization_circ(conductor_radius),
    )
)
tangent = curve.gammadash() / np.linalg.norm(curve.gammadash(), axis=1)[:, None]
other_coil = Coil(simsopt_curve(OTHER_CURVE, 400), Current(other_current))
other_field = BiotSavart([other_coil]).set_points(curve.gamma()).B()
np.set_printoptions(precision=17, linewidth=100)
for values in (
    self_field,
    coil_current * np.cross(tangent, self_field),
    coil_current * np.cross(tangent, other_field),
):
    print(repr(values[::8]))
```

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

**Script.**

```python
import numpy as np
from simsopt.field.selffield import B_regularized_pure, regularization_rect
from simsopt.geo import CurveXYZFourier
from simsopt.geo.framedcurve import rotated_centroid_frame

GENERAL_CURVE = np.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.6, 0.0, 0.0], [0.1, 0.0, 0.25], [0.0, 0.05, 0.3]]
)
coil_current, winding_pack_width, winding_pack_ratio, winding_pack_rotation = 3.0e5, 0.06, 1.5, 0.6
curve = CurveXYZFourier(np.arange(64) / 64, 2)
curve.x = GENERAL_CURVE.T.reshape(-1)
self_field = np.asarray(
    B_regularized_pure(
        curve.gamma(),
        curve.gammadash(),
        curve.gammadashdash(),
        curve.quadpoints,
        coil_current,
        regularization_rect(winding_pack_width, winding_pack_width / winding_pack_ratio),
    )
)
tangent, normal, binormal = rotated_centroid_frame(
    curve.gamma(), curve.gammadash(), np.full(64, winding_pack_rotation)
)
np.set_printoptions(precision=17, linewidth=100)
for values in (
    self_field,
    coil_current * np.cross(np.asarray(tangent), self_field),
    np.asarray(normal),
    np.asarray(binormal),
):
    print(repr(values[::8]))
```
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
conductor and the bound of 0.01 on `f`, was chosen once the difference it bounds had
been computed. Passing them shows that the models and a direct sum of the Biot-Savart
law do not contradict each other, and that each difference has the size that the
order of the model leads one to expect. It is not a prediction that was put at risk.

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
around the centre line. Their field has a component along the tangent that the model,
whose current flows along the tangent, does not have. At the centre of the pack,
where the field of a straight bar vanishes, it is 1% to 5% of the field strength. It
matters for the largest field strength only where that is reached, on the surface. Let
`f` be the size of the tangential component of the bundle's field over the strength
of that field. The rest of the field is across the tangent, so leaving the tangential
component out lowers the field strength by the factor `sqrt(1 - f^2)`, which is
`f^2 / 2` of it.

`f` was measured at the place where `winding_pack_peak_field`, with 9 samples on each
side, finds the largest field of a cross-section:

| Cross-section | Largest field strength | `f` | `f^2 / 2` |
|---|---|---|---|
| Point 3 of 64, which has the largest field of the coil | 2.39 T | 0.0008 | 3.3e-7 |
| Point 44 of 64, which has the largest `f` of the 64 | 2.20 T | 0.0069 | 2.4e-5 |

The error of the largest field strength of this coil from the missing tangential
field is therefore 3e-7 of it, and it is at most 2.4e-5 on any cross-section. The
test `test_field_along_a_twisting_coil_is_small_where_the_field_peaks` measures `f`
on point 3 and on every fourth cross-section, and asserts `f < 0.01`, which is
`f^2 / 2 < 5e-5`, a bound set after `f` had been measured. The scan of all 64 cross-sections that found point 44 is reported
only. Doubling the number of filaments along each side changes `f` by about
1e-5.

This bound is for this coil and this winding pack. `f` grows with the rate at which
the frame twists times the size of the pack, so a coil with a stronger twist or a
thicker pack should be measured in the same way.
