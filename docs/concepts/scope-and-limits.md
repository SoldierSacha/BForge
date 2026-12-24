# Scope and limits

A result is only as good as the model behind it. This page tells you what each family of
models computes and, more to the point, what it leaves out. The pages of the functions
in the [reference](../reference/index.md) say where a model or its source holds.
How close a model comes to other codes is in the [validation record](../validation.md),
and no number of it is repeated here.

## Magnetic fields and field lines

These functions give the vacuum field of thin conductors, in closed form. The pages of
{py:func}`bforge.loop_magnetic_field` and {py:func}`bforge.filament_magnetic_field` say
how their rounding error grows close to a conductor.

| What is computed | What is left out |
|---|---|
| The field and the vector potential of a circular loop and of a coil made of straight segments | The cross-section of the conductor: the conductor is a line, and the field diverges on it |
| The field of a curved coil, as that of a polyline through points of its centre line | The curvature between two points, an error of second order in the number of segments |
| Field lines and Poincaré sections of any field that is given as a function | Any choice of step: the integration takes a fixed step, and the error falls as its fourth power |

Only currents in coils make a field here. There is no plasma current, no magnetic
material and no equilibrium: the field of a stellarator with a plasma in it is not
computed.

## Plant model

{py:func}`bforge.stellarator_plant` is a model of a whole power plant at low fidelity:
every quantity is one number, and a profile is a peaking exponent. It is the kind of
model that a systems code holds, with exact derivatives. The
[decisions of release 1](../decisions/release-1.md) give the reason for each of these
limits.

- **The stellarator configuration is an input.** The plant is sized around a few
  numbers of a published configuration, the `reference_` inputs, and scales them. It
  does not compute a magnetic configuration.
- **The confinement is a scaling, far from its data.** The power lost by transport
  comes from the ISS04 scaling, a fit to devices whose size and field strength a power
  plant lies far outside. The factor on that scaling is an input.
- **Bremsstrahlung is the only radiation.** Line radiation from impurities and
  synchrotron radiation are not computed. Where they matter, the radiation is too low,
  and so are the power that the plasma absorbs and the density limit that is taken from
  it.
- **The helium ash has the profile of the fuel.** A model of the ash is left to a later
  release.
- **Tritium breeding is assumed, not computed.** The energy that the blanket releases
  per neutron is an input.
- **The neutron fluence at the coils is a fit** for steel shields, for which no primary
  source was found. It is there to give the shield a lower limit until neutron
  transport is computed.
- **The cryogenic load is an input.** The heat that the cryogenic plant removes does not
  respond to the coils or to the shield.
- **The cost is that of a generic reactor**, in US dollars of 2010, by scalings for
  which their source states no range. A cost is not comparable with that of another
  code term by term.
- **The magnets are scalings and a fit.** The current of the coils, their inductance
  and the largest force on them are scaled from a reference point, and their peak field
  comes from a fit, on the assumption that the coils keep their shape when the device
  is resized. The coil models below compute these quantities for coils that are given.

## Coil models

These functions take a coil as the Fourier curve of its centre line, with a round
conductor or a rectangular winding pack around it, and compute what decides whether it
can be built.

| What is computed | What the model assumes or leaves out |
|---|---|
| Position, tangent, curvature, torsion and length of the centre line | Nothing: the derivatives of the Fourier series are exact. A sum along the curve converges fast for a smooth curve and slowly for one whose speed reaches zero |
| The field of a coil on its own centre line, and the force of the coil on itself | A conductor that is small compared with the radius of curvature of the centre line, to first order in that ratio |
| The field inside a rectangular winding pack, and its largest value | A current along the tangent of the centre line. Where the frame of the pack twists, wound turns add a field along the tangent that the model lacks. The peak is the largest of the samples on the surface, which approaches the maximum from below |
| The inductance of a coil and of a set, and the energy they store | The same small conductor. The mutual inductance of two coils is that of filaments on their centre lines |
| The smallest bend radius of the centre line and of the turns at the corners of the pack | The radius between two sampled points. The result is a smooth minimum, at most the smallest sample and below it by a known bound |
| The strain of a wound tape, from bending in its plane and from twisting | The bending out of the plane of the tape. The two strains are added as if along one direction, which overestimates |
| The critical current density of REBCO and the temperature margin | A field perpendicular to the tape, and no effect of the strain. Beyond the measurements that the fit was made to, the result is an extrapolation: the page of the function says where they stop |
| The discharge after a quench, the hot-spot temperature and the current density that it allows | No heat leaves the hot spot. Only the copper and the helium take up heat, between 3.6 K and 300 K, and the field is taken to stay through the discharge |

## Coil sets

For a set of coils, BForge computes the field at given points, the force on every coil
from its own field and from that of the others, the largest field on every conductor,
the stress with which a winding pack presses on its insulation, the distances and the
gaps between the coils and from the coils to the plasma, the flux that the coils leave
through a given plasma boundary, and the sensitivity of that flux to deviations of the
coils from their design. {py:func}`bforge.stellarator_coils` joins most of them for the
coils of a stellarator, and {py:func}`bforge.read_makegrid_coils` reads coils from a
coils file of MAKEGRID.

- **The plasma boundary is an input.** It is a surface given by Fourier coefficients.
  BForge has no equilibrium solver yet, so it does not compute the boundary, and it does
  not say what plasma the coils confine.
- **Another coil is a filament.** The field of the other coils at a conductor is that
  of currents on their centre lines. The result is not to be trusted where two
  conductors nearly touch.
- **The stress is that on the ground insulation.** The stress in the case of a coil and
  in the structure that holds the coils against each other is not modelled: it needs
  the design of that structure.
- **A smallest distance is a smooth minimum over sampled points.** It lies at or below
  the smallest sample, and says nothing of what lies between two samples.
- **Neither the conductor nor its protection is part of the set.** The margin against
  the critical current and the protection against a quench are added as extra models.

## Still changing

Release 3 is not finished, and three things of it are documented by their pages in the
reference alone until it is: {py:func}`bforge.optimize` and what it reports of its
result, the optimization of a coil set, and the fidelity loop. In that loop,
{py:func}`bforge.coil_set_reference` and {py:func}`bforge.optimize_with_corrections`
correct the magnet models of the plant, and its model of the distance from the coils to
the plasma, from the results for a coil set. Guides on all three follow the release.

## Not in BForge yet

The [roadmap](../investigation.md#releases) lists what comes later: an equilibrium
solver, neutron transport and a blanket model, and after them transport, stability
limits, exhaust, the fuel cycle and structures. Until a release adds one of them, you
take it from an input or from another code. The editor, which is release 2, is a project
of its own with documentation of its own.

:::{card} [Next: Reference](../reference/index.md)

Look up any function, with its arguments, their units and what it returns.
:::
