# Decisions of release 1: the plant spine

The scope of release 1 was decided on 2026-11-24. Each later entry is dated.
`docs/investigation.md` has the direction of the project and, in its section 13, the
decisions that hold for every release.

- The stellarator configuration is an input, as in PROCESS: a few numbers from a
  published configuration, around which the plant is sized.
- Impurity line radiation is left out, because it needs atomic data tables, so
  radiation is underestimated.
- Tritium breeding is assumed, not computed.
- The confinement enhancement factor is an input.
- Release 1 is six pull requests: fusion power; confinement, limits and plasma
  power balance; model assembly and optimizer; radial build, magnets and shielding;
  plant power balance and cost; the assembled plant with its validation. It was
  five until 2026-11-27, when the validation was given a pull request of its own.
- Added 2026-11-27: of the magnet limits, release 1 has the peak field on the coils
  and the critical current density of the superconductor. Protection against a
  quench, the stored magnetic energy and the stress in the coils wait for release
  3. Until then nothing but the critical current limits the current density, so a
  design should also carry an `at_most` constraint on
  `superconductor_current_density`, at a value known to be buildable.
- Added 2026-12-01: pull request 7 of release 3 computes the protection against a
  quench. A design now states
  `at_most("superconductor_current_density", "quench_current_density_limit")`, and the
  cap of the entry above is no longer needed. `docs/decisions/release-3.md` has the
  model.
- Added 2026-11-27: the neutron fluence at the coils is the fit that PROCESS takes
  from ITER shielding calculations of 1990, for which no primary source was found.
  It is a fit for steel shields, for which PROCESS gives no range (corrected
  2026-11-30: this entry called it a fit for thick shields). It is there to give the
  shield thickness a lower limit until release 5.
- Added 2026-11-29: the fluence at the coils is computed with the peaked wall load,
  `neutron_wall_load` with its `wall_load_peaking`, where PROCESS takes the average
  wall load. The choice is deliberately conservative. With the peaking of 1.6 of the
  presets of PROCESS the fluence is 1.6 times that of PROCESS (section 9.6 of
  `docs/validation.md`).
- Added 2026-11-27: the plant power balance sums the terms that PROCESS sums, with
  every neutron multiplied in the blanket. The heat that the cryogenic plant
  removes and its efficiency are inputs, because the constants of the heat loads in
  PROCESS could not be traced to a source. Until releases 3 and 5 compute that
  heat, the cryogenic power does not respond to the coils or the shield in an
  optimization.
- Added 2026-11-27: the cost model is the generic reactor of Sheffield, as
  Sheffield and Spong state it for a stellarator (DOI 10.13182/FST15-161), in US
  dollars of 2010. The 2015 cost model of PROCESS is unpublished and does not run
  for stellarators, and its 1990 model rests on unpublished sources. A cost is
  therefore not comparable with a PROCESS run term by term.
- Added 2026-11-27: the last pull request validates release 1 end to end: the
  Stellaris design point from its published tables, a PROCESS run of its
  `helias_5b` input at a pinned commit with tolerances fixed in advance, and a
  notebook in `examples/` with the exact sensitivities of the net electric power
  to each requirement. PROCESS installs from its repository and is not a
  dependency.
- Added 2026-11-27: the validation is in `docs/validation.md`. Against PROCESS
  every compared quantity is within the tolerance fixed for it in advance, and the
  net electric power is 4% above. Against Stellaris the thermal energy is 14%
  above the published value, because the plant gives the helium ash the profile of
  the fuel, as PROCESS does, where the paper gives it that of the reaction rate. A
  model of the helium ash is left to a later release: it would make the plant a
  loop through the confinement time.
- Added 2026-11-27: in the assembled plant, `auxiliary_heating_power` is an input,
  the heating that the plant delivers, and `required_heating_power` is the heating
  that a steady plasma needs. A design constrains the second to be at most the
  first. Clipping the required power at zero inside the plant would put a kink in
  the gradients at ignition.
- Added 2026-11-29: `bremsstrahlung_power` takes the relativistic factor of Stott, Eq.
  (14), at the local temperature, as his Eq. (13) does. Over the profiles of the HELIAS
  5-B input it raises the radiation by 4.7% to 9.5% at central temperatures of 10 to 20
  keV. At the HELIAS 5-B point the plant then needs 3.0 MW of heating, where PROCESS
  finds the plasma ignited, and this is accepted. Stott's factor of 1.5 for ITER-98 is
  not taken: it calibrates his model to one design.
- Added 2026-11-29: the Sudo density limit takes the absorbed power, as Sudo et al.
  (1990) define its P (p. 12). In the plant it is the absorbed power of a steady state,
  the power lost by transport plus the bremsstrahlung, so it is too low where line or
  synchrotron radiation matters. ISS04 keeps the power lost by transport, the convention
  that release 1 adopted after Lion et al. (2021), although Yamada et al. (2005) define
  its P as the absorbed heating power. Section 1 of `docs/validation.md` compares the
  limit with that of PROCESS converted to the absorbed power, a conversion chosen after
  the result was known.
