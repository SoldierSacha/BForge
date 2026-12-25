# The notebook finds the smallest plant, with coils and a quench limit that have sources

Decided 2026-12-24, by the maintainer, for issue 45
(<https://github.com/SoldierSacha/BForge/issues/45>) and issue 120
(<https://github.com/SoldierSacha/BForge/issues/120>): the notebook of `examples/` changes
once, as the entry of 2026-12-22 on issue 104 in `docs/decisions/release-3.md` says, and takes
the quench limit as a requirement.

1. Its problem is the smallest plant with 1000 MW of net electric power. The major radius is
   minimized, with the minor radius following it at the notebook's aspect ratio. Free are the
   five variables that it had, the major radius from 15 to 30 m and `winding_pack_ratio` from
   0.3 to 1.5. The requirements are the six that it had, the quench limit, a `coil_coil_gap`
   of at least zero and the net power. The problem that it had would show little: by the
   maintainer's scratch figures it ends at 1429 MW with the new inputs, and the wall load
   alone holds it.
2. The dump is that of HSR50a: 6.4 kV, 86 kA, 2 s. The hot spot is 250 K with a
   `helium_fraction` of zero.
3. The peak field and the spacing come from the coils of W7-X at four times their size, by
   `coil_set_reference`. They are taken at the winding pack at which the problem ends, and not
   at the 0.5 m by 0.676 m of issue 120: solve, take the numbers there, and solve again until
   the sides stay within 1 cm. The numbers are written into the notebook with their source,
   since the coil files are not committed. The four numbers of the plasma boundary stay those
   of the preset, and the notebook says that its plant combines two coil sets.
4. The notebook says in its section 1 that the HELIAS 5-B point does not pass, at 107% of its
   critical current and 1.39 times the quench limit. Its section 3 says that the room between
   the plasma and the coils sets the size, and not the power, with a figure of the smallest
   major radius against the net power. Its section 4 checks the multiplier of the fluence
   limit, a number that can be moved.

A script prints the numbers, and a section of `docs/validation.md` records them:
[`validation-notebook-coils-and-quench-limit`](#validation-notebook-coils-and-quench-limit).
They were seen first, so that the section is a record and no validation.

The reasons are those of the two issues. The notebook took its peak field from the fit of
PROCESS's preset, which is below the peak field that the preset stores and below that of
coils that are at hand, and its design point did not meet the quench limit that its inputs
stated, which no published design supported. The entry of 2026-12-01 in
`docs/decisions/release-3.md` kept the quench limit out of the notebook until issue 45 was
answered.

## Item 3 of issue 118

Decided 2026-12-24, by the maintainer: the same pull request settles item 3 of issue 118
(<https://github.com/SoldierSacha/BForge/issues/118>). The notebook said that the field, the
coils and the radial build do not appear among the inputs that the net electric power
responds to. The temperature of the conductor does, with an elasticity of +0.109, because it
sets the power of the cryogenic plant.

## What the change found

Added 2026-12-25, with pull request 130: what the record has beyond the decision.

- With the numbers of issue 120 and of section 21.4 of `docs/validation.md` the smallest plant
  has a major radius of 21.08 m and makes 1000 MW, as the maintainer's scratch figures have
  it. With the numbers taken at the winding pack where the problem ends, after five passes, it
  has 21.01 m, with a winding pack of 0.335 m by 0.810 m, and makes 1059 MW: the 1000 MW do
  not hold it, and the beta limit does in their place. Sixteen random starts end there, and
  the plant is the same within 2 mm of major radius on three grids of the coils
  ([`validation-notebook-numbers-of-the-coils`](#validation-notebook-numbers-of-the-coils),
  [`validation-notebook-smallest-plant`](#validation-notebook-smallest-plant)).
- The notebook has a second set of six numbers, for the HELIAS 5-B point, taken at the
  winding pack of that point. The decision names one set. With the numbers of the smallest
  plant the plant has 13.7 T at the winding pack of the HELIAS 5-B point, 2.8% below the
  14.1 T of the coils, and the superconductor at 97% of its critical current, where the coils
  give 106% ([`validation-notebook-helias-point`](#validation-notebook-helias-point)). The
  notebook therefore says 106% and 1.39, where the decision has 107% and 1.39 from the
  numbers of issue 120.
- The passes go on until the sides of the winding pack stay within 0.1 mm, which takes five,
  numbered 0 to 4 in the record. Pass 2 meets the 1 cm of the decision.
- The three questions of issue 45 are answered in
  [`validation-notebook-questions-on-the-quench-limit`](#validation-notebook-questions-on-the-quench-limit).
