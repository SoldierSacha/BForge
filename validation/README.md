# Validation against reference codes

BForge is compared with SIMSOPT and with PROCESS. Neither is a dependency, and nothing
here runs in the tests or in CI. `docs/validation.md` records each comparison, and the
tests hold the numbers that the reference code printed.

## Setting up

```bash
tools/setup_reference.sh
```

This installs SIMSOPT and PROCESS at their pinned versions into `.reference/`, which
git ignores, and makes `.reference/papers/` for the sources of `validation/papers.md`.
The versions are at the top of the script and in sections 1 and 4 of
`docs/validation.md`.

## Running a comparison

1. Write the case and its tolerance into `docs/validation.md` first. A tolerance that is
   set after the result is known makes the comparison a consistency check, and the
   document must then call it one.
2. Put the script in this directory. It prints what the reference code computes and
   takes nothing from `bforge`.
3. Run it with the reference code's interpreter, for example
   `.reference/simsopt_env/bin/python validation/simsopt_tape_strain.py`.
4. Copy the printed numbers into the test, with a comment that names the script and the
   section, and assert the tolerance of step 1.
5. Record the result in `docs/validation.md`.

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
| `process_rebco.py` | PROCESS | 8.2 |
| `process_quench.py` | PROCESS | 11.3 |
