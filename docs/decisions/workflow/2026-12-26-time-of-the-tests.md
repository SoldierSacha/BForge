# The time of the tests: a basis built once, compiled programs kept, and smaller tests

Decided 2026-12-26, by the maintainer, with the answers on pull requests 131 and 132.
Nobody had measured what those two cost to compile. By the maintainer's count the GitHub
job for Python 3.14 took 36 minutes on `main` at `6ce2832`, 61 on `346b038` and 76 on
`e996548`. The test files that `main` had already went from 2,148 s to 3,650 s there,
because the traced program of `stellarator_coils` grew from 18,239 steps to 31,072, and
`tests/test_edge_derivatives.py` takes 12 to 15 minutes. The two pull requests were not
held for it. The pull request after them makes three changes, and the fourth section
gives the times.

## 1. The basis of a curve is built once

`_harmonic_basis` gives the terms of a Fourier series on the uniform grid of a curve. It
depends on three numbers and on the precision that JAX computes in, and it was built
again at every use, inside every program that JAX traced. It is now built outside the
traced program, under `jax.ensure_compile_time_eval`, and `functools.lru_cache` keeps the
32 results that were used last, so that a traced program takes the basis as a constant.

A result is looked up by the three numbers, each with its type, and by the precision. So
a number that is given as an array without dimensions names the result of the number in
it, `True` is not taken for 1, and a basis that is built while a caller has the 64 bits
turned off is not the one that later calls are given. The review found the last: the
first form of the change looked a result up by the three numbers alone, and after one
call with 32 bits the position of a curve of five terms of up to 15 m at seven points
was right to 5.5e-7 m only, where it is right to 7.1e-15 m on `main` and now.

The traced program of `stellarator_coils` on the eight coils of `tests/test_coils.py`
has 15,158 steps in place of 31,072, and that of the gradient of a weighted sum of its
results 30,695 in place of 46,609. On those coils every value, compiled or not, and the
compiled gradient are the same bit for bit. On a set of fifty coils, five of 64 points
in half of each of five field periods, the values are the same bit for bit too, and the
compiled gradient differs by rounding, by 2.1e-15 of its largest entry.

Both sets have 64 points a coil. Where the number of points is not a power of two, a
compiled result can change by rounding. On `main` a compiled program built the basis for
itself, and for some numbers of points it built another one than a call without
compilation does. On the Mac of section 4, with 13 terms, that is so for 11, 13, 48, 96,
100, 160, 192 and 300 of the eighteen numbers from 5 to 300 that were tried, and in 112
of the 1,248 entries of the terms themselves at 96 points. An entry of the terms that
differs is the next 64-bit number, and for 16 of the 2,080 entries at 160 points the next
but one: the difference is 1.1e-16 at the most. Now a compiled program takes the basis of
the call without compilation. With 96 points in place of 64, 12 of 58 arrays differ from
`main`, by up to 1.4e-15 of their largest entry. The 58 are the position, the curvature
and the torsion of one curve and the 26 results of the eight coils, each with and without
compilation. Those that differ are compiled, but for `closed_line_residue` and
`magnetic_field_strength`, which differ without compilation too: `stellarator_coils`
compiles its search for the magnetic axis in every case. `coil_set_reference` compiles
its evaluation of the coils in every case, and `optimize` the objective, the margins and
their derivatives by which it finds its optimum, so that what they return can change in
the same way. That was not measured.

## 2. A run of the tests keeps the programs that JAX compiles

`conftest.py` points JAX's own store of compiled programs (`jax_compilation_cache_dir`,
with its two lower limits at zero) at a folder outside the repository, one for every
checkout of a machine. It needs no new dependency.

- Two runs must not share a folder. JAX writes a program in place, and a run that read
  one that another run had half written would warn, which pytest takes as an error. So
  each run has a folder of its own, filled at its start with links to the programs that
  earlier runs left, and it moves the programs that it compiled back one by one when it
  ends. A run that was interrupted moves nothing, and a later run removes the folder of
  a run that was killed.
- The store does not grow without end: a program is removed 30 days after it was
  written, and the oldest are removed beyond 4 GiB. `conftest.py` does this itself,
  because the bound that JAX offers (`jax_compilation_cache_max_size`) needs the package
  `filelock`.
- Programs of another JAX, another Python and another processor are kept apart. JAX
  gives a program the same name whatever the processor. Under Python 3.14 it compresses
  a program with `zstd`, and under an earlier Python without the package `zstandard`
  with `zlib`, and it names both alike.
- The store is not used where `CI` is set. The machines of GitHub may differ in their
  processor, and a program is compiled for the processor that it is compiled on.

## 3. Two of the slowest tests of the two pull requests are smaller

- `test_frame_is_nan_where_its_numerator_is_within_the_bound_of_the_docstring` drew its
  300 curves in fifteen shapes, and JAX compiles for each shape. It draws them in four,
  and takes 5 s in place of 11 s. The nine mutants of the bound that it has to catch, in
  the frame, in the strain of a tape and in the bend radius, still fail it.
- The integrals that the tests of the quench limit compare with are made by QUADPACK,
  which asks for the integrand several hundred times for one integral, one temperature
  at a time: 399, 609 and 756 times in three integrals that were counted. The integrand
  is compiled. The tests of `tests/test_quench.py` that take 2 s or more take 22 s
  together in place of 71 s.

The walk of `tests/test_edge_derivatives.py` is left as it is. Each of its cases
differentiates a public function in both modes, and most of its time goes into compiling
those derivatives, which section 2 saves in a repeated run: its tests of 2 s or more took
142 s together in a first run with the store and 52 s in a repeated one. Its slowest
case, the reference numbers of coils without a magnetic axis, evaluates the whole
assembly, which is small already: two coils of 16 points in half of one field period,
and a boundary of 4 by 2 points.

## 4. The times

All on one Mac of 12 cores and 18 GB, with JAX 0.12.1 and Python 3.14, each run alone of
its kind but beside the work of other sessions, at a load average of 3 to 8. The time
is the one that pytest prints for the whole suite. The processor time is that of pytest
with everything it started, from `/usr/bin/time`, to 10 s. Where the run was part of a
run of all checks, the 32 s of the other checks are taken off.

| The tree | Store | Tests | Time | Processor time |
|---|---|---|---|---|
| `main` at `97a5a03` | none | 4,831 | 2,284 s, and 2,307 s in a second run | 3,750 s in the second run |
| with section 1 | none | 4,833 | 2,088 s | not taken |
| with sections 1 and 3 | none | 4,833 | 1,998 s | 3,390 s |
| with sections 1 to 3, a first run | empty | 4,852 | 1,523 s | 2,370 s |
| with sections 1 to 3, a repeated run | as the first run left it | 4,852 | 878 s | 1,150 s |

The first run left 38,273 programs of 185 MiB in the store, and the repeated run added
none. The second run of `main` was made from a copy of its tree without the folder of
git, in which the one test that asks git for a revision fails at once.

A first run is shorter with the store too, because one run asks for the same program
more than once. In its first run `tests/test_coil_set.py` asked for 3,871 programs and
read 743 of them back, and took 40.6 s in place of 57.1 s without the store.

On GitHub the store is off, so that a run there gains from sections 1 and 3 alone. The
jobs of one commit differ by more than that there: on `e405e13`, whose tree is that of
`main` before these changes, the five test jobs took 67, 68, 82, 106 and 116 minutes, and
on `97a5a03`, which has the same tree, 89, 94, 103, 104 and 108.

## 5. What the maintainer asked to be told

With the request the maintainer said to come back only if a value changes by more than
rounding, or if a check cannot pass without being silenced. Neither is so. Values change by
rounding alone, as section 1 says, and no check is silenced. The times that section 4 gives
for the Mac are the runs of the session that made the change, and no reviewer repeated them.

Decided 2026-12-28, by the maintainer, on the report of pull request 139.

- The last sentence of section 5 is corrected as the report proposed. It said of all the
  times of section 4 what holds of those for the Mac: the minutes of the test jobs on
  GitHub are GitHub's runs. The third round of the review, the last that was allowed, had
  found it. The fix-checker alone reads the commit that corrects it, and that is no
  further round.
- The message of commit d1a3d15 stays as it is. The same round found it too wide: what it
  says of an entry of the basis holds of the entries of the terms themselves, as section 1
  says.
- The changes by rounding are accepted, and so are the times that no reviewer repeated. The
  optimization of section 19.2 of `docs/validation.md` runs again in any case, as step 0 of
  the plan for issue 128.
- The pull request merges when GitHub's checks have passed.

Added 2026-12-29, with the pull request that runs GitHub's test jobs in parts. Sections 2
and 4 say that the store is not used where `CI` is set, and that it is off on GitHub. It
is used there too now where `BFORGE_COMPILED_PROGRAMS` names a folder, and each test job
on GitHub names one of its own, which is gone with the job:
`docs/decisions/workflow/2026-12-28-github-test-jobs-in-parts.md`. Nothing is kept from
one job or run to another, as before.

