# GitHub's test jobs run in parts

Decided 2026-12-28, by the maintainer, after pull request 139. In the last 14 runs of
the checks on GitHub the slowest test job took 61 to 131 minutes. The test job is split
into parts that run side by side, under these conditions:

- every test runs in exactly one part, and a check says so;
- the coverage of the parts is joined before the 100% is asked;
- `all-checks` stays the one required check;
- no new dependency, and at most 16 jobs in a run, because GitHub's free plan allows 20 at
  a time over all repositories of the account;
- a store of compiled programs within one job if that still helps, with nothing shared
  between jobs or runs;
- 45 minutes at most for the slowest job, as the aim.

Added 2026-12-29, with the pull request that builds it.

1. **A part is made of whole test files.** The option `--part K/N` of `conftest.py` runs
   the K-th of N parts. The files are dealt out from the one that takes longest down,
   each to the part that is lightest so far, by a table of the seconds that the twenty
   longest took in one run, `_FILE_SECONDS`. Whole files, so that the tests of a file
   compile the programs that they share in one of the jobs of their row alone. A weight that is out of date
   costs balance and nothing else. On the Mac
   of pull request 139, on `main` with that pull request and without the store, the
   suite took 1,986 s in one run, and its three parts 643, 568 and 563 s. The runs were
   made in a copy of the files outside the repository, in which the two tests that ask
   git for a revision cannot pass, and the runs of the parts held 27 tests of this
   change that the one run did not.
2. **A run has 16 jobs:** `lint`, `all-checks`, and 14 test jobs. Five rows of three
   parts would be 17, so four rows have three parts and one has two. The row with two
   is Python 3.14 with the locked dependencies, which was the fastest of the five over
   the 15 runs before this change: 66 minutes on average, where the others took 71 to
   88.
3. **The check is `tools/check_test_parts.py`,** which the `lint` job runs for two and
   for three parts. It collects the tests once without the option and once for each
   part, with pytest itself, and fails if a test is in no part, in two, or in a part
   alone. Its six collections take under a minute on that Mac.
4. **`all-checks` joins the coverage.** A part asks for no coverage and keeps what it
   measured in a file, which the job hands on as an artifact of the run. `all-checks`
   joins the files of each row with the Python of that row, since the branches that a
   Python records are its own, and asks of each row the 100% of `pyproject.toml`. The
   two actions that hand the files on, `actions/upload-artifact` and
   `actions/download-artifact`, are GitHub's own, beside `actions/checkout`. They are
   no dependency of the package, and Dependabot keeps them as it keeps the others.
   Tried on the Mac before the first run on GitHub, with the files that the three runs
   of point 1 left and with `coverage` alone installed: the parts cover 80%, 94% and 95%
   each, and 100% joined.
5. **A job keeps the programs that JAX compiles, for itself.** On the Mac a part with a
   fresh store of its own took 510, 466 and 437 s, about a fifth less than without one.
   The store of `conftest.py` was off wherever `CI` is set. It is now on there too
   where `BFORGE_COMPILED_PROGRAMS` names a folder, and a test job names one in the
   folder that GitHub removes with the job. Nothing is shared between jobs or runs.
