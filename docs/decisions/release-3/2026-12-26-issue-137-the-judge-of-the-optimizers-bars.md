# Issue 137: the judge of the optimizer's bars, settled before the next change

Decided 2026-12-26, by the maintainer: the six parts of issue 137 are settled in one pull
request of tooling, before the next change of the optimizer, with two things more. Tests are
added that fail for code which treats a variable within 1e-9 of a limit as on it, since such
copies of the refinement passed every test of `tests/test_active_set.py` (eighth and ninth
reviews of pull request 133). And the next bar is made shorter: the last took four and a half
hours of the maintainer's machine, the results of the state before are to be computed once and
kept in `output/`, only what changes is to be judged, and the aim is two hours at most.
[`validation-the-judge-after-issue-101`](#validation-the-judge-after-issue-101)
has the record of every entry below.

- Added 2026-12-27, with issue 137: what each part became.
  - Part 1. The two ends of a result whose old end is judged with its constraints moved to it
    are compared on the problem as posed, where the judge finds an exactly feasible point of
    it beside each. `shared` 15554, start 3, passes: its new end is 6.5e-12 lower as posed,
    where the moved problem had it 4.6e-9 higher. `shared` 23693, start 4, fails as it did,
    which is of the refinement: part 4 of issue 136.
  - Part 2. A point that the judge found beside the other end of a result, within 1e-7 of the
    point that this end is measured from and lower, is the point that this end is measured
    from.
  - Part 3. The form of the noise stays as the maintainer decided it on 2026-12-24
    (`2026-12-24-issue-101-saddles-verified-as-minima.md`), with a multiplier that has no
    bound. A result that passes by the rounding of the margins alone has a kind of its own
    and is listed, and the falls beside an end that count as none for the same reason are
    counted. No line of a bar is asked of them.
  - Part 4. For the point that it judges, the judge tries the floats up to two spacings
    either way of each variable where no step moves the point. The two results of `bent`
    that had no feasible point to be measured from are measured.
  - Part 5. The search for the point that the falls are measured from, within 1e-7, gives
    SLSQP the problem over its box as well, draws its lowest candidate back toward where its
    search ended as far as it is found feasible, and takes a lower point that a wider search
    finds within 1e-7.
  - Part 6. The examples say which of the two minima of the last one a result is at, by its
    variables. `is_the_model` asks its question at a second point too, 1e-4 from the old
    result, and is recorded. The table of the batteries gives its number of calls of kind C,
    and the script of the bar adds the numbers of all cases up.
  - The limits. Five tests are added. Of the eight lines of `src/bforge/_active_set.py` that
    ask whether a variable is on a limit, six now fail a test where they ask whether it is
    within 1e-9 of one, with either limit changed or both. The other two ask it of a point
    that `_on_limits` has just put on its limits, and cannot be told apart.
  - The bar. `validation/optimizer_left_results.py` keeps the result of the revision for
    every start, what the judge found beside a result that stays and how a result that left
    was judged, below `output/optimizer_kept/`, and a second run asks the judge only of what
    has changed.
- Answered 2026-12-27, in the maintainer's place, on the maintainer's word of 2026-12-26 that
  this pull request merges without waiting for an answer: the choices that the message left
  open. Each stands as it is built, until the maintainer confirms or changes it.
  - A result that passes by the rounding of the margins alone is listed and counted, and no
    number of them fails a bar. The issue asked that the point be settled, and the form of
    the noise is the maintainer's own.
  - A start from which the module of the revision raised an error, and from which the module
    that is checked out returns a result, fails no line. The review of the change for issues
    53, 109 and 122 had left the question for this pull request.
  - The precise search is that within 1e-7 alone, and the floats beside a point are tried for
    the point that the judge judges alone. Made for every search and every candidate, the
    judgement of seed 1 of `box` took three times the time of the processor, timed by hand
    with a script that is not in the repository.
  - A judgement that is kept is read again only for the same state of the scripts of the
    judge: the two scripts of the bars and every script of `validation/` that they take a
    function from, but two that decide nothing of a judgement (`JUDGE_FILES` of
    `validation/optimizer_kept.py`). A change of one of them makes every judgement again, and
    keeps the results of the revision. The judgement of a result that left is kept with what
    the refinement allows the margins to be off at its new end as well, which the judging
    takes from the module that is checked out. And a record keeps the judgements that its
    run needed, and no other.
  - The aim of two hours is missed for a first run, and the pull request merges with it
    missed. What is kept makes a second run of a case take seconds where the first took
    minutes: seven cases took 31 minutes together the first time and 59 seconds the second.
    It does not shorten what a first run has to judge of the results that changed. By the
    times measured for each kind of result, a first run of the cases of the last bar, with
    the 2,877 results that left or were saddles then, is estimated at 2 h 36 min to
    3 h 07 min against the four and a half hours that it took, and a second run at one
    hour. Neither was run. Of each, 38 minutes are the batteries, the recoveries and the runs
    of the coil cases, as that bar took them.
  - The results of the state before are kept by the first run against a revision. For the
    next bar that run is made once its cases are fixed, which the plan of the change that
    it is for does.
