"""The refinement against itself at a revision: what converges, what no longer does, what moved.

It is the script of the bar of validation-what-ends-a-run-of-the-refinement in
``docs/validation.md``, for a change after which ``refine`` ends elsewhere than it did on many
starts, and of the bar of validation-one-definition-of-balanced, which asks of the ranges of
the multipliers besides. Run it from the root of the repository, with the revision to compare
with, a family of problems, the first seed and the one after the last::

    uv run python -W ignore validation/optimizer_gained_and_lost.py 5123edc tangled 600000 600200

The families and their starts are those of ``optimizer_left_results.py``. Every start is
refined with the module at the revision and with the module that is checked out, and each
pair of results is counted:

- whether it is the same in every number, as `is_the_same` of that script has it;
- whether each of the two is converged. A result is *lost* if it was converged at the
  revision and is not now, and *gained* the other way round;
- how far apart the two ends are, by the scaled variable that differs most. A result that
  is converged both times *moved* if that is more than 1e-7, the tolerance of a converged
  result;
- whether the cost at the new end is lower or higher than at the old one by more than 1e-9,
  the steps of each run, and whether each used every step that it was given.

Where a result is converged both times with every scaled variable at the same number, the
ends of the ranges of its multipliers are compared one by one (`ends_counted`): an end that
was ``nan`` and is a number, one that was a number and is ``nan``, and one that was a number
and is another number are each counted, and so is a result whose multipliers differ. The
ranges of another point are other ranges, and are not compared.

A result that was converged at the revision is judged only if it is lost or moved
(`is_lost_or_moved` of ``optimizer_before_after.py``). The judge is the one without slack of
section 13.7, as ``optimizer_left_results.py`` asks it (`new_ground`): with the constraints
moved to the result, it looks for a lower point within 1e-4. It is asked beside the old
result, and beside the new end where that is converged. A lost result is also started again,
at its new end, with the module of the revision: where that module stays there, not
converged, the run stopped at something that the revision has too. Where it leaves the new
end, the result is listed to be traced by hand.

On the first seeds of a run, 100 for the four families of issue 101 and 20 for the others
(`sampled_seeds`), the judge is asked beside every result that is converged, at the revision
and now, and once where the two are the same in every number. That gives the share of
converged results with a lower point within 1e-4: among those that were converged at the
revision, among those that are gained, and among all that are converged now. A search that
fails, or that has no feasible point to measure from, shows no lower point: it is counted
apart, also among the results that are gained, where it counts as nothing lower in the share
of the line.

A sampled result that is converged now with a lower point within 1e-4, where the result of
the revision was not converged or had none, is one that makes the share among all the
converged results larger. Each is listed with what the cost first rises by on the straight
way from the point that the judge measures from to a lower point that it kept (`least_rise`):
by the maintainer's answer of 2026-12-30, which the record has, a lower point for which the
cost first rises on that way counts as another minimum. Those for which the cost is not shown
to rise first are counted.

In the four families a start that is a saddle by the numbers drawn must not be verified at
the start, and a start from which the module that is checked out alone raises an error fails:
the script exits with an error for either. Everything else that a run gives is counted, and
the counts end in one line that ``total`` reads.

The result of the revision for every start and what the judge found are kept below
``output/optimizer_kept/`` (``optimizer_kept.py``), in a folder of this script's own, and a
second run reads them as ``optimizer_left_results.py`` reads its own.

``total`` adds up the counts of the outputs of the families, each kept in a file, and says
whether the lines of the bar are met by them (`lines_met`). The results that are lost and
gained are counted over all outputs together. The share with a lower point is taken in the
four families of issue 101 and in the older ones apart, since a change that makes more
results of the first converge raises a share over both together for that alone: in each,
the share among the results that are gained is not to be larger than among those that were
converged at the revision. The share among all that are converged now is reported beside
it. No end of a range that was a number is to be another number at the same point. A file
that has the table of ``optimizer_before_after.py`` for a ``moved:`` comparison is added as
it stands: its calls of the batteries count among the results that were converged, lost and
gained, and their ranges are not compared here::

    uv run python validation/optimizer_gained_and_lost.py total box.log tangled.log table.log
"""

import collections
import json
import re
import sys
from fractions import Fraction
from itertools import batched
from multiprocessing import Pool
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from optimizer_before_after import KINDS, MOVED_BEYOND, distance, is_lost_or_moved
from optimizer_differential import PROCESS_COUNT, STEP_LIMIT, load
from optimizer_exact_bound import exact
from optimizer_kept import SEEDS_IN_A_FILE, Store, fingerprint, folder_of
from optimizer_left_results import (
    JUDGE_STATE,
    LOWER,
    NOTHING,
    Ground,
    Posed,
    Refined,
    ground_as_kept,
    ground_from_kept,
    is_the_same,
    judged_once,
    new_ground,
    posed_for_leaving,
    posed_mark,
    refined,
    result_as_kept,
    result_from_kept,
)
from optimizer_problems import BENT_WAY_FAMILY, SMALL_MULTIPLIER_FAMILIES, QuadraticProblem
from optimizer_turned_results import FAMILIES

from bforge import _active_set

# A difference of the cost at the two ends of a result that is counted as lower or higher.
COST_DIFFERENCE = 1.0e-9
# The seeds, from the first of a run, on which every converged result is judged.
SAMPLED_FOUR, SAMPLED_OTHERS = 100, 20
# The bar: at most one result lost in this many that were converged, and this many gained
# for each one lost.
CONVERGED_FOR_A_LOSS = 200
GAINED_FOR_A_LOSS = 10
# The line of an output that ``total`` reads.
COUNTS = "counts: "
# The name of the folder of what this script keeps, beside those of the families.
KEPT = "gained_and_lost"
# The groups that the outputs of a bar are counted in: two of families, in each of which the
# share of line 3 is taken, and the batteries. The header of a run names its family.
FOUR, OLDER, BATTERIES = "the four families of issue 101", "the older families", "the batteries"
HEADER = re.compile(r"^(\w+), seeds \d+ to \d+, against ", re.MULTILINE)

STARTS = "starts"
SAME = "the same in every number"
BEFORE = "converged at the revision"
NOW = "converged now"
LOST = "lost"
GAINED = "gained"
MOVED = "converged both times and more than 1e-7 apart"
NEAR = "converged both times and changed within 1e-7"
NEITHER = "converged neither time and changed"
JUDGED = "judged, being lost or moved"
GOES_ON = "lost, and the module of the revision leaves the new end"
SADDLES = "saddles by the numbers drawn that are verified at the start"
RAISED_BOTH = "raised an error with both modules"
RAISED_BEFORE = "raised an error with the module of the revision alone"
RAISED_NOW = "raised an error with the module that is checked out alone"
SAMPLED_BEFORE = "sampled and converged at the revision"
SAMPLED_BEFORE_LOWER = "sampled and converged at the revision, with a lower point within 1e-4"
SAMPLED_BEFORE_UNSHOWN = "sampled and converged at the revision, with a search that shows nothing"
SAMPLED_NOW = "sampled and converged now"
SAMPLED_NOW_LOWER = "sampled and converged now, with a lower point within 1e-4"
SAMPLED_NOW_UNSHOWN = "sampled and converged now, with a search that shows nothing"
SAMPLED_GAINED = "sampled and gained"
SAMPLED_GAINED_LOWER = "sampled and gained, with a lower point within 1e-4"
SAMPLED_GAINED_UNSHOWN = "sampled and gained, with a search that shows nothing"
SAMPLED_NEWLY_LOWER = "sampled and converged now, with a lower point where the revision had none"
SAMPLED_NEWLY_DIRECT = (
    "sampled and converged now, with a lower point where the revision had none, for which the "
    "cost is not shown to rise first"
)
NEWLY_LOWER = "a lower point within 1e-4 now, and none at the revision"
ENDS_LOWER = "ends lower by more than 1e-9"
ENDS_HIGHER = "ends higher by more than 1e-9"
ENDS_FOUND = "ends of ranges at the same point that were not known and are numbers"
ENDS_UNKNOWN = "ends of ranges at the same point that were numbers and are not known"
ENDS_OTHER = "ends of ranges at the same point that were numbers and are other numbers"
MULTIPLIERS_OTHER = "converged both times at the same point with other multipliers"
STEPS_BEFORE = "steps at the revision"
STEPS_NOW = "steps now"
LIMIT_BEFORE = "runs that used every step at the revision"
LIMIT_NOW = "runs that used every step now"
FAILS = "FAILS"


class Account(NamedTuple):
    """What one start adds to the counts, and its line in the output if it has one."""

    counts: dict[str, int]
    line: str = ""


def sampled_seeds(family: str) -> int:
    """Return on how many seeds of a family, from the first, every converged result is judged."""
    return SAMPLED_FOUR if family in SMALL_MULTIPLIER_FAMILIES else SAMPLED_OTHERS


def counted(before: Refined, after: Refined, costs: tuple[float, float]) -> dict[str, int]:
    """Return what a pair of results adds to the counts, without what the judge finds.

    ``costs`` has the cost of the problem at the old end and at the new one.
    """
    is_same = is_the_same(before, after)
    was, is_now = bool(before.converged), bool(after.converged)
    is_far = distance(before, after) > MOVED_BEYOND
    return {
        STARTS: 1,
        SAME: is_same,
        BEFORE: was,
        NOW: is_now,
        LOST: was and not is_now,
        GAINED: is_now and not was,
        MOVED: was and is_now and is_far,
        NEAR: was and is_now and not is_same and not is_far,
        NEITHER: not was and not is_now and not is_same,
        JUDGED: is_lost_or_moved(before, after),
        ENDS_LOWER: costs[1] - costs[0] < -COST_DIFFERENCE,
        ENDS_HIGHER: costs[1] - costs[0] > COST_DIFFERENCE,
        STEPS_BEFORE: int(before.step_count),
        STEPS_NOW: int(after.step_count),
        LIMIT_BEFORE: before.step_count >= STEP_LIMIT,
        LIMIT_NOW: after.step_count >= STEP_LIMIT,
        **ends_counted(before, after),
    }


def ends_counted(before: Refined, after: Refined) -> dict[str, int]:
    """Return what became of the ends of the ranges of a result that stayed where it was.

    The ends are compared only where the result is converged both times with every scaled
    variable at the same number: the ranges of another point are other ranges. An end is
    counted where it was ``nan`` and is a number, where it was a number and is ``nan``, and
    where it was a number and is another number, an infinite end being a number here. With
    them, whether the multipliers of the two results differ.
    """
    names = (ENDS_FOUND, ENDS_UNKNOWN, ENDS_OTHER, MULTIPLIERS_OTHER)
    is_at_one_point = np.array_equal(np.asarray(before.point), np.asarray(after.point))
    if not (before.converged and after.converged and is_at_one_point):
        return dict.fromkeys(names, 0)
    old = np.asarray(before.multiplier_ranges, dtype=np.float64)
    new = np.asarray(after.multiplier_ranges, dtype=np.float64)
    was_unknown, is_unknown = np.isnan(old), np.isnan(new)
    is_other = not np.array_equal(np.asarray(before.multipliers), np.asarray(after.multipliers))
    return {
        ENDS_FOUND: int(np.sum(was_unknown & ~is_unknown)),
        ENDS_UNKNOWN: int(np.sum(~was_unknown & is_unknown)),
        ENDS_OTHER: int(np.sum(~was_unknown & ~is_unknown & (old != new))),
        MULTIPLIERS_OTHER: int(is_other),
    }


def ground_beside(
    case: Posed,
    result: Refined,
    objective_scale: float,
    seed: int,
    records: tuple[dict[str, Any], dict[str, Any]],
    name: str,
) -> Ground:
    """Return what the judge finds beside a converged result, read from a record or made.

    It is kept under ``name`` with the state of the judge and the fingerprint of the result,
    and read again only for both.
    """
    marks = {"judge": JUDGE_STATE, "of": fingerprint(result_as_kept(result))}
    kept = judged_once(
        records,
        name,
        marks,
        lambda: {"ground": ground_as_kept(new_ground(case.problem, result, objective_scale, seed))},
    )
    ground = ground_from_kept(kept["ground"])
    assert ground is not None
    return ground


def rise_before(
    problem: QuadraticProblem, origin: NDArray[np.float64], lower: NDArray[np.float64]
) -> tuple[Fraction, Fraction]:
    """Return how much lower the cost is at a point, and what it first rises by on the way there.

    The way is the straight one from ``origin``, and the numbers are rational, without
    rounding. The cost of a quadratic problem along the way is ``s t + q t**2 / 2`` above
    that at ``origin``, with ``t`` from 0 there to 1 at the point: it is lower at the point by
    ``-(s + q / 2)``. Where ``s`` is above zero and the point is lower, ``q`` is below zero
    and the cost first rises, by ``s**2 / (-2 q)``. Where ``s`` is not above zero it does not
    rise first, and the rise is zero. A point that is not lower has no rise that means
    anything.
    """
    step = exact(lower) - exact(origin)
    place = exact(origin) if problem.centre is None else exact(origin) - exact(problem.centre)
    curvature = exact(problem.curvature)
    slope = (curvature @ place + exact(problem.slope)) @ step
    bend = step @ curvature @ step
    rise = slope**2 / (-2 * bend) if slope > 0 and bend < 0 else Fraction(0)
    return -(slope + bend / 2), rise


def least_rise(problem: QuadraticProblem, ground: Ground) -> float:
    """Return the least that the cost first rises by on the straight way to a lower point.

    The ways are those of `rise_before`, from the point that the judge measures from to the
    lowest point that it kept, and to every other point that it kept which is lower by more
    than counts as none. Zero where the cost falls from the first along one of them, and
    ``nan`` where the judge kept no point to go to.
    """
    origin = ground.measured_from
    if origin is None or not ground.found:
        return float("nan")
    ways = [rise_before(problem, origin, place) for place in ground.found]
    largest = max(fall for fall, _ in ways)
    counts = Fraction(ground.counted_as_none)
    return float(min(rise for fall, rise in ways if fall == largest or fall > counts))


def stays_at(
    revision_module: Any, case: Posed, point: NDArray[np.float64], objective_scale: float
) -> bool:
    """Tell whether the module of the revision, started at a point, ends there not converged."""
    again = refined(revision_module, case.scaled(), point, objective_scale)
    return (
        not isinstance(again, str)
        and not again.converged
        and np.array_equal(np.asarray(again.point), np.asarray(point))
    )


def account_of(
    case: Posed,
    name: str,
    start: tuple[NDArray[np.float64], float],
    results: tuple[Refined, Refined],
    seed: int,
    is_sampled: bool,
    records: tuple[dict[str, Any], dict[str, Any]],
    revision_module: Any,
) -> Account:
    """Return what the results of one start add to the counts, and its line if it has one.

    ``results`` has the result of the revision and that of the module that is checked out,
    ``records`` what an earlier run kept of the start and the record that this run leaves.
    """
    point, objective_scale = start
    before, after = results
    costs = (
        case.problem.cost(np.asarray(before.point)),
        case.problem.cost(np.asarray(after.point)),
    )
    counts = counted(before, after, costs)
    is_at_start = bool(after.converged and np.array_equal(after.point, point))
    if case.is_saddle and is_at_start and not case.is_only_counted:
        return Account(counts | {SADDLES: 1}, f"{name}: {FAILS}: {SADDLES}\n")
    is_asked = is_sampled or counts[JUDGED]
    old = new = None
    if before.converged and is_asked:
        old = ground_beside(case, before, objective_scale, seed, records, "old")
    if after.converged and is_asked:
        if counts[SAME] and old is not None:
            new = old
        else:
            new = ground_beside(case, after, objective_scale, seed, records, "new")
    if is_sampled:
        counts |= {
            SAMPLED_BEFORE: old is not None,
            SAMPLED_BEFORE_LOWER: old is not None and old.kind == LOWER,
            SAMPLED_BEFORE_UNSHOWN: old is not None and old.kind not in (LOWER, NOTHING),
            SAMPLED_NOW: new is not None,
            SAMPLED_NOW_LOWER: new is not None and new.kind == LOWER,
            SAMPLED_NOW_UNSHOWN: new is not None and new.kind not in (LOWER, NOTHING),
            SAMPLED_GAINED: bool(counts[GAINED]),
            SAMPLED_GAINED_LOWER: bool(counts[GAINED]) and new is not None and new.kind == LOWER,
            SAMPLED_GAINED_UNSHOWN: bool(counts[GAINED])
            and new is not None
            and new.kind not in (LOWER, NOTHING),
        }
    way = ""
    has_lower = new is not None and new.kind == LOWER
    if is_sampled and has_lower and (old is None or old.kind != LOWER):
        assert new is not None
        rise = least_rise(case.problem, new)
        rises = f"first rises by {rise:.1e}" if rise > 0.0 else "is not shown to rise first"
        counts |= {SAMPLED_NEWLY_LOWER: 1, SAMPLED_NEWLY_DIRECT: not rise > 0.0}
        way = f"{name}: {NEWLY_LOWER}: on the straight way to it the cost {rises}\n"
    if not counts[JUDGED]:
        return Account(counts, way)
    away = distance(before, after)
    beside_old = "" if old is None else f"; beside the old result: {old.kind}"
    beside_new = "" if new is None else f"; beside the new end: {new.kind}"
    told = (
        f"the cost changes by {costs[1] - costs[0]:+.1e}, {away:.1e} away, in "
        f"{before.step_count} and {after.step_count} steps{beside_old}{beside_new}"
    )
    if after.converged:
        return Account(counts, f"{name}: moved: {told}\n{way}")
    stays = stays_at(revision_module, case, np.asarray(after.point), objective_scale)
    counts |= {GOES_ON: not stays}
    from_there = "stays there" if stays else "leaves it: to be traced"
    return Account(
        counts,
        f"{name}: lost: {after.message}; {told}; from the new end the module of the revision "
        f"{from_there}\n",
    )


def sorted_seed(
    arguments: tuple[str, str, int, bool, list[dict[str, Any]]],
) -> tuple[list[Account], list[dict[str, Any]]]:
    """Return what each start of one seed adds to the counts, and the record to keep of each.

    The last argument has the records that are kept of the starts, in their order, or fewer.
    The result of the revision is read from the record of a start that has the mark of its
    problem (`posed_mark`), and the start is refined with the module of the revision where
    there is none.
    """
    revision, family, seed, is_sampled, kept = arguments
    case = posed_for_leaving(family, seed)
    revision_module = load(f"git:{revision}")
    accounts, records = [], []
    for index, start in enumerate(case.starts):
        name = f"{family} {seed}/{index}"
        mark = posed_mark(case, index)
        earlier = kept[index] if index < len(kept) and kept[index].get("posed") == mark else {}
        record = {"posed": mark}
        if "before" in earlier:
            record["before"] = earlier["before"]
        else:
            record["before"] = result_as_kept(refined(revision_module, case.scaled(), *start))
        before = result_from_kept(record["before"])
        after = refined(_active_set, case.scaled(), *start)
        if isinstance(before, str) and isinstance(after, str):
            accounts.append(Account({STARTS: 1, RAISED_BOTH: 1}))
        elif isinstance(after, str):
            accounts.append(
                Account({STARTS: 1, RAISED_NOW: 1}, f"{name}: {FAILS}: {RAISED_NOW}: {after}\n")
            )
        elif isinstance(before, str):
            accounts.append(Account({STARTS: 1, RAISED_BEFORE: 1, NOW: after.converged}))
        else:
            accounts.append(
                account_of(
                    case,
                    name,
                    start,
                    (before, after),
                    seed,
                    is_sampled,
                    (earlier, record),
                    revision_module,
                )
            )
        records.append(record)
    return accounts, records


def counted_family(
    revision: str, family: str, first: int, last: int
) -> tuple[collections.Counter[str], Path]:
    """Sort every start of the seeds of a family, list what is listed, and return the counts.

    With them comes the folder that the records of the starts are kept in.
    """
    counts: collections.Counter[str] = collections.Counter()
    store = Store(folder_of(revision, f"{KEPT}/{family}"))
    with Pool(PROCESS_COUNT) as pool:
        for block in batched(range(first, last), SEEDS_IN_A_FILE):
            read = [store.of(seed) for seed in block]
            jobs = [
                (revision, family, seed, seed < first + sampled_seeds(family), records)
                for seed, records in zip(block, read, strict=True)
            ]
            for seed, (accounts, records) in zip(block, pool.imap(sorted_seed, jobs), strict=True):
                store.keep(seed, records)
                for account in accounts:
                    counts.update({name: int(number) for name, number in account.counts.items()})
                    sys.stdout.write(account.line)
    store.write()
    return counts, store.folder


def battery_counts(text: str) -> collections.Counter[str]:
    """Return the counts of the table of ``optimizer_before_after.py``, from its last row.

    That row adds up the calls of the batteries by the kinds of that script: a call that was
    converged and is not, one that is only now, and those that are both times, at the same
    point or at another.
    """
    rows = re.findall(r"^\| all \|(.*)\|$", text, re.MULTILINE)
    if len(rows) != 1:
        raise SystemExit(f"{len(rows)} rows of a table add up the calls of the batteries")
    calls, *by_kind = (int(cell) for cell in rows[0].split("|"))
    of_kind = dict(zip(KINDS, by_kind, strict=True))
    lost, gained = of_kind[KINDS[0]], of_kind[KINDS[1]]
    return collections.Counter(
        {
            STARTS: calls,
            BEFORE: lost + of_kind[KINDS[2]] + of_kind[KINDS[4]],
            NOW: gained + of_kind[KINDS[2]] + of_kind[KINDS[4]],
            LOST: lost,
            GAINED: gained,
        }
    )


def group_of(text: str) -> str:
    """Return the group that an output is counted in, by the family that its header names.

    An output without the header of a run of this script is a table of the batteries.
    """
    families = HEADER.findall(text)
    if not families:
        return BATTERIES
    if families[0] in SMALL_MULTIPLIER_FAMILIES:
        return FOUR
    if families[0] in FAMILIES:
        return OLDER
    raise SystemExit(f"the family {families[0]!r} is in no group of the bar")


def total_of(texts: list[str]) -> dict[str, collections.Counter[str]]:
    """Add up the counts of some outputs, group by group.

    The outputs are those of runs of this script, each with its line of counts, and tables of
    the batteries. A family, or the table, that is given twice would be counted twice: that
    stops the count.
    """
    totals: dict[str, collections.Counter[str]] = {}
    seen: set[str] = set()
    for text in texts:
        lines = [line for line in text.splitlines() if line.startswith(COUNTS)]
        if len(lines) > 1:
            raise SystemExit(f"{len(lines)} lines of one output give its counts")
        counts = json.loads(lines[0].removeprefix(COUNTS)) if lines else battery_counts(text)
        name = (HEADER.findall(text) or [BATTERIES])[0]
        if name in seen:
            raise SystemExit(f"two outputs are of {name}")
        seen.add(name)
        totals.setdefault(group_of(text), collections.Counter()).update(counts)
    return totals


def lines_met(totals: dict[str, collections.Counter[str]]) -> list[tuple[str, bool]]:
    """Return the lines of the bar that counts decide, each with whether it is met.

    Over all the groups together, at most one result in `CONVERGED_FOR_A_LOSS` that were
    converged is lost, and `GAINED_FOR_A_LOSS` are gained for each one lost. In each group of
    families, the share of the sampled results that are gained which have a lower point
    within 1e-4 is not larger than the share of those converged at the revision which have
    one. No saddle is verified at its start, no start raises an error now alone, and no end
    of a range that was a number is another number at the same point.
    """
    counts = sum(totals.values(), collections.Counter())
    lost, gained, before = counts[LOST], counts[GAINED], counts[BEFORE]
    lines = [
        (
            f"{lost} of the {before} results that were converged are lost, of which the bar "
            f"allows {before // CONVERGED_FOR_A_LOSS}",
            lost * CONVERGED_FOR_A_LOSS <= before,
        ),
        (
            f"{gained} are gained, and the bar asks for {GAINED_FOR_A_LOSS * lost}",
            gained >= GAINED_FOR_A_LOSS * lost,
        ),
    ]
    for group in (FOUR, OLDER):
        of_group = totals.get(group, collections.Counter())
        lower_before, sampled_before = of_group[SAMPLED_BEFORE_LOWER], of_group[SAMPLED_BEFORE]
        lower_gained, sampled_gained = of_group[SAMPLED_GAINED_LOWER], of_group[SAMPLED_GAINED]
        lines.append(
            (
                f"in {group}, {lower_gained} of the {sampled_gained} sampled results that are "
                f"gained have a lower point within 1e-4, and {lower_before} of the "
                f"{sampled_before} that were converged at the revision",
                lower_gained * sampled_before <= lower_before * sampled_gained,
            )
        )
    return [
        *lines,
        (
            f"{counts[SADDLES]} saddles by the numbers drawn are verified at the start",
            counts[SADDLES] == 0,
        ),
        (
            f"{counts[RAISED_NOW]} starts raise an error with the module that is checked out alone",
            counts[RAISED_NOW] == 0,
        ),
        (
            f"{counts[ENDS_OTHER]} ends of ranges that were numbers are other numbers at the "
            "same point",
            counts[ENDS_OTHER] == 0,
        ),
    ]


def reported(totals: dict[str, collections.Counter[str]]) -> list[str]:
    """Return what is reported of the sampled results and is no line of the bar.

    For each group of families and for both together, how many of all the sampled results
    that are converged have a lower point within 1e-4, now and at the revision: a result
    that was converged and is converged elsewhere counts in the first, and not among the
    gained of `lines_met`. With that, how many of the results that are converged now have a
    lower point where the result of the revision had none, and for how many of those the
    cost is not shown to rise first on the straight way to it.
    """
    four = totals.get(FOUR, collections.Counter())
    older = totals.get(OLDER, collections.Counter())
    return [
        f"reported, in {name}: of all the sampled results that are converged now, "
        f"{counts[SAMPLED_NOW_LOWER]} of {counts[SAMPLED_NOW]} have a lower point within "
        f"1e-4, and of those converged at the revision {counts[SAMPLED_BEFORE_LOWER]} of "
        f"{counts[SAMPLED_BEFORE]}; {counts[SAMPLED_NEWLY_LOWER]} have one now where the "
        f"result of the revision had none, and for {counts[SAMPLED_NEWLY_DIRECT]} of them "
        "the cost is not shown to rise first on the straight way to it\n"
        for name, counts in ((FOUR, four), (OLDER, older), ("both", four + older))
    ]


def total(paths: list[str]) -> None:
    """Add up the outputs of the cases of the bar and say whether its lines are met.

    The first line names the outputs that are counted, by their families: whether they are
    all the cases of a bar is for the reader of that line to see.
    """
    texts = [Path(name).read_text() for name in paths]
    totals = total_of(texts)
    names = [(HEADER.findall(text) or [BATTERIES])[0] for text in texts]
    sys.stdout.write(f"counted, {len(names)} outputs: {', '.join(names)}\n")
    counts = sum(totals.values(), collections.Counter())
    for name, number in sorted(counts.items()):
        sys.stdout.write(f"{number:9d}  {name}\n")
    lines = lines_met(totals)
    for line, is_met in lines:
        sys.stdout.write(f"{'met' if is_met else FAILS}: {line}\n")
    sys.stdout.write("".join(reported(totals)))
    sys.stdout.write(
        f"{counts[GOES_ON]} lost results are to be traced by hand: the module of the revision "
        "leaves their new end\n"
    )
    if not all(is_met for _, is_met in lines):
        raise SystemExit(1)


def main() -> None:
    """Run a family of the command line, or add up the outputs of some."""
    if sys.argv[1] == "total":
        total(sys.argv[2:])
        return
    revision, family, first, last = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    families = (*FAMILIES, *SMALL_MULTIPLIER_FAMILIES, BENT_WAY_FAMILY)
    if family not in families:
        raise SystemExit(f"no family {family!r}: one of {', '.join(families)}")
    load(f"git:{revision}")
    counts, folder = counted_family(revision, family, first, last)
    sys.stdout.write(f"{family}, seeds {first} to {last - 1}, against {revision}:\n")
    sys.stdout.write(f"kept in {Path(*folder.parts[-5:])}\n")
    for name, number in sorted(counts.items()):
        sys.stdout.write(f"{number:9d}  {name}\n")
    sys.stdout.write(COUNTS + json.dumps(dict(sorted(counts.items()))) + "\n")
    if counts[SADDLES] or counts[RAISED_NOW]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
