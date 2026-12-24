"""The refinement against itself at a revision, with every result that leaves its point judged.

It is the bar of section 13.8 of ``docs/validation.md`` for a change of which points
``refine`` leaves. Run it from the root of the repository, with the revision to compare
with, a family of problems, the first seed and the one after the last::

    uv run python -W ignore validation/optimizer_left_results.py b879d2a tangled 0 1500

The families are those of ``optimizer_turned_results.py``, each seed with one problem and
six starts, and the four of issue 101, ``plain``, ``box``, ``saddle`` and ``two``
(`small_multiplier_problem`), each seed with one problem and its one start. Every start is
refined with the module at the revision and with the module that is checked out.

A result *leaves* if it was converged at the revision and is not the same in every number
now: the point, the multipliers and their ranges, the number of steps and the message, with
the message that the revision gives a verified result read as the one that the module gives
now. Every other result must be the same in every number. A result that leaves is judged
by the judge without slack of section 13.7, with its correction of 2026-12-24 (`searched`
of ``optimizer_turned_results.py``):

- the lowest exactly feasible point within 1e-7 of its new end is not above that within 1e-7
  of the old result by as much as counts as a fall: eight times the noise of the judge, which
  is that of the cost at either end and that of the margins there, times the most that the
  multipliers of the old result can be;
- where the judge finds no lower point within 1e-4 of the old result, the new end is lower
  than the old by as much as counts, and is listed apart, or it is converged and the judge
  finds no lower point within 1e-4 of it either, and is listed apart. Otherwise a right
  result is lost, and the result fails.

The old result is judged on the problem. Where it violates a constraint, within the
tolerance, and the judge fails or finds a lower point without a feasible point at hand
beside the result, it is judged on the problem with every constraint that it violates moved
to it, as in section 13.7, and both ends are then measured on that problem. Where the new end
is lower than the old by as much as counts, the result passes whatever is beside the old one,
and the judge is asked once, which tells the two kinds apart. Otherwise it is asked up to
three times, as in section 13.7. A search that fails and finds no lower point is taken to
have found nothing beside an old result, and not to have shown that nothing is lower beside
a new one: each is the reading that a result can fail by.

In the four families of issue 101 a start that is a saddle by the numbers drawn must not be
verified at the start. Where it is left it is counted, and nothing more is asked of it.

A start from which ``refine`` raises an error with both modules is listed and left out: that
is issue 109, an error of SciPy's ``least_squares`` where a start violates a constraint. One
from which it raises with one module alone fails.

Reported besides, and no condition: every new end that is converged is judged with the
constraints moved to it, and so is every result that stays converged on the first
`STAYING_SEEDS` seeds of a run. The script counts those with a lower point within 1e-4 and
gives the largest fall of each count.

``examples`` in the place of a revision runs the examples of section 13.8, whose least
values are known in closed form, with the module that is checked out::

    uv run python -W ignore validation/optimizer_left_results.py examples

`judged_call` judges one call of ``refine`` on any problem, by the quadratic model of the
problem at each of its two ends. ``optimizer_before_after.py`` asks it of every call of the
batteries that leaves.

The script exits with an error if the bar is not met.
"""

import collections
import sys
from multiprocessing import Pool
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from optimizer_before_after import EARLIER_VERIFIED
from optimizer_differential import PROCESS_COUNT, STEP_LIMIT, load
from optimizer_oracle import EPSILON, cost_noise, judge, margin_terms
from optimizer_problems import (
    SMALL_MULTIPLIER_FAMILIES,
    QuadraticProblem,
    small_multiplier_problem,
)
from optimizer_turned_results import (
    EFFORTS,
    FAMILIES,
    SAMPLE_COUNT,
    START_COUNT,
    Proof,
    feasible_beside,
    first_fall,
    has_searched,
    largest_multipliers,
    moved_to,
    posed,
    proof_of,
    searched,
)

import bforge
from bforge import _active_set

# The staying results of this many seeds, from the first of a run, are judged and counted.
STAYING_SEEDS = 100
# What the judge finds beside a point.
LOWER = "a lower point within 1e-4"
NOTHING = "no lower point within 1e-4"
UNDECIDED = "a search that failed, and no lower point"
NO_POINT = "no exactly feasible point to measure from"
# The kinds of a result that meet the bar, and those that do not, which begin with FAILS.
FAILS = "FAILS"
UNCHANGED = "the same in every number, converged or not"
CHANGED = "FAILS: was not converged, and is not the same in every number"
RAISED = "raised an error with both modules, which is issue 109"
RAISED_ONCE = "FAILS: raised an error with one of the two modules"
SADDLE_KEPT = "FAILS: a saddle by the numbers drawn, verified at the start"
SADDLE_LEFT = "left a start that is a saddle by the numbers drawn"
HAD_LOWER = "left a result that had a lower point within 1e-4"
FOR_LOWER = "left a result with no lower point within 1e-4, for a lower one"
FOR_AS_GOOD = "left a result with no lower point within 1e-4, for one that is as good"
HIGHER = "FAILS: left, and ends higher than the feasible point beside the old result"
LOST = "FAILS: left a result with no lower point within 1e-4, for one that is not as good"
UNMEASURED = "FAILS: left, and the judge has no feasible point to measure from"
MOVED_TO_IT = ", with the constraints moved to the old result"


class Ground(NamedTuple):
    """What the judge finds beside a point."""

    kind: str
    """One of `LOWER`, `NOTHING`, `UNDECIDED` and `NO_POINT`."""
    cost: float
    """The cost of the exactly feasible point that the falls are measured from, or ``nan``."""
    fall: float
    """The largest fall within a radius, or zero."""
    counted_as_none: float
    """The largest fall that would have counted as none: eight times the noise of the judge."""


class Finding(NamedTuple):
    """What one start gave."""

    kind: str
    case: str
    detail: str
    new_ground: Ground | None = None
    """What the judge finds beside the new end, if the result left and that end is converged."""
    stayed_ground: Ground | None = None
    """What it finds beside a result that stayed converged, if that was asked."""
    counted_as_none: float = 0.0
    """The largest fall that counted as none between the two ends of a result that left."""


class Posed(NamedTuple):
    """A problem, its starts, each with the scale of the cost, and whether the start is a saddle."""

    problem: QuadraticProblem
    starts: list[tuple[NDArray[np.float64], float]]
    is_saddle: bool


def posed_for_leaving(family: str, seed: int) -> Posed:
    """Return the problem of a seed and its starts, of any family of this script."""
    if family in SMALL_MULTIPLIER_FAMILIES:
        problem, least, rounding = small_multiplier_problem(np.random.default_rng(seed), family)
        return Posed(problem, [(np.full(problem.variable_count, 0.5), 1.0)], least < -rounding)
    case = posed(family, seed)
    return Posed(case.problem, case.starts, False)


def is_the_same(before: _active_set.Refinement, after: _active_set.Refinement) -> bool:
    """Tell whether two results are the same in every number, ``nan`` for ``nan``.

    The message that a revision before issue 101 gives a verified result is read as the one
    that the module gives now.
    """
    earlier = before.message.replace(EARLIER_VERIFIED, _active_set.MESSAGE_VERIFIED)
    return (
        before.converged == after.converged
        and earlier == after.message
        and before.step_count == after.step_count
        and all(
            np.array_equal(np.asarray(first), np.asarray(second), equal_nan=True)
            for first, second in (
                (before.point, after.point),
                (before.multipliers, after.multipliers),
                (before.multiplier_ranges, after.multiplier_ranges),
            )
        )
    )


def ground_of(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    proof: Proof,
    seed: int,
    efforts: tuple[int, ...] = EFFORTS,
) -> Ground:
    """Return what the judge finds beside a point of a problem, from its searches together."""
    verdict = searched(problem, point, proof, seed, efforts)
    if not verdict.is_feasible:
        return Ground(NO_POINT, float("nan"), 0.0, 0.0)
    counted_as_none = 8.0 * verdict.noise
    if first_fall(verdict) is not None:
        return Ground(LOWER, verdict.cost, max(verdict.falls), counted_as_none)
    kind = NOTHING if has_searched(verdict) else UNDECIDED
    return Ground(kind, verdict.cost, 0.0, counted_as_none)


def old_ground(
    problem: QuadraticProblem,
    point: NDArray[np.float64],
    proof: Proof,
    seed: int,
    efforts: tuple[int, ...],
) -> tuple[Ground, QuadraticProblem]:
    """Return what the judge finds beside an old result, and the problem that it was judged on.

    That is the problem, or the problem with every constraint that the result violates moved
    to it: where the result violates one and the judge fails, or finds a lower point with no
    feasible point at hand beside the result to measure from.
    """
    ground = ground_of(problem, point, proof, seed, efforts)
    is_adrift = ground.kind == LOWER and feasible_beside(problem, point, proof) is None
    if problem.violation(point) == 0.0 or not (ground.kind in (UNDECIDED, NO_POINT) or is_adrift):
        return ground, problem
    moved = moved_to(problem, point)
    return ground_of(moved, point, proof, seed, efforts), moved


def feasible_cost(
    problem: QuadraticProblem, point: NDArray[np.float64], proof: Proof, seed: int
) -> float:
    """Return the cost of the lowest exactly feasible point found within 1e-7 of a point.

    Once the point is on the constraints, as the judge measures from, or of the feasible
    point at hand beside it if that is lower. It is ``nan`` if there is none within 1e-6.
    """
    known = feasible_beside(problem, point, proof)
    generator = np.random.default_rng(seed)
    return judge(problem, point, generator, START_COUNT, SAMPLE_COUNT, (), known).cost


def what_counts(problem: QuadraticProblem, proof: Proof, ends: list[NDArray[np.float64]]) -> float:
    """Return the fall between two ends that counts as one: eight times the noise of the judge.

    The noise is that of the cost at either end, and eight rounding errors of the terms of
    each margin there times the most that its multiplier can be at the old result, whose proof
    is given (`largest_multipliers`).
    """
    largest = largest_multipliers(problem, proof)
    noises = [
        cost_noise(problem, end)
        + 8.0 * EPSILON * float(largest @ margin_terms(problem, end)[: largest.size])
        for end in ends
    ]
    return 8.0 * max(noises)


def kind_of_leaving(old: Ground, fall: float, counts: float, new: Ground | None) -> str:
    """Return the kind of a result that left, from what the judge found.

    ``old`` is what is beside the old result, ``fall`` how much lower the feasible point
    beside the new end is than that beside the old result, ``counts`` the fall that counts as
    one, and ``new`` what is beside the new end if that is converged.
    """
    if old.kind == NO_POINT or not np.isfinite(fall):
        return UNMEASURED
    if fall < -counts:
        return HIGHER
    if old.kind == LOWER:
        return HAD_LOWER
    if fall > counts:
        return FOR_LOWER
    return FOR_AS_GOOD if new is not None and new.kind == NOTHING else LOST


def judged_leaving(
    problem: QuadraticProblem,
    before: _active_set.Refinement,
    after: _active_set.Refinement,
    objective_scale: float,
    seed: int,
) -> tuple[str, str, Ground | None, float]:
    """Return the kind of a result that left, what was found, and the ground of its new end.

    With them comes the fall between its two ends that counted as none. The old result is
    first judged once. Where the new end is lower by as much as counts, that is all: the
    result passes whatever more searches would find. Otherwise the judge is asked as often as
    `searched` asks it.
    """
    old_point, new_point = np.asarray(before.point), np.asarray(after.point)
    proof = proof_of(problem, np.asarray(before.multipliers) * objective_scale, old_point)
    old, judged_on = old_ground(problem, old_point, proof, seed, EFFORTS[:1])
    nothing = proof_of(judged_on, np.zeros(problem.bounds.size), new_point)
    new_cost = feasible_cost(judged_on, new_point, nothing, seed)
    counts = what_counts(judged_on, proof, [old_point, new_point])
    if not old.cost - new_cost > counts:
        old, judged_on = old_ground(problem, old_point, proof, seed, EFFORTS)
        new_cost = feasible_cost(judged_on, new_point, nothing, seed)
        counts = what_counts(judged_on, proof, [old_point, new_point])
    new = new_ground(problem, after, objective_scale, seed) if after.converged else None
    kind = kind_of_leaving(old, old.cost - new_cost, counts, new)
    moved = MOVED_TO_IT if judged_on is not problem and not kind.startswith(FAILS) else ""
    beside = "not converged" if new is None else f"converged, with {new.kind}"
    detail = (
        f"the old result has {old.kind}, and the new end is lower by "
        f"{old.cost - new_cost:.1e}, where {counts:.0e} counts; it is {beside}, "
        f"{float(np.max(np.abs(new_point - old_point))):.1e} away"
    )
    return kind + moved, detail, new, counts


def new_ground(
    problem: QuadraticProblem, result: _active_set.Refinement, objective_scale: float, seed: int
) -> Ground:
    """Return what the judge finds beside a converged result, with the constraints moved to it."""
    point = np.asarray(result.point)
    proof = proof_of(problem, np.asarray(result.multipliers) * objective_scale, point)
    return ground_of(moved_to(problem, point), point, proof, seed)


def refined_twice(
    earlier: Any, scaled: Any, start: NDArray[np.float64], objective_scale: float
) -> tuple[list[_active_set.Refinement], list[str]]:
    """Refine a start with the module of the revision and with the one that is checked out.

    Returned are the results of those that returned one, the revision's first, and the
    errors of those that raised.
    """
    results, errors = [], []
    for module in (earlier, _active_set):
        try:
            results.append(module.refine(scaled, start.copy(), objective_scale, STEP_LIMIT))
        except ValueError as error:
            errors.append(str(error))
    return results, errors


def finding_of(
    case: Posed,
    name: str,
    start: tuple[NDArray[np.float64], float],
    before: _active_set.Refinement,
    after: _active_set.Refinement,
    seed: int,
    is_staying_judged: bool,
) -> Finding:
    """Return what became of the result of one start, which is given with the scale of its cost."""
    point, objective_scale = start
    is_at_start = bool(after.converged and np.array_equal(after.point, point))
    if case.is_saddle and is_at_start:
        return Finding(SADDLE_KEPT, name, after.message)
    if is_the_same(before, after):
        ground = None
        if is_staying_judged and after.converged:
            ground = new_ground(case.problem, after, objective_scale, seed)
        return Finding(UNCHANGED, name, "", stayed_ground=ground)
    if not before.converged:
        return Finding(CHANGED, name, f"{before.message} -> {after.message}")
    if case.is_saddle and np.array_equal(before.point, point):
        new = new_ground(case.problem, after, objective_scale, seed) if after.converged else None
        return Finding(SADDLE_LEFT, name, "", new)
    kind, detail, new, counts = judged_leaving(case.problem, before, after, objective_scale, seed)
    return Finding(kind, name, detail, new, counted_as_none=counts)


def findings(arguments: tuple[str, str, int, bool]) -> list[Finding]:
    """Return what each start of one seed gave."""
    revision, family, seed, is_staying_judged = arguments
    case = posed_for_leaving(family, seed)
    earlier = load(f"git:{revision}")
    found = []
    for index, start in enumerate(case.starts):
        name = f"{family} {seed}/{index}"
        results, errors = refined_twice(earlier, case.problem.scaled(), *start)
        if errors:
            found.append(Finding(RAISED if len(errors) == 2 else RAISED_ONCE, name, errors[0]))
        else:
            found.append(finding_of(case, name, start, *results, seed, is_staying_judged))
    return found


def counted(grounds: list[Ground]) -> str:
    """Return how many of some points have a lower point within 1e-4, and the largest fall."""
    lower = [ground.fall for ground in grounds if ground.kind == LOWER]
    unsure = sum(ground.kind in (UNDECIDED, NO_POINT) for ground in grounds)
    largest = f", by {max(lower):.1e} at the most" if lower else ""
    as_none = max((ground.counted_as_none for ground in grounds), default=0.0)
    return (
        f"{len(lower)} of {len(grounds)} have a lower point within 1e-4{largest}; "
        f"{unsure} more have a search that failed or no feasible point; "
        f"the largest fall that counted as none is {as_none:.1e}"
    )


def listed(finding: Finding) -> str:
    """Return the line of a finding, or nothing where the finding is only counted.

    A result that is unchanged, that left a saddle or that had a lower point is only counted,
    unless its new end is converged and the judge does not show that nothing is lower there.
    """
    ground = finding.new_ground
    is_counted = finding.kind in (UNCHANGED, SADDLE_LEFT, HAD_LOWER)
    if is_counted and (ground is None or ground.kind == NOTHING):
        return ""
    beside = ""
    if ground is not None:
        beside = f" Beside the new end: {ground.kind}, by {ground.fall:.1e}."
    return f"{finding.case}: {finding.kind}: {finding.detail}{beside}\n"


def model_at(problem: Any, point: NDArray[np.float64], objective_scale: float) -> QuadraticProblem:
    """Return the quadratic model of a problem of ``refine`` at a point, in scaled variables.

    Its cost is that of the problem less its value at the point, in the units of the problem,
    and its margins are those of the problem to second order. The sums of the magnitudes of
    the terms of the cost and of each margin at the point, as ``refine`` takes them, are the
    floors of those of the model: the model is rounded as the problem is, and not as its own
    terms, which vanish at the point.
    """
    expansion = _active_set._expand(problem, np.asarray(point, dtype=np.float64), objective_scale)
    return QuadraticProblem(
        curvature=expansion.hessian * objective_scale,
        slope=expansion.gradient * objective_scale,
        rates=expansion.jacobian,
        bounds=-expansion.margins,
        bends=expansion.margins_hessian,
        is_equality=np.asarray(expansion.is_equality, dtype=bool),
        centre=expansion.point,
        cost_floor=(abs(expansion.value) + expansion.value_terms) * objective_scale,
        margin_floors=expansion.margin_terms,
    )


def judged_call(
    problem: Any,
    before: _active_set.Refinement,
    after: _active_set.Refinement,
    objective_scale: float,
    seed: int,
) -> tuple[str, str]:
    """Return the kind of a call of ``refine`` that left, on any problem, and what was found.

    The judge takes quadratic problems. It is given the quadratic model of the problem at
    the old result, and the cost of the new end, which may be far from it, is taken from the
    problem itself: the least that the model is off by is that cost less the cost of the old
    result. For a quadratic problem the model is the problem. For any other a fall of third
    order within 1e-4 is not judged, and the detail says that the problem is not quadratic.
    """
    old_point, new_point = np.asarray(before.point), np.asarray(after.point)
    model = model_at(problem, old_point, objective_scale)
    proof = proof_of(model, np.asarray(before.multipliers) * objective_scale, old_point)
    old, judged_on = old_ground(model, old_point, proof, seed, EFFORTS)
    costs = [
        float(problem.objective_and_gradient(jnp.asarray(end))[0]) for end in (old_point, new_point)
    ]
    off_the_point = old.cost - judged_on.cost(old_point)
    fall = off_the_point + costs[0] - costs[1]
    counts = what_counts(judged_on, proof, [old_point])
    new = None
    if after.converged:
        of_the_end = model_at(problem, new_point, objective_scale)
        new = new_ground(of_the_end, after, objective_scale, seed)
    kind = kind_of_leaving(old, fall, counts, new)
    is_quadratic = is_the_model(problem, model, new_point, objective_scale)
    detail = (
        f"the old result has {old.kind}, and the new end is lower by {fall:.1e}, where "
        f"{counts:.0e} counts; the problem is {'quadratic' if is_quadratic else 'not quadratic'}"
    )
    return kind, detail


def is_the_model(
    problem: Any, model: QuadraticProblem, point: NDArray[np.float64], objective_scale: float
) -> bool:
    """Tell whether a problem has the second derivatives of its model at another point too."""
    other = model_at(problem, point, objective_scale)
    scale = float(np.max(np.abs(model.curvature), initial=0.0)) + float(
        np.max(np.abs(model.bends), initial=0.0)
    )
    difference = float(np.max(np.abs(other.curvature - model.curvature), initial=0.0)) + float(
        np.max(np.abs(other.bends - model.bends), initial=0.0)
    )
    return difference <= 1.0e-9 * scale


def main() -> None:
    """Run a family of the command line and say whether the bar is met, or run the examples."""
    if sys.argv[1] == "examples":
        examples()
        return
    revision, family, first, last = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    families = (*FAMILIES, *SMALL_MULTIPLIER_FAMILIES)
    if family not in families:
        raise SystemExit(f"no family {family!r}: one of {', '.join(families)}")
    load(f"git:{revision}")
    counts: collections.Counter[str] = collections.Counter()
    new_grounds: list[Ground] = []
    stayed_grounds: list[Ground] = []
    as_none = 0.0
    with Pool(PROCESS_COUNT) as pool:
        jobs = [
            (revision, family, seed, seed < first + STAYING_SEEDS) for seed in range(first, last)
        ]
        for found in pool.imap(findings, jobs):
            for finding in found:
                counts[finding.kind] += 1
                as_none = max(as_none, finding.counted_as_none)
                if finding.new_ground is not None:
                    new_grounds.append(finding.new_ground)
                if finding.stayed_ground is not None:
                    stayed_grounds.append(finding.stayed_ground)
                sys.stdout.write(listed(finding))
    sys.stdout.write(f"{family}, seeds {first} to {last - 1}, against {revision}:\n")
    for kind, number in counts.most_common():
        sys.stdout.write(f"{number:7d}  {kind}\n")
    stayed = (UNCHANGED, CHANGED, RAISED, RAISED_ONCE)
    left = sum(number for kind, number in counts.items() if kind not in stayed)
    failed = sum(number for kind, number in counts.items() if kind.startswith(FAILS))
    sys.stdout.write(f"new ends that are converged: {counted(new_grounds)}\n")
    sys.stdout.write(
        f"results that stay converged, on the first {min(STAYING_SEEDS, last - first)} seeds: "
        f"{counted(stayed_grounds)}\n"
    )
    sys.stdout.write(f"between the two ends of a result that left, {as_none:.1e} counted as none\n")
    sys.stdout.write(f"{left} results left or are saddles; {failed} results fail the bar\n")
    if failed:
        raise SystemExit(1)


class Example(NamedTuple):
    """A problem whose start passed the test for a minimum, and what is known of its least."""

    name: str
    functions: dict[str, Any]
    limits: dict[str, tuple[float, float]]
    bounded: tuple[str, ...]
    cost: float | None
    """The least cost, in closed form, or None where only a bound is known."""
    below: float
    """A cost that the result must be below: that of a feasible point that is known."""
    multipliers: tuple[tuple[float, ...], ...]
    """The sets of multipliers that the result may have, or none where they are not known."""


SMALL, LACKING, COUPLING = 4.2e-7, 1.0e-2, 1.0e-4
WIDE = (-0.5, 0.5)
EXAMPLES = [
    Example(
        "a curvature that a small coupling hides",
        {"cost": lambda a, b, q: -(b**2) / 2 + 1e-9 * a * b + q + a * q, "held": lambda q: q},
        {"a": WIDE, "b": WIDE, "q": WIDE},
        ("held",),
        -0.125 - 2.5e-10,
        -0.125,
        ((1.5,), (0.5,)),
    ),
    Example(
        "a bound with a small multiplier",
        {
            "cost": lambda u, v, w: (
                SMALL * v + (v + w) ** 2 / 2 - LACKING * u**2 / 2 + COUPLING * u * (v + w)
            ),
            "margin": lambda u, v: v - 0.95 * LACKING / SMALL * u**2 / 2,
        },
        {"u": WIDE, "v": WIDE, "w": WIDE},
        ("margin",),
        None,
        0.0,
        (),
    ),
    Example(
        "a slope along a level direction",
        {"cost": lambda z, q: 9e-8 * z + q + z * q, "held": lambda q: q},
        {"z": WIDE, "q": WIDE},
        ("held",),
        -4.5e-8,
        -4.4e-8,
        ((0.5,),),
    ),
    Example(
        "a bound that holds clearly only beside another",
        {
            "cost": lambda u, v, w: 5e-8 * w + v**2 / 2 + 0.5 * u * w,
            "first": lambda u, v, w: v - 0.5 * u * w / 5e-8,
            "second": lambda u, v, w: v + w - 1e7 * u**2,
        },
        {"u": WIDE, "v": WIDE, "w": WIDE},
        ("first", "second"),
        None,
        -1.0e-8,
        (),
    ),
    Example(
        "a slope past a limit that holds with the wrong sign",
        {"cost": lambda z, q: z - 9e-8 * q + z * q, "held": lambda z: z},
        {"z": WIDE, "q": (0.0, 0.5)},
        ("held",),
        -4.5e-8,
        -4.4e-8,
        ((1.5,),),
    ),
    Example(
        "a slope past an inequality that holds with the wrong sign",
        {"cost": lambda z, q: z - 9e-8 * q + z * q, "held": lambda z: z, "other": lambda q: q},
        {"z": WIDE, "q": WIDE},
        ("held", "other"),
        -4.5e-8,
        -4.4e-8,
        ((1.5, 0.0),),
    ),
]


def examples() -> None:
    """Run the examples of section 13.8 through ``optimize`` and compare each with what is known."""
    failed = 0
    for example in EXAMPLES:
        result = bforge.optimize(
            bforge.assemble(example.functions),
            "cost",
            example.limits,
            constraints=[bforge.at_least(name, 0.0) for name in example.bounded],
            start=dict.fromkeys(example.limits, 0.0),
        )
        cost = float(result.values["cost"])
        is_met = cost < example.below
        if example.cost is not None:
            is_met = is_met and result.converged and abs(cost - example.cost) <= 1e-9 * 0.125
        if example.multipliers:
            is_met = is_met and any(
                np.allclose(result.multipliers, known, rtol=1e-6, atol=1e-9)
                for known in example.multipliers
            )
        failed += not is_met
        sys.stdout.write(
            f"{'met  ' if is_met else 'FAILS'} {example.name}: converged {result.converged}, cost "
            f"{cost:.9e}, multipliers {tuple(float(value) for value in result.multipliers)}\n"
        )
    sys.stdout.write(f"{failed} of {len(EXAMPLES)} examples fail the bar\n")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
