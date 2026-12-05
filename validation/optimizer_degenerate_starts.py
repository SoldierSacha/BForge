"""The degenerate-start battery of the refinement, for section 13.3 of ``docs/validation.md``.

Run it from the root of the repository, for one kind of problem at a time::

    uv run python -W ignore validation/optimizer_degenerate_starts.py curved
    uv run python -W ignore validation/optimizer_degenerate_starts.py mixed

Each run draws 1200 problems of `optimizer_problems.degenerate_start_problem` and
refines each from six starts within 1e-6 of its degenerate stationary point, with at
most 300 steps. A converged result is flagged if SLSQP, with a feasibility slack of
1e-9, finds a lower point within 1e-2, 1e-3 and 1e-4 of it. The flag draws from the
same random stream as the problems, so the problems that follow a flag depend on the
version of ``bforge`` that is run: the numbers of section 13.3 are those of the commit
it names.

The script prints the number of results of each kind, then for every flagged result
what the judge without slack of ``optimizer_oracle.py`` finds, then the first problem
that reaches the limit on the number of steps. A third and a fourth argument give
another seed and another number of problems.
"""

import collections
import sys

import numpy as np
from numpy.typing import NDArray
from optimizer_oracle import independent_multipliers, judge, lowest_with_slack
from optimizer_problems import (
    DEGENERATE_OFFSETS,
    QuadraticProblem,
    degenerate_start_problem,
    start_beside,
)

from bforge._active_set import MESSAGE_LIMIT, Refinement, refine

STEP_LIMIT = 300
WIDE_RADII = (1.0e-7, 3.0e-7, 1.0e-6, 3.0e-6, 1.0e-5, 1.0e-4, 1.0e-3)


def is_flagged(
    problem: QuadraticProblem, point: NDArray[np.float64], generator: np.random.Generator
) -> bool:
    """Tell whether SLSQP with slack finds lower points within 1e-2, 1e-3 and 1e-4."""
    cost = problem.cost(point)
    size = 1.0 + float(np.max(np.abs(problem.gradient(point))))
    if cost - lowest_with_slack(problem, point, 1.0e-2, generator, 16) <= 5.0e-6 * size:
        return False
    fall = cost - lowest_with_slack(problem, point, 1.0e-3, generator, 24)
    narrow_fall = cost - lowest_with_slack(problem, point, 1.0e-4, generator, 24)
    return bool(fall > 2.0e-8 * size and narrow_fall > 2.0e-10 * size)


def has_other_multipliers(
    problem: QuadraticProblem, result: Refinement, objective_scale: float
) -> bool:
    """Tell whether the multipliers of a result differ from those found independently."""
    expected, residual, is_independent = independent_multipliers(problem, result.point)
    largest = float(np.max(np.abs(expected), initial=0.0))
    return bool(
        is_independent
        and residual < 1.0e-5
        and not np.allclose(
            np.asarray(result.multipliers) * objective_scale,
            expected,
            rtol=1.0e-4,
            atol=1.0e-5 * (1.0 + largest),
        )
    )


def describe(problem: QuadraticProblem, start: NDArray[np.float64]) -> str:
    """Return the arrays of a problem and a start, as text that can be pasted."""
    parts = {
        "H": problem.curvature,
        "g": problem.slope,
        "A": problem.rates,
        "b": problem.bounds,
        "C": problem.bends,
        "is_equality": problem.is_equality,
        "start": start,
    }
    return "\n".join(f"    {name} = {values.tolist()}" for name, values in parts.items())


def judged(problem: QuadraticProblem, point: NDArray[np.float64]) -> str:
    """Return what the judge without slack finds around a flagged point."""
    verdict = judge(problem, point, np.random.default_rng(0), 40, 3000, WIDE_RADII)
    lower = [
        radius
        for radius, fall in zip(WIDE_RADII, verdict.falls, strict=True)
        if fall > 8.0 * verdict.noise
    ]
    falls = ", ".join(f"{fall:.1e}" for fall in verdict.falls)
    return (
        f"violation {problem.violation(point):.1e}, moved {verdict.moved:.1e} onto the "
        f"constraints, {verdict.polish:.1e} lower within 1e-7; falls {falls}; "
        f"noise {verdict.noise:.0e}; first lower exactly feasible point within "
        f"{lower[0] if lower else None}"
    )


def main() -> None:
    """Run the battery for the kind, the seed and the number of problems of the command line."""
    kind = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
    generator = np.random.default_rng(1000 + seed)
    counts: collections.Counter[str] = collections.Counter()
    lines = []
    slowest = None
    for number in range(count):
        problem, nice_point = degenerate_start_problem(generator, kind)
        for index, offset in enumerate(DEGENERATE_OFFSETS):
            start, objective_scale = start_beside(generator, nice_point, offset)
            result = refine(problem.scaled(), start.copy(), objective_scale, STEP_LIMIT)
            counts["converged" if result.converged else result.message] += 1
            if not result.converged:
                if result.message == MESSAGE_LIMIT and slowest is None:
                    slowest = f"problem {number}, start {index}:\n{describe(problem, start)}"
                continue
            point = np.asarray(result.point)
            if is_flagged(problem, point, generator):
                counts["flagged"] += 1
                lines.append(
                    f"problem {number}, start {index} (offset {offset:g}, {result.step_count} "
                    f"steps): {judged(problem, point)}"
                )
            counts["other multipliers"] += has_other_multipliers(problem, result, objective_scale)
    sys.stdout.write(f"{kind}, seed {seed}, {count} problems\n")
    for name, number in counts.most_common():
        sys.stdout.write(f"{number:6d}  {name}\n")
    sys.stdout.write("flagged results, as the judge without slack sees them:\n")
    sys.stdout.write("".join(f"  {line}\n" for line in lines))
    sys.stdout.write(f"first problem that reaches the limit of {STEP_LIMIT} steps: {slowest}\n")


if __name__ == "__main__":
    main()
