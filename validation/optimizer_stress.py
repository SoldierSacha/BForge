"""Four batteries of ``optimize`` on nonlinear problems, for section 13.2.

Run it from the root of the repository, with the family, the first seed and the one
after the last::

    uv run python -W ignore validation/optimizer_stress.py convex 0 150

The families are ``convex``: a convex cost with exponentials, within a ball and beside
a plane, and now and then on another plane; ``nonconvex``: a sum of sines, between two
spheres and below a curved surface; ``degenerate``: a convex cost with a constraint that
repeats a limit, the same constraint three times, more constraints through one point
than there are variables, or an equality through a corner of the limits; and
``large``: six to twelve variables whose costs differ in steepness by up to 1e6.

A converged result must be feasible to 1e-6, must not be lowered by more than 1e-7 of
its cost by SciPy's SLSQP or trust-constr started from it, and, where there are no
equalities, no random point near it may be feasible and clearly lower. A result that is
not converged is flagged where SciPy finds a feasible optimum. Each seed draws its own
problem, so the problems do not depend on the version of ``bforge`` that is run. The
script prints a line for each flagged seed, then the number of each kind of result.

This was a scratch script of pull request 12 of release 1, rewritten here with the
order of its random draws kept: a seed names the same problem as it did then.
"""

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from optimizer_problems import NamedModel
from scipy.optimize import Bounds, NonlinearConstraint, minimize

import bforge

Function = Callable[[jax.Array], jax.Array]
Relation = tuple[Function, str, float]
RANGES = {
    "at_least": (0.0, np.inf),
    "at_most": (-np.inf, 0.0),
    "equal_to": (0.0, 0.0),
}


@dataclass(frozen=True)
class Problem:
    """A problem of one family, in physical variables."""

    cost: Function
    """The minimized quantity."""
    constraints: list[Relation]
    """Each constraint as a quantity, a relation and a bound."""
    lower: NDArray[np.float64]
    """The lower limit of each variable."""
    upper: NDArray[np.float64]
    """The upper limit of each variable."""
    start: NDArray[np.float64] | None
    """Where to start, or None for the middle of the limits."""
    is_convex: bool
    """Whether the problem has a single minimum."""


def solve_with_bforge(problem: Problem) -> tuple[bforge.OptimizationResult, NDArray[np.float64]]:
    """Run ``optimize`` on a problem and return its result and its final variables."""
    names = [f"v{index}" for index in range(problem.lower.size)]
    models = {"cost": NamedModel(names, problem.cost)}
    constraints = []
    for index, (function, relation, bound) in enumerate(problem.constraints):
        models[f"g{index}"] = NamedModel(names, function)
        constraints.append(getattr(bforge, relation)(f"g{index}", float(bound)))
    variables = {
        name: (float(low), float(high))
        for name, low, high in zip(names, problem.lower, problem.upper, strict=True)
    }
    start = None
    if problem.start is not None:
        start = {name: float(value) for name, value in zip(names, problem.start, strict=True)}
    result = bforge.optimize(
        bforge.assemble(models), "cost", variables, constraints=constraints, start=start
    )
    return result, np.array([float(result.values[name]) for name in names])


def scipy_constraints(constraints: list[Relation]) -> list[NonlinearConstraint]:
    """Write the constraints in the form SciPy takes, with their gradients from JAX."""
    written = []
    for function, relation, bound in constraints:
        low, high = RANGES[relation]
        written.append(
            NonlinearConstraint(
                lambda point, function=function: float(function(jnp.asarray(point))),
                low + bound,
                high + bound,
                jac=lambda point, function=function: np.asarray(
                    jax.grad(function)(jnp.asarray(point))
                ),
            )
        )
    return written


def is_feasible(point: NDArray[np.float64], problem: Problem, tolerance: float) -> bool:
    """Tell whether a point is within the limits and meets every constraint, to a tolerance."""
    if np.any(point < problem.lower - tolerance) or np.any(point > problem.upper + tolerance):
        return False
    for function, relation, bound in problem.constraints:
        value = float(function(jnp.asarray(point)))
        allowed = tolerance * max(1.0, abs(bound))
        if relation == "at_least" and value < bound - allowed:
            return False
        if relation == "at_most" and value > bound + allowed:
            return False
        if relation == "equal_to" and abs(value - bound) > allowed:
            return False
    return True


def polish(
    problem: Problem, start: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float] | None:
    """Return the lowest feasible end of SLSQP and of trust-constr from a point, or None."""

    def value(point: NDArray[np.float64]) -> float:
        return float(problem.cost(jnp.asarray(point)))

    def gradient(point: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(jax.grad(problem.cost)(jnp.asarray(point)))

    best = None
    methods = (
        ("SLSQP", {"ftol": 1e-15, "maxiter": 500}),
        ("trust-constr", {"gtol": 1e-12, "xtol": 1e-14, "maxiter": 2000}),
    )
    for method, options in methods:
        found = minimize(
            value,
            np.clip(start, problem.lower, problem.upper),
            jac=gradient,
            method=method,
            bounds=Bounds(problem.lower, problem.upper),
            constraints=scipy_constraints(problem.constraints),
            options=options,
        )
        if is_feasible(found.x, problem, 1e-9) and (best is None or found.fun < best[1]):
            best = (found.x, float(found.fun))
    return best


def sample_lower(
    problem: Problem, point: NDArray[np.float64], generator: np.random.Generator
) -> tuple[float, float] | None:
    """Look for a feasible random point near a result that is clearly lower.

    Only for problems without equalities. Returns the largest fall found and its
    radius, or None.
    """
    if any(relation == "equal_to" for _, relation, _ in problem.constraints):
        return None
    cost = float(problem.cost(jnp.asarray(point)))
    span = problem.upper - problem.lower
    worst = None
    for radius in (1e-1, 1e-2, 1e-3, 1e-4):
        offsets = generator.uniform(-1, 1, size=(1000, point.size))
        samples = np.clip(point + radius * span * offsets, problem.lower, problem.upper)
        values = np.asarray(jax.vmap(problem.cost)(jnp.asarray(samples)))
        for index in np.argsort(values)[:20]:
            fall = cost - values[index]
            if fall <= 1e-9 * (abs(cost) + 1.0) * 1e3 * radius:
                break
            if is_feasible(samples[index], problem, 0.0):
                if worst is None or fall > worst[0]:
                    worst = (float(fall), radius)
                break
    return worst


def convex_family(seed: int) -> Problem:
    """Draw a problem of the ``convex`` family."""
    generator = np.random.default_rng(1000 + seed)
    size = int(generator.integers(2, 6))
    factor = generator.normal(size=(size, size))
    curvature = jnp.asarray(factor.T @ factor / size + 0.2 * np.eye(size))
    rates = jnp.asarray(generator.normal(size=(3, size)))
    target = jnp.asarray(generator.uniform(-1, 1, size=size))

    # Written as the scratch script wrote it: the gradient that JAX derives depends, in its
    # last digits, on how the expression is written.
    def cost(point: jax.Array) -> jax.Array:
        return 0.5 * (point - target) @ curvature @ (point - target) + 0.3 * jnp.sum(
            jnp.exp(rates @ point - 1.0)
        )

    lower = -generator.uniform(0.5, 2.0, size=size)
    upper = generator.uniform(0.5, 2.0, size=size)
    constraints: list[Relation] = []
    centre = jnp.asarray(generator.uniform(-0.5, 0.5, size=size))
    radius = generator.uniform(0.3, 1.5)
    if generator.random() < 0.7:
        constraints.append((lambda point: jnp.sum((point - centre) ** 2), "at_most", radius**2))
    normal = jnp.asarray(generator.normal(size=size))
    if generator.random() < 0.6:
        relation = str(generator.choice(["at_least", "at_most"]))
        bound = float(normal @ centre + generator.uniform(-0.3, 0.3) * radius)
        constraints.append((lambda point: normal @ point, relation, bound))
    if generator.random() < 0.25 and size > 2:
        other = jnp.asarray(generator.normal(size=size))
        constraints.append((lambda point: other @ point, "equal_to", float(other @ centre)))
    return Problem(cost, constraints, lower, upper, None, True)


def nonconvex_family(seed: int) -> Problem:
    """Draw a problem of the ``nonconvex`` family."""
    generator = np.random.default_rng(2000 + seed)
    size = int(generator.integers(2, 5))
    rates = jnp.asarray(generator.normal(size=(4, size)) * 2.0)
    phases = jnp.asarray(generator.uniform(0, 6.28, size=4))
    target = jnp.asarray(generator.uniform(-1, 1, size=size))

    def cost(point: jax.Array) -> jax.Array:
        return jnp.sum(jnp.sin(rates @ point + phases)) + 0.1 * jnp.sum((point - target) ** 2)

    lower = -generator.uniform(0.5, 2.0, size=size)
    upper = generator.uniform(0.5, 2.0, size=size)
    constraints: list[Relation] = []
    if generator.random() < 0.6:
        bound = float(generator.uniform(0.05, 0.5))
        constraints.append((lambda point: jnp.sum(point**2), "at_least", bound))
    if generator.random() < 0.6:
        bound = float(generator.uniform(0.6, 2.0))
        constraints.append((lambda point: jnp.sum(point**2), "at_most", bound))
    normal = jnp.asarray(generator.normal(size=size))
    if generator.random() < 0.4:
        bound = float(generator.uniform(0.0, 1.0))
        constraints.append(
            (lambda point: normal @ point + 0.3 * jnp.sin(3.0 * point[0]), "at_most", bound)
        )
    start = None if generator.random() < 0.5 else generator.uniform(lower, upper)
    problem = Problem(cost, constraints, lower, upper, start, False)
    if start is not None and not is_feasible(start, problem, 0.0):
        problem = Problem(cost, constraints, lower, upper, None, False)
    return problem


def _degenerate_constraints(generator: np.random.Generator, kind: int, size: int) -> list[Relation]:
    """Draw the constraints of one of the four kinds of the ``degenerate`` family."""
    if kind == 0:
        return [
            (lambda point: point[0], "at_most", 1.0),
            (lambda point: point[1], "at_least", -1.0),
        ]
    if kind == 1:
        normal = jnp.asarray(generator.normal(size=size))
        bound = float(generator.uniform(-0.5, 0.5))
        return [
            (lambda point: normal @ point, "at_most", bound),
            (lambda point: normal @ point, "at_most", bound),
            (lambda point: 3.0 * (normal @ point), "at_most", 3.0 * bound),
        ]
    if kind == 2:
        corner = jnp.asarray(generator.uniform(-0.6, 0.6, size=size))
        constraints: list[Relation] = []
        for _ in range(size + 2):
            normal = jnp.asarray(generator.normal(size=size))
            constraints.append(
                (lambda point, normal=normal: normal @ (point - corner), "at_most", 0.0)
            )
        return constraints
    weights = jnp.asarray(np.abs(generator.normal(size=size)) + 0.2)
    return [(lambda point: weights @ point, "equal_to", float(jnp.sum(weights)))]


def degenerate_family(seed: int) -> Problem:
    """Draw a problem of the ``degenerate`` family, its kind given by the seed."""
    generator = np.random.default_rng(3000 + seed)
    size = int(generator.integers(2, 5))
    target = jnp.asarray(generator.uniform(-2.5, 2.5, size=size))
    weights = jnp.asarray(generator.uniform(0.5, 3.0, size=size))

    def cost(point: jax.Array) -> jax.Array:
        return jnp.sum(weights * (point - target) ** 2)

    constraints = _degenerate_constraints(generator, seed % 4, size)
    return Problem(cost, constraints, -np.ones(size), np.ones(size), None, True)


def large_family(seed: int) -> Problem:
    """Draw a problem of the ``large`` family."""
    generator = np.random.default_rng(4000 + seed)
    size = int(generator.integers(6, 13))
    factor = generator.normal(size=(size, size))
    curvature = jnp.asarray(factor.T @ factor / size + 0.05 * np.eye(size))
    target = jnp.asarray(generator.uniform(-3, 3, size=size))
    steepness = jnp.asarray(10.0 ** generator.uniform(0, 6, size=size))

    # Written as the scratch script wrote it, as in `convex_family`.
    def cost(point: jax.Array) -> jax.Array:
        return (
            0.5
            * (steepness * (point - target))
            @ curvature
            @ (steepness * (point - target))
            / jnp.max(steepness)
        )

    constraints: list[Relation] = []
    for _ in range(int(generator.integers(0, 4))):
        normal = jnp.asarray(generator.normal(size=size))
        relation = str(generator.choice(["at_least", "at_most"]))
        bound = float(generator.uniform(-0.5, 0.5))
        constraints.append((lambda point, normal=normal: normal @ point, relation, bound))
    return Problem(cost, constraints, -np.ones(size), np.ones(size), None, True)


FAMILIES: dict[str, Callable[[int], Problem]] = {
    "convex": convex_family,
    "nonconvex": nonconvex_family,
    "degenerate": degenerate_family,
    "large": large_family,
}


def converged_flags(
    problem: Problem, point: NDArray[np.float64], cost: float, seed: int
) -> list[str]:
    """Return what is wrong with a converged result."""
    flags = []
    scale = abs(cost) + 1.0
    if not is_feasible(point, problem, 1e-6):
        flags.append("CONVERGED_BUT_INFEASIBLE")
    refined = polish(problem, point)
    if refined is not None and refined[1] < cost - 1e-7 * scale:
        moved = np.max(np.abs(refined[0] - point) / (problem.upper - problem.lower))
        flags.append(f"IMPROVABLE by {cost - refined[1]:.3g} moving {moved:.3g}")
    lower = sample_lower(problem, point, np.random.default_rng(seed))
    if lower is not None:
        flags.append(f"SAMPLE_LOWER drop {lower[0]:.3g} at radius {lower[1]:g}")
    return flags


def refused_flags(
    problem: Problem, point: NDArray[np.float64], cost: float, seed: int, message: str
) -> list[str]:
    """Return what is wrong with a result that is not converged, if SciPy finds an optimum."""
    refined = polish(problem, point)
    span = problem.upper - problem.lower
    if (
        refined is not None
        and abs(refined[1] - cost) <= 1e-7 * (abs(cost) + 1.0)
        and np.max(np.abs(refined[0] - point) / span) < 1e-5
    ):
        return [f"REFUSED_AT_OPTIMUM ({message})"]
    has_solution = refined is not None
    if problem.is_convex:
        others = [
            polish(
                problem, np.random.default_rng(seed + index).uniform(problem.lower, problem.upper)
            )
            for index in range(3)
        ]
        has_solution = has_solution or any(other is not None for other in others)
    return [f"REFUSED, a feasible optimum exists ({message})"] if has_solution else []


def main() -> None:
    """Run the family and range of seeds that the command line names."""
    family, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    counts = {"problems": 0, "converged": 0, "flagged": 0}
    started = time.time()
    for seed in range(first, last):
        problem = FAMILIES[family](seed)
        result, point = solve_with_bforge(problem)
        cost = float(result.values["cost"])
        counts["problems"] += 1
        if result.converged:
            counts["converged"] += 1
            flags = converged_flags(problem, point, cost, seed)
        else:
            flags = refused_flags(problem, point, cost, seed, result.message)
        if flags:
            counts["flagged"] += 1
            sys.stdout.write(
                f"{family} seed={seed} n={point.size} m={len(problem.constraints)} "
                f"nit={result.iteration_count} :: {'; '.join(flags)}\n"
            )
    sys.stdout.write(
        f"SUMMARY {family} seeds {first}-{last}: {counts}, {time.time() - started:.0f} s\n"
    )


if __name__ == "__main__":
    main()
