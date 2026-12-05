"""Two batteries of ``optimize``, for section 13.2 of ``docs/validation.md``.

Run it from the root of the repository, with the first seed, the one after the last
and the family of problems::

    uv run python -W ignore validation/optimizer_assemblies.py 100 350 smooth
    uv run python -W ignore validation/optimizer_assemblies.py 5000 5150 polynomial

Each seed draws one problem. A ``smooth`` one has two to four variables, a quadratic
cost with an exponential added, and up to three constraints that are quadratic with a
sine added, a quarter of them equalities. Nothing in it is engineered to be degenerate.
A ``polynomial`` one has two or three variables, a quadratic cost and one to three
quadratic constraints with whole-number coefficients through points of a grid, now and
then two of them with the same gradient at the same point, and a start that is often on
such a point. In both, the variables have limits of very different sizes.

The result of ``optimize`` is checked against SciPy's SLSQP run on the same problem
from several starts, which takes nothing from ``bforge``. The script prints one line
for every seed that is not converged, or is converged where the check finds a
violation or a lower point, and then the number of results of each kind.
"""

import collections
import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

import bforge
from bforge import Assembly, Constraint

LOWER_LIMITS = [-5.0, 0.0, 2.0, 100.0, -1.0e3]
SPANS = [1.0, 10.0, 0.5, 1.0e3]
EXACT_FEASIBILITY = 1.0e-10
GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
CHECKED_RADII = (1.0e-3, 1.0e-2, 5.0e-2)


@dataclass(frozen=True)
class SmoothProblem:
    """A smooth problem in variables ``u`` scaled to run from 0 to 1.

    The cost is ``u H u / 2 + g u + s exp(w u)``. The value of constraint ``i`` is
    ``y Q[i] y / 2 + a[i] y + t[i] sin(v[i] u + phi[i])`` with ``y = u - p[i]``, and it
    is to equal its bound ``d[i]``, or to be at least it.
    """

    curvature: NDArray[np.float64]
    slope: NDArray[np.float64]
    exponential: tuple[float, NDArray[np.float64]]
    bends: NDArray[np.float64]
    rates: NDArray[np.float64]
    centres: NDArray[np.float64]
    bounds: NDArray[np.float64]
    sines: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
    is_equality: NDArray[np.bool_]

    def cost(self, point: NDArray[np.float64]) -> float:
        """Return the cost at a point."""
        size, rates = self.exponential
        quadratic = 0.5 * point @ self.curvature @ point + self.slope @ point
        return float(quadratic + size * np.exp(rates @ point))

    def gradient(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the gradient of the cost at a point."""
        size, rates = self.exponential
        return self.curvature @ point + self.slope + size * rates * np.exp(rates @ point)

    def margins(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the value of every constraint less its bound at a point."""
        sizes, rates, phases = self.sines
        offset = point[None, :] - self.centres
        quadratic = 0.5 * np.einsum("ij,ijk,ik->i", offset, self.bends, offset)
        linear = np.einsum("ij,ij->i", self.rates, offset)
        return np.asarray(quadratic + linear - self.bounds + sizes * np.sin(rates @ point + phases))

    def jacobian(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the gradient of every margin at a point, one row per constraint."""
        sizes, rates, phases = self.sines
        offset = point[None, :] - self.centres
        quadratic = np.einsum("ijk,ik->ij", self.bends, offset) + self.rates
        return np.asarray(quadratic + (sizes * np.cos(rates @ point + phases))[:, None] * rates)

    def violation(self, point: NDArray[np.float64]) -> float:
        """Return the largest violation of a constraint at a point."""
        margins = self.margins(point)
        violations = np.where(self.is_equality, np.abs(margins), np.maximum(-margins, 0.0))
        return float(np.max(violations, initial=0.0))

    def lowest_nearby(
        self,
        point: NDArray[np.float64],
        radius: float,
        generator: np.random.Generator,
        start_count: int = 12,
    ) -> float:
        """Return the lowest cost that SLSQP finds among feasible points within a radius.

        The runs start from the point and from random points of the box around it. An
        end counts if it violates no constraint by more than `EXACT_FEASIBILITY`.
        """
        lowest, highest = np.maximum(0.0, point - radius), np.minimum(1.0, point + radius)
        constraints = [
            {
                "type": "eq" if self.is_equality[row] else "ineq",
                "fun": lambda at, row=row: self.margins(at)[row],
                "jac": lambda at, row=row: self.jacobian(at)[row],
            }
            for row in range(self.bounds.size)
        ]
        best = float("inf")
        for number in range(start_count):
            start = lowest + generator.random(point.size) * (highest - lowest)
            with np.errstate(all="ignore"):
                found = minimize(
                    self.cost,
                    point.copy() if number == 0 else start,
                    jac=self.gradient,
                    bounds=list(zip(lowest, highest, strict=True)),
                    constraints=constraints,
                    method="SLSQP",
                    options={"ftol": 1.0e-15, "maxiter": 200},
                )
            end = np.clip(found.x, lowest, highest)
            if np.all(np.isfinite(end)) and self.violation(end) <= EXACT_FEASIBILITY:
                best = min(best, self.cost(end))
        return best


@dataclass(frozen=True)
class Statement:
    """A problem as ``optimize`` is given it: in variables with limits of their own."""

    problem: SmoothProblem
    lower: NDArray[np.float64]
    span: NDArray[np.float64]
    relations: list[str]
    start: NDArray[np.float64] | None


def polynomial_statement(generator: np.random.Generator) -> Statement:
    """Draw the polynomial problem of one seed. The order of the draws is part of it."""
    size = int(generator.integers(2, 4))
    kind = generator.integers(0, 3)
    drawn = generator.integers(-2, 3, size=(size, size)).astype(np.float64)
    curvature = drawn + drawn.T
    if kind == 0:
        curvature = np.zeros((size, size))
    elif kind == 1:
        factor = generator.integers(-2, 3, size=(size, size)).astype(np.float64)
        curvature = factor.T @ factor
    slope = generator.integers(-3, 4, size=size).astype(np.float64)
    count = int(generator.integers(1, 4))
    bends = np.zeros((count, size, size))
    for row in range(count):
        if generator.random() < 0.8:
            bend = generator.integers(-2, 3, size=(size, size)).astype(np.float64)
            bends[row] = bend + bend.T
            if generator.random() < 0.3:
                bends[row] = np.diag(np.diag(bends[row]))
    rates = generator.integers(-2, 3, size=(count, size)).astype(np.float64)
    centres = generator.choice(GRID, size=(count, size))
    bounds = generator.choice([0.0, 0.0, 0.0, 0.125, -0.125, 0.25, -0.25], size=count)
    is_equality = generator.random(count) < 0.25
    if count >= 2 and generator.random() < 0.15:
        rates[1], centres[1], bounds[1] = rates[0], centres[0], bounds[0]
    start = _polynomial_start(generator, centres)
    none = np.zeros(count)
    problem = SmoothProblem(
        curvature,
        slope,
        (0.0, np.zeros(size)),
        bends,
        rates,
        centres,
        bounds,
        (none, np.zeros((count, size)), none),
        is_equality,
    )
    lower, span = _polynomial_limits(generator, size)
    relations = _relations(generator, is_equality)
    return Statement(problem, lower, span, relations, start if generator.random() < 0.6 else None)


def _polynomial_start(
    generator: np.random.Generator, centres: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Draw the start of a polynomial problem: random, on the grid, or on or beside a centre."""
    size = centres.shape[1]
    kind = generator.integers(0, 4)
    if kind == 0:
        return np.asarray(generator.random(size))
    if kind == 1:
        return np.asarray(generator.choice(GRID, size=size))
    centre = centres[generator.integers(centres.shape[0])]
    if kind == 2:
        return np.asarray(centre.copy())
    return np.asarray(np.clip(centre + generator.choice([0, 1e-8, -1e-8, 1e-4], size=size), 0, 1))


def _polynomial_limits(
    generator: np.random.Generator, size: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw the lower limits and the spans of the variables of a polynomial problem."""
    kind = generator.integers(0, 3)
    if kind == 0:
        return np.zeros(size), np.ones(size)
    if kind == 1:
        lower = generator.choice([-5.0, 0.0, 2.0, 100.0], size=size)
        return lower, generator.choice([1.0, 10.0, 0.01, 1.0e3], size=size)
    lower = generator.choice([-1.0e6, 0.0, 3.0e-9], size=size)
    return lower, generator.choice([1.0e-9, 1.0e6, 1.0], size=size)


def _relations(generator: np.random.Generator, is_equality: NDArray[np.bool_]) -> list[str]:
    """Draw the relation of every constraint that is not an equality."""
    return [
        "equal_to" if equality else str(generator.choice(["at_least", "at_most"]))
        for equality in is_equality
    ]


def statement(generator: np.random.Generator) -> Statement:
    """Draw the smooth problem of one seed. The order of the draws is part of the battery."""
    size = int(generator.integers(2, 5))
    drawn = generator.normal(size=(size, size))
    curvature = 0.5 * (drawn + drawn.T) * generator.choice([0.0, 1.0, 1.0])
    if generator.random() < 0.3:
        curvature = drawn.T @ drawn
    slope = generator.normal(size=size) * 2
    count = int(generator.integers(0, 4))
    bends = np.zeros((count, size, size))
    for row in range(count):
        bend = generator.normal(size=(size, size))
        bends[row] = 0.5 * (bend + bend.T) * generator.choice([0.0, 1.0, 2.0])
    rates = generator.normal(size=(count, size)) * 2
    centres = generator.random((count, size))
    bounds = generator.normal(size=count) * 0.2
    is_equality = generator.random(count) < 0.25
    exponential_size = float(generator.choice([0.0, 0.3, -0.3, 1.0]))
    exponential_rates = generator.normal(size=size)
    sine_sizes = generator.choice([0.0, 0.2, 0.5], size=count)
    sine_rates = generator.normal(size=(count, size)) * 3
    sine_phases = generator.random(count) * 6
    problem = SmoothProblem(
        curvature,
        slope,
        (exponential_size, exponential_rates),
        bends,
        rates,
        centres,
        bounds,
        (sine_sizes, sine_rates, sine_phases),
        is_equality,
    )
    lower = generator.choice(LOWER_LIMITS, size=size)
    span = generator.choice(SPANS, size=size)
    relations = _relations(generator, is_equality)
    start = generator.random(size) if generator.random() < 0.5 else None
    return Statement(problem, lower, span, relations, start)


class Named:
    """A model of the scaled variables that ``assemble`` sees as taking named inputs."""

    def __init__(
        self, names: list[str], model: Callable[[jax.Array], jax.Array], stated: Statement
    ) -> None:
        self.__signature__ = inspect.Signature(
            [inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in names]
        )
        self._names = names
        self._model = model
        self._lower = jnp.asarray(stated.lower)
        self._span = jnp.asarray(stated.span)

    def __call__(self, **values: jax.Array) -> jax.Array:
        """Return the model at the scaled variables that the named inputs give."""
        inputs = jnp.stack([values[name] for name in self._names])
        return self._model((inputs - self._lower) / self._span)


def assembly_of(
    stated: Statement,
) -> tuple[Assembly, dict[str, tuple[float, float]], list[Constraint]]:
    """Return the assembly, the variables and the constraints of a stated problem."""
    problem = stated.problem
    names = [f"v{index}" for index in range(stated.lower.size)]
    exponential_size, exponential_rates = problem.exponential
    sine_sizes, sine_rates, sine_phases = problem.sines

    def cost(point: jax.Array) -> jax.Array:
        quadratic = 0.5 * point @ jnp.asarray(problem.curvature) @ point
        return (
            quadratic
            + jnp.asarray(problem.slope) @ point
            + exponential_size * jnp.exp(jnp.asarray(exponential_rates) @ point)
        )

    def constrained(row: int, sign: float) -> Callable[[jax.Array], jax.Array]:
        def value(point: jax.Array) -> jax.Array:
            offset = point - jnp.asarray(problem.centres[row])
            quadratic = 0.5 * offset @ jnp.asarray(problem.bends[row]) @ offset
            sine = sine_sizes[row] * jnp.sin(
                jnp.asarray(sine_rates[row]) @ point + sine_phases[row]
            )
            return sign * (quadratic + jnp.asarray(problem.rates[row]) @ offset + sine)

        return value

    models = {"cost": Named(names, cost, stated)}
    constraints = []
    for row, relation in enumerate(stated.relations):
        sign = -1.0 if relation == "at_most" else 1.0
        models[f"q{row}"] = Named(names, constrained(row, sign), stated)
        constraints.append(getattr(bforge, relation)(f"q{row}", sign * float(problem.bounds[row])))
    variables = {
        name: (float(low), float(low + span))
        for name, low, span in zip(names, stated.lower, stated.span, strict=True)
    }
    return bforge.assemble(models), variables, constraints


def judged(stated: Statement, generator: np.random.Generator) -> tuple[str, str]:
    """Run ``optimize`` on a stated problem and return the kind of its result and a note."""
    problem = stated.problem
    assembly, variables, constraints = assembly_of(stated)
    start = None
    if stated.start is not None:
        start = {
            name: float(low + span * at)
            for name, low, span, at in zip(
                variables, stated.lower, stated.span, stated.start, strict=True
            )
        }
    result = bforge.optimize(assembly, "cost", variables, constraints=constraints, start=start)
    values = np.array([float(result.values[name]) for name in variables])
    point = np.clip((values - stated.lower) / stated.span, 0.0, 1.0)
    note = f"{result.iteration_count} iterations, scaled variables {point.tolist()}"
    if not result.converged:
        if "iteration limit" in result.message:
            return "REACHED THE ITERATION LIMIT", note
        middle = np.full(point.size, 0.5)
        is_feasible = np.isfinite(problem.lowest_nearby(middle, 0.5, generator, 40))
        if "cannot all be met" in result.message and is_feasible:
            return "REPORTED AS INFEASIBLE WHERE A FEASIBLE POINT EXISTS", note
        return f"not converged: {result.message}", note
    scales = np.where(problem.bounds != 0.0, np.abs(problem.bounds), 1.0)
    margins = problem.margins(point)
    violations = np.where(problem.is_equality, np.abs(margins), np.maximum(-margins, 0.0))
    if np.max(violations / scales, initial=0.0) > 1.01e-7:
        return "CONVERGED WITH A VIOLATION", note
    size = 1.0 + np.sum(np.abs(problem.gradient(point))) + np.sum(np.abs(problem.curvature))
    cost = problem.cost(point)
    falls = [cost - problem.lowest_nearby(point, radius, generator) for radius in CHECKED_RADII]
    if falls[1] > 2.0e-6 * size and falls[0] > 1.0e-8 * size:
        return "CONVERGED WHERE A LOWER POINT IS NEAR", f"{note}, falls {falls}"
    return "converged", note


def main() -> None:
    """Run the seeds of the command line and print what is not a clean convergence."""
    first, last = int(sys.argv[1]), int(sys.argv[2])
    draw = {"smooth": statement, "polynomial": polynomial_statement}[sys.argv[3]]
    counts: collections.Counter[str] = collections.Counter()
    for seed in range(first, last):
        generator = np.random.default_rng(seed)
        kind, note = judged(draw(generator), generator)
        counts[kind] += 1
        if kind != "converged":
            sys.stdout.write(f"seed {seed}: {kind}; {note}\n")
    sys.stdout.write(f"{sys.argv[3]}, seeds {first} to {last - 1}:\n")
    for name, number in counts.most_common():
        sys.stdout.write(f"{number:6d}  {name}\n")


if __name__ == "__main__":
    main()
