"""Random quadratic problems for the batteries of the optimizer.

Section 13 of ``docs/validation.md`` says what the batteries are and what they found.
This module is imported by the batteries ``optimizer_*.py``, which are run from the root
of the repository.

A problem has variables scaled to run from 0 to 1, a cost ``u H u / 2 + g u`` and
constraints whose margins are ``A u - b + u C u / 2``: zero for an equality and at least
zero for an inequality. Each family draws a point on a grid of nice values, makes it a
stationary point at which several limits and constraints hold with equality, and
starts the refinement from points within 1e-6 of it. The order of the draws is part of
each family: a seed gives the same problem only as long as it is kept.
"""

import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

import bforge
from bforge._active_set import ScaledProblem

NICE_VALUES = [0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0]
OBJECTIVE_SCALES = [1.0, 1.0, 0.01, 100.0]
DEGENERATE_OFFSETS = (0.0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-6)
SHARED_GRADIENT_OFFSETS = (0.0, 1e-10, 1e-8, 3e-8, 1e-7, 1e-6)
SMALL_MARGINS = (0.0, 0.0, 1e-9, 3e-8, 1e-7, 3e-7, 1e-6)

Start = tuple[float, NDArray[np.float64], float]


@dataclass(frozen=True)
class QuadraticProblem:
    """A quadratic cost under quadratic constraints, in variables from 0 to 1."""

    curvature: NDArray[np.float64]
    """The second derivatives ``H`` of the cost, of shape ``(n, n)``."""
    slope: NDArray[np.float64]
    """The gradient ``g`` of the cost at the origin, of shape ``(n,)``."""
    rates: NDArray[np.float64]
    """The gradients ``A`` of the margins at the origin, of shape ``(m, n)``."""
    bounds: NDArray[np.float64]
    """The bounds ``b`` of the constraints, of shape ``(m,)``."""
    bends: NDArray[np.float64]
    """The second derivatives ``C`` of the margins, of shape ``(m, n, n)``."""
    is_equality: NDArray[np.bool_]
    """Which constraints are equalities, of shape ``(m,)``."""

    @property
    def variable_count(self) -> int:
        """Return the number of variables."""
        return int(self.slope.size)

    def cost(self, point: NDArray[np.float64]) -> float:
        """Return the cost at a point."""
        point = np.asarray(point, dtype=np.float64)
        return float(0.5 * point @ self.curvature @ point + self.slope @ point)

    def gradient(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the gradient of the cost at a point."""
        return self.curvature @ np.asarray(point, dtype=np.float64) + self.slope

    def margins(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the margin of every constraint at a point."""
        point = np.asarray(point, dtype=np.float64)
        bent = 0.5 * np.einsum("i,kij,j->k", point, self.bends, point)
        return self.rates @ point - self.bounds + bent

    def jacobian(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the gradient of every margin at a point, one row per constraint."""
        return self.rates + np.einsum("kij,j->ki", self.bends, np.asarray(point, dtype=np.float64))

    def violation(self, point: NDArray[np.float64]) -> float:
        """Return the largest violation of a constraint at a point."""
        margins = self.margins(point)
        violations = np.where(self.is_equality, np.abs(margins), np.maximum(-margins, 0.0))
        return float(np.max(violations, initial=0.0))

    def arrays(self) -> dict[str, NDArray[np.float64] | NDArray[np.bool_]]:
        """Return the arrays of the problem, each under the letter of the module docstring."""
        return {
            "H": self.curvature,
            "g": self.slope,
            "A": self.rates,
            "b": self.bounds,
            "C": self.bends,
            "is_equality": self.is_equality,
        }

    def scaled(self) -> ScaledProblem:
        """Return the problem in the form that ``bforge._active_set.refine`` takes."""
        return ScaledProblem(
            objective_and_gradient=lambda point: (self.cost(point), self.gradient(point)),
            objective_hessian=lambda _: self.curvature,
            margins=self.margins,
            margins_jacobian=self.jacobian,
            margins_hessian=lambda _: self.bends,
            is_equality=self.is_equality.copy(),
            offsets=np.zeros(self.variable_count),
        )


def _symmetric(
    generator: np.random.Generator, low: int, high: int, size: int
) -> NDArray[np.float64]:
    """Draw a symmetric matrix of whole numbers from ``low`` to ``high - 1``."""
    drawn = generator.integers(low, high, size=(size, size)).astype(np.float64)
    return np.asarray(np.triu(drawn) + np.triu(drawn, 1).T, dtype=np.float64)


def _curvature(generator: np.random.Generator, size: int) -> NDArray[np.float64]:
    """Draw the second derivatives of a cost, four in ten of its diagonal terms zero."""
    curvature = _symmetric(generator, -2, 3, size)
    has_no_curvature = generator.random(size) < 0.4
    curvature[np.diag_indices(size)] = np.where(has_no_curvature, 0.0, np.diag(curvature))
    return curvature


def _rates(generator: np.random.Generator, count: int, size: int) -> NDArray[np.float64]:
    """Draw the gradients of ``count`` margins, none of them zero."""
    rates = generator.integers(-2, 3, size=(count, size)).astype(np.float64)
    for row in range(count):
        if not rates[row].any():
            rates[row, generator.integers(size)] = 1.0
    return rates


def _cost_slope(
    generator: np.random.Generator,
    curvature: NDArray[np.float64],
    gradients: NDArray[np.float64],
    multipliers: NDArray[np.float64],
    nice_point: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Draw the slope that makes the nice point stationary with the given multipliers."""
    is_held = generator.random(nice_point.size) < 0.3
    push = np.where((nice_point == 0.0) & is_held, 1.0, 0.0) - np.where(
        (nice_point == 1.0) & is_held, 1.0, 0.0
    )
    return np.asarray(-curvature @ nice_point + multipliers @ gradients + push, dtype=np.float64)


def degenerate_start_problem(
    generator: np.random.Generator, kind: str
) -> tuple[QuadraticProblem, NDArray[np.float64]]:
    """Draw a problem of the degenerate-start battery, with its nice point.

    ``kind`` is ``"box"`` for limits alone, ``"mixed"`` for one or two linear constraints
    and ``"curved"`` for constraints of which about half are quadratic. Every constraint
    passes through the nice point, one in five is an equality, and the gradient of the
    cost there is zero or balanced by multipliers of 1 or 2 and by the limits.
    """
    size = int(generator.integers(2, 5))
    curvature = _curvature(generator, size)
    nice_point = generator.choice(NICE_VALUES, size=size)
    count = 0 if kind == "box" else int(generator.integers(1, 3))
    rates = _rates(generator, count, size)
    bends = np.zeros((count, size, size))
    if kind == "curved":
        for row in range(count):
            if generator.random() < 0.5:
                bends[row] = _symmetric(generator, -1, 2, size)
    is_equality = generator.random(count) < 0.2
    bounds = rates @ nice_point + 0.5 * np.einsum("i,kij,j->k", nice_point, bends, nice_point)
    is_pulling = generator.random(count) < 0.4
    multipliers = np.where(is_pulling, generator.integers(1, 3, size=count), 0.0)
    gradients = rates + np.einsum("kij,j->ki", bends, nice_point)
    slope = _cost_slope(generator, curvature, gradients, multipliers, nice_point)
    return QuadraticProblem(curvature, slope, rates, bounds, bends, is_equality), nice_point


def shared_gradient_problem(
    generator: np.random.Generator,
) -> tuple[QuadraticProblem, NDArray[np.float64]]:
    """Draw a problem of the differential fuzz, with its nice point.

    As `degenerate_start_problem`, with one to three constraints of which three in ten
    are equalities. In about a third of the problems with several constraints one of
    them gets the gradient of another at the nice point, or minus or twice it. And an
    inequality may hold there with a margin of 1e-9 to 1e-6 where the others hold with
    equality.
    """
    size = int(generator.integers(2, 5))
    curvature = _curvature(generator, size)
    nice_point = generator.choice(NICE_VALUES, size=size)
    count = int(generator.integers(1, 4))
    rates = _rates(generator, count, size)
    bends = np.zeros((count, size, size))
    if generator.random() < 0.7:
        for row in range(count):
            if generator.random() < 0.5:
                bends[row] = _symmetric(generator, -1, 2, size)
    is_equality = generator.random(count) < 0.3
    if count > 1 and generator.random() < 0.35:
        copy, original = generator.choice(count, size=2, replace=False)
        factor = float(generator.choice([1.0, -1.0, 2.0]))
        rates[copy] = (
            factor * (rates[original] + bends[original] @ nice_point) - bends[copy] @ nice_point
        )
    gradients = rates + np.einsum("kij,j->ki", bends, nice_point)
    bounds = rates @ nice_point + 0.5 * np.einsum("i,kij,j->k", nice_point, bends, nice_point)
    bounds = bounds - np.where(is_equality, 0.0, generator.choice(SMALL_MARGINS, size=count))
    is_pulling = generator.random(count) < 0.4
    multipliers = np.where(is_pulling, generator.integers(1, 3, size=count), 0.0)
    slope = _cost_slope(generator, curvature, gradients, multipliers, nice_point)
    return QuadraticProblem(curvature, slope, rates, bounds, bends, is_equality), nice_point


def _held_problem(
    nice_point: NDArray[np.float64],
    curvature: NDArray[np.float64],
    gradients: NDArray[np.float64],
    bends: NDArray[np.float64],
    is_equality: NDArray[np.bool_],
    pull: NDArray[np.float64],
) -> QuadraticProblem:
    """Return the problem whose constraints pass through a point, and whose gradient is given.

    ``gradients`` and ``pull`` are those of the margins and of the cost at the point.
    """
    rates = gradients - np.einsum("kij,j->ki", bends, nice_point)
    bounds = rates @ nice_point + 0.5 * np.einsum("i,kij,j->k", nice_point, bends, nice_point)
    slope = pull - curvature @ nice_point
    return QuadraticProblem(curvature, slope, rates, bounds, bends, is_equality)


def _weak(generator: np.random.Generator, size: int) -> NDArray[np.float64]:
    """Draw small positive multipliers, between 1e-10 and 1e-6 by their logarithm."""
    return np.asarray(10.0 ** generator.uniform(-10.0, -6.0, size=size))


def weakly_held_problem(
    generator: np.random.Generator,
) -> tuple[QuadraticProblem, NDArray[np.float64], NDArray[np.float64]]:
    """Draw a point that curved inequalities, and limits, hold with small multipliers.

    The problem, its nice point and the multiplier of every constraint there. The first
    one or two constraints are inequalities, each with a multiplier between 1e-10 and
    1e-6 and with a margin that falls away from its linearization, by second derivatives
    between 1 and 1e5 in size, both drawn by their logarithm. Half of the problems have
    one constraint more, with the multiplier 1 or 2, an equality half of the time and
    curved half of the time. A limit that the nice point is on pulls with 1, or half of
    the time with a pull as small as those multipliers. Without the inequalities the
    Lagrangian has the second derivatives of a sum of squares of fewer directions than
    variables, plus a symmetric matrix of whole numbers times a factor between 1e-10 and
    1, again by its logarithm: along some directions it is nearly level, of either sign,
    and the inequalities may or may not make it positive there.
    """
    size = int(generator.integers(2, 5))
    nice_point = generator.choice(NICE_VALUES, size=size)
    weak_count = int(generator.integers(1, 3))
    count = weak_count + int(generator.integers(0, 2))
    gradients = _rates(generator, count, size)
    bends = np.zeros((count, size, size))
    for row in range(weak_count):
        spread = generator.integers(-1, 2, size=(int(generator.integers(1, size + 1)), size))
        bends[row] = -(10.0 ** generator.uniform(0.0, 5.0)) * (spread.T @ spread)
    multipliers = np.ones(count)
    multipliers[:weak_count] = _weak(generator, weak_count)
    is_equality = np.zeros(count, dtype=bool)
    if count > weak_count:
        multipliers[-1] = float(generator.integers(1, 3))
        is_equality[-1] = generator.random() < 0.5
        if generator.random() < 0.5:
            bends[-1] = _symmetric(generator, -1, 2, size)
    squares = generator.integers(-2, 3, size=(int(generator.integers(1, size)), size))
    nearly_level = 10.0 ** generator.uniform(-10.0, 0.0) * _symmetric(generator, -1, 2, size)
    curvature = squares.T @ squares + nearly_level
    curvature += np.einsum("k,kij->ij", multipliers[weak_count:], bends[weak_count:])
    pulls = np.where(generator.random(size) < 0.5, _weak(generator, size), 1.0)
    pulls = np.where(nice_point == 0.0, pulls, np.where(nice_point == 1.0, -pulls, 0.0))
    pull = multipliers @ gradients + pulls
    problem = _held_problem(nice_point, curvature, gradients, bends, is_equality, pull)
    return problem, nice_point, multipliers


def coupled_problem(
    generator: np.random.Generator,
) -> tuple[QuadraticProblem, NDArray[np.float64], NDArray[np.float64]]:
    """Draw a point that one curved inequality holds, with couplings of unequal size.

    The problem, its nice point, every variable at 1/2, and the multiplier of every
    constraint there. With ``u`` and ``v`` the variables less 1/2, ``v`` the last of
    them, the cost is ``m v + c.u v + v**2 / 2 + u E u / 2`` and the constraint
    ``v >= u K u / 2``. The multiplier ``m`` is between 2.5e-8 and 1e-6, each coupling in
    ``c`` between 1e-3 and 1 in size, and ``K`` between 1e2 and 3e7, all by their
    logarithm, and ``E`` is nearly level, of either sign. A quarter of the problems has
    one ``u``, and the others one to three. Half of the problems may have a second
    constraint, which leaves one ``u``, or all of them, a distance between 2e-7 and 1e-5,
    and in half of those ``K`` is bent the other way along some of them.

    The point is a minimum where ``E + m K`` has no curvature below zero, and a saddle
    where it has one.
    """
    kind = int(generator.integers(0, 4))
    count = 1 if kind == 3 else int(generator.integers(1, 4))
    size = count + 1
    couplings = generator.choice([-1.0, 1.0], count) * 10.0 ** generator.uniform(-3.0, 0.0, count)
    multiplier = 10.0 ** generator.uniform(-7.6, -6.0)
    spread = generator.integers(-1, 2, size=(int(generator.integers(1, count + 1)), count))
    bend = 10.0 ** generator.uniform(2.0, 7.5) * (spread.T @ spread)
    if kind == 2:
        is_bent_back = generator.integers(0, 2, count)
        bend = bend - 10.0 ** generator.uniform(0.0, 7.0) * np.diag(is_bent_back)
    level = 10.0 ** generator.uniform(-9.0, -1.0) * _symmetric(generator, -1, 2, count)
    if generator.random() < 0.4:
        level = np.abs(level) * np.eye(count)
    curvature = np.eye(size)
    curvature[:count, :count] = level
    curvature[:count, -1] = curvature[-1, :count] = couplings
    gradients = np.eye(size)[-1:]
    bends = np.zeros((1, size, size))
    bends[0, :count, :count] = -bend
    room = np.zeros(1)
    if kind in (1, 2) and generator.random() < 0.7:
        is_bounded = np.zeros(size)
        is_bounded[int(generator.integers(0, count))] = 1.0
        if generator.random() < 0.3:
            is_bounded[:count] = 1.0
        gradients = np.vstack([gradients, np.zeros(size)])
        bends = np.concatenate([bends, -np.diag(is_bounded)[None]])
        room = np.array([0.0, 0.5 * 10.0 ** generator.uniform(-13.4, -10.0)])
    multipliers = np.where(room == 0.0, multiplier, 0.0)
    nice_point = np.full(size, 0.5)
    is_equality = np.zeros(room.size, dtype=bool)
    pull = multipliers @ gradients
    problem = _held_problem(nice_point, curvature, gradients, bends, is_equality, pull)
    return replace(problem, bounds=problem.bounds - room), nice_point, multipliers


def start_beside(
    generator: np.random.Generator, nice_point: NDArray[np.float64], offset: float
) -> tuple[NDArray[np.float64], float]:
    """Draw a start within ``offset`` of the nice point, and the scale of the cost.

    Seven variables in ten are moved, by a normal deviate times the offset, and half of
    the time those on a limit are left on it.
    """
    size = nice_point.size
    moved = generator.standard_normal(size) * (generator.random(size) < 0.7)
    start = np.clip(nice_point + offset * moved, 0.0, 1.0)
    if generator.random() < 0.5:
        start = np.where((nice_point == 0.0) | (nice_point == 1.0), nice_point, start)
    return start, float(generator.choice(OBJECTIVE_SCALES))


def shared_gradient_starts(
    generator: np.random.Generator, nice_point: NDArray[np.float64]
) -> Iterator[Start]:
    """Draw the six starts of a problem of the differential fuzz, each with its offset."""
    for offset in SHARED_GRADIENT_OFFSETS:
        start, objective_scale = start_beside(generator, nice_point, offset)
        yield offset, start, objective_scale


class NamedModel:
    """A model of a vector of variables that ``bforge.assemble`` sees as taking named inputs."""

    def __init__(self, names: list[str], model: Callable[[jax.Array], jax.Array]) -> None:
        self.__signature__ = inspect.Signature(
            [inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in names]
        )
        self._names = names
        self._model = model

    def __call__(self, **values: jax.Array) -> jax.Array:
        """Return the model at the vector of the named inputs, in the order of the names."""
        return self._model(jnp.stack([values[name] for name in self._names]))


def _constraint_value(problem: QuadraticProblem, row: int) -> Callable[[jax.Array], jax.Array]:
    """Return the margin of one constraint without its bound, ``A u + u C u / 2``."""
    rates, bends = jnp.asarray(problem.rates[row]), jnp.asarray(problem.bends[row])
    return lambda point: rates @ point + 0.5 * point @ bends @ point


def optimize_quadratic(
    problem: QuadraticProblem, start: NDArray[np.float64], iteration_limit: int = 500
) -> tuple[bforge.OptimizationResult, NDArray[np.float64]]:
    """Run ``bforge.optimize`` on a problem and return its result and its final variables.

    The variables are named ``u0``, ``u1`` and so on, each with the limits 0 and 1, and
    the margin of each constraint is a model without its bound, which ``at_least`` or
    ``equal_to`` then takes.
    """
    names = [f"u{index}" for index in range(problem.variable_count)]
    curvature, slope = jnp.asarray(problem.curvature), jnp.asarray(problem.slope)
    models = {
        "cost": NamedModel(names, lambda point: 0.5 * point @ curvature @ point + slope @ point)
    }
    constraints = []
    for row in range(problem.bounds.size):
        models[f"q{row}"] = NamedModel(names, _constraint_value(problem, row))
        relation = bforge.equal_to if problem.is_equality[row] else bforge.at_least
        constraints.append(relation(f"q{row}", float(problem.bounds[row])))
    result = bforge.optimize(
        bforge.assemble(models),
        "cost",
        {name: (0.0, 1.0) for name in names},
        constraints=constraints,
        start={name: float(value) for name, value in zip(names, start, strict=True)},
        iteration_limit=iteration_limit,
    )
    return result, np.array([float(result.values[name]) for name in names])
