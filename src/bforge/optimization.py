"""Constrained optimization of an assembly of models."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray
from scipy.optimize import NonlinearConstraint, OptimizeResult
from scipy.optimize import minimize as scipy_minimize

from bforge.assembly import Assembly

# The optimizer works on scaled quantities of order one. It stops a run when the
# scaled objective changes by less than this.
_OBJECTIVE_TOLERANCE = 1.0e-12
# A result counts as converged only if no scaled constraint is violated by more than
# the first number and the Newton step to the nearest stationary point moves no scaled
# variable by more than the second.
_FEASIBILITY_TOLERANCE = 1.0e-7
_POINT_TOLERANCE = 1.0e-7
# A scaled variable this close to a limit counts as being on it, and an inequality
# with a scaled margin below the second number counts as active.
_LIMIT_TOLERANCE = 1.0e-9
_ACTIVE_MARGIN = 1.0e-6
# A multiplier or an eigenvalue of the curvature counts as negative only below minus
# this fraction of the largest one.
_SIGN_TOLERANCE = 1.0e-8
# A slope along a direction without curvature counts only if following it to a limit
# changes the minimized quantity by more than this fraction of its size and gradient,
# which is a few rounding errors.
_SLOPE_TOLERANCE = 64.0 * float(np.finfo(np.float64).eps)
# A Newton step this short keeps the same constraints active, so it is taken without
# running the optimizer again. A stationary point that is not a minimum is left by a
# step of this length along its direction of negative curvature.
_SHORT_STEP = 1.0e-2
_STEP_LIMIT = 6
_RUN_LIMIT = 8
_DEFAULT_ITERATION_LIMIT = 500
_RELATIONS = ("at_least", "at_most", "equal_to")


@dataclass(frozen=True)
class Constraint:
    """A relation that an optimum must satisfy.

    Create one with `at_least`, `at_most` or `equal_to`.

    Attributes
    ----------
    quantity : str
        Name of the constrained quantity.
    relation : {"at_least", "at_most", "equal_to"}
        How the quantity relates to the bound.
    bound : float or str
        The bound: a number in the units of the quantity, or the name of another
        quantity.
    """

    quantity: str
    relation: Literal["at_least", "at_most", "equal_to"]
    bound: float | str


def at_least(quantity: str, bound: float | str) -> Constraint:
    """Require a quantity to be at least a bound.

    Parameters
    ----------
    quantity : str
        Name of the constrained quantity.
    bound : float or str
        The lower bound: a number in the units of the quantity, or the name of another
        quantity.

    Returns
    -------
    Constraint
        The constraint ``quantity >= bound``.
    """
    return Constraint(quantity, "at_least", bound)


def at_most(quantity: str, bound: float | str) -> Constraint:
    """Require a quantity to be at most a bound.

    Parameters
    ----------
    quantity : str
        Name of the constrained quantity.
    bound : float or str
        The upper bound: a number in the units of the quantity, or the name of another
        quantity.

    Returns
    -------
    Constraint
        The constraint ``quantity <= bound``.
    """
    return Constraint(quantity, "at_most", bound)


def equal_to(quantity: str, bound: float | str) -> Constraint:
    """Require a quantity to equal a bound.

    Parameters
    ----------
    quantity : str
        Name of the constrained quantity.
    bound : float or str
        The required value: a number in the units of the quantity, or the name of
        another quantity.

    Returns
    -------
    Constraint
        The constraint ``quantity == bound``.
    """
    return Constraint(quantity, "equal_to", bound)


@dataclass(frozen=True)
class OptimizationResult:
    """The outcome of `optimize`.

    Attributes
    ----------
    values : dict[str, Array]
        Every quantity of the assembly at the final point, by name, each in the units
        of its model.
    converged : bool
        Whether the final point satisfies the second-order conditions for a
        constrained local minimum: every constraint holds, no inequality pulls the
        wrong way, the Newton step to the nearest stationary point is negligible, and
        the curvature along the directions left free is not negative. If not,
        ``values`` is the last point tried and is not an optimum. A point where both
        the slope and the curvature vanish, such as the origin for ``x**3``, passes
        without being a minimum. A point where a quantity or one of its derivatives
        is not finite is never converged.
    multipliers : tuple of float
        For each constraint, in the order given, the derivative of the minimized
        quantity at the optimum with respect to that constraint's bound, in the units
        of the minimized quantity per unit of the bound. It is zero for a constraint
        that does not limit the optimum. Where the bound is another quantity, it is
        the derivative with respect to a number added to that quantity. Where a
        constraint coincides with a limit of a variable or with another constraint,
        the derivative differs on the two sides of the bound and one of them is
        given. The values have no meaning unless ``converged`` is true.
    iteration_count : int
        Number of iterations the optimizer took.
    message : str
        The optimizer's own description of why it stopped.
    """

    values: dict[str, Array]
    converged: bool
    multipliers: tuple[float, ...]
    iteration_count: int
    message: str


def optimize(
    assembly: Assembly,
    minimize: str,
    variables: Mapping[str, tuple[float, float]],
    *,
    fixed: Mapping[str, float] | None = None,
    constraints: Sequence[Constraint] = (),
    start: Mapping[str, float] | None = None,
    iteration_limit: int = _DEFAULT_ITERATION_LIMIT,
) -> OptimizationResult:
    """Minimize one quantity of an assembly, subject to constraints.

    Parameters
    ----------
    assembly : Assembly
        The models to optimize.
    minimize : str
        Name of the quantity to minimize, which must be a scalar. To maximize a
        quantity, add a model that returns its negative and minimize that.
    variables : Mapping[str, tuple[float, float]]
        The inputs to vary, each with its lower and upper limit in the units of the
        input. Both limits are required and must be finite: they also set the scale
        of the variable. At least one variable is needed.
    fixed : Mapping[str, float], optional
        The value of every other input, in the units of the input.
    constraints : Sequence[Constraint], optional
        Relations the optimum must satisfy, made with `at_least`, `at_most` and
        `equal_to`. The quantities they relate must be scalars.
    start : Mapping[str, float], optional
        Where to start each variable, in the units of the input. The default is the
        middle of its limits. The method finds a local optimum, so the start matters
        when there are several.
    iteration_limit : int, optional
        Largest number of iterations, over all runs. A value below 1 returns the
        starting point as not converged.

    Returns
    -------
    OptimizationResult
        Every quantity at the final point, whether the optimization converged, and the
        sensitivity of the optimum to each constraint.

    Raises
    ------
    ValueError
        If a name is not a quantity of the assembly, the variables and fixed inputs
        are not exactly its inputs, there is no variable, a limit is not finite or a
        lower limit is not below its upper limit, a start lies outside its limits, a
        constraint has an unknown relation or a bound that is neither a finite number
        nor a name, or the minimized quantity or a constrained one is not a scalar. An
        optimization that fails to converge raises nothing: see ``converged``.

    Notes
    -----
    The problem is solved by sequential least-squares quadratic programming, SLSQP
    [1]_, as implemented in SciPy, with the gradients of the minimized quantity and
    of the constraints computed exactly by JAX. Each variable is scaled to run from 0
    to 1 between its limits, the minimized quantity by the size of its gradient in
    those variables, and each constraint by its bound, so that quantities of very
    different sizes can be optimized together.

    The method can stop early, at a point that is not an optimum, when the minimized
    quantity varies much more steeply in some directions than in others. Its result is
    therefore checked with the exact second derivatives, which JAX provides: the
    Newton step from the final point to the nearest stationary point of the
    Lagrangian is computed for the constraints and limits that are active there. If
    that step is not negligible it is taken, and the method is run again when the step
    is long. A stationary point with negative curvature, a maximum or a saddle, is
    left along that curvature. The result is reported as converged only if the checks
    listed under ``converged`` hold, whatever the method itself reports.

    A minimized quantity that is a small variation on top of a constant millions of
    times larger is known only to the rounding error of that constant, and such a
    problem may be reported as not converged. Subtract the constant in a model.

    The models run under JAX, but the optimizer does not: this function cannot itself
    be differentiated or compiled.

    References
    ----------
    .. [1] D. Kraft, "A software package for sequential quadratic programming",
       DFVLR-FB 88-28, DLR German Aerospace Center, Institute for Flight Mechanics,
       Cologne (1988).

    Examples
    --------
    The point of the half-plane x + y >= 1 closest to the origin:

    >>> import bforge
    >>> plane = bforge.assemble({
    ...     "squared_distance": lambda x, y: x**2 + y**2,
    ...     "total": lambda x, y: x + y,
    ... })
    >>> result = bforge.optimize(
    ...     plane,
    ...     "squared_distance",
    ...     {"x": (-5.0, 5.0), "y": (-5.0, 5.0)},
    ...     constraints=[bforge.at_least("total", 1.0)],
    ... )
    >>> result.converged
    True
    >>> round(float(result.values["x"]), 6)
    0.5
    """
    fixed_values = dict(fixed or {})
    start_values = dict(start or {})
    _check_problem(assembly, minimize, variables, fixed_values, constraints, start_values)

    names = tuple(variables)
    lower = np.array([variables[name][0] for name in names], dtype=np.float64)
    span = np.array([variables[name][1] for name in names], dtype=np.float64) - lower
    start_point = np.array(
        [start_values.get(name, 0.5 * sum(variables[name])) for name in names], dtype=np.float64
    )
    point = (start_point - lower) / span

    def _quantities(scaled_variables: Array) -> dict[str, Array]:
        """Evaluate the assembly at a point given in scaled variables."""
        physical = jnp.asarray(lower) + scaled_variables * jnp.asarray(span)
        inputs: dict[str, Array | float] = dict(fixed_values)
        inputs.update({name: physical[index] for index, name in enumerate(names)})
        return assembly.evaluate(inputs)

    start_quantities = _quantities(jnp.asarray(point))
    _check_scalars(minimize, constraints, start_quantities)
    constraint_scales = np.array(
        [_constraint_scale(constraint, start_quantities) for constraint in constraints],
        dtype=np.float64,
    )

    def _objective(scaled_variables: Array) -> Array:
        """Return the minimized quantity, in its own units."""
        return _quantities(scaled_variables)[minimize]

    def _scaled_margins(scaled_variables: Array) -> Array:
        """Return the margin of every constraint over its scale."""
        values = _quantities(scaled_variables)
        margins = [
            _margin(constraint, values) / scale
            for constraint, scale in zip(constraints, constraint_scales, strict=True)
        ]
        return jnp.stack(margins) if margins else jnp.zeros((0,))

    problem = _ScaledProblem(
        objective_and_gradient=jax.jit(jax.value_and_grad(_objective)),
        objective_hessian=jax.jit(jax.hessian(_objective)),
        margins=jax.jit(_scaled_margins),
        margins_jacobian=jax.jit(jax.jacfwd(_scaled_margins)),
        margins_hessian=jax.jit(jax.jacfwd(jax.jacfwd(_scaled_margins))),
        is_equality=np.array(
            [constraint.relation == "equal_to" for constraint in constraints], dtype=bool
        ),
    )

    remaining_iterations = max(iteration_limit, 0)
    iteration_count = 0
    run_count = 0
    converged = False
    objective_scale = 1.0
    solver_multipliers = np.zeros(len(constraints))
    message = "no iteration was allowed"
    while run_count < _RUN_LIMIT and remaining_iterations >= 1 and not converged:
        run_count += 1
        objective_scale = _free_gradient_scale(problem, point)
        solution = _run(problem, point, objective_scale, remaining_iterations)
        point = np.clip(np.asarray(solution.x, dtype=np.float64), 0.0, 1.0)
        iteration_count += int(solution.nit)
        remaining_iterations -= max(int(solution.nit), 1)
        message = str(solution.message)
        point, solver_multipliers, converged, has_moved = _refine(
            problem,
            point,
            _multipliers_in_given_order(solution, problem.is_equality),
            objective_scale,
        )
        if not has_moved:
            break

    bound_signs = np.array(
        [-1.0 if constraint.relation == "at_most" else 1.0 for constraint in constraints]
    )
    # Adding zero turns the negative zero of an inactive upper bound into zero.
    multipliers = bound_signs * solver_multipliers * objective_scale / constraint_scales + 0.0

    return OptimizationResult(
        values=_quantities(jnp.asarray(point)),
        converged=converged,
        multipliers=tuple(float(multiplier) for multiplier in multipliers),
        iteration_count=iteration_count,
        message=message,
    )


@dataclass(frozen=True)
class _ScaledProblem:
    """An optimization problem as functions of variables scaled to run from 0 to 1."""

    objective_and_gradient: Callable[[Array], tuple[Array, Array]]
    """The minimized quantity, in its own units, and its gradient."""
    objective_hessian: Callable[[Array], Array]
    """The second derivatives of the minimized quantity."""
    margins: Callable[[Array], Array]
    """The margin of every constraint over its scale, in the order given."""
    margins_jacobian: Callable[[Array], Array]
    """The derivatives of the margins, one row per constraint."""
    margins_hessian: Callable[[Array], Array]
    """The second derivatives of the margins, one matrix per constraint."""
    is_equality: NDArray[np.bool_]
    """Which constraints are equalities, in the order given."""


@dataclass(frozen=True)
class _Analysis:
    """What the second derivatives say about a point."""

    is_feasible: bool
    """Whether every constraint holds."""
    is_minimum: bool
    """Whether the second-order conditions for a local minimum hold."""
    step: NDArray[np.float64]
    """The move, in scaled variables, towards a point where they would hold."""
    needs_run: bool
    """Whether the move changes which constraints are active or leaves a saddle."""
    multipliers: NDArray[np.float64]
    """The multipliers after that move, for the scaled problem."""


def _free_gradient_scale(problem: _ScaledProblem, point: NDArray[np.float64]) -> float:
    """Choose the scale of the minimized quantity at a point.

    Parameters
    ----------
    problem : _ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables, dimensionless.

    Returns
    -------
    float
        The largest component of the gradient with respect to the scaled variables
        that are free to follow it, in the units of the minimized quantity: how much
        the quantity changes across the limits of one variable. A variable on a limit
        that the gradient pushes it against does not count. Where no such component
        is finite and positive, the largest component of the whole gradient, then the
        size of the quantity itself, then 1.
    """
    value, gradient = problem.objective_and_gradient(jnp.asarray(point))
    slopes = np.abs(np.asarray(gradient, dtype=np.float64))
    is_held = _is_held_by_limit(point, np.asarray(gradient, dtype=np.float64))
    for candidates in (slopes[~is_held], slopes):
        steepest = float(np.max(candidates, initial=0.0))
        if np.isfinite(steepest) and steepest > 0.0:
            return steepest
    return _scale_of(value)


def _is_held_by_limit(
    point: NDArray[np.float64], gradient: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Find the variables that a limit keeps from following a gradient downhill.

    Parameters
    ----------
    point : NDArray[np.float64]
        The scaled variables, dimensionless.
    gradient : NDArray[np.float64]
        The gradient to descend, with respect to the scaled variables, in any units.

    Returns
    -------
    NDArray[np.bool_]
        For each variable, whether it is on its lower limit with a positive gradient
        or on its upper limit with a negative one. A variable on a limit with no
        gradient is not held: the curvature decides whether it should leave.
    """
    at_lower = point <= _LIMIT_TOLERANCE
    at_upper = point >= 1.0 - _LIMIT_TOLERANCE
    return (at_lower & (gradient > 0.0)) | (at_upper & (gradient < 0.0))


def _run(
    problem: _ScaledProblem,
    point: NDArray[np.float64],
    objective_scale: float,
    iteration_limit: int,
) -> OptimizeResult:
    """Run SLSQP once from a point.

    Parameters
    ----------
    problem : _ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables to start from, dimensionless.
    objective_scale : float
        The scale of the minimized quantity for this run, in its units.
    iteration_limit : int
        Largest number of iterations for this run.

    Returns
    -------
    OptimizeResult
        SciPy's result, for the minimized quantity measured from its value at the
        start of the run and divided by its scale.
    """
    reference_value = float(problem.objective_and_gradient(jnp.asarray(point))[0])

    def _objective_for_solver(
        scaled_variables: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        """Return the scaled objective and its gradient as NumPy values."""
        value, gradient = problem.objective_and_gradient(jnp.asarray(scaled_variables))
        return (
            (float(value) - reference_value) / objective_scale,
            np.asarray(gradient, dtype=np.float64) / objective_scale,
        )

    # SLSQP reports the multipliers of the equalities first, so they are passed first.
    solver_constraints = [
        NonlinearConstraint(
            _component(problem.margins, index),
            0.0,
            0.0 if problem.is_equality[index] else np.inf,
            jac=_component(problem.margins_jacobian, index),
        )
        for index in _solver_order(problem.is_equality)
    ]
    return scipy_minimize(
        _objective_for_solver,
        point,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * point.size,
        constraints=solver_constraints,
        options={"maxiter": iteration_limit, "ftol": _OBJECTIVE_TOLERANCE},
    )


def _solver_order(is_equality: NDArray[np.bool_]) -> list[int]:
    """Order the constraints with the equalities first, as SLSQP reports them.

    Parameters
    ----------
    is_equality : NDArray[np.bool_]
        Which constraints are equalities, in the order given.

    Returns
    -------
    list of int
        The positions of the constraints in the order they are passed to the solver.
    """
    return sorted(range(is_equality.size), key=lambda index: not is_equality[index])


def _multipliers_in_given_order(
    solution: OptimizeResult, is_equality: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Return the solver's multipliers in the order the constraints were given.

    Parameters
    ----------
    solution : OptimizeResult
        SciPy's result.
    is_equality : NDArray[np.bool_]
        Which constraints are equalities, in the order given.

    Returns
    -------
    NDArray[np.float64]
        One multiplier per constraint, for the scaled problem, dimensionless. Zeros if
        the solver reported none.
    """
    multipliers = np.zeros(is_equality.size)
    reported = np.asarray(getattr(solution, "multipliers", multipliers), dtype=np.float64)
    multipliers[_solver_order(is_equality)] = reported[: is_equality.size]
    return multipliers


def _refine(
    problem: _ScaledProblem,
    point: NDArray[np.float64],
    multipliers: NDArray[np.float64],
    objective_scale: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool, bool]:
    """Check a point with second derivatives and take short Newton steps towards a minimum.

    Parameters
    ----------
    problem : _ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables where the optimizer stopped, dimensionless.
    multipliers : NDArray[np.float64]
        The multiplier of each constraint there, for the scaled problem, dimensionless.
    objective_scale : float
        The scale of the minimized quantity in that problem, in its units.

    Returns
    -------
    point : NDArray[np.float64]
        The point after the steps, dimensionless.
    multipliers : NDArray[np.float64]
        The multipliers there, dimensionless.
    is_minimum : bool
        Whether the second-order conditions for a local minimum hold there.
    has_moved : bool
        Whether the point was moved by a step too long to keep the same constraints
        active, so that the optimizer should run again from it.
    """
    for _ in range(_STEP_LIMIT):
        analysis = _analyse(problem, point, multipliers, objective_scale)
        if analysis.is_minimum:
            # The multipliers that balance the gradient exactly at this point, which
            # are more accurate than those the optimizer stopped with.
            return point, analysis.multipliers, True, False
        if np.max(np.abs(analysis.step)) <= _POINT_TOLERANCE:
            # No step improves the point, and it is not a minimum: the constraints
            # cannot all be met near it.
            return point, multipliers, False, False
        point = np.clip(point + analysis.step, 0.0, 1.0)
        multipliers = analysis.multipliers
        if analysis.needs_run or np.max(np.abs(analysis.step)) > _SHORT_STEP:
            return point, multipliers, False, True
    return point, multipliers, False, True


def _analyse(
    problem: _ScaledProblem,
    point: NDArray[np.float64],
    multipliers: NDArray[np.float64],
    objective_scale: float,
) -> _Analysis:
    """Test the second-order conditions for a local minimum and find the step to meet them.

    Parameters
    ----------
    problem : _ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables, dimensionless.
    multipliers : NDArray[np.float64]
        The multiplier of each constraint for the scaled problem, dimensionless.
    objective_scale : float
        The scale of the minimized quantity in that problem, in its units.

    Returns
    -------
    _Analysis
        Whether the point is feasible and a minimum, and otherwise the Newton step of
        the Lagrangian for the limits and constraints active there, a move to a limit
        along a slope without curvature, or a move along negative curvature.
    """
    jax_point = jnp.asarray(point)
    value, raw_gradient = problem.objective_and_gradient(jax_point)
    gradient = np.asarray(raw_gradient, dtype=np.float64) / objective_scale
    margins = np.asarray(problem.margins(jax_point), dtype=np.float64)
    jacobian = np.asarray(problem.margins_jacobian(jax_point), dtype=np.float64).reshape(
        margins.size, point.size
    )
    # An inequality whose multiplier has the wrong sign is holding the point back from a
    # lower value, so it is released: its multiplier is dropped and it is not active.
    largest_multiplier = float(np.max(np.abs(multipliers), initial=0.0))
    pulls_wrong_way = (~problem.is_equality) & (multipliers < -_SIGN_TOLERANCE * largest_multiplier)
    multipliers = np.where(pulls_wrong_way, 0.0, multipliers)
    curvature = np.asarray(problem.objective_hessian(jax_point), dtype=np.float64) / objective_scale
    curvature = curvature - np.einsum(
        "i,ijk->jk",
        multipliers,
        np.asarray(problem.margins_hessian(jax_point), dtype=np.float64).reshape(
            margins.size, point.size, point.size
        ),
    )

    is_defined = np.isfinite(float(value)) and all(
        bool(np.all(np.isfinite(values))) for values in (gradient, margins, jacobian, curvature)
    )
    if not is_defined:
        # The quantities or their derivatives are not numbers here, so there is no
        # optimum to check and no step to take.
        return _Analysis(
            is_feasible=False,
            is_minimum=False,
            step=np.zeros(point.size),
            needs_run=False,
            multipliers=multipliers,
        )

    violation = np.where(problem.is_equality, np.abs(margins), np.maximum(-margins, 0.0))
    is_feasible = bool(np.all(violation <= _FEASIBILITY_TOLERANCE))
    is_active = (
        problem.is_equality
        | (margins <= _ACTIVE_MARGIN)
        | (multipliers > _SIGN_TOLERANCE * largest_multiplier)
    ) & ~pulls_wrong_way

    residual = gradient - multipliers @ jacobian
    is_free = ~_is_held_by_limit(point, residual)
    free_curvature = curvature[np.ix_(is_free, is_free)]
    active_jacobian = jacobian[np.ix_(is_active, is_free)]
    free_count, active_count = int(np.sum(is_free)), int(np.sum(is_active))

    # Newton step of the Lagrangian: curvature * step - jacobian^T * change = -residual,
    # and jacobian * step = -margins, for the free variables and active constraints.
    system = np.block(
        [
            [free_curvature, -active_jacobian.T],
            [active_jacobian, np.zeros((active_count, active_count))],
        ]
    )
    target = np.concatenate([-residual[is_free], -margins[is_active]])
    solved = np.linalg.lstsq(system, target, rcond=None)[0]
    step = np.zeros(point.size)
    step[is_free] = solved[:free_count]
    new_multipliers = multipliers.copy()
    new_multipliers[is_active] += solved[free_count:]

    # Where the curvature vanishes, a slope cannot be removed by a Newton step: the
    # minimum along it is on a limit.
    remaining_slope = np.zeros(point.size)
    remaining_slope[is_free] = (system @ solved - target)[:free_count]
    noise = _SLOPE_TOLERANCE * (
        abs(float(value)) / objective_scale + float(np.max(np.abs(gradient)))
    )
    has_slope = np.abs(remaining_slope) > noise
    step = np.where(has_slope, np.where(remaining_slope > 0.0, -point, 1.0 - point), step)

    # Along negative curvature a Newton step leads to a maximum or a saddle, so the
    # point is moved along that curvature instead, downhill if there is a slope.
    escape = _negative_curvature_direction(free_curvature, active_jacobian)
    if escape is not None:
        direction = np.zeros(point.size)
        direction[is_free] = _SHORT_STEP * escape
        if residual @ direction > 0.0 or not np.any(np.clip(point + direction, 0.0, 1.0) != point):
            direction = -direction
        step = direction

    fraction = _feasible_fraction(point, step, margins, jacobian, ~is_active)
    step = fraction * step
    new_multipliers = multipliers + fraction * (new_multipliers - multipliers)
    is_stationary = bool(np.max(np.abs(step), initial=0.0) <= _POINT_TOLERANCE)
    return _Analysis(
        is_feasible=is_feasible,
        is_minimum=is_feasible and is_stationary,
        step=step,
        needs_run=escape is not None or bool(np.any(has_slope)),
        multipliers=new_multipliers,
    )


def _feasible_fraction(
    point: NDArray[np.float64],
    step: NDArray[np.float64],
    margins: NDArray[np.float64],
    jacobian: NDArray[np.float64],
    is_inactive: NDArray[np.bool_],
) -> float:
    """Find how much of a step can be taken before a limit or an inactive constraint stops it.

    Parameters
    ----------
    point : NDArray[np.float64]
        The scaled variables, dimensionless.
    step : NDArray[np.float64]
        The intended move, in scaled variables.
    margins : NDArray[np.float64]
        The scaled margin of every constraint at the point, dimensionless.
    jacobian : NDArray[np.float64]
        The derivatives of the margins, one row per constraint, dimensionless.
    is_inactive : NDArray[np.bool_]
        Which constraints are inequalities that are not active at the point.

    Returns
    -------
    float
        The largest fraction of the step, between 0 and 1, that keeps every variable
        within its limits and, to first order, every inactive constraint satisfied.
    """
    room = np.where(step > 0.0, 1.0 - point, point)
    margin_change = jacobian @ step
    is_approached = is_inactive & (margin_change < 0.0)
    needed = np.concatenate([np.abs(step), -margin_change[is_approached]])
    available = np.concatenate([room, np.maximum(margins[is_approached], 0.0)])
    is_limiting = needed > available
    ratios = available[is_limiting] / needed[is_limiting]
    return float(np.min(ratios, initial=1.0))


def _negative_curvature_direction(
    curvature: NDArray[np.float64], active_jacobian: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Find a direction of negative curvature that keeps the active constraints.

    Parameters
    ----------
    curvature : NDArray[np.float64]
        The second derivatives of the Lagrangian for the free variables, a square
        matrix, in units of the scaled minimized quantity.
    active_jacobian : NDArray[np.float64]
        The derivatives of the active constraints for the free variables, one row per
        constraint, dimensionless.

    Returns
    -------
    NDArray[np.float64] or None
        A direction of unit largest component, in the free variables, along which the
        active constraints do not change to first order and the curvature is negative.
        None if there is none, which is the second-order condition for a minimum.
    """
    if curvature.size == 0:
        return None
    # The rows of the right singular vectors beyond the rank span the directions that
    # leave the active constraints unchanged.
    _, singular_values, right_vectors = np.linalg.svd(active_jacobian, full_matrices=True)
    rank = int(np.sum(singular_values > _SIGN_TOLERANCE * np.max(singular_values, initial=0.0)))
    tangent = right_vectors[rank:].T
    if tangent.shape[1] == 0:
        return None
    eigenvalues, eigenvectors = np.linalg.eigh(tangent.T @ curvature @ tangent)
    if eigenvalues[0] >= -_SIGN_TOLERANCE * np.max(np.abs(eigenvalues)):
        return None
    direction = tangent @ eigenvectors[:, 0]
    return np.asarray(direction / np.max(np.abs(direction)), dtype=np.float64)


def _check_problem(
    assembly: Assembly,
    minimize: str,
    variables: Mapping[str, tuple[float, float]],
    fixed: Mapping[str, float],
    constraints: Sequence[Constraint],
    start: Mapping[str, float],
) -> None:
    """Refuse an optimization problem that does not fit its assembly.

    Parameters
    ----------
    assembly : Assembly
        The models to optimize.
    minimize : str
        Name of the quantity to minimize.
    variables : Mapping[str, tuple[float, float]]
        The inputs to vary, each with its lower and upper limit, in the units of the
        input.
    fixed : Mapping[str, float]
        The values of the other inputs, in the units of each input.
    constraints : Sequence[Constraint]
        The constraints.
    start : Mapping[str, float]
        Where to start each variable, in the units of the input.

    Raises
    ------
    ValueError
        If the problem names something that is not a quantity of the assembly, does
        not give every input exactly once, has no variable, has limits or a start that
        are out of order or not finite, or has a constraint with an unknown relation or
        a bound that is neither a finite number nor a name.
    """
    known = {*assembly.inputs, *assembly.outputs}
    named = [minimize, *(constraint.quantity for constraint in constraints)]
    named += [constraint.bound for constraint in constraints if isinstance(constraint.bound, str)]
    unknown = [name for name in named if name not in known]
    if unknown:
        raise ValueError(f"not quantities of this assembly: {', '.join(unknown)}")

    both = [name for name in variables if name in fixed]
    if both:
        raise ValueError(f"both a variable and fixed: {', '.join(both)}")
    given = {*variables, *fixed}
    missing = [name for name in assembly.inputs if name not in given]
    if missing:
        raise ValueError(f"inputs that are neither a variable nor fixed: {', '.join(missing)}")
    extra = [name for name in given if name not in assembly.inputs]
    if extra:
        raise ValueError(f"not inputs of this assembly: {', '.join(extra)}")

    if not variables:
        raise ValueError("there is no variable to optimize")
    unordered = [name for name, limits in variables.items() if not _are_ordered_limits(limits)]
    if unordered:
        raise ValueError(
            f"limits not two finite numbers with the lower below the upper: {', '.join(unordered)}"
        )
    outside = [
        name
        for name, value in start.items()
        if name not in variables
        or not _is_finite_number(value)
        or not variables[name][0] <= value <= variables[name][1]
    ]
    if outside:
        raise ValueError(f"start is not a variable within its limits: {', '.join(outside)}")

    relations = [str(c.relation) for c in constraints if c.relation not in _RELATIONS]
    if relations:
        raise ValueError(f"unknown relations in constraints: {', '.join(relations)}")
    bounds = [
        c.quantity
        for c in constraints
        if not (isinstance(c.bound, str) or _is_finite_number(c.bound))
    ]
    if bounds:
        raise ValueError(f"bound is neither a finite number nor a name, for: {', '.join(bounds)}")


def _are_ordered_limits(limits: object) -> bool:
    """Tell whether a value can serve as the limits of a variable.

    Parameters
    ----------
    limits : object
        The value given as the limits of a variable.

    Returns
    -------
    bool
        Whether it is a pair of real numbers that are finite, with the first below
        the second.
    """
    as_array = np.asarray(limits)
    if as_array.shape != (2,) or not _is_real(as_array):
        return False
    return bool(np.all(np.isfinite(as_array)) and as_array[0] < as_array[1])


def _is_finite_number(value: object) -> bool:
    """Tell whether a value is a finite real number.

    Parameters
    ----------
    value : object
        The value given as a bound or a start.

    Returns
    -------
    bool
        Whether it is a real scalar that is finite and not a boolean, such as a
        Python number or a NumPy or JAX scalar.
    """
    if isinstance(value, bool) or value is None:
        return False
    as_array = np.asarray(value)
    return bool(as_array.ndim == 0 and _is_real(as_array) and np.isfinite(as_array))


def _is_real(values: NDArray[np.generic]) -> bool:
    """Tell whether an array holds real numbers.

    Parameters
    ----------
    values : NDArray[np.generic]
        An array of any type.

    Returns
    -------
    bool
        Whether its elements are floating-point numbers or integers.
    """
    return bool(np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer))


def _check_scalars(
    minimize: str, constraints: Sequence[Constraint], quantities: Mapping[str, Array]
) -> None:
    """Refuse a problem whose minimized or constrained quantities are not scalars.

    Parameters
    ----------
    minimize : str
        Name of the quantity to minimize.
    constraints : Sequence[Constraint]
        The constraints.
    quantities : Mapping[str, Array]
        Every quantity of the assembly at the starting point, in the units of its
        model.

    Raises
    ------
    ValueError
        If the minimized quantity, a constrained quantity or a bound quantity is an
        array with more than one dimension or element.
    """
    named = [minimize, *(constraint.quantity for constraint in constraints)]
    named += [constraint.bound for constraint in constraints if isinstance(constraint.bound, str)]
    arrays = [name for name in dict.fromkeys(named) if quantities[name].ndim != 0]
    if arrays:
        raise ValueError(f"not scalars: {', '.join(arrays)}")


def _scale_of(value: Array | float) -> float:
    """Return the size of a number for use as a scale, or 1 if it has none.

    Parameters
    ----------
    value : Array or float
        A scalar, in any units.

    Returns
    -------
    float
        Its absolute value, in the same units, or 1 if that is zero or not finite.
    """
    size = abs(float(value))
    return size if np.isfinite(size) and size > 0.0 else 1.0


def _constraint_scale(constraint: Constraint, quantities: Mapping[str, Array]) -> float:
    """Choose the scale of a constraint from its bound at the starting point.

    Parameters
    ----------
    constraint : Constraint
        The constraint.
    quantities : Mapping[str, Array]
        Every quantity of the assembly at the starting point, in the units of its
        model.

    Returns
    -------
    float
        The size of the bound, in the units of the constrained quantity. Where the
        bound is zero, the size of the constrained quantity at the start, or 1.
    """
    bound = _bound_value(constraint, quantities)
    if float(bound) != 0.0:
        return _scale_of(bound)
    return _scale_of(quantities[constraint.quantity])


def _margin(constraint: Constraint, quantities: Mapping[str, Array]) -> Array:
    """Compute how far a constraint is from being violated.

    Parameters
    ----------
    constraint : Constraint
        The constraint.
    quantities : Mapping[str, Array]
        Every quantity of the assembly, in the units of its model.

    Returns
    -------
    Array
        The margin, in the units of the constrained quantity: zero or positive where an
        inequality holds, and zero where an equality holds.
    """
    difference = quantities[constraint.quantity] - _bound_value(constraint, quantities)
    return -difference if constraint.relation == "at_most" else difference


def _bound_value(constraint: Constraint, quantities: Mapping[str, Array]) -> Array | float:
    """Return the value of a constraint's bound.

    Parameters
    ----------
    constraint : Constraint
        The constraint.
    quantities : Mapping[str, Array]
        Every quantity of the assembly, in the units of its model.

    Returns
    -------
    Array or float
        The bound, in the units of the constrained quantity: the named quantity where
        the bound is a name, and the number itself otherwise.
    """
    if isinstance(constraint.bound, str):
        return quantities[constraint.bound]
    return constraint.bound


def _component(
    vector_function: Callable[[Array], Array], index: int
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Wrap one component of a JAX function for the optimizer, which works in NumPy.

    Parameters
    ----------
    vector_function : Callable[[Array], Array]
        A function of the scaled variables whose result has one entry per constraint
        along its first axis, dimensionless.
    index : int
        Which entry to return.

    Returns
    -------
    Callable[[NDArray[np.float64]], NDArray[np.float64]]
        A function of the scaled variables that returns that entry as a NumPy array.
    """

    def _component_for_solver(scaled_variables: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the wrapped function and return one of its entries."""
        return np.asarray(vector_function(jnp.asarray(scaled_variables))[index], dtype=np.float64)

    return _component_for_solver
