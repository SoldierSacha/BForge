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
# the first number, a fresh run from it moves no scaled variable by more than the
# second, and the scaled gradient of the Lagrangian is below the third.
_FEASIBILITY_TOLERANCE = 1.0e-7
_POINT_TOLERANCE = 1.0e-7
_STATIONARITY_TOLERANCE = 1.0e-5
# A scaled variable this close to a limit counts as being on it.
_LIMIT_TOLERANCE = 1.0e-9
# The objective is rescaled at the start of each run by its gradient there, but never
# below this fraction of the first scale.
_SCALE_FLOOR = 1.0e-9
# A run that moves no scaled variable by more than this refines a point that an earlier
# run reached; a run that moves one further reaches a new point.
_REFINEMENT_MOVE = 1.0e-4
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
        Whether the final point satisfies the conditions for a constrained local
        optimum: every constraint holds, the gradient of the minimized quantity is
        balanced by those of the active constraints and limits, and a further run
        from it does not move it. If not, ``values`` is the last point tried and is
        not an optimum.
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
        constraint has an unknown relation or a bound that is neither a number nor a
        name, or the minimized quantity or a constrained one is not a scalar. An
        optimization that fails to converge raises nothing: see ``converged``.

    Notes
    -----
    The problem is solved by sequential least-squares quadratic programming, SLSQP
    [1]_, as implemented in SciPy, with the gradients of the minimized quantity and
    of the constraints computed exactly by JAX. Each variable is scaled to run from 0
    to 1 between its limits, the minimized quantity by the size of its gradient in
    those variables, and each constraint by its bound, so that quantities of very
    different sizes can be optimized together.

    The method can stop early when the minimized quantity varies much more steeply in
    some directions than in others. It is therefore run again from where it stopped,
    with the minimized quantity rescaled there, until a run no longer moves the point.
    The result is reported as converged only if that happened and the conditions for
    a local optimum hold at the final point, whatever the method itself reports.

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
        margins=jax.jit(_scaled_margins),
        margins_jacobian=jax.jit(jax.jacfwd(_scaled_margins)),
        is_equality=np.array(
            [constraint.relation == "equal_to" for constraint in constraints], dtype=bool
        ),
    )

    remaining_iterations = max(iteration_limit, 0)
    iteration_count = 0
    largest_move = np.inf
    first_scale = 0.0
    objective_scale = 1.0
    reached_scale = 0.0
    solver_multipliers = np.zeros(len(constraints))
    message = "no iteration was allowed"
    run_count = 0
    while run_count < _RUN_LIMIT and remaining_iterations >= 1 and largest_move > _POINT_TOLERANCE:
        run_count += 1
        objective_scale = max(_gradient_scale(problem, point), _SCALE_FLOOR * first_scale)
        first_scale = first_scale or objective_scale
        solution = _run(problem, point, objective_scale, remaining_iterations)
        new_point = np.clip(np.asarray(solution.x, dtype=np.float64), 0.0, 1.0)
        largest_move = float(np.max(np.abs(new_point - point)))
        # The scale under which the point was reached. A later run that only refines
        # the point rescales by the small gradient left there, which says nothing
        # about how close to stationary the point is.
        if largest_move > _REFINEMENT_MOVE or reached_scale == 0.0:
            reached_scale = objective_scale
        point = new_point
        iteration_count += int(solution.nit)
        remaining_iterations -= max(int(solution.nit), 1)
        solver_multipliers = _multipliers_in_given_order(solution, problem.is_equality)
        message = str(solution.message)

    converged = largest_move <= _POINT_TOLERANCE and _is_local_optimum(
        problem,
        point,
        solver_multipliers * objective_scale / (reached_scale or 1.0),
        reached_scale or 1.0,
    )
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
    margins: Callable[[Array], Array]
    """The margin of every constraint over its scale, in the order given."""
    margins_jacobian: Callable[[Array], Array]
    """The derivatives of the margins, one row per constraint."""
    is_equality: NDArray[np.bool_]
    """Which constraints are equalities, in the order given."""


def _gradient_scale(problem: _ScaledProblem, point: NDArray[np.float64]) -> float:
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
        The largest component of the gradient with respect to the scaled variables, in
        the units of the minimized quantity: how much it changes across the limits of
        one variable. Where the gradient is zero or not finite, the size of the
        quantity itself, or 1.
    """
    value, gradient = problem.objective_and_gradient(jnp.asarray(point))
    steepest = float(np.max(np.abs(np.asarray(gradient))))
    if np.isfinite(steepest) and steepest > 0.0:
        return steepest
    return _scale_of(value)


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


def _is_local_optimum(
    problem: _ScaledProblem,
    point: NDArray[np.float64],
    solver_multipliers: NDArray[np.float64],
    objective_scale: float,
) -> bool:
    """Check the conditions for a constrained local optimum at a point.

    Parameters
    ----------
    problem : _ScaledProblem
        The problem.
    point : NDArray[np.float64]
        The scaled variables, dimensionless.
    solver_multipliers : NDArray[np.float64]
        The multiplier of each constraint for the problem scaled by ``objective_scale``,
        dimensionless.
    objective_scale : float
        The scale of the minimized quantity under which the point was reached, in its
        units.

    Returns
    -------
    bool
        Whether every constraint holds, no inequality has a negative multiplier or a
        multiplier while it is slack, and the gradient of the minimized quantity less
        the multiplier-weighted gradients of the constraints has no component along
        which a variable is free to move.
    """
    margins = np.asarray(problem.margins(jnp.asarray(point)), dtype=np.float64)
    violation = np.where(problem.is_equality, np.abs(margins), np.maximum(-margins, 0.0))
    is_inequality = ~problem.is_equality
    slack_weight = np.where(is_inequality, solver_multipliers * np.maximum(margins, 0.0), 0.0)
    wrong_sign = np.where(is_inequality, np.maximum(-solver_multipliers, 0.0), 0.0)

    gradient = np.asarray(problem.objective_and_gradient(jnp.asarray(point))[1], dtype=np.float64)
    jacobian = np.asarray(problem.margins_jacobian(jnp.asarray(point)), dtype=np.float64)
    residual = gradient / objective_scale - solver_multipliers @ jacobian.reshape(
        margins.size, point.size
    )
    # At a lower limit a variable can only rise, so only a negative component matters,
    # and at an upper limit only a positive one.
    free_residual = np.where(
        point <= _LIMIT_TOLERANCE,
        np.maximum(-residual, 0.0),
        np.where(point >= 1.0 - _LIMIT_TOLERANCE, np.maximum(residual, 0.0), np.abs(residual)),
    )
    checks = (
        (violation, _FEASIBILITY_TOLERANCE),
        (slack_weight, _STATIONARITY_TOLERANCE),
        (wrong_sign, _STATIONARITY_TOLERANCE),
        (free_residual, _STATIONARITY_TOLERANCE),
    )
    return all(bool(np.all(values <= tolerance)) for values, tolerance in checks)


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
        a bound that is neither a number nor a name.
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
    unordered = [
        name
        for name, (low, high) in variables.items()
        if not (np.isfinite(low) and np.isfinite(high) and low < high)
    ]
    if unordered:
        raise ValueError(
            f"limits not finite with the lower below the upper: {', '.join(unordered)}"
        )
    outside = [
        name
        for name, value in start.items()
        if name not in variables or not variables[name][0] <= value <= variables[name][1]
    ]
    if outside:
        raise ValueError(f"start is not a variable within its limits: {', '.join(outside)}")

    relations = [str(c.relation) for c in constraints if c.relation not in _RELATIONS]
    if relations:
        raise ValueError(f"unknown relations in constraints: {', '.join(relations)}")
    bounds = [
        c.quantity
        for c in constraints
        if isinstance(c.bound, bool) or not isinstance(c.bound, (int, float, str))
    ]
    if bounds:
        raise ValueError(f"bound is neither a number nor a name, for: {', '.join(bounds)}")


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
