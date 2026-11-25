"""Constrained optimization of an assembly of models."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import NDArray
from scipy.optimize import NonlinearConstraint
from scipy.optimize import minimize as scipy_minimize

from bforge.assembly import Assembly

# The optimizer works on scaled quantities of order one. It stops when the scaled
# objective changes by less than the first number, and a result counts as converged
# only if no scaled constraint is violated by more than the second.
_OBJECTIVE_TOLERANCE = 1.0e-12
_FEASIBILITY_TOLERANCE = 1.0e-7
_DEFAULT_ITERATION_LIMIT = 500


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
        Whether the optimizer reported success and every constraint holds at the
        final point. If not, ``values`` is the last point tried and is not an optimum.
    multipliers : tuple of float
        For each constraint, in the order given, the derivative of the minimized
        quantity at the optimum with respect to that constraint's bound, in the units
        of the minimized quantity per unit of the bound. It is zero for a constraint
        that does not limit the optimum. Where the bound is another quantity, it is
        the derivative with respect to a number added to that quantity.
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
        Name of the quantity to minimize. To maximize a quantity, add a model that
        returns its negative and minimize that.
    variables : Mapping[str, tuple[float, float]]
        The inputs to vary, each with its lower and upper limit in the units of the
        input. Both limits are required: they also set the scale of the variable.
    fixed : Mapping[str, float], optional
        The value of every other input, in the units of the input.
    constraints : Sequence[Constraint], optional
        Relations the optimum must satisfy, made with `at_least`, `at_most` and
        `equal_to`.
    start : Mapping[str, float], optional
        Where to start each variable, in the units of the input. The default is the
        middle of its limits. The method finds a local optimum, so the start matters
        when there are several.
    iteration_limit : int, optional
        Largest number of iterations. A value below 1 returns the starting point as
        not converged.

    Returns
    -------
    OptimizationResult
        Every quantity at the final point, whether the optimization converged, and the
        sensitivity of the optimum to each constraint.

    Raises
    ------
    ValueError
        If a name is not a quantity of the assembly, the variables and fixed inputs
        are not exactly its inputs, a lower limit is not below its upper limit, or a
        start lies outside its limits. An optimization that fails to converge raises
        nothing: see ``converged``.

    Notes
    -----
    The problem is solved by sequential least-squares quadratic programming, SLSQP
    [1]_, as implemented in SciPy, with the gradients of the minimized quantity and
    of the constraints computed exactly by JAX. Each variable is scaled to run from 0
    to 1 between its limits, the minimized quantity by its value at the start, and
    each constraint by its bound, so that quantities of very different sizes can be
    optimized together.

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
    scaled_start = (start_point - lower) / span

    def _quantities(scaled_variables: Array) -> dict[str, Array]:
        """Evaluate the assembly at a point given in scaled variables."""
        physical = jnp.asarray(lower) + scaled_variables * jnp.asarray(span)
        inputs: dict[str, Array | float] = dict(fixed_values)
        inputs.update({name: physical[index] for index, name in enumerate(names)})
        return assembly.evaluate(inputs)

    start_quantities = _quantities(jnp.asarray(scaled_start))
    objective_scale = _scale_of(start_quantities[minimize])
    constraint_scales = np.array(
        [_constraint_scale(constraint, start_quantities) for constraint in constraints],
        dtype=np.float64,
    )

    def _scaled_objective(scaled_variables: Array) -> Array:
        """Return the minimized quantity over its scale."""
        return _quantities(scaled_variables)[minimize] / objective_scale

    def _scaled_margins(scaled_variables: Array) -> Array:
        """Return the margin of every constraint over its scale."""
        values = _quantities(scaled_variables)
        margins = [
            _margin(constraint, values) / scale
            for constraint, scale in zip(constraints, constraint_scales, strict=True)
        ]
        return jnp.stack(margins) if margins else jnp.zeros((0,))

    objective_and_gradient = jax.jit(jax.value_and_grad(_scaled_objective))
    margins_function = jax.jit(_scaled_margins)
    margins_jacobian = jax.jit(jax.jacfwd(_scaled_margins))

    # SLSQP reports the multipliers of the equalities first, so they are passed first.
    solver_order = sorted(
        range(len(constraints)), key=lambda index: constraints[index].relation != "equal_to"
    )
    solver_constraints = [
        NonlinearConstraint(
            _component(margins_function, index),
            0.0,
            0.0 if constraints[index].relation == "equal_to" else np.inf,
            jac=_component(margins_jacobian, index),
        )
        for index in solver_order
    ]

    def _objective_for_solver(
        scaled_variables: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        """Return the scaled objective and its gradient as NumPy values."""
        value, gradient = objective_and_gradient(jnp.asarray(scaled_variables))
        return float(value), np.asarray(gradient, dtype=np.float64)

    solution = scipy_minimize(
        _objective_for_solver,
        scaled_start,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * len(names),
        constraints=solver_constraints,
        options={"maxiter": max(iteration_limit, 0), "ftol": _OBJECTIVE_TOLERANCE},
    )

    final_point = jnp.asarray(np.clip(solution.x, 0.0, 1.0))
    final_margins = np.asarray(_scaled_margins(final_point))
    is_equality = np.array(
        [constraint.relation == "equal_to" for constraint in constraints], dtype=bool
    )
    violation = np.where(is_equality, np.abs(final_margins), np.maximum(-final_margins, 0.0))
    is_feasible = bool(np.all(violation <= _FEASIBILITY_TOLERANCE))

    solver_multipliers = np.zeros(len(constraints))
    solver_multipliers[solver_order] = np.asarray(
        getattr(solution, "multipliers", np.zeros(len(constraints))), dtype=np.float64
    )[: len(constraints)]
    bound_signs = np.array(
        [-1.0 if constraint.relation == "at_most" else 1.0 for constraint in constraints]
    )
    # Adding zero turns the negative zero of an inactive upper bound into zero.
    multipliers = (
        bound_signs * solver_multipliers * float(objective_scale) / constraint_scales + 0.0
    )

    return OptimizationResult(
        values=_quantities(final_point),
        converged=bool(solution.success) and is_feasible,
        multipliers=tuple(float(multiplier) for multiplier in multipliers),
        iteration_count=int(solution.nit),
        message=str(solution.message),
    )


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
        not give every input exactly once, or has limits or a start that are out of
        order.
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

    unordered = [name for name, (low, high) in variables.items() if not low < high]
    if unordered:
        raise ValueError(f"lower limit not below upper limit: {', '.join(unordered)}")
    outside = [
        name
        for name, value in start.items()
        if name not in variables or not variables[name][0] <= value <= variables[name][1]
    ]
    if outside:
        raise ValueError(f"start is not a variable within its limits: {', '.join(outside)}")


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
