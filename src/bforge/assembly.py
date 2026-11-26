"""Assembly of models into one function of named quantities."""

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

ModelFunction = Callable[..., ArrayLike]
"""A model: a function whose parameter names are the quantities it needs."""

_REFUSED_PARAMETER_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.VAR_POSITIONAL,
    inspect.Parameter.VAR_KEYWORD,
)


@dataclass(frozen=True)
class Assembly:
    """Models joined into one function of named quantities.

    Create one with `assemble`.

    Attributes
    ----------
    inputs : tuple of str
        Names of the quantities that must be supplied, in the order in which the
        models first need them.
    outputs : tuple of str
        Names of the quantities that the models compute, in the order in which they
        are evaluated.
    """

    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    _models: Mapping[str, ModelFunction]
    _arguments: Mapping[str, tuple[str, ...]]

    def evaluate(self, values: Mapping[str, ArrayLike]) -> dict[str, Array]:
        """Compute every quantity from the inputs.

        Parameters
        ----------
        values : Mapping[str, ArrayLike]
            A value for each name in ``inputs``, each in the units its models expect.
            Arrays are broadcast by the models.

        Returns
        -------
        dict[str, Array]
            The inputs and the computed quantities by name, as ``float64`` arrays, each
            in the units of its model.

        Raises
        ------
        ValueError
            If an input is missing, or a value is given for a name that is not an
            input.
        """
        missing = [name for name in self.inputs if name not in values]
        if missing:
            raise ValueError(f"missing inputs: {', '.join(missing)}")
        unexpected = [name for name in values if name not in self.inputs]
        if unexpected:
            raise ValueError(f"not inputs of this assembly: {', '.join(unexpected)}")

        quantities = {name: jnp.asarray(values[name], dtype=jnp.float64) for name in self.inputs}
        for name in self.outputs:
            arguments = {argument: quantities[argument] for argument in self._arguments[name]}
            quantities[name] = jnp.asarray(self._models[name](**arguments), dtype=jnp.float64)
        return quantities


def assemble(models: Mapping[str, ModelFunction]) -> Assembly:
    """Join models into one function of named quantities.

    Each model computes one quantity, named by its key. The names of its parameters
    are the quantities it needs: another model's quantity, or an input of the
    assembly. A parameter with a default value is not a quantity and keeps its
    default, so ``functools.partial`` can fix an argument.

    Parameters
    ----------
    models : Mapping[str, ModelFunction]
        The models by the name of the quantity each computes. Each must accept its
        quantities as keyword arguments and return a value that JAX can convert to an
        array. The units of each quantity are those of its model.

    Returns
    -------
    Assembly
        The assembly, which evaluates the models in an order in which every quantity
        is computed before it is needed.

    Raises
    ------
    ValueError
        If a model has positional-only or variadic parameters, or if models need each
        other's quantities in a loop. A loop is resolved by removing one of its models,
        which makes its quantity an input, and constraining that input to equal the
        model's result in `optimize`.

    Examples
    --------
    >>> import bforge
    >>> box = bforge.assemble({
    ...     "volume": lambda area, depth: area * depth,
    ...     "area": lambda width, height: width * height,
    ... })
    >>> box.inputs
    ('width', 'height', 'depth')
    >>> float(box.evaluate({"width": 2.0, "height": 3.0, "depth": 4.0})["volume"])
    24.0
    """
    arguments = {name: _quantity_parameters(name, model) for name, model in models.items()}
    outputs = _evaluation_order(arguments)
    inputs = tuple(
        dict.fromkeys(
            argument for name in outputs for argument in arguments[name] if argument not in models
        )
    )
    return Assembly(inputs=inputs, outputs=outputs, _models=dict(models), _arguments=arguments)


def _quantity_parameters(name: str, model: ModelFunction) -> tuple[str, ...]:
    """List the parameters of a model that are quantities.

    Parameters
    ----------
    name : str
        The name of the quantity the model computes, for the error message.
    model : ModelFunction
        The model.

    Returns
    -------
    tuple of str
        The names of its parameters that have no default value.

    Raises
    ------
    ValueError
        If the model has positional-only or variadic parameters.
    """
    parameters = inspect.signature(model).parameters.values()
    if any(parameter.kind in _REFUSED_PARAMETER_KINDS for parameter in parameters):
        raise ValueError(
            f"the model of {name} must take its quantities as named parameters, "
            "not positional-only or variadic ones"
        )
    return tuple(
        parameter.name for parameter in parameters if parameter.default is inspect.Parameter.empty
    )


def _evaluation_order(arguments: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Order the models so that each quantity is computed before it is needed.

    Parameters
    ----------
    arguments : Mapping[str, tuple[str, ...]]
        The quantities each model needs, by the name of the quantity it computes.

    Returns
    -------
    tuple of str
        The computed quantities in evaluation order. Models that are ready at the same
        time keep the order in which they were given.

    Raises
    ------
    ValueError
        If models need each other's quantities in a loop.
    """
    order: list[str] = []
    waiting = list(arguments)
    while waiting:
        ready = [
            name
            for name in waiting
            if all(needed in order or needed not in arguments for needed in arguments[name])
        ]
        if not ready:
            raise ValueError(
                f"models depend on each other in a loop: {_find_loop(arguments, waiting)}"
            )
        order.extend(ready)
        waiting = [name for name in waiting if name not in ready]
    return tuple(order)


def _find_loop(arguments: Mapping[str, tuple[str, ...]], waiting: list[str]) -> str:
    """Describe one loop among models that cannot be ordered.

    Parameters
    ----------
    arguments : Mapping[str, tuple[str, ...]]
        The quantities each model needs, by the name of the quantity it computes.
    waiting : list of str
        The quantities that could not be ordered. Each needs another of them.

    Returns
    -------
    str
        The loop, as quantity names joined by arrows from each quantity to one that is
        computed from it, starting and ending on the same name.
    """
    path = [waiting[0]]
    while True:
        needed_by_last = next(needed for needed in arguments[path[-1]] if needed in waiting)
        if needed_by_last in path:
            loop = [*path[path.index(needed_by_last) :], needed_by_last]
            return " -> ".join(reversed(loop))
        path.append(needed_by_last)
