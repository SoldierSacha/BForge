"""Guard for operations whose derivative is not finite at an edge of their domain."""

from collections.abc import Callable
from functools import reduce

import jax.numpy as jnp
from jax import Array
from jax.lax import stop_gradient
from numpy.typing import ArrayLike


def guarded(
    operation: Callable[..., Array],
    is_defined: ArrayLike,
    *arguments: ArrayLike,
    otherwise: ArrayLike | None = None,
    hold: bool = False,
) -> Array:
    """Evaluate an operation where it is defined, and give another value elsewhere.

    A division by zero, the root of zero and the logarithm of zero have a derivative
    that is ``inf`` or ``nan``. Reverse-mode differentiation multiplies it by the zero
    that every other element of a result passes back, and forward-mode differentiation
    by the zero rate of every argument that is held, and either product is ``nan``.
    Here the operation passes no derivative on where it is undefined, and the value
    wanted there is put in afterwards. The derivative there is then that of the value
    put in, zero for a constant, and that of no other element is changed.

    Parameters
    ----------
    operation : Callable[..., Array]
        Function of ``arguments``. Every quantity that can make it undefined must be
        one of them, and not a variable that the function takes from its surroundings.
    is_defined : ArrayLike
        Whether the operation has a finite value and finite derivatives, of a shape
        that broadcasts against the arguments.
    *arguments : ArrayLike
        Arguments of the operation, in any units.
    otherwise : ArrayLike or None, optional
        Value of the result where ``is_defined`` is false, in the units of the
        result. The default is the value that the operation itself has there, with a
        derivative of zero. A constant has a derivative of zero too. A quantity that
        is differentiated keeps its derivatives, so it must have finite ones there.
    hold : bool, optional
        What the operation is given where ``is_defined`` is false. By default each
        argument is replaced by 1 there, so that the operation is evaluated inside its
        domain, and its own value there, where ``otherwise`` asks for it, is taken
        from a second evaluation. With ``hold`` the arguments keep their values and
        only their derivatives are cut, for an operation that has no value at
        arguments of 1, as one of the shape of a coil, and its value there is that of
        the one evaluation. That is sound where everything that the operation is
        differentiated by is one of ``arguments``, and where an element at which it
        is undefined enters the result of no other element.

    Returns
    -------
    Array
        The result of the operation, in its units, of the broadcast shape of
        ``is_defined`` and the result. Where ``is_defined`` is false it is
        ``otherwise``, with the derivatives of ``otherwise``: zero for the default and
        for a constant.

    Notes
    -----
    What follows the guard must not undo it. A result that is ``inf`` or ``nan`` may
    be added to other quantities and multiplied by constants. A product of it with a
    quantity that is differentiated has that result as its derivative, and needs a
    guard of its own, in which the result is an argument.
    """
    is_inside = jnp.asarray(is_defined)
    values = [jnp.asarray(argument, dtype=jnp.float64) for argument in arguments]
    if hold:
        result = operation(*(jnp.where(is_inside, value, stop_gradient(value)) for value in values))
        outside = stop_gradient(result) if otherwise is None else jnp.asarray(otherwise)
        return jnp.where(is_inside, result, outside)
    stand_ins = [jnp.where(is_inside, value, 1.0) for value in values]
    outside = stop_gradient(operation(*values)) if otherwise is None else jnp.asarray(otherwise)
    return jnp.where(is_inside, operation(*stand_ins), outside)


def guarded_formula(
    formula: Callable[..., Array], *arguments: ArrayLike, is_smooth: ArrayLike = True
) -> Array:
    """Evaluate a formula of scalars so that no derivative passes where it has no value.

    A quotient by zero, a root of a negative number and a logarithm of zero show in the
    value of a formula, and so does an argument that is ``nan`` or ``inf`` because the
    model that it came from had no value. This finds them all from the value, which it
    takes first, and holds the arguments wherever that value is not finite.

    Parameters
    ----------
    formula : Callable[..., Array]
        Function of ``arguments`` that works entry by entry on arrays that broadcast.
        Everything that it is differentiated by must be one of them.
    *arguments : ArrayLike
        Arguments of the formula, in any units, of shapes that broadcast against each
        other.
    is_smooth : ArrayLike, optional
        False where the formula has a finite value and a derivative that is not, as a
        root has at zero. The default is that it has no such place.

    Returns
    -------
    Array
        The value of the formula, in its units, with the broadcast shape of the
        arguments. Where it is not finite, where an argument is ``nan`` and where
        ``is_smooth`` is false, its derivative with respect to everything is zero.

    Notes
    -----
    The formula is evaluated twice, the first time for its value alone, so this is for
    formulas that are cheap. One that is not states its domain and calls `guarded`.
    """
    values = [jnp.asarray(argument, dtype=jnp.float64) for argument in arguments]
    has_value = jnp.isfinite(stop_gradient(formula(*values)))
    is_defined = none_is_nan(*values) & has_value & jnp.asarray(is_smooth)
    return guarded(formula, is_defined, *values, hold=True)


def none_is_nan(*quantities: ArrayLike) -> Array:
    """Find where none of some quantities is ``nan``.

    A result of one model is an argument of another, and a product with an argument that
    is ``nan`` has that argument as its derivative. This is the part of ``is_defined``
    of `guarded` that keeps such a product from passing a derivative on.

    Parameters
    ----------
    *quantities : ArrayLike
        The quantities, in any units, of shapes that broadcast against each other.

    Returns
    -------
    Array
        True where every quantity is a number, ``inf`` included, with their broadcast
        shape.
    """
    return reduce(
        jnp.logical_and,
        (~jnp.isnan(jnp.asarray(quantity, dtype=jnp.float64)) for quantity in quantities),
    )


def all_positive(*quantities: ArrayLike) -> Array:
    """Whether every one of some quantities is above zero.

    Parameters
    ----------
    *quantities : ArrayLike
        The quantities, in any units, of shapes that broadcast against each other.

    Returns
    -------
    Array
        True where every quantity is above zero, with their broadcast shape. A
        quantity that is ``nan`` is not above zero.
    """
    return reduce(
        jnp.logical_and,
        (jnp.asarray(quantity, dtype=jnp.float64) > 0.0 for quantity in quantities),
    )


def every_entry_is_finite(*quantities: ArrayLike) -> Array:
    """Whether no entry of some quantities is ``nan`` or infinite.

    A result that is taken from whole arrays, as a sum over the points of a surface or a
    smooth minimum over the pieces of a coil set is, has no value where one entry of
    them has none. This is the part of ``is_defined`` of `guarded` that finds it.

    Parameters
    ----------
    *quantities : ArrayLike
        The quantities, in any units and of any shapes, which need not broadcast.

    Returns
    -------
    Array
        True where every entry of every quantity is finite, a scalar. It is true for no
        quantities and for quantities without entries.
    """
    return reduce(
        jnp.logical_and,
        (jnp.all(jnp.isfinite(jnp.asarray(quantity))) for quantity in quantities),
        jnp.asarray(True),
    )
