"""Validation of array arguments, shared by every public function."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike


def as_vectors(values: ArrayLike, name: str) -> Array:
    """Convert an argument to a ``float64`` array of Cartesian vectors.

    Parameters
    ----------
    values : ArrayLike
        The argument to check, of shape ``(N, 3)``. Its units are the caller's and
        are left unchanged.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    Array
        The argument as a ``float64`` JAX array of shape ``(N, 3)``, in the units it
        was given in.

    Raises
    ------
    ValueError
        If ``values`` does not have shape ``(N, 3)``.
    """
    vectors = jnp.asarray(values, dtype=jnp.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {vectors.shape}")
    return vectors


def as_vector_sets(values: ArrayLike, name: str) -> Array:
    """Convert an argument to a ``float64`` array of sets of Cartesian vectors.

    Parameters
    ----------
    values : ArrayLike
        The argument to check, of shape ``(C, M, 3)``: ``C`` sets of ``M`` vectors
        each. Its units are the caller's and are left unchanged.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    Array
        The argument as a ``float64`` JAX array of shape ``(C, M, 3)``, in the units
        it was given in.

    Raises
    ------
    ValueError
        If ``values`` does not have shape ``(C, M, 3)``.
    """
    vector_sets = jnp.asarray(values, dtype=jnp.float64)
    if vector_sets.ndim != 3 or vector_sets.shape[2] != 3:
        raise ValueError(f"{name} must have shape (C, M, 3), got {vector_sets.shape}")
    return vector_sets
