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


def as_square_matrix(values: ArrayLike, name: str) -> Array:
    """Convert an argument to a ``float64`` square matrix.

    Parameters
    ----------
    values : ArrayLike
        The argument to check, of shape ``(C, C)``. Its units are the caller's and
        are left unchanged.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    Array
        The argument as a ``float64`` JAX array of shape ``(C, C)``, in the units it
        was given in.

    Raises
    ------
    ValueError
        If ``values`` does not have shape ``(C, C)``.
    """
    matrix = jnp.asarray(values, dtype=jnp.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must have shape (C, C), got {matrix.shape}")
    return matrix


def as_scalar_set(values: ArrayLike, count: int, name: str) -> Array:
    """Convert an argument to a ``float64`` array of one scalar for each item of a set.

    Parameters
    ----------
    values : ArrayLike
        The argument to check, of shape ``(count,)``. Its units are the caller's and
        are left unchanged.
    count : int
        The number of items in the set, such as the coils of a coil set.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    Array
        The argument as a ``float64`` JAX array of shape ``(count,)``, in the units it
        was given in.

    Raises
    ------
    ValueError
        If ``values`` does not have shape ``(count,)``. One value is not repeated for
        every item.
    """
    scalars = jnp.asarray(values, dtype=jnp.float64)
    if scalars.shape != (count,):
        raise ValueError(f"{name} must have shape ({count},), got {scalars.shape}")
    return scalars


def as_scalar_or_scalar_set(values: ArrayLike, count: int, name: str) -> Array:
    """Convert an argument to a ``float64`` array of one scalar for each item of a set.

    Parameters
    ----------
    values : ArrayLike
        The argument to check: a scalar, which stands for every item, or an array of
        shape ``(count,)``. Its units are the caller's and are left unchanged.
    count : int
        The number of items in the set, such as the points of a coil.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    Array
        The argument as a ``float64`` JAX array of shape ``(count,)``, in the units it
        was given in. A scalar is repeated for every item.

    Raises
    ------
    ValueError
        If ``values`` is neither a scalar nor of shape ``(count,)``.
    """
    scalars = jnp.asarray(values, dtype=jnp.float64)
    if scalars.shape not in ((), (count,)):
        raise ValueError(f"{name} must have shape ({count},) or be a scalar, got {scalars.shape}")
    return jnp.broadcast_to(scalars, (count,))


def as_scalar_grid(values: ArrayLike, shape: tuple[int, int], name: str) -> Array:
    """Convert an argument to a ``float64`` array of one scalar for each item of each set.

    Parameters
    ----------
    values : ArrayLike
        The argument to check: a scalar, which stands for every item of every set, or
        an array of a shape that broadcasts to ``shape``, as one value for each item
        that stands for every set does. Its units are the caller's and are left
        unchanged.
    shape : tuple[int, int]
        The number of sets and the number of items in each, such as the coils of a
        coil set and the points of each coil.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    Array
        The argument as a ``float64`` JAX array of the shape ``shape``, in the units it
        was given in. A value that stands for several items is repeated for each.

    Raises
    ------
    ValueError
        If ``values`` is neither a scalar nor of a shape that broadcasts to ``shape``.
    """
    scalars = jnp.asarray(values, dtype=jnp.float64)
    # A shape broadcasts to another where it has no more axes, and each of its axes,
    # counted from the last, has a length of one or that of the other.
    broadcasts = scalars.ndim <= len(shape) and all(
        given in (1, wanted)
        for given, wanted in zip(reversed(scalars.shape), reversed(shape), strict=False)
    )
    if not broadcasts:
        raise ValueError(
            f"{name} must be a scalar or have a shape that broadcasts to {shape}, "
            f"got {scalars.shape}"
        )
    return jnp.broadcast_to(scalars, shape)


def as_scalars(values: ArrayLike, name: str) -> Array:
    """Convert an argument to a ``float64`` array of one scalar for each item of a set.

    The number of items is that of the argument itself, where `as_scalar_set` takes it
    from another argument.

    Parameters
    ----------
    values : ArrayLike
        The argument to check, of shape ``(C,)``. Its units are the caller's and are
        left unchanged.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    Array
        The argument as a ``float64`` JAX array of shape ``(C,)``, in the units it was
        given in.

    Raises
    ------
    ValueError
        If ``values`` does not have shape ``(C,)``.
    """
    scalars = jnp.asarray(values, dtype=jnp.float64)
    if scalars.ndim != 1:
        raise ValueError(f"{name} must have shape (C,), got {scalars.shape}")
    return scalars


def as_counted_vectors(values: ArrayLike, count: int, name: str) -> Array:
    """Convert an argument to a ``float64`` array of one Cartesian vector for each item.

    Parameters
    ----------
    values : ArrayLike
        The argument to check, of shape ``(count, 3)``. Its units are the caller's and
        are left unchanged.
    count : int
        The number of items, such as the points at which a field is given.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    Array
        The argument as a ``float64`` JAX array of shape ``(count, 3)``, in the units it
        was given in.

    Raises
    ------
    ValueError
        If ``values`` does not have shape ``(count, 3)``. One vector is not repeated for
        every item.
    """
    vectors = jnp.asarray(values, dtype=jnp.float64)
    if vectors.shape != (count, 3):
        raise ValueError(f"{name} must have shape ({count}, 3), got {vectors.shape}")
    return vectors


def as_counted_or_uniform_vectors(values: ArrayLike, count: int, name: str) -> Array:
    """Convert an argument to ``float64`` Cartesian vectors, one for each item or one for all.

    Parameters
    ----------
    values : ArrayLike
        The argument to check, of shape ``(count, 3)``, or of shape ``(1, 3)`` for one
        vector that stands for every item. Its units are the caller's and are left
        unchanged.
    count : int
        The number of items, such as the points at which a field is given.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    Array
        The argument as a ``float64`` JAX array of the shape it was given in, in the
        units it was given in. One vector is not repeated here: it broadcasts.

    Raises
    ------
    ValueError
        If ``values`` has neither the shape ``(count, 3)`` nor the shape ``(1, 3)``.
    """
    vectors = jnp.asarray(values, dtype=jnp.float64)
    if vectors.shape not in ((count, 3), (1, 3)):
        shapes = "(1, 3)" if count == 1 else f"({count}, 3) or (1, 3)"
        raise ValueError(f"{name} must have shape {shapes}, got {vectors.shape}")
    return vectors


def as_surface_coefficients(values: ArrayLike, name: str) -> Array:
    """Convert an argument to a ``float64`` array of Fourier coefficients of a surface.

    Parameters
    ----------
    values : ArrayLike
        The argument to check, of shape ``(M + 1, 2N + 1, 2)``: for each of the poloidal
        orders 0 to ``M`` and of the toroidal orders ``-N`` to ``N``, two coefficients.
        Its units are the caller's and are left unchanged.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    Array
        The argument as a ``float64`` JAX array of shape ``(M + 1, 2N + 1, 2)``, in the
        units it was given in.

    Raises
    ------
    ValueError
        If ``values`` does not have shape ``(M + 1, 2N + 1, 2)``. The second axis must
        have an odd length, and the first may have none.
    """
    coefficients = jnp.asarray(values, dtype=jnp.float64)
    if coefficients.ndim != 3 or coefficients.shape[1] % 2 != 1 or coefficients.shape[2] != 2:
        raise ValueError(f"{name} must have shape (M + 1, 2N + 1, 2), got {coefficients.shape}")
    return coefficients
