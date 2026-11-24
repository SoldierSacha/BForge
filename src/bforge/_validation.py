"""Shared validation of array arguments."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

VECTOR_COMPONENT_COUNT = 3


def validate_vector_array(vector_array: ArrayLike, argument_name: str) -> NDArray[np.float64]:
    """Convert an array of points or vectors to ``float64`` and check its shape.

    Parameters
    ----------
    vector_array : array_like
        Points or vectors in Cartesian ``(x, y, z)``, of shape ``(N, 3)``, in the
        SI unit of the quantity they hold.
    argument_name : str
        Name of the argument being validated, used in the error message.

    Returns
    -------
    numpy.ndarray
        The input as a ``float64`` array of shape ``(N, 3)``, in the same unit.

    Raises
    ------
    ValueError
        If the input does not have shape ``(N, 3)``.
    """
    validated_array = np.asarray(vector_array, dtype=np.float64)
    if validated_array.ndim != 2 or validated_array.shape[1] != VECTOR_COMPONENT_COUNT:
        raise ValueError(f"{argument_name} must have shape (N, 3), got {validated_array.shape}")
    return validated_array
