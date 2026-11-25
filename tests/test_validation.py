import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from bforge._validation import as_vectors


def test_converts_integers_to_a_float64_jax_array() -> None:
    vectors = as_vectors([[1, 2, 3], [4, 5, 6]], "position")

    assert isinstance(vectors, jax.Array)
    assert vectors.dtype == jnp.float64
    assert_array_equal(vectors, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_converts_float32_to_float64() -> None:
    assert as_vectors(np.ones((2, 3), dtype=np.float32), "position").dtype == jnp.float64


def test_accepts_zero_vectors() -> None:
    assert as_vectors(np.empty((0, 3)), "position").shape == (0, 3)


@pytest.mark.parametrize("shape", [(3,), (2, 2), (3, 1), (1, 2, 3), ()])
def test_wrong_shape_raises_value_error_naming_the_argument(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"coil_centre must have shape \(N, 3\)"):
        as_vectors(np.zeros(shape), "coil_centre")
