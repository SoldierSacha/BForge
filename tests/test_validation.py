import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from bforge._validation import as_scalar_set, as_square_matrix, as_vector_sets, as_vectors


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


def test_converts_sets_of_integer_vectors_to_a_float64_jax_array() -> None:
    vector_sets = as_vector_sets([[[1, 2, 3], [4, 5, 6]]], "coil_set_coefficients")

    assert isinstance(vector_sets, jax.Array)
    assert vector_sets.dtype == jnp.float64
    assert_array_equal(vector_sets, [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])


def test_accepts_no_sets_and_sets_of_no_vectors() -> None:
    assert as_vector_sets(np.empty((0, 4, 3)), "coil_set_coefficients").shape == (0, 4, 3)
    assert as_vector_sets(np.empty((2, 0, 3)), "coil_set_coefficients").shape == (2, 0, 3)


@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 4, 2), (1, 2, 4, 3), ()])
def test_wrong_shape_of_vector_sets_raises_value_error_naming_the_argument(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match=r"coil_set must have shape \(C, M, 3\)"):
        as_vector_sets(np.zeros(shape), "coil_set")


def test_converts_an_integer_matrix_to_a_float64_jax_array() -> None:
    matrix = as_square_matrix([[1, 2], [3, 4]], "inductance_matrix")

    assert isinstance(matrix, jax.Array)
    assert matrix.dtype == jnp.float64
    assert_array_equal(matrix, [[1.0, 2.0], [3.0, 4.0]])


def test_accepts_a_matrix_of_no_rows() -> None:
    assert as_square_matrix(np.empty((0, 0)), "inductance_matrix").shape == (0, 0)


@pytest.mark.parametrize("shape", [(2, 3), (3, 1), (2,), (2, 2, 2), ()])
def test_matrix_that_is_not_square_raises_value_error_naming_the_argument(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match=r"inductance_matrix must have shape \(C, C\)"):
        as_square_matrix(np.zeros(shape), "inductance_matrix")


def test_converts_integer_scalars_to_a_float64_jax_array() -> None:
    scalars = as_scalar_set([1, 2, 3], 3, "coil_currents")

    assert isinstance(scalars, jax.Array)
    assert scalars.dtype == jnp.float64
    assert_array_equal(scalars, [1.0, 2.0, 3.0])


def test_accepts_no_scalars_for_a_count_of_zero() -> None:
    assert as_scalar_set(np.empty(0), 0, "coil_currents").shape == (0,)


@pytest.mark.parametrize("shape", [(2,), (1,), (3, 1), (1, 3), ()])
def test_wrong_number_of_scalars_raises_value_error_naming_the_argument(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match=r"coil_currents must have shape \(3,\)"):
        as_scalar_set(np.zeros(shape), 3, "coil_currents")
