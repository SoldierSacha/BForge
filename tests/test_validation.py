import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from bforge._validation import (
    as_counted_or_uniform_vectors,
    as_counted_vectors,
    as_scalar_grid,
    as_scalar_or_scalar_set,
    as_scalar_set,
    as_scalars,
    as_square_matrix,
    as_surface_coefficients,
    as_vector_sets,
    as_vectors,
)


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


def test_converts_any_number_of_integer_scalars_to_a_float64_jax_array() -> None:
    scalars = as_scalars([1, 2, 3], "coil_currents")

    assert isinstance(scalars, jax.Array)
    assert scalars.dtype == jnp.float64
    assert_array_equal(scalars, [1.0, 2.0, 3.0])
    assert as_scalars(np.empty(0), "coil_currents").shape == (0,)


@pytest.mark.parametrize("shape", [(), (3, 1), (1, 3), (2, 2, 2)])
def test_scalars_that_are_not_one_row_raise_value_error_naming_the_argument(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match=r"coil_currents must have shape \(C,\)"):
        as_scalars(np.zeros(shape), "coil_currents")


def test_converts_a_counted_set_of_integer_vectors_to_a_float64_jax_array() -> None:
    vectors = as_counted_vectors([[1, 2, 3], [4, 5, 6]], 2, "plasma_surface_normal")

    assert isinstance(vectors, jax.Array)
    assert vectors.dtype == jnp.float64
    assert_array_equal(vectors, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert as_counted_vectors(np.empty((0, 3)), 0, "plasma_surface_normal").shape == (0, 3)


@pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 3), (2, 2), (1, 2, 3), ()])
def test_wrong_number_of_vectors_raises_value_error_naming_the_argument(
    shape: tuple[int, ...],
) -> None:
    # One vector is not repeated for every item.
    with pytest.raises(ValueError, match=r"plasma_surface_normal must have shape \(2, 3\)"):
        as_counted_vectors(np.zeros(shape), 2, "plasma_surface_normal")


def test_converts_integer_surface_coefficients_to_a_float64_jax_array() -> None:
    coefficients = as_surface_coefficients([[[3, 0]], [[1, 1]]], "plasma_surface_coefficients")

    assert isinstance(coefficients, jax.Array)
    assert coefficients.dtype == jnp.float64
    assert_array_equal(coefficients, [[[3.0, 0.0]], [[1.0, 1.0]]])


def test_accepts_surface_coefficients_of_no_poloidal_order_and_of_several_toroidal_orders() -> None:
    name = "plasma_surface_coefficients"

    assert as_surface_coefficients(np.empty((0, 3, 2)), name).shape == (0, 3, 2)
    assert as_surface_coefficients(np.zeros((4, 7, 2)), name).shape == (4, 7, 2)


@pytest.mark.parametrize(
    "shape", [(), (3,), (2, 3), (2, 2, 2), (2, 0, 2), (2, 4, 2), (2, 3, 3), (2, 3, 1), (1, 2, 3, 2)]
)
def test_wrong_shape_of_surface_coefficients_raises_value_error_naming_the_argument(
    shape: tuple[int, ...],
) -> None:
    # The toroidal orders run from -N to N, so the second axis has an odd length.
    with pytest.raises(
        ValueError, match=r"plasma_surface_coefficients must have shape \(M \+ 1, 2N \+ 1, 2\)"
    ):
        as_surface_coefficients(np.zeros(shape), "plasma_surface_coefficients")


def test_scalar_or_one_value_for_each_item_stands_for_every_item_of_every_set() -> None:
    name = "winding_pack_rotation"
    grid = as_scalar_grid(2, (2, 3), name)

    assert isinstance(grid, jax.Array)
    assert grid.dtype == jnp.float64
    assert_array_equal(grid, [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])
    assert_array_equal(as_scalar_grid([1, 2, 3], (2, 3), name), [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    assert_array_equal(as_scalar_grid([[1], [2]], (2, 3), name), [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    assert_array_equal(as_scalar_grid([[7]], (2, 3), name), [[7.0, 7.0, 7.0], [7.0, 7.0, 7.0]])
    assert_array_equal(
        as_scalar_grid([[1, 2, 3], [4, 5, 6]], (2, 3), name), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    )
    assert as_scalar_grid(0.5, (0, 3), name).shape == (0, 3)
    assert as_scalar_grid(0.5, (2, 0), name).shape == (2, 0)
    assert as_scalar_grid(np.empty((0, 3)), (0, 3), name).shape == (0, 3)


@pytest.mark.parametrize("shape", [(2,), (5,), (3, 3), (2, 4), (3, 1), (1, 2, 3), (2, 3, 1)])
def test_wrong_shape_of_a_scalar_grid_raises_value_error_naming_the_argument(
    shape: tuple[int, ...],
) -> None:
    # A shape broadcasts where it has no more axes and each axis, from the last, has a
    # length of one or the length asked for: two values do not stand for three points.
    with pytest.raises(
        ValueError,
        match=r"winding_pack_rotation must be a scalar or have a shape that broadcasts to "
        r"\(2, 3\), got",
    ):
        as_scalar_grid(np.zeros(shape), (2, 3), "winding_pack_rotation")


def test_scalar_stands_for_every_item_of_a_set() -> None:
    scalars = as_scalar_or_scalar_set(2, 3, "winding_pack_rotation")

    assert isinstance(scalars, jax.Array)
    assert scalars.dtype == jnp.float64
    assert_array_equal(scalars, [2.0, 2.0, 2.0])


def test_one_scalar_for_each_item_is_kept() -> None:
    assert_array_equal(
        as_scalar_or_scalar_set([1, 2, 3], 3, "winding_pack_rotation"), [1.0, 2.0, 3.0]
    )
    assert as_scalar_or_scalar_set(np.empty(0), 0, "winding_pack_rotation").shape == (0,)
    assert as_scalar_or_scalar_set(0.5, 0, "winding_pack_rotation").shape == (0,)


@pytest.mark.parametrize("shape", [(2,), (4,), (1,), (3, 1), (1, 3), (2, 3)])
def test_scalars_of_another_count_raise_value_error_naming_the_argument(
    shape: tuple[int, ...],
) -> None:
    message = r"winding_pack_rotation must have shape \(3,\) or be a scalar"
    with pytest.raises(ValueError, match=message):
        as_scalar_or_scalar_set(np.zeros(shape), 3, "winding_pack_rotation")


def test_one_vector_for_each_item_or_one_for_all_is_kept_as_given() -> None:
    for_each = as_counted_or_uniform_vectors([[1, 2, 3], [4, 5, 6]], 2, "magnetic_field")
    for_all = as_counted_or_uniform_vectors([[1, 2, 3]], 2, "magnetic_field")

    assert isinstance(for_each, jax.Array)
    assert for_each.dtype == jnp.float64
    assert_array_equal(for_each, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert_array_equal(for_all, [[1.0, 2.0, 3.0]])
    assert as_counted_or_uniform_vectors(np.empty((0, 3)), 0, "magnetic_field").shape == (0, 3)


@pytest.mark.parametrize("shape", [(3, 3), (3,), (2, 2), (1, 2, 3), (2, 1, 3), ()])
def test_vectors_of_another_count_raise_value_error_naming_the_argument(
    shape: tuple[int, ...],
) -> None:
    message = r"magnetic_field must have shape \(2, 3\) or \(1, 3\)"
    with pytest.raises(ValueError, match=message):
        as_counted_or_uniform_vectors(np.zeros(shape), 2, "magnetic_field")


def test_vectors_for_one_item_have_one_shape() -> None:
    with pytest.raises(ValueError, match=r"magnetic_field must have shape \(1, 3\), got \(5, 3\)"):
        as_counted_or_uniform_vectors(np.zeros((5, 3)), 1, "magnetic_field")
