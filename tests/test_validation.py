import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge._validation import validate_vector_array


def test_returns_float64_array_with_the_same_values() -> None:
    position = validate_vector_array([[1, 2, 3], [4, 5, 6]], "position")

    assert position.dtype == np.float64
    assert position.shape == (2, 3)
    assert_allclose(position, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], rtol=1e-15)


def test_accepts_a_single_point_of_shape_1_by_3() -> None:
    assert validate_vector_array(np.zeros((1, 3)), "position").shape == (1, 3)


def test_accepts_an_empty_set_of_points() -> None:
    assert validate_vector_array(np.empty((0, 3)), "position").shape == (0, 3)


@pytest.mark.parametrize(
    "wrong_shape",
    [(3,), (), (4, 2), (4, 4), (4, 3, 1), (3, 1)],
)
def test_rejects_any_shape_other_than_n_by_3(wrong_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"position must have shape \(N, 3\)"):
        validate_vector_array(np.zeros(wrong_shape), "position")


def test_error_message_names_the_argument_and_the_shape_received() -> None:
    with pytest.raises(ValueError, match=r"coil_axis must have shape \(N, 3\), got \(3,\)"):
        validate_vector_array([0.0, 0.0, 1.0], "coil_axis")
