import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from bforge import circular_loop_on_axis_field

# CODATA 2022 value in H/m (doi:10.1103/RevModPhys.97.025002), written out here so
# that the expected values below do not depend on the constant the library uses.
MU_0_CODATA_2022 = 1.25663706127e-6


def axis_positions(axial_coordinates: list[float] | NDArray[np.float64]) -> NDArray[np.float64]:
    """Return points (0, 0, z) on the loop axis, in m, with shape (N, 3)."""
    position = np.zeros((len(axial_coordinates), 3))
    position[:, 2] = axial_coordinates
    return position


def biot_savart_loop_field(
    position: NDArray[np.float64],
    coil_radius: float,
    coil_current: float,
    element_count: int = 3600,
) -> NDArray[np.float64]:
    """Sum the Biot-Savart law over line elements of the loop.

    Independent of the closed form under test: it evaluates
    B = (MU_0 I / 4 pi) * sum(dl x r / |r|^3), Griffiths 4th ed. Eq. 5.34, with
    the loop in the z = 0 plane and the current counter-clockwise seen from +z.
    """
    azimuth = np.linspace(0.0, 2.0 * np.pi, element_count, endpoint=False)
    zeros = np.zeros(element_count)
    element_position = coil_radius * np.column_stack([np.cos(azimuth), np.sin(azimuth), zeros])
    element_length = coil_radius * 2.0 * np.pi / element_count
    line_element = element_length * np.column_stack([-np.sin(azimuth), np.cos(azimuth), zeros])
    separation = position[:, np.newaxis, :] - element_position[np.newaxis, :, :]
    distance = np.linalg.norm(separation, axis=2, keepdims=True)
    summed_elements: NDArray[np.float64] = np.sum(
        np.cross(line_element[np.newaxis, :, :], separation) / distance**3, axis=1
    )
    return MU_0_CODATA_2022 * coil_current / (4.0 * np.pi) * summed_elements


def test_field_at_the_centre_of_the_loop() -> None:
    # Griffiths Eq. 5.41 at z = 0 reduces to MU_0 I / (2 R). With R = 0.5 m and
    # I = 1000 A that is 1000 MU_0 = 1.25663706127e-3 T.
    magnetic_field = circular_loop_on_axis_field(
        axis_positions([0.0]), coil_radius=0.5, coil_current=1000.0
    )

    assert_allclose(magnetic_field, [[0.0, 0.0, 1.25663706127e-3]], rtol=1e-12)


def test_field_at_a_point_above_and_below_the_loop() -> None:
    # Griffiths Eq. 5.41 with R = 3 m, z = +-4 m, I = 250 A:
    # (R^2 + z^2)^(3/2) = 25^(3/2) = 125, so B_z = MU_0 * 250 * 9 / (2 * 125) = 9 MU_0.
    # The field has the same direction on both sides of the loop.
    expected_axial_field = 9.0 * MU_0_CODATA_2022

    magnetic_field = circular_loop_on_axis_field(
        axis_positions([4.0, -4.0]), coil_radius=3.0, coil_current=250.0
    )

    expected_magnetic_field = [[0.0, 0.0, expected_axial_field], [0.0, 0.0, expected_axial_field]]
    assert_allclose(magnetic_field, expected_magnetic_field, rtol=1e-12)


def test_agrees_with_a_direct_biot_savart_sum() -> None:
    position = axis_positions([-2.5, -0.3, 0.0, 0.1, 0.75, 6.0])
    coil_radius = 0.75
    coil_current = -4.2e3

    magnetic_field = circular_loop_on_axis_field(position, coil_radius, coil_current)

    expected_magnetic_field = biot_savart_loop_field(position, coil_radius, coil_current)
    assert_allclose(magnetic_field[:, 2], expected_magnetic_field[:, 2], rtol=1e-12)


def test_far_field_tends_to_a_magnetic_dipole() -> None:
    # On its axis a dipole of moment m = I pi R^2 has B_z = MU_0 m / (2 pi z^3)
    # (Griffiths 4th ed. Eq. 5.88 at theta = 0). At z = 1000 R the loop differs
    # from it by a relative 1.5 (R / z)^2 = 1.5e-6.
    coil_radius = 0.2
    coil_current = 5.0e4
    axial_coordinate = 1000.0 * coil_radius
    dipole_moment = coil_current * np.pi * coil_radius**2
    expected_axial_field = MU_0_CODATA_2022 * dipole_moment / (2.0 * np.pi * axial_coordinate**3)

    magnetic_field = circular_loop_on_axis_field(
        axis_positions([axial_coordinate]), coil_radius, coil_current
    )

    assert_allclose(magnetic_field[0, 2], expected_axial_field, rtol=1e-5)


def test_line_integral_along_the_axis_obeys_amperes_law() -> None:
    # The axis, closed at infinity, links the loop once, so the integral of B_z dz
    # over the whole axis is MU_0 I (Ampere's law in integral form, Griffiths 4th ed.
    # Sec. 5.3.3). Stopping at |z| = 1000 R leaves out a relative (R / z)^2 / 2 = 5e-7.
    coil_radius = 1.5
    coil_current = 2.0e3
    axial_coordinate = np.linspace(-1000.0 * coil_radius, 1000.0 * coil_radius, 200_001)
    magnetic_field = circular_loop_on_axis_field(
        axis_positions(axial_coordinate), coil_radius, coil_current
    )

    line_integral = np.trapezoid(magnetic_field[:, 2], axial_coordinate)
    assert_allclose(line_integral, MU_0_CODATA_2022 * coil_current, rtol=1e-5)


def test_field_is_linear_in_coil_current() -> None:
    position = axis_positions([-1.0, 0.0, 0.4])
    reference_field = circular_loop_on_axis_field(position, coil_radius=0.6, coil_current=1.0)

    doubled_field = circular_loop_on_axis_field(position, coil_radius=0.6, coil_current=2.0)
    reversed_field = circular_loop_on_axis_field(position, coil_radius=0.6, coil_current=-1.0)
    zero_field = circular_loop_on_axis_field(position, coil_radius=0.6, coil_current=0.0)

    assert_allclose(doubled_field, 2.0 * reference_field, rtol=1e-14)
    assert_allclose(reversed_field, -reference_field, rtol=1e-14)
    assert np.all(zero_field == 0.0)


def test_positive_current_gives_field_along_positive_z() -> None:
    # Right-hand rule: a current that is counter-clockwise seen from +z gives a
    # field along +z everywhere on the axis.
    magnetic_field = circular_loop_on_axis_field(
        axis_positions([-3.0, 0.0, 3.0]), coil_radius=1.0, coil_current=1.0
    )

    assert np.all(magnetic_field[:, 2] > 0.0)


def test_field_is_mirror_symmetric_about_the_loop_plane() -> None:
    axial_coordinates = [0.05, 0.9, 12.0]
    field_above = circular_loop_on_axis_field(
        axis_positions(axial_coordinates), coil_radius=0.9, coil_current=7.0
    )
    field_below = circular_loop_on_axis_field(
        axis_positions([-coordinate for coordinate in axial_coordinates]),
        coil_radius=0.9,
        coil_current=7.0,
    )

    assert_allclose(field_below, field_above, rtol=1e-14)


def test_transverse_components_are_exactly_zero() -> None:
    magnetic_field = circular_loop_on_axis_field(
        axis_positions([-2.0, 0.0, 0.3]), coil_radius=0.4, coil_current=-15.0
    )

    assert np.all(magnetic_field[:, :2] == 0.0)


def test_returns_float64_of_shape_n_by_3_for_integer_input() -> None:
    magnetic_field = circular_loop_on_axis_field([[0, 0, 1], [0, 0, 2]], 1.0, 1.0)

    assert magnetic_field.dtype == np.float64
    assert magnetic_field.shape == (2, 3)


def test_off_axis_points_give_nan_without_affecting_on_axis_points() -> None:
    position = np.array([[0.0, 0.0, 4.0], [1.0e-9, 0.0, 4.0], [0.0, -2.0, 4.0]])

    magnetic_field = circular_loop_on_axis_field(position, coil_radius=3.0, coil_current=250.0)

    # The on-axis row is the R = 3 m, z = 4 m, I = 250 A case above: B_z = 9 MU_0.
    assert_allclose(magnetic_field[0], [0.0, 0.0, 9.0 * MU_0_CODATA_2022], rtol=1e-12)
    assert np.all(np.isnan(magnetic_field[1:]))


def test_zero_radius_loop_gives_nan_at_its_own_position() -> None:
    # A loop of zero radius is a point conductor at the origin, so the origin is a
    # field point on the conductor. Away from it there is no current moment and no field.
    magnetic_field = circular_loop_on_axis_field(
        axis_positions([0.0, 1.0]), coil_radius=0.0, coil_current=10.0
    )

    assert np.all(np.isnan(magnetic_field[0]))
    assert np.all(magnetic_field[1] == 0.0)


@pytest.mark.parametrize(
    ("coil_radius", "expected_axial_field"),
    [(1.0e-120, 6.28318530635e113), (1.0e160, 6.28318530635e-167)],
)
def test_centre_field_is_right_where_powers_of_the_radius_leave_float_range(
    coil_radius: float, expected_axial_field: float
) -> None:
    # Griffiths Eq. 5.41 at z = 0 is MU_0 I / (2 R). With I = 1 A that is
    # MU_0 / 2 = 6.28318530635e-7 T m divided by R, which is an ordinary float
    # even though R^3 underflows for R = 1e-120 m and R^2 overflows for R = 1e160 m.
    magnetic_field = circular_loop_on_axis_field(
        axis_positions([0.0]), coil_radius, coil_current=1.0
    )

    assert_allclose(magnetic_field[0, 2], expected_axial_field, rtol=1e-12)


def test_field_one_radius_from_the_centre_where_squared_lengths_overflow() -> None:
    # Griffiths Eq. 5.41 at z = R is MU_0 I / (2 * 2^(3/2) R) = MU_0 I / (4 sqrt(2) R).
    # With R = z = 1e160 m neither R^2 nor z^2 is a float, but the field is.
    coil_radius = 1.0e160
    expected_axial_field = MU_0_CODATA_2022 / (4.0 * np.sqrt(2.0) * coil_radius)

    magnetic_field = circular_loop_on_axis_field(
        axis_positions([coil_radius]), coil_radius, coil_current=1.0
    )

    assert_allclose(magnetic_field[0, 2], expected_axial_field, rtol=1e-12)


def test_field_too_small_for_a_float_is_zero() -> None:
    # At z = 1e200 m from a loop with R = 1 m and I = 1 A, Griffiths Eq. 5.41 gives
    # MU_0 / (2e600) T, below the smallest float. pytest turns any overflow warning
    # raised on the way to that zero into an error.
    magnetic_field = circular_loop_on_axis_field(
        axis_positions([1.0e200]), coil_radius=1.0, coil_current=1.0
    )

    assert np.all(magnetic_field == 0.0)


def test_negative_radius_gives_the_field_of_its_absolute_value() -> None:
    # Griffiths Eq. 5.41 depends on R only through R^2.
    position = axis_positions([-0.7, 0.0, 2.0])

    magnetic_field = circular_loop_on_axis_field(position, coil_radius=-0.5, coil_current=30.0)

    expected_magnetic_field = circular_loop_on_axis_field(
        position, coil_radius=0.5, coil_current=30.0
    )
    assert_allclose(magnetic_field, expected_magnetic_field, rtol=1e-14)


@pytest.mark.parametrize("wrong_shape", [(3,), (2, 2), (2, 3, 1)])
def test_rejects_positions_of_the_wrong_shape(wrong_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"position must have shape \(N, 3\)"):
        circular_loop_on_axis_field(np.zeros(wrong_shape), coil_radius=1.0, coil_current=1.0)
