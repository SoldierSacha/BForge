"""Tests of the forces, the peak field, the stress and the field of a coil set.

The force per length on a coil is that of a filament in the regularized field of the
coil itself (S. Hurwitz, M. Landreman and T. M. Antonsen, arXiv:2310.09313, Eq. (21);
M. Landreman, S. Hurwitz and T. M. Antonsen, arXiv:2310.12087, Eq. (14)) and in the field
of the other coils (Eq. (8) of the first). The stress is that of J. Lion et al., Nucl.
Fusion 61, 126021 (2021), Eq. (44). The field of a coil set at given points is the sum
of Eq. (8) over every coil. Expected values come from closed forms that are
stated beside each test, from the field of a circular loop and of a polyline, which
release 0 validated, from the inductance matrix of pull request 4 by the principle of
virtual work, and from the self-force and the field in the conductor of one coil, which
pull requests 2 and 3 validated. None comes from the code under test.

The stack of turns is compared with a thin solenoid at a tolerance that was fixed in the
plan of pull request 5, before this code existed, from the closed forms of the same
test: section 7.2 of ``docs/validation.md``. The comparisons with SIMSOPT at the end are
the validation: their tolerances were fixed before SIMSOPT was run. The field of a
circular coil is compared with that of a loop at a tolerance that section 14.1 of
``docs/validation.md`` had before `curve_set_magnetic_field` existed.

Of the invariants CLAUDE.md lists, these apply and are tested: linearity in
``coil_current`` (the force and the stress are quadratic in the currents of the set, the
force that one coil exerts on another linear in each, and the peak field linear),
symmetry (rotation, translation, scaling, the order of the coils, the equal and opposite
forces of the coils on each other, and a winding pack laid on its side) and the far-field
limit, in which two loops are two dipoles and the field of a distant coil is uniform over
a winding pack. Zero divergence does not apply to them: a force per length is known on a
line only, and the peak field is sampled on the surface of a conductor only. The field
at given points is tested for all four: zero divergence, linearity in the currents,
symmetry and the field of a dipole far away.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from scipy.special import ellipe, ellipk

from bforge import (
    MU_0,
    coil_set_magnetic_energy,
    curve_filament_vertices,
    curve_force_per_length,
    curve_inductance_matrix,
    curve_position,
    curve_self_force_per_length,
    curve_set_force_per_length,
    curve_set_magnetic_field,
    curve_tangent,
    filament_magnetic_field,
    loop_magnetic_field,
    peak_force_per_length,
    winding_pack_binormal,
    winding_pack_magnetic_field,
    winding_pack_normal,
    winding_pack_peak_field,
    winding_pack_self_force_per_length,
    winding_pack_set_force_per_length,
    winding_pack_set_peak_field,
    winding_pack_set_stress,
)

FloatArray = NDArray[np.float64]

# A proper rotation: 0.7 rad about z, then 1.1 rad about x.
ROTATION: FloatArray = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
TRANSLATION: FloatArray = np.array([0.4, -1.3, 2.2])

# The two non-planar curves of tests/test_coil_force.py, of order 2 with no symmetry and
# about 1.6 m by 1 m, and a third of the same kind on the other side of the first. No two
# of them come closer than 1.1 m.
GENERAL_CURVE: FloatArray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.6, 0.0, 0.0],
        [0.1, 0.0, 0.25],
        [0.0, 0.05, 0.3],
    ]
)
OTHER_CURVE: FloatArray = (GENERAL_CURVE * np.array([0.8, 1.1, 0.9])) @ ROTATION.T + np.array(
    [[0.3, 0.2, 2.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
)
THIRD_CURVE: FloatArray = (GENERAL_CURVE * np.array([0.9, 1.2, 1.1])) @ ROTATION + np.array(
    [[-0.5, 0.4, -2.4], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
)
TWO_COILS: FloatArray = np.stack([GENERAL_CURVE, OTHER_CURVE])
THREE_COILS: FloatArray = np.stack([GENERAL_CURVE, OTHER_CURVE, THIRD_CURVE])
TWO_CURRENTS: FloatArray = np.array([3.0e5, -1.7e5])
THREE_CURRENTS: FloatArray = np.array([3.0e5, -1.7e5, 2.2e5])

# Seven points that are 0.78 m or more from each of the three curves.
OFF_COIL_POINTS: FloatArray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.2, 0.1, 0.9],
        [-1.5, -1.2, 1.0],
        [1.8, -1.5, -1.0],
        [-0.4, 0.6, -1.1],
        [3.0, 1.0, 0.5],
        [-2.5, 0.3, 2.0],
    ]
)

COIL_RADIUS = 2.0
COIL_CURRENT = 3.0e5
CONDUCTOR_RADIUS = 0.05
PACK_WIDTH = 0.06
PACK_RATIO = 1.5
PACK_HEIGHT = PACK_WIDTH / PACK_RATIO
PACK_ROTATION = 0.6

SetForce = Callable[[FloatArray, int, FloatArray], jax.Array]


def round_set_force(coil_set: FloatArray, point_count: int, coil_currents: FloatArray) -> jax.Array:
    """Force per length on a coil set with the round conductor of these tests."""
    return curve_set_force_per_length(coil_set, point_count, coil_currents, CONDUCTOR_RADIUS)


def pack_set_force(coil_set: FloatArray, point_count: int, coil_currents: FloatArray) -> jax.Array:
    """Force per length on a coil set with the winding pack of these tests."""
    return winding_pack_set_force_per_length(
        coil_set, point_count, coil_currents, PACK_WIDTH, PACK_RATIO
    )


def circle_coefficients(coil_radius: float, height: float = 0.0) -> FloatArray:
    """Coefficients of a circle about the z axis, counter-clockwise seen from +z."""
    return np.array([[0.0, 0.0, height], [0.0, coil_radius, 0.0], [coil_radius, 0.0, 0.0]])


def curve_speed(curve_coefficients: FloatArray, point_count: int) -> FloatArray:
    """Speed of a curve with respect to its parameter, on the uniform grid, in m."""
    row = np.arange(curve_coefficients.shape[0])
    harmonic = (row + 1) // 2
    grid = 2.0 * np.pi * np.arange(point_count) / point_count
    # A cosine is a sine a quarter turn ahead, and so is the derivative of each.
    phase = harmonic[None, :] * grid[:, None] + 0.5 * np.pi * (1 + (row + 1) % 2)[None, :]
    velocity = (harmonic[None, :] * np.sin(phase)) @ curve_coefficients
    speed: FloatArray = np.linalg.norm(velocity, axis=1)
    return speed


def net_force(
    force_per_length: jax.Array | FloatArray, curve_coefficients: FloatArray, point_count: int
) -> FloatArray:
    """Integrate a force per length along a curve, over the uniform grid, in N."""
    speed = curve_speed(curve_coefficients, point_count)
    total: FloatArray = (
        2.0 * np.pi / point_count * np.sum(np.asarray(force_per_length) * speed[:, None], axis=0)
    )
    return total


def coaxial_loop_force(
    first_radius: float, second_radius: float, separation: float, current_product: float
) -> float:
    """Attractive force between two coaxial circular loops with parallel currents, in N.

    The mutual inductance of the loops is the double integral along the two circles
    of J. C. Maxwell, A Treatise on Electricity and Magnetism, vol. 2, 1st ed. (1873),
    Art. 701, times ``mu_0 / (4 pi)`` for SI units, written in complete elliptic
    integrals: ``M = mu_0 sqrt(R1 R2) [(2/k - k) K(k^2) - (2/k) E(k^2)]`` with
    ``k^2 = 4 R1 R2 / ((R1 + R2)^2 + d^2)``. The closed form that this edition prints
    beside the integral has another prefactor, sign and modulus, and is not this one.
    The force is ``-I1 I2 dM/dd``, which is
    ``mu_0 I1 I2 d k / (4 sqrt(R1 R2)) [(2 - k^2) / (1 - k^2) E - 2 K]``, as
    tests/test_coil_force.py derives.
    """
    modulus_squared = (
        4.0 * first_radius * second_radius / ((first_radius + second_radius) ** 2 + separation**2)
    )
    bracket = (2.0 - modulus_squared) / (1.0 - modulus_squared) * ellipe(
        modulus_squared
    ) - 2.0 * ellipk(modulus_squared)
    return float(
        MU_0
        * current_product
        * separation
        * np.sqrt(modulus_squared)
        / (4.0 * np.sqrt(first_radius * second_radius))
        * bracket
    )


def rectangle_mean_distance(width: float, height: float) -> float:
    """Geometric mean distance of a rectangle from itself, in m.

    Maxwell, Treatise, Art. 692, example (6); Rosa and Grover (1912), p. 167.
    """
    diagonal_squared = width**2 + height**2
    logarithm = (
        0.5 * np.log(diagonal_squared)
        - width**2 / (12.0 * height**2) * np.log(diagonal_squared / width**2)
        - height**2 / (12.0 * width**2) * np.log(diagonal_squared / height**2)
        + 2.0 * width / (3.0 * height) * np.arctan(height / width)
        + 2.0 * height / (3.0 * width) * np.arctan(width / height)
        - 25.0 / 12.0
    )
    return float(np.exp(logarithm))


# The geometric mean distance of a disc of radius a from itself is a exp(-1/4) (Maxwell,
# Treatise, Art. 692, example (9)).
ROUND_MEAN_DISTANCE = CONDUCTOR_RADIUS * np.exp(-0.25)
PACK_MEAN_DISTANCE = rectangle_mean_distance(PACK_WIDTH, PACK_HEIGHT)


def hoop_force(coil_radius: float, coil_current: float, mean_distance: float) -> float:
    """Outward force per length on a circular coil with a small cross-section, in N/m.

    The self-inductance of a circular coil of radius ``R`` whose cross-section has the
    geometric mean distance ``D`` from itself is ``L = mu_0 R (ln(8 R / D) - 2)``
    (Maxwell, Treatise, Art. 706). The work of the force in a change of the radius is
    ``I^2 dL / 2``, so the force per length is ``mu_0 I^2 / (4 pi R) (ln(8 R / D) - 1)``.
    For a disc it is Eq. (9) of arXiv:2310.09313, with ``ln(8 R / a) - 3/4``.
    """
    return float(
        MU_0
        * coil_current**2
        / (4.0 * np.pi * coil_radius)
        * (np.log(8.0 * coil_radius / mean_distance) - 1.0)
    )


def loop_field(
    position: FloatArray, coil_radius: float, height: float, coil_current: float
) -> FloatArray:
    """Field of a circular loop about the z axis at a given height, in T."""
    field: FloatArray = np.asarray(
        loop_magnetic_field(position - np.array([0.0, 0.0, height]), coil_radius, coil_current)
    )
    return field


def coaxial_loops(
    second_radius: float, separation: float, second_current: float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Two coaxial circular coils: their coefficients, radii, heights and currents."""
    radii = np.array([COIL_RADIUS, second_radius])
    heights = np.array([0.0, separation])
    coil_set = np.stack(
        [circle_coefficients(radius, height) for radius, height in zip(radii, heights, strict=True)]
    )
    return coil_set, radii, heights, np.array([COIL_CURRENT, second_current])


def coaxial_loop_forces(
    second_radius: float,
    separation: float,
    second_current: float,
    point_count: int,
    mean_distance: float,
) -> FloatArray:
    """Force per length on each of two coaxial circular coils, of shape (2, N, 3), in N/m.

    Each coil is pushed outward by its hoop force and is a filament in the field of the
    other, which is that of a circular loop: ``I t x B`` with the tangent ``t`` along
    the azimuth.
    """
    coil_set, radii, heights, currents = coaxial_loops(second_radius, separation, second_current)
    forces = []
    for coil, other in ((0, 1), (1, 0)):
        position = np.asarray(curve_position(coil_set[coil], point_count))
        outward = position * np.array([1.0, 1.0, 0.0]) / radii[coil]
        tangent = np.cross(np.array([0.0, 0.0, 1.0]), outward)
        other_field = loop_field(position, radii[other], heights[other], currents[other])
        forces.append(
            hoop_force(radii[coil], currents[coil], mean_distance) * outward
            + currents[coil] * np.cross(tangent, other_field)
        )
    return np.stack(forces)


COAXIAL_CASES = [(1.4, 0.8, 2.0e5), (2.0, 1.0, -1.0e5), (3.0, -1.5, 2.0e5)]


# The force on two coaxial loops, in closed form.


@pytest.mark.parametrize(("second_radius", "separation", "second_current"), COAXIAL_CASES)
@pytest.mark.parametrize(
    ("set_force", "mean_distance"),
    [(round_set_force, ROUND_MEAN_DISTANCE), (pack_set_force, PACK_MEAN_DISTANCE)],
)
def test_force_on_two_coaxial_loops(
    set_force: SetForce,
    mean_distance: float,
    second_radius: float,
    separation: float,
    second_current: float,
) -> None:
    # The loops are at least half a radius apart, where the sum over 128 points of the
    # field of a loop is exact to rounding. A wrong sign or prefactor of either the
    # self-force or the force of the other loop would fail.
    point_count = 128
    coil_set, _, _, currents = coaxial_loops(second_radius, separation, second_current)
    force = np.asarray(set_force(coil_set, point_count, currents))
    expected = coaxial_loop_forces(
        second_radius, separation, second_current, point_count, mean_distance
    )
    assert force.shape == (2, point_count, 3)
    assert_allclose(force, expected, rtol=1e-10, atol=1e-10 * np.max(np.abs(expected)))


@pytest.mark.parametrize(("second_radius", "separation", "second_current"), COAXIAL_CASES)
def test_net_force_between_two_coaxial_loops_is_that_of_maxwell(
    second_radius: float, separation: float, second_current: float
) -> None:
    # The first loop is at z = 0 and the second at z = separation. Parallel currents
    # attract, so the force on the second loop is along -z when it is above the first
    # and the currents have the same sign, and the force on the first is opposite.
    point_count = 128
    coil_set, _, _, currents = coaxial_loops(second_radius, separation, second_current)
    force = np.asarray(round_set_force(coil_set, point_count, currents))
    expected = -coaxial_loop_force(
        COIL_RADIUS, second_radius, separation, COIL_CURRENT * second_current
    )
    assert_allclose(net_force(force[1], coil_set[1], point_count)[2], expected, rtol=1e-10)
    assert_allclose(net_force(force[0], coil_set[0], point_count)[2], -expected, rtol=1e-10)


def test_force_between_two_distant_loops_is_that_of_two_dipoles() -> None:
    # Two coaxial magnetic dipoles m1 and m2 along the axis, a distance d apart,
    # attract with the force 3 mu_0 m1 m2 / (2 pi d^4). It is the gradient of
    # m2 . B1 (D. J. Griffiths, Introduction to Electrodynamics, 4th ed., Eq. (6.3))
    # in the field B1 = mu_0 m1 / (2 pi z^3) of the first on its axis (Eq. (5.88)).
    # A loop has the moment I pi R^2, and the next term of the force is smaller by
    # the order of (R / d)^2, which is 1e-4 here.
    second_radius = 1.5
    separation = 200.0
    second_current = 2.0e5
    point_count = 16
    coil_set, _, _, currents = coaxial_loops(second_radius, separation, second_current)
    force = np.asarray(round_set_force(coil_set, point_count, currents))
    first_moment = COIL_CURRENT * np.pi * COIL_RADIUS**2
    second_moment = second_current * np.pi * second_radius**2
    expected = -3.0 * MU_0 * first_moment * second_moment / (2.0 * np.pi * separation**4)
    assert_allclose(net_force(force[1], coil_set[1], point_count)[2], expected, rtol=2e-3)


# The force on a coil set, from what is known of one coil and of two.


@pytest.mark.parametrize("curve", [GENERAL_CURVE, OTHER_CURVE])
def test_force_on_a_set_of_one_coil_is_its_self_force(curve: FloatArray) -> None:
    point_count = 32
    current = np.array([COIL_CURRENT])
    expected_round = np.asarray(
        curve_self_force_per_length(curve, point_count, COIL_CURRENT, CONDUCTOR_RADIUS)
    )
    expected_pack = np.asarray(
        winding_pack_self_force_per_length(curve, point_count, COIL_CURRENT, PACK_WIDTH, PACK_RATIO)
    )
    scale = np.max(np.abs(expected_round))
    assert_allclose(
        round_set_force(curve[None], point_count, current)[0],
        expected_round,
        rtol=1e-12,
        atol=1e-12 * scale,
    )
    assert_allclose(
        pack_set_force(curve[None], point_count, current)[0],
        expected_pack,
        rtol=1e-12,
        atol=1e-12 * scale,
    )


def mutual_force(coil_set: FloatArray, point_count: int, coil_currents: FloatArray) -> FloatArray:
    """Force per length that the other coils of a set exert on each coil, in N/m.

    It is the force on the set less the force that each coil exerts on itself, which
    `curve_self_force_per_length` gives.
    """
    force = np.asarray(round_set_force(coil_set, point_count, coil_currents))
    self_force = np.stack(
        [
            np.asarray(curve_self_force_per_length(curve, point_count, current, CONDUCTOR_RADIUS))
            for curve, current in zip(coil_set, coil_currents, strict=True)
        ]
    )
    mutual: FloatArray = force - self_force
    return mutual


def largest_relative_difference(computed: FloatArray, reference: FloatArray) -> float:
    """Largest difference at a point, as a vector, over the largest reference magnitude."""
    difference = np.linalg.norm(computed - reference, axis=-1)
    return float(np.max(difference) / np.max(np.linalg.norm(reference, axis=-1)))


def test_force_of_another_coil_is_that_of_its_polyline() -> None:
    # The field of the other coil from a polyline of 2000 segments through its centre
    # line, as pull request 2 computes the force between two coils. Section 4 of
    # docs/validation.md estimates the error of that polyline as 1.9e-6 of the force.
    point_count = 64
    mutual = mutual_force(TWO_COILS, point_count, TWO_CURRENTS)
    for coil, other in ((0, 1), (1, 0)):
        polyline_field = filament_magnetic_field(
            curve_position(TWO_COILS[coil], point_count),
            curve_filament_vertices(TWO_COILS[other], 2000),
            TWO_CURRENTS[other],
        )
        expected = np.asarray(
            curve_force_per_length(TWO_COILS[coil], point_count, TWO_CURRENTS[coil], polyline_field)
        )
        assert largest_relative_difference(mutual[coil], expected) < 1e-5


def test_force_of_the_other_coils_does_not_depend_on_the_conductor() -> None:
    point_count = 32
    round_force = np.asarray(round_set_force(THREE_COILS, point_count, THREE_CURRENTS))
    pack_force = np.asarray(pack_set_force(THREE_COILS, point_count, THREE_CURRENTS))
    for coil in range(3):
        round_self_force = np.asarray(
            curve_self_force_per_length(
                THREE_COILS[coil], point_count, THREE_CURRENTS[coil], CONDUCTOR_RADIUS
            )
        )
        pack_self_force = np.asarray(
            winding_pack_self_force_per_length(
                THREE_COILS[coil], point_count, THREE_CURRENTS[coil], PACK_WIDTH, PACK_RATIO
            )
        )
        assert_allclose(
            pack_force[coil] - pack_self_force,
            round_force[coil] - round_self_force,
            rtol=1e-9,
            atol=1e-9 * np.max(np.abs(round_force)),
        )


def shifted_energy(shift: jax.Array, coil: int, point_count: int) -> jax.Array:
    """Magnetic energy of the three coils with one of them displaced, in J."""
    moved = jnp.asarray(THREE_COILS).at[coil, 0].add(shift)
    matrix = curve_inductance_matrix(moved, point_count, CONDUCTOR_RADIUS)
    return coil_set_magnetic_energy(matrix, THREE_CURRENTS)


@pytest.mark.parametrize("coil", [0, 1, 2])
def test_net_force_on_a_coil_is_the_gradient_of_the_energy(coil: int) -> None:
    # At constant currents the force on a coil is the gradient of the magnetic energy
    # with respect to its displacement (Jackson, Classical Electrodynamics, 3rd ed.,
    # section 5.16; arXiv:2310.09313 derives its Eq. (9) so). The energy is that of the
    # inductance matrix of pull request 4, differentiated by JAX. A coil exerts no net
    # force on itself, so the gradient is compared with the force of the other coils.
    point_count = 128
    expected = np.asarray(jax.grad(shifted_energy)(jnp.zeros(3), coil, point_count))
    mutual = mutual_force(THREE_COILS, point_count, THREE_CURRENTS)
    computed = net_force(mutual[coil], THREE_COILS[coil], point_count)
    assert np.linalg.norm(expected) > 0.0
    assert_allclose(computed, expected, rtol=0.0, atol=1e-9 * np.linalg.norm(expected))


def test_coils_exert_equal_and_opposite_forces_on_each_other() -> None:
    point_count = 128
    mutual = mutual_force(THREE_COILS, point_count, THREE_CURRENTS)
    net_forces = np.stack(
        [net_force(mutual[coil], THREE_COILS[coil], point_count) for coil in range(3)]
    )
    largest = np.max(np.linalg.norm(net_forces, axis=1))
    assert largest > 0.0
    assert_allclose(np.sum(net_forces, axis=0), np.zeros(3), atol=1e-10 * largest)


# Invariants of the force.


@pytest.mark.parametrize("set_force", [round_set_force, pack_set_force])
def test_force_is_quadratic_in_the_currents(set_force: SetForce) -> None:
    point_count = 16
    force = np.asarray(set_force(THREE_COILS, point_count, THREE_CURRENTS))
    scale = np.max(np.abs(force))
    assert_allclose(
        set_force(THREE_COILS, point_count, -2.5 * THREE_CURRENTS),
        6.25 * force,
        rtol=1e-12,
        atol=1e-12 * scale,
    )
    assert_allclose(
        set_force(THREE_COILS, point_count, -THREE_CURRENTS), force, rtol=1e-12, atol=1e-12 * scale
    )


def test_force_of_one_coil_on_another_is_linear_in_each_current() -> None:
    point_count = 16
    mutual = mutual_force(TWO_COILS, point_count, TWO_CURRENTS)
    scale = np.max(np.abs(mutual))
    for factors in (np.array([1.0, -3.0]), np.array([0.5, 1.0])):
        scaled = mutual_force(TWO_COILS, point_count, factors * TWO_CURRENTS)
        assert_allclose(scaled, np.prod(factors) * mutual, rtol=1e-10, atol=1e-10 * scale)
    # A coil without current neither feels a force nor exerts one.
    without_second = np.asarray(
        round_set_force(TWO_COILS, point_count, TWO_CURRENTS * np.array([1.0, 0.0]))
    )
    self_force = curve_self_force_per_length(
        GENERAL_CURVE, point_count, TWO_CURRENTS[0], CONDUCTOR_RADIUS
    )
    assert_allclose(without_second[0], self_force, rtol=1e-12, atol=1e-12 * scale)
    assert_allclose(without_second[1], np.zeros((point_count, 3)), atol=0.0)


@pytest.mark.parametrize("set_force", [round_set_force, pack_set_force])
def test_force_is_perpendicular_to_the_coil(set_force: SetForce) -> None:
    point_count = 16
    force = np.asarray(set_force(THREE_COILS, point_count, THREE_CURRENTS))
    for coil in range(3):
        tangent = np.asarray(curve_tangent(THREE_COILS[coil], point_count))
        along = np.sum(force[coil] * tangent, axis=1)
        assert_allclose(along, np.zeros(point_count), atol=1e-12 * np.max(np.abs(force[coil])))


@pytest.mark.parametrize("set_force", [round_set_force, pack_set_force])
def test_force_turns_and_moves_with_the_coil_set(set_force: SetForce) -> None:
    point_count = 16
    moved = THREE_COILS @ ROTATION.T
    moved[:, 0, :] += TRANSLATION
    force = np.asarray(set_force(THREE_COILS, point_count, THREE_CURRENTS))
    assert_allclose(
        set_force(moved, point_count, THREE_CURRENTS),
        force @ ROTATION.T,
        rtol=1e-9,
        atol=1e-9 * np.max(np.abs(force)),
    )


def test_force_per_length_scales_inversely_with_the_size() -> None:
    # Scaling every length by a factor, the conductor included, at the same currents
    # divides every field by that factor, and so every force per length.
    scale = 7.5
    point_count = 16
    round_force = np.asarray(round_set_force(THREE_COILS, point_count, THREE_CURRENTS))
    pack_force = np.asarray(pack_set_force(THREE_COILS, point_count, THREE_CURRENTS))
    assert_allclose(
        curve_set_force_per_length(
            scale * THREE_COILS, point_count, THREE_CURRENTS, scale * CONDUCTOR_RADIUS
        ),
        round_force / scale,
        rtol=1e-10,
        atol=1e-10 * np.max(np.abs(round_force)),
    )
    assert_allclose(
        winding_pack_set_force_per_length(
            scale * THREE_COILS, point_count, THREE_CURRENTS, scale * PACK_WIDTH, PACK_RATIO
        ),
        pack_force / scale,
        rtol=1e-10,
        atol=1e-10 * np.max(np.abs(pack_force)),
    )


def test_force_follows_the_order_of_the_coils() -> None:
    point_count = 16
    order = [2, 0, 1]
    force = np.asarray(round_set_force(THREE_COILS, point_count, THREE_CURRENTS))
    assert_allclose(
        round_set_force(THREE_COILS[order], point_count, THREE_CURRENTS[order]),
        force[order],
        rtol=1e-10,
        atol=1e-10 * np.max(np.abs(force)),
    )


def test_rows_of_zeros_pad_a_coil_of_lower_order() -> None:
    point_count = 16
    circle = circle_coefficients(COIL_RADIUS, 2.5)
    padded_circle = np.concatenate([circle, np.zeros((2, 3))])
    force = np.asarray(
        round_set_force(np.stack([GENERAL_CURVE, padded_circle]), point_count, TWO_CURRENTS)
    )
    padded_set = np.concatenate(
        [np.stack([GENERAL_CURVE, padded_circle]), np.zeros((2, 4, 3))], axis=1
    )
    assert_allclose(
        round_set_force(padded_set, point_count, TWO_CURRENTS),
        force,
        rtol=1e-12,
        atol=1e-12 * np.max(np.abs(force)),
    )
    assert np.all(np.isfinite(force))


@pytest.mark.parametrize(("second_radius", "separation", "second_current"), COAXIAL_CASES)
def test_force_follows_the_size_of_the_winding_pack_through_a_logarithm_alone(
    second_radius: float, separation: float, second_current: float
) -> None:
    # The force of the other coil does not depend on the winding pack. The hoop force
    # of a circular coil is mu_0 I^2 / (4 pi R) (ln(8 R / D) - 1), with D the geometric
    # mean distance of the winding pack from itself, which is proportional to its size.
    # Halving both sides therefore adds mu_0 I^2 ln(2) / (4 pi R) along the radius, and
    # nothing else, while the field on the surface of the conductor nearly doubles.
    point_count = 128
    coil_set, radii, _, currents = coaxial_loops(second_radius, separation, second_current)
    force = np.asarray(pack_set_force(coil_set, point_count, currents))
    halved = np.asarray(
        winding_pack_set_force_per_length(
            coil_set, point_count, currents, 0.5 * PACK_WIDTH, PACK_RATIO
        )
    )
    for coil in range(2):
        position = np.asarray(curve_position(coil_set[coil], point_count))
        outward = position * np.array([1.0, 1.0, 0.0]) / radii[coil]
        added = MU_0 * currents[coil] ** 2 * np.log(2.0) / (4.0 * np.pi * radii[coil])
        assert_allclose(halved[coil] - force[coil], added * outward, rtol=1e-9, atol=1e-9 * added)


def test_largest_force_on_a_coil_set_resized_as_a_whole_is_that_of_the_plant() -> None:
    # By the Biot-Savart law every field of a coil set that is resized as a whole, with
    # its winding packs, follows the currents over the size, so the plant's scaling of
    # the largest force per length is exact there, whatever its slope: 1.7 times the size
    # at 0.6 of the currents has 0.36 / 1.7 of the force.
    point_count = 16
    size_factor = 1.7
    current_factor = 0.6
    reference_force = np.max(
        np.linalg.norm(pack_set_force(THREE_COILS, point_count, THREE_CURRENTS), axis=2)
    )
    resized_coils = size_factor * THREE_COILS
    resized_currents = current_factor * THREE_CURRENTS
    resized_force = np.max(
        np.linalg.norm(
            winding_pack_set_force_per_length(
                resized_coils, point_count, resized_currents, size_factor * PACK_WIDTH, PACK_RATIO
            ),
            axis=2,
        )
    )
    assert_allclose(resized_force, current_factor**2 / size_factor * reference_force, rtol=1e-10)
    assert_allclose(
        peak_force_per_length(
            current_factor,
            size_factor,
            size_factor * PACK_WIDTH,
            PACK_RATIO,
            1.0,
            1.0,
            PACK_WIDTH,
            PACK_RATIO,
            reference_force,
            -0.06,
        ),
        resized_force,
        rtol=1e-10,
    )


# A stack of turns of thin tape, against a thin solenoid.

SOLENOID_RADIUS = 1.0
SOLENOID_PITCH = 0.1
SOLENOID_TURN_COUNT = 81
SOLENOID_MIDDLE_TURN = SOLENOID_TURN_COUNT // 2
SOLENOID_TAPE_THICKNESS = 0.005
SOLENOID_CURRENT = 1.0e4
SOLENOID_POINT_COUNT = 128
SOLENOID_HEIGHTS: FloatArray = SOLENOID_PITCH * np.arange(
    -SOLENOID_MIDDLE_TURN, SOLENOID_MIDDLE_TURN + 1, dtype=np.float64
)
SOLENOID_COILS: FloatArray = np.stack(
    [circle_coefficients(SOLENOID_RADIUS, height) for height in SOLENOID_HEIGHTS]
)
SOLENOID_CURRENTS: FloatArray = np.full(SOLENOID_TURN_COUNT, SOLENOID_CURRENT)
# The tape is 5 mm along the radius, which is the normal of the winding pack of a
# circle, and one pitch along the axis: the turns touch.
SOLENOID_PACK_RATIO = SOLENOID_TAPE_THICKNESS / SOLENOID_PITCH


@pytest.fixture(scope="module")
def solenoid_force() -> FloatArray:
    force: FloatArray = np.asarray(
        winding_pack_set_force_per_length(
            SOLENOID_COILS,
            SOLENOID_POINT_COUNT,
            SOLENOID_CURRENTS,
            SOLENOID_TAPE_THICKNESS,
            SOLENOID_PACK_RATIO,
        )
    )
    return force


def stack_force_in_closed_form() -> FloatArray:
    """Force per length on each turn of the stack at its point (R, 0, z), (C, 3), in N/m.

    Each turn is pushed outward by its hoop force and is a filament in the field of
    every other turn, a circular loop. At (R, 0, z) the tangent is along +y, so
    ``I t x B`` is ``I (B_z, 0, -B_x)``.
    """
    relative_height = SOLENOID_HEIGHTS[:, None] - SOLENOID_HEIGHTS[None, :]
    position = np.stack(
        [
            np.full(relative_height.size, SOLENOID_RADIUS),
            np.zeros(relative_height.size),
            relative_height.ravel(),
        ],
        axis=1,
    )
    loop_fields = np.asarray(loop_magnetic_field(position, SOLENOID_RADIUS, SOLENOID_CURRENT))
    loop_fields = loop_fields.reshape(SOLENOID_TURN_COUNT, SOLENOID_TURN_COUNT, 3)
    # A turn is not in its own field as a filament, which diverges on it.
    same_turn = np.eye(SOLENOID_TURN_COUNT, dtype=bool)[:, :, None]
    other_field = np.sum(np.where(same_turn, 0.0, loop_fields), axis=1)
    outward = hoop_force(
        SOLENOID_RADIUS,
        SOLENOID_CURRENT,
        rectangle_mean_distance(SOLENOID_TAPE_THICKNESS, SOLENOID_PITCH),
    )
    force: FloatArray = np.stack(
        [
            outward + SOLENOID_CURRENT * other_field[:, 2],
            np.zeros(SOLENOID_TURN_COUNT),
            -SOLENOID_CURRENT * other_field[:, 0],
        ],
        axis=1,
    )
    return force


def sheet_field_at_its_radius(half_length: float) -> float:
    """Axial field of a cylindrical current sheet on itself, in its mid-plane, in T.

    The sheet has the radius and the current per length of the stack. Its field is the
    integral over the height of the field of a loop at its own radius, which grows as
    the logarithm of the distance where the height goes to zero. With the height as the
    square of the variable of integration the integrand vanishes there, and 400 points
    of Gauss-Legendre quadrature give the integral to better than 1e-6.
    """
    nodes, weights = np.polynomial.legendre.leggauss(400)
    root_height = 0.5 * np.sqrt(half_length) * (nodes + 1.0)
    position = np.stack([np.full(400, SOLENOID_RADIUS), np.zeros(400), root_height**2], axis=1)
    field_per_height = np.asarray(
        loop_magnetic_field(position, SOLENOID_RADIUS, SOLENOID_CURRENT / SOLENOID_PITCH)
    )[:, 2]
    half_integral = (
        0.5 * np.sqrt(half_length) * np.sum(weights * 2.0 * root_height * field_per_height)
    )
    return float(2.0 * half_integral)


def test_field_of_a_long_current_sheet_on_itself_is_half_the_field_inside() -> None:
    # In an infinitely long thin solenoid the field is B0 = mu_0 K inside and zero
    # outside, and the average over the winding is B0 / 2 (F. Toral, "Mechanical design
    # of superconducting accelerator magnets", CERN-2014-005, p. 293, arXiv:1501.02932,
    # Eqs. (14) and (15)). A sheet 400 radii long is that to the order of 1e-5.
    inside = MU_0 * SOLENOID_CURRENT / SOLENOID_PITCH
    assert_allclose(sheet_field_at_its_radius(200.0 * SOLENOID_RADIUS), 0.5 * inside, rtol=1e-4)


def test_force_on_a_stack_of_turns_is_the_sum_of_closed_forms(solenoid_force: FloatArray) -> None:
    # The turns are 0.1 radius apart, where the sum over 128 points of the field of
    # the nearest turn is 3e-5 from its closed form, and of its axial field 7e-6.
    # Along the radius the forces of the turns add up and the sum is 1e-6 from the
    # closed forms. Along the axis the forces of the two neighbours cancel but for
    # the end turns, where the sum is 9e-6 from the closed forms.
    expected = stack_force_in_closed_form()
    largest = np.max(np.abs(expected))
    assert_allclose(solenoid_force[:, 0, :], expected, rtol=1e-5, atol=1e-5 * largest)
    # Each turn is loaded evenly: along the radius and along the axis, with nothing
    # along the coil.
    position = np.asarray(curve_position(SOLENOID_COILS[0], SOLENOID_POINT_COUNT))
    outward = position * np.array([1.0, 1.0, 0.0]) / SOLENOID_RADIUS
    radial = np.sum(solenoid_force * outward[None, :, :], axis=2)
    assert_allclose(radial, np.repeat(expected[:, :1], SOLENOID_POINT_COUNT, axis=1), rtol=1e-5)
    assert_allclose(
        solenoid_force[:, :, 2],
        np.repeat(expected[:, 2:], SOLENOID_POINT_COUNT, axis=1),
        rtol=1e-5,
        atol=1e-5 * largest,
    )


def test_stack_of_turns_has_the_pressure_and_the_hoop_stress_of_a_thin_solenoid(
    solenoid_force: FloatArray,
) -> None:
    # Toral (CERN-2014-005, p. 293, arXiv:1501.02932), section 3.1: a thin solenoid
    # with the current per length K and the average field B in its winding is pushed
    # outward with the pressure p = K B, Eq. (15), which is B0^2 / (2 mu_0) where it is
    # infinitely long, Eq. (16), and the equilibrium of half a turn gives the hoop
    # stress p R / w in a winding of thickness w, Eq. (17). Here B is the field of a
    # sheet of the length of the stack, 5.4% below that of an infinite one. The stack
    # is 0.65% below the sheet in closed form, because its turns are discrete, so the
    # tolerance is 1%.
    sheet_current = SOLENOID_CURRENT / SOLENOID_PITCH
    pressure = sheet_current * sheet_field_at_its_radius(0.5 * SOLENOID_TURN_COUNT * SOLENOID_PITCH)
    stress = np.asarray(
        winding_pack_set_stress(
            SOLENOID_COILS,
            SOLENOID_POINT_COUNT,
            SOLENOID_CURRENTS,
            SOLENOID_TAPE_THICKNESS,
            SOLENOID_PACK_RATIO,
        )
    )[SOLENOID_MIDDLE_TURN]
    assert_allclose(stress, np.full(SOLENOID_POINT_COUNT, pressure), rtol=1e-2)
    assert_allclose(pressure, 5945.0, rtol=1e-3)

    # Twice the tension in the turn balances the force on the half of it at x > 0. The
    # force along x vanishes at both ends of that half, which are points of the grid.
    position = np.asarray(
        curve_position(SOLENOID_COILS[SOLENOID_MIDDLE_TURN], SOLENOID_POINT_COUNT)
    )
    arc_length = 2.0 * np.pi * SOLENOID_RADIUS / SOLENOID_POINT_COUNT
    force_on_half = arc_length * np.sum(
        solenoid_force[SOLENOID_MIDDLE_TURN, position[:, 0] > 0.0, 0]
    )
    hoop_stress = 0.5 * force_on_half / (SOLENOID_TAPE_THICKNESS * SOLENOID_PITCH)
    assert_allclose(hoop_stress, pressure * SOLENOID_RADIUS / SOLENOID_TAPE_THICKNESS, rtol=1e-2)


# The stress on the insulation.


@pytest.mark.parametrize(("second_radius", "separation", "second_current"), COAXIAL_CASES)
def test_stress_on_two_coaxial_loops(
    second_radius: float, separation: float, second_current: float
) -> None:
    # Lion et al., Nucl. Fusion 61, 126021 (2021), Eq. (44): the force per length over
    # the side of the winding pack that bears it, which is the side along the binormal,
    # 0.04 m here. Dividing by the other side, 0.06 m, would fail.
    point_count = 128
    coil_set, _, _, currents = coaxial_loops(second_radius, separation, second_current)
    force = coaxial_loop_forces(
        second_radius, separation, second_current, point_count, PACK_MEAN_DISTANCE
    )
    expected = np.linalg.norm(force, axis=2) / PACK_HEIGHT
    stress = winding_pack_set_stress(coil_set, point_count, currents, PACK_WIDTH, PACK_RATIO)
    assert stress.shape == (2, point_count)
    assert_allclose(stress, expected, rtol=1e-10)


def test_stress_is_the_force_per_length_over_the_side_along_the_binormal() -> None:
    point_count = 16
    force = np.asarray(pack_set_force(THREE_COILS, point_count, THREE_CURRENTS))
    stress = np.asarray(
        winding_pack_set_stress(THREE_COILS, point_count, THREE_CURRENTS, PACK_WIDTH, PACK_RATIO)
    )
    assert_allclose(stress, np.linalg.norm(force, axis=2) / PACK_HEIGHT, rtol=1e-12)
    # Laid on its side the winding pack feels the same force, on its other side.
    on_its_side = winding_pack_set_stress(
        THREE_COILS, point_count, THREE_CURRENTS, PACK_HEIGHT, 1.0 / PACK_RATIO
    )
    assert_allclose(on_its_side, stress / PACK_RATIO, rtol=1e-10)
    # The stress is quadratic in the currents, and positive.
    assert_allclose(
        winding_pack_set_stress(
            THREE_COILS, point_count, -3.0 * THREE_CURRENTS, PACK_WIDTH, PACK_RATIO
        ),
        9.0 * stress,
        rtol=1e-12,
    )
    assert np.all(stress > 0.0)


# The peak field on the conductors of a coil set.


def surface_fractions(side_point_count: int) -> tuple[FloatArray, FloatArray]:
    """Places on the four sides of a cross-section, as fractions of its half sides.

    ``side_point_count`` places on each side, evenly spaced from corner to corner, as
    `winding_pack_peak_field` documents.
    """
    side = np.linspace(-1.0, 1.0, side_point_count)
    edge = np.ones(side_point_count)
    normal_fraction: FloatArray = np.concatenate([side, side, edge, -edge])
    binormal_fraction: FloatArray = np.concatenate([edge, -edge, side, side])
    return normal_fraction, binormal_fraction


def peak_field(coil_set: FloatArray, point_count: int, coil_currents: FloatArray) -> jax.Array:
    """Peak field of a coil set with the winding pack of these tests, at 5 places a side."""
    return winding_pack_set_peak_field(
        coil_set, point_count, coil_currents, PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 5
    )


@pytest.mark.parametrize("curve", [GENERAL_CURVE, OTHER_CURVE])
def test_peak_field_of_a_set_of_one_coil_is_that_of_the_coil(curve: FloatArray) -> None:
    point_count = 16
    expected = winding_pack_peak_field(
        curve, point_count, COIL_CURRENT, PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 5
    )
    computed = peak_field(curve[None], point_count, np.array([COIL_CURRENT]))
    assert computed.shape == (1, point_count)
    assert_allclose(computed[0], expected, rtol=1e-12)


@pytest.mark.parametrize(("second_radius", "separation", "second_current"), COAXIAL_CASES)
def test_peak_field_on_two_coaxial_loops(
    second_radius: float, separation: float, second_current: float
) -> None:
    # At each sampled place of the surface of a conductor the field is that of the coil
    # itself there, which pull request 3 validated, plus that of the other coil at the
    # same place, a circular loop. The places are 0.036 m from the centre line at most,
    # and the loops at least half a radius apart.
    point_count = 128
    side_point_count = 5
    coil_set, radii, heights, currents = coaxial_loops(second_radius, separation, second_current)
    computed = np.asarray(peak_field(coil_set, point_count, currents))
    normal_fraction, binormal_fraction = surface_fractions(side_point_count)
    for coil, other in ((0, 1), (1, 0)):
        centre = np.asarray(curve_position(coil_set[coil], point_count))
        normal = np.asarray(winding_pack_normal(coil_set[coil], point_count, PACK_ROTATION))
        binormal = np.asarray(winding_pack_binormal(coil_set[coil], point_count, PACK_ROTATION))
        strengths = []
        for normal_offset, binormal_offset in zip(
            0.5 * PACK_WIDTH * normal_fraction, 0.5 * PACK_HEIGHT * binormal_fraction, strict=True
        ):
            own_field = np.asarray(
                winding_pack_magnetic_field(
                    coil_set[coil],
                    point_count,
                    currents[coil],
                    PACK_WIDTH,
                    PACK_RATIO,
                    PACK_ROTATION,
                    normal_offset,
                    binormal_offset,
                )
            )
            place = centre + normal_offset * normal + binormal_offset * binormal
            other_field = loop_field(place, radii[other], heights[other], currents[other])
            strengths.append(np.linalg.norm(own_field + other_field, axis=1))
        assert_allclose(computed[coil], np.max(np.stack(strengths), axis=0), rtol=1e-10)


def test_field_of_a_distant_coil_is_uniform_over_a_winding_pack() -> None:
    # `winding_pack_peak_field` holds the field of the other coils uniform over a
    # cross-section, at its value on the centre line. For a coil 30 m away that is
    # right to the size of the winding pack over the distance, about 1e-3 of a field
    # that is itself far below the peak.
    point_count = 16
    far_curve = OTHER_CURVE.copy()
    far_curve[0] += np.array([0.0, 0.0, 30.0])
    coil_set = np.stack([GENERAL_CURVE, far_curve])
    far_field = filament_magnetic_field(
        curve_position(GENERAL_CURVE, point_count),
        curve_filament_vertices(far_curve, 400),
        TWO_CURRENTS[1],
    )
    expected = winding_pack_peak_field(
        GENERAL_CURVE,
        point_count,
        TWO_CURRENTS[0],
        PACK_WIDTH,
        PACK_RATIO,
        PACK_ROTATION,
        5,
        far_field,
    )
    computed = peak_field(coil_set, point_count, TWO_CURRENTS)[0]
    assert_allclose(computed, expected, rtol=1e-7)
    # The distant coil does change the peak field, by more than that tolerance.
    alone = peak_field(GENERAL_CURVE[None], point_count, TWO_CURRENTS[:1])[0]
    assert np.max(np.abs(np.asarray(computed) - np.asarray(alone)) / np.asarray(alone)) > 1e-6


def test_peak_field_is_linear_in_the_currents() -> None:
    point_count = 16
    reference = np.asarray(peak_field(THREE_COILS, point_count, THREE_CURRENTS))
    assert_allclose(
        peak_field(THREE_COILS, point_count, -2.5 * THREE_CURRENTS), 2.5 * reference, rtol=1e-12
    )
    assert np.all(reference > 0.0)


def test_peak_field_is_the_same_for_winding_packs_on_their_sides() -> None:
    # A winding pack of sides a and b turned by a quarter turn is the winding pack of
    # sides b and a, with the same places on its surface.
    point_count = 16
    reference = peak_field(THREE_COILS, point_count, THREE_CURRENTS)
    on_their_sides = winding_pack_set_peak_field(
        THREE_COILS,
        point_count,
        THREE_CURRENTS,
        PACK_HEIGHT,
        1.0 / PACK_RATIO,
        PACK_ROTATION + 0.5 * np.pi,
        5,
    )
    assert_allclose(on_their_sides, reference, rtol=1e-10)


def test_peak_field_does_not_change_when_the_coil_set_turns_and_moves() -> None:
    point_count = 16
    moved = THREE_COILS @ ROTATION.T
    moved[:, 0, :] += TRANSLATION
    assert_allclose(
        peak_field(moved, point_count, THREE_CURRENTS),
        peak_field(THREE_COILS, point_count, THREE_CURRENTS),
        rtol=1e-9,
    )


def test_peak_field_scales_inversely_with_the_size() -> None:
    scale = 7.5
    point_count = 16
    scaled = winding_pack_set_peak_field(
        scale * THREE_COILS,
        point_count,
        THREE_CURRENTS,
        scale * PACK_WIDTH,
        PACK_RATIO,
        PACK_ROTATION,
        5,
    )
    assert_allclose(
        scaled, np.asarray(peak_field(THREE_COILS, point_count, THREE_CURRENTS)) / scale, rtol=1e-10
    )


def test_peak_field_takes_one_rotation_for_each_point_of_each_coil() -> None:
    point_count = 16
    rotation = np.full((3, point_count), PACK_ROTATION)
    assert_allclose(
        winding_pack_set_peak_field(
            THREE_COILS, point_count, THREE_CURRENTS, PACK_WIDTH, PACK_RATIO, rotation, 5
        ),
        peak_field(THREE_COILS, point_count, THREE_CURRENTS),
        rtol=1e-13,
    )


@pytest.mark.parametrize("side_point_count", [1, 0, -3])
@pytest.mark.parametrize("rotation", [PACK_ROTATION, PACK_ROTATION + np.pi])
def test_fewer_than_two_places_a_side_sample_the_four_corners(
    rotation: float, side_point_count: int
) -> None:
    # Issue 50. Two places on a side are its two corners, so with two the places are the
    # four corners, each twice, and their largest field is that of the four corners each
    # once. With fewer than two the places were one corner twice and three once: the
    # corner at the end of the normal and of the binormal was left out. A pack turned by
    # half a turn is the same conductor with its corners renamed, and with that rotation
    # the field of these coils peaks at the corner that was left out: the result was too
    # low at every cross-section, by up to 6%.
    point_count = 8
    arguments = (TWO_COILS, point_count, TWO_CURRENTS, PACK_WIDTH, PACK_RATIO, rotation)
    corners = winding_pack_set_peak_field(*arguments, side_point_count)
    assert corners.shape == (2, point_count)
    assert_allclose(corners, winding_pack_set_peak_field(*arguments, 2), rtol=1e-13)


@pytest.mark.parametrize("quarter_turns", [1, 3])
def test_every_corner_is_sampled_whichever_side_is_the_width(quarter_turns: int) -> None:
    # The two other names of the same conductor: a quarter turn either way with its sides
    # exchanged. Over these two and the two of the test above each of the four corners is
    # once the first, once the second, and so on, and the largest field stays the same.
    point_count = 8
    rotation = PACK_ROTATION + 0.5 * np.pi * quarter_turns
    corners = winding_pack_set_peak_field(
        TWO_COILS, point_count, TWO_CURRENTS, PACK_HEIGHT, 1.0 / PACK_RATIO, rotation, 1
    )
    upright = winding_pack_set_peak_field(
        TWO_COILS, point_count, TWO_CURRENTS, PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 2
    )
    assert_allclose(corners, upright, rtol=1e-12)


# Differentiation and compilation.

FORCE_WEIGHTS: FloatArray = np.random.default_rng(5).normal(size=(2, 12, 3))


def weighted_force(coil_set_coefficients: jax.Array, coil_currents: jax.Array) -> jax.Array:
    """Weighted sum of the components of the force per length on a coil set, in MN/m."""
    force = curve_set_force_per_length(coil_set_coefficients, 12, coil_currents, CONDUCTOR_RADIUS)
    return jnp.sum(FORCE_WEIGHTS * force) / 1.0e6


def mean_peak_field(coil_set_coefficients: jax.Array, coil_currents: jax.Array) -> jax.Array:
    """Mean over the cross-sections of the peak field of a coil set, in T."""
    return jnp.mean(
        winding_pack_set_peak_field(
            coil_set_coefficients, 12, coil_currents, PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 3
        )
    )


def mean_stress(coil_set_coefficients: jax.Array, coil_currents: jax.Array) -> jax.Array:
    """Mean over the cross-sections of the stress in a coil set, in MPa."""
    stress = winding_pack_set_stress(
        coil_set_coefficients, 12, coil_currents, PACK_WIDTH, PACK_RATIO
    )
    return jnp.mean(stress) / 1.0e6


FIELD_WEIGHTS: FloatArray = np.random.default_rng(6).normal(size=(7, 3))


def weighted_field(coil_set_coefficients: jax.Array, coil_currents: jax.Array) -> jax.Array:
    """Weighted sum of the components of the field of a coil set at seven points, in T."""
    field = curve_set_magnetic_field(coil_set_coefficients, 12, coil_currents, OFF_COIL_POINTS)
    return jnp.sum(FIELD_WEIGHTS * field)


@pytest.mark.parametrize("quantity", [weighted_force, mean_peak_field, mean_stress, weighted_field])
def test_gradient_matches_a_finite_difference(
    quantity: Callable[[jax.Array, jax.Array], jax.Array],
) -> None:
    coefficients = jnp.asarray(TWO_COILS)
    currents = jnp.asarray(TWO_CURRENTS)
    coefficient_gradient, current_gradient = jax.grad(quantity, argnums=(0, 1))(
        coefficients, currents
    )
    step = 1e-6
    for coil, row, column in [(0, 0, 1), (0, 2, 0), (1, 1, 1), (1, 4, 2)]:
        offset = jnp.zeros_like(coefficients).at[coil, row, column].set(step)
        finite_difference = (
            quantity(coefficients + offset, currents) - quantity(coefficients - offset, currents)
        ) / (2.0 * step)
        assert_allclose(
            coefficient_gradient[coil, row, column],
            finite_difference,
            rtol=1e-6,
            atol=1e-6 * float(jnp.max(jnp.abs(coefficient_gradient))),
        )
    current_step = 1.0
    for coil in range(2):
        offset = jnp.zeros_like(currents).at[coil].set(current_step)
        finite_difference = (
            quantity(coefficients, currents + offset) - quantity(coefficients, currents - offset)
        ) / (2.0 * current_step)
        assert_allclose(current_gradient[coil], finite_difference, rtol=1e-6)


def test_functions_compile() -> None:
    point_count = 12
    compiled_round = jax.jit(
        lambda coefficients, currents, radius: curve_set_force_per_length(
            coefficients, point_count, currents, radius
        )
    )
    compiled_pack = jax.jit(
        lambda coefficients, currents, width, ratio: winding_pack_set_force_per_length(
            coefficients, point_count, currents, width, ratio
        )
    )
    compiled_peak = jax.jit(
        lambda coefficients, currents, width, ratio, rotation: winding_pack_set_peak_field(
            coefficients, point_count, currents, width, ratio, rotation, 3
        )
    )
    compiled_stress = jax.jit(
        lambda coefficients, currents, width, ratio: winding_pack_set_stress(
            coefficients, point_count, currents, width, ratio
        )
    )
    round_force = np.asarray(round_set_force(TWO_COILS, point_count, TWO_CURRENTS))
    scale = np.max(np.abs(round_force))
    assert_allclose(
        compiled_round(TWO_COILS, TWO_CURRENTS, CONDUCTOR_RADIUS),
        round_force,
        rtol=1e-12,
        atol=1e-12 * scale,
    )
    assert_allclose(
        compiled_pack(TWO_COILS, TWO_CURRENTS, PACK_WIDTH, PACK_RATIO),
        pack_set_force(TWO_COILS, point_count, TWO_CURRENTS),
        rtol=1e-12,
        atol=1e-12 * scale,
    )
    assert_allclose(
        compiled_peak(TWO_COILS, TWO_CURRENTS, PACK_WIDTH, PACK_RATIO, PACK_ROTATION),
        winding_pack_set_peak_field(
            TWO_COILS, point_count, TWO_CURRENTS, PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 3
        ),
        rtol=1e-12,
    )
    assert_allclose(
        compiled_stress(TWO_COILS, TWO_CURRENTS, PACK_WIDTH, PACK_RATIO),
        winding_pack_set_stress(TWO_COILS, point_count, TWO_CURRENTS, PACK_WIDTH, PACK_RATIO),
        rtol=1e-12,
    )


def test_results_are_float64() -> None:
    integer_circles = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 3], [0, 2, 0], [2, 0, 0]]]
    results = (
        curve_set_force_per_length(integer_circles, 4, [1, 2], 1),
        winding_pack_set_force_per_length(integer_circles, 4, [1, 2], 1, 2),
        winding_pack_set_peak_field(integer_circles, 4, [1, 2], 1, 2, 0, 2),
        winding_pack_set_stress(integer_circles, 4, [1, 2], 1, 2),
    )
    for result, shape in zip(results, [(2, 4, 3), (2, 4, 3), (2, 4), (2, 4)], strict=True):
        assert isinstance(result, jax.Array)
        assert result.dtype == jnp.float64
        assert result.shape == shape


# Arguments outside the domain.


@pytest.mark.parametrize("conductor_radius", [0.0, -0.05])
def test_conductor_radius_that_is_not_positive_gives_nan(conductor_radius: float) -> None:
    force = curve_set_force_per_length(TWO_COILS, 8, TWO_CURRENTS, conductor_radius)
    assert np.all(np.isnan(np.asarray(force)))


@pytest.mark.parametrize(("width", "ratio"), [(0.0, 1.5), (-0.06, 1.5), (0.06, 0.0), (0.06, -1.5)])
def test_winding_pack_that_is_not_positive_gives_nan(width: float, ratio: float) -> None:
    force = winding_pack_set_force_per_length(TWO_COILS, 8, TWO_CURRENTS, width, ratio)
    stress = winding_pack_set_stress(TWO_COILS, 8, TWO_CURRENTS, width, ratio)
    peak = winding_pack_set_peak_field(TWO_COILS, 8, TWO_CURRENTS, width, ratio, PACK_ROTATION, 3)
    assert np.all(np.isnan(np.asarray(force)))
    assert np.all(np.isnan(np.asarray(stress)))
    assert np.all(np.isnan(np.asarray(peak)))


def test_coils_that_touch_have_no_finite_force_on_each_other() -> None:
    # Two coils on the same centre line: the distance between them is zero at every
    # point of the grid. A third coil apart from them feels a finite force.
    point_count = 8
    coil_set = np.stack([GENERAL_CURVE, GENERAL_CURVE, OTHER_CURVE])
    force = np.asarray(round_set_force(coil_set, point_count, THREE_CURRENTS))
    stress = np.asarray(
        winding_pack_set_stress(coil_set, point_count, THREE_CURRENTS, PACK_WIDTH, PACK_RATIO)
    )
    assert not np.any(np.all(np.isfinite(force[:2]), axis=2))
    assert not np.any(np.isfinite(stress[:2]))
    assert np.all(np.isfinite(force[2]))
    assert np.all(np.isfinite(stress[2]))


def test_conductor_that_holds_the_centre_line_of_another_coil_has_no_finite_peak_field() -> None:
    # The second coil is the first displaced by half the width of the winding pack
    # along x. On a circle about the z axis the normal at the first point is along x,
    # so the middle of a side of the first conductor there is a point of the second.
    point_count = 8
    circle = circle_coefficients(COIL_RADIUS)
    displaced = circle_coefficients(COIL_RADIUS)
    displaced[0, 0] = 0.5 * PACK_WIDTH
    coil_set = np.stack([circle, displaced])
    peak = np.asarray(
        winding_pack_set_peak_field(
            coil_set, point_count, TWO_CURRENTS, PACK_WIDTH, PACK_RATIO, 0.0, 3
        )
    )
    assert not np.isfinite(peak[0, 0])


@pytest.mark.parametrize("point_count", [0, -2])
def test_no_points_give_empty_results(point_count: int) -> None:
    assert round_set_force(TWO_COILS, point_count, TWO_CURRENTS).shape == (2, 0, 3)
    assert pack_set_force(TWO_COILS, point_count, TWO_CURRENTS).shape == (2, 0, 3)
    assert peak_field(TWO_COILS, point_count, TWO_CURRENTS).shape == (2, 0)
    assert winding_pack_set_stress(
        TWO_COILS, point_count, TWO_CURRENTS, PACK_WIDTH, PACK_RATIO
    ).shape == (2, 0)


def test_no_coils_give_empty_results() -> None:
    no_coils = np.zeros((0, 5, 3))
    no_currents = np.zeros(0)
    assert round_set_force(no_coils, 8, no_currents).shape == (0, 8, 3)
    assert pack_set_force(no_coils, 8, no_currents).shape == (0, 8, 3)
    assert peak_field(no_coils, 8, no_currents).shape == (0, 8)
    assert winding_pack_set_stress(no_coils, 8, no_currents, PACK_WIDTH, PACK_RATIO).shape == (0, 8)


def every_function(
    coil_set: FloatArray, coil_currents: FloatArray
) -> list[Callable[[], jax.Array]]:
    """The five functions of a coil set, each ready to be called on the same arguments."""
    return [
        lambda: curve_set_magnetic_field(coil_set, 4, coil_currents, OFF_COIL_POINTS),
        lambda: curve_set_force_per_length(coil_set, 4, coil_currents, CONDUCTOR_RADIUS),
        lambda: winding_pack_set_force_per_length(
            coil_set, 4, coil_currents, PACK_WIDTH, PACK_RATIO
        ),
        lambda: winding_pack_set_peak_field(
            coil_set, 4, coil_currents, PACK_WIDTH, PACK_RATIO, PACK_ROTATION, 3
        ),
        lambda: winding_pack_set_stress(coil_set, 4, coil_currents, PACK_WIDTH, PACK_RATIO),
    ]


@pytest.mark.parametrize("wrong_shape", [(3,), (5, 3), (2, 5, 2), (1, 2, 5, 3)])
def test_wrong_shapes_of_the_coil_set_raise(wrong_shape: tuple[int, ...]) -> None:
    for function in every_function(np.ones(wrong_shape), TWO_CURRENTS):
        with pytest.raises(ValueError, match=r"coil_set_coefficients must have shape \(C, M, 3\)"):
            function()


@pytest.mark.parametrize("wrong_shape", [(), (1,), (3,), (2, 1), (1, 2)])
def test_wrong_shapes_of_the_currents_raise(wrong_shape: tuple[int, ...]) -> None:
    # One current is not repeated for every coil.
    for function in every_function(TWO_COILS, np.ones(wrong_shape)):
        with pytest.raises(ValueError, match=r"coil_currents must have shape \(2,\)"):
            function()


@pytest.mark.parametrize("wrong_shape", [(3,), (2, 3), (3, 4), (2, 4, 1)])
def test_wrong_shapes_of_the_rotation_raise(wrong_shape: tuple[int, ...]) -> None:
    # A rotation is one angle, or one for each of the four points of each of the two
    # coils: a shape that does not broadcast to (2, 4) is refused by name.
    with pytest.raises(
        ValueError,
        match=r"winding_pack_rotation must be a scalar or have a shape that broadcasts to "
        r"\(2, 4\)",
    ):
        winding_pack_set_peak_field(
            TWO_COILS, 4, TWO_CURRENTS, PACK_WIDTH, PACK_RATIO, np.zeros(wrong_shape), 3
        )


# The field of a coil set at given points.

# Where the field of a circular coil is taken, with the radius of the coil as the unit of
# length: the distance from its axis, the angle about the axis in rad, and the height
# above its plane. Three points are in the plane of the coil and four beside it.
LOOP_POINT_COORDINATES: FloatArray = np.array(
    [
        [0.5, 0.0, 0.0],
        [1.6, 0.9, 0.0],
        [3.0, 1.8, 0.0],
        [1.0, 2.7, 0.5],
        [0.7, 3.6, -0.4],
        [1.3, 4.5, 1.0],
        [0.0, 0.0, 0.8],
    ]
)
LOOP_POINTS: FloatArray = COIL_RADIUS * np.stack(
    [
        LOOP_POINT_COORDINATES[:, 0] * np.cos(LOOP_POINT_COORDINATES[:, 1]),
        LOOP_POINT_COORDINATES[:, 0] * np.sin(LOOP_POINT_COORDINATES[:, 1]),
        LOOP_POINT_COORDINATES[:, 2],
    ],
    axis=1,
)


def set_field(
    coil_set: FloatArray, point_count: int, coil_currents: FloatArray, position: FloatArray
) -> FloatArray:
    """Field of a coil set at given points, in T, as a NumPy array."""
    field: FloatArray = np.asarray(
        curve_set_magnetic_field(coil_set, point_count, coil_currents, position)
    )
    return field


@pytest.mark.parametrize("is_turned_and_moved", [False, True])
def test_field_of_a_circular_coil_is_that_of_a_loop(is_turned_and_moved: bool) -> None:
    # Section 14.1 of docs/validation.md, at a tolerance fixed before the code. The
    # nearest of the points, at 1.6 radii in the plane of the coil, leaves the sum over
    # 128 points an error of the order of exp(-128 ln(1.6)) = 7e-27.
    coil_set = circle_coefficients(COIL_RADIUS)[None]
    position = LOOP_POINTS
    expected = np.asarray(loop_magnetic_field(LOOP_POINTS, COIL_RADIUS, COIL_CURRENT))
    if is_turned_and_moved:
        coil_set = coil_set @ ROTATION.T
        coil_set[0, 0] += TRANSLATION
        position = position @ ROTATION.T + TRANSLATION
        expected = expected @ ROTATION.T

    field = set_field(coil_set, 128, np.array([COIL_CURRENT]), position)

    assert largest_relative_difference(field, expected) < 1e-10
    if is_turned_and_moved:
        # Beside the coil and off its axis, the turned field has all three components.
        # In the plane of the coil and on its axis the field is along the axis, which
        # this rotation leaves without a component along x.
        beside = expected[3:6]
        assert np.min(np.abs(beside)) > 1e-3 * np.max(np.abs(beside))


def test_field_of_a_coil_set_is_that_of_its_polylines() -> None:
    # The field of a polyline of 2000 segments through each centre line, which release
    # 0 validated. Section 4 of docs/validation.md estimates the error of such a
    # polyline as 1.9e-6 of the field.
    of_each_coil = [
        filament_magnetic_field(OFF_COIL_POINTS, curve_filament_vertices(curve, 2000), current)
        for curve, current in zip(THREE_COILS, THREE_CURRENTS, strict=True)
    ]
    expected: FloatArray = np.sum(np.asarray(of_each_coil), axis=0)

    field = set_field(THREE_COILS, 64, THREE_CURRENTS, OFF_COIL_POINTS)

    assert largest_relative_difference(field, expected) < 1e-5


def test_field_is_the_sum_of_the_fields_of_the_coils_and_linear_in_each_current() -> None:
    point_count = 32
    each_alone = [
        set_field(THREE_COILS[coil : coil + 1], point_count, np.array([1.0]), OFF_COIL_POINTS)
        for coil in range(3)
    ]

    field = set_field(THREE_COILS, point_count, THREE_CURRENTS, OFF_COIL_POINTS)

    expected = np.einsum("c,cpi->pi", THREE_CURRENTS, np.asarray(each_alone))
    assert_allclose(field, expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)))


def field_jacobian(point: FloatArray) -> FloatArray:
    """Jacobian d B_i / d x_j of the field of the three coils at one point, in T/m."""

    def field_at(single_point: jax.Array) -> jax.Array:
        return curve_set_magnetic_field(THREE_COILS, 128, THREE_CURRENTS, single_point[None, :])[0]

    jacobian: FloatArray = np.asarray(jax.jacfwd(field_at)(jnp.asarray(point)))
    return jacobian


@pytest.mark.parametrize("point", OFF_COIL_POINTS)
def test_field_has_no_divergence(point: FloatArray) -> None:
    # Each term of the sum over a coil is the curl of a vector potential, so the
    # divergence vanishes term by term, to rounding.
    jacobian = field_jacobian(point)

    assert abs(np.trace(jacobian)) < 1e-12 * np.linalg.norm(jacobian)


@pytest.mark.parametrize("point", OFF_COIL_POINTS)
def test_field_has_no_curl_off_the_coils(point: FloatArray) -> None:
    # The law of Ampère where no current flows. It holds for the integral along a
    # closed coil and not term by term, so the sum must have converged: section 14.3
    # of docs/validation.md has what it leaves at these points for fewer points on a
    # coil than the 128 taken here.
    jacobian = field_jacobian(point)

    assert np.linalg.norm(jacobian - jacobian.T) < 1e-12 * np.linalg.norm(jacobian)


def test_field_far_from_a_coil_is_that_of_a_dipole() -> None:
    # A loop of radius R with the current I has the moment m = I pi R^2 along its axis,
    # and far away the field mu_0 (3 (m . e) e - m) / (4 pi r^3) along the direction e
    # (D. J. Griffiths, Introduction to Electrodynamics, 4th ed., Eq. (5.89)). The next
    # term is smaller by the order of (R / r)^2, which is 2.5e-5 at 200 radii.
    distance = 200.0 * COIL_RADIUS
    directions = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, 0.0, 0.8], [0.48, -0.64, 0.6], [0.0, 0.8, -0.6]]
    )
    moment = COIL_CURRENT * np.pi * COIL_RADIUS**2 * np.array([0.0, 0.0, 1.0])
    expected = (
        MU_0
        / (4.0 * np.pi * distance**3)
        * (3.0 * (directions @ moment)[:, None] * directions - moment)
    )

    field = set_field(
        circle_coefficients(COIL_RADIUS)[None], 16, np.array([COIL_CURRENT]), distance * directions
    )

    assert largest_relative_difference(field, expected) < 2e-4


def test_field_turns_and_moves_with_the_coil_set() -> None:
    point_count = 32
    moved_coils = THREE_COILS @ ROTATION.T
    moved_coils[:, 0, :] += TRANSLATION

    moved = set_field(
        moved_coils, point_count, THREE_CURRENTS, OFF_COIL_POINTS @ ROTATION.T + TRANSLATION
    )

    expected = set_field(THREE_COILS, point_count, THREE_CURRENTS, OFF_COIL_POINTS) @ ROTATION.T
    assert largest_relative_difference(moved, expected) < 1e-12


def test_field_scales_inversely_with_the_size() -> None:
    # With every length three times larger and the same currents, the field at the
    # scaled points is three times smaller.
    point_count = 32

    scaled = set_field(3.0 * THREE_COILS, point_count, THREE_CURRENTS, 3.0 * OFF_COIL_POINTS)

    expected = set_field(THREE_COILS, point_count, THREE_CURRENTS, OFF_COIL_POINTS) / 3.0
    assert largest_relative_difference(scaled, expected) < 1e-12


def test_field_does_not_depend_on_the_order_of_the_coils_or_on_rows_of_zeros() -> None:
    point_count = 32
    field = set_field(THREE_COILS, point_count, THREE_CURRENTS, OFF_COIL_POINTS)
    order = [2, 0, 1]
    padded = np.concatenate([THREE_COILS, np.zeros((3, 4, 3))], axis=1)

    reordered = set_field(THREE_COILS[order], point_count, THREE_CURRENTS[order], OFF_COIL_POINTS)
    with_zeros = set_field(padded, point_count, THREE_CURRENTS, OFF_COIL_POINTS)

    assert largest_relative_difference(reordered, field) < 1e-12
    assert largest_relative_difference(with_zeros, field) < 1e-12


def test_field_compiles_and_is_float64() -> None:
    compiled = jax.jit(
        lambda coefficients, currents, position: curve_set_magnetic_field(
            coefficients, 12, currents, position
        )
    )
    integer_circles = [[[0, 0, 0], [0, 2, 0], [2, 0, 0]], [[0, 0, 3], [0, 2, 0], [2, 0, 0]]]

    field = curve_set_magnetic_field(integer_circles, 4, [1, 2], [[0, 0, 1], [1, 0, 1], [5, 1, 0]])

    assert isinstance(field, jax.Array)
    assert field.dtype == jnp.float64
    assert field.shape == (3, 3)
    assert (
        largest_relative_difference(
            np.asarray(compiled(THREE_COILS, THREE_CURRENTS, OFF_COIL_POINTS)),
            set_field(THREE_COILS, 12, THREE_CURRENTS, OFF_COIL_POINTS),
        )
        < 1e-12
    )


def test_field_point_on_a_point_of_a_coil_has_no_finite_field() -> None:
    # The first point of the grid of the first coil, and a point off every coil.
    point_count = 8
    on_the_coil = np.asarray(curve_position(GENERAL_CURVE, point_count))[:1]
    position = np.concatenate([on_the_coil, OFF_COIL_POINTS[:1]])

    field = set_field(THREE_COILS, point_count, THREE_CURRENTS, position)

    assert not np.all(np.isfinite(field[0]))
    assert np.all(np.isfinite(field[1]))


@pytest.mark.parametrize("point_count", [64, 256])
def test_field_point_on_a_centre_line_between_points_of_the_grid_gets_a_finite_value(
    point_count: int,
) -> None:
    # On a circle of radius R, a point of the grid at the angle theta from the field
    # point adds 1 / (4 R |sin(theta / 2)|) to the sum along z, because r' x (x - r) is
    # R^2 (1 - cos(theta)) and |x - r|^3 is R^3 (2 - 2 cos(theta))^(3/2). For a field
    # point midway between two points of the grid, theta / 2 is (j + 1/2) pi / N, and
    # the sum of 1 / sin of those angles is (2 N / pi) (ln(8 N / pi) + gamma) for large
    # N, with gamma the constant of Euler: the part 1 / x of 1 / sin(x) gives a
    # harmonic sum and the rest an integral. The field of the sum is therefore
    # mu_0 I (ln(8 N / pi) + gamma) / (4 pi R), which grows without limit with N: it is
    # no field. What this leaves out is of the order of 1 / N^2.
    coil_set = circle_coefficients(COIL_RADIUS)[None]
    half_step = np.pi / point_count
    position = COIL_RADIUS * np.array([[np.cos(half_step), np.sin(half_step), 0.0]])

    field = set_field(coil_set, point_count, np.array([COIL_CURRENT]), position)

    expected = (
        MU_0
        * COIL_CURRENT
        * (np.log(8.0 * point_count / np.pi) + np.euler_gamma)
        / (4.0 * np.pi * COIL_RADIUS)
    )
    assert_allclose(field[0, 2], expected, rtol=1e-4)
    assert_allclose(field[0, :2], np.zeros(2), atol=1e-12 * expected)


def test_field_without_points_coils_or_grid() -> None:
    no_points = set_field(THREE_COILS, 8, THREE_CURRENTS, np.zeros((0, 3)))
    no_coils = set_field(np.zeros((0, 5, 3)), 8, np.zeros(0), OFF_COIL_POINTS)

    assert no_points.shape == (0, 3)
    assert_allclose(no_coils, np.zeros((7, 3)), atol=1e-300)
    # A coil without points on its grid carries no current anywhere.
    for point_count in (0, -2):
        no_grid = set_field(THREE_COILS, point_count, THREE_CURRENTS, OFF_COIL_POINTS)
        assert_allclose(no_grid, np.zeros((7, 3)), atol=1e-300)


@pytest.mark.parametrize("wrong_shape", [(3,), (2, 2), (1, 2, 3), ()])
def test_wrong_shapes_of_the_field_points_raise(wrong_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"position must have shape \(N, 3\)"):
        curve_set_magnetic_field(THREE_COILS, 8, THREE_CURRENTS, np.ones(wrong_shape))


# Comparison with SIMSOPT 1.11.1. The expected values are copied from the output of
# validation/simsopt_coil_set.py, the script of section 7.1 of docs/validation.md, where
# the tolerances were fixed before the script was run: the force per length on each of
# THREE_COILS at every eighth of 64 points, with round conductors of radius 0.05 m and
# with rectangular ones of 0.06 m by 0.04 m, and the objective `LpCurveForce` of SIMSOPT
# with p = 2 and no threshold on the first two coils, which is half the sum over them of
# the integral along the coil of the squared force per length in MN/m.

SIMSOPT_ROUND_FORCE: FloatArray = np.array(
    [
        [
            [40957.55562062346, -15603.135349758011, 14823.24845126664],
            [10766.898512736205, 29752.056016896633, 9802.199734958289],
            [3056.999508551708, 22023.95419774668, -11005.198230786145],
            [-21202.635242513705, 21702.903264421122, -18020.106185240656],
            [-38636.96818125548, 2270.6422766482783, 19996.071825798725],
            [-10832.038080882121, -22160.12732590549, 9384.228178325631],
            [-5929.039429220622, -26161.87581588762, -16601.31040181772],
            [20437.750024473047, -17928.625217777255, -14420.599374300855],
        ],
        [
            [10589.631964348891, -3450.23018836672, 6026.755796386319],
            [-2760.933385423287, 1129.8446372992296, 11654.810284099989],
            [-4098.671991011117, 5704.588103078658, 4269.727546238589],
            [-9403.602780971132, 3400.718015980602, -1178.0160020253443],
            [-6350.364084236731, -6533.76982139151, -1033.3842173836128],
            [-54.517050535796436, -2730.9646338774123, -3825.936966103064],
            [2351.353636545606, 2833.220690421927, -9290.593975481006],
            [9030.204946983054, 2510.048986582556, -960.3400984281137],
        ],
        [
            [17483.106298060502, -8201.50908121161, 10390.7191623167],
            [13928.565278897719, 5884.005310539395, -11026.613083125376],
            [1468.841900412121, -1409.3418701770802, -12932.030778449573],
            [-10553.851088491843, 6996.0942722106265, -13108.383212569404],
            [-4950.607485319567, 19351.814329268876, 2694.898415495004],
            [-5047.6159980084885, 5636.598746691944, 15461.410033939857],
            [-17866.35416323297, -12761.036032742575, 14294.969219115028],
            [4226.46215957588, -19027.739483372476, 6415.6158495931795],
        ],
    ]
)
SIMSOPT_PACK_FORCE: FloatArray = np.array(
    [
        [
            [46544.71661988482, -18222.202268614117, 17826.51788927431],
            [11920.85861914243, 32993.57074854381, 10906.1809825672],
            [3500.051739577872, 23175.697526092394, -12600.186262480336],
            [-24024.52778600199, 23999.197103735165, -21017.625191580755],
            [-44852.20424651068, 3273.233572359211, 24487.34884332267],
            [-11509.060999330162, -24371.67693243224, 11082.549327847093],
            [-6786.647757633909, -28874.485667105007, -19002.61372137492],
            [22407.73914820223, -19214.937660218136, -16404.927331276816],
        ],
        [
            [11958.539278747798, -4045.2151872855393, 6809.720165267968],
            [-3114.9872706790334, 1267.6074290801114, 13139.060423134299],
            [-4334.510495291816, 6602.513736961986, 4504.496633279747],
            [-10865.426551231938, 4199.429780282684, -1722.776977871358],
            [-7622.918509286951, -7911.745756621962, -1129.111475635873],
            [173.33530843773562, -3719.500477118874, -4263.66972572203],
            [2972.070851457634, 3119.8074059678474, -10977.614684072838],
            [9871.562967074386, 3132.4129711402834, -1075.6947525891248],
        ],
        [
            [19546.56592910281, -8856.366152627083, 11874.961918665436],
            [15580.698447008812, 6568.412204736943, -12341.072608919732],
            [1385.6319938565898, -2081.012353933414, -14213.880285620899],
            [-12451.541058193865, 7544.519242623143, -14827.326524898306],
            [-5383.336977101931, 22259.736855081577, 3075.5996450848534],
            [-5152.743055145658, 6235.226675188566, 17014.156744596432],
            [-19892.668547776953, -14100.550187443705, 15403.59134579486],
            [4393.388103207055, -20618.55616155121, 6475.584811149219],
        ],
    ]
)
SIMSOPT_SQUARED_FORCE_OBJECTIVE = 0.005596899325001465
SIMSOPT_POINT_COUNT = 64


def test_force_on_round_conductors_matches_simsopt() -> None:
    force = np.asarray(round_set_force(THREE_COILS, SIMSOPT_POINT_COUNT, THREE_CURRENTS))
    assert largest_relative_difference(force[:, ::8], SIMSOPT_ROUND_FORCE) < 1e-8


def test_force_on_rectangular_conductors_matches_simsopt() -> None:
    force = np.asarray(pack_set_force(THREE_COILS, SIMSOPT_POINT_COUNT, THREE_CURRENTS))
    assert largest_relative_difference(force[:, ::8], SIMSOPT_PACK_FORCE) < 1e-8


def test_squared_force_along_the_coils_matches_simsopt() -> None:
    force = np.asarray(round_set_force(THREE_COILS, SIMSOPT_POINT_COUNT, THREE_CURRENTS))
    squared_force = np.sum((force / 1.0e6) ** 2, axis=2)
    objective = 0.5 * sum(
        2.0
        * np.pi
        / SIMSOPT_POINT_COUNT
        * np.sum(squared_force[coil] * curve_speed(THREE_COILS[coil], SIMSOPT_POINT_COUNT))
        for coil in (0, 1)
    )
    assert_allclose(objective, SIMSOPT_SQUARED_FORCE_OBJECTIVE, rtol=1e-8)
