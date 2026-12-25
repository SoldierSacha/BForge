"""Tests of the squared flux of a magnetic field through a surface.

The relative squared flux is Eq. (4) of C. Zhu, S. R. Hudson, Y. Song and Y. Wan, Nucl.
Fusion 58, 016008 (2018), and the squared flux is the same integral without the
division by the field strength, with a target for the normal field. Expected values are
sums worked out by hand and the closed form of a uniform field through a torus. None
comes from the code under test.

The case and the tolerance of the test named after section 14.1 of
``docs/validation.md`` were committed there before this code existed. The comparison
with SIMSOPT and with a published log is in ``tests/test_stage_two_validation.py``.

Of the invariants CLAUDE.md lists, these apply and are tested: linearity in
``coil_current``, as its consequence for a field that follows the current (the squared
flux follows the square of the field, the relative one does not change with it), and
symmetry (a field and a surface turned together, and the order of the points). Zero
divergence and the far-field limit do not apply: the functions take a field and return
one number.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from bforge import relative_squared_flux, squared_flux, surface_element_area, surface_normal

FloatArray = NDArray[np.float64]

# Two points, with a field in T, a unit normal and an area in m^2 at each.
FIELD: FloatArray = np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 2.0]])
NORMAL: FloatArray = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
AREA: FloatArray = np.array([0.5, 2.0])

TORUS_MAJOR_RADIUS = 3.0
TORUS_MINOR_RADIUS = 1.0
TORUS: FloatArray = np.array(
    [[[TORUS_MAJOR_RADIUS, 0.0]], [[TORUS_MINOR_RADIUS, TORUS_MINOR_RADIUS]]]
)
TORUS_FIELD_PERIODS = 2
TORUS_GRID = (TORUS_FIELD_PERIODS, 8, 5)

# A proper rotation: 0.7 rad about z, then 1.1 rad about x.
ROTATION: FloatArray = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])


def random_case(point_count: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """A field, unit normals and areas at some points, drawn at random."""
    generator = np.random.default_rng(3)
    field = generator.normal(size=(point_count, 3))
    normal = generator.normal(size=(point_count, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return field, normal, generator.uniform(0.1, 2.0, point_count)


# Sums by hand.


def test_squared_flux_of_two_points() -> None:
    # The normal fields are 3 T and -1 T: half of 9 * 0.5 + 1 * 2 is 3.25 T^2 m^2.
    assert_allclose(squared_flux(FIELD, NORMAL, AREA), 3.25, rtol=1e-15)


def test_squared_flux_of_two_points_against_a_target() -> None:
    # With targets of 1 T and -3 T the differences are 2 T and 2 T: half of
    # 4 * 0.5 + 4 * 2 is 5 T^2 m^2.
    assert_allclose(squared_flux(FIELD, NORMAL, AREA, [1.0, -3.0]), 5.0, rtol=1e-15)


def test_relative_squared_flux_of_two_points() -> None:
    # The squared field strengths are 14 T^2 and 5 T^2: half of
    # (9 / 14) * 0.5 + (1 / 5) * 2 is 101 / 280 m^2.
    assert_allclose(relative_squared_flux(FIELD, NORMAL, AREA), 101.0 / 280.0, rtol=1e-14)


# Section 14.1 of docs/validation.md: a uniform field through a torus, at a tolerance
# fixed before the code.


def test_uniform_field_through_a_torus() -> None:
    # A field B0 along z has the normal component B0 sin(theta) on a torus, whose
    # element of area is a (R0 + a cos(theta)) dtheta dphi. Half the integral of the
    # square over the whole torus is pi^2 a R0 B0^2, and without B0 it is the relative
    # squared flux. The whole surface is 2 Np times the points of half a field period.
    uniform_field_strength = 0.7
    normal = surface_normal(TORUS, *TORUS_GRID)
    element_area = surface_element_area(TORUS, *TORUS_GRID)
    field = np.tile([0.0, 0.0, uniform_field_strength], (normal.shape[0], 1))

    flux = 2 * TORUS_FIELD_PERIODS * squared_flux(field, normal, element_area)
    relative_flux = 2 * TORUS_FIELD_PERIODS * relative_squared_flux(field, normal, element_area)

    geometric = np.pi**2 * TORUS_MINOR_RADIUS * TORUS_MAJOR_RADIUS
    assert_allclose(flux, geometric * uniform_field_strength**2, rtol=1e-13)
    assert_allclose(relative_flux, geometric, rtol=1e-13)


# What follows from the definitions.


def test_field_that_meets_its_target_has_no_squared_flux() -> None:
    field, normal, area = random_case(9)
    normal_field = np.sum(field * normal, axis=1)

    # The normal field is of the order of 1 T, so rounding leaves it 1e-16 T from the
    # target taken here, and the flux 1e-31 T^2 m^2 from zero.
    assert_allclose(squared_flux(field, normal, area, normal_field), 0.0, atol=1e-25)
    # Half the normal field as the target leaves half of it: a quarter of the flux.
    assert_allclose(
        squared_flux(field, normal, area, 0.5 * normal_field),
        0.25 * squared_flux(field, normal, area),
        rtol=1e-13,
    )


def test_target_of_zero_is_no_target() -> None:
    field, normal, area = random_case(9)

    assert_allclose(
        squared_flux(field, normal, area, np.zeros(9)),
        squared_flux(field, normal, area),
        rtol=1e-15,
    )


def test_field_along_the_surface_has_no_flux() -> None:
    field, normal, area = random_case(9)
    tangent_field = np.cross(normal, field)

    assert_allclose(squared_flux(tangent_field, normal, area), 0.0, atol=1e-25)
    assert_allclose(relative_squared_flux(tangent_field, normal, area), 0.0, atol=1e-25)


def test_field_along_the_normal_has_half_the_area_as_its_relative_flux() -> None:
    _, normal, area = random_case(9)
    strength = np.linspace(-2.0, 3.0, 9)[:, None]

    assert_allclose(
        relative_squared_flux(strength * normal, normal, area), 0.5 * np.sum(area), rtol=1e-13
    )


def test_relative_squared_flux_is_at_most_half_the_area() -> None:
    field, normal, area = random_case(40)

    assert float(relative_squared_flux(field, normal, area)) < 0.5 * np.sum(area)


@pytest.mark.parametrize("factor", [3.0, -0.25, 1.0e-25, 1.0e25])
def test_squared_flux_follows_the_square_of_the_field_and_the_relative_one_does_not_change(
    factor: float,
) -> None:
    # The field of a coil set follows its currents, so with every current multiplied by
    # a factor the squared flux is multiplied by its square. The last two factors give a
    # field of 1e-25 T and one of 1e25 T: the relative flux is that of the field as it
    # is given, however small, so that no size of the field can stand for a field that
    # has cancelled (issue 70).
    field, normal, area = random_case(9)

    assert_allclose(
        squared_flux(factor * field, normal, area),
        factor**2 * squared_flux(field, normal, area),
        rtol=1e-13,
    )
    assert_allclose(
        relative_squared_flux(factor * field, normal, area),
        relative_squared_flux(field, normal, area),
        rtol=1e-13,
    )


def test_fluxes_are_sums_over_the_points() -> None:
    field, normal, area = random_case(9)

    for flux in (squared_flux, relative_squared_flux):
        both_parts = flux(field[:4], normal[:4], area[:4]) + flux(field[4:], normal[4:], area[4:])
        assert_allclose(flux(field, normal, area), both_parts, rtol=1e-13)
        assert_allclose(flux(field[::-1], normal[::-1], area[::-1]), both_parts, rtol=1e-13)


def test_fluxes_do_not_change_when_the_field_and_the_surface_turn_together() -> None:
    field, normal, area = random_case(9)

    for flux in (squared_flux, relative_squared_flux):
        assert_allclose(
            flux(field @ ROTATION.T, normal @ ROTATION.T, area),
            flux(field, normal, area),
            rtol=1e-13,
        )


# JAX: derivatives, compilation and types.


def test_derivative_with_respect_to_the_field_is_the_normal_field_along_the_normal() -> None:
    # d/dB of (B . n - B_T)^2 dS / 2 is (B . n - B_T) dS n.
    field, normal, area = random_case(9)
    target = np.linspace(-1.0, 1.0, 9)

    gradient = jax.grad(squared_flux)(jnp.asarray(field), normal, area, target)

    expected = ((np.sum(field * normal, axis=1) - target) * area)[:, None] * normal
    assert_allclose(gradient, expected, rtol=1e-13, atol=1e-14)


def test_derivative_of_the_relative_flux_is_across_the_field() -> None:
    # The relative squared flux does not change with the size of the field, so its
    # derivative with respect to the field at a point has no component along the field
    # there (Euler's theorem for a function that is homogeneous of degree zero).
    field, normal, area = random_case(9)

    gradient = np.asarray(jax.grad(relative_squared_flux)(jnp.asarray(field), normal, area))

    assert np.max(np.abs(gradient)) > 1e-3
    assert_allclose(np.sum(gradient * field, axis=1), 0.0, atol=1e-12)


def test_second_derivatives_of_the_relative_flux_grow_as_the_inverse_square_of_the_field() -> None:
    # Issue 70. The relative squared flux is homogeneous of degree zero in the field, so
    # its second derivatives with respect to the field are homogeneous of degree -2: a
    # field a thousand times smaller has second derivatives a million times larger. That
    # is why `curve_set_deviation_sensitivity`, which is taken from them, has no bound
    # where the fields of the coils cancel.
    field, normal, area = random_case(9)
    second_derivatives = jax.hessian(relative_squared_flux)

    of_the_field = np.asarray(second_derivatives(jnp.asarray(field), normal, area))
    of_a_smaller_field = np.asarray(second_derivatives(jnp.asarray(1.0e-3 * field), normal, area))

    largest = np.max(np.abs(of_the_field))
    assert largest > 1e-3
    assert_allclose(of_a_smaller_field, 1.0e6 * of_the_field, rtol=1e-9, atol=1e-3 * largest)


def test_functions_compile() -> None:
    field, normal, area = random_case(9)
    target = np.linspace(-1.0, 1.0, 9)

    assert_allclose(
        jax.jit(squared_flux)(field, normal, area, target),
        squared_flux(field, normal, area, target),
        rtol=1e-12,
    )
    assert_allclose(
        jax.jit(relative_squared_flux)(field, normal, area),
        relative_squared_flux(field, normal, area),
        rtol=1e-12,
    )


def test_results_are_float64() -> None:
    for dtype in (np.int64, np.float32):
        field = np.asarray([[1, 2, 3], [0, -1, 2]], dtype=dtype)
        normal = np.asarray([[0, 0, 1], [0, 1, 0]], dtype=dtype)
        area = np.asarray([1, 2], dtype=dtype)
        for result in (
            squared_flux(field, normal, area),
            squared_flux(field, normal, area, area),
            relative_squared_flux(field, normal, area),
        ):
            assert isinstance(result, jax.Array)
            assert result.dtype == jnp.float64
            assert result.shape == ()


# Arguments outside the domain.


def test_point_without_a_field_has_no_relative_flux() -> None:
    field = FIELD.copy()
    field[1] = 0.0

    assert np.isnan(float(relative_squared_flux(field, NORMAL, AREA)))
    # The squared flux of that point is zero: half of 9 * 0.5 is left.
    assert_allclose(squared_flux(field, NORMAL, AREA), 2.25, rtol=1e-15)


@pytest.mark.parametrize(
    ("flux", "missing"),
    [
        (squared_flux, np.nan),
        (squared_flux, np.inf),
        (relative_squared_flux, np.nan),
        (relative_squared_flux, np.inf),
        (relative_squared_flux, 0.0),
    ],
)
def test_flux_that_is_not_finite_leaves_the_derivatives_of_another_flux(
    flux: Callable[..., jax.Array], missing: float
) -> None:
    # Two fluxes through one surface, as two results of a coil set are. The field of the
    # second is not finite at one point, as that of a coil is on it, or zero there, and
    # its flux is not finite. Reverse mode passes a zero back through it, which must
    # leave the derivatives of the first flux with respect to the normal and the area
    # that the two share. With s = 1 for the squared flux and s = |B|^2 for the
    # relative one, these are (B . n) dS B / s and (B . n)^2 / (2 s).
    field, normal, area = random_case(9)
    without_a_field = np.where(np.arange(9)[:, None] == 4, missing, field)

    def both(plasma_surface_normal: jax.Array, element_area: jax.Array) -> jax.Array:
        return jnp.stack(
            [
                flux(field, plasma_surface_normal, element_area),
                flux(without_a_field, plasma_surface_normal, element_area),
            ]
        )

    arguments = (jnp.asarray(normal), jnp.asarray(area))
    values = np.asarray(both(*arguments))
    by_normal, by_area = jax.jacrev(both, argnums=(0, 1))(*arguments)

    assert np.isfinite(values[0])
    assert not np.isfinite(values[1])
    normal_field = np.sum(field * normal, axis=1)
    scale = np.ones(9) if flux is squared_flux else np.sum(field**2, axis=1)
    assert_allclose(by_normal[0], (normal_field * area / scale)[:, None] * field, rtol=1e-13)
    assert_allclose(by_area[0], 0.5 * normal_field**2 / scale, rtol=1e-13)
    # The flux that is not finite passes no derivative on.
    assert_allclose(by_normal[1], np.zeros((9, 3)), atol=0.0)
    assert_allclose(by_area[1], np.zeros(9), atol=0.0)


def test_no_points_give_no_flux() -> None:
    no_vectors = np.zeros((0, 3))

    assert_allclose(squared_flux(no_vectors, no_vectors, np.zeros(0)), 0.0, atol=1e-300)
    assert_allclose(relative_squared_flux(no_vectors, no_vectors, np.zeros(0)), 0.0, atol=1e-300)


@pytest.mark.parametrize("wrong_shape", [(3,), (2, 2), (1, 2, 3), ()])
def test_wrong_shapes_of_the_field_raise(wrong_shape: tuple[int, ...]) -> None:
    for flux in (squared_flux, relative_squared_flux):
        with pytest.raises(ValueError, match=r"magnetic_field must have shape \(N, 3\)"):
            flux(np.ones(wrong_shape), NORMAL, AREA)


@pytest.mark.parametrize("wrong_shape", [(3,), (1, 3), (3, 3), (2, 2), (1, 2, 3), ()])
def test_wrong_shapes_of_the_normal_raise(wrong_shape: tuple[int, ...]) -> None:
    # One normal is not repeated for every point.
    for flux in (squared_flux, relative_squared_flux):
        with pytest.raises(ValueError, match=r"plasma_surface_normal must have shape \(2, 3\)"):
            flux(FIELD, np.ones(wrong_shape), AREA)


@pytest.mark.parametrize("wrong_shape", [(), (1,), (3,), (2, 1)])
def test_wrong_shapes_of_the_areas_raise(wrong_shape: tuple[int, ...]) -> None:
    for flux in (squared_flux, relative_squared_flux):
        with pytest.raises(ValueError, match=r"surface_element_area must have shape \(2,\)"):
            flux(FIELD, NORMAL, np.ones(wrong_shape))


@pytest.mark.parametrize("wrong_shape", [(), (1,), (3,), (2, 1)])
def test_wrong_shapes_of_the_target_raise(wrong_shape: tuple[int, ...]) -> None:
    # One target is not repeated for every point.
    with pytest.raises(ValueError, match=r"target_normal_field must have shape \(2,\)"):
        squared_flux(FIELD, NORMAL, AREA, np.ones(wrong_shape))
