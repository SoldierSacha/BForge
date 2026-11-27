"""Tests of plasma geometry.

The field invariants CLAUDE.md lists do not apply to a volume or an area: they have no
divergence, coil current, or far-field limit.
"""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from bforge import first_wall_area, plasma_surface_area, torus_volume


def test_volume_is_the_cross_section_times_the_path_of_its_centre() -> None:
    # Pappus's centroid theorem: a disc of area pi a**2 whose centre travels around a
    # circle of length 2 pi R sweeps the volume 2 pi**2 R a**2. For R = 12.74 m and
    # a = 1.3 m this is 425 m^3, the plasma volume published for the Stellaris design
    # (Lion et al., Fusion Eng. Des. 214, 114868 (2025)).
    volume = torus_volume(12.74, 1.3)

    assert_allclose(volume, (2.0 * np.pi * 12.74) * (np.pi * 1.3**2), rtol=1e-14)
    assert_allclose(volume, 425.0, rtol=1e-2)


def test_volume_matches_numerical_integration() -> None:
    # In toroidal coordinates the volume element is (R + r cos(theta)) r dr dtheta dphi.
    major_radius, minor_radius = 3.0, 1.2
    radial = (np.arange(2000) + 0.5) / 2000 * minor_radius
    poloidal = (np.arange(2000) + 0.5) / 2000 * 2.0 * np.pi
    integrand = (major_radius + radial[:, None] * np.cos(poloidal[None, :])) * radial[:, None]
    expected = 2.0 * np.pi * float(np.mean(integrand)) * minor_radius * 2.0 * np.pi

    assert_allclose(torus_volume(major_radius, minor_radius), expected, rtol=1e-6)


def test_volume_scales_broadcasts_and_differentiates() -> None:
    volume = torus_volume(np.array([1.0, 2.0]), 0.5)

    assert isinstance(volume, jax.Array)
    assert volume.dtype == jnp.float64
    assert_allclose(volume[1], 2.0 * np.asarray(volume[0]), rtol=1e-14)
    assert_allclose(torus_volume(1.0e30, 1.0e-30), 2.0 * np.pi**2 * 1.0e-30, rtol=1e-13)
    # dV/da = 4 pi**2 R a.
    assert_allclose(
        jax.grad(torus_volume, argnums=1)(jnp.asarray(3.0), jnp.asarray(1.2)),
        4.0 * np.pi**2 * 3.0 * 1.2,
        rtol=1e-13,
    )


def test_surface_area_scaled_from_a_circular_torus_is_that_of_a_circular_torus() -> None:
    # A torus with a circular cross-section has the surface area 4 pi**2 R a (Pappus:
    # a circle of length 2 pi a whose centre travels 2 pi R). Scaling the area of one
    # such torus to another size must give the area of the other.
    reference_area = 4.0 * np.pi**2 * 22.0 * 1.8

    area = plasma_surface_area(12.74, 1.3, 22.0, 1.8, reference_area)

    assert_allclose(area, 4.0 * np.pi**2 * 12.74 * 1.3, rtol=1e-14)


def test_surface_area_at_the_reference_size_is_the_reference_area() -> None:
    assert_allclose(plasma_surface_area(22.0, 1.8, 22.0, 1.8, 1960.0), 1960.0, rtol=1e-14)


def test_surface_area_is_linear_in_each_radius() -> None:
    # Lion et al., Nucl. Fusion 61, 126021 (2021), Eq. (5): S = S_ref (R / R_ref)
    # (a / a_ref), unlike the volume, which goes as a**2.
    reference = plasma_surface_area(20.0, 1.5, 22.0, 1.8, 1960.0)

    assert_allclose(plasma_surface_area(60.0, 1.5, 22.0, 1.8, 1960.0), 3.0 * reference, rtol=1e-14)
    assert_allclose(plasma_surface_area(20.0, 3.0, 22.0, 1.8, 1960.0), 2.0 * reference, rtol=1e-14)


def test_first_wall_of_a_circular_torus_is_a_circular_torus_of_larger_minor_radius() -> None:
    # A wall 0.3 m outside a circular plasma of minor radius 1.8 m is a circular torus
    # of minor radius 2.1 m, with the area 4 pi**2 R (a + gap).
    plasma_area = 4.0 * np.pi**2 * 22.0 * 1.8

    assert_allclose(first_wall_area(plasma_area, 1.8, 0.3), 4.0 * np.pi**2 * 22.0 * 2.1, rtol=1e-14)
    assert_allclose(first_wall_area(plasma_area, 1.8, 0.0), plasma_area, rtol=1e-14)


def test_areas_broadcast_and_differentiate() -> None:
    areas = plasma_surface_area(np.array([10.0, 20.0]), 1.5, 22.0, 1.8, 1960.0)
    wall_areas = first_wall_area(areas, 1.5, 0.3)

    assert isinstance(areas, jax.Array)
    assert areas.dtype == jnp.float64
    assert wall_areas.dtype == jnp.float64
    assert wall_areas.shape == (2,)
    # dA/d(gap) = S / a.
    assert_allclose(
        jax.grad(first_wall_area, argnums=2)(
            jnp.asarray(1960.0), jnp.asarray(1.8), jnp.asarray(0.3)
        ),
        1960.0 / 1.8,
        rtol=1e-14,
    )
