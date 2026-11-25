"""Tests of plasma geometry.

The field invariants CLAUDE.md lists do not apply to a volume: it has no divergence,
coil current, or far-field limit.
"""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from bforge import torus_volume


def test_volume_is_the_cross_section_times_the_path_of_its_centre() -> None:
    # Pappus's centroid theorem: a disc of area pi a**2 whose centre travels around a
    # circle of length 2 pi R sweeps the volume 2 pi**2 R a**2. For R = 12.74 m and
    # a = 1.3 m this is 425 m^3, the plasma volume published for the Stellaris design
    # (Lion et al., Fusion Eng. Des. 214, 114868 (2025), Table 2).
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
