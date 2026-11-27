"""Tests of the radial build between the plasma and the coils.

None of the invariants CLAUDE.md lists for fields applies here: these are lengths, with
no divergence, no coil current, no symmetry and no far-field limit. Their place is
taken by the scaling a rigid enlargement of the device must obey, and by the published
form of each expression.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import (
    assemble,
    at_least,
    coil_plasma_distance,
    coil_thickness,
    optimize,
    required_coil_distance,
)

# Reference point of the HELIAS configuration that PROCESS distributes as
# tests/regression/input_files/stellarator_helias.stella_conf.json: major radius,
# minor radius and smallest distance between plasma and coils, in m. That file gives
# `derivative_min_LCFS_coils_dist` = -0.613, which is the slope used here plus one.
REFERENCE_MAJOR_RADIUS = 22.19309491
REFERENCE_MINOR_RADIUS = 1.80206932
REFERENCE_DISTANCE = 1.91756031
DISTANCE_SLOPE = -1.61346266


def test_distance_at_the_reference_point_is_the_reference_distance() -> None:
    distance = coil_plasma_distance(
        REFERENCE_MAJOR_RADIUS,
        REFERENCE_MINOR_RADIUS,
        REFERENCE_MAJOR_RADIUS,
        REFERENCE_MINOR_RADIUS,
        REFERENCE_DISTANCE,
        DISTANCE_SLOPE,
    )

    assert_allclose(distance, REFERENCE_DISTANCE, rtol=1e-14)


@pytest.mark.parametrize("slope", [-2.0, -1.0, 0.0, 0.7])
def test_a_device_enlarged_as_a_whole_has_its_distance_enlarged_alike(slope: float) -> None:
    # Multiplying every length of the device by 1.5 multiplies the distance by 1.5,
    # whatever the slope: the slope only matters when the aspect ratio changes.
    distance = coil_plasma_distance(
        1.5 * REFERENCE_MAJOR_RADIUS,
        1.5 * REFERENCE_MINOR_RADIUS,
        REFERENCE_MAJOR_RADIUS,
        REFERENCE_MINOR_RADIUS,
        REFERENCE_DISTANCE,
        slope,
    )

    assert_allclose(distance, 1.5 * REFERENCE_DISTANCE, rtol=1e-14)


def test_distance_is_the_published_expression_in_aspect_ratios() -> None:
    # Lion et al., Nucl. Fusion 61, 126021 (2021), Eq. (58):
    # d = (R / R_ref) (f a_ref (A_ref / A - 1) + d_ref), with A = R / a the aspect ratio
    # and f the derivative of the distance with respect to the minor radius.
    major_radius, minor_radius = 18.0, 1.7
    aspect_ratio = major_radius / minor_radius
    reference_aspect_ratio = REFERENCE_MAJOR_RADIUS / REFERENCE_MINOR_RADIUS
    expected = (major_radius / REFERENCE_MAJOR_RADIUS) * (
        DISTANCE_SLOPE * REFERENCE_MINOR_RADIUS * (reference_aspect_ratio / aspect_ratio - 1.0)
        + REFERENCE_DISTANCE
    )

    distance = coil_plasma_distance(
        major_radius,
        minor_radius,
        REFERENCE_MAJOR_RADIUS,
        REFERENCE_MINOR_RADIUS,
        REFERENCE_DISTANCE,
        DISTANCE_SLOPE,
    )

    assert_allclose(distance, expected, rtol=1e-13)


def test_slope_is_the_derivative_of_the_distance_with_respect_to_the_minor_radius() -> None:
    derivative = jax.grad(coil_plasma_distance, argnums=1)(
        jnp.asarray(18.0),
        jnp.asarray(1.7),
        REFERENCE_MAJOR_RADIUS,
        REFERENCE_MINOR_RADIUS,
        REFERENCE_DISTANCE,
        DISTANCE_SLOPE,
    )

    assert_allclose(derivative, DISTANCE_SLOPE, rtol=1e-14)


def test_a_plasma_edge_that_moves_with_the_minor_radius_takes_its_growth_from_the_distance() -> (
    None
):
    # With a slope of -1 the coils stay and the plasma edge moves out by what the
    # minor radius grows: 0.25 m more plasma leaves 0.25 m less room. A wrong sign of
    # the slope term would add the room instead.
    distance = coil_plasma_distance(
        REFERENCE_MAJOR_RADIUS,
        REFERENCE_MINOR_RADIUS + 0.25,
        REFERENCE_MAJOR_RADIUS,
        REFERENCE_MINOR_RADIUS,
        REFERENCE_DISTANCE,
        -1.0,
    )

    assert_allclose(distance, REFERENCE_DISTANCE - 0.25, rtol=1e-14)


def test_coil_thickness_is_the_winding_pack_inside_insulation_and_case() -> None:
    # 0.80 m of winding pack with 0.01 m of insulation and 0.06 m of case on the
    # plasma side and on the far side: 0.80 + 2 * 0.01 + 2 * 0.06 = 0.94 m.
    assert_allclose(coil_thickness(0.80, 0.06, 0.01), 0.94, rtol=1e-14)


def test_required_distance_is_the_layers_and_half_the_coil() -> None:
    # Lion et al. (2021), Eq. (59): half the coil, the vacuum vessel, the shield, the
    # blanket, the first wall and the scrape-off layer, plus a gap. With the layers
    # of the PROCESS HELIAS regression input, a first wall of 0.05 m and a coil of
    # 0.94 m: 0.30 + 0.05 + 0.41 + 0.30 + 0.60 + 0.25 + 0.47 = 2.38 m.
    required = required_coil_distance(0.30, 0.05, 0.41, 0.30, 0.60, 0.25, 0.94)

    assert_allclose(required, 2.38, rtol=1e-14)


def test_only_half_of_the_coil_counts_towards_the_required_distance() -> None:
    # The distance is measured to the centre line of the coil.
    derivative = jax.grad(required_coil_distance, argnums=6)(
        0.30, 0.05, 0.41, 0.30, 0.60, 0.25, jnp.asarray(0.94)
    )

    assert_allclose(derivative, 0.5, rtol=1e-14)


def test_lengths_are_float64_jax_arrays_and_broadcast() -> None:
    distances = coil_plasma_distance(
        np.array([20.0, 24.0]),
        1.8,
        REFERENCE_MAJOR_RADIUS,
        REFERENCE_MINOR_RADIUS,
        REFERENCE_DISTANCE,
        DISTANCE_SLOPE,
    )
    thicknesses = coil_thickness(np.array([0.6, 0.8]), 0.06, 0.01)
    required = required_coil_distance(0.30, 0.05, 0.41, 0.30, 0.60, 0.25, thicknesses)

    for lengths in (distances, thicknesses, required):
        assert isinstance(lengths, jax.Array)
        assert lengths.dtype == jnp.float64
        assert lengths.shape == (2,)


def test_the_smallest_device_that_fits_its_radial_build_is_found_by_the_optimizer() -> None:
    # At the aspect ratio of the reference the distance is d_ref R / R_ref, so the
    # smallest major radius that leaves the required 2.38 m is R_ref * 2.38 / d_ref.
    def minor_radius(major_radius: jax.Array, aspect_ratio: jax.Array) -> jax.Array:
        return major_radius / aspect_ratio

    device = assemble(
        {
            "minor_radius": minor_radius,
            "coil_plasma_distance": coil_plasma_distance,
            "coil_thickness": coil_thickness,
            "required_coil_distance": required_coil_distance,
        }
    )

    result = optimize(
        device,
        minimize="major_radius",
        variables={"major_radius": (10.0, 40.0)},
        fixed={
            "aspect_ratio": REFERENCE_MAJOR_RADIUS / REFERENCE_MINOR_RADIUS,
            "reference_major_radius": REFERENCE_MAJOR_RADIUS,
            "reference_minor_radius": REFERENCE_MINOR_RADIUS,
            "reference_coil_plasma_distance": REFERENCE_DISTANCE,
            "coil_plasma_distance_slope": DISTANCE_SLOPE,
            "winding_pack_width": 0.80,
            "coil_case_thickness": 0.06,
            "winding_pack_insulation_thickness": 0.01,
            "scrape_off_thickness": 0.30,
            "first_wall_thickness": 0.05,
            "blanket_thickness": 0.41,
            "shield_thickness": 0.30,
            "vessel_thickness": 0.60,
            "vessel_coil_gap": 0.25,
        },
        constraints=[at_least("coil_plasma_distance", "required_coil_distance")],
    )

    assert result.converged
    assert_allclose(
        result.values["major_radius"], REFERENCE_MAJOR_RADIUS * 2.38 / REFERENCE_DISTANCE, rtol=1e-8
    )
