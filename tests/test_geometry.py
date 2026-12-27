"""Tests of plasma geometry.

The field invariants CLAUDE.md lists do not apply to a volume or an area: they have no
divergence, coil current, or far-field limit.
"""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import (
    blanket_volume,
    coil_volume,
    first_wall_area,
    fusion_island_volume,
    plasma_surface_area,
    shield_volume,
    structure_volume,
    torus_volume,
)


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


# A plant of the size of HELIAS 5-B, in m: major and minor radius of the plasma,
# distance to the first wall, thickness of the first wall and of the blanket, major
# and minor radius of the coils and radial width of their winding packs.
PLASMA_RADII = (22.0, 1.8)
SCRAPE_OFF_THICKNESS = 0.2
WALL_AND_BLANKET = (0.05, 0.7)
COIL_RADII = (22.1, 4.7)
WINDING_PACK_WIDTH = 0.6


def test_blanket_volume_is_the_difference_of_two_tori() -> None:
    # By Pappus's theorem the blanket is the torus out to its outer surface, of minor
    # radius 1.8 + 0.2 + 0.05 + 0.7 = 2.75 m, less the torus inside the wall, of minor
    # radius 2.0 m: 2 pi^2 * 22 * (2.75^2 - 2.0^2) = 1547 m^3.
    volume = blanket_volume(*PLASMA_RADII, SCRAPE_OFF_THICKNESS, *WALL_AND_BLANKET)

    assert_allclose(volume, torus_volume(22.0, 2.75) - torus_volume(22.0, 2.0), rtol=1e-13)
    assert_allclose(volume, 1547.0, rtol=1e-3)


def test_a_thin_blanket_has_the_wall_area_times_its_thickness() -> None:
    # The wall of a circular torus has the area 4 pi^2 R a.
    thickness = 1.0e-6

    volume = blanket_volume(*PLASMA_RADII, SCRAPE_OFF_THICKNESS, 0.0, thickness)

    assert_allclose(volume, 4.0 * np.pi**2 * 22.0 * 2.0 * thickness, rtol=1e-6)


@pytest.mark.parametrize("thickness", [1.0e-3, 1.0e-6, 1.0e-9, 1.0e-12, 1.0e-15])
def test_volume_of_a_thin_layer_keeps_its_digits(thickness: float) -> None:
    # Item 8 of issue 118: as the difference of two tori the volume of a layer of 1 nm
    # was off by 2e-7 of itself, and that of a layer of 1e-15 m by a third. The expected
    # values are 2 pi^2 R t (2 a_w + t) and 8 pi^2 R_c a_c w, with the products taken in
    # exact arithmetic on the arguments.
    layer = Fraction(thickness)
    wall_minor_radius = Fraction(1.8) + Fraction(0.2)
    blanket = Fraction(22.0) * layer * (2 * wall_minor_radius + layer)
    shell = Fraction(22.1) * Fraction(4.7) * layer

    assert_allclose(
        blanket_volume(22.0, 1.8, 0.2, 0.0, thickness), 2.0 * np.pi**2 * float(blanket), rtol=1e-14
    )
    assert_allclose(
        structure_volume(22.1, 4.7, thickness, 0.0), 8.0 * np.pi**2 * float(shell), rtol=1e-14
    )


def test_chamber_blanket_and_shield_fill_the_space_inside_the_coils() -> None:
    # Sheffield and Spong, Fusion Sci. Technol. 70, 36 (2016), Eqs. (A.6) and (A.8):
    # the shield and the gaps are what is left inside the inner edge of the coils, at
    # the minor radius 4.7 - 0.3 = 4.4 m around the major radius of the coils, after
    # the blanket and the chamber inside the wall.
    blanket = blanket_volume(*PLASMA_RADII, SCRAPE_OFF_THICKNESS, *WALL_AND_BLANKET)

    shield = shield_volume(
        *PLASMA_RADII, SCRAPE_OFF_THICKNESS, *COIL_RADII, WINDING_PACK_WIDTH, blanket
    )

    chamber = torus_volume(22.0, 2.0)
    assert_allclose(chamber + blanket + shield, torus_volume(22.1, 4.4), rtol=1e-13)
    assert_allclose(shield, 2.0 * np.pi**2 * (22.1 * 4.4**2 - 22.0 * 2.75**2), rtol=1e-13)


def test_coil_volume_of_the_reference_reactor_of_its_source() -> None:
    # Sheffield and Spong (2016), Tables VIII and IX: a field of 8.17 T at R = 20 m and
    # 15.42 T on the coils give, by their Eqs. (A.1) and (A.2), a winding pack area of
    # 5 B R / (35 (12 / B_m)^0.8) = 28.53 m^2 in all, and the coils with their local
    # structure take 5739 m^3. The number of coils is not printed: 24 is the number
    # with which their Eqs. (A.5), (A.9) and (A.13) give the 5739, 5956 and 44796 m^3
    # of Table IX, to 0.2%. Each coil is c_t wide radially and 2 c_t toroidally (their
    # Eq. (A.3)), and its length is that of a circle of the average radius of their
    # Eqs. (25) to (27), from the wall radii 3.2445 m and 8.11125 m and the shield and
    # gap thicknesses 1.2 m and 1.8 m.
    coil_count = 24.0
    winding_pack_area = 5.0 * 8.17 * 20.0 / (35.0 * (12.0 / 15.42) ** 0.8)
    radial_width = np.sqrt(0.5 * winding_pack_area / coil_count)
    horizontal_radius = 0.5 * (1.2 + 2.0 * 3.2445 + 1.8 + radial_width)
    vertical_radius = 0.5 * (2.0 * 8.11125 + 2.0 * 1.8 + radial_width)
    average_radius = horizontal_radius * np.sqrt(
        0.5 * (1.0 + (vertical_radius / horizontal_radius) ** 2)
    )

    volume = coil_volume(coil_count, radial_width, 0.5, average_radius, 15.42)

    assert_allclose(volume, 5739.0, rtol=3e-3)


def test_coil_volume_at_twelve_tesla_is_winding_pack_and_as_much_structure() -> None:
    # At 12 T the local structure takes the volume of the winding pack: 10 coils of
    # 0.5 m by 0.25 m and of length 2 pi * 3 m have 1.6 * 2 * 10 * 0.125 * 6 pi m^3.
    volume = coil_volume(10.0, 0.5, 2.0, 3.0, 12.0)

    assert_allclose(volume, 1.6 * 2.0 * 1.25 * 6.0 * np.pi, rtol=1e-13)


def test_local_coil_structure_grows_with_the_peak_field_to_the_power_three_halves() -> None:
    without_field = float(coil_volume(10.0, 0.5, 2.0, 3.0, 0.0))

    structure = [
        float(coil_volume(10.0, 0.5, 2.0, 3.0, field)) - without_field for field in (8.0, 16.0)
    ]

    assert_allclose(structure[1] / structure[0], 2.0**1.5, rtol=1e-12)


def test_coil_volume_without_a_field_has_the_slopes_of_the_winding_packs() -> None:
    # (B / 12)**1.5 has a slope of zero at B = 0 from the positive side. What is left is
    # the volume of the winding packs, which is proportional to their number.
    without_field = coil_volume(10.0, 0.5, 2.0, 3.0, 0.0)

    count_slope, field_slope = jax.grad(coil_volume, argnums=(0, 4))(
        jnp.asarray(10.0), 0.5, 2.0, 3.0, jnp.asarray(0.0)
    )

    assert_allclose(without_field, 1.6 * 1.25 * 6.0 * np.pi, rtol=1e-13)
    assert_allclose(count_slope, 1.6 * 0.125 * 6.0 * np.pi, rtol=1e-13)
    assert_allclose(field_slope, 0.0, atol=0.0)


def test_a_wall_around_no_plasma_leaves_the_derivatives_of_other_walls() -> None:
    # dA/d(gap) = S / a for each wall. The one at a minor radius of zero has no finite
    # area, and its derivative is zero.
    minor_radii = jnp.asarray([1.8, 0.0, 0.9])

    for jacobian in (jax.jacfwd, jax.jacrev):
        area_slope, gap_slope = jacobian(first_wall_area, (0, 2))(
            jnp.asarray(1960.0), minor_radii, jnp.asarray(0.3)
        )

        assert_allclose(area_slope, [2.1 / 1.8, 0.0, 1.2 / 0.9], rtol=1e-14)
        assert_allclose(gap_slope, [1960.0 / 1.8, 0.0, 1960.0 / 0.9], rtol=1e-14)


def test_structure_volume_is_a_shell_around_the_coils_less_the_coils() -> None:
    # Sheffield and Spong (2016), Eq. (A.9): a toroidal shell from the minor radius
    # a_c - c_t to a_c + c_t, less the volume of the coils and their local structure
    # without the factor 1.6 that their Eq. (A.5) applies to the length of a coil.
    coils = coil_volume(50.0, WINDING_PACK_WIDTH, 1.2, COIL_RADII[1], 12.8)

    structure = structure_volume(*COIL_RADII, WINDING_PACK_WIDTH, coils)

    shell = torus_volume(22.1, 5.3) - torus_volume(22.1, 4.1)
    assert_allclose(structure, shell - coils / 1.6, rtol=1e-13)


def test_fusion_island_volume_is_a_cylinder_around_the_coils() -> None:
    # Sheffield and Spong (2016), Eq. (A.13): a cylinder that reaches the outer side of
    # the outer leg of the coils, at the radius 22.1 + 4.7 + 0.3 = 27.1 m, and of height
    # 2 * (4.7 + 0.3) = 10 m: pi * 27.1^2 * 10 = 23072 m^3.
    volume = fusion_island_volume(*COIL_RADII, WINDING_PACK_WIDTH)

    assert_allclose(volume, 23072.0, rtol=1e-4)


def test_volumes_scale_with_the_cube_of_the_size() -> None:
    def volumes(scale: float) -> np.ndarray:
        blanket = blanket_volume(scale * 22.0, scale * 1.8, scale * 0.2, scale * 0.05, scale * 0.7)
        coils = coil_volume(50.0, scale * 0.6, 1.2, scale * 4.7, 12.8)
        return np.array(
            [
                blanket,
                shield_volume(
                    scale * 22.0,
                    scale * 1.8,
                    scale * 0.2,
                    scale * 22.1,
                    scale * 4.7,
                    scale * 0.6,
                    blanket,
                ),
                coils,
                structure_volume(scale * 22.1, scale * 4.7, scale * 0.6, coils),
                fusion_island_volume(scale * 22.1, scale * 4.7, scale * 0.6),
            ]
        )

    assert_allclose(volumes(2.0), 8.0 * volumes(1.0), rtol=1e-13)


def test_volumes_broadcast_and_are_float64() -> None:
    radii = np.array([10.0, 20.0, 30.0])

    for volume in (
        blanket_volume(radii, 1.8, 0.2, 0.05, 0.7),
        shield_volume(radii, 1.8, 0.2, radii, 4.7, 0.6, 100.0),
        coil_volume(50.0, 0.6, 1.2, radii, 12.8),
        structure_volume(radii, 4.7, 0.6, 100.0),
        fusion_island_volume(radii, 4.7, 0.6),
    ):
        assert volume.shape == (3,)
        assert volume.dtype == np.float64
