"""Tests of the plant's models of the coils: current, field, superconductor, energy, stress.

Of the invariants CLAUDE.md lists for fields, linearity in ``coil_current`` applies to
the peak field and to the current density, and is tested; the stored energy is
quadratic in it. The others do not: these are single numbers for a whole coil set, with
no divergence, no symmetry and no far-field limit. Their place is taken by the scaling
of the Biot-Savart law with size, by the field and the inductance of an ideal toroid,
and by the published form of the critical surface. The largest force per length is
quadratic in the coil current.

How the force, the inductance and the peak field follow the two sides of the winding
pack is checked against closed forms here: the geometric mean distance of a rectangle,
written out from Eqs. (12) and (13) of arXiv:2310.12087, and the field of a straight bar
by quadrature (section 20.1 of ``docs/validation.md``). ``tests/test_fidelity.py`` compares
them with a coil set.

The comparison of the critical current of REBCO with PROCESS is a validation, at a
tolerance fixed in advance, and the one with the conductor of the thesis that the fit
comes from is a consistency check: sections 8.2 and 8.3 of ``docs/validation.md``.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from scipy.integrate import quad

from bforge import (
    MU_0,
    coil_current,
    coil_set_inductance,
    loop_magnetic_field,
    nb3sn_critical_current_density,
    peak_coil_field,
    peak_force_per_length,
    peak_winding_pack_stress,
    rebco_critical_current_density,
    rebco_temperature_margin,
    stored_magnetic_energy,
    superconductor_current_density,
)
from bforge.magnets import _REBCO_NEWTON_STEPS, _rebco_newton_logit

# The HELIAS configuration that PROCESS distributes as
# tests/regression/input_files/stellarator_helias.stella_conf.json: 50 coils of
# 12.983 MA each at major radius 22.193 m, coil major and minor radii, the two fit
# parameters of the peak field, and a winding pack of 0.5333 m^2 whose radial width is
# 1.2 times its toroidal width, so a radial width of sqrt(0.5333 * 1.2) = 0.8 m.
HELIAS_COIL_CURRENT = 12.98310033e6
HELIAS_COIL_COUNT = 50.0
HELIAS_MAJOR_RADIUS = 22.19309491
HELIAS_COIL_MAJOR_RADIUS = 22.22954927
HELIAS_COIL_MINOR_RADIUS = 4.69015768
HELIAS_PEAK_FIELD_OFFSET = 0.0254274
HELIAS_PEAK_FIELD_SLOPE = 0.05608523
HELIAS_WINDING_PACK_WIDTH = 0.8
HELIAS_WINDING_PACK_RATIO = 1.2
HELIAS_PEAK_FIELD = 11.49413032

# The ITER reference strand for toroidal field conductors: 0.82 mm in diameter, half of
# it copper (Kovari et al., Fusion Eng. Des. 104, 9 (2016), Eq. (10) and Table 1).
STRAND_SUPERCONDUCTOR_AREA = np.pi * (0.41e-3) ** 2 * 0.5
UPPER_CRITICAL_FIELD = 32.97
CRITICAL_TEMPERATURE = 16.06

# `jax.jacfwd` or `jax.jacrev`: the derivatives at the edge of a domain are held in both.
JacobianMode = Callable[..., Callable[..., tuple[Array, ...]]]


def test_coil_current_at_the_reference_point_is_the_reference_current() -> None:
    assert_allclose(coil_current(5.6, 22.0, 13.0e6, 5.6, 22.0), 13.0e6, rtol=1e-14)


def test_coil_current_keeps_the_field_of_a_loop_that_is_enlarged() -> None:
    # The Biot-Savart law gives a field proportional to the current over the size of
    # the coil. A loop of radius 2 m with 3 kA has some field at its centre; the
    # current this function gives for a loop 1.7 times larger and a field 1.4 times
    # stronger must produce that stronger field, computed here by the loop solver.
    centre = np.zeros((1, 3))
    reference_field = float(loop_magnetic_field(centre, 2.0, 3.0e3)[0, 2])

    current = coil_current(1.4 * reference_field, 1.7 * 2.0, 3.0e3, reference_field, 2.0)

    assert_allclose(
        loop_magnetic_field(centre, 1.7 * 2.0, current)[0, 2], 1.4 * reference_field, rtol=1e-13
    )
    assert_allclose(current, 1.4 * 1.7 * 3.0e3, rtol=1e-14)


def test_peak_field_without_the_fit_is_the_field_of_an_ideal_toroid() -> None:
    # With an offset of 1 and a slope of 0 the expression is Ampere's law on a circle
    # of radius r = R_coil - a_coil that encloses N coils of current I: the field of a
    # straight wire of current N I at a distance r, mu_0 N I / (2 pi r). For 50 coils
    # of 10 MA and r = 20 - 5 = 15 m: 2e-7 * 5e8 / 15 = 6.667 T, to the 2e-10 by
    # which mu_0 differs from 4e-7 pi. A missing 2 pi or a sum of the radii would fail.
    peak_field = peak_coil_field(10.0e6, 50.0, 22.0, 0.8, 1.5, 22.0, 20.0, 5.0, 1.2, 1.0, 0.0, 1.0)

    assert_allclose(peak_field, MU_0 * 50.0 * 10.0e6 / (2.0 * np.pi * 15.0), rtol=1e-14)
    assert_allclose(peak_field, 100.0 / 15.0, rtol=1e-9)


def test_peak_field_reproduces_the_value_computed_for_the_helias_coils() -> None:
    # The configuration file gives 11.494 T for the peak field computed directly on
    # the reference winding pack, beside the two parameters fitted to such
    # calculations. The fit is within 3% of it.
    peak_field = peak_coil_field(
        HELIAS_COIL_CURRENT,
        HELIAS_COIL_COUNT,
        HELIAS_MAJOR_RADIUS,
        HELIAS_WINDING_PACK_WIDTH,
        HELIAS_WINDING_PACK_RATIO,
        HELIAS_MAJOR_RADIUS,
        HELIAS_COIL_MAJOR_RADIUS,
        HELIAS_COIL_MINOR_RADIUS,
        HELIAS_WINDING_PACK_RATIO,
        HELIAS_PEAK_FIELD_OFFSET,
        HELIAS_PEAK_FIELD_SLOPE,
        1.0,
    )

    assert_allclose(peak_field, HELIAS_PEAK_FIELD, rtol=3e-2)


def test_peak_field_is_linear_in_the_coil_current_and_the_number_of_coils() -> None:
    arguments = (22.0, 0.8, 1.5, 22.0, 22.2, 4.7, 1.2, 0.03, 0.06, 1.1)
    reference = peak_coil_field(10.0e6, 50.0, *arguments)

    assert_allclose(peak_coil_field(-25.0e6, 50.0, *arguments), -2.5 * reference, rtol=1e-14)
    assert_allclose(peak_coil_field(10.0e6, 150.0, *arguments), 3.0 * reference, rtol=1e-14)
    assert_allclose(peak_coil_field(0.0, 50.0, *arguments), 0.0, atol=0.0)


def test_peak_field_of_a_device_enlarged_as_a_whole_falls_as_its_size() -> None:
    # The Biot-Savart law: with every length doubled, winding pack included, and the
    # current kept, the field is halved everywhere.
    shape = (22.0, 22.2, 4.7, 1.2, 0.03, 0.06, 1.1)
    reference = peak_coil_field(10.0e6, 50.0, 22.0, 0.8, 1.5, *shape)

    enlarged = peak_coil_field(10.0e6, 50.0, 44.0, 1.6, 1.5, *shape)

    assert_allclose(enlarged, 0.5 * reference, rtol=1e-14)


def test_a_narrower_winding_pack_has_a_higher_peak_field() -> None:
    # The same current in a smaller cross-section is closer to its own surface.
    shape = (22.0, 22.2, 4.7, 1.2, 0.03, 0.06, 1.0)
    wide = peak_coil_field(10.0e6, 50.0, 22.0, 0.8, 1.2, *shape)
    narrow = peak_coil_field(10.0e6, 50.0, 22.0, 0.4, 1.2, *shape)

    # Only the slope term, 0.06 * 22.2 / w, depends on the width, and it doubles.
    ideal = MU_0 * 50.0 * 10.0e6 / (2.0 * np.pi * (22.2 - 4.7))
    assert_allclose(narrow - wide, ideal * 0.06 * 22.2 / 0.8, rtol=1e-13)


def field_at_the_side_of_a_bar(ratio: float) -> float:
    """Field of a straight bar at the middle of a side that its width ends on.

    In units of ``mu_0 I / w``, for a bar of the width ``w`` and the height ``w / ratio``
    with a uniform current density. A strip of the bar at the distance ``d`` from that
    side, as high as the bar, has there the field ``mu_0 J / (2 pi)`` times the integral of
    ``d / (d^2 + y^2)`` over its height, which is ``2 atan(h / (2 d))`` for the height
    ``h``. The strips are summed by quadrature, in units of the width.
    """
    height = 1.0 / ratio
    strips, _ = quad(
        lambda distance: 2.0 * np.arctan2(0.5 * height, distance),
        0.0,
        1.0,
        points=[min(0.5 * height, 0.5)],
        epsabs=0.0,
        epsrel=1e-12,
    )
    return float(strips / (2.0 * np.pi * height))


def own_peak_field(ratio: float, reference_ratio: float, exponent: float) -> float:
    """`peak_coil_field` with the part that follows the winding pack alone, in T."""
    return float(
        peak_coil_field(
            1.0e6, 50.0, 22.0, 0.8, ratio, 22.0, 22.2, 4.7, reference_ratio, 0.0, 0.06, exponent
        )
    )


@pytest.mark.parametrize("ratio", [0.1, 0.5, 0.8, 1.2, 3.0, 10.0])
def test_peak_field_follows_the_ratio_as_the_field_at_the_side_of_a_bar(ratio: float) -> None:
    # The peak field of a coil is on the side of its winding pack that faces the plasma,
    # which the width ends on. With an exponent of 1 the part of it that follows the winding
    # pack changes with the ratio as the field of a straight bar does at the middle of such a
    # side, at a given width and here from a square bar.
    expected = field_at_the_side_of_a_bar(ratio) / field_at_the_side_of_a_bar(1.0)

    assert_allclose(
        own_peak_field(ratio, 1.0, 1.0) / own_peak_field(1.0, 1.0, 1.0), expected, rtol=1e-9
    )
    # And as its power where the exponent is another.
    assert_allclose(
        own_peak_field(ratio, 1.0, 1.3) / own_peak_field(1.0, 1.0, 1.3), expected**1.3, rtol=1e-9
    )


def test_peak_field_of_a_wide_sheet_and_of_a_blade() -> None:
    # A bar far higher than wide is a sheet, with mu_0 I / (2 h) = mu_0 I r / (2 w) on either
    # side for the height h = w / r. A blade, far wider than high, has at its edge
    # mu_0 I / (2 pi w) (1 + ln(2 r)): the strips above have the angle h / d beyond d = h / 2
    # and integrate to that. The square bar the two are set over is summed by quadrature.
    square = field_at_the_side_of_a_bar(1.0)
    sheet = own_peak_field(1e-6, 1.0, 1.0) / own_peak_field(1.0, 1.0, 1.0)
    blade = own_peak_field(1e6, 1.0, 1.0) / own_peak_field(1.0, 1.0, 1.0)

    assert_allclose(sheet, 0.5e-6 / square, rtol=1e-5)
    assert_allclose(blade, (1.0 + np.log(2e6)) / (2.0 * np.pi) / square, rtol=1e-5)


def test_peak_field_at_the_reference_ratio_is_that_of_process() -> None:
    # At the ratio for which the two parameters were fitted the factor is one, whatever the
    # exponent, and the expression is that of PROCESS: mu_0 N I / (2 pi (R_c - a_c))
    # (a_1 + a_2 R_c / w), by hand 1e-7 * 2 * 5e8 / 17.5 * (0.03 + 0.06 * 22.2 / 0.8)
    # = 5.714286 * 1.695 = 9.685714 T, to the 1.3e-10 by which mu_0 differs from 4e-7 pi.
    peak_field = peak_coil_field(
        10.0e6, 50.0, 22.0, 0.8, 1.2, 22.0, 22.2, 4.7, 1.2, 0.03, 0.06, 1.7
    )

    assert_allclose(peak_field, 5.714285714 * 1.695, rtol=1e-9)


@pytest.mark.parametrize("ratio", [1e-30, 1e-12, 1e12, 1e30])
def test_peak_field_at_extreme_ratios_is_finite_and_grows_with_the_ratio(ratio: float) -> None:
    assert np.isfinite(own_peak_field(ratio, 1.0, 1.0))
    assert own_peak_field(ratio, 1.0, 1.0) < own_peak_field(2.0 * ratio, 1.0, 1.0)


def peak_field_at_a_ratio(ratio: Array, coil_current: Array, exponent: Array | float) -> Array:
    """`peak_coil_field` of 50 coils as a function of the ratio and the current, in T."""
    return peak_coil_field(
        coil_current, 50.0, 22.0, 0.8, ratio, 22.0, 22.2, 4.7, 1.2, 0.03, 0.06, exponent
    )


# The field of the ideal toroid of `peak_field_at_a_ratio` per ampere in a coil, in T/A.
IDEAL_TOROID_FIELD_PER_CURRENT = MU_0 * 50.0 / (2.0 * np.pi * (22.2 - 4.7))


@pytest.mark.parametrize("jacobian", [jax.jacfwd, jax.jacrev])
def test_peak_field_has_the_slopes_of_the_power_of_the_bar_field(jacobian: JacobianMode) -> None:
    # The part of the field that follows the winding pack is
    # F = B_ideal a_2 R_c / w (h(r) / h(r_ref))**q, with h(r) = [r atan(1 / (2 r))
    # + ln(1 + 4 r^2) / 4] / pi. The derivative of h is atan(1 / (2 r)) / pi, because what
    # the arctangent and the logarithm add to it cancels. So dF/dr = F q h'(r) / h(r) and
    # dF/dq = F ln(h(r) / h(r_ref)).
    def bar_field(ratio: float) -> float:
        return float((ratio * np.arctan(0.5 / ratio) + 0.25 * np.log(1.0 + 4.0 * ratio**2)) / np.pi)

    followed_field = (
        IDEAL_TOROID_FIELD_PER_CURRENT
        * 10.0e6
        * 0.06
        * 22.2
        / 0.8
        * (bar_field(1.5) / bar_field(1.2)) ** 1.3
    )

    ratio_slope, exponent_slope = jacobian(peak_field_at_a_ratio, (0, 2))(
        jnp.asarray(1.5), jnp.asarray(10.0e6), jnp.asarray(1.3)
    )

    assert_allclose(
        ratio_slope,
        followed_field * 1.3 * np.arctan(1.0 / 3.0) / np.pi / bar_field(1.5),
        rtol=1e-12,
    )
    assert_allclose(
        exponent_slope, followed_field * np.log(bar_field(1.5) / bar_field(1.2)), rtol=1e-12
    )


@pytest.mark.parametrize("jacobian", [jax.jacfwd, jax.jacrev])
def test_peak_field_at_a_ratio_of_zero_has_the_slope_from_the_positive_side(
    jacobian: JacobianMode,
) -> None:
    # With an exponent of 1 the part of the field that follows the winding pack is
    # B_ideal a_2 R_c / w h(r) / h(r_ref), with h(r) = [r atan(1 / (2 r))
    # + ln(1 + 4 r^2) / 4] / pi. At r = 0 the bar field h is zero and its slope from the
    # positive side is atan(inf) / pi = 1 / 2, so that of the peak field is
    # B_ideal a_2 R_c / (2 w h(r_ref)).
    reference_bar_field = (1.2 * np.arctan(1.0 / 2.4) + 0.25 * np.log(1.0 + 4.0 * 1.44)) / np.pi
    ideal = IDEAL_TOROID_FIELD_PER_CURRENT * 10.0e6

    slope, current_slope = jacobian(peak_field_at_a_ratio, (0, 1))(
        jnp.asarray(0.0), jnp.asarray(10.0e6), 1.0
    )

    assert_allclose(slope, ideal * 0.06 * 22.2 / 0.8 * 0.5 / reference_bar_field, rtol=1e-13)
    assert_allclose(current_slope, IDEAL_TOROID_FIELD_PER_CURRENT * 0.03, rtol=1e-14)


@pytest.mark.parametrize("jacobian", [jax.jacfwd, jax.jacrev])
@pytest.mark.parametrize("exponent", [0.5, 1.7])
def test_peak_field_at_a_ratio_of_zero_has_no_slope_for_another_exponent(
    exponent: float, jacobian: JacobianMode
) -> None:
    # (h(r) / h(r_ref))**q goes as r**q near r = 0. For q > 1 its slope there is zero.
    # For q < 1 it is infinite, and the derivative is returned as zero. What is left of
    # the field, B_ideal a_1, keeps its slope with respect to the current.
    slope, current_slope = jacobian(peak_field_at_a_ratio, (0, 1))(
        jnp.asarray(0.0), jnp.asarray(10.0e6), exponent
    )

    assert_allclose(slope, 0.0, atol=0.0)
    assert_allclose(current_slope, IDEAL_TOROID_FIELD_PER_CURRENT * 0.03, rtol=1e-14)


def test_current_density_is_the_current_over_the_superconductor_area() -> None:
    # A winding pack 0.8 m wide radially and 0.8 / 1.6 = 0.5 m toroidally has an area
    # of 0.4 m^2. With a quarter of it superconductor, 12 MA flow through 0.1 m^2.
    current_density = superconductor_current_density(12.0e6, 0.8, 1.6, 0.25)

    assert_allclose(current_density, 1.2e8, rtol=1e-14)


def test_current_density_is_linear_in_the_coil_current() -> None:
    reference = superconductor_current_density(12.0e6, 0.8, 1.2, 0.2)

    assert_allclose(
        superconductor_current_density(-36.0e6, 0.8, 1.2, 0.2), -3.0 * reference, rtol=1e-14
    )


@pytest.mark.parametrize("jacobian", [jax.jacfwd, jax.jacrev])
def test_current_density_at_a_ratio_of_zero_keeps_its_slope_with_respect_to_the_ratio(
    jacobian: JacobianMode,
) -> None:
    # J = I r / (w^2 f) is linear in the ratio r. At r = 0 its derivative with respect to
    # the ratio is I / (w^2 f) = 12e6 / (0.64 * 0.25) = 7.5e7 A/m^2, and those with
    # respect to the current, the width and the fraction, which hold the factor r, are
    # zero.
    derivatives = jacobian(superconductor_current_density, (0, 1, 2, 3))(
        jnp.asarray(12.0e6), jnp.asarray(0.8), jnp.asarray(0.0), jnp.asarray(0.25)
    )

    assert_allclose(derivatives[2], 7.5e7, rtol=1e-14)
    assert_allclose(np.asarray(derivatives)[[0, 1, 3]], 0.0, atol=0.0)


def test_critical_current_of_the_iter_strand_at_its_test_point() -> None:
    # Bottura and Bordini, IEEE Trans. Appl. Supercond. 19, 1521 (2009), Eqs. (2), (3),
    # (5) and (6), with the parameters of Kovari et al. (2016), Table 1, evaluated by
    # hand at 12 T, 4.2 K and an intrinsic strain of -0.25%:
    #   eps_sh = 4 * 0.00256 / sqrt(44**2 - 4**2) = 2.33695e-4
    #   s      = 1 + (44 (sqrt(eps_sh**2 + 0.00256**2)
    #                     - sqrt((-0.0025 - eps_sh)**2 + 0.00256**2)) + 4 * 0.0025)
    #                / (1 - 44 * 0.00256) = 0.953028
    #   t      = 4.2 / (16.06 * s**(1/3)) = 0.265747
    #   B_c2   = 32.97 * s * (1 - t**1.52) = 27.2294 T,  b = 12 / B_c2 = 0.440701
    #   I_c    = (16500 / 12) s (1 - t**1.52) (1 - t**2) b**0.63 (1 - b)**2.1 = 185.90 A
    critical_current_density = nb3sn_critical_current_density(12.0, 4.2, -0.0025)

    assert_allclose(critical_current_density * STRAND_SUPERCONDUCTOR_AREA, 185.899, rtol=1e-5)
    assert_allclose(critical_current_density, 7.04e8, rtol=1e-3)


def test_critical_current_without_strain_follows_the_field_and_temperature_factors() -> None:
    # At zero intrinsic strain s = 1, so with t = T / 16.06 and b = B / (32.97 (1 -
    # t**1.52)) the strand current is (16500 / B) (1 - t**1.52) (1 - t**2) b**0.63
    # (1 - b)**2.1 (Bottura and Bordini, Eq. (2)).
    field_strength, temperature = 9.0, 6.5
    reduced_temperature = temperature / CRITICAL_TEMPERATURE
    temperature_factor = 1.0 - reduced_temperature**1.52
    reduced_field = field_strength / (UPPER_CRITICAL_FIELD * temperature_factor)
    expected_current = (
        16500.0
        / field_strength
        * temperature_factor
        * (1.0 - reduced_temperature**2)
        * reduced_field**0.63
        * (1.0 - reduced_field) ** 2.1
    )

    critical_current_density = nb3sn_critical_current_density(field_strength, temperature, 0.0)

    assert_allclose(
        critical_current_density * STRAND_SUPERCONDUCTOR_AREA, expected_current, rtol=1e-13
    )


def test_pinning_force_peaks_at_the_reduced_field_set_by_its_exponents() -> None:
    # The pinning force J_c B goes as b**p (1 - b)**q, which is largest at
    # b = p / (p + q) = 0.63 / 2.73. At 4.2 K without strain the upper critical field
    # is 32.97 (1 - (4.2 / 16.06)**1.52) T.
    upper_critical_field = UPPER_CRITICAL_FIELD * (1.0 - (4.2 / CRITICAL_TEMPERATURE) ** 1.52)
    field_of_peak = upper_critical_field * 0.63 / 2.73

    def pinning_force(field_strength: jax.Array) -> jax.Array:
        return nb3sn_critical_current_density(field_strength, 4.2, 0.0) * field_strength

    slope = jax.grad(pinning_force)(jnp.asarray(field_of_peak))
    slope_scale = float(pinning_force(jnp.asarray(field_of_peak))) / field_of_peak

    assert_allclose(slope, 0.0, atol=1e-12 * slope_scale)
    assert float(jax.grad(pinning_force)(jnp.asarray(0.9 * field_of_peak))) > 0.0
    assert float(jax.grad(pinning_force)(jnp.asarray(1.1 * field_of_peak))) < 0.0


def test_strain_of_either_sign_lowers_the_critical_current() -> None:
    # The strain function has its maximum, 1, at zero intrinsic strain (Bottura and
    # Bordini, Eqs. (5) and (6)). Its term -C_a2 eps, with C_a2 = 4 > 0, makes tension
    # lower it faster than the same compression.
    def critical_current_density(strain: jax.Array) -> jax.Array:
        return nb3sn_critical_current_density(12.0, 4.2, strain)

    unstrained = float(critical_current_density(jnp.asarray(0.0)))
    compressed = float(critical_current_density(jnp.asarray(-0.003)))
    stretched = float(critical_current_density(jnp.asarray(0.003)))

    assert_allclose(jax.grad(critical_current_density)(jnp.asarray(0.0)), 0.0, atol=1e-3)
    assert stretched < compressed < unstrained


def test_critical_current_vanishes_on_the_critical_surface() -> None:
    # Bottura and Bordini, Eq. (4): at a field B without strain the critical
    # temperature is 16.06 (1 - B / 32.97)**(1 / 1.52) K. Just below it some current
    # is carried, and at it or above it none.
    critical_temperature = CRITICAL_TEMPERATURE * (1.0 - 12.0 / UPPER_CRITICAL_FIELD) ** (
        1.0 / 1.52
    )

    assert float(nb3sn_critical_current_density(12.0, 0.999 * critical_temperature, 0.0)) > 0.0
    assert_allclose(
        nb3sn_critical_current_density(12.0, 1.001 * critical_temperature, 0.0), 0.0, atol=0.0
    )
    assert_allclose(nb3sn_critical_current_density(33.0, 4.2, 0.0), 0.0, atol=0.0)
    assert_allclose(nb3sn_critical_current_density(5.0, 17.0, 0.0), 0.0, atol=0.0)
    assert_allclose(nb3sn_critical_current_density(40.0, 20.0, 0.0), 0.0, atol=0.0)


def test_critical_current_at_one_reduced_field_falls_up_to_the_critical_temperature() -> None:
    # Eq. (2) of Bottura and Bordini without strain, as written out above: at one reduced
    # field b the field B = b 32.97 (1 - t**1.52) takes the factor 1 - t**1.52 out, and the
    # strand current is 16500 / (32.97 b) (1 - t**2) b**0.63 (1 - b)**2.1, up to t = 1.
    reduced_temperature = np.array([0.5, 0.9, 0.99, 0.999, 0.99999])
    reduced_field = 0.2
    field_strength = reduced_field * UPPER_CRITICAL_FIELD * (1.0 - reduced_temperature**1.52)
    expected_current = (
        16500.0
        / (UPPER_CRITICAL_FIELD * reduced_field)
        * (1.0 - reduced_temperature**2)
        * reduced_field**0.63
        * (1.0 - reduced_field) ** 2.1
    )

    critical_current_density = nb3sn_critical_current_density(
        field_strength, CRITICAL_TEMPERATURE * reduced_temperature, 0.0
    )

    assert_allclose(
        critical_current_density * STRAND_SUPERCONDUCTOR_AREA, expected_current, rtol=1e-9
    )


def test_critical_current_has_a_zero_gradient_beyond_the_critical_surface() -> None:
    gradient = jax.grad(nb3sn_critical_current_density, argnums=(0, 1, 2))(
        jnp.asarray(35.0), jnp.asarray(4.2), jnp.asarray(-0.002)
    )

    assert_allclose(np.asarray(gradient), 0.0, atol=0.0)


def test_critical_currents_of_a_warm_conductor_have_a_zero_gradient_in_a_weak_field() -> None:
    # 20 K and 95 K are above the critical temperatures, 16.06 K and 90 K, at any field.
    weak_fields = jnp.asarray([1.0e-6, 0.05, 0.3, 0.5, 0.7, 0.95])

    nb3sn_gradient = jax.jit(
        jax.vmap(jax.grad(nb3sn_critical_current_density, argnums=(0, 1, 2)), (0, None, None))
    )(weak_fields, 20.0, 0.0)
    rebco_gradient = jax.jit(
        jax.vmap(jax.grad(rebco_critical_current_density, argnums=(0, 1)), (0, None))
    )(weak_fields, 95.0)

    assert_allclose(np.asarray(nb3sn_gradient), 0.0, atol=0.0)
    assert_allclose(np.asarray(rebco_gradient), 0.0, atol=0.0)


@pytest.mark.parametrize("jacobian", [jax.jacfwd, jax.jacrev])
def test_critical_currents_of_a_warm_conductor_have_a_zero_gradient_without_a_field(
    jacobian: JacobianMode,
) -> None:
    # Above the critical temperatures, 16.06 K and 90 K, the critical current density is
    # zero at every field, zero included, so its slope with respect to each argument is
    # zero.
    nb3sn_gradient = jacobian(nb3sn_critical_current_density, (0, 1, 2))(
        jnp.asarray(0.0), jnp.asarray(20.0), jnp.asarray(0.0)
    )
    rebco_gradient = jacobian(rebco_critical_current_density, (0, 1))(
        jnp.asarray(0.0), jnp.asarray(95.0)
    )

    assert_allclose(np.asarray(nb3sn_gradient), 0.0, atol=0.0)
    assert_allclose(np.asarray(rebco_gradient), 0.0, atol=0.0)


@pytest.mark.parametrize("jacobian", [jax.jacfwd, jax.jacrev])
def test_critical_current_at_zero_temperature_has_the_slopes_of_the_fit(
    jacobian: JacobianMode,
) -> None:
    # At zero temperature and without strain Eq. (2) of Bottura and Bordini is
    # I_c = C / B b**p (1 - b)**q with b = B / 32.97 T. Its derivative with respect to the
    # field is I_c ((p - 1) / B - q / (32.97 T - B)). The temperature enters as t**1.52
    # and t**2, whose slopes from the positive side are zero at t = 0.
    strand_current = (
        16500.0
        / 12.0
        * (12.0 / UPPER_CRITICAL_FIELD) ** 0.63
        * (1.0 - 12.0 / UPPER_CRITICAL_FIELD) ** 2.1
    )
    field_slope = strand_current * (-0.37 / 12.0 - 2.1 / (UPPER_CRITICAL_FIELD - 12.0))

    gradient = jacobian(nb3sn_critical_current_density, (0, 1))(
        jnp.asarray(12.0), jnp.asarray(0.0), 0.0
    )

    assert_allclose(gradient[0] * STRAND_SUPERCONDUCTOR_AREA, field_slope, rtol=1e-13)
    assert_allclose(gradient[1], 0.0, atol=0.0)


def test_critical_current_outside_the_domain_of_the_fit() -> None:
    # The fit diverges at zero field as B**(0.63 - 1). A negative field or temperature
    # has no meaning.
    assert np.isposinf(float(nb3sn_critical_current_density(0.0, 4.2, 0.0)))
    assert np.isnan(float(nb3sn_critical_current_density(-1.0, 4.2, 0.0)))
    assert np.isnan(float(nb3sn_critical_current_density(12.0, -1.0, 0.0)))


@pytest.mark.parametrize("field_strength", [1.0e-30, 1.0e30])
def test_critical_current_at_extreme_fields_is_finite(field_strength: float) -> None:
    critical_current_density = float(nb3sn_critical_current_density(field_strength, 4.2, 0.0))

    assert np.isfinite(critical_current_density)
    assert critical_current_density >= 0.0


def test_inductance_at_the_reference_point_is_the_reference_inductance() -> None:
    inductance = coil_set_inductance(22.0, 4.7, 0.8, 1.2, 22.0, 4.7, 0.8, 1.2, 1.6e-3, -0.2)

    assert_allclose(inductance, 1.6e-3, rtol=1e-14)


def test_inductance_follows_that_of_an_ideal_toroid() -> None:
    # Lion et al., Nucl. Fusion 61, 126021 (2021), Eq. (51), which rests on an ideal
    # toroid. A toroid of N turns, each of minor radius a at the major radius R, holds
    # the field mu_0 N I / (2 pi R) by Ampere's law, so the flux through one turn is
    # that field times pi a^2 and the inductance is N times that flux over the current,
    # mu_0 N^2 a^2 / (2 R). The reference is a toroid of 50 turns with a = 4.7 m and
    # R = 22 m. Scaled to a = 3 m and R = 15 m it must be the toroid of that size.
    reference = MU_0 * 50.0**2 * 4.7**2 / (2.0 * 22.0)

    inductance = coil_set_inductance(15.0, 3.0, 0.5, 2.0, 22.0, 4.7, 0.8, 1.2, reference, 0.0)

    assert_allclose(inductance, MU_0 * 50.0**2 * 3.0**2 / (2.0 * 15.0), rtol=1e-14)


def test_inductance_of_a_coil_set_enlarged_as_a_whole_grows_as_its_size() -> None:
    # An inductance is mu_0 times a length. With every length doubled, the winding pack
    # included, it doubles: 1.6 mH times 2^2 for the minor radius, over 2 for the major
    # radius, is 3.2 mH. The square of the minor radius alone quadruples it, and the major
    # radius alone halves it, with a winding pack that does not count.
    def inductance(major_radius: float, minor_radius: float, width: float, slope: float) -> Array:
        return coil_set_inductance(
            major_radius, minor_radius, width, 1.2, 22.0, 4.7, 0.8, 1.2, 1.6e-3, slope
        )

    assert_allclose(inductance(44.0, 9.4, 1.6, -0.2), 3.2e-3, rtol=1e-14)
    assert_allclose(inductance(22.0, 9.4, 0.8, 0.0), 6.4e-3, rtol=1e-14)
    assert_allclose(inductance(44.0, 4.7, 0.8, 0.0), 0.8e-3, rtol=1e-14)


def geometric_mean_distance(width: float, ratio: float) -> float:
    """Geometric mean distance of a rectangle from itself, in the units of its width.

    ``sqrt(delta a b)`` with ``delta`` of Eqs. (12) and (13) of arXiv:2310.12087 as they are
    printed, for the sides ``a`` and ``b = a / ratio``. It is 0.44705 of the side of a
    square (Maxwell, Treatise, Art. 692).
    """
    a, b = width, width / ratio
    k = (
        4.0 * b / (3.0 * a) * np.arctan(a / b)
        + 4.0 * a / (3.0 * b) * np.arctan(b / a)
        + b**2 / (6.0 * a**2) * np.log(b / a)
        + a**2 / (6.0 * b**2) * np.log(a / b)
        - (a**4 - 6.0 * a**2 * b**2 + b**4) / (6.0 * a**2 * b**2) * np.log(a / b + b / a)
    )
    return float(np.sqrt(np.exp(-25.0 / 6.0 + k) * a * b))


def test_geometric_mean_distance_of_the_tests_is_that_of_maxwell_for_a_square() -> None:
    assert_allclose(geometric_mean_distance(2.0, 1.0), 2.0 * 0.44705, rtol=1e-5)


# Winding packs other than the reference one of 0.8 m and a ratio of 1.2: narrower, wider,
# and of another ratio either way.
OTHER_WINDING_PACKS = [(0.4, 1.2), (1.1, 1.2), (0.8, 0.5), (0.6, 3.0)]


@pytest.mark.parametrize(("width", "ratio"), OTHER_WINDING_PACKS)
def test_inductance_of_circular_coils_follows_their_winding_pack(
    width: float, ratio: float
) -> None:
    # The self-inductance of a circle of radius a with a thin rectangular conductor is
    # mu_0 a (ln(8 a / D) - 2), with D the geometric mean distance of the rectangle (Eq.
    # (92) of arXiv:2310.12087). Fifty coils of 4.7 m whose mutual inductances add 1.2 mH
    # therefore change by -50 mu_0 a ln(D / D_ref) and by nothing else.
    radius = 4.7

    def whole(pack_width: float, pack_ratio: float) -> float:
        distance = geometric_mean_distance(pack_width, pack_ratio)
        return float(1.2e-3 + 50.0 * MU_0 * radius * (np.log(8.0 * radius / distance) - 2.0))

    reference = whole(0.8, 1.2)
    slope = -50.0 * MU_0 * radius / reference

    inductance = coil_set_inductance(
        22.0, radius, width, ratio, 22.0, radius, 0.8, 1.2, reference, slope
    )
    assert_allclose(inductance, whole(width, ratio), rtol=1e-12)


def test_stored_energy_is_half_the_inductance_times_the_squared_coil_current() -> None:
    # W = L I^2 / 2: with 1.6 mH and 12.5 MA, 0.5 * 1.6e-3 * 1.5625e14 = 1.25e11 J.
    # A missing half or a current that is not squared would fail.
    assert_allclose(stored_magnetic_energy(12.5e6, 1.6e-3), 1.25e11, rtol=1e-14)


def test_stored_energy_is_quadratic_in_the_coil_current() -> None:
    reference = stored_magnetic_energy(12.5e6, 1.6e-3)

    assert_allclose(stored_magnetic_energy(-37.5e6, 1.6e-3), 9.0 * reference, rtol=1e-14)
    assert_allclose(stored_magnetic_energy(0.0, 1.6e-3), 0.0, atol=0.0)


def test_force_per_length_at_the_reference_point_is_the_reference_force() -> None:
    force = peak_force_per_length(13.0e6, 22.0, 0.8, 1.2, 13.0e6, 22.0, 0.8, 1.2, 6.0e7, -0.06)

    assert_allclose(force, 6.0e7, rtol=1e-14)


def test_force_per_length_of_a_device_enlarged_as_a_whole() -> None:
    # A force per length is a current times a field, and the field of a coil set of fixed
    # shape is the current over its size (Lion et al., Nucl. Fusion 61, 126021 (2021), Eq.
    # (36)). With half the current in a device 1.6 times as large, winding pack included:
    # 6.0e7 * 0.25 / 1.6 = 9.375e6 N/m, whatever the slope. A ratio upside down would fail.
    force = peak_force_per_length(
        6.5e6, 1.6 * 22.0, 1.6 * 0.8, 1.2, 13.0e6, 22.0, 0.8, 1.2, 6.0e7, -0.06
    )

    assert_allclose(force, 9.375e6, rtol=1e-14)


def test_force_per_length_is_quadratic_in_the_current() -> None:
    arguments = (22.0, 0.5, 1.4, 13.0e6, 22.2, 0.8, 1.2, 6.0e7, -0.06)
    reference = peak_force_per_length(10.0e6, *arguments)

    # It is the same for either direction of the current.
    assert_allclose(peak_force_per_length(-30.0e6, *arguments), 9.0 * reference, rtol=1e-14)
    assert_allclose(peak_force_per_length(0.0, *arguments), 0.0, atol=0.0)


@pytest.mark.parametrize(("width", "ratio"), OTHER_WINDING_PACKS)
def test_force_per_length_on_a_circular_coil_follows_its_winding_pack(
    width: float, ratio: float
) -> None:
    # The hoop force on a circle of radius a with a thin rectangular conductor is
    # mu_0 I^2 / (4 pi a) (ln(8 a / D) - 1), with D the geometric mean distance of the
    # rectangle: Eqs. (14) and (23) of arXiv:2310.12087 on a circle. In a field of other
    # coils that adds 4.0e7 N/m along the radius it changes by -mu_0 I^2 ln(D / D_ref) /
    # (4 pi a) alone. A force that followed the peak field would change by its share of
    # 1 / w, several times as much.
    radius, current = 4.7, 13.0e6

    def whole(pack_width: float, pack_ratio: float) -> float:
        distance = geometric_mean_distance(pack_width, pack_ratio)
        hoop = MU_0 * current**2 / (4.0 * np.pi * radius) * (np.log(8.0 * radius / distance) - 1.0)
        return float(4.0e7 + hoop)

    reference = whole(0.8, 1.2)
    slope = -MU_0 * current**2 / (4.0 * np.pi * radius) / reference

    force = peak_force_per_length(
        current, 22.0, width, ratio, current, 22.0, 0.8, 1.2, reference, slope
    )
    assert_allclose(force, whole(width, ratio), rtol=1e-12)


def test_stress_is_the_force_density_times_the_radial_width() -> None:
    # Lion et al. (2021), Eqs. (41) and (45). A winding pack 0.5 m wide along the radius
    # and 0.4 m across has the area 0.2 m^2. With 3.75e7 N/m the force per volume is
    # 1.875e8 N/m^3, and times the radial width of 0.5 m it is 9.375e7 Pa: the force per
    # length over the 0.4 m of the side that bears it. Dividing by the radial width
    # instead would give 7.5e7 Pa and fail.
    assert_allclose(peak_winding_pack_stress(3.75e7, 0.5, 1.25), 9.375e7, rtol=1e-14)


def test_magnet_quantities_are_float64_jax_arrays_and_broadcast() -> None:
    currents = coil_current(np.array([5.0, 6.0]), 20.0, 13.0e6, 5.6, 22.0)
    peak_fields = peak_coil_field(
        currents, 50.0, 20.0, 0.8, 1.2, 22.0, 22.2, 4.7, 1.2, 0.03, 0.06, 1.0
    )
    current_densities = superconductor_current_density(currents, 0.8, 1.2, 0.2)
    critical_current_densities = nb3sn_critical_current_density(peak_fields, 4.5, -0.003)
    inductances = coil_set_inductance(
        np.array([20.0, 21.0]), 4.5, 0.7, 1.2, 22.0, 4.7, 0.8, 1.2, 1.6e-3, -0.2
    )
    energies = stored_magnetic_energy(currents, inductances)
    forces = peak_force_per_length(currents, 20.0, 0.7, 1.2, 13.0e6, 22.0, 0.8, 1.2, 6.0e7, -0.06)
    stresses = peak_winding_pack_stress(forces, 0.8, 1.2)

    for quantity in (
        currents,
        peak_fields,
        current_densities,
        critical_current_densities,
        inductances,
        energies,
        forces,
        stresses,
    ):
        assert isinstance(quantity, jax.Array)
        assert quantity.dtype == jnp.float64
        assert quantity.shape == (2,)


# The fit of the critical surface of a tape of REBCO: P. V. Gade, "Conceptual design of
# high temperature superconducting toroidal field coils for future fusion power plants",
# dissertation, Karlsruhe Institute of Technology (2019), DOI 10.5445/IR/1000098163,
# Eq. (5.18) and Table 5.2.
REBCO_SCALING_CONSTANT = 1.82962e8
REBCO_IRREVERSIBILITY_FIELD = 132.5
REBCO_CRITICAL_TEMPERATURE = 90.0
REBCO_LOW_FIELD_EXPONENT = 0.5875
REBCO_HIGH_FIELD_EXPONENT = 1.7
REBCO_TEMPERATURE_EXPONENT = 1.54121
REBCO_FIELD_EXPONENT = 1.96679

FloatArray = NDArray[np.float64]


def rebco_irreversibility_field(conductor_temperature: FloatArray | float) -> FloatArray:
    """Field at which the fit vanishes, in T: the second line of Eq. (5.18)."""
    field: FloatArray = np.asarray(
        REBCO_IRREVERSIBILITY_FIELD
        * (1.0 - np.asarray(conductor_temperature) / REBCO_CRITICAL_TEMPERATURE)
        ** REBCO_TEMPERATURE_EXPONENT
    )
    return field


def rebco_fit(
    peak_coil_field: FloatArray | float, conductor_temperature: FloatArray | float
) -> FloatArray:
    """Eq. (5.18) as the thesis prints it, in A/m^2, inside the critical surface."""
    irreversibility_field = rebco_irreversibility_field(conductor_temperature)
    reduced_field = np.asarray(peak_coil_field) / irreversibility_field
    critical_current_density: FloatArray = np.asarray(
        REBCO_SCALING_CONSTANT
        / np.asarray(peak_coil_field)
        * irreversibility_field**REBCO_FIELD_EXPONENT
        * reduced_field**REBCO_LOW_FIELD_EXPONENT
        * (1.0 - reduced_field) ** REBCO_HIGH_FIELD_EXPONENT
    )
    return critical_current_density


def rebco_critical_temperature(peak_coil_field: float) -> float:
    """Temperature at which the fit vanishes at a field, in K: Eq. (5.18) inverted."""
    return float(
        REBCO_CRITICAL_TEMPERATURE
        * (
            1.0
            - (peak_coil_field / REBCO_IRREVERSIBILITY_FIELD) ** (1.0 / REBCO_TEMPERATURE_EXPONENT)
        )
    )


def rebco_grid() -> tuple[FloatArray, FloatArray]:
    """Fields and temperatures inside the critical surface, up to 15 T and 72 K.

    The grid spans 0.05 to 15 T and 4.2 to 72 K, less the points at which the tape is no
    longer superconducting. PROCESS gives the fit those temperatures, with fields up to
    15 T below 65 K and up to 11.5 T from 65 K on, where the grid goes beyond that range.
    """
    peak_coil_field, conductor_temperature = np.meshgrid(
        np.linspace(0.05, 15.0, 60), np.linspace(4.2, 72.0, 70)
    )
    is_superconducting = peak_coil_field < 0.999 * rebco_irreversibility_field(
        conductor_temperature
    )
    return peak_coil_field[is_superconducting], conductor_temperature[is_superconducting]


def test_rebco_critical_current_at_the_operating_point_of_the_thesis() -> None:
    # Eq. (5.18) with the constants of Table 5.2, evaluated by hand at 13.27 T and 4.5 K:
    #   B_irr = 132.5 (1 - 4.5 / 90)**1.54121 = 122.4287 T,  b = 13.27 / B_irr = 0.1083896
    #   B_irr**1.96679 = 12776.97,  b**0.5875 = 0.2710536,  (1 - b)**1.7 = 0.8228065
    #   J_c = (1.82962e8 / 13.27) * 12776.97 * 0.2710536 * 0.8228065 = 3.92890e10 A/m^2
    assert_allclose(rebco_critical_current_density(13.27, 4.5), 3.92890e10, rtol=1e-6)


def test_rebco_critical_current_is_the_fit_of_the_thesis() -> None:
    peak_coil_field, conductor_temperature = rebco_grid()

    assert peak_coil_field.size > 3000
    assert_allclose(
        rebco_critical_current_density(peak_coil_field, conductor_temperature),
        rebco_fit(peak_coil_field, conductor_temperature),
        rtol=1e-11,
    )


def test_rebco_pinning_force_peaks_at_the_reduced_field_set_by_its_exponents() -> None:
    # The pinning force J_c B goes as b**p (1 - b)**q at a given temperature, which is
    # largest at b = p / (p + q) = 0.5875 / 2.2875.
    irreversibility_field = float(rebco_irreversibility_field(20.0))
    peak_reduced_field = REBCO_LOW_FIELD_EXPONENT / (
        REBCO_LOW_FIELD_EXPONENT + REBCO_HIGH_FIELD_EXPONENT
    )

    def pinning_force(reduced_field: float) -> float:
        field_strength = reduced_field * irreversibility_field
        return float(rebco_critical_current_density(field_strength, 20.0)) * field_strength

    assert pinning_force(peak_reduced_field) > pinning_force(0.98 * peak_reduced_field)
    assert pinning_force(peak_reduced_field) > pinning_force(1.02 * peak_reduced_field)
    slope = jax.grad(lambda field: rebco_critical_current_density(field, 20.0) * field)(
        jnp.asarray(peak_reduced_field * irreversibility_field)
    )
    assert_allclose(slope, 0.0, atol=1e-10 * pinning_force(peak_reduced_field))


def test_rebco_critical_current_at_one_reduced_field_follows_the_field_of_the_fit() -> None:
    # At the same reduced field b, Eq. (5.18) is A B_irr**(beta - 1) b**(p - 1)
    # (1 - b)**q, so between two temperatures it changes as B_irr**(beta - 1). A fit
    # with beta = 1, as for a pinning force that follows the field alone, would fail.
    cold_field = float(rebco_irreversibility_field(4.2))
    warm_field = float(rebco_irreversibility_field(50.0))
    cold = rebco_critical_current_density(0.2 * cold_field, 4.2)
    warm = rebco_critical_current_density(0.2 * warm_field, 50.0)

    assert_allclose(
        cold / warm, (cold_field / warm_field) ** (REBCO_FIELD_EXPONENT - 1.0), rtol=1e-12
    )


def test_rebco_critical_current_is_the_fit_up_to_the_critical_temperature() -> None:
    # Within a kelvin of 90 K the tape still carries a current in a weak field. The fields
    # here are 0.2 of the one at which the fit vanishes, which is 0.11 T at 89.1 K.
    conductor_temperature = np.array([85.0, 89.0, 89.2, 89.9, 89.999])
    peak_coil_field = 0.2 * rebco_irreversibility_field(conductor_temperature)

    assert_allclose(
        rebco_critical_current_density(peak_coil_field, conductor_temperature),
        rebco_fit(peak_coil_field, conductor_temperature),
        rtol=1e-9,
    )


def test_rebco_critical_current_vanishes_on_the_critical_surface() -> None:
    # Eq. (5.18): at the field B the fit vanishes at 90 (1 - (B / 132.5)**(1 / 1.54121))
    # K, which is 71.06 K at 12 T. Just below it some current is carried, and at it or
    # above it none.
    critical_temperature = rebco_critical_temperature(12.0)

    assert_allclose(critical_temperature, 71.06, rtol=1e-4)
    assert float(rebco_critical_current_density(12.0, 0.999 * critical_temperature)) > 0.0
    assert_allclose(
        rebco_critical_current_density(12.0, 1.001 * critical_temperature), 0.0, atol=0.0
    )
    assert_allclose(rebco_critical_current_density(140.0, 4.2), 0.0, atol=0.0)
    assert_allclose(rebco_critical_current_density(5.0, 90.0), 0.0, atol=0.0)
    assert_allclose(rebco_critical_current_density(5.0, 95.0), 0.0, atol=0.0)


@pytest.mark.parametrize(("peak_coil_field", "conductor_temperature"), [(140.0, 4.2), (5.0, 95.0)])
def test_rebco_critical_current_has_a_zero_gradient_beyond_the_critical_surface(
    peak_coil_field: float, conductor_temperature: float
) -> None:
    gradient = jax.grad(rebco_critical_current_density, argnums=(0, 1))(
        jnp.asarray(peak_coil_field), jnp.asarray(conductor_temperature)
    )

    assert_allclose(np.asarray(gradient), 0.0, atol=0.0)


def test_rebco_critical_current_falls_with_the_field_and_the_temperature() -> None:
    peak_coil_field, conductor_temperature = rebco_grid()
    field_slope, temperature_slope = jax.vmap(
        jax.grad(rebco_critical_current_density, argnums=(0, 1))
    )(jnp.asarray(peak_coil_field), jnp.asarray(conductor_temperature))

    assert np.all(np.asarray(field_slope) < 0.0)
    assert np.all(np.asarray(temperature_slope) < 0.0)


def test_rebco_critical_current_outside_the_domain_of_the_fit() -> None:
    # The fit diverges at zero field as B**(0.5875 - 1). A negative field has no
    # meaning. A negative temperature continues the fit.
    assert np.isposinf(float(rebco_critical_current_density(0.0, 4.2)))
    assert np.isnan(float(rebco_critical_current_density(-1.0, 4.2)))
    assert_allclose(rebco_critical_current_density(5.0, -10.0), rebco_fit(5.0, -10.0), rtol=1e-12)


@pytest.mark.parametrize("field_strength", [1.0e-30, 1.0e30])
def test_rebco_critical_current_at_extreme_fields_is_finite(field_strength: float) -> None:
    critical_current_density = float(rebco_critical_current_density(field_strength, 4.2))

    assert np.isfinite(critical_current_density)
    assert critical_current_density >= 0.0


# PROCESS at the commit of section 1 of docs/validation.md: `jcrit_rebco` of
# process/models/superconductors.py with 90 K and 132.5 T. The values are copied from
# the output of validation/process_rebco.py, the script of section 8.2, where the
# tolerance was fixed before the script was run. Each row is the temperature in K, the
# field in T and the critical current density in A/m^2.
PROCESS_REBCO: FloatArray = np.array(
    [
        [4.2, 0.5, 184739969501.28757],
        [4.2, 5.0, 67057895779.63054],
        [4.2, 15.0, 36670031740.181435],
        [20.0, 5.0, 42359034260.49186],
        [20.0, 15.0, 21760436532.31571],
        [50.0, 10.0, 6348512466.717993],
        [65.0, 5.0, 3051494706.909802],
        [72.0, 10.0, 37912843.044364914],
    ]
)


def test_rebco_critical_current_matches_process() -> None:
    critical_current_density = rebco_critical_current_density(
        PROCESS_REBCO[:, 1], PROCESS_REBCO[:, 0]
    )

    assert_allclose(critical_current_density, PROCESS_REBCO[:, 2], rtol=1e-12)


# Section 8.5 of docs/validation.md: the points above 20 T of slide 5 of Y. Y. Xie et al.,
# MT-21, Hefei (October 2009), scaled to the measurements of the thesis of the fit, as
# validation/audits/rebco_gade_checks/xie_series.py prints them. Each row is the field in T
# and the critical current density in A/m^2.
XIE_AT_4_KELVIN: FloatArray = np.array(
    [
        [21.99, 2.727e10],
        [23.99, 2.602e10],
        [24.99, 2.495e10],
        [26.01, 2.418e10],
        [28.00, 2.307e10],
        [30.00, 2.201e10],
        [31.00, 2.143e10],
    ]
)
XIE_AT_50_KELVIN: FloatArray = np.array(
    [
        [21.99, 1.511e9],
        [23.99, 1.082e9],
        [26.01, 7.504e8],
        [28.00, 5.066e8],
        [30.00, 3.424e8],
        [32.00, 1.997e8],
        [33.00, 1.414e8],
    ]
)


def test_rebco_critical_current_follows_the_slide_at_4_kelvin_up_to_31_tesla() -> None:
    # The tolerance, a factor of 1.16 either way, is the fit's own largest error inside
    # its measurements from 4.2 to 50 K. It was committed before the points were read.
    # The docstring says 4%, which is held here too, and was written after them.
    field, measured = XIE_AT_4_KELVIN.T
    quotient = np.asarray(rebco_critical_current_density(field, 4.2)) / measured
    assert np.all((quotient > 1.0 / 1.16) & (quotient < 1.16))
    assert_allclose(quotient, np.ones_like(quotient), rtol=0.04)


def test_rebco_critical_current_is_too_high_at_50_kelvin_above_20_tesla() -> None:
    # The comparison that section 8.5 records as not met. It is held here so that the
    # docstring stays true: 17% at 22 T and 45% at 33 T, and the margin that a tape at the
    # critical current of the slide does not have, between 0.7 K and 1.4 K.
    field, measured = XIE_AT_50_KELVIN.T
    quotient = np.asarray(rebco_critical_current_density(field, 50.0)) / measured
    assert_allclose(quotient[[0, -1]], [1.17, 1.45], atol=5e-3, rtol=0.0)
    assert np.all(quotient > 1.16)
    margin = np.asarray(rebco_temperature_margin(field, 50.0, measured))
    assert_allclose([np.min(margin), np.max(margin)], [0.7, 1.4], atol=0.05, rtol=0.0)


# Section 8.5 of docs/validation.md: the points above 20 T of the undoped tape in a field
# perpendicular to it, at 4.2 K, of page 7 of D. W. Hazelton, MT-22, Marseille (September
# 2011), as validation/audits/rebco_gade_checks/hazelton_series.py prints them. Each row is the
# field in T and the critical current of 4 mm of width in A.
HAZELTON_AT_4_KELVIN: FloatArray = np.array(
    [[20.97, 104.8], [22.96, 99.0], [24.89, 94.1], [26.96, 92.8], [28.94, 88.9], [30.90, 86.2]]
)


@pytest.mark.parametrize(
    ("layer_thickness", "is_within", "quotient_range", "margin_range"),
    [
        (1.0e-6, [True] * 6, (0.96, 1.11), (-1.1, 3.2)),
        (1.1e-6, [False] * 3 + [True] * 3, (1.06, 1.22), (1.6, 6.0)),
    ],
)
def test_rebco_fit_against_a_second_slide_depends_on_the_thickness_of_the_layer(
    layer_thickness: float,
    is_within: list[bool],
    quotient_range: tuple[float, float],
    margin_range: tuple[float, float],
) -> None:
    # The tolerance, a factor of 1.16 either way, and the two thicknesses, which the slides of
    # the maker print for other pieces of its wire, were committed before the points were
    # read. The ranges are those of the two docstrings and of section 8.5, and were written
    # after them.
    field, current = HAZELTON_AT_4_KELVIN.T
    measured = current / (4.0e-3 * layer_thickness)
    quotient = np.asarray(rebco_critical_current_density(field, 4.2)) / measured
    margin = np.asarray(rebco_temperature_margin(field, 4.2, measured))

    assert list((quotient > 1.0 / 1.16) & (quotient < 1.16)) == is_within
    assert_allclose([np.min(quotient), np.max(quotient)], quotient_range, atol=5e-3, rtol=0.0)
    assert_allclose([np.min(margin), np.max(margin)], margin_range, atol=0.05, rtol=0.0)


def test_rebco_temperature_margin_inverts_the_fit_over_its_range() -> None:
    # The margin is the rise of the temperature that brings the tape to its critical
    # current. Each point of the grid is taken as the temperature at which that happens:
    # with the critical current density of the fit there, the margin from 4.2 K must
    # lead back to it.
    peak_coil_field, current_sharing_temperature = rebco_grid()
    current_density = rebco_fit(peak_coil_field, current_sharing_temperature)
    margin = rebco_temperature_margin(peak_coil_field, 4.2, current_density)

    assert_allclose(4.2 + np.asarray(margin), current_sharing_temperature, rtol=1e-11)


def test_rebco_newton_iteration_has_steps_to_spare_over_the_range_of_the_fit() -> None:
    # The margin solves x**(p - beta) (1 - x)**q = J B**(1 - beta) / A for the reduced
    # field x by a fixed number of Newton steps. Over the grid of `rebco_grid` half of
    # them reach the same root.
    peak_coil_field, current_sharing_temperature = rebco_grid()
    log_ratio = jnp.asarray(
        np.log(rebco_fit(peak_coil_field, current_sharing_temperature))
        + (1.0 - REBCO_FIELD_EXPONENT) * np.log(peak_coil_field)
        - np.log(REBCO_SCALING_CONSTANT)
    )
    root = np.asarray(_rebco_newton_logit(log_ratio, _REBCO_NEWTON_STEPS))
    reduced_field = 1.0 / (1.0 + np.exp(-root))

    assert _REBCO_NEWTON_STEPS >= 8
    assert_allclose(
        _rebco_newton_logit(log_ratio, _REBCO_NEWTON_STEPS // 2), root, rtol=1e-12, atol=1e-12
    )
    assert_allclose(
        reduced_field,
        peak_coil_field / rebco_irreversibility_field(current_sharing_temperature),
        rtol=1e-11,
    )


def test_rebco_temperature_margin_is_zero_at_the_critical_current_and_negative_beyond() -> None:
    critical_current_density = float(rebco_fit(12.0, 20.0))

    assert_allclose(rebco_temperature_margin(12.0, 20.0, critical_current_density), 0.0, atol=1e-10)
    assert float(rebco_temperature_margin(12.0, 20.0, 0.5 * critical_current_density)) > 0.0
    assert float(rebco_temperature_margin(12.0, 20.0, 2.0 * critical_current_density)) < 0.0
    # A current density above the fit at zero temperature is carried at no temperature:
    # the margin is then below minus the temperature.
    assert float(rebco_temperature_margin(12.0, 20.0, 2.0 * float(rebco_fit(12.0, 0.0)))) < -20.0


def test_rebco_temperature_margin_without_current_or_without_field() -> None:
    # With no current the tape carries its current up to the temperature at which the
    # fit vanishes at its field, and with no field up to the critical temperature, 90 K.
    without_current = rebco_critical_temperature(12.0) - 20.0

    assert_allclose(rebco_temperature_margin(12.0, 20.0, 0.0), without_current, rtol=1e-13)
    assert_allclose(rebco_temperature_margin(12.0, 20.0, 1.0e-30), without_current, rtol=1e-12)
    assert_allclose(rebco_temperature_margin(0.0, 20.0, 3.0e10), 70.0, rtol=1e-13)
    assert_allclose(rebco_temperature_margin(1.0e-30, 20.0, 3.0e10), 70.0, rtol=1e-6)
    assert_allclose(rebco_temperature_margin(0.0, 20.0, 0.0), 70.0, rtol=1e-13)


@pytest.mark.parametrize("jacobian", [jax.jacfwd, jax.jacrev])
def test_rebco_temperature_margin_without_current_or_without_field_has_finite_derivatives(
    jacobian: JacobianMode,
) -> None:
    # With no current the margin is T_c0 (1 - (B / B_irr0)**(1 / alpha)) - T, whose slope
    # with respect to the field is -T_c0 / (alpha B) (B / B_irr0)**(1 / alpha). That with
    # respect to the current density is infinite there, because the margin falls as
    # J**(1 / q) with 1 / q < 1, and is returned as zero. With no field the margin is
    # T_c0 - T at every current density, and its slope with respect to the field is
    # infinite, and returned as zero.
    field_slope = (
        -REBCO_CRITICAL_TEMPERATURE
        / (REBCO_TEMPERATURE_EXPONENT * 12.0)
        * (12.0 / REBCO_IRREVERSIBILITY_FIELD) ** (1.0 / REBCO_TEMPERATURE_EXPONENT)
    )

    without_current = jacobian(rebco_temperature_margin, (0, 1, 2))(
        jnp.asarray(12.0), jnp.asarray(20.0), jnp.asarray(0.0)
    )
    without_field = jacobian(rebco_temperature_margin, (0, 1, 2))(
        jnp.asarray(0.0), jnp.asarray(20.0), jnp.asarray(3.0e10)
    )

    assert_allclose(without_current[0], field_slope, rtol=1e-13)
    assert_allclose(without_current[1], -1.0, rtol=1e-14)
    assert_allclose(without_current[2], 0.0, atol=0.0)
    assert_allclose(without_field[0], 0.0, atol=0.0)
    assert_allclose(without_field[1], -1.0, rtol=1e-14)
    assert_allclose(without_field[2], 0.0, atol=0.0)


def test_rebco_temperature_margin_of_a_current_or_field_that_is_negative_is_nan() -> None:
    assert np.isnan(float(rebco_temperature_margin(-12.0, 20.0, 3.0e10)))
    assert np.isnan(float(rebco_temperature_margin(12.0, 20.0, -3.0e10)))


@pytest.mark.parametrize(
    ("peak_coil_field", "conductor_temperature", "current_density"),
    [(13.27, 4.5, 2.7e10), (5.0, 50.0, 1.0e10), (20.0, 20.0, 2.5e10), (2.0, 70.0, 1.0e9)],
)
def test_rebco_temperature_margin_has_the_derivatives_of_the_implicit_function(
    peak_coil_field: float, conductor_temperature: float, current_density: float
) -> None:
    # The margin M satisfies J_c(B, T + M) = J. Differentiating that identity gives
    # dM/dJ = 1 / (dJ_c/dT), dM/dB = -(dJ_c/dB) / (dJ_c/dT) and dM/dT = -1, with the
    # derivatives of the fit taken at the temperature T + M, and once more
    # d2M/dJ2 = -(d2J_c/dT2) / (dJ_c/dT)**3.
    arguments = (
        jnp.asarray(peak_coil_field),
        jnp.asarray(conductor_temperature),
        jnp.asarray(current_density),
    )
    margin = rebco_temperature_margin(*arguments)
    sharing_point = (arguments[0], arguments[1] + margin)
    field_slope, temperature_slope = jax.grad(rebco_critical_current_density, argnums=(0, 1))(
        *sharing_point
    )
    temperature_curvature = jax.grad(
        jax.grad(rebco_critical_current_density, argnums=1), argnums=1
    )(*sharing_point)
    gradient = jax.grad(rebco_temperature_margin, argnums=(0, 1, 2))(*arguments)

    assert_allclose(gradient[0], -field_slope / temperature_slope, rtol=1e-9)
    assert_allclose(gradient[1], -1.0, rtol=1e-14)
    assert_allclose(gradient[2], 1.0 / temperature_slope, rtol=1e-9)
    assert_allclose(
        jax.jacfwd(rebco_temperature_margin, argnums=2)(*arguments), gradient[2], rtol=1e-12
    )
    assert_allclose(
        jax.grad(jax.grad(rebco_temperature_margin, argnums=2), argnums=2)(*arguments),
        -temperature_curvature / temperature_slope**3,
        rtol=1e-8,
    )


def bracketed_sharing_temperature(
    peak_coil_field: float, current_density: float, critical_temperature: float
) -> float:
    """Temperature at which Eq. (5.18) has fallen to a current density, in K, by bisection.

    The critical temperature of the fit is an argument, so that the value that Table 5.2
    prints, 90 K, can be told from the one that Fig. 5.9 plots, 92 K.
    """

    def fit(conductor_temperature: float) -> float:
        irreversibility_field = REBCO_IRREVERSIBILITY_FIELD * (
            (1.0 - conductor_temperature / critical_temperature) ** REBCO_TEMPERATURE_EXPONENT
        )
        reduced_field = peak_coil_field / irreversibility_field
        return float(
            REBCO_SCALING_CONSTANT
            / peak_coil_field
            * irreversibility_field**REBCO_FIELD_EXPONENT
            * reduced_field**REBCO_LOW_FIELD_EXPONENT
            * (1.0 - reduced_field) ** REBCO_HIGH_FIELD_EXPONENT
        )

    # The fit falls with the temperature, from above the current density at the lower
    # end to zero where the field is that at which it vanishes.
    lower = -300.0
    upper = critical_temperature * (
        1.0 - (peak_coil_field / REBCO_IRREVERSIBILITY_FIELD) ** (1.0 / REBCO_TEMPERATURE_EXPONENT)
    )
    for _ in range(200):
        middle = 0.5 * (lower + upper)
        if fit(middle) > current_density:
            lower = middle
        else:
            upper = middle
    return lower


@pytest.mark.parametrize(
    ("peak_coil_field", "conductor_temperature", "current_density"),
    [
        (13.27, 4.5, 2.7e10),
        (0.3, 4.2, 1.0e9),
        (5.0, 50.0, 1.0e10),
        (24.9, 20.0, 1.0e10),
        (12.0, 20.0, 8.0e10),
        (2.0, 70.0, 1.0e7),
    ],
)
def test_rebco_temperature_margin_is_that_of_a_bracketed_root(
    peak_coil_field: float, conductor_temperature: float, current_density: float
) -> None:
    # The current sharing temperature found by bisection, with no Newton step and no
    # change of variable. The fifth case is above the critical current at any
    # temperature above zero, so its root is at a negative temperature.
    sharing_temperature = bracketed_sharing_temperature(
        peak_coil_field, current_density, REBCO_CRITICAL_TEMPERATURE
    )

    assert_allclose(
        rebco_temperature_margin(peak_coil_field, conductor_temperature, current_density),
        sharing_temperature - conductor_temperature,
        rtol=1e-10,
    )


def test_rebco_conductor_of_the_thesis() -> None:
    # Gade (2019), Tables 3.3 and 5.3: a conductor with 1.826e-6 m^2 of REBCO carries
    # 50 kA at 13.27 T and 4.5 K, at 0.7 of its critical current, with a current sharing
    # temperature of 16.4 K and a temperature margin of 11.9 K. The thesis estimates
    # these from its Figs. 3.8 and 3.9, and not from its fit, and its Table 3.2 gives
    # another area for the REBCO. The tolerance was set
    # after the result was known: section 8.3 of docs/validation.md. A current density
    # over the whole tape, and not over its layer of REBCO, would be out by the ratio of
    # the two, which is more than fifty.
    current_density = 50.0e3 / 1.826e-6

    assert_allclose(current_density / rebco_critical_current_density(13.27, 4.5), 0.7, rtol=5e-2)
    assert_allclose(rebco_temperature_margin(13.27, 4.5, current_density), 11.9, rtol=5e-2)


def test_margin_of_the_conductor_of_the_thesis_with_the_printed_critical_temperature() -> None:
    # Table 5.2 of the thesis prints a critical temperature of 90 K, which the function
    # has, as PROCESS has, and its Fig. 5.9 plots the fit of 92 K: section 8.3 of
    # docs/validation.md. For the conductor above, Eq. (5.18) solved by bisection gives a
    # current sharing temperature of 16.048 K with 90 K and of 16.405 K with 92 K, and so
    # margins of 11.548 K and 11.905 K from 4.5 K. The second pair is what the thesis
    # estimates from its Fig. 3.9, 16.4 K and 11.9 K. The thesis does not take them
    # from its fit, so that is an observation and no more.
    current_density = 50.0e3 / 1.826e-6
    printed = bracketed_sharing_temperature(13.27, current_density, REBCO_CRITICAL_TEMPERATURE)
    plotted = bracketed_sharing_temperature(13.27, current_density, 92.0)

    assert_allclose(printed, 16.048, rtol=1e-4)
    assert_allclose(plotted, 16.405, rtol=1e-4)
    assert_allclose(rebco_temperature_margin(13.27, 4.5, current_density), 11.548, rtol=1e-4)


@pytest.mark.parametrize("peak_coil_field", [1.0e-30, 1.0e30])
@pytest.mark.parametrize("current_density", [1.0e-30, 1.0e30])
def test_rebco_temperature_margin_at_extreme_values_is_finite(
    peak_coil_field: float, current_density: float
) -> None:
    assert np.isfinite(float(rebco_temperature_margin(peak_coil_field, 4.2, current_density)))


def test_rebco_quantities_are_float64_jax_arrays_broadcast_and_compile() -> None:
    peak_fields = np.array([5.0, 12.0])
    critical_current_densities = rebco_critical_current_density(peak_fields, 20)
    margins = rebco_temperature_margin(peak_fields, 20, 1.0e10)

    for quantity in (critical_current_densities, margins):
        assert isinstance(quantity, jax.Array)
        assert quantity.dtype == jnp.float64
        assert quantity.shape == (2,)
    assert rebco_critical_current_density(5, 20).dtype == jnp.float64
    assert rebco_temperature_margin(5, 20, 10_000_000_000).dtype == jnp.float64
    assert_allclose(
        jax.jit(rebco_temperature_margin)(peak_fields, 20.0, 1.0e10), margins, rtol=1e-13
    )
    assert_allclose(
        jax.vmap(jax.grad(rebco_temperature_margin, argnums=2), in_axes=(0, None, None))(
            jnp.asarray(peak_fields), 20.0, 1.0e10
        ),
        [
            jax.grad(rebco_temperature_margin, argnums=2)(field, 20.0, 1.0e10)
            for field in peak_fields
        ],
        rtol=1e-13,
    )
