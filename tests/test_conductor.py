"""Tests of the properties of the materials of a conductor: copper and helium.

The invariants CLAUDE.md lists for fields do not apply: these are properties of a
material at one temperature, with no divergence, no far-field limit and no coil
current. Their place is taken by the figures and tables of the sources, by the limits
that a law gives (the residual resistivity at zero temperature, the heat capacity of a
solid at room temperature, the ideal gas) and by the symmetry in the direction of the
field.

The source sheets are ``validation/audits/nist_monograph_177.md``,
``validation/audits/white_collocott_1984.md`` and ``validation/audits/nist_helium.md``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import copper_heat_capacity, copper_resistivity, helium_heat_capacity
from bforge.conductor import _helium_specific_heat

# NIST Monograph 177, Eq. (8-1), p. 8-4, as printed, in SI units.
RESISTIVITY_AT_273_K = 15.53e-9
P1, P2, P3, P4, P5, P6, P7 = 1.171e-17, 4.49, 3.841e10, 1.14, 50.0, 6.428, 0.4531

# White and Collocott give the heat capacity per mole of 63.54 g (their Eq. (1)), and
# Table 1.1 of NIST Monograph 177 the density of copper at 293 K, 8940 kg/m^3.
COPPER_MOLES_PER_VOLUME = 8940.0 / 63.54e-3
GAS_CONSTANT = 8.314462618

# NIST Technical Note 1334 (revised 1998), Appendix B, 0.600 MPa, p. 64: temperature in
# K, density in kg/m^3, enthalpy in J/g and specific heat at constant pressure in
# J/(g K), as printed.
HELIUM_ROWS = (
    (3.600, 148.8, 9.959, 2.779),
    (4.200, 143.1, 11.82, 3.415),
    (5.500, 124.0, 17.41, 5.529),
    (6.500, 95.65, 25.00, 10.32),
    (7.000, 76.99, 30.57, 11.37),
    (10.00, 34.24, 56.68, 6.980),
    (20.00, 14.45, 116.0, 5.526),
    (100.0, 2.863, 536.3, 5.201),
    (200.0, 1.438, 1056.0, 5.193),
    (300.0, 0.9602, 1575.0, 5.193),
)
# The other 25 rows of that page between 3.6 K and 300 K: temperature, density and specific
# heat at constant pressure, in the same units.
OTHER_HELIUM_ROWS = (
    (3.900, 146.1, 3.098),
    (4.500, 139.6, 3.757),
    (4.800, 135.7, 4.152),
    (5.000, 132.7, 4.464),
    (5.100, 131.2, 4.639),
    (5.300, 127.8, 5.040),
    (6.000, 112.2, 7.386),
    (8.000, 52.91, 9.249),
    (9.000, 41.12, 7.757),
    (12.00, 26.27, 6.253),
    (15.00, 19.91, 5.813),
    (25.00, 11.44, 5.401),
    (30.00, 9.491, 5.335),
    (40.00, 7.109, 5.269),
    (50.00, 5.693, 5.239),
    (60.00, 4.751, 5.223),
    (80.00, 3.572, 5.207),
    (120.0, 2.389, 5.197),
    (140.0, 2.050, 5.196),
    (160.0, 1.795, 5.194),
    (180.0, 1.597, 5.194),
    (220.0, 1.308, 5.193),
    (240.0, 1.199, 5.193),
    (260.0, 1.107, 5.193),
    (280.0, 1.029, 5.193),
)
HELIUM_PRESSURE = 0.6e6


def printed_ideal_resistivity(temperature: float) -> float:
    """Evaluate the ideal resistivity of Eq. (8-1) with the exponent ``P2 - P4``.

    Parameters
    ----------
    temperature : float
        Temperature of the copper, in K.

    Returns
    -------
    float
        The resistivity of copper without impurities, in ohm m.
    """
    return float(
        P1
        * temperature**P2
        / (1.0 + P1 * P3 * temperature ** (P2 - P4) * np.exp(-((P5 / temperature) ** P6)))
    )


def test_ideal_resistivity_at_273_kelvin_is_that_of_the_report() -> None:
    # NBSIR 84-3007, p. 12, gives 15.4 nohm m for the resistivity at 273 K of copper
    # without impurities, which a residual resistivity ratio of 1e9 stands for. With
    # the exponent P2 + 1.14 that both sources print, the equation gives 4e-5 nohm m.
    assert_allclose(copper_resistivity(273.0, 1.0e9, 0.0), 15.4e-9, rtol=5e-3)


@pytest.mark.parametrize(
    ("conductor_temperature", "figure_resistivity"),
    [(4.0, 0.155e-9), (150.0, 7.5e-9), (295.0, 16.8e-9)],
)
def test_resistivity_follows_the_curve_of_the_monograph_for_a_ratio_of_100(
    conductor_temperature: float, figure_resistivity: float
) -> None:
    # Fig. 8.2 of NIST Monograph 177, read by the audit: the plateau of the curve of
    # RRR 100 and the line in which the curves merge. With the printed sign of P4 the
    # equation is 48 times below the figure at 150 K.
    assert_allclose(
        copper_resistivity(conductor_temperature, 100.0, 0.0), figure_resistivity, rtol=5e-2
    )


@pytest.mark.parametrize(
    ("conductor_temperature", "audit_resistivity"),
    [
        (4.2, 1.55311e-10),
        (20.0, 1.66933e-10),
        (50.0, 6.68141e-10),
        (100.0, 3.68678e-09),
        (300.0, 1.73902e-08),
    ],
)
def test_resistivity_without_field_is_that_computed_by_the_audit(
    conductor_temperature: float, audit_resistivity: float
) -> None:
    # The rows of validation/audits/nist_monograph_177.md, which its script
    # reference_rows.py computed from the printed constants without this package.
    assert_allclose(
        copper_resistivity(conductor_temperature, 100.0, 0.0), audit_resistivity, rtol=1e-5
    )


@pytest.mark.parametrize("conductor_temperature", [2.0, 14.0, 40.0, 77.0, 273.0, 900.0])
def test_resistivity_is_the_sum_of_the_three_terms_of_the_equation(
    conductor_temperature: float,
) -> None:
    # rho = rho_0 + rho_i + P7 rho_i rho_0 / (rho_i + rho_0) with rho_0 = rho(273 K) / RRR.
    residual = RESISTIVITY_AT_273_K / 30.0
    ideal = printed_ideal_resistivity(conductor_temperature)

    expected = residual + ideal + P7 * ideal * residual / (ideal + residual)

    assert_allclose(copper_resistivity(conductor_temperature, 30.0, 0.0), expected, rtol=1e-13)


def test_resistivity_at_zero_temperature_is_the_residual_resistivity() -> None:
    # The ideal resistivity vanishes as T^4.49, which leaves rho(273 K) / RRR.
    assert_allclose(copper_resistivity(0.0, 50.0, 0.0), RESISTIVITY_AT_273_K / 50.0, rtol=1e-14)
    assert_allclose(copper_resistivity(1.0e-30, 50.0, 0.0), RESISTIVITY_AT_273_K / 50.0, rtol=1e-14)


@pytest.mark.parametrize("residual_resistivity_ratio", [100.0, 300.0])
def test_resistivity_at_273_kelvin_over_that_at_4_kelvin_is_the_ratio(
    residual_resistivity_ratio: float,
) -> None:
    # The monograph defines RRR as this ratio. The equation returns it within 1%: its
    # ideal resistivity at 273 K is 15.35 and not 15.53 nohm m, and the term for the
    # deviation from Matthiessen's rule adds to it.
    ratio = copper_resistivity(273.0, residual_resistivity_ratio, 0.0) / copper_resistivity(
        4.0, residual_resistivity_ratio, 0.0
    )

    assert_allclose(ratio, residual_resistivity_ratio, rtol=1e-2)


def test_magnetoresistance_at_the_low_end_of_the_line_of_the_monograph() -> None:
    # Fig. 8.14: the heavy line starts at 0.013 where the field times
    # S = rho(273 K) / rho(T) is 10 T. At 273 K, S is 1.
    without_field = copper_resistivity(273.0, 100.0, 0.0)

    rise = copper_resistivity(273.0, 100.0, 10.0) / without_field - 1.0

    assert_allclose(rise, 0.013, rtol=6e-2)


def test_magnetoresistance_at_the_high_end_of_the_line_of_the_monograph() -> None:
    # Fig. 8.14: the heavy line ends at 78 where the field times S is 2.26e4 T. A copper
    # of RRR 3000 at 4 K has S near 3000, so that this is a field near 7.5 T.
    without_field = copper_resistivity(4.0, 3000.0, 0.0)
    resistance_ratio = float(copper_resistivity(273.0, 3000.0, 0.0) / without_field)

    rise = copper_resistivity(4.0, 3000.0, 2.26e4 / resistance_ratio) / without_field - 1.0

    assert_allclose(rise, 78.0, rtol=6e-2)


@pytest.mark.parametrize(
    ("conductor_temperature", "audit_resistivity"),
    [(4.2, 6.38444e-10), (50.0, 1.09148e-09), (300.0, 1.76329e-08)],
)
def test_resistivity_at_12_tesla_is_that_computed_by_the_audit(
    conductor_temperature: float, audit_resistivity: float
) -> None:
    # The rows of the audit at 12 T and RRR 100. The audit took S as 15.53 nohm m over
    # rho(T), where this package takes rho(273 K) of the equation itself, 15.58 nohm m:
    # that moves the resistivity by up to 0.3%.
    assert_allclose(
        copper_resistivity(conductor_temperature, 100.0, 12.0), audit_resistivity, rtol=5e-3
    )


# PROCESS at the commit of section 1 of docs/validation.md: `_copper_electrical_resistivity`
# of process/models/tfcoil/quench.py for a residual resistivity ratio of 100 and no
# irradiation. The values are copied from the output of validation/process_quench.py, the
# script of section 11.3, where the tolerance was fixed before the script was run. Each
# row is the temperature in K, the field in T and the resistivity in ohm m.
PROCESS_COPPER_RESISTIVITY = np.array(
    [
        [4.2, 0.0, 1.553106963423133e-10],
        [20.0, 0.0, 1.6693285479638723e-10],
        [50.0, 0.0, 6.681412791244405e-10],
        [150.0, 0.0, 7.299203335226693e-09],
        [4.2, 12.0, 6.38444326130561e-10],
        [20.0, 12.0, 6.480928600747685e-10],
        [50.0, 12.0, 1.0914756974142732e-09],
        [150.0, 12.0, 7.574372096257794e-09],
    ]
)


def test_resistivity_matches_process() -> None:
    resistivity = copper_resistivity(
        PROCESS_COPPER_RESISTIVITY[:, 0], 100.0, PROCESS_COPPER_RESISTIVITY[:, 1]
    )

    assert_allclose(resistivity, PROCESS_COPPER_RESISTIVITY[:, 2], rtol=5e-3)


def test_magnetoresistance_is_the_polynomial_of_the_monograph() -> None:
    # Eq. (8-7): log10 of the rise is a quartic in x = log10(B S). At 273 K and 100 T,
    # x = 2: -2.662 + 2 * 0.3168 + 4 * 0.6229 - 8 * 0.1839 + 16 * 0.01827 = -0.7157.
    without_field = copper_resistivity(273.0, 100.0, 0.0)

    rise = copper_resistivity(273.0, 100.0, 100.0) / without_field - 1.0

    assert_allclose(rise, 10.0**-0.71568, rtol=1e-12)


def test_resistivity_is_the_same_for_either_direction_of_the_field() -> None:
    assert_allclose(
        copper_resistivity(20.0, 100.0, -12.0), copper_resistivity(20.0, 100.0, 12.0), rtol=1e-15
    )


def weak_field_rise(peak_coil_field: float) -> jax.Array:
    """Rise of the resistivity of copper at 273 K, where S is 1, in a field."""
    without_field = copper_resistivity(273.0, 100.0, 0.0)
    return copper_resistivity(273.0, 100.0, peak_coil_field) / without_field - 1.0


def smallest_rise_of_the_fit() -> tuple[float, float]:
    """Field times S, in T, at which Eq. (8-7) is smallest, and its value there.

    The minimum is the real root of the derivative of the polynomial of Eq. (8-7), whose
    coefficients are those the monograph prints, found by NumPy.
    """
    polynomial = np.polynomial.Polynomial([-2.662, 0.3168, 0.6229, -0.1839, 0.01827])
    stationary = polynomial.deriv().roots()
    log_field_product = float(stationary[np.isreal(stationary)].real.min())
    return 10.0**log_field_product, 10.0 ** float(polynomial(log_field_product))


def test_fit_of_the_magnetoresistance_is_smallest_where_the_audit_found_it() -> None:
    # The audit found the smallest rise of Eq. (8-7), 0.0020, where the field times S
    # is 0.59 T, and a rise that grows again below that.
    field_product, rise = smallest_rise_of_the_fit()

    assert_allclose(field_product, 0.59, rtol=1e-2)
    assert_allclose(rise, 0.0020, rtol=5e-2)
    assert_allclose(weak_field_rise(0.6), 0.0020, rtol=5e-2)


@pytest.mark.parametrize("peak_coil_field", [0.5, 0.1, 0.01])
def test_resistivity_rises_as_the_square_of_a_field_below_the_minimum_of_the_fit(
    peak_coil_field: float,
) -> None:
    # This package applies the fit down to its minimum. Below it the rise is the
    # smallest one times the square of the field times S over its value at the minimum:
    # the magnetoresistance of a simple metal goes as the square of a weak field (Chan
    # et al., Phys. Rev. Lett. 113, 177005 (2014), p. 1). That continuation is a choice
    # of this package and not of the monograph. The rise is a difference of two nearly
    # equal resistivities, which rounding leaves known to 1e-16.
    field_product, smallest_rise = smallest_rise_of_the_fit()

    expected = smallest_rise * (peak_coil_field / field_product) ** 2

    assert_allclose(weak_field_rise(peak_coil_field), expected, rtol=1e-9, atol=1e-15)


def test_weak_field_rise_goes_with_the_field_times_the_ratio_of_the_resistivities() -> None:
    # The rise is a function of the field times S, the resistivity at 273 K over that at
    # the temperature, both without a field. At 77 K a copper of ratio 100 has an S of
    # about 8, so 0.05 T there is below the minimum of the fit, 0.59 T, and has the rise
    # of a field of 0.05 S at 273 K. The tests above are at 273 K, where S is 1, and
    # would pass with S left out of the continuation.
    without_field = copper_resistivity(77.0, 100.0, 0.0)
    resistivity_ratio = float(copper_resistivity(273.0, 100.0, 0.0) / without_field)
    field_product, smallest_rise = smallest_rise_of_the_fit()

    expected = smallest_rise * (0.05 * resistivity_ratio / field_product) ** 2

    assert 4.0 < resistivity_ratio < 12.0
    assert 0.05 * resistivity_ratio < field_product
    assert_allclose(
        copper_resistivity(77.0, 100.0, 0.05) / without_field - 1.0, expected, rtol=1e-9
    )


def test_resistivity_does_not_step_where_the_fit_of_the_magnetoresistance_begins() -> None:
    # Up to 2026-12 the rise was zero below the minimum of the fit, and the resistivity
    # stepped by 0.2% there. One part in 1e9 to either side of the minimum, where the fit
    # is stationary and the rise below changes by 2e-9 of itself, the two rises agree.
    field_product, _ = smallest_rise_of_the_fit()

    below = weak_field_rise(field_product * (1.0 - 1.0e-9))
    above = weak_field_rise(field_product * (1.0 + 1.0e-9))

    assert_allclose(below, above, rtol=1e-8)


def test_resistivity_without_a_field_has_no_rise() -> None:
    without_field = copper_resistivity(273.0, 100.0, 0.0)

    assert_allclose(copper_resistivity(273.0, 100.0, 1.0e-30), without_field, rtol=1e-15)


def test_derivative_of_the_resistivity_with_a_weak_field_is_that_of_the_square() -> None:
    # Below the minimum of the fit the rise is c B^2, with c the smallest rise over the
    # square of the field at the minimum, so that its derivative is 2 c B.
    field_product, smallest_rise = smallest_rise_of_the_fit()

    slope = jax.grad(weak_field_rise)(0.3)

    assert_allclose(slope, 2.0 * smallest_rise * 0.3 / field_product**2, rtol=1e-9)


def test_resistivity_outside_its_domain() -> None:
    assert np.isnan(float(copper_resistivity(-4.0, 100.0, 0.0)))
    assert np.isposinf(float(copper_resistivity(4.0, 0.0, 0.0)))
    # The residual resistivity is a quotient by the ratio, and has the sign of a zero.
    assert np.isneginf(float(copper_resistivity(4.0, -0.0, 0.0)))


@pytest.mark.parametrize("peak_coil_field", [0.0, 0.3, 12.0])
def test_resistivity_has_finite_derivatives(peak_coil_field: float) -> None:
    gradient = jax.grad(copper_resistivity, argnums=(0, 1, 2))(20.0, 100.0, peak_coil_field)

    assert np.all(np.isfinite(np.asarray(gradient)))
    # It rises with the temperature and falls with the purity.
    assert float(gradient[0]) > 0.0
    assert float(gradient[1]) < 0.0


def test_resistivity_rises_with_the_field_above_the_minimum_of_the_fit() -> None:
    assert float(jax.grad(copper_resistivity, argnums=2)(20.0, 100.0, 12.0)) > 0.0


@pytest.mark.parametrize("conductor_temperature", [1.0e-30, 1.0e30])
@pytest.mark.parametrize("residual_resistivity_ratio", [1.0e-30, 1.0e30])
def test_resistivity_at_extreme_values_is_finite(
    conductor_temperature: float, residual_resistivity_ratio: float
) -> None:
    resistivity = copper_resistivity(conductor_temperature, residual_resistivity_ratio, 1.0e-30)

    assert np.isfinite(float(resistivity))
    assert float(resistivity) > 0.0


@pytest.mark.parametrize(
    ("conductor_temperature", "molar_heat_capacity", "rtol"),
    [
        (1.0, 0.000743, 3.6e-3),
        (4.0, 0.00582, 3.6e-3),
        (10.0, 0.0555, 3.6e-3),
        (20.0, 0.462, 3.6e-3),
        (25.0, 0.963, 3.6e-3),
        (30.0, 1.693, 1.5e-3),
        (50.0, 6.15, 1.5e-3),
        (80.0, 12.85, 1.5e-3),
        (100.0, 16.01, 1.5e-3),
        (200.0, 22.63, 1.5e-3),
        (300.0, 24.45, 1.5e-3),
        (350.0, 24.88, 1.5e-3),
        (400.0, 25.25, 1.5e-3),
    ],
)
def test_heat_capacity_of_copper_is_that_of_the_table_of_the_reference_values(
    conductor_temperature: float, molar_heat_capacity: float, rtol: float
) -> None:
    # Table 2 of White and Collocott, in J/(mol K). The audit found that their Eq. (1)
    # gives its rows up to 25 K within 0.36% and the splines of their Table 3 the rows
    # above within 0.15%: the rows have three or four digits.
    assert_allclose(
        copper_heat_capacity(conductor_temperature),
        molar_heat_capacity * COPPER_MOLES_PER_VOLUME,
        rtol=rtol,
    )


@pytest.mark.parametrize(
    ("conductor_temperature", "molar_heat_capacity"),
    [
        (450.0, 25.61),
        (500.0, 25.91),
        (550.0, 26.21),
        (600.0, 26.48),
        (650.0, 26.73),
        (700.0, 26.99),
        (800.0, 27.48),
        (900.0, 28.04),
        (1000.0, 28.66),
        (1100.0, 29.48),
        (1200.0, 30.53),
        (1250.0, 31.12),
        (1300.0, 32.16),
    ],
)
def test_heat_capacity_of_copper_up_to_1300_kelvin_is_that_of_the_table(
    conductor_temperature: float, molar_heat_capacity: float
) -> None:
    # Table 2 of White and Collocott, p. 1252, in J/(mol K). The rows above 1237.5 K belong
    # to the last of the splines. By p. 1254 the splines fit the values within 0.08%.
    assert_allclose(
        copper_heat_capacity(conductor_temperature),
        molar_heat_capacity * COPPER_MOLES_PER_VOLUME,
        rtol=8e-4,
    )


def test_heat_capacity_of_copper_at_room_temperature_is_near_that_of_dulong_and_petit() -> None:
    # A solid near its Debye temperature, 345 K for copper, comes close to 3 R per mole.
    # At 300 K copper has 95% of that at constant volume and 98% at constant pressure
    # (Table 2 of White and Collocott), so this holds within 3%. An equation in mJ taken
    # as J fails.
    assert_allclose(
        copper_heat_capacity(300.0), 3.0 * GAS_CONSTANT * COPPER_MOLES_PER_VOLUME, rtol=3e-2
    )


def test_heat_capacity_of_copper_at_low_temperature_is_that_of_its_electrons_and_phonons() -> None:
    # Eq. (1) of White and Collocott begins A_1 T + A_2 T^3, with A_1 = 0.69434 mJ/(mol K^2)
    # and A_2 = 0.047548 mJ/(mol K^4): at 2 K these two are 1.3887 + 0.3804 = 1.7691
    # mJ/(mol K), and the next term adds 3e-5 of that.
    assert_allclose(copper_heat_capacity(2.0), 1.7691e-3 * COPPER_MOLES_PER_VOLUME, rtol=1e-4)


@pytest.mark.parametrize(
    ("knot_temperature", "rtol"),
    [
        (25.0, 2e-5),
        (29.0, 2e-5),
        (44.73, 2e-5),
        (69.2, 2e-5),
        (139.46, 2e-5),
        (200.0, 2e-5),
        (330.0, 2e-5),
        (1237.5, 2e-4),
    ],
)
def test_heat_capacity_of_copper_is_continuous_where_its_pieces_meet(
    knot_temperature: float, rtol: float
) -> None:
    # The audit found steps of at most 7e-6 in the value up to 330 K and 1e-4 at
    # 1237.5 K, which are the rounding of the printed coefficients.
    below = copper_heat_capacity(np.nextafter(knot_temperature, 0.0))
    above = copper_heat_capacity(knot_temperature)

    assert_allclose(below, above, rtol=rtol)


def test_heat_capacity_of_copper_keeps_its_slope_at_25_kelvin() -> None:
    # The first spline of Table 3 was made to have the value and the slope of Eq. (1)
    # at 25 K: 0.124259 J/(mol K^2).
    slope = jax.grad(copper_heat_capacity)
    expected_slope = 0.124259 * COPPER_MOLES_PER_VOLUME

    assert_allclose(slope(np.nextafter(25.0, 0.0)), expected_slope, rtol=1e-5)
    assert_allclose(slope(25.0), expected_slope, rtol=1e-5)


def test_heat_capacity_of_copper_outside_the_range_of_its_source_is_nan() -> None:
    assert np.isnan(float(copper_heat_capacity(0.99)))
    assert np.isnan(float(copper_heat_capacity(1300.1)))
    assert np.isnan(float(copper_heat_capacity(-20.0)))
    assert np.isfinite(float(copper_heat_capacity(1.0)))
    assert np.isfinite(float(copper_heat_capacity(1300.0)))


@pytest.mark.parametrize("row", HELIUM_ROWS)
def test_heat_capacity_of_helium_at_a_row_of_the_table_is_that_row(
    row: tuple[float, float, float, float],
) -> None:
    temperature, density, _, specific_heat = row

    # The density is printed in kg/m^3 and the specific heat in J/(g K).
    assert_allclose(helium_heat_capacity(temperature), density * 1000.0 * specific_heat, rtol=1e-13)


@pytest.mark.parametrize(("temperature", "density", "specific_heat"), OTHER_HELIUM_ROWS)
def test_heat_capacity_of_helium_at_every_other_row_of_the_table_is_that_row(
    temperature: float, density: float, specific_heat: float
) -> None:
    assert_allclose(helium_heat_capacity(temperature), density * 1000.0 * specific_heat, rtol=1e-13)


@pytest.mark.parametrize("conductor_temperature", [100.0, 130.0, 150.0, 200.0, 250.0, 300.0])
def test_heat_capacity_of_helium_above_100_kelvin_is_that_of_an_ideal_gas(
    conductor_temperature: float,
) -> None:
    # An ideal monatomic gas has c_p = 5 R / (2 M) and the density p M / (R T), so
    # rho c_p = 5 p / (2 T), whatever its molar mass. Helium at 0.6 MPa is within 1% of
    # it from 100 K, at rows of the table and between them.
    assert_allclose(
        helium_heat_capacity(conductor_temperature),
        2.5 * HELIUM_PRESSURE / conductor_temperature,
        rtol=1e-2,
    )


@pytest.mark.parametrize(
    ("lower_row", "upper_row", "rtol"),
    [(1, 9, 1e-3), (1, 2, 3e-2), (2, 5, 3e-2), (5, 6, 3e-2), (6, 7, 3e-2), (7, 9, 3e-2)],
)
def test_specific_heat_of_helium_integrates_to_the_enthalpy_of_the_table(
    lower_row: int, upper_row: int, rtol: float
) -> None:
    # At constant pressure the enthalpy rises by the integral of c_p. The table prints
    # it, so this tests the interpolation between the rows: from 4.2 K to 300 K as a
    # whole, and over five parts of that range, the second of which holds the peak of
    # the specific heat near 7 K that the rows do not resolve.
    lower_temperature, _, lower_enthalpy, _ = HELIUM_ROWS[lower_row]
    upper_temperature, _, upper_enthalpy, _ = HELIUM_ROWS[upper_row]

    # The trapezoidal rule on 20001 temperatures is exact to 1e-7 here.
    temperatures = np.geomspace(lower_temperature, upper_temperature, 20001)
    specific_heats = np.asarray(_helium_specific_heat(jnp.asarray(temperatures)))
    enthalpy_rise = np.trapezoid(specific_heats, temperatures)

    assert_allclose(enthalpy_rise, 1000.0 * (upper_enthalpy - lower_enthalpy), rtol=rtol)


def test_heat_capacity_of_helium_between_two_rows_lies_between_them() -> None:
    # Away from the peak near 6.5 K the heat capacity per volume falls with the
    # temperature, and the interpolation must not overshoot its rows.
    temperatures = np.linspace(10.0, 20.0, 41)

    heat_capacities = np.asarray(helium_heat_capacity(temperatures))

    assert np.all(np.diff(heat_capacities) < 0.0)
    assert_allclose(heat_capacities[0], 34.24 * 6980.0, rtol=1e-13)
    assert_allclose(heat_capacities[-1], 14.45 * 5526.0, rtol=1e-13)


def test_heat_capacity_of_helium_outside_the_rows_taken_is_nan() -> None:
    assert np.isnan(float(helium_heat_capacity(3.59)))
    assert np.isnan(float(helium_heat_capacity(300.1)))
    assert np.isnan(float(helium_heat_capacity(-4.2)))
    assert np.isnan(float(helium_heat_capacity(0.0)))


@pytest.mark.parametrize("conductor_temperature", [3.6, 4.2, 6.7, 7.0, 55.0, 300.0])
def test_heat_capacities_have_finite_derivatives(conductor_temperature: float) -> None:
    assert np.isfinite(float(jax.grad(helium_heat_capacity)(conductor_temperature)))
    assert np.isfinite(float(jax.grad(copper_heat_capacity)(conductor_temperature)))


def test_properties_are_float64_jax_arrays_broadcast_and_compile() -> None:
    temperatures = np.array([[4.2], [20.0], [150.0]], dtype=np.float32)
    fields = np.array([0.0, 5.0, 12.0, 13.0])

    resistivities = copper_resistivity(temperatures, 100, fields)

    assert isinstance(resistivities, jax.Array)
    assert resistivities.dtype == jnp.float64
    assert resistivities.shape == (3, 4)
    assert copper_resistivity(20, 100, 12).dtype == jnp.float64
    assert_allclose(
        jax.jit(copper_resistivity)(temperatures, 100.0, fields), resistivities, rtol=1e-13
    )
    for heat_capacity in (copper_heat_capacity, helium_heat_capacity):
        heat_capacities = heat_capacity(temperatures)
        assert isinstance(heat_capacities, jax.Array)
        assert heat_capacities.dtype == jnp.float64
        assert heat_capacities.shape == (3, 1)
        assert heat_capacity(20).dtype == jnp.float64
        assert_allclose(jax.jit(heat_capacity)(temperatures), heat_capacities, rtol=1e-13)
        assert_allclose(
            jax.vmap(jax.grad(heat_capacity))(jnp.asarray(temperatures[:, 0], dtype=jnp.float64)),
            [jax.grad(heat_capacity)(float(temperature)) for temperature in temperatures[:, 0]],
            rtol=1e-13,
        )
