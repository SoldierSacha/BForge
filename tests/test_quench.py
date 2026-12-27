"""Tests of the protection of a coil against a quench.

Of the invariants CLAUDE.md lists for fields, none applies as it stands: the discharge
time, the hot-spot temperature and the current density they allow are single numbers
for a conductor, with no divergence and no far-field limit, and the current density
that a quench allows does not depend on the coil current. Their place is taken by the
discharge of an inductance into a resistance in closed form, by the heat balance
integrated in time, by the published form of the limit with its integrals taken by
another quadrature, by the scalings that the heat balance fixes, and by the symmetry in
the direction of the current and of the field.
"""

import itertools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad, solve_ivp

from bforge import (
    copper_heat_capacity,
    copper_resistivity,
    dump_time,
    helium_heat_capacity,
    hot_spot_temperature,
    quench_current_density_limit,
)

# Temperatures at which a property changes from one piece to the next: the rows of the
# 0.600 MPa isobar of NIST Technical Note 1334 from 3.6 K to 300 K, and the ends of the
# splines of Table 3 of White and Collocott (1984) below 300 K.
PIECE_TEMPERATURES = (
    *(3.6, 3.9, 4.2, 4.5, 4.8, 5.0, 5.1, 5.3, 5.5, 6.0, 6.5, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0),
    *(20.0, 25.0, 29.0, 30.0, 40.0, 44.73, 50.0, 60.0, 69.2, 80.0, 100.0, 120.0, 139.46),
    *(140.0, 160.0, 180.0, 200.0, 220.0, 240.0, 260.0, 280.0, 300.0),
)

# Conductors as the arguments of the two functions after the times: the temperature at
# which it works in K, the fractions of the winding pack that are copper, helium and
# superconductor, the residual resistivity ratio of the copper and the field in T.
CABLE_WITH_HELIUM = (4.2, 0.34, 0.21, 0.15, 100.0, 12.0)
CABLE_WITHOUT_HELIUM = (20.0, 0.5, 0.0, 0.1, 300.0, 0.0)
CABLE_IN_A_WEAK_FIELD = (4.5, 0.25, 0.3, 0.05, 50.0, 0.4)
CABLE_WITHOUT_HELIUM_IN_A_WEAK_FIELD = (77.0, 0.34, 0.0, 0.15, 100.0, 0.106)
CABLES = [CABLE_WITH_HELIUM, CABLE_WITHOUT_HELIUM, CABLE_IN_A_WEAK_FIELD]


@jax.jit
def heating_rate(
    conductor_temperature: jax.Array,
    copper_current_density: jax.Array,
    copper_fraction: float,
    helium_fraction: float,
    residual_resistivity_ratio: float,
    peak_coil_field: float,
) -> jax.Array:
    """Rate at which a conductor warms when its copper carries a current, in K/s."""
    heat_capacity = copper_heat_capacity(
        conductor_temperature
    ) + helium_fraction / copper_fraction * helium_heat_capacity(conductor_temperature)
    resistivity = copper_resistivity(
        conductor_temperature, residual_resistivity_ratio, peak_coil_field
    )
    return resistivity * copper_current_density**2 / heat_capacity


def hot_spot_of_a_discharge_in_time(
    superconductor_current_density: float,
    discharge_time: float,
    detection_time: float,
    cable: tuple[float, float, float, float, float, float],
) -> float:
    """Integrate the heat balance of a conductor through a discharge, in K.

    The current stays for the detection time and then decays as
    ``exp(-t / discharge_time)``. The heat balance is integrated in time by an explicit
    Runge-Kutta method, in two parts that meet where the decay begins, to forty
    discharge times, after which exp(-80) of the heating is left.
    """
    (
        conductor_temperature,
        copper_fraction,
        helium_fraction,
        superconductor_fraction,
        residual_resistivity_ratio,
        peak_coil_field,
    ) = cable
    initial_current_density = (
        superconductor_current_density * superconductor_fraction / copper_fraction
    )

    def rate(current_density: Callable[[float], float]) -> Callable[..., list[float]]:
        return lambda time, temperature: [
            float(
                heating_rate(
                    jnp.asarray(temperature[0]),
                    jnp.asarray(current_density(time)),
                    copper_fraction,
                    helium_fraction,
                    residual_resistivity_ratio,
                    peak_coil_field,
                )
            )
        ]

    before_the_dump = solve_ivp(
        rate(lambda _: initial_current_density),
        (0.0, detection_time),
        [conductor_temperature],
        method="DOP853",
        rtol=1e-11,
        atol=1e-11,
    )
    during_the_dump = solve_ivp(
        rate(lambda time: initial_current_density * np.exp(-time / discharge_time)),
        (0.0, 40.0 * discharge_time),
        [before_the_dump.y[0, -1]],
        method="DOP853",
        rtol=1e-11,
        atol=1e-11,
    )
    return float(during_the_dump.y[0, -1])


def quench_integral(
    heat_capacity: Callable[[float], jax.Array],
    lower_temperature: float,
    upper_temperature: float,
    residual_resistivity_ratio: float,
    peak_coil_field: float,
) -> float:
    """Integrate a heat capacity over the resistivity of copper by QUADPACK, in A^2 s/m^4."""
    interior = [
        temperature
        for temperature in PIECE_TEMPERATURES
        if lower_temperature < temperature < upper_temperature
    ]
    edges = [lower_temperature, *interior, upper_temperature]
    # QUADPACK asks for the integrand several hundred times for one integral, one
    # temperature at a time, so it is compiled: called as it stands, each call would go
    # through JAX step by step.
    integrand = jax.jit(
        lambda temperature: (
            heat_capacity(temperature)
            / copper_resistivity(temperature, residual_resistivity_ratio, peak_coil_field)
        )
    )
    return float(
        sum(
            quad(
                lambda temperature: float(integrand(temperature)),
                lower_edge,
                upper_edge,
                epsabs=0.0,
                epsrel=1e-12,
            )[0]
            for lower_edge, upper_edge in itertools.pairwise(edges)
        )
    )


def limit_by_another_quadrature(
    discharge_time: float,
    detection_time: float,
    cable: tuple[float, float, float, float, float, float],
    hot_spot_temperature_limit: float,
) -> float:
    """Limit on the current density in the superconductor by QUADPACK, in A/m^2.

    Lion et al. (2021), Eq. (B.13), without the term of the superconductor, as their
    Eq. (B.14) rewrites it but for the factor eta that is printed there beside the time:
    the current density over the winding pack is
    sqrt(f_cu (f_cu q_cu + f_he q_he) / (tau / 2 + t_d)), with q the integral of each heat
    capacity over the resistivity of copper, taken piece by piece.
    """
    (
        conductor_temperature,
        copper_fraction,
        helium_fraction,
        superconductor_fraction,
        residual_resistivity_ratio,
        peak_coil_field,
    ) = cable
    copper_integral, helium_integral = (
        quench_integral(
            heat_capacity,
            conductor_temperature,
            hot_spot_temperature_limit,
            residual_resistivity_ratio,
            peak_coil_field,
        )
        for heat_capacity in (copper_heat_capacity, helium_heat_capacity)
    )
    winding_pack_current_density = np.sqrt(
        copper_fraction
        * (copper_fraction * copper_integral + helium_fraction * helium_integral)
        / (0.5 * discharge_time + detection_time)
    )
    return float(winding_pack_current_density / superconductor_fraction)


def central_difference(
    function: Callable[..., jax.Array], arguments: tuple[float, ...], index: int
) -> jax.Array:
    """Differentiate a function by one argument with a central step of 1e-5 of it."""
    step = 1.0e-5 * arguments[index]
    raised = [*arguments[:index], arguments[index] + step, *arguments[index + 1 :]]
    lowered = [*arguments[:index], arguments[index] - step, *arguments[index + 1 :]]
    return (function(*raised) - function(*lowered)) / (2.0 * step)


def test_dump_time_is_the_time_constant_of_an_inductance_and_a_resistance() -> None:
    # A coil of 2 H with 1000 A discharged into 0.5 ohm: the current decays with
    # L / R = 4 s. It stores L I^2 / 2 = 1e6 J and has I R = 500 V across it at the
    # start. Without the factor 2, or with the energy of all coils over the voltage of
    # one, the time would be 2 s or 8 s.
    assert_allclose(dump_time(1.0e6, 1.0, 1000.0, 500.0), 4.0, rtol=1e-15)
    # Five such coils, each with its own resistor, store five times the energy.
    assert_allclose(dump_time(5.0e6, 5.0, 1000.0, 500.0), 4.0, rtol=1e-15)


def test_dump_time_follows_the_energy_the_voltage_and_the_current() -> None:
    reference = dump_time(1.3e11, 50.0, 1.8e5, 3.0e3)

    assert_allclose(dump_time(2.6e11, 50.0, 1.8e5, 3.0e3), 2.0 * reference, rtol=1e-15)
    assert_allclose(dump_time(1.3e11, 50.0, 1.8e5, 6.0e3), 0.5 * reference, rtol=1e-15)
    assert_allclose(dump_time(1.3e11, 50.0, 0.6e5, 3.0e3), 3.0 * reference, rtol=1e-15)
    assert_allclose(dump_time(1.3e11, 25.0, 1.8e5, 3.0e3), 2.0 * reference, rtol=1e-15)
    # A conductor of the opposite current has the opposite voltage across it.
    assert_allclose(dump_time(1.3e11, 50.0, -1.8e5, -3.0e3), reference, rtol=1e-15)
    assert_allclose(dump_time(0.0, 50.0, 1.8e5, 3.0e3), 0.0, atol=0.0)


def test_dump_time_without_a_voltage_or_a_current_is_not_finite() -> None:
    assert np.isinf(float(dump_time(1.3e11, 50.0, 1.8e5, 0.0)))
    assert np.isinf(float(dump_time(1.3e11, 50.0, 0.0, 3.0e3)))
    assert np.isnan(float(dump_time(0.0, 50.0, 0.0, 3.0e3)))


@pytest.mark.parametrize(
    ("superconductor_current_density", "discharge_time", "detection_time", "cable"),
    [
        (2.0e8, 10.0, 3.0, CABLE_WITH_HELIUM),
        (6.0e8, 4.0, 0.5, CABLE_WITHOUT_HELIUM),
        (8.0e8, 4.0, 0.5, CABLE_IN_A_WEAK_FIELD),
        (0.25e8, 30.0, 2.0, CABLE_WITH_HELIUM),
    ],
)
def test_hot_spot_is_that_of_the_heat_balance_integrated_in_time(
    superconductor_current_density: float,
    discharge_time: float,
    detection_time: float,
    cable: tuple[float, float, float, float, float, float],
) -> None:
    # The function integrates over the temperature and uses the closed form of the
    # integral of the squared current. Here the same heat balance is integrated over the
    # time, with the current as a function of it. The last case ends at 7.1 K, in the
    # peak of the heat capacity of helium.
    expected = hot_spot_of_a_discharge_in_time(
        superconductor_current_density, discharge_time, detection_time, cable
    )

    hot_spot = hot_spot_temperature(
        superconductor_current_density, discharge_time, detection_time, *cable
    )

    assert expected > cable[0] + 1.0
    assert_allclose(hot_spot, expected, rtol=1e-8)


@pytest.mark.parametrize("cable", CABLES)
def test_hot_spot_of_a_small_load_rises_by_the_heat_over_the_heat_capacity(
    cable: tuple[float, float, float, float, float, float],
) -> None:
    # While the properties hardly change, the heat balance is
    # dT = eta J_cu^2 (t_d + tau / 2) / (C_cu + f_he / f_cu C_he), with all three
    # properties at the starting temperature. The load is chosen for a rise of 1 mK,
    # over which the properties change by less than 1e-3 of themselves.
    (
        conductor_temperature,
        copper_fraction,
        helium_fraction,
        superconductor_fraction,
        residual_resistivity_ratio,
        peak_coil_field,
    ) = cable
    heating_per_squared_current_density = float(
        heating_rate(
            jnp.asarray(conductor_temperature),
            jnp.asarray(1.0),
            copper_fraction,
            helium_fraction,
            residual_resistivity_ratio,
            peak_coil_field,
        )
    )
    discharge_time, detection_time = 6.0, 1.0
    copper_current_density = np.sqrt(
        1.0e-3 / (heating_per_squared_current_density * (detection_time + 0.5 * discharge_time))
    )

    hot_spot = hot_spot_temperature(
        copper_current_density * copper_fraction / superconductor_fraction,
        discharge_time,
        detection_time,
        *cable,
    )

    assert_allclose(hot_spot - conductor_temperature, 1.0e-3, rtol=1e-3)


@pytest.mark.parametrize(
    ("cable", "hot_spot_temperature_limit", "rtol"),
    [
        (CABLE_WITH_HELIUM, 154.2, 1e-9),
        (CABLE_WITH_HELIUM, 300.0, 1e-9),
        (CABLE_WITH_HELIUM, 6.8, 1e-9),
        (CABLE_WITHOUT_HELIUM, 150.0, 1e-9),
        (CABLE_IN_A_WEAK_FIELD, 250.0, 1e-7),
        (CABLE_WITHOUT_HELIUM_IN_A_WEAK_FIELD, 100.0, 1e-5),
    ],
)
def test_limit_is_the_published_one_with_its_integrals_by_another_quadrature(
    cable: tuple[float, float, float, float, float, float],
    hot_spot_temperature_limit: float,
    rtol: float,
) -> None:
    # In the two weak fields the fit of the magnetoresistance begins inside the range,
    # where the slope of the resistivity steps, which the fixed quadrature does not
    # resolve: the limit differs by 4.8e-9 over the long range and by 1.4e-6 over the
    # short one. The tolerances were set with these results known.
    discharge_time, detection_time = 10.0, 3.0

    limit = quench_current_density_limit(
        discharge_time, detection_time, cable[0], hot_spot_temperature_limit, *cable[1:]
    )

    expected = limit_by_another_quadrature(
        discharge_time, detection_time, cable, hot_spot_temperature_limit
    )
    assert_allclose(limit, expected, rtol=rtol)


@pytest.mark.parametrize(
    ("peak_coil_field", "rtol"),
    [(0.01, 1e-1), (0.05, 1e-2), (0.2, 1e-2), (0.4, 1e-5), (12.0, 1e-5)],
)
def test_derivative_of_the_limit_with_the_field_is_that_of_another_quadrature(
    peak_coil_field: float, rtol: float
) -> None:
    # The expected derivative is the central difference of the limit by QUADPACK, with a
    # step of 1e-3 of the field. From 0.006 T to 0.28 T the fit of the magnetoresistance
    # begins inside the range of this integral, from 4.2 K to 150 K, at a temperature
    # that moves with the field. The slope of the resistivity steps there, and the fixed
    # quadrature takes the derivative of the limit with an error of 6.5% at 0.01 T, 0.4%
    # at 0.05 T and 0.1% at 0.2 T. The tolerances were set with these results known.
    conductor = CABLE_WITH_HELIUM[:5]

    def limit(field: jax.Array) -> jax.Array:
        return quench_current_density_limit(10.0, 3.0, conductor[0], 150.0, *conductor[1:], field)

    step = 1.0e-3 * peak_coil_field
    raised, lowered = (
        limit_by_another_quadrature(10.0, 3.0, (*conductor, field), 150.0)
        for field in (peak_coil_field + step, peak_coil_field - step)
    )

    assert_allclose(jax.grad(limit)(peak_coil_field), (raised - lowered) / (2.0 * step), rtol=rtol)


@pytest.mark.parametrize("mode", [jax.jacfwd, jax.jacrev], ids=["forward", "reverse"])
def test_slope_of_the_limit_with_the_copper_where_there_is_none(
    mode: Callable[..., Callable[..., jax.Array]],
) -> None:
    # Without helium the limit of the test above is the copper fraction times
    # sqrt(q_cu / (tau / 2 + t_d)) over the fraction of superconductor: it is zero where
    # there is no copper and has that slope there, taken here by QUADPACK. With helium
    # the limit goes as the root of the copper fraction, whose slope is infinite at zero,
    # and zero is returned for it. A limit of zero does not change with the helium.
    conductor_temperature, _, _, superconductor_fraction, ratio, field = CABLE_WITH_HELIUM
    copper_integral = quench_integral(
        copper_heat_capacity, conductor_temperature, 150.0, ratio, field
    )
    slope_without_helium = np.sqrt(copper_integral / (0.5 * 10.0 + 3.0)) / superconductor_fraction

    def limit(copper_fraction: jax.Array, helium_fraction: jax.Array) -> jax.Array:
        return quench_current_density_limit(
            10.0,
            3.0,
            conductor_temperature,
            150.0,
            copper_fraction,
            helium_fraction,
            superconductor_fraction,
            ratio,
            field,
        )

    no_copper = jnp.asarray(0.0)
    with_the_copper, with_the_helium = mode(limit, argnums=(0, 1))(no_copper, jnp.asarray(0.0))
    assert_allclose(limit(no_copper, jnp.asarray(0.0)), 0.0, atol=0.0)
    assert_allclose(with_the_copper, slope_without_helium, rtol=1e-9)
    assert_allclose(with_the_helium, 0.0, atol=0.0)
    assert_allclose(mode(limit)(no_copper, jnp.asarray(0.21)), 0.0, atol=0.0)


@pytest.mark.parametrize("mode", [jax.jacfwd, jax.jacrev], ids=["forward", "reverse"])
def test_slope_with_the_copper_holds_beside_a_cable_without_superconductor(
    mode: Callable[..., Callable[..., jax.Array]],
) -> None:
    # The cable of the test above without copper or helium, beside the same cable without
    # superconductor, whose limit is nan. The copper fraction is one number for both. The
    # first has the slope of the test above, and the second passes nothing on: the review
    # of issue 116 found nan for the first in reverse mode, where the limit of copper
    # alone, which is infinite without superconductor, was a factor of a product.
    conductor_temperature, _, _, superconductor_fraction, ratio, field = CABLE_WITH_HELIUM
    copper_integral = quench_integral(
        copper_heat_capacity, conductor_temperature, 150.0, ratio, field
    )
    slope_without_helium = np.sqrt(copper_integral / (0.5 * 10.0 + 3.0)) / superconductor_fraction

    def limits(copper_fraction: jax.Array) -> jax.Array:
        return quench_current_density_limit(
            10.0,
            3.0,
            conductor_temperature,
            150.0,
            copper_fraction,
            0.0,
            jnp.asarray([superconductor_fraction, 0.0]),
            ratio,
            field,
        )

    values = limits(jnp.asarray(0.0))
    slopes = mode(limits)(jnp.asarray(0.0))

    assert_allclose(values[0], 0.0, atol=0.0)
    assert np.isnan(values[1])
    assert_allclose(slopes[0], slope_without_helium, rtol=1e-9)
    assert_allclose(slopes[1], 0.0, atol=0.0)


@pytest.mark.parametrize(
    ("helium_fraction", "process_current_density"),
    [(0.3, 68671082.46097495), (0.0, 95377348.12827551)],
)
def test_limit_matches_the_tokamak_model_of_process(
    helium_fraction: float, process_current_density: float
) -> None:
    # PROCESS at the commit of section 1 of docs/validation.md:
    # `calculate_quench_protection_current_density` of process/models/tfcoil/quench.py,
    # for a cable space without superconductor that is discharged in 10 s after 3 s from
    # 4.2 K to 154.2 K at 12 T, with a residual resistivity ratio of 100. The values are
    # copied from the output of validation/process_quench.py, the script of section
    # 11.3, where the tolerance was fixed before the script was run. With a
    # superconductor fraction of 1 the limit is the current density over the cable space,
    # which is what PROCESS returns.
    limit = quench_current_density_limit(
        10.0, 3.0, 4.2, 154.2, 1.0 - helium_fraction, helium_fraction, 1.0, 100.0, 12.0
    )

    assert_allclose(limit, process_current_density, rtol=5e-2)


@pytest.mark.parametrize("cable", CABLES)
@pytest.mark.parametrize("hot_spot_temperature_limit", [5.5, 30.0, 150.0, 300.0])
def test_hot_spot_at_the_limit_is_the_temperature_limit(
    cable: tuple[float, float, float, float, float, float], hot_spot_temperature_limit: float
) -> None:
    temperature_limit = max(hot_spot_temperature_limit, cable[0] + 1.0)
    limit = quench_current_density_limit(8.0, 2.0, cable[0], temperature_limit, *cable[1:])

    hot_spot = hot_spot_temperature(limit, 8.0, 2.0, *cable)

    assert_allclose(hot_spot, temperature_limit, rtol=1e-12)


def test_hot_spot_of_designs_at_a_limit_of_300_kelvin_is_300_kelvin() -> None:
    # 300 K is the last row of the table of helium, the upper edge of the properties. The
    # limit for 300 K, squared and multiplied by the time again, rounds to either side of
    # the heating that reaches 300 K, so that a function without an allowance for that
    # rounding returns nan for a part of these designs. The expected 300 K is the
    # temperature limit that went in.
    count = 400
    generator = np.random.default_rng(0)
    design = (
        generator.uniform(0.5, 60.0, count),
        generator.uniform(0.0, 5.0, count),
        generator.uniform(3.6, 250.0, count),
        generator.uniform(0.05, 0.9, count),
        generator.uniform(0.0, 0.5, count),
        generator.uniform(0.02, 0.5, count),
        generator.uniform(20.0, 400.0, count),
        generator.uniform(0.0, 16.0, count),
    )
    limit = quench_current_density_limit(*design[:3], 300.0, *design[3:])

    assert_allclose(hot_spot_temperature(limit, *design), np.full(count, 300.0), rtol=1e-12)
    # The allowance is 512 machine epsilons of the heating, which goes as the square of
    # the current density. A current density 64 epsilons above the limit is within it
    # whatever the rounding, which is 307.5 epsilons of the heating at most, and one 512
    # epsilons above the limit is beyond it: the conductor would pass 300 K.
    epsilon = np.finfo(np.float64).eps
    assert_allclose(
        hot_spot_temperature(limit * (1.0 + 64.0 * epsilon), *design),
        np.full(count, 300.0),
        rtol=1e-12,
    )
    beyond = hot_spot_temperature(limit * (1.0 + 512.0 * epsilon), *design)
    assert np.all(np.isnan(np.asarray(beyond)))


def test_hot_spot_at_a_limit_of_300_kelvin_does_not_depend_on_the_shape_of_the_call() -> None:
    # The integral of the heat balance is a sum of 304 terms, which is taken in another
    # order for an array than for a single design and then rounds differently. For this
    # design the two sums differ by 6.5 machine epsilons, found by the physics review of
    # the pull request: the limit of a single design must give 300 K in an array too.
    design = (
        37.50733815362642,
        0.5515948626555234,
        32.20650419698836,
        0.5890749291252807,
        0.1395876201352172,
        0.323542199271691,
        247.6393132322632,
        6.1348331444773745,
    )
    limit = float(quench_current_density_limit(*design[:3], 300.0, *design[3:]))

    for count in (1, 8, 16, 50):
        assert_allclose(
            hot_spot_temperature(np.full(count, limit), *design),
            np.full(count, 300.0),
            rtol=1e-12,
        )


def test_hot_spot_at_a_limit_of_300_kelvin_has_the_slope_from_below() -> None:
    limit = float(quench_current_density_limit(8.0, 2.0, 4.2, 300.0, *CABLE_WITH_HELIUM[1:]))

    slope = jax.grad(hot_spot_temperature)(limit, 8.0, 2.0, *CABLE_WITH_HELIUM)

    # Above the limit the temperature is nan, so the difference is taken backwards, with a
    # step of 1e-6 of the current density, which leaves an error of that order.
    step = 1.0e-6 * limit
    backward_difference = (
        hot_spot_temperature(limit, 8.0, 2.0, *CABLE_WITH_HELIUM)
        - hot_spot_temperature(limit - step, 8.0, 2.0, *CABLE_WITH_HELIUM)
    ) / step
    assert_allclose(slope, backward_difference, rtol=1e-4)


@pytest.mark.parametrize("conductor_temperature", [3.6, 4.2, 20.0, 299.0, 300.0])
def test_hot_spot_without_heating_is_the_conductor_temperature_itself(
    conductor_temperature: float,
) -> None:
    # 3.6 K and 300 K are the first and the last row of the table of helium. Without a
    # current the conductor stays at its temperature: the result is that float itself and
    # not one beside it, which at 3.6 K would lie below the table, where a property is nan.
    cable = (conductor_temperature, 0.34, 0.21, 0.15, 100.0, 12.0)

    assert_allclose(hot_spot_temperature(0.0, 10.0, 3.0, *cable), conductor_temperature, rtol=0.0)
    # The heating goes as the square of the current density, so the slope is zero.
    assert_allclose(jax.grad(hot_spot_temperature)(0.0, 10.0, 3.0, *cable), 0.0, atol=1e-20)
    # The hot spot is the conductor temperature, so it follows it one to one.
    slope_in_temperature = jax.grad(hot_spot_temperature, argnums=3)(0.0, 10.0, 3.0, *cable)
    assert_allclose(slope_in_temperature, 1.0, rtol=1e-12)


def test_slopes_at_the_first_and_the_last_row_of_the_helium_table() -> None:
    # 3.6 K and 300 K are the ends of the table of helium, where a temperature can be
    # varied to one side only: the derivative is compared with a one-sided difference
    # with a step of 1e-6 of the temperature, which leaves an error of that order. A
    # derivative taken through the clipping of the integral to the table would be half.
    conductor = (0.34, 0.21, 0.15, 100.0, 12.0)
    lower_step = 3.6e-6
    upper_step = 3.0e-4

    def hot_spot(conductor_temperature: float) -> jax.Array:
        return hot_spot_temperature(1.5e8, 10.0, 3.0, conductor_temperature, *conductor)

    def limit_from(conductor_temperature: float) -> jax.Array:
        return quench_current_density_limit(10.0, 3.0, conductor_temperature, 150.0, *conductor)

    def limit_up_to(hot_spot_temperature_limit: float) -> jax.Array:
        return quench_current_density_limit(10.0, 3.0, 4.2, hot_spot_temperature_limit, *conductor)

    assert_allclose(
        jax.grad(hot_spot)(3.6),
        (hot_spot(3.6 + lower_step) - hot_spot(3.6)) / lower_step,
        rtol=1e-4,
    )
    assert_allclose(
        jax.grad(limit_from)(3.6),
        (limit_from(3.6 + lower_step) - limit_from(3.6)) / lower_step,
        rtol=1e-4,
    )
    assert_allclose(
        jax.grad(limit_up_to)(300.0),
        (limit_up_to(300.0) - limit_up_to(300.0 - upper_step)) / upper_step,
        rtol=1e-4,
    )


def gradient_differences(
    function: Callable[..., jax.Array], arguments: tuple[float, ...], index: int, step: float
) -> np.ndarray:
    """Differentiate the gradient of a function by one argument, with a one-sided step."""
    stepped = [*arguments[:index], arguments[index] + step, *arguments[index + 1 :]]
    gradient = jax.grad(function, argnums=tuple(range(len(arguments))))
    return (np.asarray(gradient(*stepped)) - np.asarray(gradient(*arguments))) / step


def test_second_derivatives_at_the_first_and_the_last_row_of_the_helium_table() -> None:
    # At 3.6 K and at 300 K a temperature can be varied to one side only. The second
    # derivatives that involve it are compared, in both orders of differentiation, with
    # the one-sided difference of the gradient with a step of 1e-6 of the temperature,
    # which leaves an error of that order.
    limit_arguments = (10.0, 3.0, 3.6, 300.0, 0.34, 0.21, 0.15, 100.0, 12.0)
    limit_hessian = np.asarray(
        jax.hessian(quench_current_density_limit, argnums=tuple(range(9)))(*limit_arguments)
    )
    for index, step in ((2, 3.6e-6), (3, -3.0e-4)):
        expected = gradient_differences(quench_current_density_limit, limit_arguments, index, step)
        assert_allclose(limit_hessian[:, index], expected, rtol=1e-4)
        assert_allclose(limit_hessian[index, :], expected, rtol=1e-4)

    hot_spot_arguments = (1.5e8, 10.0, 3.0, 3.6, 0.34, 0.21, 0.15, 100.0, 12.0)
    hot_spot_hessian = np.asarray(
        jax.hessian(hot_spot_temperature, argnums=tuple(range(9)))(*hot_spot_arguments)
    )
    expected = gradient_differences(hot_spot_temperature, hot_spot_arguments, 3, 3.6e-6)
    assert_allclose(hot_spot_hessian[:, 3], expected, rtol=1e-4)
    assert_allclose(hot_spot_hessian[3, :], expected, rtol=1e-4)


def test_limit_below_the_helium_table_has_a_zero_gradient_in_both_modes() -> None:
    # A temperature limit below the conductor temperature gives a limit of zero, also
    # where it is below 3.6 K, where a property is nan: no nan may reach the gradient.
    def limit_up_to(hot_spot_temperature_limit: float) -> jax.Array:
        return quench_current_density_limit(
            10.0, 3.0, 4.2, hot_spot_temperature_limit, 0.34, 0.21, 0.15, 100.0, 12.0
        )

    assert_allclose(limit_up_to(3.0), 0.0, atol=0.0)
    assert_allclose(jax.grad(limit_up_to)(3.0), 0.0, atol=0.0)
    assert_allclose(jax.jacfwd(limit_up_to)(3.0), 0.0, atol=0.0)


@pytest.mark.parametrize("hot_spot_temperature_limit", [0.0, -5.0])
def test_limit_for_a_temperature_limit_that_is_not_physical_is_zero_with_a_zero_gradient(
    hot_spot_temperature_limit: float,
) -> None:
    # A temperature limit at or below the conductor temperature leaves no room to warm,
    # so that the limit on the current density is zero and does not change with any
    # argument. That holds for 0 K and for a negative limit as for any other, in which
    # the logarithm of the temperature is not finite.
    arguments = (10.0, 3.0, 4.2, hot_spot_temperature_limit, 0.34, 0.21, 0.15, 100.0, 12.0)
    every_argument = tuple(range(len(arguments)))

    assert_allclose(quench_current_density_limit(*arguments), 0.0, atol=0.0)
    for gradient in (jax.grad, jax.jacfwd):
        slopes = gradient(quench_current_density_limit, argnums=every_argument)(*arguments)
        assert_allclose(np.asarray(slopes), np.zeros(len(arguments)), atol=0.0)


def test_limit_for_a_temperature_limit_that_is_not_a_number_is_not_a_number() -> None:
    limit = quench_current_density_limit(10.0, 3.0, 4.2, np.nan, 0.34, 0.21, 0.15, 100.0, 12.0)

    assert np.isnan(float(limit))


def test_hot_spot_without_copper_has_finite_gradients() -> None:
    # Without a current nothing heats the conductor, whatever it is made of: the hot spot
    # is the conductor temperature, follows it one to one and does not change with any
    # other argument. With a current and no copper to carry it the hot spot is nan, a
    # point outside the domain, where the gradient is zero as at the other such points.
    without_current = (0.0, 10.0, 3.0, 4.2, 0.0, 0.21, 0.15, 100.0, 12.0)
    with_current = (1.5e8, *without_current[1:])
    every_argument = tuple(range(len(without_current)))
    other_arguments = [index for index in every_argument if index != 3]

    assert_allclose(hot_spot_temperature(*without_current), 4.2, rtol=0.0)
    assert np.isnan(float(hot_spot_temperature(*with_current)))
    for gradient in (jax.grad, jax.jacfwd):
        slopes = gradient(hot_spot_temperature, argnums=every_argument)
        slopes_without_current = np.asarray(slopes(*without_current))
        assert_allclose(slopes_without_current[3], 1.0, rtol=1e-15)
        assert_allclose(slopes_without_current[other_arguments], np.zeros(8), atol=0.0)
        assert_allclose(np.asarray(slopes(*with_current)), np.zeros(9), atol=0.0)


def test_limit_follows_the_time_of_the_discharge_and_the_fractions() -> None:
    conductor = (4.2, 150.0, 0.34, 0.0, 0.15, 100.0, 12.0)
    reference = quench_current_density_limit(10.0, 3.0, *conductor)

    # Only tau / 2 + t_d enters: 8 s here, and 32 s and 2 s below.
    assert_allclose(
        quench_current_density_limit(60.0, 2.0, *conductor), 0.5 * reference, rtol=1e-14
    )
    assert_allclose(quench_current_density_limit(4.0, 0.0, *conductor), 2.0 * reference, rtol=1e-14)
    # Without helium the copper warms alone, at a rate that its current density sets: the
    # limit on the superconductor goes as the copper per superconductor.
    assert_allclose(
        quench_current_density_limit(10.0, 3.0, 4.2, 150.0, 0.17, 0.0, 0.15, 100.0, 12.0),
        0.5 * reference,
        rtol=1e-14,
    )
    assert_allclose(
        quench_current_density_limit(10.0, 3.0, 4.2, 150.0, 0.34, 0.0, 0.05, 100.0, 12.0),
        3.0 * reference,
        rtol=1e-14,
    )


def test_helium_purity_and_a_weaker_field_raise_the_limit() -> None:
    reference = float(
        quench_current_density_limit(10.0, 3.0, 4.2, 150.0, 0.34, 0.0, 0.15, 100.0, 12.0)
    )

    with_helium = quench_current_density_limit(10.0, 3.0, 4.2, 150.0, 0.34, 0.21, 0.15, 100.0, 12.0)
    purer = quench_current_density_limit(10.0, 3.0, 4.2, 150.0, 0.34, 0.0, 0.15, 300.0, 12.0)
    without_field = quench_current_density_limit(10.0, 3.0, 4.2, 150.0, 0.34, 0.0, 0.15, 100.0, 0.0)
    hotter = quench_current_density_limit(10.0, 3.0, 4.2, 250.0, 0.34, 0.0, 0.15, 100.0, 12.0)

    assert float(with_helium) > reference
    assert float(purer) > reference
    assert float(without_field) > reference
    assert float(hotter) > reference


def test_limit_and_hot_spot_are_the_same_for_either_direction() -> None:
    arguments = (10.0, 3.0, 4.2, 0.34, 0.21, 0.15, 100.0)

    assert_allclose(
        hot_spot_temperature(-1.5e8, *arguments, 12.0),
        hot_spot_temperature(1.5e8, *arguments, 12.0),
        rtol=1e-15,
    )
    assert_allclose(
        hot_spot_temperature(1.5e8, *arguments, -12.0),
        hot_spot_temperature(1.5e8, *arguments, 12.0),
        rtol=1e-15,
    )
    assert_allclose(
        quench_current_density_limit(10.0, 3.0, 4.2, 150.0, 0.34, 0.21, 0.15, 100.0, -12.0),
        quench_current_density_limit(10.0, 3.0, 4.2, 150.0, 0.34, 0.21, 0.15, 100.0, 12.0),
        rtol=1e-15,
    )


def test_hot_spot_without_a_current_is_the_conductor_temperature() -> None:
    assert_allclose(hot_spot_temperature(0.0, 10.0, 3.0, *CABLE_WITH_HELIUM), 4.2, rtol=1e-14)
    assert_allclose(hot_spot_temperature(1.0e-30, 10.0, 3.0, *CABLE_WITH_HELIUM), 4.2, rtol=1e-14)
    assert_allclose(hot_spot_temperature(2.0e8, 0.0, 0.0, *CABLE_WITH_HELIUM), 4.2, rtol=1e-14)


def test_hot_spot_rises_with_the_current_density_and_the_times() -> None:
    reference = float(hot_spot_temperature(1.5e8, 10.0, 3.0, *CABLE_WITH_HELIUM))

    assert float(hot_spot_temperature(1.8e8, 10.0, 3.0, *CABLE_WITH_HELIUM)) > reference
    assert float(hot_spot_temperature(1.5e8, 14.0, 3.0, *CABLE_WITH_HELIUM)) > reference
    assert float(hot_spot_temperature(1.5e8, 10.0, 4.0, *CABLE_WITH_HELIUM)) > reference


def test_limit_outside_the_range_of_the_properties() -> None:
    # The table of helium that is taken runs from 3.6 K to 300 K.
    assert np.isnan(
        float(quench_current_density_limit(10.0, 3.0, 3.5, 150.0, 0.34, 0.21, 0.15, 100.0, 12.0))
    )
    assert np.isnan(
        float(quench_current_density_limit(10.0, 3.0, 4.2, 300.1, 0.34, 0.21, 0.15, 100.0, 12.0))
    )
    assert np.isnan(
        float(quench_current_density_limit(10.0, 3.0, 301.0, 150.0, 0.34, 0.0, 0.15, 100.0, 12.0))
    )
    # A conductor that may not warm at all carries no current through a quench.
    assert_allclose(
        quench_current_density_limit(10.0, 3.0, 20.0, 20.0, 0.34, 0.21, 0.15, 100.0, 12.0),
        0.0,
        atol=0.0,
    )
    assert_allclose(
        quench_current_density_limit(10.0, 3.0, 20.0, 2.0, 0.34, 0.21, 0.15, 100.0, 12.0),
        0.0,
        atol=0.0,
    )
    # Nor does one without copper.
    assert_allclose(
        quench_current_density_limit(10.0, 3.0, 4.2, 150.0, 0.0, 0.21, 0.15, 100.0, 12.0),
        0.0,
        atol=0.0,
    )
    # A discharge that takes no time allows any current density.
    assert np.isinf(
        float(quench_current_density_limit(0.0, 0.0, 4.2, 150.0, 0.34, 0.21, 0.15, 100.0, 12.0))
    )
    assert np.isnan(
        float(quench_current_density_limit(-10.0, 3.0, 4.2, 150.0, 0.34, 0.21, 0.15, 100.0, 12.0))
    )


def test_hot_spot_outside_the_range_of_the_properties_is_nan() -> None:
    limit_at_300_kelvin = float(
        quench_current_density_limit(10.0, 3.0, 4.2, 300.0, *CABLE_WITH_HELIUM[1:])
    )

    assert np.isfinite(
        float(hot_spot_temperature(0.999 * limit_at_300_kelvin, 10.0, 3.0, *CABLE_WITH_HELIUM))
    )
    assert np.isnan(
        float(hot_spot_temperature(1.001 * limit_at_300_kelvin, 10.0, 3.0, *CABLE_WITH_HELIUM))
    )
    assert np.isnan(float(hot_spot_temperature(1.0e30, 10.0, 3.0, *CABLE_WITH_HELIUM)))
    assert np.isnan(
        float(hot_spot_temperature(1.5e8, 10.0, 3.0, 3.5, 0.34, 0.21, 0.15, 100.0, 12.0))
    )
    assert np.isnan(
        float(hot_spot_temperature(1.5e8, 10.0, 3.0, 310.0, 0.34, 0.0, 0.15, 100.0, 12.0))
    )
    assert np.isnan(float(hot_spot_temperature(1.5e8, -10.0, 3.0, *CABLE_WITH_HELIUM)))
    assert np.isnan(
        float(hot_spot_temperature(1.5e8, 10.0, 3.0, 4.2, 0.0, 0.21, 0.15, 100.0, 12.0))
    )


def test_limit_has_a_zero_gradient_where_the_conductor_may_not_warm() -> None:
    gradient = jax.grad(quench_current_density_limit, argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8))(
        10.0, 3.0, 20.0, 15.0, 0.34, 0.21, 0.15, 100.0, 12.0
    )

    assert_allclose(np.asarray(gradient), np.zeros(9), atol=0.0)


@pytest.mark.parametrize(
    ("superconductor_current_density", "cable"),
    [(1.5e8, CABLE_WITH_HELIUM), (5.0e8, CABLE_WITHOUT_HELIUM), (1.0e8, CABLE_IN_A_WEAK_FIELD)],
)
def test_hot_spot_has_the_derivatives_of_the_implicit_function(
    superconductor_current_density: float, cable: tuple[float, float, float, float, float, float]
) -> None:
    # The hot spot is the root of an equation, found by bisection, and its derivatives
    # are those of the root. Each is compared with a central difference, whose error at
    # a step of 1e-5 of the argument is near 1e-10 of the derivative, plus the rounding
    # of the root over the step.
    arguments = (superconductor_current_density, 10.0, 3.0, *cable)
    differentiated = tuple(index for index, value in enumerate(arguments) if value != 0.0)

    gradient = jax.grad(hot_spot_temperature, argnums=differentiated)(*arguments)

    for index, derivative in zip(differentiated, gradient, strict=True):
        difference = central_difference(hot_spot_temperature, arguments, index)
        assert_allclose(derivative, difference, rtol=1e-7)
    assert_allclose(
        jax.jacfwd(hot_spot_temperature, argnums=0)(*arguments), gradient[0], rtol=1e-12
    )


def test_hot_spot_has_the_second_derivative_of_the_implicit_function() -> None:
    arguments = (10.0, 3.0, *CABLE_WITH_HELIUM)
    slope = jax.grad(hot_spot_temperature, argnums=0)
    step = 1.0e3

    curvature = jax.grad(slope)(1.5e8, *arguments)

    difference = (slope(1.5e8 + step, *arguments) - slope(1.5e8 - step, *arguments)) / (2.0 * step)
    assert_allclose(curvature, difference, rtol=1e-7)


def test_limit_has_the_derivatives_of_its_integral() -> None:
    arguments = (10.0, 3.0, 4.2, 150.0, 0.34, 0.21, 0.15, 100.0, 12.0)

    gradient = jax.grad(quench_current_density_limit, argnums=tuple(range(9)))(*arguments)

    for index, derivative in enumerate(gradient):
        difference = central_difference(quench_current_density_limit, arguments, index)
        assert_allclose(derivative, difference, rtol=1e-7)
    # It rises with the temperature limit, by the heat capacity over the resistivity there.
    assert float(gradient[3]) > 0.0


@pytest.mark.parametrize("magnitude", [1.0e-30, 1.0e30])
def test_quench_quantities_at_extreme_values_are_finite(magnitude: float) -> None:
    assert np.isfinite(float(dump_time(magnitude, magnitude, magnitude, magnitude)))
    assert np.isfinite(
        float(dump_time(magnitude, 1.0 / magnitude, 1.0 / magnitude, 1.0 / magnitude))
    )
    limit = quench_current_density_limit(
        magnitude, magnitude, 4.2, 150.0, magnitude, magnitude, magnitude, magnitude, 1.0e-30
    )
    assert np.isfinite(float(limit))
    assert float(limit) > 0.0
    hot_spot = hot_spot_temperature(
        1.0e-30, magnitude, magnitude, 4.2, 0.34, 0.21, 0.15, magnitude, 1.0e-30
    )
    assert_allclose(hot_spot, 4.2, rtol=1e-14)


def test_quench_quantities_are_float64_jax_arrays_broadcast_and_compile() -> None:
    current_densities = np.array([[0.5e8], [1.0e8], [1.5e8]], dtype=np.float32)
    discharge_times = np.array([5.0, 10.0, 20.0, 30.0])

    times = dump_time(np.array([1.0e11, 2.0e11], dtype=np.float32), 50, 180_000, 3000)
    limits = quench_current_density_limit(discharge_times, 3, 4.2, 150, 0.34, 0.21, 0.15, 100, 12)
    hot_spots = hot_spot_temperature(
        current_densities, discharge_times, 3, 4.2, 0.34, 0.21, 0.15, 100, 12
    )

    for quantity, shape in ((times, (2,)), (limits, (4,)), (hot_spots, (3, 4))):
        assert isinstance(quantity, jax.Array)
        assert quantity.dtype == jnp.float64
        assert quantity.shape == shape
    assert dump_time(100_000_000_000, 50, 180_000, 3000).dtype == jnp.float64
    assert quench_current_density_limit(10, 3, 5, 150, 1, 0, 1, 100, 12).dtype == jnp.float64
    assert hot_spot_temperature(100_000_000, 10, 3, 5, 1, 0, 1, 100, 12).dtype == jnp.float64
    assert_allclose(
        jax.jit(quench_current_density_limit)(
            discharge_times, 3.0, 4.2, 150.0, 0.34, 0.21, 0.15, 100.0, 12.0
        ),
        limits,
        rtol=1e-13,
    )
    assert_allclose(
        jax.jit(hot_spot_temperature)(
            current_densities, discharge_times, 3.0, 4.2, 0.34, 0.21, 0.15, 100.0, 12.0
        ),
        hot_spots,
        rtol=1e-13,
    )
    assert_allclose(
        jax.vmap(jax.grad(hot_spot_temperature), in_axes=(0, *([None] * 8)))(
            jnp.asarray(current_densities[:, 0], dtype=jnp.float64),
            10.0,
            3.0,
            4.2,
            0.34,
            0.21,
            0.15,
            100.0,
            12.0,
        ),
        [
            jax.grad(hot_spot_temperature)(
                float(current_density), 10.0, 3.0, 4.2, 0.34, 0.21, 0.15, 100.0, 12.0
            )
            for current_density in current_densities[:, 0]
        ],
        rtol=1e-12,
    )
