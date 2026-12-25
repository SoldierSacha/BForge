"""Tests of the power balance of a plant, from fusion power to net electric power.

None of the invariants CLAUDE.md lists for fields applies here: these are scalar
powers, with no divergence, no coil current, no symmetry and no far-field limit. Their
place is taken by the conservation of energy, by the linearity of every power in the
powers it is made of, and by values published for the Stellaris design and printed by
a run of the PROCESS code.

The PROCESS values are from its commit ab6f6ab7b19be51f7f8fab00b3c012729aa360c2, run
on its input tests/regression/input_files/stellarator_helias.IN.DAT. They are in MW in
its output file and are written here in W.
"""

from collections.abc import Callable

import jax
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import (
    coolant_pumping_power,
    cryogenic_electric_power,
    gross_electric_power,
    heating_electric_power,
    net_electric_power,
    thermal_power,
)

MEGAWATT = 1.0e6

# The PROCESS run: fusion power, primary thermal power with the heat of the pumps,
# electric power of the coolant pumps, of the cryogenic plant and of the other loads
# (base load 89.39, coil power supplies 52.44, tritium plant 15.0 and vacuum pumps
# 0.5 MW), gross and net electric power.
PROCESS_FUSION_POWER = 2973.38 * MEGAWATT
PROCESS_PRIMARY_HEAT = 3775.63 * MEGAWATT
PROCESS_PUMPING_POWER = 124.69 * MEGAWATT
PROCESS_CRYOGENIC_POWER = 133.85 * MEGAWATT
PROCESS_OTHER_LOADS = (89.39 + 52.44 + 15.0 + 0.5) * MEGAWATT
PROCESS_GROSS_ELECTRIC_POWER = 1415.86 * MEGAWATT
PROCESS_NET_ELECTRIC_POWER = 1000.00 * MEGAWATT


def test_thermal_power_without_multiplication_is_the_power_put_in() -> None:
    # With no energy gained in the blanket, the heat is the fusion power plus the
    # heating power: energy is conserved.
    assert_allclose(thermal_power(2.7e9, 5.0e7, 1.0), 2.75e9, rtol=1e-14)


def test_thermal_power_multiplies_only_the_neutron_power() -> None:
    # The neutron carries 14.03 of the 17.59 MeV of a reaction. Doubling the energy of
    # the neutrons in the blanket adds that share of the fusion power once more, and
    # nothing of the heating power.
    gain = thermal_power(2.7e9, 5.0e7, 2.0) - thermal_power(2.7e9, 5.0e7, 1.0)

    assert_allclose(gain, 2.7e9 * 14.03 / 17.59, rtol=1e-3)


def test_thermal_power_of_the_stellaris_design() -> None:
    # Lion et al., Fusion Eng. Des. 214, 114868 (2025): 2700 MW of fusion power
    # (Table 5), a power multiplication of 1.20 in the blanket (Table 6), no heating
    # at design point A, and a "peak thermal power (after blanket multiplication)" of
    # about 3150 MW (Table 2). Its Section 2.8 gives 2160 MW of neutron power
    # amplified to about 2611 MW, a factor of 1.209, where 1.20 would give 2592 MW:
    # the published numbers agree with one another to 0.7%, hence the tolerance.
    assert_allclose(thermal_power(2700.0 * MEGAWATT, 0.0, 1.20), 3150.0 * MEGAWATT, rtol=1e-2)
    assert_allclose(
        thermal_power(2700.0 * MEGAWATT, 0.0, 2611.0 / 2160.0), 3150.0 * MEGAWATT, rtol=1e-2
    )


def test_thermal_power_is_close_to_that_of_process() -> None:
    # PROCESS deposits 3775.63 - 124.69 = 3650.94 MW apart from the heat of the pumps,
    # for 2973.38 MW of fusion power, no heating and a multiplication of 1.35. It
    # multiplies only the neutron power absorbed in the blanket: the neutrons that
    # reach the divertor (1.4%) and the shield are not multiplied. This model
    # multiplies them all and is therefore higher, by 4%.
    process_deposited_heat = PROCESS_PRIMARY_HEAT - PROCESS_PUMPING_POWER

    deposited_heat = thermal_power(PROCESS_FUSION_POWER, 0.0, 1.35)

    assert_allclose(deposited_heat, process_deposited_heat, rtol=5e-2)
    assert deposited_heat > process_deposited_heat


def test_thermal_power_is_linear_in_the_powers() -> None:
    doubled = thermal_power(2.0 * 2.7e9, 2.0 * 5.0e7, 1.2)

    assert_allclose(doubled, 2.0 * thermal_power(2.7e9, 5.0e7, 1.2), rtol=1e-14)


def test_pumping_power_is_a_fraction_of_the_thermal_power() -> None:
    # PROCESS: the blanket pumps take 0.033 of the 2613.80 MW deposited in the
    # blanket.
    assert_allclose(
        coolant_pumping_power(2613.80 * MEGAWATT, 0.033), 86.2554 * MEGAWATT, rtol=1e-12
    )


def test_gross_electric_power_of_the_process_run() -> None:
    # PROCESS converts its primary heat, which includes the heat of the pumps, at an
    # efficiency of 0.375.
    deposited_heat = PROCESS_PRIMARY_HEAT - PROCESS_PUMPING_POWER

    gross = gross_electric_power(deposited_heat, PROCESS_PUMPING_POWER, 0.375)

    assert_allclose(gross, PROCESS_GROSS_ELECTRIC_POWER, rtol=1e-5)


def test_gross_electric_power_of_the_stellaris_design() -> None:
    # Lion et al. (2025), Section 2.1: "approximately 3150 MW of thermal power and
    # (assuming a simple electrical conversion efficiency of 1/3)" a "peak electric
    # power" of about 1000 MW (Table 2), which is 1050 MW rounded down.
    gross = gross_electric_power(3150.0 * MEGAWATT, 0.0, 1.0 / 3.0)

    assert_allclose(gross, 1000.0 * MEGAWATT, rtol=5e-2)


def test_a_perfect_conversion_returns_the_heat_and_the_pumping_power() -> None:
    assert_allclose(gross_electric_power(3.0e9, 1.0e8, 1.0), 3.1e9, rtol=1e-14)


def test_heating_electric_power_is_the_heating_power_over_the_efficiency() -> None:
    # Design point B of Stellaris needs 14.77 MW of heating (Lion et al. (2025),
    # Table 5). At the 50% of the ITER gyrotron systems (its Section 2.5) that is
    # 29.54 MW of electric power.
    electric_power = heating_electric_power(14.77 * MEGAWATT, 0.5)

    assert_allclose(electric_power, 29.54 * MEGAWATT, rtol=1e-12)


def test_cryogenic_power_of_an_ideal_refrigerator_is_the_carnot_work() -> None:
    # A reversible refrigerator moving the heat Q from T to 293.15 K needs the work
    # Q (293.15 - T) / T: for 4.5 K, 64.14 W per W.
    assert_allclose(cryogenic_electric_power(1.0, 4.5, 1.0), 288.65 / 4.5, rtol=1e-14)


def test_cryogenic_power_per_watt_at_the_temperature_of_liquid_helium() -> None:
    # Slack, Kerns and Miller, "Cryogenic system design for a compact tokamak
    # reactor", UCRL-98733 (1989), Table 1: a "Carnot efficiency [of] 16%" is "417 W per
    # W at 4.5 K". The report does not state its warm temperature, hence the tolerance:
    # with 293.15 K the factor is 401.
    assert_allclose(cryogenic_electric_power(1.0, 4.5, 0.16), 417.0, rtol=5e-2)


def test_cryogenic_power_is_larger_for_a_colder_conductor() -> None:
    # Heat is cheaper to remove at 20 K than at 4.5 K, by the ratio of the Carnot
    # factors, (273.15 / 20) / (288.65 / 4.5) = 0.2129.
    ratio = cryogenic_electric_power(1.0e5, 20.0, 0.13) / cryogenic_electric_power(1.0e5, 4.5, 0.13)

    assert_allclose(ratio, (273.15 / 20.0) / (288.65 / 4.5), rtol=1e-14)


def test_net_electric_power_of_the_process_run() -> None:
    # The run is ignited, so its heating takes no electric power.
    net = net_electric_power(
        PROCESS_GROSS_ELECTRIC_POWER,
        0.0,
        PROCESS_PUMPING_POWER,
        PROCESS_CRYOGENIC_POWER,
        PROCESS_OTHER_LOADS,
    )

    assert_allclose(net, PROCESS_NET_ELECTRIC_POWER, rtol=2e-5)


def test_every_load_lowers_the_net_electric_power_by_its_own_size() -> None:
    # A wrong sign on any one load would fail.
    loads = (3.0e7, 1.2e8, 1.3e8, 1.6e8)

    gradient = jax.grad(net_electric_power, argnums=(0, 1, 2, 3, 4))(1.4e9, *loads)

    assert_allclose(np.asarray(gradient), [1.0, -1.0, -1.0, -1.0, -1.0], rtol=1e-14)
    assert_allclose(net_electric_power(1.4e9, *loads), 9.6e8, rtol=1e-14)


def test_powers_broadcast_and_are_float64() -> None:
    fusion_powers = np.array([1.0e9, 2.0e9, 3.0e9])

    heat = thermal_power(fusion_powers, 0.0, 1.2)

    assert heat.shape == (3,)
    assert heat.dtype == np.float64
    assert_allclose(heat[2], 3.0 * heat[0], rtol=1e-14)


def test_an_efficiency_or_a_temperature_of_zero_gives_infinity_without_raising() -> None:
    assert np.isinf(heating_electric_power(1.0e7, 0.0))
    assert np.isinf(cryogenic_electric_power(1.0e5, 0.0, 0.13))
    assert np.isinf(cryogenic_electric_power(1.0e5, 4.5, 0.0))


@pytest.mark.parametrize("differentiate", [jax.jacfwd, jax.jacrev])
def test_an_efficiency_or_a_temperature_of_zero_leaves_the_derivatives_of_the_other_entries(
    differentiate: Callable[..., Callable[..., tuple[jax.Array, ...]]],
) -> None:
    # Each power is proportional to the heating power or to the heat load, which the
    # entries share, so its derivative with respect to it is the power over it: one over
    # the heating efficiency, and the Carnot work per unit of heat over the cryogenic
    # efficiency. Reverse mode passes a zero back through the entry that is inf, and
    # forward mode the zero rate of the arguments that are held, and neither may spoil
    # the derivatives of the entries on either side.
    heating_efficiencies = np.array([0.4, 0.0, 0.5])
    temperatures = np.array([4.5, 0.0, 20.0])
    cryogenic_efficiencies = np.array([0.13, 0.0, 0.2])

    by_heating_power = differentiate(heating_electric_power, argnums=(0, 1))(
        1.0e7, heating_efficiencies
    )[0]
    by_heat_load = differentiate(cryogenic_electric_power, argnums=(0, 1, 2))
    at_a_temperature_of_zero = by_heat_load(1.0e5, temperatures, 0.13)[0]
    at_an_efficiency_of_zero = by_heat_load(1.0e5, 4.5, cryogenic_efficiencies)[0]

    assert_allclose(np.asarray(by_heating_power)[[0, 2]], [1.0 / 0.4, 1.0 / 0.5], rtol=1e-14)
    assert_allclose(
        np.asarray(at_a_temperature_of_zero)[[0, 2]],
        [288.65 / 4.5 / 0.13, 273.15 / 20.0 / 0.13],
        rtol=1e-14,
    )
    assert_allclose(
        np.asarray(at_an_efficiency_of_zero)[[0, 2]],
        [288.65 / 4.5 / 0.13, 288.65 / 4.5 / 0.2],
        rtol=1e-14,
    )
