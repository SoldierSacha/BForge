"""Tests of the capital cost, the operating cost and the cost of electricity of a plant.

None of the invariants CLAUDE.md lists for fields applies here: these are scalar
costs, with no divergence, no coil current, no symmetry and no far-field limit. Their
place is taken by the reference reactor of the source of the model, Sheffield and
Spong, Fusion Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, whose published
costs every function must reproduce from its published volumes and powers, and by the
prefactor and the exponent of each term of the model.

The source works in millions of 2010 US dollars, MW, years and mill/kWh. The functions
work in dollars, W, s and dollars per J, so the conversions are tested as well. A
year is the exported `YEAR`, the 8760 hours that the source counts.
"""

import jax
import numpy as np
from numpy.testing import assert_allclose

from bforge import (
    MEGAWATT_HOUR,
    YEAR,
    capital_cost,
    cost_of_electricity,
    direct_capital_cost,
    fusion_island_cost,
    operating_cost,
)

MEGAWATT = 1.0e6
MILLION = 1.0e6

# Reference reactor of Sheffield and Spong (2016), Tables VIII and IX: thermal power,
# net electric power and auxiliary heating power, and the volumes in m^3 of the coils,
# the shield and gaps, the structure, the blanket and the fusion island.
THERMAL_POWER = 13190.0 * MEGAWATT
NET_ELECTRIC_POWER = 5946.0 * MEGAWATT
HEATING_POWER = 350.0 * MEGAWATT
COIL_VOLUME = 5739.0
SHIELD_VOLUME = 6120.0
STRUCTURE_VOLUME = 5956.0
BLANKET_VOLUME = 2343.0
FUSION_ISLAND_VOLUME = 44796.0

# Its Section IV.A and Appendix A: a construction time of 6 years, for which Table A.I
# gives the capitalization factor 1.075, a fixed charge rate of 0.078 per year, an
# availability of 0.85, a neutron flux of 0.76 MW/m^2 and a blanket that lasts
# 15 MW yr/m^2.
CONSTRUCTION_TIME = 6.0 * YEAR
CAPITALIZATION_FACTOR = 1.075
FIXED_CHARGE_RATE = 0.078 / YEAR
AVAILABILITY = 0.85
NEUTRON_WALL_LOAD = 0.76 * MEGAWATT
BLANKET_FLUENCE_LIMIT = 15.0 * MEGAWATT * YEAR


def reference_operating_cost(
    blanket_volume: float = BLANKET_VOLUME, heating_power: float = HEATING_POWER
) -> float:
    return float(
        operating_cost(
            blanket_volume,
            NEUTRON_WALL_LOAD,
            heating_power,
            NET_ELECTRIC_POWER,
            AVAILABILITY,
            BLANKET_FLUENCE_LIMIT,
            FIXED_CHARGE_RATE,
            CAPITALIZATION_FACTOR,
            CONSTRUCTION_TIME,
        )
    )


def test_fusion_island_cost_of_the_reference_reactor() -> None:
    # Section IV.A.1: "C_FI = ... = 18306 $M".
    cost = fusion_island_cost(
        THERMAL_POWER, COIL_VOLUME, SHIELD_VOLUME, STRUCTURE_VOLUME, BLANKET_VOLUME, HEATING_POWER
    )

    assert_allclose(cost, 18306.0 * MILLION, rtol=1e-3)


def test_heat_transfer_system_of_a_plant_of_4150_megawatts_costs_221_million() -> None:
    # Eq. (A.10): the first term is 221 [P_t / 4150]^0.6 $M, and nothing else is left
    # without coils, shield, structure, blanket and heating.
    cost = fusion_island_cost(4150.0 * MEGAWATT, 0.0, 0.0, 0.0, 0.0, 0.0)

    assert_allclose(cost, 221.0 * MILLION, rtol=1e-14)


def test_fusion_island_cost_has_the_published_unit_costs() -> None:
    # Table X: coils 1.66, shield with gaps 0.29, structure 0.36 and blanket 0.75
    # $M/m^3, heating 5.3 $M/MW, which is 5.3 $/W. Eq. (A.10) has the factor 1.25 on
    # the shield for the ducts and 1.1 on the blanket and the heating for spares.
    arguments = (
        THERMAL_POWER,
        COIL_VOLUME,
        SHIELD_VOLUME,
        STRUCTURE_VOLUME,
        BLANKET_VOLUME,
        HEATING_POWER,
    )

    unit_costs = jax.grad(fusion_island_cost, argnums=(1, 2, 3, 4, 5))(*arguments)

    expected = [1.66e6, 1.25 * 0.29e6, 0.36e6, 1.1 * 0.75e6, 1.1 * 5.3]
    assert_allclose(np.asarray(unit_costs), expected, rtol=1e-13)


def test_direct_capital_cost_of_the_reference_reactor() -> None:
    # Section IV.A.3: "C_D = 1.15 (10726 + 3598 + 18306) = 37525 $M".
    cost = direct_capital_cost(
        18306.0 * MILLION, FUSION_ISLAND_VOLUME, THERMAL_POWER, NET_ELECTRIC_POWER
    )

    assert_allclose(cost, 37525.0 * MILLION, rtol=1e-3)


def test_balance_of_plant_and_buildings_of_the_reference_reactor() -> None:
    # The same line gives the balance of plant as 10726 $M and the buildings as
    # 3598 $M before the contingency of 1.15.
    balance_of_plant = direct_capital_cost(0.0, 0.0, THERMAL_POWER, NET_ELECTRIC_POWER)
    with_buildings = direct_capital_cost(
        0.0, FUSION_ISLAND_VOLUME, THERMAL_POWER, NET_ELECTRIC_POWER
    )

    assert_allclose(balance_of_plant, 1.15 * 10726.0 * MILLION, rtol=1e-3)
    assert_allclose(with_buildings - balance_of_plant, 1.15 * 3598.0 * MILLION, rtol=1e-3)


def test_direct_capital_cost_at_the_sizes_the_model_is_normalized_to() -> None:
    # Eq. (A.11) at P_t = 4150 MW, P_e = 1200 MW and V_FI = 5100 m^3:
    # 1.15 (900 + 900 + 839 + C_FI) $M.
    cost = direct_capital_cost(500.0 * MILLION, 5100.0, 4150.0 * MEGAWATT, 1200.0 * MEGAWATT)

    assert_allclose(cost, 1.15 * (900.0 + 900.0 + 839.0 + 500.0) * MILLION, rtol=1e-14)


def test_direct_capital_cost_has_the_published_exponents() -> None:
    # Eq. (A.11): the balance of plant grows as the thermal power to the power 0.6,
    # and the buildings as the volume of the fusion island to the power 0.67.
    thermal_slope = jax.grad(direct_capital_cost, argnums=2)(
        0.0, 0.0, THERMAL_POWER, NET_ELECTRIC_POWER
    )
    balance_of_plant = direct_capital_cost(0.0, 0.0, THERMAL_POWER, NET_ELECTRIC_POWER)
    volume_slope = jax.grad(direct_capital_cost, argnums=1)(
        0.0, FUSION_ISLAND_VOLUME, 0.0, NET_ELECTRIC_POWER
    )
    buildings = direct_capital_cost(0.0, FUSION_ISLAND_VOLUME, 0.0, NET_ELECTRIC_POWER)

    assert_allclose(thermal_slope * THERMAL_POWER / balance_of_plant, 0.6, rtol=1e-13)
    assert_allclose(volume_slope * FUSION_ISLAND_VOLUME / buildings, 0.67, rtol=1e-13)


def test_capital_cost_adds_the_capitalization_and_the_indirect_charges() -> None:
    # Eqs. (A.21) and (A.22): C_CO = C_D f_CAPO f_IND with f_IND = 1 + 0.5 Y / 8, which
    # is 1.5 for 8 years of construction.
    cost = capital_cost(2.0e9, 1.099, 8.0 * YEAR)

    assert_allclose(cost, 2.0e9 * 1.099 * 1.5, rtol=1e-14)


def test_capital_charges_of_the_reference_reactor() -> None:
    # Appendix A.V.3: for the reference reactor the multipliers on the capital cost
    # "amount to a factor of 1.1153", which is 1 + F_CRO f_CAPO f_IND with 0.078 per
    # year, 1.075 and 6 years.
    capitalized = capital_cost(1.0, CAPITALIZATION_FACTOR, CONSTRUCTION_TIME)

    assert_allclose(1.0 + 0.078 * capitalized, 1.1153, rtol=1e-4)


def test_operating_cost_of_the_reference_reactor() -> None:
    # Section IV.A.2 and Eq. (A.18): 85.2 $M/yr for blanket replacement, 206.9 for the
    # heating systems, 7.5 for miscellaneous replacements and fuel, and 240.4 for
    # operations and maintenance, 540.0 $M/yr in all. The divertor targets, 30.1
    # $M/yr, are not part of the function.
    assert_allclose(reference_operating_cost() * YEAR, 540.0 * MILLION, rtol=5e-3)


def test_each_part_of_the_operating_cost_of_the_reference_reactor() -> None:
    # The source prints two neutron fluxes for its reference reactor, 0.76 and 0.78
    # MW/m^2, and its 85.2 $M/yr lies between what the two give, hence the tolerance
    # of the blanket term.
    without_blanket_and_heating = reference_operating_cost(blanket_volume=0.0, heating_power=0.0)
    blanket_replacement = reference_operating_cost() - reference_operating_cost(blanket_volume=0.0)
    heating_systems = reference_operating_cost() - reference_operating_cost(heating_power=0.0)

    assert_allclose(without_blanket_and_heating * YEAR, (7.5 + 240.4) * MILLION, rtol=1e-3)
    assert_allclose(blanket_replacement * YEAR, 85.2 * MILLION, rtol=1.5e-2)
    assert_allclose(heating_systems * YEAR, 206.9 * MILLION, rtol=1e-3)


def test_a_blanket_that_lasts_twice_as_long_costs_half_as_much_to_replace() -> None:
    def blanket_replacement(fluence_limit: float) -> float:
        arguments = (
            NEUTRON_WALL_LOAD,
            HEATING_POWER,
            NET_ELECTRIC_POWER,
            AVAILABILITY,
            fluence_limit,
            FIXED_CHARGE_RATE,
            CAPITALIZATION_FACTOR,
            CONSTRUCTION_TIME,
        )
        return float(operating_cost(BLANKET_VOLUME, *arguments)) - float(
            operating_cost(0.0, *arguments)
        )

    assert_allclose(
        blanket_replacement(2.0 * BLANKET_FLUENCE_LIMIT),
        0.5 * blanket_replacement(BLANKET_FLUENCE_LIMIT),
        rtol=1e-10,
    )


def test_cost_of_electricity_of_the_reference_reactor() -> None:
    # Section IV.A.4 and Table XI: 117.7 mill/kWh, which is 117.7 dollars per MWh, from
    # C_D = 37525 $M and yearly costs of 329.7 $M for the fuel cycle, 240.4 $M for
    # operations and maintenance and, by Eq. (A.19), 197 * 5946 / 4000 = 292.8 $M for
    # connecting a plant of this size to the grid. That last charge is not part of
    # the model here and is given as an operating cost.
    capital = capital_cost(37525.0 * MILLION, CAPITALIZATION_FACTOR, CONSTRUCTION_TIME)
    yearly_costs = (329.7 + 240.4 + 197.0 * 5946.0 / 4000.0) * MILLION

    cost = cost_of_electricity(
        capital, yearly_costs / YEAR, NET_ELECTRIC_POWER, FIXED_CHARGE_RATE, AVAILABILITY
    )

    assert_allclose(cost * MEGAWATT_HOUR, 117.7, rtol=2e-3)


def test_a_plant_that_costs_nothing_still_pays_for_its_decommissioning() -> None:
    # Eq. (A.20) ends with a charge of 0.5 mill/kWh, which is 0.5 dollars per MWh.
    cost = cost_of_electricity(0.0, 0.0, 1.0e9, FIXED_CHARGE_RATE, 0.8)

    assert_allclose(cost * MEGAWATT_HOUR, 0.5, rtol=1e-13)


def test_cost_of_electricity_is_the_yearly_cost_over_the_energy_sold() -> None:
    # One billion dollars at 10% per year and 50 million dollars per year of operation
    # make 150 million dollars per year. A plant of 1 GW at 75% availability sells
    # 8760 * 0.75 GWh = 6570 GWh, so the energy costs 22.83 dollars per MWh before the
    # 0.5 of decommissioning.
    cost = cost_of_electricity(1.0e9, 5.0e7 / YEAR, 1.0e9, 0.1 / YEAR, 0.75)

    assert_allclose(cost * MEGAWATT_HOUR, 150.0e6 / 6.57e6 + 0.5, rtol=1e-13)


def test_costs_broadcast_and_are_float64() -> None:
    powers = np.array([1.0e9, 2.0e9, 3.0e9])

    for cost in (
        fusion_island_cost(powers, 1.0e3, 1.0e3, 1.0e3, 1.0e3, 5.0e7),
        direct_capital_cost(1.0e9, 2.0e4, powers, 1.0e9),
        capital_cost(powers, 1.075, CONSTRUCTION_TIME),
        cost_of_electricity(1.0e10, 1.0, powers, FIXED_CHARGE_RATE, 0.8),
    ):
        assert cost.shape == (3,)
        assert cost.dtype == np.float64


def test_a_plant_that_sells_no_energy_has_an_infinite_cost_without_raising() -> None:
    assert np.isinf(cost_of_electricity(1.0e10, 1.0, 0.0, FIXED_CHARGE_RATE, 0.8))
    assert np.isinf(cost_of_electricity(1.0e10, 1.0, 1.0e9, FIXED_CHARGE_RATE, 0.0))
