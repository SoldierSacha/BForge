"""Capital cost, operating cost and cost of electricity of a fusion power plant.

The model is the generic magnetic fusion reactor of Sheffield, in the form that
Sheffield and Spong give for a stellarator. Every cost is in US dollars of 2010.
"""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._guard import guarded, guarded_formula
from bforge.constants import MEGAWATT_HOUR, YEAR

# Thermal power in W, net electric power in W and volume of the fusion island in m^3
# to which the source normalizes its costs.
_REFERENCE_THERMAL_POWER = 4150.0e6
_REFERENCE_ELECTRIC_POWER = 1200.0e6
_REFERENCE_ISLAND_VOLUME = 5100.0
_THERMAL_POWER_EXPONENT = 0.6
_ISLAND_VOLUME_EXPONENT = 0.67

# Costs at those sizes, in dollars: the main heat transfer system, the balance of
# plant and each of its two parts, and the reactor building with its equipment.
_HEAT_TRANSFER_COST = 221.0e6
_BALANCE_OF_PLANT_COST = 900.0e6
_BUILDING_COST = 839.0e6
_CONTINGENCY_FACTOR = 1.15

# Unit costs, in dollars per m^3 and, for the heating, in dollars per W.
_COIL_UNIT_COST = 1.66e6
_SHIELD_UNIT_COST = 0.29e6
_STRUCTURE_UNIT_COST = 0.36e6
_BLANKET_UNIT_COST = 0.75e6
_HEATING_UNIT_COST = 5.3
_DUCT_SHIELDING_FACTOR = 1.25
_SPARES_FACTOR = 1.1

# Indirect charges grow by half of the direct cost in this construction time, in s.
_INDIRECT_CHARGE_TIME = 16.0 * YEAR

# Yearly costs, as rates in dollars per s: operations and maintenance at the reference
# electric power, miscellaneous replacements with the fuel, and the fraction of the
# cost of the heating systems that is spent on them again.
_MAINTENANCE_COST_RATE = 108.0e6 / YEAR
_MISCELLANEOUS_COST_RATE = 7.5e6 / YEAR
_HEATING_REPLACEMENT_RATE = 0.1 / YEAR

# Charge for decommissioning, in dollars per J: 0.5 mill/kWh.
_DECOMMISSIONING_CHARGE = 0.5 / MEGAWATT_HOUR


def fusion_island_cost(
    thermal_power: ArrayLike,
    coil_volume: ArrayLike,
    shield_volume: ArrayLike,
    structure_volume: ArrayLike,
    blanket_volume: ArrayLike,
    installed_heating_power: ArrayLike,
) -> Array:
    r"""Cost of the fusion island of a plant: coils, shield, structure, blanket, heating.

    Parameters
    ----------
    thermal_power : ArrayLike
        Thermal power of the plant, in W. A negative value gives ``nan``. At zero the
        slope of the cost is infinite, and the derivative is returned as zero.
    coil_volume : ArrayLike
        Volume of the coils with their local structure, in m^3.
    shield_volume : ArrayLike
        Volume of the shield and the gaps between the blanket and the coils, in m^3.
    structure_volume : ArrayLike
        Volume of the structure that supports the coils, in m^3.
    blanket_volume : ArrayLike
        Volume of the first wall and the blanket, in m^3.
    installed_heating_power : ArrayLike
        Heating power that the heating systems can deliver to the plasma, in W. It is
        what the plant is built with, for its start-up as well, and is at least the
        `auxiliary_heating_power` of the operating point.

    Returns
    -------
    Array
        The cost of the fusion island, in US dollars of 2010, with the broadcast
        shape of the arguments. The arguments are not checked: a negative volume
        lowers the cost.

    Notes
    -----
    Each component costs its volume, or its power, times a unit cost [1]_:

    .. math::

        C_\mathrm{island} = 221 \left( \frac{P_\mathrm{thermal}}{4150} \right)^{0.6}
            + C_\mathrm{coil} + 1.25\, C_\mathrm{shield} + C_\mathrm{structure}
            + 1.1\, C_\mathrm{blanket} + 1.1\, C_\mathrm{heating},

    in millions of dollars, with the thermal power in MW. The first term is the main
    heat transfer system. The unit costs are 1.66 million dollars per m^3 of coil,
    0.29 of shield with its gaps, 0.36 of structure and 0.75 of blanket, and 5.3
    million dollars per MW of heating. The factor 1.25 allows for the shielding of
    ducts and the two factors 1.1 for spares.

    The coils are costed by volume, whatever their superconductor. The source applies
    its model to a plant that burns deuterium only. Section 9.3 of
    ``docs/validation.md`` says where the source takes the model from.

    References
    ----------
    .. [1] J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion
       Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, Eq. (A.10) and Table X.

    Examples
    --------
    The heat transfer system alone, for 4150 MW:

    >>> import bforge
    >>> float(bforge.fusion_island_cost(4.15e9, 0.0, 0.0, 0.0, 0.0, 0.0))
    2.21e+08
    """
    component_cost = (
        _COIL_UNIT_COST * jnp.asarray(coil_volume, dtype=jnp.float64)
        + _DUCT_SHIELDING_FACTOR * _SHIELD_UNIT_COST * jnp.asarray(shield_volume, dtype=jnp.float64)
        + _STRUCTURE_UNIT_COST * jnp.asarray(structure_volume, dtype=jnp.float64)
        + _SPARES_FACTOR * _BLANKET_UNIT_COST * jnp.asarray(blanket_volume, dtype=jnp.float64)
        + _SPARES_FACTOR
        * _HEATING_UNIT_COST
        * jnp.asarray(installed_heating_power, dtype=jnp.float64)
    )
    return _HEAT_TRANSFER_COST * _thermal_power_factor(thermal_power) + component_cost


def direct_capital_cost(
    fusion_island_cost: ArrayLike,
    fusion_island_volume: ArrayLike,
    thermal_power: ArrayLike,
    net_electric_power: ArrayLike,
) -> Array:
    r"""Direct capital cost of a plant: fusion island, buildings and balance of plant.

    Parameters
    ----------
    fusion_island_cost : ArrayLike
        Cost of the fusion island, in US dollars of 2010.
    fusion_island_volume : ArrayLike
        Volume of the cylinder that encloses the coils, in m^3. A negative value
        gives ``nan``. At zero the slope of the cost is infinite, and the derivative
        is returned as zero.
    thermal_power : ArrayLike
        Thermal power of the plant, in W. A negative value gives ``nan``. At zero the
        slope of the cost is infinite, and the derivative is returned as zero.
    net_electric_power : ArrayLike
        Net electric power of the plant, in W.

    Returns
    -------
    Array
        The direct capital cost, in US dollars of 2010, with the broadcast shape of
        the arguments.

    Notes
    -----
    With the powers in MW and the volume in m^3, in millions of dollars [1]_,

    .. math::

        C_\mathrm{direct} = 1.15 \left[
            \left( 900 + 900\, \frac{P_\mathrm{net}}{1200} \right)
            \left( \frac{P_\mathrm{thermal}}{4150} \right)^{0.6}
            + 839 \left( \frac{V_\mathrm{island}}{5100} \right)^{0.67}
            + C_\mathrm{island} \right].

    The first term is the balance of plant, about half of which is the turbines and
    their equipment and grows with the electric power. The second is the reactor
    building with its hot cells, vacuum systems, power supplies and cryogenic
    systems. The factor 1.15 is a contingency, as [2]_ calls it in an equation of the
    same form for the costs of 1983. [1]_ states no range for these scalings.

    References
    ----------
    .. [1] J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion
       Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, Eq. (A.11).
    .. [2] J. Sheffield et al., "Cost assessment of a generic magnetic fusion reactor",
       ORNL/TM-9311, Oak Ridge National Laboratory (1986), Eq. (3.6),
       https://www.osti.gov/servlets/purl/6086979.

    Examples
    --------
    A fusion island of 6 billion dollars and 20000 m^3 in a plant of 3.7 GW thermal
    and 1 GW net electric power:

    >>> import bforge
    >>> float(bforge.direct_capital_cost(6e9, 2e4, 3.7e9, 1e9))
    1.10816e+10
    """

    def _cost(island_cost: Array, island_volume: Array, thermal: Array, electric: Array) -> Array:
        """Direct capital cost of arguments at which it has a value, in dollars."""
        balance_of_plant = (
            _BALANCE_OF_PLANT_COST
            * (1.0 + electric / _REFERENCE_ELECTRIC_POWER)
            * _thermal_power_factor(thermal)
        )
        island_volume_ratio = island_volume / _REFERENCE_ISLAND_VOLUME
        # The power has an infinite slope at zero, where zero is returned for it.
        buildings = _BUILDING_COST * guarded(
            lambda volume: volume**_ISLAND_VOLUME_EXPONENT,
            island_volume_ratio > 0.0,
            island_volume_ratio,
            hold=True,
        )
        return _CONTINGENCY_FACTOR * (balance_of_plant + buildings + island_cost)

    return guarded_formula(
        _cost, fusion_island_cost, fusion_island_volume, thermal_power, net_electric_power
    )


def capital_cost(
    direct_capital_cost: ArrayLike,
    capitalization_factor: ArrayLike,
    construction_time: ArrayLike,
) -> Array:
    r"""Capital cost of a plant, with the charges that its construction time adds.

    Parameters
    ----------
    direct_capital_cost : ArrayLike
        Direct capital cost, in US dollars of 2010.
    capitalization_factor : ArrayLike
        Factor for the interest paid during construction, in constant dollars,
        dimensionless. It is an input. The source tabulates 1.063 for 5 years of
        construction, 1.075 for 6, 1.087 for 7, 1.099 for 8, 1.111 for 9 and 1.123
        for 10.
    construction_time : ArrayLike
        Time the plant takes to build, in s.

    Returns
    -------
    Array
        The capital cost, in US dollars of 2010, with the broadcast shape of the
        arguments.

    Notes
    -----
    With the construction time :math:`Y` in years [1]_,

    .. math::

        C_\mathrm{capital} = C_\mathrm{direct}\, f_\mathrm{CAP}
            \left( 1 + 0.5\, \frac{Y}{8} \right),

    where the last factor is the indirect charges, the costs of the owner. [1]_
    states no range for it.

    References
    ----------
    .. [1] J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion
       Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, Eqs. (A.21) and (A.22)
       and Table A.I.

    Examples
    --------
    Ten billion dollars built in 6 years:

    >>> import bforge
    >>> float(bforge.capital_cost(1e10, 1.075, 6 * bforge.YEAR))
    1.47812e+10
    """
    return guarded_formula(
        lambda direct_cost, factor, time: direct_cost * factor * _indirect_charge_factor(time),
        direct_capital_cost,
        capitalization_factor,
        construction_time,
    )


def operating_cost(
    blanket_volume: ArrayLike,
    neutron_wall_load: ArrayLike,
    installed_heating_power: ArrayLike,
    net_electric_power: ArrayLike,
    plant_availability: ArrayLike,
    blanket_fluence_limit: ArrayLike,
    fixed_charge_rate: ArrayLike,
    capitalization_factor: ArrayLike,
    construction_time: ArrayLike,
) -> Array:
    r"""Cost per time of running a plant: replacements, operations and maintenance.

    Parameters
    ----------
    blanket_volume : ArrayLike
        Volume of the first wall and the blanket, in m^3.
    neutron_wall_load : ArrayLike
        Neutron power per area of first wall, in W/m^2. With the average load the
        blanket is replaced when its average part is used up, as in the source. With
        the peak load all of it is replaced as often as its most loaded part.
    installed_heating_power : ArrayLike
        Heating power that the heating systems can deliver to the plasma, in W.
    net_electric_power : ArrayLike
        Net electric power of the plant, in W. A negative value gives ``nan``. At zero
        the slope of the cost is infinite, and the derivative is returned as zero.
    plant_availability : ArrayLike
        Fraction of the time that the plant runs at full power, dimensionless.
    blanket_fluence_limit : ArrayLike
        Neutron energy per area of first wall that the blanket withstands before it
        is replaced, in J/m^2. The source takes 15 MW yr/m^2, which is 4.73e14
        J/m^2. Zero gives ``inf`` or ``nan``.
    fixed_charge_rate : ArrayLike
        Fraction of the capital cost charged per time, in 1/s. The source takes 0.078
        per year, which is ``0.078 / YEAR``.
    capitalization_factor : ArrayLike
        Factor for the interest paid during construction, dimensionless, as in
        `capital_cost`.
    construction_time : ArrayLike
        Time the plant takes to build, in s.

    Returns
    -------
    Array
        The operating cost, in US dollars of 2010 per s, with the broadcast shape of
        the arguments.

    Notes
    -----
    A blanket that withstands the fluence :math:`F` lasts the time
    :math:`T = F / (f_\mathrm{av}\, q)` under the wall load :math:`q` at the
    availability :math:`f_\mathrm{av}`, and one blanket, of cost
    :math:`C_\mathrm{blanket}` at 0.75 million dollars per m^3, is bought in each such
    time. A tenth of the cost :math:`C_\mathrm{heating}` of the heating systems, at
    5.3 million dollars per MW, is spent on them again each year of 8760 hours,
    `YEAR`. Both carry the capital charges of a year, the factor
    :math:`m = 1 + F_\mathrm{CR} f_\mathrm{CAP} f_\mathrm{IND}` with the fixed charge
    rate per year and the indirect charges :math:`f_\mathrm{IND}` of `capital_cost`.
    Miscellaneous replacements and fuel cost 7.5 million dollars per year, and
    operations and maintenance grow with the square root of the electric power in
    MW [1]_:

    .. math::

        C_\mathrm{operating} = m\, \frac{C_\mathrm{blanket}}{T}
            + 0.1\, m\, C_\mathrm{heating} + 7.5
            + 108 \left( \frac{P_\mathrm{net}}{1200} \right)^{0.5},

    in millions of dollars per year. The replacement of the divertor targets, Eq.
    (A.16) of the source, is left out, and so is its charge for connecting a very
    large plant to the grid, Eq. (A.19). [1]_ states no range for these costs.

    References
    ----------
    .. [1] J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion
       Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, Eqs. (A.14), (A.15) and
       (A.18) and the text between them.

    Examples
    --------
    Miscellaneous replacements, operations and maintenance of a plant of 1200 MW,
    115.5 million dollars per year:

    >>> import bforge
    >>> rate = bforge.operating_cost(
    ...     0.0, 1e6, 0.0, 1.2e9, 0.8, 4.73e14, 0.078 / bforge.YEAR, 1.075, 6 * bforge.YEAR
    ... )
    >>> float(rate * bforge.YEAR)
    1.155e+08
    """

    def _cost(
        volume: Array,
        wall_load: Array,
        heating_power: Array,
        electric_power: Array,
        availability: Array,
        fluence_limit: Array,
        charge_rate: Array,
        capitalization: Array,
        time: Array,
    ) -> Array:
        """Operating cost of arguments at which it has a value, in dollars per s."""
        capital_charge_factor = 1.0 + (
            charge_rate * YEAR * capitalization * _indirect_charge_factor(time)
        )
        # The fluence that the blanket takes per time, as a product: a quotient of the
        # limit by it would divide by zero where the plant does not run or has no wall
        # load.
        fluence_rate = availability * wall_load
        blanket_replacement = _BLANKET_UNIT_COST * volume * fluence_rate / fluence_limit
        heating_replacement = _HEATING_REPLACEMENT_RATE * _HEATING_UNIT_COST * heating_power
        electric_power_ratio = electric_power / _REFERENCE_ELECTRIC_POWER
        # The root has an infinite slope at zero, where zero is returned for it.
        maintenance = _MAINTENANCE_COST_RATE * guarded(
            jnp.sqrt, electric_power_ratio > 0.0, electric_power_ratio, hold=True
        )
        return (
            capital_charge_factor * (blanket_replacement + heating_replacement)
            + _MISCELLANEOUS_COST_RATE
            + maintenance
        )

    return guarded_formula(
        _cost,
        blanket_volume,
        neutron_wall_load,
        installed_heating_power,
        net_electric_power,
        plant_availability,
        blanket_fluence_limit,
        fixed_charge_rate,
        capitalization_factor,
        construction_time,
    )


def cost_of_electricity(
    capital_cost: ArrayLike,
    operating_cost: ArrayLike,
    net_electric_power: ArrayLike,
    fixed_charge_rate: ArrayLike,
    plant_availability: ArrayLike,
) -> Array:
    r"""Cost of the electric energy that a plant delivers.

    Parameters
    ----------
    capital_cost : ArrayLike
        Capital cost of the plant, in US dollars of 2010.
    operating_cost : ArrayLike
        Cost per time of running the plant, in US dollars of 2010 per s.
    net_electric_power : ArrayLike
        Net electric power of the plant, in W. Zero gives ``inf`` or ``nan``.
    fixed_charge_rate : ArrayLike
        Fraction of the capital cost charged per time, in 1/s. The source takes 0.078
        per year, which is ``0.078 / YEAR``.
    plant_availability : ArrayLike
        Fraction of the time that the plant runs at full power, dimensionless. Zero
        gives ``inf`` or ``nan``.

    Returns
    -------
    Array
        The cost of electricity, in US dollars of 2010 per J, with the broadcast shape
        of the arguments. Multiply by `MEGAWATT_HOUR` for dollars per MWh, which is
        the mill/kWh of the source. It is negative for a plant that uses more
        electric power than it generates.

    Notes
    -----
    The capital is paid for at the fixed charge rate, and the cost per time is spread
    over the energy delivered in that time [1]_:

    .. math::

        \mathrm{COE} = \frac{C_\mathrm{capital} F_\mathrm{CR} + C_\mathrm{operating}}
            {P_\mathrm{net}\, f_\mathrm{av}} + 0.5\ \mathrm{mill/kWh},

    where the last term is a charge for decommissioning. [1]_ states no range for
    it.

    References
    ----------
    .. [1] J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion
       Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, Eq. (A.20).

    Examples
    --------
    Fifteen billion dollars at 7.8% per year and 200 million dollars
    per year of operation, for 1 GW at an availability of 75%, in dollars per MWh:

    >>> import bforge
    >>> cost = bforge.cost_of_electricity(
    ...     1.5e10, 2e8 / bforge.YEAR, 1e9, 0.078 / bforge.YEAR, 0.75
    ... )
    >>> float(cost * bforge.MEGAWATT_HOUR)
    209.02
    """

    def _cost(
        capital: Array,
        operating: Array,
        electric_power: Array,
        charge_rate: Array,
        availability: Array,
    ) -> Array:
        """Cost of electricity of arguments at which it has a value, in dollars per J."""
        cost_rate = capital * charge_rate + operating
        return cost_rate / (electric_power * availability) + _DECOMMISSIONING_CHARGE

    # A plant that delivers an infinite power, as one of the plant's models returns for a
    # heating without efficiency, costs the decommissioning charge alone, whatever the
    # other arguments are.
    delivered_power = jnp.asarray(net_electric_power, dtype=jnp.float64) * jnp.asarray(
        plant_availability, dtype=jnp.float64
    )
    return guarded_formula(
        _cost,
        capital_cost,
        operating_cost,
        net_electric_power,
        fixed_charge_rate,
        plant_availability,
        is_smooth=jnp.isfinite(delivered_power),
    )


def _thermal_power_factor(thermal_power: ArrayLike) -> Array:
    """Compute the factor by which a cost grows with the thermal power of a plant.

    Parameters
    ----------
    thermal_power : ArrayLike
        Thermal power of the plant, in W.

    Returns
    -------
    Array
        The thermal power over 4150 MW, to the power 0.6, dimensionless. At zero its
        slope is infinite, and its derivative is zero.
    """
    thermal_power_ratio = jnp.asarray(thermal_power, dtype=jnp.float64) / _REFERENCE_THERMAL_POWER
    return guarded(
        lambda thermal: thermal**_THERMAL_POWER_EXPONENT,
        thermal_power_ratio > 0.0,
        thermal_power_ratio,
        hold=True,
    )


def _indirect_charge_factor(construction_time: ArrayLike) -> Array:
    """Compute the factor by which the indirect charges raise a capital cost.

    Parameters
    ----------
    construction_time : ArrayLike
        Time the plant takes to build, in s.

    Returns
    -------
    Array
        One plus half of the construction time over 8 years, dimensionless.
    """
    return 1.0 + jnp.asarray(construction_time, dtype=jnp.float64) / _INDIRECT_CHARGE_TIME
