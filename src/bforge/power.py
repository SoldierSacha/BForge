"""Power balance of a fusion power plant, from fusion power to net electric power."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge.constants import DT_ALPHA_ENERGY, DT_FUSION_ENERGY, DT_NEUTRON_ENERGY

# Temperature at which a cryogenic plant rejects its heat, in K, as PROCESS has it.
_ROOM_TEMPERATURE = 293.15


def thermal_power(
    fusion_power: ArrayLike,
    auxiliary_heating_power: ArrayLike,
    blanket_energy_multiplication: ArrayLike,
) -> Array:
    r"""Heat that the plasma and its neutrons deposit in the coolants of a plant.

    Parameters
    ----------
    fusion_power : ArrayLike
        Fusion power of the deuterium-tritium plasma, alpha particles and neutrons
        together, in W.
    auxiliary_heating_power : ArrayLike
        Heating power absorbed by the plasma from outside, in W.
    blanket_energy_multiplication : ArrayLike
        Heat released in the blanket per unit of neutron energy that enters it,
        dimensionless. It exceeds 1 because the reactions of neutrons with lithium
        release energy. With 1 the result is the fusion power plus the heating power.

    Returns
    -------
    Array
        The thermal power, in W, with the broadcast shape of the arguments. The heat
        that the coolant pumps add is not included: see `gross_electric_power`.

    Notes
    -----
    Everything that heats the plasma leaves it again, as radiation and as particles,
    and ends as heat in the first wall and the divertor. The neutrons, with the
    fraction :math:`E_n / E` of the fusion power, 14.03 of 17.59 MeV, are stopped in
    the blanket, where their energy is multiplied by :math:`M` [1]_:

    .. math::

        P_\mathrm{thermal} = M\, \frac{E_n}{E}\, P_\mathrm{fusion}
            + \frac{E_\alpha}{E}\, P_\mathrm{fusion} + P_\mathrm{aux}.

    Every neutron is taken to be stopped in the blanket and every watt to be
    recovered at a temperature that the power conversion can use. Section 1 of
    ``docs/validation.md`` compares it with PROCESS.

    References
    ----------
    .. [1] J. Lion et al., "Stellaris: A high-field quasi-isodynamic stellarator for a
       prototypical fusion power plant", Fusion Eng. Des. 214, 114868 (2025),
       DOI 10.1016/j.fusengdes.2025.114868, Sections 2.1 and 2.8.

    Examples
    --------
    2.7 GW of fusion power with a multiplication of 1.2 and no heating:

    >>> import bforge
    >>> float(bforge.thermal_power(2.7e9, 0.0, 1.2))
    3.13068e+09
    """
    fusion = jnp.asarray(fusion_power, dtype=jnp.float64)
    neutron_heat = (
        jnp.asarray(blanket_energy_multiplication, dtype=jnp.float64)
        * (DT_NEUTRON_ENERGY / DT_FUSION_ENERGY)
        * fusion
    )
    alpha_heat = (DT_ALPHA_ENERGY / DT_FUSION_ENERGY) * fusion
    return neutron_heat + alpha_heat + jnp.asarray(auxiliary_heating_power, dtype=jnp.float64)


def coolant_pumping_power(thermal_power: ArrayLike, coolant_pumping_fraction: ArrayLike) -> Array:
    r"""Power that the pumps of the primary coolants need.

    Parameters
    ----------
    thermal_power : ArrayLike
        Heat that the plasma and its neutrons deposit in the coolants, in W.
    coolant_pumping_fraction : ArrayLike
        Pumping power per unit of heat removed, dimensionless. It belongs to the
        coolant: [1]_ gives 0.0005 for water and 0.085 for helium as defaults.

    Returns
    -------
    Array
        The pumping power, in W, with the broadcast shape of the arguments. It is
        both the electric power that the pumps draw and the heat that they add to the
        coolant: the pumps and their motors are taken to convert electric power into
        the motion of the coolant at an efficiency of 100%. For pumps of a lower
        efficiency, give `net_electric_power` this power divided by that efficiency.

    Notes
    -----
    The pumping power is taken as a fraction of the heat deposited in the coolant
    [1]_,

    .. math::

        P_\mathrm{pump} = f_\mathrm{pump}\, P_\mathrm{thermal}.

    [1]_ applies a fraction to each of the first wall, the breeder zone, the divertor
    and the shield, so that each can have its own coolant. One fraction is exact for a
    plant with a single coolant. For several, where each fraction multiplies the heat
    deposited in its own system, the mean of the fractions weighted by those heats
    gives the same pumping power.

    Section 1 of ``docs/validation.md`` compares it with PROCESS.

    References
    ----------
    .. [1] M. Kovari et al., "PROCESS: a systems code for fusion power plants -
       Part 2: Engineering", Fusion Eng. Des. 104, 9 (2016),
       DOI 10.1016/j.fusengdes.2016.01.007, Section 7.1.

    Examples
    --------
    >>> import bforge
    >>> float(bforge.coolant_pumping_power(3e9, 0.03))
    9e+07
    """
    return jnp.asarray(coolant_pumping_fraction, dtype=jnp.float64) * jnp.asarray(
        thermal_power, dtype=jnp.float64
    )


def gross_electric_power(
    thermal_power: ArrayLike, coolant_pumping_power: ArrayLike, thermal_efficiency: ArrayLike
) -> Array:
    r"""Electric power that the power conversion of a plant generates.

    Parameters
    ----------
    thermal_power : ArrayLike
        Heat that the plasma and its neutrons deposit in the coolants, in W.
    coolant_pumping_power : ArrayLike
        Power that the coolant pumps add to the coolant as heat, in W.
    thermal_efficiency : ArrayLike
        Electric power generated per unit of heat, dimensionless. It is an input.
        Where the heat of the divertor is used, [2]_ gives 0.31 for a blanket cooled by
        water and :math:`0.411 - 0.339 f` for one cooled by helium, with :math:`f` the
        fraction of the heat that goes to the divertor. Its value of 0.411 for helium
        holds only where the heat of the divertor is discarded and left out of the heat
        that the efficiency multiplies.

    Returns
    -------
    Array
        The gross electric power, in W, with the broadcast shape of the arguments,
        before any of it is used by the plant itself.

    Notes
    -----
    The work of the pumps ends as heat in the coolant, which the power conversion
    receives with the rest [1]_:

    .. math::

        P_\mathrm{gross} = \eta_\mathrm{thermal}
            \left( P_\mathrm{thermal} + P_\mathrm{pump} \right).

    References
    ----------
    .. [1] UKAEA, PROCESS systems code, ``component_thermal_powers`` and
       ``plant_electric_production`` in ``process/models/power.py``,
       https://github.com/ukaea/PROCESS at commit ``ab6f6ab7``.
    .. [2] M. Kovari et al., "PROCESS: a systems code for fusion power plants -
       Part 2: Engineering", Fusion Eng. Des. 104, 9 (2016),
       DOI 10.1016/j.fusengdes.2016.01.007, Table 3.

    Examples
    --------
    >>> import bforge
    >>> float(bforge.gross_electric_power(3e9, 9e7, 0.4))
    1.236e+09
    """
    heat = jnp.asarray(thermal_power, dtype=jnp.float64) + jnp.asarray(
        coolant_pumping_power, dtype=jnp.float64
    )
    return jnp.asarray(thermal_efficiency, dtype=jnp.float64) * heat


def heating_electric_power(
    auxiliary_heating_power: ArrayLike, heating_efficiency: ArrayLike
) -> Array:
    r"""Electric power that the heating systems of a plant draw.

    Parameters
    ----------
    auxiliary_heating_power : ArrayLike
        Heating power absorbed by the plasma, in W.
    heating_efficiency : ArrayLike
        Power absorbed by the plasma per unit of electric power drawn, dimensionless.
        Zero gives ``inf`` or ``nan``.

    Returns
    -------
    Array
        The electric power of the heating systems, in W, with the broadcast shape of
        the arguments. It has the sign of the heating power: for a plasma that needs
        none, give zero and not the negative power that `auxiliary_heating_power`
        returns for a plasma heated by more than it loses.

    Notes
    -----
    The electric power is the power delivered over the efficiency from the wall plug
    to the plasma [1]_,

    .. math::

        P_\mathrm{heating,\,electric} = \frac{P_\mathrm{aux}}{\eta_\mathrm{heating}}.

    References
    ----------
    .. [1] UKAEA, PROCESS systems code, ``st_heat`` in
       ``process/models/stellarator/heating.py``,
       https://github.com/ukaea/PROCESS at commit ``ab6f6ab7``.

    Examples
    --------
    >>> import bforge
    >>> float(bforge.heating_electric_power(5e7, 0.5))
    1e+08
    """
    return jnp.asarray(auxiliary_heating_power, dtype=jnp.float64) / jnp.asarray(
        heating_efficiency, dtype=jnp.float64
    )


def cryogenic_electric_power(
    cryogenic_heat_load: ArrayLike,
    conductor_temperature: ArrayLike,
    cryogenic_efficiency: ArrayLike,
) -> Array:
    r"""Electric power that a cryogenic plant draws to keep the coils cold.

    Parameters
    ----------
    cryogenic_heat_load : ArrayLike
        Heat that reaches the cold parts of the coils and must be removed at the
        conductor temperature, in W. It is an input: the heat conducted and radiated
        to the coils, the heat of the current leads and the nuclear heating are not
        computed yet. An optimization therefore sees a cryogenic power that does not
        change with the size of the coils or the thickness of the shield.
    conductor_temperature : ArrayLike
        Temperature at which the heat is removed, in K. Unlike a plasma temperature
        it is not given as an energy. Zero gives ``inf`` or ``nan``.
    cryogenic_efficiency : ArrayLike
        Work of an ideal refrigerator per unit of electric power that the plant
        draws, dimensionless. It is an input; the PROCESS code takes 0.13 for
        superconducting coils. Zero gives ``inf`` or ``nan``.

    Returns
    -------
    Array
        The electric power of the cryogenic plant, in W, with the broadcast shape of
        the arguments. A conductor temperature above 293.15 K gives a negative power
        with no meaning.

    Notes
    -----
    A reversible refrigerator that moves the heat :math:`Q` from the temperature
    :math:`T` to the room temperature :math:`T_0` needs the work
    :math:`Q\, (T_0 - T) / T` (Carnot). A real plant reaches the fraction
    :math:`\eta` of that ideal [1]_:

    .. math::

        P_\mathrm{cryogenic} = \frac{Q}{\eta}\, \frac{T_0 - T}{T},

    with :math:`T_0` = 293.15 K.

    References
    ----------
    .. [1] UKAEA, PROCESS systems code, ``calculate_cryo_loads`` in
       ``process/models/power.py``, https://github.com/ukaea/PROCESS at commit ``ab6f6ab7``.

    Examples
    --------
    100 kW removed at 4.5 K by a plant that reaches 13% of the ideal:

    >>> import bforge
    >>> float(bforge.cryogenic_electric_power(1e5, 4.5, 0.13))
    4.93419e+07
    """
    temperature = jnp.asarray(conductor_temperature, dtype=jnp.float64)
    ideal_work = (
        jnp.asarray(cryogenic_heat_load, dtype=jnp.float64)
        * (_ROOM_TEMPERATURE - temperature)
        / temperature
    )
    return ideal_work / jnp.asarray(cryogenic_efficiency, dtype=jnp.float64)


def net_electric_power(
    gross_electric_power: ArrayLike,
    heating_electric_power: ArrayLike,
    coolant_pumping_power: ArrayLike,
    cryogenic_electric_power: ArrayLike,
    base_electric_power: ArrayLike,
) -> Array:
    r"""Electric power that a plant delivers after supplying its own systems.

    Parameters
    ----------
    gross_electric_power : ArrayLike
        Electric power generated, in W.
    heating_electric_power : ArrayLike
        Electric power of the plasma heating systems, in W.
    coolant_pumping_power : ArrayLike
        Electric power of the coolant pumps, in W.
    cryogenic_electric_power : ArrayLike
        Electric power of the cryogenic plant, in W.
    base_electric_power : ArrayLike
        Electric power of everything else, in W: the tritium plant, the vacuum pumps,
        the power supplies of the coils and the buildings. It is an input.

    Returns
    -------
    Array
        The net electric power, in W, with the broadcast shape of the arguments. It
        is negative for a plant that uses more than it generates.

    Notes
    -----
    The power recirculated to the plant itself is the sum of its loads, and [1]_

    .. math::

        P_\mathrm{net} = P_\mathrm{gross} - P_\mathrm{heating,\,electric}
            - P_\mathrm{pump} - P_\mathrm{cryogenic} - P_\mathrm{base}.

    References
    ----------
    .. [1] UKAEA, PROCESS systems code, ``plant_electric_production`` in
       ``process/models/power.py``, https://github.com/ukaea/PROCESS at commit ``ab6f6ab7``.

    Examples
    --------
    >>> import bforge
    >>> float(bforge.net_electric_power(1.4e9, 3e7, 1.2e8, 1.3e8, 1.6e8))
    9.6e+08
    """
    recirculating_power = (
        jnp.asarray(heating_electric_power, dtype=jnp.float64)
        + jnp.asarray(coolant_pumping_power, dtype=jnp.float64)
        + jnp.asarray(cryogenic_electric_power, dtype=jnp.float64)
        + jnp.asarray(base_electric_power, dtype=jnp.float64)
    )
    return jnp.asarray(gross_electric_power, dtype=jnp.float64) - recirculating_power
