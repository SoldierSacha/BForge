"""Neutron load on the first wall and neutron fluence that reaches the coils."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge.constants import DT_FUSION_ENERGY, DT_NEUTRON_ENERGY

_MEGAWATT = 1.0e6

# Fit to ITER shielding calculations of 1990, as PROCESS has it: fast neutrons per m^2
# and second at the superconductor for a wall load of 1 MW/m^2 and no shielding, the
# factor PROCESS applies to it, and the attenuation per m of steel shield.
_ITER90_FLUENCE_RATE = 2.19e18
_ITER90_FLUENCE_FACTOR = 4.0
_ITER90_FLUENCE_ATTENUATION = 13.24


def neutron_wall_load(
    fusion_power: ArrayLike, first_wall_area: ArrayLike, wall_load_peaking: ArrayLike
) -> Array:
    r"""Power per area that fusion neutrons carry through the first wall.

    Parameters
    ----------
    fusion_power : ArrayLike
        Fusion power of the deuterium-tritium plasma, alpha particles and neutrons
        together, in W.
    first_wall_area : ArrayLike
        Area of the first wall, in m^2. Zero gives ``inf`` or ``nan``.
    wall_load_peaking : ArrayLike
        Ratio of the largest load on the wall to the average, dimensionless. With 1
        the result is the average load.

    Returns
    -------
    Array
        The neutron wall load, in W/m^2, with the broadcast shape of the arguments. It
        has the sign of the product of the arguments.

    Notes
    -----
    A deuterium-tritium reaction gives the fraction :math:`E_n / E` of its energy to
    the neutron, 14.03 of 17.59 MeV, and the neutrons leave the plasma. Spread over
    the wall area :math:`A`, the largest load is

    .. math::

        q = f_\mathrm{peak}\, \frac{E_n}{E}\, \frac{P_\mathrm{fusion}}{A},

    with the peaking factor :math:`f_\mathrm{peak}` of the configuration [1]_, which
    is 1.6 in the HELIAS configurations distributed with PROCESS [2]_. Every neutron
    is counted as crossing the wall: none is lost through ports or to the divertor.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (32) and Section 3.6.
    .. [2] UKAEA, PROCESS systems code, ``neutron_peakfactor`` in
       ``process/models/stellarator/preset_config.py``,
       https://github.com/ukaea/PROCESS.

    Examples
    --------
    The average load of 3 GW of fusion power on a wall of 2000 m^2:

    >>> import bforge
    >>> float(bforge.neutron_wall_load(3e9, 2000.0, 1.0))
    1.1963e+06
    """
    neutron_power = (DT_NEUTRON_ENERGY / DT_FUSION_ENERGY) * jnp.asarray(
        fusion_power, dtype=jnp.float64
    )
    return (
        jnp.asarray(wall_load_peaking, dtype=jnp.float64)
        * neutron_power
        / jnp.asarray(first_wall_area, dtype=jnp.float64)
    )


def coil_neutron_fluence(
    neutron_wall_load: ArrayLike,
    first_wall_thickness: ArrayLike,
    blanket_thickness: ArrayLike,
    shield_thickness: ArrayLike,
    coil_case_thickness: ArrayLike,
    full_power_time: ArrayLike,
) -> Array:
    r"""Fast-neutron fluence that reaches the superconductor of the coils.

    Parameters
    ----------
    neutron_wall_load : ArrayLike
        Neutron wall load where the coil is nearest, in W/m^2.
    first_wall_thickness : ArrayLike
        Thickness of the first wall, in m.
    blanket_thickness : ArrayLike
        Thickness of the breeding blanket, in m.
    shield_thickness : ArrayLike
        Thickness of the neutron shield, in m.
    coil_case_thickness : ArrayLike
        Thickness of the coil case on the side facing the plasma, in m.
    full_power_time : ArrayLike
        Time the plant runs at this wall load over the life of the coils, in s.

    Returns
    -------
    Array
        The fluence of fast neutrons at the winding pack, in neutrons per m^2, with
        the broadcast shape of the arguments. The arguments are not checked: a
        negative thickness raises the fluence.

    Notes
    -----
    This is a fit for thick steel shields, and it overestimates thin ones. Behind
    the total thickness :math:`d` of the four layers, after the time :math:`t`,

    .. math::

        \Phi = 4 \times 2.19 \times 10^{18}\; q\, t\, e^{-13.24\, d},

    in neutrons per m^2, with the wall load :math:`q` in MW/m^2, :math:`t` in s and
    :math:`d` in m [1]_. The source describes it only as an exponential fit to ITER
    data of 1990 for a stainless steel shield, with no further reference, and
    applies it to the first wall and the blanket as if they were steel. The vacuum
    vessel is not counted.

    The fit holds only where it was made, behind most of a metre of shield. Without
    any shield it gives 8.76e18 neutrons per m^2 and second for 1 MW/m^2, twenty
    times the 4.4e17 neutrons of 14 MeV that carry that load. It is included
    because the shield thickness of a design needs a lower limit: constrain this
    fluence to at most what the superconductor tolerates, which is of the order of
    1e22 neutrons per m^2 for Nb3Sn.

    References
    ----------
    .. [1] UKAEA, PROCESS systems code, ``sc_tf_coil_nuclear_heating_iter90`` in
       ``process/models/stellarator/stellarator.py``,
       https://github.com/ukaea/PROCESS.

    Examples
    --------
    One full-power year at 1 MW/m^2 behind 0.9 m of wall, blanket, shield and case:

    >>> import bforge
    >>> float(bforge.coil_neutron_fluence(1e6, 0.05, 0.45, 0.34, 0.06, bforge.YEAR))
    1.8461e+21
    """
    shielding_thickness = (
        jnp.asarray(first_wall_thickness, dtype=jnp.float64)
        + jnp.asarray(blanket_thickness, dtype=jnp.float64)
        + jnp.asarray(shield_thickness, dtype=jnp.float64)
        + jnp.asarray(coil_case_thickness, dtype=jnp.float64)
    )
    wall_load_in_megawatts = jnp.asarray(neutron_wall_load, dtype=jnp.float64) / _MEGAWATT
    return (
        _ITER90_FLUENCE_FACTOR
        * _ITER90_FLUENCE_RATE
        * wall_load_in_megawatts
        * jnp.asarray(full_power_time, dtype=jnp.float64)
        * jnp.exp(-_ITER90_FLUENCE_ATTENUATION * shielding_thickness)
    )
