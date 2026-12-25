"""Protection of a coil against a quench: discharge time, hot spot and current density."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.lax import stop_gradient
from numpy.typing import ArrayLike

from bforge._guard import guarded, guarded_formula, none_is_nan
from bforge.conductor import (
    HIGHEST_HELIUM_TEMPERATURE,
    LOWEST_HELIUM_TEMPERATURE,
    PIECE_TEMPERATURES,
    copper_heat_capacity,
    copper_resistivity,
    helium_heat_capacity,
)

# The integral over the temperature is taken piece by piece between the temperatures at
# which a property changes from one polynomial to the next, with this many Gauss-Legendre
# points in the logarithm of the temperature on each piece.
_QUADRATURE_ORDER = 8
_QUADRATURE_NODES, _QUADRATURE_WEIGHTS = np.polynomial.legendre.leggauss(_QUADRATURE_ORDER)
_LOG_PIECE_TEMPERATURES = np.log(PIECE_TEMPERATURES)

# Halvings of the interval that holds the hot-spot temperature. The interval is at most
# ln(300 / 3.6) = 4.4 in the logarithm of the temperature, so that 60 halvings bring it
# below the spacing of the floats there.
_BISECTION_STEPS = 60

# A heating counts as reaching 300 K, the upper edge of the properties, when it is above
# the heating that reaches 300 K by at most this many machine epsilons of it.
# `quench_current_density_limit` and `hot_spot_temperature` each take that heating as a
# sum of 304 terms that are not negative, 8 on each of 38 pieces. The sum is taken in
# another order for another shape of the arguments, and two orders differ by 303
# epsilons at most. The two functions then go from the heating to a current density and
# back in six rounded operations, a division, a square root, a division, a product, a
# square and a product, whose errors add up to 4.5 epsilons at most. That is 307.5, and
# the rest is for the terms, which a compiled function may round differently.
_EDGE_TOLERANCE = 512.0 * float(np.finfo(np.float64).eps)

# The two ends of the interval, and the arguments of `_hot_spot_root`.
_BisectionState = tuple[Array, Array, tuple[Array, ...]]


def dump_time(
    stored_magnetic_energy: ArrayLike,
    coil_count: ArrayLike,
    conductor_current: ArrayLike,
    dump_voltage: ArrayLike,
) -> Array:
    r"""Time constant with which a coil set is discharged after a quench.

    Parameters
    ----------
    stored_magnetic_energy : ArrayLike
        Magnetic energy stored in the coil set, in J.
    coil_count : ArrayLike
        Number of coils, each discharged into a resistor of its own, dimensionless.
        Zero gives ``inf`` or ``nan``.
    conductor_current : ArrayLike
        Current in the conductor, that of one turn of a coil, in A. Zero gives ``inf``
        or ``nan``.
    dump_voltage : ArrayLike
        Largest voltage across one coil during the discharge, in V, which its
        insulation has to withstand: that at the start. It has the sign of the
        current. Zero gives ``inf`` or ``nan``.

    Returns
    -------
    Array
        The time in which the current falls by a factor of e, in s, with the broadcast
        shape of the arguments. It is negative where the voltage and the current have
        opposite signs, which no discharge has.

    Notes
    -----
    A coil of inductance :math:`L` that carries the current :math:`I` and is switched
    onto a resistance :math:`R` far above its own loses its current as
    :math:`\exp(-t / \tau)` with :math:`\tau = L / R`, and has the voltage
    :math:`U = I R` across it at the start. With the stored energy
    :math:`W / N = L I^2 / 2` of one of :math:`N` coils, that is [1]_ [2]_

    .. math::

        \tau = \frac{2 W}{N\, U\, I}.

    The coils are taken to share the energy equally. The current is that of one turn:
    a coil of :math:`n` turns in series has :math:`n` times the voltage of one turn at
    the same :math:`\tau`.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (50) and (52).
    .. [2] M. Kovari et al., "PROCESS: a systems code for fusion power plants -
       Part 2: Engineering", Fusion Eng. Des. 104, 9 (2016),
       DOI 10.1016/j.fusengdes.2016.01.007, Eq. (24).

    Examples
    --------
    Fifty coils that store 130 GJ, wound of a conductor of 180 kA and discharged at
    3 kV:

    >>> import bforge
    >>> float(bforge.dump_time(130e9, 50, 180e3, 3e3))
    9.62963
    """
    # Coils without number, voltage or current beyond any bound discharge at once: the
    # time is zero there, and so is its slope.
    discharge_power = (
        jnp.asarray(coil_count, dtype=jnp.float64)
        * jnp.asarray(dump_voltage, dtype=jnp.float64)
        * jnp.asarray(conductor_current, dtype=jnp.float64)
    )
    return guarded_formula(
        lambda energy, count, voltage, current: 2.0 * energy / (count * voltage * current),
        stored_magnetic_energy,
        coil_count,
        dump_voltage,
        conductor_current,
        is_smooth=jnp.isfinite(discharge_power),
    )


def quench_current_density_limit(
    dump_time: ArrayLike,
    quench_detection_time: ArrayLike,
    conductor_temperature: ArrayLike,
    hot_spot_temperature_limit: ArrayLike,
    copper_fraction: ArrayLike,
    helium_fraction: ArrayLike,
    superconductor_fraction: ArrayLike,
    residual_resistivity_ratio: ArrayLike,
    peak_coil_field: ArrayLike,
) -> Array:
    r"""Largest superconductor current density that a conductor survives a quench with.

    Counting the helium is optimistic: in a quench its pressure rises and drives it
    out of the conductor. A ``helium_fraction`` of zero gives the conservative limit,
    that of the copper alone.

    Parameters
    ----------
    dump_time : ArrayLike
        Time constant with which the current is discharged, in s.
    quench_detection_time : ArrayLike
        Time from the quench to the start of the discharge, during which the conductor
        carries its full current, in s.
    conductor_temperature : ArrayLike
        Temperature of the conductor before the quench, in K. A value below 3.6 K or
        above 300 K gives ``nan``, whatever the other arguments are.
    hot_spot_temperature_limit : ArrayLike
        Highest temperature that the conductor may reach, in K. A value above 300 K
        gives ``nan``, and one at or below ``conductor_temperature`` gives zero, or
        ``nan`` where the sum of the times of the Returns is zero. The slope of the
        limit is infinite where the two temperatures are equal, and its derivatives are
        returned as zero there.
    copper_fraction : ArrayLike
        Fraction of the winding pack cross-section that is copper, dimensionless. Zero
        gives a limit of zero, or ``nan`` where the sum of the times of the Returns is
        zero. Where ``helium_fraction`` is zero too, the derivative with respect to
        the copper fraction is there the slope from above. With helium that slope is
        infinite, and the derivative is returned as zero.
    helium_fraction : ArrayLike
        Fraction of the winding pack cross-section that is helium, dimensionless.
    superconductor_fraction : ArrayLike
        Fraction of the winding pack cross-section that is superconductor,
        dimensionless. Zero gives ``inf`` or ``nan``.
    residual_resistivity_ratio : ArrayLike
        Resistivity of the copper at 273 K over that at 4 K, both without a field,
        dimensionless. It is that of the copper as it is at the quench, after its
        irradiation. Zero gives a limit of zero. The slope with respect to the ratio is
        infinite there, and the derivative is returned as zero.
    peak_coil_field : ArrayLike
        Magnetic field strength at the conductor, in T, which is taken to stay through
        the discharge. Either sign gives the same limit.

    Returns
    -------
    Array
        The current density in the superconductor before the quench at which the hot
        spot reaches ``hot_spot_temperature_limit``, in A/m^2, with the broadcast shape
        of the arguments. It does not depend on the direction of the current. It is
        ``inf`` where the sum :math:`\tau / 2 + t_d` of the times is zero, as where
        both times are zero, and ``nan`` where that sum is negative. Where the
        conductor may not warm, because ``hot_spot_temperature_limit`` is at or below
        ``conductor_temperature`` or ``copper_fraction`` is zero, it is ``nan`` for a
        sum of zero, and zero for a negative sum as for a positive one.

    Notes
    -----
    Where a conductor has turned normal, its current flows in the copper and heats
    it. With no heat leaving the place, with the copper and the helium at one
    temperature :math:`T` and with the fractions :math:`f` of the winding pack, the
    current density :math:`J_\mathrm{Cu}(t)` in the copper warms them as [1]_

    .. math::

        \eta_\mathrm{Cu}(T)\, J_\mathrm{Cu}^2\, dt
        = \left[ C_\mathrm{Cu}(T) + \frac{f_\mathrm{He}}{f_\mathrm{Cu}}
          C_\mathrm{He}(T) \right] dT,

    with the resistivity :math:`\eta_\mathrm{Cu}` of `copper_resistivity` and the heat
    capacities per volume of `copper_heat_capacity` and `helium_heat_capacity`. The
    current stays for the detection time :math:`t_d` and then decays as
    :math:`\exp(-t / \tau)`, so that the integral of its square over the time is
    :math:`t_d + \tau / 2` times its starting value. The conductor reaches
    :math:`T_\mathrm{max}` from :math:`T_0` where the current density over the winding
    pack is [1]_

    .. math::

        J_\mathrm{WP} = \sqrt{ \frac{f_\mathrm{Cu} \left( f_\mathrm{Cu}\, q_\mathrm{Cu}
            + f_\mathrm{He}\, q_\mathrm{He} \right)}{\tau / 2 + t_d} }, \qquad
        q_i = \int_{T_0}^{T_\mathrm{max}} \frac{C_i}{\eta_\mathrm{Cu}}\, dT,

    and this function returns :math:`J_\mathrm{WP} / f_\mathrm{sc}`, to compare with
    `superconductor_current_density`. Eqs. (53) and (B.14) of [1]_ print a further factor
    :math:`\eta` beside the time. Eq. (B.13), which (B.14) rewrites, does not have it, and
    neither has this function. Eq. (53) also leaves out :math:`t_d`.

    The heat capacity of the superconductor, which [1]_ and [2]_ add, is left out, as
    are those of the steel and the insulation: the limit is lower without them. The
    integrals are sums of eight Gauss-Legendre points on each interval between two
    temperatures at which a property changes its polynomial.

    The properties are taken from 3.6 K to 300 K, the rows of the table of helium that
    `helium_heat_capacity` holds, at the accuracy that each states. Section 11 of
    ``docs/validation.md`` says what the model leaves out and compares it with the
    PROCESS code.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (53) and Eqs. (B.1) to (B.14).
    .. [2] M. Kovari et al., "PROCESS: a systems code for fusion power plants -
       Part 2: Engineering", Fusion Eng. Des. 104, 9 (2016),
       DOI 10.1016/j.fusengdes.2016.01.007, Eqs. (20) to (23).

    Examples
    --------
    A winding pack that is 34% copper, 21% helium and 15% superconductor, at 4.2 K and
    12 T, discharged in 10 s after 3 s and allowed to reach 150 K:

    >>> import bforge
    >>> limit = bforge.quench_current_density_limit(
    ...     10.0, 3.0, 4.2, 150.0, 0.34, 0.21, 0.15, 100.0, 12.0
    ... )
    >>> float(limit)
    2.2625e+08
    """
    arguments = (
        dump_time,
        quench_detection_time,
        conductor_temperature,
        hot_spot_temperature_limit,
        copper_fraction,
        helium_fraction,
        superconductor_fraction,
        residual_resistivity_ratio,
        peak_coil_field,
    )
    # An argument that is nan passes no derivative on, and neither does a field that is not
    # finite, for which the limit is nan.
    is_defined = none_is_nan(*arguments) & jnp.isfinite(
        jnp.asarray(peak_coil_field, dtype=jnp.float64)
    )
    return guarded(_limit_of_numbers, is_defined, *arguments, hold=True)


def _limit_of_numbers(
    dump_time: Array,
    quench_detection_time: Array,
    conductor_temperature: Array,
    hot_spot_temperature_limit: Array,
    copper_fraction: Array,
    helium_fraction: Array,
    superconductor_fraction: Array,
    residual_resistivity_ratio: Array,
    peak_coil_field: Array,
) -> Array:
    """Compute `quench_current_density_limit`, whose arguments and units these are.

    Parameters
    ----------
    dump_time : Array
        Time constant of the discharge, in s.
    quench_detection_time : Array
        Time from the quench to the start of the discharge, in s.
    conductor_temperature : Array
        Temperature of the conductor before the quench, in K.
    hot_spot_temperature_limit : Array
        Highest temperature that the conductor may reach, in K.
    copper_fraction : Array
        Fraction of the winding pack that is copper, dimensionless.
    helium_fraction : Array
        Fraction of the winding pack that is helium, dimensionless.
    superconductor_fraction : Array
        Fraction of the winding pack that is superconductor, dimensionless.
    residual_resistivity_ratio : Array
        Resistivity of the copper at 273 K over that at 4 K, dimensionless.
    peak_coil_field : Array
        Magnetic field strength at the conductor, in T.

    Returns
    -------
    Array
        The limit on the current density in the superconductor, in A/m^2, with the
        broadcast shape of the arguments.
    """
    # Outside the range of the properties the integral is taken over a stand-in, so that
    # neither the value nor its derivatives are nan, and the result replaced by nan.
    is_in_range = _is_in_property_range(conductor_temperature) & (
        hot_spot_temperature_limit <= HIGHEST_HELIUM_TEMPERATURE
    )
    finite_temperature = jnp.where(is_in_range, conductor_temperature, LOWEST_HELIUM_TEMPERATURE)
    # Where the conductor may not warm, the integral ends where it begins, so that the
    # logarithm of a limit of 0 K or below is not taken.
    may_warm = is_in_range & (hot_spot_temperature_limit > conductor_temperature)
    heating_time = _heating_time(dump_time, quench_detection_time)
    # Without helium the limit is the copper fraction times the limit of copper alone, and
    # has a finite slope where there is no copper. There it is taken in that form, from the
    # heating of copper alone, because the root below returns a slope of zero.
    is_without_conductor = (
        (copper_fraction == 0.0) & (helium_fraction == 0.0) & (heating_time > 0.0)
    )
    heating = _quench_heating(
        finite_temperature,
        jnp.where(may_warm, hot_spot_temperature_limit, finite_temperature),
        jnp.where(is_without_conductor, 1.0, copper_fraction),
        helium_fraction,
        residual_resistivity_ratio,
        peak_coil_field,
    )

    def _current_density_limit(heat: Array, time: Array, fraction: Array) -> Array:
        """Limit on the current density in the superconductor for a heating, in A/m^2."""
        squared_current_density = heat / time
        is_zero = squared_current_density == 0.0
        return jnp.where(is_zero, 0.0, jnp.sqrt(squared_current_density)) / fraction

    # The square root has an infinite slope at zero, where the limit is zero, and the
    # quotients are undefined for a time or a fraction of zero.
    limit = guarded(
        _current_density_limit,
        (heating > 0.0)
        & (heating_time > 0.0)
        & jnp.isfinite(heating_time)
        & (superconductor_fraction != 0.0),
        heating,
        heating_time,
        superconductor_fraction,
    )
    # The product has the limit of copper alone as its derivative, which must be finite.
    # Without superconductor it is not: the limit is then nan, and is put in by a choice.
    has_slope = is_without_conductor & jnp.isfinite(limit)
    limit = guarded(jnp.multiply, has_slope, copper_fraction, stop_gradient(limit), otherwise=limit)
    limit = jnp.where(is_without_conductor & ~has_slope, jnp.nan, limit)
    return jnp.where(is_in_range, limit, jnp.nan)


def hot_spot_temperature(
    superconductor_current_density: ArrayLike,
    dump_time: ArrayLike,
    quench_detection_time: ArrayLike,
    conductor_temperature: ArrayLike,
    copper_fraction: ArrayLike,
    helium_fraction: ArrayLike,
    superconductor_fraction: ArrayLike,
    residual_resistivity_ratio: ArrayLike,
    peak_coil_field: ArrayLike,
) -> Array:
    r"""Temperature that the place of a quench reaches when no heat leaves it.

    Counting the helium is optimistic: in a quench its pressure rises and drives it
    out of the conductor. A ``helium_fraction`` of zero gives the conservative
    temperature, that of the copper alone.

    Parameters
    ----------
    superconductor_current_density : ArrayLike
        Current density in the superconductor before the quench, in A/m^2. Either sign
        gives the same temperature, and zero gives ``conductor_temperature``.
    dump_time : ArrayLike
        Time constant with which the current is discharged, in s.
    quench_detection_time : ArrayLike
        Time from the quench to the start of the discharge, during which the conductor
        carries its full current, in s.
    conductor_temperature : ArrayLike
        Temperature of the conductor before the quench, in K. A value below 3.6 K or
        above 300 K gives ``nan``.
    copper_fraction : ArrayLike
        Fraction of the winding pack cross-section that is copper, dimensionless. Zero
        gives ``nan`` where there is a current.
    helium_fraction : ArrayLike
        Fraction of the winding pack cross-section that is helium, dimensionless.
    superconductor_fraction : ArrayLike
        Fraction of the winding pack cross-section that is superconductor,
        dimensionless.
    residual_resistivity_ratio : ArrayLike
        Resistivity of the copper at 273 K over that at 4 K, both without a field,
        dimensionless. It is that of the copper as it is at the quench, after its
        irradiation.
    peak_coil_field : ArrayLike
        Magnetic field strength at the conductor, in T, which is taken to stay through
        the discharge. Either sign gives the same temperature.

    Returns
    -------
    Array
        The highest temperature of the conductor, in K, with the broadcast shape of
        the arguments. It is ``nan`` where it would be above 300 K, where the table of
        helium that is taken ends, and where the sum :math:`\tau / 2 + t_d` of the
        times is negative. It is 300 K where the right side of the equation of the
        Notes exceeds the value that reaches 300 K by at most 512 machine epsilons of
        it, an allowance for the rounding between this function and
        `quench_current_density_limit`, so that the limit for 300 K gives 300 K.

    Notes
    -----
    This is the inverse of `quench_current_density_limit`, which states the heat
    balance and its sources [1]_: the temperature :math:`T_\mathrm{max}` at which

    .. math::

        f_\mathrm{Cu} \int_{T_0}^{T_\mathrm{max}}
        \frac{f_\mathrm{Cu}\, C_\mathrm{Cu} + f_\mathrm{He}\, C_\mathrm{He}}
             {\eta_\mathrm{Cu}}\, dT
        = \left( f_\mathrm{sc}\, J_\mathrm{sc} \right)^2
          \left( \frac{\tau}{2} + t_d \right)

    for the current density :math:`J_\mathrm{sc}` in the superconductor. The left side
    rises with :math:`T_\mathrm{max}`, so that the equation has one root, which is
    found by halving the interval from :math:`T_0` to 300 K sixty times in the
    logarithm of the temperature. The derivatives of the temperature are those of the
    root, by the implicit function theorem, and not those of the halvings.

    The properties are taken from 3.6 K to 300 K, the rows of the table of helium that
    `helium_heat_capacity` holds, at the accuracy that each states. A plant does not
    compute this quantity itself, because it is ``nan`` beyond that range:
    `quench_current_density_limit` is the limit to constrain a design with.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eqs. (B.1) to (B.14).

    Examples
    --------
    A winding pack that is 34% copper, 21% helium and 15% superconductor, at 4.2 K and
    12 T, with 1.5e8 A/m^2 in its superconductor, discharged in 10 s after 3 s:

    >>> import bforge
    >>> hot_spot = bforge.hot_spot_temperature(
    ...     1.5e8, 10.0, 3.0, 4.2, 0.34, 0.21, 0.15, 100.0, 12.0
    ... )
    >>> float(hot_spot)
    67.8034
    """
    arguments = (
        superconductor_current_density,
        dump_time,
        quench_detection_time,
        conductor_temperature,
        copper_fraction,
        helium_fraction,
        superconductor_fraction,
        residual_resistivity_ratio,
        peak_coil_field,
    )
    # An argument that is nan passes no derivative on, and neither does a current density,
    # a discharge time or a field that is not finite, for which the temperature is nan.
    is_defined = none_is_nan(*arguments) & jnp.isfinite(
        jnp.asarray(superconductor_current_density, dtype=jnp.float64)
        * jnp.asarray(dump_time, dtype=jnp.float64)
        * jnp.asarray(peak_coil_field, dtype=jnp.float64)
    )
    return guarded(_hot_spot_of_numbers, is_defined, *arguments, hold=True)


def _hot_spot_of_numbers(
    superconductor_current_density: Array,
    dump_time: Array,
    quench_detection_time: Array,
    conductor_temperature: Array,
    copper_fraction: Array,
    helium_fraction: Array,
    superconductor_fraction: Array,
    residual_resistivity_ratio: Array,
    peak_coil_field: Array,
) -> Array:
    """Compute `hot_spot_temperature`, whose arguments and units these are.

    Parameters
    ----------
    superconductor_current_density : Array
        Current density in the superconductor before the quench, in A/m^2.
    dump_time : Array
        Time constant of the discharge, in s.
    quench_detection_time : Array
        Time from the quench to the start of the discharge, in s.
    conductor_temperature : Array
        Temperature of the conductor before the quench, in K.
    copper_fraction : Array
        Fraction of the winding pack that is copper, dimensionless.
    helium_fraction : Array
        Fraction of the winding pack that is helium, dimensionless.
    superconductor_fraction : Array
        Fraction of the winding pack that is superconductor, dimensionless.
    residual_resistivity_ratio : Array
        Resistivity of the copper at 273 K over that at 4 K, dimensionless.
    peak_coil_field : Array
        Magnetic field strength at the conductor, in T.

    Returns
    -------
    Array
        The highest temperature of the conductor, in K, with the broadcast shape of
        the arguments.
    """
    winding_pack_current_density = superconductor_current_density * superconductor_fraction
    # Outside the range of the properties the equation is solved from a stand-in, so that
    # neither the value nor its derivatives are nan, and the result replaced by nan.
    is_in_range = _is_in_property_range(conductor_temperature)
    heating, finite_temperature, *conductor = jnp.broadcast_arrays(
        winding_pack_current_density
        * winding_pack_current_density
        * _heating_time(dump_time, quench_detection_time),
        jnp.where(is_in_range, conductor_temperature, LOWEST_HELIUM_TEMPERATURE),
        copper_fraction,
        helium_fraction,
        residual_resistivity_ratio,
        peak_coil_field,
    )
    largest_heating = _quench_heating(
        finite_temperature, jnp.asarray(HIGHEST_HELIUM_TEMPERATURE), *conductor
    )
    hot_spot = _hot_spot_root(heating, finite_temperature, *conductor)
    reaches_at_most_the_edge = heating <= largest_heating * (1.0 + _EDGE_TOLERANCE)
    return jnp.where(is_in_range & (heating >= 0.0) & reaches_at_most_the_edge, hot_spot, jnp.nan)


def _heating_time(dump_time: ArrayLike, quench_detection_time: ArrayLike) -> Array:
    """Time for which the full current would heat a conductor as its discharge does.

    Parameters
    ----------
    dump_time : ArrayLike
        Time constant with which the current is discharged, in s.
    quench_detection_time : ArrayLike
        Time from the quench to the start of the discharge, in s.

    Returns
    -------
    Array
        The integral over the time of the squared current, over its starting value, in
        s: the detection time plus half the time constant.
    """
    return 0.5 * jnp.asarray(dump_time, dtype=jnp.float64) + jnp.asarray(
        quench_detection_time, dtype=jnp.float64
    )


def _is_in_property_range(temperature: Array) -> Array:
    """Whether a conductor cooled by helium has all of its properties at a temperature.

    Parameters
    ----------
    temperature : Array
        Temperature of the conductor, in K.

    Returns
    -------
    Array
        True from 3.6 K to 300 K, the rows of the table of helium that are taken.
    """
    return (temperature >= LOWEST_HELIUM_TEMPERATURE) & (temperature <= HIGHEST_HELIUM_TEMPERATURE)


def _quench_heating_rate(
    temperature: Array,
    copper_fraction: Array,
    helium_fraction: Array,
    residual_resistivity_ratio: Array,
    peak_coil_field: Array,
) -> Array:
    """Heating that warms a conductor by one kelvin, per volume of winding pack.

    Parameters
    ----------
    temperature : Array
        Temperature of the conductor, in K, from 3.6 K to 300 K.
    copper_fraction : Array
        Fraction of the winding pack cross-section that is copper, dimensionless.
    helium_fraction : Array
        Fraction of the winding pack cross-section that is helium, dimensionless.
    residual_resistivity_ratio : Array
        Resistivity of the copper at 273 K over that at 4 K, dimensionless.
    peak_coil_field : Array
        Magnetic field strength at the conductor, in T.

    Returns
    -------
    Array
        The squared current density over the winding pack times the time that warm the
        conductor by one kelvin, in A^2 s/(m^4 K), with the broadcast shape of the
        arguments: the derivative of `_quench_heating` with respect to its upper
        temperature.
    """
    heat_capacity = copper_fraction * copper_heat_capacity(
        temperature
    ) + helium_fraction * helium_heat_capacity(temperature)
    return (
        copper_fraction
        * heat_capacity
        / copper_resistivity(temperature, residual_resistivity_ratio, peak_coil_field)
    )


def _quench_heating(
    lower_temperature: Array,
    upper_temperature: Array,
    copper_fraction: Array,
    helium_fraction: Array,
    residual_resistivity_ratio: Array,
    peak_coil_field: Array,
) -> Array:
    """Heating that warms a conductor from one temperature to another.

    Parameters
    ----------
    lower_temperature : Array
        Temperature of the conductor before the quench, in K, from 3.6 K to 300 K.
    upper_temperature : Array
        Temperature that the conductor reaches, in K, at most 300 K. A value below
        ``lower_temperature`` is taken as that temperature.
    copper_fraction : Array
        Fraction of the winding pack cross-section that is copper, dimensionless.
    helium_fraction : Array
        Fraction of the winding pack cross-section that is helium, dimensionless.
    residual_resistivity_ratio : Array
        Resistivity of the copper at 273 K over that at 4 K, dimensionless.
    peak_coil_field : Array
        Magnetic field strength at the conductor, in T.

    Returns
    -------
    Array
        The integral over the time of the squared current density over the winding pack
        that warms the conductor so, in A^2 s/m^4, with the broadcast shape of the
        arguments.
    """
    log_lower = jnp.log(lower_temperature)[..., None]
    log_upper = jnp.maximum(jnp.log(upper_temperature)[..., None], log_lower)
    # The temperatures between two pieces are cut to the range of the integral, so that a
    # piece outside it has no width. The first piece begins at the lower temperature
    # itself and the last one ends at the upper temperature itself. Were these two cut
    # against the first and the last temperature of the pieces, as the others are, the
    # derivatives of the integral with respect to an end at 3.6 K or at 300 K would be
    # half of what they are, because JAX halves the derivative of a cut where it ties.
    inner = jnp.clip(jnp.asarray(_LOG_PIECE_TEMPERATURES[1:-1]), log_lower, log_upper)
    end_shape = (*inner.shape[:-1], 1)
    piece_lower = jnp.concatenate([jnp.broadcast_to(log_lower, end_shape), inner], axis=-1)
    piece_upper = jnp.concatenate([inner, jnp.broadcast_to(log_upper, end_shape)], axis=-1)
    half_width = 0.5 * (piece_upper - piece_lower)[..., None]
    log_temperature = 0.5 * (piece_upper + piece_lower)[..., None] + half_width * jnp.asarray(
        _QUADRATURE_NODES
    )
    # The exponential of the logarithm of an end of the range can lie just outside it.
    temperature = jnp.clip(
        jnp.exp(log_temperature), LOWEST_HELIUM_TEMPERATURE, HIGHEST_HELIUM_TEMPERATURE
    )
    heating_rate = _quench_heating_rate(
        temperature,
        copper_fraction[..., None, None],
        helium_fraction[..., None, None],
        residual_resistivity_ratio[..., None, None],
        peak_coil_field[..., None, None],
    )
    # dT = T d(ln T).
    return jnp.sum(
        half_width * jnp.asarray(_QUADRATURE_WEIGHTS) * heating_rate * temperature, axis=(-2, -1)
    )


def _bisection_step(_: int, state: _BisectionState) -> _BisectionState:
    """Halve the interval that holds the hot-spot temperature.

    Parameters
    ----------
    _ : int
        Index of the halving, which is not used.
    state : tuple
        The logarithms of the two ends of the interval, with the temperatures in K, and
        the arguments of `_hot_spot_root`.

    Returns
    -------
    tuple
        The state with the half of the interval that holds the root.
    """
    log_lower, log_upper, arguments = state
    heating, lower_temperature, *conductor = arguments
    log_middle = 0.5 * (log_lower + log_upper)
    is_below_root = _quench_heating(lower_temperature, jnp.exp(log_middle), *conductor) < heating
    return (
        jnp.where(is_below_root, log_middle, log_lower),
        jnp.where(is_below_root, log_upper, log_middle),
        arguments,
    )


@jax.custom_jvp
def _hot_spot_root(
    heating: Array,
    lower_temperature: Array,
    copper_fraction: Array,
    helium_fraction: Array,
    residual_resistivity_ratio: Array,
    peak_coil_field: Array,
) -> Array:
    """Temperature to which a given heating warms a conductor.

    The derivative of this function is that of the root of its equation, by the
    implicit function theorem, and not that of the halvings that find it.

    Parameters
    ----------
    heating : Array
        Integral over the time of the squared current density over the winding pack, in
        A^2 s/m^4.
    lower_temperature : Array
        Temperature of the conductor before the quench, in K, from 3.6 K to 300 K.
    copper_fraction : Array
        Fraction of the winding pack cross-section that is copper, dimensionless.
    helium_fraction : Array
        Fraction of the winding pack cross-section that is helium, dimensionless.
    residual_resistivity_ratio : Array
        Resistivity of the copper at 273 K over that at 4 K, dimensionless.
    peak_coil_field : Array
        Magnetic field strength at the conductor, in T.

    Returns
    -------
    Array
        The upper temperature at which `_quench_heating` equals ``heating``, in K, with
        the shape of the arguments, which all have the same shape. It is the lower
        temperature itself for a heating at or below zero and 300 K itself for one
        beyond the heating that reaches 300 K, so that it never lies outside the range
        of the properties.
    """
    log_lowest = jnp.log(lower_temperature)
    log_highest = jnp.full_like(lower_temperature, np.log(HIGHEST_HELIUM_TEMPERATURE))
    initial_state: _BisectionState = (
        log_lowest,
        log_highest,
        (
            heating,
            lower_temperature,
            copper_fraction,
            helium_fraction,
            residual_resistivity_ratio,
            peak_coil_field,
        ),
    )
    log_lower, log_upper, _ = jax.lax.fori_loop(0, _BISECTION_STEPS, _bisection_step, initial_state)
    root = jnp.exp(0.5 * (log_lower + log_upper))
    # An end that no halving moved is closer to the root than the next float. The root is
    # then that end, and not the exponential of its logarithm, which can lie beside it.
    root = jnp.where(log_upper == log_highest, HIGHEST_HELIUM_TEMPERATURE, root)
    return jnp.where(log_lower == log_lowest, lower_temperature, root)


@_hot_spot_root.defjvp
def _hot_spot_root_jvp(
    primals: tuple[Array, Array, Array, Array, Array, Array],
    tangents: tuple[Array, Array, Array, Array, Array, Array],
) -> tuple[Array, Array]:
    """Differentiate the root of the equation for the hot-spot temperature.

    Parameters
    ----------
    primals : tuple of Array
        The arguments of `_hot_spot_root`.
    tangents : tuple of Array
        The rates at which they change.

    Returns
    -------
    tuple[Array, Array]
        The root and the rate at which it changes. The equation is
        ``Q(T_0, T, c) = heating`` for the conductor ``c``, so the rate is that of
        ``heating`` less that of ``Q`` at a fixed ``T``, over the derivative of ``Q``
        with respect to ``T``. The derivative of ``Q`` with respect to ``T_0`` is the
        integrand there with a minus sign, also where the root is ``T_0``. Without
        copper ``Q`` is zero at every ``T``, and the rate is that of ``T_0``, which
        the root is where ``heating`` is zero. Where it is not, the rate is not that
        of the root, and `hot_spot_temperature` replaces the root by ``nan``.
    """
    heating, lower_temperature, *conductor = primals
    heating_rate, lower_rate, *conductor_rates = tangents
    root = _hot_spot_root(heating, lower_temperature, *conductor)

    def heating_to_the_root(*varied_conductor: Array) -> Array:
        """Heating that warms a conductor to the root, as the conductor changes.

        Parameters
        ----------
        *varied_conductor : Array
            The fractions of copper and of helium, the residual resistivity ratio and
            the field in T.

        Returns
        -------
        Array
            The value of `_quench_heating` up to the root, in A^2 s/m^4.
        """
        return _quench_heating(lower_temperature, root, *varied_conductor)

    _, rate_with_the_conductor = jax.jvp(
        heating_to_the_root, tuple(conductor), tuple(conductor_rates)
    )
    rate_with_the_lower_end = -_quench_heating_rate(lower_temperature, *conductor) * lower_rate
    slope_at_the_root = _quench_heating_rate(root, *conductor)
    is_without_copper = slope_at_the_root == 0.0
    root_rate = (heating_rate - rate_with_the_lower_end - rate_with_the_conductor) / jnp.where(
        is_without_copper, 1.0, slope_at_the_root
    )
    return root, jnp.where(is_without_copper, lower_rate, root_rate)
