"""Resistivity and heat capacity of the copper and the helium of a superconducting cable."""

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.lax import stop_gradient
from numpy.typing import ArrayLike
from scipy.interpolate import PchipInterpolator

from bforge._guard import guarded, none_is_nan

# Fit of the resistivity of copper, NIST Monograph 177, Eq. (8-1), in SI units: the
# resistivity at 273 K in ohm m, from which the residual resistivity follows, and the
# constants P1 to P7 of the equation. The sources print the exponent of the denominator
# as P2 + P4, a misprint for P2 - P4.
_COPPER_RESISTIVITY_AT_273_K = 15.53e-9
_COPPER_IDEAL_COEFFICIENT = 1.171e-17
_COPPER_IDEAL_EXPONENT = 4.49
_COPPER_SATURATION_COEFFICIENT = 3.841e10
_COPPER_SATURATION_EXPONENT = _COPPER_IDEAL_EXPONENT - 1.14
_COPPER_SATURATION_TEMPERATURE = 50.0
_COPPER_SATURATION_POWER = 6.428
_COPPER_MATTHIESSEN_DEVIATION = 0.4531
_COPPER_REFERENCE_TEMPERATURE = 273.0

# Fit of the transverse magnetoresistance of copper, NIST Monograph 177, Eq. (8-7): the
# coefficients, from the constant up, of the polynomial in log10(B S) that gives the
# log10 of the rise, with B in T. The fit has its smallest value where log10(B S) is
# the one real root of the derivative of the polynomial, and it is applied from there up.
# Below, the rise is that smallest value times the square of B S over its value there.
_KOHLER_COEFFICIENTS = (-2.662, 0.3168, 0.6229, -0.1839, 0.01827)
_KOHLER_POLYNOMIAL = np.polynomial.Polynomial(_KOHLER_COEFFICIENTS)
_KOHLER_STATIONARY_POINTS = _KOHLER_POLYNOMIAL.deriv().roots()
_KOHLER_SMALLEST_LOG_FIELD_PRODUCT = float(
    _KOHLER_STATIONARY_POINTS[np.isreal(_KOHLER_STATIONARY_POINTS)].real.min()
)
_KOHLER_SMALLEST_FIELD_PRODUCT = 10.0**_KOHLER_SMALLEST_LOG_FIELD_PRODUCT
_KOHLER_SMALLEST_RISE = 10.0 ** float(_KOHLER_POLYNOMIAL(_KOHLER_SMALLEST_LOG_FIELD_PRODUCT))

# Heat capacity of copper per mole, White and Collocott (1984). Eq. (1): coefficients of
# T, T^3, ..., T^11 in mJ/(mol K), for a mole of 63.54 g, up to 25 K. Table 3: for each
# cubic spline the temperature in K at which it starts and its four coefficients, from
# the constant up, in J/(mol K) for the argument (T - T_start) / 100 K; the last ends at
# 1300 K. The density at 293 K, in kg/m^3, is that of Table 1.1 of NIST Monograph 177.
_COPPER_MOLAR_MASS = 63.54e-3
_COPPER_DENSITY = 8.94e3
_COPPER_LOWEST_TEMPERATURE = 1.0
_COPPER_JOIN_TEMPERATURE = 25.0
_COPPER_HIGHEST_TEMPERATURE = 1300.0
_COPPER_LOW_TEMPERATURE_COEFFICIENTS = (
    6.9434e-1,
    4.7548e-2,
    1.6314e-6,
    9.4786e-8,
    -1.3639e-10,
    5.3898e-14,
)
_COPPER_SPLINE_STARTS = np.array([25.0, 29.0, 44.73, 69.2, 139.46, 200.0, 330.0, 1237.5])
_COPPER_SPLINE_COEFFICIENTS = np.array(
    [
        [0.96297, 12.4259, 39.90450, 64.76260],
        [1.528, 15.9290, 47.67600, -89.74840],
        [4.864, 24.2660, 5.32370, -29.05100],
        [10.695, 21.6530, -16.00300, 5.24250],
        [19.827, 6.9300, -4.95240, 1.87360],
        [22.623, 2.9936, -1.54960, 0.37240],
        [24.714, 0.8526, -0.09737, 0.00873],
        [30.960, 1.2433, 0.14040, 1.50800],
    ]
)

# Helium-4 at 0.600 MPa, NIST Technical Note 1334 (revised 1998), Appendix B, p. 64, as
# printed: temperature in K, density in kg/m^3 and specific heat at constant pressure in
# J/(g K).
_HELIUM_TEMPERATURES = np.array(
    [
        *(3.6, 3.9, 4.2, 4.5, 4.8, 5.0, 5.1, 5.3, 5.5, 6.0, 6.5, 7.0, 8.0, 9.0, 10.0, 12.0),
        *(15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0),
        *(180.0, 200.0, 220.0, 240.0, 260.0, 280.0, 300.0),
    ]
)
_HELIUM_DENSITIES = np.array(
    [
        *(148.8, 146.1, 143.1, 139.6, 135.7, 132.7, 131.2, 127.8, 124.0, 112.2, 95.65, 76.99),
        *(52.91, 41.12, 34.24, 26.27, 19.91, 14.45, 11.44, 9.491, 7.109, 5.693, 4.751, 3.572),
        *(2.863, 2.389, 2.050, 1.795, 1.597, 1.438, 1.308, 1.199, 1.107, 1.029, 0.9602),
    ]
)
_HELIUM_SPECIFIC_HEATS = np.array(
    [
        *(2.779, 3.098, 3.415, 3.757, 4.152, 4.464, 4.639, 5.040, 5.529, 7.386, 10.32, 11.37),
        *(9.249, 7.757, 6.980, 6.253, 5.813, 5.526, 5.401, 5.335, 5.269, 5.239, 5.223, 5.207),
        *(5.201, 5.197, 5.196, 5.194, 5.194, 5.193, 5.193, 5.193, 5.193, 5.193, 5.193),
    ]
)
_HELIUM_LOG_TEMPERATURES = np.log(_HELIUM_TEMPERATURES)
# Coefficients of the monotone cubics through the logarithms of the two columns against
# the logarithm of the temperature, from the cubic term down, one column for each
# interval between two rows.
_HELIUM_LOG_DENSITY_CUBICS = PchipInterpolator(
    _HELIUM_LOG_TEMPERATURES, np.log(_HELIUM_DENSITIES)
).c
_HELIUM_LOG_SPECIFIC_HEAT_CUBICS = PchipInterpolator(
    _HELIUM_LOG_TEMPERATURES, np.log(1.0e3 * _HELIUM_SPECIFIC_HEATS)
).c

# Temperatures between which a conductor cooled by helium has all of its properties: the
# rows of the table of helium that are taken.
LOWEST_HELIUM_TEMPERATURE = float(_HELIUM_TEMPERATURES[0])
HIGHEST_HELIUM_TEMPERATURE = float(_HELIUM_TEMPERATURES[-1])

# Temperatures between those two at which a property changes from one piece to the
# next, so that an integral over the temperature is taken piece by piece.
PIECE_TEMPERATURES = np.union1d(
    _HELIUM_TEMPERATURES,
    _COPPER_SPLINE_STARTS[_COPPER_SPLINE_STARTS < HIGHEST_HELIUM_TEMPERATURE],
)


def copper_resistivity(
    conductor_temperature: ArrayLike,
    residual_resistivity_ratio: ArrayLike,
    peak_coil_field: ArrayLike,
) -> Array:
    r"""Electrical resistivity of copper in a transverse magnetic field.

    Parameters
    ----------
    conductor_temperature : ArrayLike
        Temperature of the copper, in K. Zero gives the residual resistivity, where
        the derivative is the slope from above, which is zero, and a negative value
        gives ``nan``.
    residual_resistivity_ratio : ArrayLike
        Resistivity of the copper at 273 K over that at 4 K, both without a field,
        dimensionless: the higher, the purer the copper. Zero gives ``inf``, with the
        sign of the zero.
    peak_coil_field : ArrayLike
        Magnetic field strength at the copper, in T, taken to be perpendicular to the
        current. Either sign gives the same resistivity.

    Returns
    -------
    Array
        The resistivity, in ohm m, with the broadcast shape of the arguments.

    Notes
    -----
    Without a field the resistivity is the sum of that of the impurities and defects,
    :math:`\rho_0`, of that of the lattice, :math:`\rho_i`, and of a term for the
    deviation from Matthiessen's rule [1]_ [2]_:

    .. math::

        \rho(T) &= \rho_0 + \rho_i + \frac{P_7\, \rho_i\, \rho_0}{\rho_i + \rho_0},
        \qquad \rho_0 = \frac{15.53\ \mathrm{n\Omega\,m}}{RRR}, \\
        \rho_i &= \frac{P_1 T^{P_2}}
                  {1 + P_1 P_3\, T^{P_2 - P_4} \exp\left[-(P_5 / T)^{P_6}\right]},

    with, for a resistivity in ohm m and a temperature in K, :math:`P_1` = 1.171e-17,
    :math:`P_2` = 4.49, :math:`P_3` = 3.841e10, :math:`P_4` = 1.14, :math:`P_5` = 50,
    :math:`P_6` = 6.428 and :math:`P_7` = 0.4531. Both sources print the exponent
    :math:`P_2 - P_4` as :math:`P_2 + P_4`, and name a further term :math:`\rho_c`
    that they do not give and that is left out: Section 11.1 of ``docs/validation.md``.

    A transverse field of strength :math:`B` raises the resistivity to
    :math:`\rho\, (1 + \Delta\rho / \rho)`, with [1]_

    .. math::

        \log_{10} \frac{\Delta\rho}{\rho} = -2.662 + 0.3168\, x + 0.6229\, x^2
            - 0.1839\, x^3 + 0.01827\, x^4, \qquad
        x = \log_{10} \frac{B\, \rho(273\ \mathrm{K})}{\rho(T)},

    for a field in T, where both resistivities are those of the first equation. This
    fit does not vanish without a field: it is smallest, 0.002, where
    :math:`B \rho(273\ \mathrm{K}) / \rho(T)` is 0.59 T, and rises again below. It is
    applied down to that point. Below it the rise is that smallest value times the
    square of :math:`B \rho(273\ \mathrm{K}) / \rho(T)` over 0.59 T, because the
    magnetoresistance of a simple metal goes as the square of a weak field and depends
    on the field through that product alone [3]_. This continuation is a choice of this
    package and not of [1]_. With it the resistivity is continuous and has no rise
    without a field, and its derivative with respect to the field steps where the fit
    begins.

    The source states the first fit from 2 to 900 K, within 15% of measurements on
    coppers of a residual resistivity ratio of 19 to 1530. It gives the measurements of
    the magnetoresistance as up to 10 T and from 4 to 130 K, with a small amount at room
    temperature, and draws the second fit for
    :math:`B \rho(273\ \mathrm{K}) / \rho(T)` from 10 T to 2.3e4 T. Both fits are
    extrapolated outside. Section 11.1 of ``docs/validation.md`` compares the equations
    with the figures of the sources and with the PROCESS code.

    References
    ----------
    .. [1] N. J. Simon, E. S. Drexler and R. P. Reed, "Properties of copper and copper
       alloys at cryogenic temperatures", NIST Monograph 177 (1992),
       DOI 10.6028/NIST.MONO.177, Eqs. (8-1) and (8-7).
    .. [2] J. G. Hust and A. B. Lankford, "Thermal conductivity of aluminum, copper,
       iron, and tungsten for temperatures from 1 K to the melting point", NBSIR 84-3007,
       National Bureau of Standards (1984), Eqs. (1.2.3) to (1.2.6) and p. 22.
    .. [3] M. K. Chan et al., "Validity of Kohler's rule in the pseudogap phase of the
       cuprate superconductors", Phys. Rev. Lett. 113, 177005 (2014),
       DOI 10.1103/PhysRevLett.113.177005, arXiv:1402.4472, p. 1: the rule of Kohler
       and the weak-field limit of a simple metal.

    Examples
    --------
    Copper with a residual resistivity ratio of 100 at 20 K, without a field and at
    12 T:

    >>> import bforge
    >>> float(bforge.copper_resistivity(20.0, 100.0, 0.0))
    1.66933e-10
    >>> float(bforge.copper_resistivity(20.0, 100.0, 12.0))
    6.49646e-10
    """

    def _resistivity(temperature: Array, purity: Array, field_strength: Array) -> Array:
        """Resistivity of copper for arguments none of which is nan, in ohm m."""
        residual_resistivity = guarded(
            jnp.divide, purity != 0.0, _COPPER_RESISTIVITY_AT_273_K, purity
        )
        without_field = _copper_resistivity_without_field(temperature, residual_resistivity)
        reference_resistivity = _copper_resistivity_without_field(
            jnp.asarray(_COPPER_REFERENCE_TEMPERATURE), residual_resistivity
        )
        # A resistivity that is not finite is returned as it is: the rise would be a
        # product with it, and a derivative of that product is not finite.
        return guarded(
            _copper_resistivity_in_a_field,
            jnp.isfinite(without_field) & jnp.isfinite(reference_resistivity),
            without_field,
            reference_resistivity,
            field_strength,
            otherwise=stop_gradient(without_field),
        )

    # An argument that is nan passes no derivative on, and neither does a field that is
    # not finite, for which the resistivity is nan.
    arguments = (conductor_temperature, residual_resistivity_ratio, peak_coil_field)
    is_defined = none_is_nan(*arguments) & jnp.isfinite(
        jnp.asarray(peak_coil_field, dtype=jnp.float64)
    )
    return guarded(_resistivity, is_defined, *arguments, hold=True)


def copper_heat_capacity(conductor_temperature: ArrayLike) -> Array:
    r"""Heat capacity of copper per volume, at constant pressure.

    Parameters
    ----------
    conductor_temperature : ArrayLike
        Temperature of the copper, in K. A value below 1 K or above 1300 K gives
        ``nan``.

    Returns
    -------
    Array
        The heat capacity of a volume of copper, in J/(m^3 K), with the shape of the
        argument.

    Notes
    -----
    The heat capacity of a mole of copper is, up to 25 K [1]_,

    .. math::

        C_p = \sum_{i=1}^{6} A_i\, T^{2 i - 1},

    whose first two terms are those of the electrons and of the lattice, and above
    25 K one of eight cubic polynomials in the temperature, each for its own interval,
    which continue that equation with its value and its slope and end at 1300 K (Table
    3 of [1]_). A mole is 63.54 g [1]_, and the density is that at 293 K, 8940 kg/m^3
    [2]_, at every temperature: the mass in a volume of the conductor does not change
    as it warms.

    These are the reference values of the CODATA task group on thermophysical
    properties, for which [1]_ states an error below 1% under 100 K and of about 0.3%
    from 100 to 300 K, with data from 1 K to 1300 K. Section 11.1 of
    ``docs/validation.md`` compares them with the fits of other sources.

    References
    ----------
    .. [1] G. K. White and S. J. Collocott, "Heat capacity of reference materials: Cu
       and W", J. Phys. Chem. Ref. Data 13, 1251 (1984), DOI 10.1063/1.555728, Eq. (1)
       and Tables 2 and 3.
    .. [2] N. J. Simon, E. S. Drexler and R. P. Reed, "Properties of copper and copper
       alloys at cryogenic temperatures", NIST Monograph 177 (1992),
       DOI 10.6028/NIST.MONO.177, Table 1.1.

    Examples
    --------
    At 20 K and at 300 K:

    >>> import bforge
    >>> float(bforge.copper_heat_capacity(20.0))
    65006.2
    >>> float(bforge.copper_heat_capacity(300.0))
    3.43859e+06
    """
    temperature = jnp.asarray(conductor_temperature, dtype=jnp.float64)
    # Outside the range of the source both pieces are evaluated at a stand-in, so that
    # neither the value nor its derivatives overflow, and the result replaced by nan.
    is_in_range = (temperature >= _COPPER_LOWEST_TEMPERATURE) & (
        temperature <= _COPPER_HIGHEST_TEMPERATURE
    )
    finite_temperature = jnp.where(is_in_range, temperature, _COPPER_JOIN_TEMPERATURE)

    squared_temperature = finite_temperature * finite_temperature
    low_temperature_sum = jnp.zeros_like(finite_temperature)
    for coefficient in reversed(_COPPER_LOW_TEMPERATURE_COEFFICIENTS):
        low_temperature_sum = low_temperature_sum * squared_temperature + coefficient
    low_temperature_heat_capacity = 1.0e-3 * finite_temperature * low_temperature_sum

    spline_starts = jnp.asarray(_COPPER_SPLINE_STARTS)
    spline = jnp.clip(
        jnp.searchsorted(spline_starts, finite_temperature, side="right") - 1,
        0,
        len(_COPPER_SPLINE_STARTS) - 1,
    )
    spline_argument = (finite_temperature - spline_starts[spline]) / 100.0
    spline_coefficients = jnp.asarray(_COPPER_SPLINE_COEFFICIENTS)[spline]
    spline_heat_capacity = jnp.zeros_like(finite_temperature)
    for order in reversed(range(_COPPER_SPLINE_COEFFICIENTS.shape[1])):
        spline_heat_capacity = (
            spline_heat_capacity * spline_argument + spline_coefficients[..., order]
        )

    molar_heat_capacity = jnp.where(
        finite_temperature < _COPPER_JOIN_TEMPERATURE,
        low_temperature_heat_capacity,
        spline_heat_capacity,
    )
    return jnp.where(
        is_in_range, molar_heat_capacity * (_COPPER_DENSITY / _COPPER_MOLAR_MASS), jnp.nan
    )


def helium_heat_capacity(conductor_temperature: ArrayLike) -> Array:
    r"""Heat capacity of helium per volume, at a constant pressure of 0.6 MPa.

    Parameters
    ----------
    conductor_temperature : ArrayLike
        Temperature of the helium, in K. A value below 3.6 K or above 300 K gives
        ``nan``.

    Returns
    -------
    Array
        The heat capacity of a volume of helium, in J/(m^3 K), with the shape of the
        argument: its density at that temperature times its specific heat at constant
        pressure.

    Notes
    -----
    The density :math:`\rho` and the specific heat :math:`c_p` of helium-4 are those
    of 35 rows of the isobar of 0.600 MPa, from 3.6 K to 300 K [1]_, and the heat
    capacity is :math:`\rho\, c_p`. Between two rows, the logarithm of
    each is a monotone cubic in the logarithm of the temperature [2]_, which passes
    through every row and has a continuous slope.

    The pressure is above the critical pressure of helium, 0.227 MPa, so there is no
    boiling, but the heat capacity has a peak near 6.5 K that the rows do not resolve:
    Section 11.1 of ``docs/validation.md`` says what the interpolation gives there, and
    how the table compares with a later equation of state. At another pressure the
    heat capacity differs by tens of percent from 6 K up, and above 100 K it is that of
    an ideal gas, :math:`5 p / (2 T)`, proportional to the pressure.

    The helium of a cable that quenches is not held at a constant pressure: its
    pressure rises, and it is driven out of the conductor. The heat that this function
    lets it take up is an upper estimate.

    References
    ----------
    .. [1] V. D. Arp, R. D. McCarty and D. G. Friend, "Thermophysical properties of
       helium-4 from 0.8 to 1500 K with pressures to 2000 MPa", NIST Technical Note 1334
       (revised) (1998), Appendix B, isobar of 0.600 MPa.
    .. [2] F. N. Fritsch and J. Butland, "A method for constructing local monotone
       piecewise cubic interpolants", SIAM J. Sci. Stat. Comput. 5, 300 (1984),
       DOI 10.1137/0905021.

    Examples
    --------
    At 4.2 K, where the table has 143.1 kg/m^3 and 3.415 J/(g K), and at 150 K:

    >>> import bforge
    >>> float(bforge.helium_heat_capacity(4.2))
    488686.5
    >>> float(bforge.helium_heat_capacity(150.0))
    9942.91
    """
    temperature = jnp.asarray(conductor_temperature, dtype=jnp.float64)
    # Outside the rows the cubics are evaluated at a stand-in, so that neither the value
    # nor its derivatives are nan, and the result replaced by nan.
    is_in_range = (temperature >= LOWEST_HELIUM_TEMPERATURE) & (
        temperature <= HIGHEST_HELIUM_TEMPERATURE
    )
    finite_temperature = jnp.where(is_in_range, temperature, LOWEST_HELIUM_TEMPERATURE)
    heat_capacity = _helium_density(finite_temperature) * _helium_specific_heat(finite_temperature)
    return jnp.where(is_in_range, heat_capacity, jnp.nan)


def _copper_resistivity_in_a_field(
    resistivity: Array, reference_resistivity: Array, field_strength: Array
) -> Array:
    """Compute the resistivity of copper in a transverse field from that without one.

    Parameters
    ----------
    resistivity : Array
        Resistivity without a field, in ohm m.
    reference_resistivity : Array
        Resistivity of the same copper at 273 K without a field, in ohm m.
    field_strength : Array
        Magnetic field strength, in T. Either sign gives the same resistivity.

    Returns
    -------
    Array
        The resistivity, in ohm m, with the broadcast shape of the arguments: that
        without a field times one plus the rise of `copper_resistivity`.
    """
    field_product = jnp.abs(field_strength) * reference_resistivity / resistivity
    is_in_fit = field_product >= _KOHLER_SMALLEST_FIELD_PRODUCT

    def _fitted_rise(product: Array) -> Array:
        """Rise of the resistivity by Eq. (8-7), for a field product in T."""
        log_field_product = jnp.log10(product)
        log_rise = jnp.zeros_like(log_field_product)
        for coefficient in reversed(_KOHLER_COEFFICIENTS):
            log_rise = log_rise * log_field_product + coefficient
        return 10.0**log_rise

    weak_field_rise = _KOHLER_SMALLEST_RISE * (field_product / _KOHLER_SMALLEST_FIELD_PRODUCT) ** 2
    # A product that is negative or nan, which a residual resistivity ratio outside its
    # domain gives, has no rise.
    rise = jnp.where(
        (field_product >= 0.0) & ~is_in_fit,
        weak_field_rise,
        guarded(_fitted_rise, is_in_fit, field_product, otherwise=0.0),
    )
    return resistivity * (1.0 + rise)


def _copper_resistivity_without_field(temperature: Array, residual_resistivity: Array) -> Array:
    """Evaluate the fit of the resistivity of copper without a magnetic field.

    Parameters
    ----------
    temperature : Array
        Temperature of the copper, in K.
    residual_resistivity : Array
        Resistivity of the copper at zero temperature, in ohm m.

    Returns
    -------
    Array
        The resistivity, in ohm m, with the broadcast shape of the arguments.
    """

    def _lattice_resistivity(positive_temperature: Array) -> Array:
        """Resistivity of the lattice above 0 K, in ohm m."""
        saturation = (
            _COPPER_IDEAL_COEFFICIENT
            * _COPPER_SATURATION_COEFFICIENT
            * positive_temperature**_COPPER_SATURATION_EXPONENT
            * jnp.exp(
                -(
                    (_COPPER_SATURATION_TEMPERATURE / positive_temperature)
                    ** _COPPER_SATURATION_POWER
                )
            )
        )
        return (
            _COPPER_IDEAL_COEFFICIENT
            * positive_temperature**_COPPER_IDEAL_EXPONENT
            / (1.0 + saturation)
        )

    # The lattice has no resistivity at 0 K, and the powers have no derivative there.
    ideal_resistivity = guarded(
        _lattice_resistivity,
        temperature > 0.0,
        temperature,
        otherwise=jnp.where(temperature == 0.0, 0.0, jnp.nan),
    )

    def _total_resistivity(lattice: Array, residual: Array) -> Array:
        """Sum of the three terms of Eq. (8-1), in ohm m."""
        # P7 rho_i rho_0 / (rho_i + rho_0), written so that an infinite residual
        # resistivity gives P7 rho_i and not infinity over infinity.
        matthiessen_deviation = _COPPER_MATTHIESSEN_DEVIATION * lattice / (lattice / residual + 1.0)
        return residual + lattice + matthiessen_deviation

    return guarded(
        _total_resistivity,
        temperature >= 0.0,
        ideal_resistivity,
        residual_resistivity,
        otherwise=jnp.nan,
    )


def _helium_density(temperature: Array) -> Array:
    """Interpolate the density of helium at 0.6 MPa between the rows of its table.

    Parameters
    ----------
    temperature : Array
        Temperature of the helium, in K, from 3.6 K to 300 K.

    Returns
    -------
    Array
        The density, in kg/m^3, with the shape of ``temperature``.
    """
    return jnp.exp(_helium_log_cubic(temperature, jnp.asarray(_HELIUM_LOG_DENSITY_CUBICS)))


def _helium_specific_heat(temperature: Array) -> Array:
    """Interpolate the specific heat of helium at 0.6 MPa between the rows of its table.

    Parameters
    ----------
    temperature : Array
        Temperature of the helium, in K, from 3.6 K to 300 K.

    Returns
    -------
    Array
        The specific heat at constant pressure, in J/(kg K), with the shape of
        ``temperature``.
    """
    return jnp.exp(_helium_log_cubic(temperature, jnp.asarray(_HELIUM_LOG_SPECIFIC_HEAT_CUBICS)))


def _helium_log_cubic(temperature: Array, cubics: Array) -> Array:
    """Evaluate the cubic of one column of the table of helium at a temperature.

    Parameters
    ----------
    temperature : Array
        Temperature of the helium, in K, from 3.6 K to 300 K.
    cubics : Array
        Coefficients of the cubics of the column, from the cubic term down, of shape
        ``(4, 34)``: one column for each interval between two rows.

    Returns
    -------
    Array
        The natural logarithm of the property in the units of its column, with the
        shape of ``temperature``.
    """
    log_temperature = jnp.log(temperature)
    log_row_temperatures = jnp.asarray(_HELIUM_LOG_TEMPERATURES)
    interval = jnp.clip(
        jnp.searchsorted(log_row_temperatures, log_temperature, side="right") - 1,
        0,
        cubics.shape[1] - 1,
    )
    offset = log_temperature - log_row_temperatures[interval]
    log_property = jnp.zeros_like(log_temperature)
    for order in range(cubics.shape[0]):
        log_property = log_property * offset + cubics[order][interval]
    return log_property
