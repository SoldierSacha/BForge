"""The equations of NIST Monograph 177 that the quench model takes, as printed.

The sheet is ``validation/audits/nist_monograph_177.md``. This module holds the one
transcription of each printed constant; the other scripts of this folder load it by path.
Run it from the repository root with the system Python to print each equation at a few
temperatures::

    python3 -I validation/audits/nist_monograph_177_checks/equations.py

Eq. (8-1), p. 8-4 (the same as Eqs. (1.2.3) to (1.2.6), p. 8, of NBSIR 84-3007, with the
constants of its p. 22)::

    rho = rho_o + rho_i + rho_io
    rho_i = P1 T^P2 / (1 + P1 P3 T^(P2 + P4) exp(-(P5 / T)^P6)) + rho_c
    rho_io = P7 rho_i rho_o / (rho_i + rho_o)
    rho_o = rho(273 K) / RRR,  rho(273 K) = 15.53 nOhm m

Both sources print the exponent as ``P2 + P4`` and ``P4 = 1.14``. ``EXPONENT_AS_PRINTED``
is that reading and ``EXPONENT_OF_THE_FIGURES`` is ``P2 - 1.14``, which is what Fig. 8.2 of
the monograph and Fig. 2.3.7 of NBSIR 84-3007 were drawn with. The monograph heads Eq. (8-1)
"rho (nOhm m)", but ``P1`` and ``P3`` give ``rho_i`` in Ohm m (NBSIR 84-3007, p. 22: "All
units are SI"), so every resistivity here is in Ohm m. Neither source gives ``rho_c`` for
copper; it is zero here.

Eq. (8-7), p. 8-23: log10(d rho / rho) as a quartic in log10(B S(T)), with B in T and
S(T) = R(273 K, B = 0) / R(T, B = 0).

Eq. (7-1), p. 7-1: log10(Cp) as a quartic in log10(T), Cp in J/(kg K), T in K, for
4 K <= T <= 300 K. Table 7.1, p. 7-2: Cp as a polynomial of degree 13 in T for
30 K <= T <= 300 K.

Table 1.1, p. 1-3: density at 293 K. It takes nothing from ``bforge``.
"""

import math
import sys

P1 = 1.171e-17  # p. 8-4; NBSIR 84-3007, p. 22, prints 0.1171e-16
P2 = 4.49
P3 = 3.841e10
P4 = 1.14
P5 = 50.0
P6 = 6.428
P7 = 0.4531
EXPONENT_AS_PRINTED = P2 + P4
EXPONENT_OF_THE_FIGURES = P2 - P4
RESISTIVITY_273_K = 15.53e-9  # Ohm m, p. 8-4: "rho(273 K) = 15.53 nOhm m"
INTRINSIC_RESISTIVITY_273_K_NBSIR = 15.4e-9  # Ohm m, NBSIR 84-3007, p. 12

KOHLER_COEFFICIENTS = (-2.662, 0.3168, 0.6229, -0.1839, 0.01827)  # Eq. (8-7), p. 8-23

SPECIFIC_HEAT_COEFFICIENTS = (1.131, -9.454, 12.99, -5.501, 0.7637)  # Eq. (7-1), p. 7-1
TABLE_7_1_COEFFICIENTS = (  # Table 7.1, p. 7-2, A_0 to A_13 as printed
    -2.023343468e1,
    +4.876730516,
    -4.602942501e-1,
    +2.232376993e-2,
    -5.304015312e-4,
    +7.642771699e-6,
    +7.312456301e-8,
    +4.831975381e-10,
    -2.233341060e-12,
    +7.171999996e-15,
    -1.557097446e-17,
    +2.156752094e-20,
    -1.690896981e-23,
    +5.534827423e-27,
)
DENSITY_293_K = 8.94e3  # kg/m^3, Table 1.1, p. 1-3

SAMPLE_TEMPERATURES = (4.0, 20.0, 50.0, 100.0, 273.0, 300.0)


def intrinsic_resistivity(temperature: float, exponent: float) -> float:
    """Return rho_i of Eq. (8-1), in Ohm m, with rho_c = 0, at a temperature in K."""
    denominator = 1.0 + P1 * P3 * temperature**exponent * math.exp(-((P5 / temperature) ** P6))
    return P1 * temperature**P2 / denominator


def resistivity(temperature: float, residual_resistivity: float, exponent: float) -> float:
    """Return rho of Eq. (8-1), in Ohm m, from rho_o in Ohm m and a temperature in K."""
    intrinsic = intrinsic_resistivity(temperature, exponent)
    deviation = P7 * intrinsic * residual_resistivity / (intrinsic + residual_resistivity)
    return residual_resistivity + intrinsic + deviation


def residual_resistivity_monograph(rrr: float) -> float:
    """Return rho_o = rho(273 K) / RRR of the monograph, p. 8-4, in Ohm m."""
    return RESISTIVITY_273_K / rrr


def residual_resistivity_nbsir(rrr: float) -> float:
    """Return rho_o of Eq. (1.2.2) of NBSIR 84-3007, rho_i(273 K) / (RRR - 1), in Ohm m."""
    return INTRINSIC_RESISTIVITY_273_K_NBSIR / (rrr - 1.0)


def kohler_log_ratio(log_field_ratio: float) -> float:
    """Return log10(d rho / rho) of Eq. (8-7) from log10(B S(T)), with B in T."""
    return sum(c * log_field_ratio**n for n, c in enumerate(KOHLER_COEFFICIENTS))


def magnetoresistance_ratio(field_ratio: float) -> float:
    """Return d rho / rho of Eq. (8-7) from the product B S(T) in T."""
    return 10.0 ** kohler_log_ratio(math.log10(field_ratio))


def specific_heat(temperature: float, coefficients: tuple[float, ...]) -> float:
    """Return Cp of the form of Eq. (7-1), in J/(kg K), at a temperature in K."""
    log_temperature = math.log10(temperature)
    return 10.0 ** sum(c * log_temperature**n for n, c in enumerate(coefficients))


def specific_heat_table_7_1(temperature: float, coefficients: tuple[float, ...]) -> float:
    """Return Cp of the polynomial of Table 7.1, in J/(kg K), at a temperature in K."""
    return sum(c * temperature**n for n, c in enumerate(coefficients))


def main() -> None:
    """Print each equation at a few temperatures."""
    rho_o = residual_resistivity_monograph(100.0)
    sys.stdout.write("T [K], rho(RRR 100) [Ohm m] as printed and as the figures, Cp [J/(kg K)]\n")
    for temperature in SAMPLE_TEMPERATURES:
        printed = resistivity(temperature, rho_o, EXPONENT_AS_PRINTED)
        figures = resistivity(temperature, rho_o, EXPONENT_OF_THE_FIGURES)
        heat = specific_heat(temperature, SPECIFIC_HEAT_COEFFICIENTS)
        sys.stdout.write(f"{temperature:6.1f}  {printed:.4e}  {figures:.4e}  {heat:.4g}\n")
    sys.stdout.write("B S(T) [T], d rho / rho of Eq. (8-7)\n")
    for field_ratio in (10.0, 100.0, 1000.0, 10000.0):
        sys.stdout.write(f"{field_ratio:8.0f}  {magnetoresistance_ratio(field_ratio):.4g}\n")


if __name__ == "__main__":
    main()
